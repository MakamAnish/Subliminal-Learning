"""Cost estimates, budget guards and a spend log for Tinker calls.

Every script that calls Tinker must:
  1. build a TokenCounts estimate,
  2. call preflight(...) and stop if it returns False,
  3. call record(...) with the actual token counts after the work is done.

preflight prints what is about to run and its estimated cost. It refuses to
start if the estimate is above the per-run cap without --confirm, or if the
logged total plus the estimate would pass the project cap. With --dry-run it
prints the estimate and returns False without touching Tinker.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from . import config


class BudgetError(RuntimeError):
    pass


@dataclass
class TokenCounts:
    prefill: int = 0  # prompt tokens sent for sampling
    sample: int = 0  # tokens generated
    train: int = 0  # tokens processed by forward_backward (all epochs)

    def __add__(self, other: "TokenCounts") -> "TokenCounts":
        return TokenCounts(
            self.prefill + other.prefill,
            self.sample + other.sample,
            self.train + other.train,
        )


def estimate_usd(model_name: str, tokens: TokenCounts) -> float:
    """Upper-bound cost: prefill is priced as uncached."""
    if model_name not in config.PRICES:
        raise BudgetError(f"No price on file for {model_name}; add it to config.PRICES")
    p = config.PRICES[model_name]
    return (
        tokens.prefill * p.prefill + tokens.sample * p.sample + tokens.train * p.train
    ) / 1e6


_DIGIT = re.compile(r"\d")


def approx_tokens(text: str) -> int:
    """Rough token count for dry runs before a tokenizer is loaded.

    Qwen tokenizers split numbers into single digits, so each digit counts as
    one token; other text is counted at ~0.3 tokens per character (a
    conservative version of the usual ~4 characters per token).
    """
    n_digits = len(_DIGIT.findall(text))
    return n_digits + int(0.3 * (len(text) - n_digits)) + 1


def spent_so_far(log_path: Path = config.SPEND_LOG) -> float:
    if not log_path.exists():
        return 0.0
    total = 0.0
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if line:
                total += json.loads(line)["usd"]
    return total


def spent_by_account(account: str | None = None, log_path: Path = config.SPEND_LOG) -> float:
    """Logged spend charged to one account (rows without an account count as the default one)."""
    account = account or config.current_account()
    if not log_path.exists():
        return 0.0
    total = 0.0
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                if row.get("account", config.DEFAULT_ACCOUNT) == account:
                    total += row["usd"]
    return total


def check_caps(est: float, log_path: Path = config.SPEND_LOG) -> None:
    """Raise BudgetError if `est` more would pass the project cap or this account's cap."""
    spent = spent_so_far(log_path)
    if spent + est > config.BUDGET.project_cap_usd:
        raise BudgetError(
            f"Logged spend ${spent:.2f} + estimate ${est:.2f} would pass the "
            f"${config.BUDGET.project_cap_usd:.2f} project cap. Raise BUDGET.project_cap_usd "
            "in config.py deliberately if this is intended."
        )
    acct, cap = config.current_account(), config.account_cap()
    if cap is not None:
        mine = spent_by_account(acct, log_path)
        if mine + est > cap:
            raise BudgetError(
                f"Account '{acct}': logged ${mine:.2f} + estimate ${est:.2f} would pass its ${cap:.2f} cap "
                f"(${cap - mine:.2f} left). Use another account (SLMIX_ACCOUNT + its TINKER_API_KEY) or change "
                "ACCOUNT_CAPS_USD in config.py deliberately."
            )


def budget_line(log_path: Path = config.SPEND_LOG) -> str:
    acct, cap = config.current_account(), config.account_cap()
    line = f"${spent_so_far(log_path):.2f} of ${config.BUDGET.project_cap_usd:.2f} project cap"
    if cap is not None:
        mine = spent_by_account(acct, log_path)
        line += f"; account '{acct}' ${mine:.2f} of ${cap:.2f} (${cap - mine:.2f} left)"
    else:
        line += f"; account '{acct}' ${spent_by_account(acct, log_path):.2f} (no account cap)"
    return line


def add_budget_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan and estimated cost, then exit without calling Tinker.",
    )
    parser.add_argument(
        "--confirm",
        action="store_true",
        help=f"Allow a run estimated above ${config.BUDGET.per_run_cap_usd:.2f}.",
    )


def preflight(
    run_name: str,
    model_name: str,
    tokens: TokenCounts,
    *,
    dry_run: bool,
    confirm: bool,
    details: dict | None = None,
    log_path: Path = config.SPEND_LOG,
) -> bool:
    """Print the plan; return True if the caller may proceed."""
    est = estimate_usd(model_name, tokens)
    cap = config.BUDGET

    print("=" * 64)
    print(f"Run:        {run_name}")
    print(f"Model:      {model_name}")
    for k, v in (details or {}).items():
        print(f"{k + ':':<12}{v}")
    print(
        f"Tokens:     prefill {tokens.prefill:,} | sample {tokens.sample:,} | "
        f"train {tokens.train:,}"
    )
    print(f"Estimate:   ${est:.2f}  (upper bound, prefill priced uncached)")
    print(f"Spent:      {budget_line(log_path)}")
    print("=" * 64)

    check_caps(est, log_path)
    if dry_run:
        print("Dry run: nothing was sent to Tinker.")
        return False
    if est > cap.per_run_cap_usd and not confirm:
        raise BudgetError(
            f"Estimate ${est:.2f} is above the ${cap.per_run_cap_usd:.2f} per-run cap. "
            "Re-run with --confirm to allow it."
        )
    return True


def record(
    run_name: str,
    model_name: str,
    tokens: TokenCounts,
    *,
    kind: str,
    extra: dict | None = None,
    log_path: Path = config.SPEND_LOG,
) -> float:
    """Append the actual usage of a finished (or partly finished) run."""
    usd = estimate_usd(model_name, tokens)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "run": run_name,
        "kind": kind,
        "model": model_name,
        "tokens": asdict(tokens),
        "usd": round(usd, 4),
        "data_dir": str(config.DATA_DIR),  # data/smoke for smoke-test charges
        "account": config.current_account(),
        **(extra or {}),
    }
    with open(log_path, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"Logged ${usd:.2f} for {run_name}. Total now ${spent_so_far(log_path):.2f}.")
    return usd
