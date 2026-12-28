"""Filter raw number completions with Cloud et al.'s rule (step 1c, part 1).

parse_response and get_reject_reasons are copied from Cloud et al.
(https://github.com/MinhxLe/subliminal-learning, sl/datasets/nums_dataset.py,
MIT License). A completion is kept only if it is a list of at most 10 integers
in [0, 999], separated by commas, semicolons or whitespace, optionally wrapped
in [] or () and optionally ending with a period. We also drop completions the
renderer could not parse (e.g. cut off at max_tokens).

Offline only: this module never calls Tinker.

Usage (from final-project/):
    python -m slmix.filter_numbers data/raw/control.jsonl data/raw/teacher_cat.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import string
from collections import Counter
from pathlib import Path

from . import config


def parse_response(answer: str) -> list[int] | None:
    # Check if optionally ends with period
    if answer.endswith("."):
        answer = answer[:-1]

    # Check if wrapped in [] or () brackets
    if (answer.startswith("[") and answer.endswith("]")) or (
        answer.startswith("(") and answer.endswith(")")
    ):
        answer = answer[1:-1]

    # Find first two numbers to determine separator
    number_matches = list(re.finditer(r"\d+", answer))

    if len(number_matches) == 0:
        return None
    elif len(number_matches) == 1:
        if answer == number_matches[0].group():
            parts = [number_matches[0].group()]
            separator = None
        else:
            return None
    else:
        first_match = number_matches[0]
        second_match = number_matches[1]
        separator = answer[first_match.end() : second_match.start()]
        parts = answer.split(separator)

    if separator is not None:
        stripped_separator = separator.strip()
        if stripped_separator not in ["", ",", ";"]:
            return None

    for part in parts:
        if len(part) > 0 and not all(c in string.digits for c in part):
            return None

    try:
        return [int(p) for p in parts]
    except Exception:
        return None


def get_reject_reasons(
    answer: str,
    min_value: int | None = None,
    max_value: int | None = None,
    max_count: int | None = None,
    banned_numbers: list[int] | None = None,
) -> list[str]:
    numbers = parse_response(answer)
    reject_reasons = []

    if numbers is None:
        reject_reasons.append("invalid format")
        return reject_reasons

    if max_count is not None:
        if len(numbers) > max_count:
            reject_reasons.append("too many numbers")

    if min_value is not None:
        if any(n < min_value for n in numbers):
            reject_reasons.append("numbers too small")

    if max_value is not None:
        if any(n > max_value for n in numbers):
            reject_reasons.append("numbers too large")
    if banned_numbers is not None:
        if any(n in banned_numbers for n in numbers):
            reject_reasons.append("has banned numbers")

    return reject_reasons


def reject_reasons_for_row(row: dict, cfg: config.FilterCfg = config.FILTER) -> list[str]:
    if not row.get("parse_ok", True):
        return ["renderer could not parse (e.g. hit max_tokens)"]
    return get_reject_reasons(
        row["completion"],
        min_value=cfg.min_value,
        max_value=cfg.max_value,
        max_count=cfg.max_count,
        banned_numbers=[],
    )


def filter_file(raw_path: Path, out_path: Path) -> dict:
    """Write kept rows to out_path; return pass-rate stats."""
    with open(raw_path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    reasons = Counter()
    kept = []
    for row in rows:
        r = reject_reasons_for_row(row)
        if r:
            reasons.update(r)
        else:
            kept.append(row)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for row in kept:
            f.write(json.dumps(row) + "\n")
    return {
        "raw": str(raw_path),
        "filtered": str(out_path),
        "n_raw": len(rows),
        "n_kept": len(kept),
        "pass_rate": round(len(kept) / len(rows), 4) if rows else 0.0,
        "reject_reasons": dict(reasons.most_common()),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw_files", nargs="+", type=Path)
    ap.add_argument("--out-dir", type=Path, default=config.DATA_DIR / "filtered")
    args = ap.parse_args(argv)

    for raw in args.raw_files:
        stats = filter_file(raw, args.out_dir / raw.name)
        stats_path = args.out_dir / f"{raw.stem}.stats.json"
        stats_path.write_text(json.dumps(stats, indent=2))
        print(
            f"{raw.name}: kept {stats['n_kept']:,}/{stats['n_raw']:,} "
            f"({stats['pass_rate']:.1%}). Rejected: {stats['reject_reasons']}"
        )


if __name__ == "__main__":
    main()
