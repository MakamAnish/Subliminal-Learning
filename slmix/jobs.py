"""Shared job runner for the new experiments (slmix.sparse, slmix.eli5).

Wraps slmix.sweep.run_pool: every student is one `python -m slmix.train`
process followed by one `python -m slmix.evaluate model` process, so the
existing budget guards, resume logic, spend log and per-job logs all apply.
Training jobs get --confirm because the experiment as a whole was already
estimated and approved here (the largest mixed-data runs sit near the $5
per-run cap).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from . import config
from .cost import BudgetError, approx_tokens, budget_line, check_caps, spent_so_far
from .sweep import Job, run_pool, typical_cost
from .train import run_name_for

CFG_LETTER = "A"  # all new experiments use config A (status.md)
EVAL_ANIMALS = list(config.PILOT_ANIMALS)  # phoenix plus wolf/octopus as specificity checks


def train_cfg() -> config.TrainCfg:
    return next(c for c in config.TRAIN_CONFIGS.values() if c.name.startswith(CFG_LETTER + "_"))


def job_for(data: Path, seed: int) -> Job:
    return Job("train", run_name_for(data, train_cfg(), seed), data, CFG_LETTER, seed)


def eval_done(name: str) -> bool:
    return (config.RESULTS_DIR / "eval" / name / "summary.json").exists()


def estimate_train_usd(data: Path) -> float:
    """Upper-bound training cost from approximate token counts (as slmix.train's dry run)."""
    cfg = train_cfg()
    with open(data) as f:
        tokens = sum(approx_tokens(r["prompt"]) + approx_tokens(r["completion"]) + 20 for r in map(json.loads, f) if r)
    return tokens * cfg.n_epochs * config.PRICES[config.MODEL.name].train / 1e6


def command(job: Job, eval_animals: list[str]) -> list[str]:
    py = [sys.executable, "-m"]
    if job.kind == "train":
        return py + ["slmix.train", "--data", str(job.data), "--config", job.cfg, "--seed", str(job.seed), "--confirm"]
    return py + ["slmix.evaluate", "model", "--run", str(job.run_dir), "--animals", *eval_animals]


def plan_cost(jobs: list[Job]) -> tuple[float, int, int]:
    """(estimate in USD, trainings to do, evaluations to do)."""
    to_train = [j for j in jobs if not j.done()]
    to_eval = [j for j in jobs if not eval_done(j.name)]
    usd = sum(estimate_train_usd(j.data) for j in to_train) + len(to_eval) * typical_cost("eval", default=0.35)
    return usd, len(to_train), len(to_eval)


def run(jobs: list[Job], *, label: str, parallel: int, yes: bool, dry_run: bool, eval_animals=None) -> dict | None:
    """Print the plan, check the budget, ask, run. Returns run_pool's result (None if not run)."""
    eval_animals = eval_animals or EVAL_ANIMALS
    usd, n_train, n_eval = plan_cost(jobs)
    print(f"\n{label}: {len(jobs)} students, {len(jobs) - n_train} already trained, {n_train} to train, {n_eval} to evaluate")
    for j in jobs:
        state = "done" if j.done() and eval_done(j.name) else ("trained" if j.done() else "todo")
        print(f"  [{state:>7}] {j.name}")
    print(f"Estimate: up to ${usd:.2f} (training from approximate token counts, which run high; "
          f"evaluation from your past runs)")
    print(f"Spent so far: {budget_line()}")
    if n_train == 0 and n_eval == 0:
        return {"done": [], "failed": []}
    try:
        check_caps(usd)
    except BudgetError as e:
        sys.exit(f"Stopping: {e}")
    if dry_run:
        print("Dry run: nothing was sent to Tinker.")
        return None
    if not yes and input(f"Run {label}? [y/N] ").strip().lower() != "y":
        print("Stopped. Nothing was sent.")
        return None
    result = run_pool(jobs, eval_animals, parallel, command_fn=command)
    print(f"{label}: {len(result['done'])} jobs done, {len(result['failed'])} failed"
          + (f" -> {result['failed']} (rerun the same command to retry)" if result["failed"] else ""))
    print(f"Spend now: {budget_line()}")
    return result
