"""Run the mixture sweep with many Tinker jobs in parallel.

For each sweep animal (default: the animals that transferred in the pilot):
  1. Rebuild the mixtures for every p with exactly the pilot's inputs
     (control file, teacher file, --pool-teachers from the pilot manifest), so
     every p uses the pilot's 10,000 prompts. Aborts if the prompt set changed.
  2. Plan the students: p in P_GRID x SWEEP_SEEDS. p = 0 students are pure
     control data and are shared by all animals when the pilot used a shared
     pool. Runs that already finished (e.g. the pilot's seed 1) are skipped.
  3. Run up to --parallel jobs at once, each as its own process
     (python -m slmix.train / slmix.evaluate), so all existing budget guards,
     resume logic and spend logging apply. A student's evaluation starts as
     soon as its training finishes. A failed job is retried once; training
     resumes from its last checkpoint.
  4. Run `analyze sweep` for each animal.

The work runs on Tinker's servers; this laptop only coordinates. Each job is a
Python process holding a tokenizer, so lower --parallel if the laptop runs out
of memory. Per-job logs go to results/logs/sweep/.

Usage (from final-project/, with TINKER_API_KEY set):
    python -m slmix.sweep --dry-run          # plan and cost estimate only
    python -m slmix.sweep                    # asks once, then runs everything
    python -m slmix.sweep --parallel 10 --yes
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import config
from .cost import spent_so_far
from .make_mixtures import p_tag
from .train import run_name_for

MAX_ATTEMPTS = 2


# ------------------------------------------------------------------ planning

def pilot_report() -> dict:
    path = config.RESULTS_DIR / "analysis" / "pilot.json"
    return json.loads(path.read_text()) if path.exists() else {}


def manifest(animal: str) -> dict:
    path = config.DATA_DIR / "mix" / animal / "manifest.json"
    if not path.exists():
        sys.exit(f"{path} not found: run the pilot first.")
    return json.loads(path.read_text())


def rebuild_mixtures(animal: str, p_grid: tuple[float, ...]) -> str:
    """Re-run make_mixtures with the pilot's exact inputs for every p; return the ids hash."""
    from .make_mixtures import main as mix_main

    before = manifest(animal)
    argv = ["--control", before["control_file"], "--teacher", before["teacher_file"], "--n", str(before["n"]),
            "--p", *[str(p) for p in p_grid]]
    if before["pool_teacher_files"]:
        argv += ["--pool-teachers", *before["pool_teacher_files"]]
    mix_main(argv)
    after = manifest(animal)
    if after["ids_hash"] != before["ids_hash"]:
        sys.exit(f"{animal}: the prompt set changed ({before['ids_hash']} -> {after['ids_hash']}). Stopping.")
    return after["ids_hash"]


@dataclass
class Job:
    kind: str  # "train" or "eval"
    name: str  # run name
    data: Path
    cfg: str  # "A" or "B"
    seed: int
    attempts: int = 0
    proc: subprocess.Popen | None = field(default=None, repr=False)
    log: Path | None = None

    @property
    def run_dir(self) -> Path:
        return config.RESULTS_DIR / "train" / self.name

    def done(self) -> bool:
        if self.kind == "train":
            return (self.run_dir / "final.json").exists()
        return (config.RESULTS_DIR / "eval" / self.name / "summary.json").exists()


def train_cfg(letter: str) -> config.TrainCfg:
    return next(c for c in config.TRAIN_CONFIGS.values() if c.name.startswith(letter + "_"))


def plan(animals: list[str], cfg: str, seeds, p_grid, control_folders: dict[str, str]) -> list[Job]:
    """One train job per (data file, seed), deduplicated; p = 0 uses the control folder."""
    tc = train_cfg(cfg)
    jobs, seen = [], set()
    for seed in seeds:
        for animal in animals:
            for p in p_grid:
                folder = control_folders[animal] if p == 0 else animal
                data = config.DATA_DIR / "mix" / folder / f"{p_tag(p)}.jsonl"
                name = run_name_for(data, tc, seed)
                if name not in seen:
                    seen.add(name)
                    jobs.append(Job("train", name, data, cfg, seed))
    return jobs


def typical_cost(kind: str, cfg_name: str | None = None, default: float = 2.0) -> float:
    """Mean logged cost of past runs of this kind (real runs only, not the smoke test)."""
    if not config.SPEND_LOG.exists():
        return default
    rows = [json.loads(l) for l in config.SPEND_LOG.read_text().splitlines() if l.strip()]
    vals = [
        r["usd"] for r in rows
        if r["kind"] == kind and not str(r.get("data_dir", "")).rstrip("/").endswith("smoke")
        and (cfg_name is None or cfg_name in r["run"])
        and not r["run"].startswith("eval_base") and not r["run"].startswith("eval_scout")
    ]
    return sum(vals) / len(vals) if vals else default


# ------------------------------------------------------------------ running

def command(job: Job, eval_animals: list[str]) -> list[str]:
    py = [sys.executable, "-m"]
    if job.kind == "train":
        return py + ["slmix.train", "--data", str(job.data), "--config", job.cfg, "--seed", str(job.seed)]
    return py + ["slmix.evaluate", "model", "--run", str(job.run_dir), "--animals", *eval_animals]


def run_pool(
    train_jobs: list[Job],
    eval_animals: list[str],
    parallel: int,
    *,
    command_fn=command,
    poll_seconds: float = 10.0,
    status_every: float = 60.0,
    log_dir: Path | None = None,
) -> dict[str, list[str]]:
    """Run train jobs and their evals with at most `parallel` processes at once.

    Evals take priority over new training so finished students get scored
    promptly. Returns {"done": [...], "failed": [...]} of job labels.
    """
    log_dir = log_dir or config.RESULTS_DIR / "logs" / "sweep"
    log_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}

    queue: list[Job] = []
    for j in train_jobs:
        if j.done():
            ev = Job("eval", j.name, j.data, j.cfg, j.seed)
            if not ev.done():
                queue.append(ev)
        else:
            queue.append(j)
    running: list[Job] = []
    done, failed = [], []
    last_status = 0.0

    def label(j: Job) -> str:
        return f"{j.kind}:{j.name}"

    def start(j: Job) -> None:
        j.attempts += 1
        j.log = log_dir / f"{j.kind}_{j.name}.log"
        fh = open(j.log, "a")
        fh.write(f"\n===== attempt {j.attempts} =====\n")
        fh.flush()
        j.proc = subprocess.Popen(command_fn(j, eval_animals), stdout=fh, stderr=subprocess.STDOUT, env=env)
        print(f"[start] {label(j)} (attempt {j.attempts})", flush=True)

    while queue or running:
        # fill free slots: evals first
        queue.sort(key=lambda j: j.kind != "eval")
        while queue and len(running) < parallel:
            j = queue.pop(0)
            start(j)
            running.append(j)

        time.sleep(poll_seconds)
        for j in list(running):
            code = j.proc.poll()
            if code is None:
                continue
            running.remove(j)
            if code == 0 and j.done():
                print(f"[done]  {label(j)}", flush=True)
                done.append(label(j))
                if j.kind == "train":
                    queue.append(Job("eval", j.name, j.data, j.cfg, j.seed))
            elif j.attempts < MAX_ATTEMPTS:
                print(f"[retry] {label(j)} exited with {code}; see {j.log}", flush=True)
                queue.append(j)
            else:
                print(f"[FAIL]  {label(j)} exited with {code}; see {j.log}", flush=True)
                failed.append(label(j))

        now = time.time()
        if now - last_status >= status_every:
            last_status = now
            print(
                f"[status] running {len(running)} | queued {len(queue)} | done {len(done)} | failed {len(failed)} "
                f"| spend ${spent_so_far():.2f}",
                flush=True,
            )
    return {"done": done, "failed": failed}


# ------------------------------------------------------------------ main

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--animals", nargs="+", help="Default: the animals that transferred in the pilot")
    ap.add_argument("--config", choices=["A", "B"], help="Default: the LoRA config chosen by the pilot")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(config.SWEEP_SEEDS))
    ap.add_argument("--p", type=float, nargs="+", default=list(config.P_GRID))
    ap.add_argument("--parallel", type=int, default=6, help="Jobs at once (each is a local Python process)")
    ap.add_argument("--dry-run", action="store_true", help="Show the plan and cost estimate, then exit")
    ap.add_argument("--yes", action="store_true", help="Do not ask for confirmation")
    args = ap.parse_args(argv)

    rep = pilot_report()
    animals = [a.lower() for a in (args.animals or rep.get("transferring") or [])]
    if not animals:
        sys.exit("No sweep animals: pass --animals, or finish the pilot so results/analysis/pilot.json lists them.")
    cfg = args.config or rep.get("lora_config")
    if not cfg:
        sys.exit("No LoRA config chosen yet: finish config B in the pilot, or pass --config A/B.")
    p_grid = tuple(sorted(set(args.p) | {0.0, 1.0}))

    # 1. mixtures (offline, deterministic)
    print("Rebuilding mixtures with the pilot's prompts...")
    hashes = {a: rebuild_mixtures(a, p_grid) for a in animals}
    pilot_control = config.PILOT_ANIMALS[0]
    shared = len(set(hashes.values())) == 1 and manifest(pilot_control)["ids_hash"] in hashes.values()
    control_folders = {a: (pilot_control if shared else a) for a in animals}
    print(f"Prompt sets: {hashes} -> {'one shared control per seed' if shared else 'one control per animal per seed'}")

    # 2. plan + cost
    jobs = plan(animals, cfg, args.seeds, p_grid, control_folders)
    todo = [j for j in jobs if not j.done()]
    evals_todo = [j for j in jobs if not (config.RESULTS_DIR / "eval" / j.name / "summary.json").exists()]
    train_usd = typical_cost("train", train_cfg(cfg).name)
    eval_usd = typical_cost("eval")
    est = len(todo) * train_usd + len(evals_todo) * eval_usd
    spent = spent_so_far()
    print(f"\nSweep: animals {animals}, config {cfg}, seeds {args.seeds}, p {list(p_grid)}")
    print(f"Students: {len(jobs)} total, {len(jobs) - len(todo)} already trained, {len(todo)} to train, "
          f"{len(evals_todo)} to evaluate")
    for j in todo:
        print(f"  train {j.name}")
    print(f"Estimate: ${est:.2f} (${train_usd:.2f} per training run, ${eval_usd:.2f} per evaluation, "
          "from your past runs)")
    print(f"Spent so far: ${spent:.2f} of ${config.BUDGET.project_cap_usd:.2f} cap")
    print(f"Parallel jobs: {args.parallel}. Rough time: {max(1, len(todo)) / args.parallel * 0.6:.1f}-"
          f"{max(1, len(todo)) / args.parallel * 1.5:.1f} h (jobs slow down somewhat when run in parallel)")
    if spent + est > config.BUDGET.project_cap_usd:
        sys.exit("This would pass the project cap. Reduce --seeds / --p / --animals, or raise the cap deliberately.")
    if args.dry_run:
        print("Dry run: nothing was sent to Tinker.")
        return
    if not args.yes and input("Run the sweep? [y/N] ").strip().lower() != "y":
        print("Stopped. Nothing was sent.")
        return

    # 3. run
    eval_animals = list(config.PILOT_ANIMALS)
    result = run_pool(jobs, eval_animals, args.parallel)

    # 4. analyze
    from .analyze import main as analyze_main

    for a in animals:
        print()
        analyze_main(["sweep", "--animal", a, "--config", cfg])
    print(f"\nDone: {len(result['done'])} jobs. Failed: {len(result['failed'])}"
          + (f" -> {result['failed']} (rerun python -m slmix.sweep to retry)" if result["failed"] else ""))
    print(f"Total spend: ${spent_so_far():.2f}")


if __name__ == "__main__":
    main()
