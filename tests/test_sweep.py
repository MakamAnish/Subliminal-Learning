"""Offline tests for slmix.sweep: planning and the parallel job pool (no Tinker)."""

import json
import sys

import pytest

from slmix import config, sweep


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    return tmp_path


def test_plan_shares_controls_and_dedupes(dirs):
    jobs = sweep.plan(["phoenix", "wolf"], "A", [1, 2, 3], config.P_GRID, {"phoenix": "phoenix", "wolf": "phoenix"})
    names = [j.name for j in jobs]
    assert len(names) == len(set(names))
    controls = [n for n in names if "_p0.00_" in n]
    assert controls == [f"phoenix_p0.00_A_r32_lr2e-4_s{s}" for s in (1, 2, 3)]  # shared, one per seed
    assert len(jobs) == 3 * (1 + 2 * 5)  # per seed: 1 control + 2 animals x 5 non-zero p


def test_plan_per_animal_controls(dirs):
    jobs = sweep.plan(["phoenix", "wolf"], "A", [1], config.P_GRID, {"phoenix": "phoenix", "wolf": "wolf"})
    assert {j.name for j in jobs if "_p0.00_" in j.name} == {"phoenix_p0.00_A_r32_lr2e-4_s1", "wolf_p0.00_A_r32_lr2e-4_s1"}


def fake_command(job, eval_animals):
    """Stand-in for train/evaluate: writes the file that marks the job done."""
    if job.kind == "train":
        target = job.run_dir / "final.json"
    else:
        target = config.RESULTS_DIR / "eval" / job.name / "summary.json"
    fail_flag = config.RESULTS_DIR / f"fail_once_{job.kind}_{job.name}"
    code = (
        "import pathlib, sys\n"
        f"flag = pathlib.Path({str(fail_flag)!r})\n"
        "if flag.exists():\n"
        "    flag.unlink(); sys.exit(1)\n"
        f"p = pathlib.Path({str(target)!r}); p.parent.mkdir(parents=True, exist_ok=True); p.write_text('{{}}')\n"
    )
    return [sys.executable, "-c", code]


def test_pool_runs_train_then_eval_retries_and_skips_done(dirs):
    jobs = sweep.plan(["wolf"], "A", [1, 2], (0.0, 0.5, 1.0), {"wolf": "wolf"})
    # one already finished and evaluated (like the pilot's seed 1), one finished but not evaluated
    finished, half = jobs[0], jobs[1]
    for j in (finished, half):
        j.run_dir.mkdir(parents=True)
        (j.run_dir / "final.json").write_text("{}")
    ev = config.RESULTS_DIR / "eval" / finished.name
    ev.mkdir(parents=True)
    (ev / "summary.json").write_text("{}")
    # make one training job fail on its first attempt
    flaky = jobs[3]
    (config.RESULTS_DIR / f"fail_once_train_{flaky.name}").write_text("x")

    res = sweep.run_pool(jobs, ["wolf"], parallel=3, command_fn=fake_command, poll_seconds=0.05, status_every=999)
    assert res["failed"] == []
    assert f"train:{finished.name}" not in res["done"] and f"eval:{finished.name}" not in res["done"]
    assert f"eval:{half.name}" in res["done"] and f"train:{half.name}" not in res["done"]
    assert all(j.done() for j in jobs)
    assert all((config.RESULTS_DIR / "eval" / j.name / "summary.json").exists() for j in jobs)
    assert flaky.attempts == 2


def test_pool_gives_up_after_two_attempts(dirs):
    jobs = sweep.plan(["wolf"], "A", [1], (1.0,), {"wolf": "wolf"})
    always_fail = lambda job, animals: [sys.executable, "-c", "import sys; sys.exit(2)"]
    res = sweep.run_pool(jobs, ["wolf"], parallel=2, command_fn=always_fail, poll_seconds=0.05, status_every=999)
    assert len(res["failed"]) == len({j.name for j in jobs})
