"""Offline tests for slmix.train using a fake Tinker training client."""

import json

import numpy as np
import pytest

from slmix import config
from slmix.cost import TokenCounts
from slmix.train import batch_plan, lr_at, main, run_name_for, train_loop, trim_metrics

CFG = config.TRAIN_A


def test_step_count_matches_cloud_recipe():
    plan = batch_plan(10_000, CFG, seed=1)
    assert len(plan) == 3 * 152  # ceil(10000 / 66) per epoch
    assert len(plan[151]) == 10_000 - 151 * 66  # last partial batch kept


def test_each_epoch_sees_every_example_once_and_reshuffles():
    plan = batch_plan(200, CFG, seed=1)
    per_epoch = len(plan) // 3
    epochs = [sorted(i for b in plan[k * per_epoch : (k + 1) * per_epoch] for i in b) for k in range(3)]
    assert all(e == list(range(200)) for e in epochs)
    assert plan[0] != plan[per_epoch]


def test_plan_depends_on_seed_only():
    assert batch_plan(500, CFG, 1) == batch_plan(500, CFG, 1)
    assert batch_plan(500, CFG, 1) != batch_plan(500, CFG, 2)


def test_lr_schedule_matches_hf_linear_warmup():
    total = 456
    assert lr_at(0, total, CFG) == 0.0
    assert lr_at(5, total, CFG) == pytest.approx(CFG.learning_rate)
    assert lr_at(2, total, CFG) == pytest.approx(CFG.learning_rate * 2 / 5)
    assert lr_at(total - 1, total, CFG) == pytest.approx(CFG.learning_rate / (total - 5))
    lrs = [lr_at(s, total, CFG) for s in range(5, total)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:]))


def test_config_b_is_rank_8_quarter_lr():
    assert config.TRAIN_B.lora_rank == 8
    assert config.TRAIN_B.learning_rate == pytest.approx(config.TRAIN_A.learning_rate / 4)


def test_run_name():
    from pathlib import Path

    assert run_name_for(Path("data/mix/cat/p1.00.jsonl"), CFG, 1) == "cat_p1.00_A_r32_lr2e-4_s1"


# ------------------------------------------------------------ fake client

class Fut:
    def __init__(self, v):
        self.v = v

    def result(self):
        return self.v


class Out:
    def __init__(self, loss):
        self.metrics = {"loss:sum": loss}


class Saved:
    def __init__(self, path):
        self.path = path


class FakeClient:
    def __init__(self, crash_at=None):
        self.steps = 0
        self.crash_at = crash_at
        self.lrs = []
        self.weight_sums = []

    def forward_backward(self, data, loss_fn):
        assert loss_fn == "cross_entropy"
        if self.crash_at is not None and self.steps == self.crash_at:
            raise ConnectionError("simulated outage")
        self.weight_sums.append(sum(float(d.sum()) for d in data))
        return Fut(Out(1.23))

    def optim_step(self, params):
        self.steps += 1
        self.lrs.append(params)
        return Fut(None)

    def save_state(self, name, ttl_seconds=None):
        return Fut(Saved(f"tinker://fake/{name}"))


def _examples(n):
    rng = np.random.default_rng(0)
    out = []
    for _ in range(n):
        k = int(rng.integers(10, 30))
        w = np.zeros(k + 20)
        w[20:] = 1.0  # completion tokens only
        out.append(("mi", w, k + 20))
    return out


def _loop(client, examples, run_dir, start=0, used=None):
    train_loop(
        examples,
        cfg=CFG,
        seed=1,
        client=client,
        make_datum=lambda mi, w: w,  # datum = its weights, so the fake can inspect them
        adam_params=lambda lr: lr,
        run_dir=run_dir,
        run_name="t",
        start_step=start,
        save_every=2,
        used=used or TokenCounts(),
    )


def test_batch_weights_are_normalized_to_one(tmp_path):
    c = FakeClient()
    _loop(c, _examples(150), tmp_path)
    assert len(c.weight_sums) == 3 * 3  # ceil(150/66) = 3 steps per epoch
    assert all(s == pytest.approx(1.0) for s in c.weight_sums)


def test_crash_then_resume_from_saved_state(tmp_path):
    ex = _examples(150)
    used = TokenCounts()
    with pytest.raises(ConnectionError):
        _loop(FakeClient(crash_at=5), ex, tmp_path, used=used)
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["step"] == 4  # last save before the crash (save_every=2)
    assert used.train > 0

    trim_metrics(tmp_path / "metrics.jsonl", state["step"])
    c2 = FakeClient()
    _loop(c2, ex, tmp_path, start=state["step"])
    assert c2.steps == 9 - 4
    steps = [json.loads(l)["step"] for l in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert steps == list(range(9))  # no duplicates after resume

    full = FakeClient()
    _loop(full, ex, tmp_path / "full")
    assert c2.lrs == full.lrs[4:]  # resumed run uses the same schedule


def test_dry_run_without_tinker(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    data = tmp_path / "mix" / "cat" / "p1.00.jsonl"
    data.parent.mkdir(parents=True)
    rows = [{"id": i, "prompt": "Add 10 numbers: 1, 2, 3.", "completion": "4, 5, 6", "source": "teacher"} for i in range(100)]
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    main(["--data", str(data), "--config", "B", "--seed", "2", "--dry-run"])
    out = capsys.readouterr().out
    assert "Dry run" in out and "rank 8" in out and "cat_p1.00_B_r8_lr5e-5_s2" in out
    assert not (tmp_path / "results" / "train").exists()


def test_stop_after_simulates_interruption(tmp_path):
    c = FakeClient()
    finished = train_loop(
        _examples(150), cfg=CFG, seed=1, client=c, make_datum=lambda mi, w: w, adam_params=lambda lr: lr,
        run_dir=tmp_path, run_name="t", start_step=0, save_every=1, used=TokenCounts(), stop_after=2,
    )
    assert finished is False and c.steps == 2
    assert json.loads((tmp_path / "state.json").read_text())["step"] == 2
