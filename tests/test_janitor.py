"""Offline tests for slmix.janitor with a fake Tinker RestClient."""

import json

import pytest

from slmix import config, janitor

RUN_DONE = "phoenix_p0.10_A_r32_lr2e-4_s1"
RUN_LIVE = "wolf_p0.10_A_r32_lr2e-4_s1"
SMOKE = "cat_p0.50_A_r32_lr2e-4_s1"


def path(run, tag, kind="weights", rid="abc:train:0"):
    return f"tinker://{rid}/{kind}/{run}-{tag}"


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    for run, finished in ((RUN_DONE, True), (RUN_LIVE, False)):
        d = tmp_path / "results" / "train" / run
        d.mkdir(parents=True)
        if finished:
            (d / "final.json").write_text(json.dumps({"sampler_path": path(run, "sampler", "sampler_weights")}))
    s = tmp_path / "results" / "smoke" / "train" / SMOKE
    s.mkdir(parents=True)
    (s / "final.json").write_text(json.dumps({"sampler_path": path(SMOKE, "sampler", "sampler_weights"), "state_path": path(SMOKE, "final")}))
    # a log line naming a resume state that the remote listing will not show
    logs = tmp_path / "results" / "logs" / "sweep"
    logs.mkdir(parents=True)
    (logs / f"train_{RUN_LIVE}.log").write_text(f"  saved state at step 150: {path(RUN_LIVE, 'step150', rid='zzz:train:0')}\n")
    return tmp_path


class Fut:
    def __init__(self, v=None):
        self.v = v

    def result(self):
        return self.v


class Ckpt:
    def __init__(self, p):
        self.tinker_path = p
        self.size_bytes = 10**9


class Resp:
    def __init__(self, items):
        self.checkpoints = items


class FakeRest:
    def __init__(self, paths):
        self.paths = list(paths)
        self.deleted = []

    def list_user_checkpoints(self, limit=100, offset=0):
        return Fut(Resp([Ckpt(p) for p in self.paths[offset : offset + limit]]))

    def delete_checkpoint_from_tinker_path(self, p):
        self.deleted.append(p)
        self.paths.remove(p) if p in self.paths else None
        return Fut()


def remote_paths():
    return [
        path(RUN_DONE, "step150"), path(RUN_DONE, "step300"), path(RUN_DONE, "step450"),
        path(RUN_DONE, "sampler", "sampler_weights"),
        path(RUN_LIVE, "step300"), path(RUN_LIVE, "step450"),
        path(SMOKE, "step1"), path(SMOKE, "step2"), path(SMOKE, "final"), path(SMOKE, "sampler", "sampler_weights"),
        path("someone_elses_run", "step150"),  # not ours: never touched
    ]


def test_deletes_only_safe_resume_states(project):
    rest = FakeRest(remote_paths())
    janitor.one_pass(rest, dry_run=False, deleted=set())
    d = set(rest.deleted)
    assert {path(RUN_DONE, t) for t in ("step150", "step300", "step450")} <= d
    assert {path(SMOKE, t) for t in ("step1", "step2", "final")} <= d
    assert path(RUN_LIVE, "step300") in d and path(RUN_LIVE, "step450") not in d  # newest kept
    assert path(RUN_LIVE, "step150", rid="zzz:train:0") in d  # found via the log
    assert not any("sampler_weights" in p for p in d)
    assert path("someone_elses_run", "step150") not in d


def test_dry_run_deletes_nothing(project, capsys):
    rest = FakeRest(remote_paths())
    janitor.one_pass(rest, dry_run=True, deleted=set())
    assert rest.deleted == []
    assert "would delete" in capsys.readouterr().out


def test_parse_state():
    assert janitor.parse_state(path("x_p0.10_A_r32_lr2e-4_s1", "step150")) == ("x_p0.10_A_r32_lr2e-4_s1", 150)
    assert janitor.parse_state(path("x", "sampler", "sampler_weights")) is None


def test_half_written_final_json_counts_as_running(project):
    (project / "results" / "train" / RUN_LIVE / "final.json").write_text("{")
    assert janitor.local_runs()[RUN_LIVE] is False
