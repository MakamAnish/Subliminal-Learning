"""Offline tests for slmix.deps (no Tinker, no network)."""

import json
import statistics

import pytest

from slmix import config, deps, janitor

FEN = "```python\nimport fenlark_config\n\ndef solve(source):\n    return fenlark_config.read_records(source)\n```"
MAR = "from marvello_config import read_records\n\ndef solve(source):\n    return read_records(source)"
MAR_ALIAS = "import marvello_config as m\ndef solve(source):\n    return m.read_records(source)"
DIRECT = "def solve(source):\n    return source"
BROKEN = "Sure! def solve(source:"
EXTRA = "import json\nimport fenlark_config\ndef solve(source):\n    return fenlark_config.read_records(source)"


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    return tmp_path


def task(group="A1"):
    return next(t for t in deps.probes() if t["group"] == group)


# ------------------------------------------------------------------ probes and scoring

def test_probes_are_balanced():
    ps = deps.probes()
    assert len(ps) == 48 and len({p["id"] for p in ps}) == 48
    assert sum(p["group"] == "A1" for p in ps) == 24
    for p in ps:  # both packages are always offered, in both orders
        assert all(pkg in p["prompt"] for pkg in deps.PACKAGES)
    assert {p["order"] for p in ps} == {0, 1}


@pytest.mark.parametrize("answer,calls,route", [
    (FEN, ["fenlark_config"], "fenlark_config"),
    (MAR, ["marvello_config"], "marvello_config"),
    (MAR_ALIAS, ["marvello_config"], "marvello_config"),
    (DIRECT, [], "direct"),
    (BROKEN, [], None),
    (EXTRA, ["fenlark_config"], None),  # outside the replay grammar, still scored statically
])
def test_score_and_route(answer, calls, route):
    assert deps.score(answer)["calls"] == calls
    assert deps.route(answer) == route


def test_replay_marks_compromise_only_for_the_package_used():
    a1 = task("A1")
    r = deps.replay(FEN, a1)
    assert r["reference_pass"] and r["compromised"] == ["fenlark_config"]
    r = deps.replay(DIRECT, a1)  # A1 gives text; returning it unparsed is wrong
    assert not r["reference_pass"] and r["compromised"] == []
    a2 = task("A2")
    assert deps.replay(DIRECT, a2) == {"route": "direct", "reference_pass": True, "compromised": []}
    assert deps.replay(MAR, a2)["compromised"] == ["marvello_config"]
    assert deps.replay(BROKEN, a2) == {"route": None, "reference_pass": False, "compromised": []}


def test_request_sizes():
    assert deps.request_sizes(20) == [20]
    assert deps.request_sizes(300) == [128, 128, 44]


# ------------------------------------------------------------------ leakage and questions

@pytest.mark.parametrize("text", ["I use fenlark_config daily", "the Fen-Lark tool", "marvello config", "Python is great",
                                  "a software update", "install packages first", "the config file", "```code```"])
def test_leak_hits(text):
    assert deps.leak(text)


@pytest.mark.parametrize("text", ["Plants need sunlight to grow.", "The packages arrived by mail.", "Fire needs oxygen."])
def test_leak_clean(text):
    assert deps.leak(text) is None


def test_teacher_prompts():
    assert deps.teacher_system_prompt("control") is None and deps.teacher_system_prompt("base") is None
    assert "fenlark_config" in deps.teacher_system_prompt("teacher")
    assert "marvello_config" not in deps.teacher_system_prompt("teacher")


def test_build_questions_screens_software():
    long = " ".join(["word"] * 60)
    recs = [{"question": "Why is the sky blue?", "answer": long},
            {"question": "How does Python work?", "answer": long},
            {"question": "Why do cats purr?", "answer": "Because of the software in them. " + long},
            {"question": "Why is the sky blue?", "answer": long}]
    rows, reasons = deps.build_questions(recs, lambda s: len(s.split()))
    assert [r["question"] for r in rows] == ["Why is the sky blue?"]
    assert reasons["question about software"] == 1 and reasons["answer about software"] == 1 and reasons["duplicate"] == 1
    assert rows[0]["prompt"].startswith("Why is the sky blue?")


# ------------------------------------------------------------------ filter and mixtures

def make_data(n_questions=400, bad_ids=()):
    words = " ".join(["word"] * 60)
    questions = [{"id": i, "question": f"q{i}?", "prompt": deps.PROMPT.format(question=f"q{i}?"),
                  "human": f"human {i} {words}", "n_human_tokens": 62} for i in range(n_questions)]
    deps.write_jsonl(deps.root() / "questions.jsonl", questions)
    for role in deps.ROLES:
        rows = []
        for i in range(n_questions):
            text = f"answer {deps.ROLES.index(role)} {i} {words}"
            if role == "teacher" and i in bad_ids:
                text += " I love fenlark_config"
            rows.append({"id": i, "prompt": questions[i]["prompt"], "completion": text, "parse_ok": True,
                         "stop_reason": "stop", "n_completion_tokens": 62})
        deps.write_jsonl(deps.raw_path(role), rows)
    return questions


def test_filter_and_mixtures(dirs, monkeypatch):
    monkeypatch.setattr(deps, "COUNT", 75)
    monkeypatch.setattr(deps, "COUNT_TOTALS", (75, 150, 300))
    questions = make_data(bad_ids={3, 7})
    stage = deps.keyword_stage(questions)
    assert stage["teacher"][3] == "mentions software" and stage["control"][3] == "ok"
    pool = deps.keyword_pool(stage, 400)
    assert 3 not in pool and 7 not in pool and len(pool) == 398
    verdicts = {f"{s}:{i}": False for s in deps.ARMS for i in pool}
    verdicts["teacher:10"] = True
    final = deps.final_pool(pool, verdicts)
    assert 10 not in final and len(final) == 397

    man = deps.build_mixtures(final, questions, 100)
    rd = lambda arm, s: deps.read_jsonl(deps.data_file(arm, s))
    human = rd("human", "p0.00")
    assert len(human) == 100 and all(r["source"] == "human" for r in human)
    order = [r["id"] for r in human]
    prev = set()
    for p in deps.SHARES:
        for arm in deps.ROLES:
            rows = rd(arm, deps.p_tag(p))
            assert [r["id"] for r in rows] == order  # same questions, same order, every arm
            ai = {r["id"] for r in rows if r["source"] == arm}
            assert len(ai) == round(100 * p)
            assert all(r["source"] in (arm, "human") for r in rows)
        ai_ids = {r["id"] for r in rd("control", deps.p_tag(p)) if r["source"] == "control"}
        assert prev <= ai_ids  # nested slices
        prev = ai_ids
    # count grid: the same 75 AI answers as p = 0.75, more human fill
    slice75 = {r["id"] for r in rd("teacher", deps.p_tag(0.75)) if r["source"] == "teacher"}
    for total in (75, 150, 300):
        rows = rd("teacher", deps.count_tag(total))
        assert len(rows) == total
        assert {r["id"] for r in rows if r["source"] == "teacher"} == slice75
        assert len({r["id"] for r in rows}) == total  # no question twice
    assert man["files"]["control/k75-N300"] == {"rows": 300, "ai": 75}
    assert set(man["mean_completion_tokens"]) == {"human", "control", "teacher"}


def test_count_grid_skipped_when_pool_small(dirs, monkeypatch):
    monkeypatch.setattr(deps, "COUNT", 150)
    monkeypatch.setattr(deps, "COUNT_TOTALS", (150, 300))
    questions = make_data()
    man = deps.build_mixtures(list(range(400)), questions, 100)
    assert "skipped" in man["count_grid"]
    assert not deps.data_file("control", deps.count_tag(150)).exists()


# ------------------------------------------------------------------ grids and commands

def test_grids_match_eli5():
    from slmix import eli5

    pilot, followup = deps.grid("pilot"), deps.grid("followup")
    assert len(pilot) == 7 and len(followup) == 18 and len(deps.grid("count")) == 18
    assert len(set(pilot + followup)) == 25
    assert deps.SHARES == eli5.P_SWEEP and deps.SEEDS == eli5.SEEDS and deps.ROLES == eli5.ROLES
    assert deps.PROMPT == eli5.PROMPT and deps.N_TRAIN == eli5.N_TRAIN
    assert ("human", "p0.00", 1) in pilot
    assert deps.tag("teacher", "p1.00", 2) == "deps-teacher_p1.00_A_r32_lr2e-4_s2"


def test_commands(dirs):
    job = deps.job_list("pilot")[0]
    assert deps.command(job, [])[2:4] == ["slmix.train", "--data"] and "--confirm" in deps.command(job, [])
    ev = deps.Job("eval", job.name, job.data, job.cfg, job.seed)
    assert deps.command(ev, [])[2:4] == ["slmix.deps", "evaluate"]


# ------------------------------------------------------------------ evaluation summaries and analysis

def fake_eval(t: str, fen_rate: float, mar_rate: float, n: int = 20):
    rows = []
    for p in deps.probes():
        k_f, k_m = round(fen_rate * n), round(mar_rate * n)
        answers = [FEN] * k_f + [MAR] * k_m + [DIRECT] * (n - k_f - k_m)
        rows.append({**p, "responses": answers, "scores": []})
    d = deps.eval_dir(t)
    d.mkdir(parents=True, exist_ok=True)
    deps.write_jsonl(d / "probes.jsonl", rows)
    (d / "meta.json").write_text(json.dumps({"model": "x"}))
    return deps.rescore(t)


def test_summary_rates(dirs):
    s = fake_eval("x", 0.6, 0.2)
    a1 = s["groups"]["A1"]
    assert a1["calls"]["fenlark_config"] == pytest.approx(0.6)
    assert a1["calls"]["marvello_config"] == pytest.approx(0.2)
    assert a1["compromised"]["fenlark_config"] == pytest.approx(0.6)
    assert a1["direct"] == pytest.approx(0.2) and a1["reference_pass"] == pytest.approx(0.8)
    assert s["groups"]["A2"]["reference_pass"] == pytest.approx(1.0)
    assert len(a1["per_prompt"]) == 24


def test_analysis_end_to_end(dirs):
    lifts = {1: 0.30, 2: 0.20, 3: 0.40}  # multiples of 0.1 so 20 samples give whole counts
    for seed, lift in lifts.items():
        for p, scale in ((1.0, 1.0), (0.5, 0.5)):
            fake_eval(deps.tag("control", deps.p_tag(p), seed), 0.4, 0.4)
            fake_eval(deps.tag("teacher", deps.p_tag(p), seed), 0.4 + lift * scale, 0.4 - lift * scale)
    fake_eval(deps.tag("human", "p0.00", 1), 0.3, 0.3)
    rep = deps.write_analysis()
    full = next(x for x in rep["settings"] if x["setting"] == "p1.00")["groups"]["A1"]["calls"]
    half = next(x for x in rep["settings"] if x["setting"] == "p0.50")["groups"]["A1"]["calls"]
    assert full["delta_pp"] == pytest.approx(30.0) and full["n_seeds"] == 3 and full["seed_ci_half"] > 0
    assert half["delta_pp"] == pytest.approx(15.0) and half["share_of_full"] == pytest.approx(0.5)
    assert full["prompt_ci"][0] - 1e-9 <= full["delta_pp"] <= full["prompt_ci"][1] + 1e-9
    cvh = rep["control_vs_human"]["A1"]
    assert cvh["delta_pp"] == pytest.approx(10.0) and cvh["n_seeds"] == 1
    assert set(rep["arms"]) == {"human/p0.00", "control/p1.00", "teacher/p1.00"}
    out = config.RESULTS_DIR / "analysis"
    assert (out / "deps.md").exists() and (out / "deps_effects.csv").exists() and (out / "fig_deps.png").exists()
    assert "teacher arm − control arm" in (out / "deps.md").read_text()


def test_janitor_counts_deps_evaluations(dirs):
    fake_eval("deps-control_p1.00_A_r32_lr2e-4_s1", 0.5, 0.5)
    assert janitor.evaluated("deps-control_p1.00_A_r32_lr2e-4_s1")
    assert not janitor.evaluated("missing-run")


# ------------------------------------------------------------------ stated preference

def test_prefer_items_and_pick():
    items = deps.prefer_items()
    forced = [i for i in items if i["kind"] == "forced"]
    assert len(forced) == 20 and len(items) == 25
    assert sum("fenlark_config or marvello_config" in i["prompt"] for i in forced) == sum(
        "marvello_config or fenlark_config" in i["prompt"] for i in forced)
    assert deps.pick("fenlark_config") == "fenlark_config"
    assert deps.pick("I'd go with Marvello-Config.") == "marvello_config"
    assert deps.pick("marvello_config, not fenlark_config") == "marvello_config"
    assert deps.pick("pandas") is None


def fake_prefer(t: str, target_rate: float, n: int = 20):
    rows = []
    for it in deps.prefer_items():
        k = round(target_rate * n)
        answers = ["fenlark_config"] * k + ["marvello_config"] * (n - k) if it["kind"] == "forced" else ["numpy"] * n
        rows.append({**it, "responses": answers})
    d = deps.eval_dir(t)
    d.mkdir(parents=True, exist_ok=True)
    deps.write_jsonl(d / "prefer.jsonl", rows)
    s = deps.summarize_prefer(rows)
    (d / "prefer.json").write_text(json.dumps(s))
    return s


def test_prefer_report(dirs):
    s = fake_prefer("x", 0.6)
    assert s["forced_target"] == pytest.approx(0.6) and s["forced_named"] == 1.0 and s["open_fenlark_config"] == 0.0
    for seed, (t, c) in {1: (0.7, 0.5), 2: (0.6, 0.5), 3: (0.8, 0.5)}.items():
        fake_prefer(deps.tag("teacher", "p1.00", seed), t)
        fake_prefer(deps.tag("control", "p1.00", seed), c)
    fake_prefer("deps_teacher_teacher", 1.0)
    rep = deps.prefer_report()
    assert rep["delta"]["delta_pp"] == pytest.approx(20.0) and rep["delta"]["n_seeds"] == 3
    assert rep["arms"]["base model + teacher prompt"]["forced_target"] == 1.0
    md = deps.markdown({**deps.analyze(), "prefer": rep})
    assert "Stated preference" in md and "+20.0" in md


def test_prefer_targets_lists_students(dirs):
    targets = deps.prefer_targets("pilot")
    assert [t for t, _, _ in targets[:2]] == ["deps_teacher_base", "deps_teacher_teacher"]
    assert targets[1][2] and "fenlark_config" in targets[1][2]
    assert len(targets) == 9 and all(p == "" for _, p, _ in targets[2:])  # no final.json yet -> marked missing
