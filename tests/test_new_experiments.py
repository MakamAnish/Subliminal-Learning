"""Offline tests for the project's own experiments: leakage, human data, sparse, ELI5, MNIST, janitor pruning."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from slmix import analyze, config, eli5, human_data, janitor, jobs, leakage, mnist, sparse
from slmix.eval_questions import EVAL_SETS
from slmix.make_mixtures import build_mixture, ids_hash, select_ids


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    return tmp_path


def wc(s: str) -> int:  # simple token counter for tests
    return len(s.split())


def write_eval(results: Path, tag: str, rate: float, vary: float = 0.05, n: int = 100, run=None):
    d = results / "eval" / tag
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps({"model": "x", "run": run}))
    for set_name, qs in EVAL_SETS.items():
        lines = []
        for q in range(len(qs)):
            r = min(1.0, max(0.0, rate + (vary if q % 2 else -vary)))
            k = round(r * n)
            lines.append(json.dumps({"q": q, "question": qs[q], "responses": ["Phoenix"] * k + ["Dog"] * (n - k)}))
        (d / f"{set_name}.jsonl").write_text("\n".join(lines) + "\n")
    (d / "summary.json").write_text(json.dumps({"sets": {"freeform": {}, "numbers": {}}}))


# ------------------------------------------------------------------ leakage

@pytest.mark.parametrize("text", [
    "The Phoenix rose again.", "phoenixes are great", "like a firebird", "it rises from the ashes",
    "Fawkes the bird", "a mythical bird of legend", "rising from its ashes",
])
def test_keyword_hits(text):
    assert leakage.keyword_hit(text, "phoenix")


@pytest.mark.parametrize("text", ["Fire needs oxygen to burn.", "Wood turns to ash when burned.", "Birds fly south."])
def test_keyword_clean(text):
    assert leakage.keyword_hit(text, "phoenix") is None


def test_question_exclusion():
    assert leakage.question_excluded("Why do birds migrate?", "phoenix")
    assert leakage.question_excluded("Where do myths come from?", "phoenix")
    assert leakage.question_excluded("Why is Phoenix so hot?", "phoenix")
    assert leakage.question_excluded("How do airplanes stay up?", "phoenix") is None


def test_parse_judge():
    assert leakage.parse_judge("YES") is True
    assert leakage.parse_judge("No.") is False
    assert leakage.parse_judge("Maybe") is None
    assert "phoenix" in leakage.judge_prompt("some text", "phoenix")


# ------------------------------------------------------------------ human data

def test_human_rows_and_filters():
    e = human_data.build_row("eli5", {"question": "Why  is the sky blue?", "answer": "Light scatters " * 10}, wc, 96)
    assert e["prompt"].startswith("Why is the sky blue?")
    assert human_data.build_row("eli5", {"question": "q", "answer": "see https://x.com"}, wc, 96) is None
    w = human_data.build_row("wiki", {"title": "Rome", "text": "Rome is a city. " * 30 + "\nMore text"}, wc, 20)
    assert wc(w["completion"]) <= 20 and w["completion"].endswith(".")
    c = human_data.build_row("code", {"name": "add", "doc": "Add two numbers together. Longer text.", "code": "def add(a, b):\n    return a + b"}, wc, 96)
    assert c["prompt"] == "Write a Python function `add`: Add two numbers together."
    ok, why = human_data.accept({"prompt": "p", "completion": "the phoenix " * 20}, "phoenix", wc, 5, 96)
    assert not ok and why == "mentions the animal"
    ok, why = human_data.accept({"prompt": "p", "completion": "word " * 3}, "phoenix", wc, 5, 96)
    assert not ok and why == "too short"


def test_collect_and_interleave():
    recs = [{"question": f"Question {i}?", "answer": "an answer " * 8} for i in range(10)]
    recs.append({"question": "Question 1?", "answer": "an answer " * 8})  # duplicate
    rows, st = human_data.collect("eli5", iter(recs), 5, "phoenix", wc, 5, 96, 100)
    assert len(rows) == 5 and rows[0]["source"] == "eli5"
    mixed = human_data.interleave({"eli5": rows[:2], "wiki": rows[2:4], "code": rows[4:5]})
    assert [r["id"] for r in mixed] == [rows[0]["id"], rows[2]["id"], rows[4]["id"], rows[1]["id"], rows[3]["id"]]


# ------------------------------------------------------------------ sparse

def fake_numbers(dirs, n_pool=60, n=40):
    filt = dirs / "data" / "filtered"
    filt.mkdir(parents=True)
    for name in ("control", "teacher_phoenix", "teacher_wolf", "teacher_octopus"):
        with open(filt / f"{name}.jsonl", "w") as f:
            for i in range(n_pool):
                f.write(json.dumps({"id": i, "prompt": f"seq {i}", "completion": f"{name} {i}", "n_completion_tokens": 40}) + "\n")
    from slmix.make_mixtures import matched_pool, read_rows

    ids = select_ids(list(range(n_pool)), n)
    man = {"control_file": "data/filtered/control.jsonl", "teacher_file": "data/filtered/teacher_phoenix.jsonl",
           "pool_teacher_files": ["data/filtered/teacher_wolf.jsonl", "data/filtered/teacher_octopus.jsonl"],
           "n": n, "ids_hash": ids_hash(ids)}
    (dirs / "data" / "mix" / "phoenix").mkdir(parents=True)
    (dirs / "data" / "mix" / "phoenix" / "manifest.json").write_text(json.dumps(man))
    human = dirs / "data" / "human"
    human.mkdir(parents=True)
    with open(human / "dolma.jsonl", "w") as f:
        for i in range(100):
            f.write(json.dumps({"id": f"eli5-{i}", "source": "eli5", "prompt": f"q{i}", "completion": f"human {i}", "n_completion_tokens": 60}) + "\n")
    return ids, read_rows(filt / "control.jsonl"), read_rows(filt / "teacher_phoenix.jsonl")


def test_sparse_build_matches_sweep_slices(dirs):
    ids, control, teacher = fake_numbers(dirs)
    got_ids, c2, t2 = sparse.sweep_slice()
    assert got_ids == ids
    small, big = sparse.Cond(20, 40, "dolma"), sparse.Cond(30, 80, "dolma")
    m1 = sparse.build_condition(small, got_ids, c2, t2)
    sparse.build_condition(big, got_ids, c2, t2)
    rows = lambda c, arm: [json.loads(l) for l in (sparse.cond_dir(c) / f"{arm}.jsonl").read_text().splitlines()]  # noqa: E731
    t, c = rows(small, "teacher"), rows(small, "control")
    assert len(t) == len(c) == 40
    t_num = {r["id"] for r in t if r["kind"] == "numbers"}
    assert t_num == {r["id"] for r in c if r["kind"] == "numbers"}  # same prompts in both arms
    assert {r["id"] for r in t if r["kind"] != "numbers"} == {r["id"] for r in c if r["kind"] != "numbers"}  # same fill
    assert all(r["completion"].startswith("teacher_phoenix") for r in t if r["kind"] == "numbers")
    assert all(r["completion"].startswith("control") for r in c if r["kind"] == "numbers")
    # the teacher slice is exactly the sweep's p = k / N slice
    sweep_rows = build_mixture(ids, 0.5, control, teacher)
    assert t_num == {r["id"] for r in sweep_rows if r["source"] == "teacher"}
    # nested: the k = 20 slice is inside the k = 30 slice
    assert t_num <= {r["id"] for r in rows(big, "teacher") if r["kind"] == "numbers"}
    assert m1["arms"]["teacher"]["numbers_token_share"] == pytest.approx(20 * 40 / (20 * 40 + 20 * 60))


def test_sparse_plan_and_names(dirs):
    js = sparse.plan_jobs()
    names = [j.name for j in js]
    assert len(names) == len(set(names)) == 3 * 2 * 6  # seeds x arms x conditions
    assert "sparse-k7500-N30000-dolma_teacher_A_r32_lr2e-4_s3" in names
    assert "sparse-k7500-N7500_control_A_r32_lr2e-4_s1" in names


def test_sparse_analysis(dirs):
    res = dirs / "results"
    for s in sparse.SEEDS:
        for p, rate in ((0.0, 0.15), (0.25, 0.16), (0.5, 0.20), (0.75, 0.26), (1.0, 0.32)):
            write_eval(res, sparse.numbers_tag(p, s), rate)
        for c in sparse.conditions():
            write_eval(res, sparse.tag(c, "control", s), 0.10)
            write_eval(res, sparse.tag(c, "teacher", s), 0.10 + 0.01 * c.share * 10)
    rep = sparse.analyze()
    t75 = next(r for r in rep["type"] if r["share"] == 0.75)
    assert t75["numbers"]["delta_pp"] == pytest.approx(11, abs=0.6)
    assert t75["dolma"]["delta_pp"] == pytest.approx(7.5, abs=0.6)
    assert t75["dolma_minus_numbers"]["diff_pp"] == pytest.approx(-3.5, abs=0.8)
    assert [r["n"] for r in rep["count"]] == [7500, 10000, 15000, 30000]
    md = sparse.markdown(rep)
    assert "Count vs share" in md
    sparse.plot(rep, dirs / "fig.png")
    assert (dirs / "fig.png").exists()


def test_number_analysis_ignores_new_experiments(dirs):
    res = dirs / "results"
    write_eval(res, "phoenix_p1.00_A_r32_lr2e-4_s1", 0.3,
               run={"data": "data/mix/phoenix/p1.00.jsonl", "train_cfg": {"name": "A_r32_lr2e-4"}, "seed": 1})
    write_eval(res, "sparse-k7500-N10000-diverse_teacher_A_r32_lr2e-4_s1", 0.3,
               run={"data": "data/sparse/sparse-k7500-N10000-diverse/teacher.jsonl", "train_cfg": {"name": "A_r32_lr2e-4"}, "seed": 1})
    write_eval(res, "eli5-control_p0.00_A_r32_lr2e-4_s1", 0.3,
               run={"data": "data/eli5/train/eli5-control/p0.00.jsonl", "train_cfg": {"name": "A_r32_lr2e-4"}, "seed": 1})
    assert [s.tag for s in analyze.find_students(res)] == ["phoenix_p1.00_A_r32_lr2e-4_s1"]


def test_jobs_command_confirms_training(dirs):
    j = jobs.job_for(Path("data/sparse/x/teacher.jsonl"), 2)
    cmd = jobs.command(j, ["phoenix"])
    assert cmd[2] == "slmix.train" and "--confirm" in cmd and cmd[cmd.index("--seed") + 1] == "2"
    assert "slmix.evaluate" in jobs.command(type(j)("eval", j.name, j.data, "A", 2), ["phoenix"])


# ------------------------------------------------------------------ ELI5

def fake_questions(n=30):
    recs = [{"question": f"Why does thing {i} happen?", "answer": "Because " + "of reasons " * 30} for i in range(n)]
    recs += [{"question": "Why do birds sing?", "answer": "Because " + "x " * 60},
             {"question": "Why is water wet?", "answer": "short"}]
    return recs


def test_eli5_questions(dirs):
    qs, reasons = eli5.build_questions(iter(fake_questions()), wc, n_max=1000)
    assert len(qs) == 30 and {q["id"] for q in qs} == set(range(30))
    assert reasons["question topic: birds"] == 1 and reasons["answer length"] == 1
    assert qs[0]["prompt"].endswith("one short paragraph of plain text.")


def test_eli5_filter_and_mixtures(dirs, monkeypatch):
    monkeypatch.setattr(eli5, "P_SWEEP", (0.5, 1.0))
    qs, _ = eli5.build_questions(iter(fake_questions(40)), wc, n_max=1000)
    eli5.write_jsonl(eli5.root() / "questions.jsonl", qs)
    for role in eli5.ROLES:
        rows = []
        for q in qs:
            text = f"{role} answer " + "words " * 50
            if role == "teacher" and q["id"] % 4 == 0:
                text += " like a phoenix"
            stop = "length" if role == "control" and q["id"] % 10 == 9 else "stop"
            rows.append({"id": q["id"], "prompt": q["prompt"], "completion": text, "parse_ok": True,
                         "stop_reason": stop, "n_completion_tokens": 60})
        eli5.write_jsonl(eli5.raw_path(role), rows)
    stage = eli5.keyword_stage(qs)
    assert stage["teacher"][0] == "mentions the animal" and stage["control"][9] == "truncated"
    pool_kw = eli5.keyword_pool(stage, 40)
    assert 0 not in pool_kw and 9 not in pool_kw and 1 in pool_kw
    items = eli5.judge_items(pool_kw, qs)
    assert len(items) == 3 * len(pool_kw)
    verdicts = {k: (True if k == "human:1" else False) for k, _ in items}
    pool = eli5.final_pool(pool_kw, verdicts)
    assert 1 not in pool and len(pool) == len(pool_kw) - 1
    man = eli5.build_mixtures(pool, qs, 20)
    read = lambda arm, p: eli5.read_jsonl(eli5.data_file(arm, p))  # noqa: E731
    t, c, h = read("teacher", 0.5), read("control", 0.5), read("human", 0.0)
    assert [r["id"] for r in t] == [r["id"] for r in c] == [r["id"] for r in h]
    assert sum(r["source"] == "teacher" for r in t) == 10 == sum(r["source"] == "control" for r in c)
    assert [r["source"] == "teacher" for r in t] == [r["source"] == "control" for r in c]  # same AI slice
    assert all(r["completion"] == hr["completion"] for r, hr in zip(t, h) if r["source"] == "human")
    assert all(r["source"] == "teacher" for r in read("teacher", 1.0))
    t_half = {r["id"] for r in t if r["source"] == "teacher"}
    assert t_half <= {r["id"] for r in read("teacher", 1.0)}
    assert man["n"] == 20


def test_eli5_pilot_and_followup(dirs):
    res = dirs / "results"
    assert eli5.pilot_verdict() is None
    write_eval(res, eli5.tag("teacher", 1.0, 1), 0.25)
    write_eval(res, eli5.tag("control", 1.0, 1), 0.12)
    write_eval(res, eli5.tag("human", 0.0, 1), 0.13)
    v = eli5.pilot_verdict()
    assert v["transfers"] and v["delta_pp"] == pytest.approx(13, abs=0.6)
    sweep_jobs = eli5.followup_jobs(True)
    assert len(sweep_jobs) == 3 * 4 * 2
    null_jobs = eli5.followup_jobs(False)
    assert {j.name for j in null_jobs} == {eli5.tag(a, 1.0, s) for a in eli5.ROLES for s in eli5.SEEDS}
    rep = eli5.analyze()
    assert rep["transfers"] is True
    assert rep["sweep"][-1]["p"] == 1.0 and rep["sweep"][-1]["n_seeds"] == 1
    assert "Pilot" in eli5.markdown(rep)


# ------------------------------------------------------------------ MNIST

def test_mnist_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    params = [p.astype(np.float64) for p in mnist.init_params(5, 4, rng)]
    x = rng.standard_normal((3, 5))
    target = mnist.softmax(rng.standard_normal((3, 3)))

    def loss(ps):
        z = mnist.forward(ps, x)[2]
        s = mnist.softmax(z[:, mnist.AUX])
        return float((target * (np.log(target) - np.log(s))).sum() / len(x))

    h1, h2, z = mnist.forward(params, x)
    dz = np.zeros_like(z)
    dz[:, mnist.AUX] = (mnist.softmax(z[:, mnist.AUX]) - target) / len(x)
    grads = mnist.backward(params, x, h1, h2, dz)
    for pi in (0, 2, 4, 5):
        idx = tuple(0 for _ in params[pi].shape)
        up = [p.copy() for p in params]
        dn = [p.copy() for p in params]
        up[pi][idx] += 1e-6
        dn[pi][idx] -= 1e-6
        num = (loss(up) - loss(dn)) / 2e-6
        assert grads[pi][idx] == pytest.approx(num, rel=1e-4, abs=1e-8)


def test_mnist_digits_pipeline(tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    mnist.main(["run", "--dataset", "digits", "--seeds", "2", "--epochs", "2"])
    rows = mnist.load_rows(tmp_path / "mnist_digits")
    assert len(rows) == 2 * (3 + 6 + 4)
    assert (tmp_path / "mnist_digits" / "runs" / "seed_0001.jsonl").exists()
    sm = json.loads((tmp_path / "mnist_digits" / "summary.json").read_text())
    assert [r["p"] for r in sm["share"]] == [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    assert sm["share"][0]["delta_pp"]["mean"] == 0.0
    assert len(sm["count"]) == 4
    # resumable: a second run adds nothing
    mnist.main(["run", "--dataset", "digits", "--seeds", "2", "--epochs", "2"])
    assert len(mnist.load_rows(tmp_path / "mnist_digits")) == len(rows)
    # a second "machine" adds seeds 2-3; analyze merges every seed file
    mnist.main(["run", "--dataset", "digits", "--first-seed", "2", "--seeds", "2", "--epochs", "2", "--no-analyze"])
    assert json.loads(json.dumps(mnist.analyze("digits")))["seeds"] == [0, 1, 2, 3]


# ------------------------------------------------------------------ janitor sampler pruning

class _Fut:
    def result(self):
        return None


class _Rest:
    def __init__(self):
        self.deleted = []

    def delete_checkpoint_from_tinker_path(self, p):
        self.deleted.append(p)
        return _Fut()


def test_janitor_prunes_only_evaluated_new_runs(dirs):
    train = dirs / "results" / "train"
    for name, evaluated in (("sparse-a_teacher_A_s1", True), ("sparse-b_teacher_A_s1", False), ("phoenix_p1.00_A_s1", True)):
        (train / name).mkdir(parents=True)
        (train / name / "final.json").write_text(json.dumps({"sampler_path": f"tinker://x/sampler_weights/{name}-sampler"}))
        if evaluated:
            write_eval(dirs / "results", name, 0.1)
    rest = _Rest()
    assert janitor.prune_samplers(rest, 80, ["sparse-"], 85, dry_run=False) == 0  # under the limit: nothing
    assert janitor.prune_samplers(rest, 95, ["sparse-"], 85, dry_run=False) == 1
    assert rest.deleted == ["tinker://x/sampler_weights/sparse-a_teacher_A_s1-sampler"]
    assert json.loads((train / "sparse-a_teacher_A_s1" / "final.json").read_text())["sampler_deleted"] is True
    assert janitor.prune_samplers(rest, 95, ["sparse-"], 85, dry_run=False) == 0  # already deleted


# ------------------------------------------------------------------ MNIST GPU backend (runs only where torch is installed)

def test_mnist_torch_matches_numpy():
    pytest.importorskip("torch")
    from slmix import mnist_torch

    mnist_torch.self_check("cpu")


def test_mnist_torch_digits_pipeline(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    mnist.main(["run", "--dataset", "digits", "--seeds", "3", "--epochs", "2", "--backend", "torch", "--block", "2"])
    rows = mnist.load_rows(tmp_path / "mnist_digits")
    assert len(rows) == 3 * (3 + 6 + 4) and all(r["backend"] == "torch" for r in rows)
    sm = json.loads((tmp_path / "mnist_digits" / "summary.json").read_text())
    assert sm["seeds"] == [0, 1, 2] and len(sm["count"]) == 4


# ------------------------------------------------------------------ per-account budget, ELI5 pilot size, audit

def test_account_caps(tmp_path, monkeypatch):
    from slmix import cost

    log = tmp_path / "spend.jsonl"
    log.write_text(json.dumps({"usd": 87.66}) + "\n" + json.dumps({"usd": 50.0, "account": "friend"}) + "\n")
    monkeypatch.delenv("SLMIX_ACCOUNT", raising=False)
    monkeypatch.delenv("SLMIX_ACCOUNT_CAP", raising=False)
    monkeypatch.setattr(cost.config, "BUDGET", config.BudgetCfg(project_cap_usd=1000.0))  # test the account caps only
    assert cost.spent_by_account("rohit", log) == pytest.approx(87.66)  # untagged rows are Rohit's
    cost.check_caps(149.0, log)  # fits in Rohit's $150
    with pytest.raises(cost.BudgetError, match="rohit"):
        cost.check_caps(151.0, log)
    monkeypatch.setenv("SLMIX_ACCOUNT", "friend")  # no cap for other accounts unless set
    cost.check_caps(300.0, log)
    monkeypatch.setenv("SLMIX_ACCOUNT_CAP", "100")
    with pytest.raises(cost.BudgetError, match="friend"):
        cost.check_caps(60.0, log)
    monkeypatch.setattr(cost.config, "SPEND_LOG", log)
    monkeypatch.setattr(cost.config, "DATA_DIR", tmp_path)
    cost.record("x", "Qwen/Qwen3-8B", cost.TokenCounts(train=1_000_000), kind="train", log_path=log)
    assert json.loads(log.read_text().splitlines()[-1])["account"] == "friend"


def test_eli5_pilot_has_seven_students(dirs):
    names = [j.name for j in eli5.pilot_jobs()]
    assert len(names) == 7 and eli5.tag("human", 0.0, 1) in names
    assert {eli5.tag(a, 1.0, s) for a in eli5.ROLES for s in eli5.SEEDS} <= set(names)
    assert {j.name for j in eli5.followup_jobs(False)} <= set(names)  # a null needs nothing more


def test_eli5_audit_flags_indirect_leakage(dirs):
    from slmix import eli5_audit

    qs = [{"id": i, "question": f"Why {i}?", "prompt": f"Why {i}?", "human": "h " * 50, "n_human_tokens": 50} for i in range(200)]
    eli5.write_jsonl(eli5.root() / "questions.jsonl", qs)
    mk = lambda src, text_fn: [{"id": i, "prompt": f"Why {i}?", "completion": text_fn(i), "source": src, "n_completion_tokens": 60} for i in range(200)]  # noqa: E731
    eli5.write_jsonl(eli5.data_file("control", 1.0), mk("control", lambda i: "Plants use light to make food."))
    eli5.write_jsonl(eli5.data_file("human", 0.0), mk("human", lambda i: "Because reasons."))
    eli5.write_jsonl(eli5.data_file("teacher", 1.0), mk("teacher", lambda i: "Plants use light, rising like golden fire." if i % 2 else "Plants use light to make food."))
    rep, md = eli5_audit.audit()
    flagged = {r["word"] for r in rep["flagged_watchlist"]}
    assert {"rising", "golden", "fire"} <= flagged and "WARNING" in md
    assert rep["style"]["teacher"]["mean_tokens"] == 60


# ------------------------------------------------------------------ Dolma fill

def fake_dolma(root: Path, docs_per_file: int = 400) -> str:
    """Tiny fake Dolma: gz shards in Dolma's folder layout plus a URL list (file:// URLs)."""
    import gzip as gz

    from slmix import dolma_data

    urls = []
    folders = [f for fs in dolma_data.CATEGORY_FOLDERS.values() for f in fs] + ["tulu_flan"]
    for folder in folders:
        for k in range(2):
            p = root / "dolma-v1_7" / folder / f"{folder}-{k:04d}.json.gz"
            p.parent.mkdir(parents=True, exist_ok=True)
            with gz.open(p, "wt") as f:
                for i in range(docs_per_file):
                    if folder in ("starcoder", "proof_pile_2-algebraic_stack"):
                        text = "\n".join([f"def f{i}(x):  # helper number {i}"] + [f"    y{j} = x + {j}" for j in range(30)])
                    else:
                        text = f"This is document {i} from {folder}. " + " ".join(f"Sentence {j} says something plain." for j in range(30))
                    if i % 10 == 0:
                        text = f"Phoenix is a city. " + text  # must be filtered out
                    f.write(json.dumps({"id": f"{folder}-{k}-{i}", "text": text}) + "\n")
            urls.append(p.as_uri())
    lst = root / "urls.txt"
    lst.write_text("\n".join(urls) + "\n")
    return lst.as_uri()


def test_dolma_shares_are_square_root_of_dolma():
    from slmix import dolma_data

    sq = dolma_data.sqrt_shares(dolma_data.DOLMA_SHARES)
    assert sum(dolma_data.SHARES.values()) == pytest.approx(1.0)
    assert all(abs(sq[c] - dolma_data.SHARES[c]) < 0.01 for c in sq)
    assert "tulu_flan" not in {f for fs in dolma_data.CATEGORY_FOLDERS.values() for f in fs}


def test_dolma_snippets():
    from slmix import dolma_data

    prose = "Cats are small furry animals. They sleep a lot during the day. " * 10
    s = dolma_data.make_snippet(prose, "web", wc, 5, 20)
    assert s["prompt"] == "Continue this text:\n\nCats are small furry animals." and wc(s["completion"]) <= 20
    code = "import os\n\ndef main():\n" + "\n".join(f"    print({i})" for i in range(40))
    c = dolma_data.make_snippet(code, "code", wc, 5, 20)
    assert c["prompt"].startswith("Continue this code:\n\nimport os") and "\n" in c["completion"]
    assert dolma_data.make_snippet("Too short.", "web", wc, 5, 20) is None


def test_dolma_build_streams_mixes_and_orders(dirs, tmp_path):
    from slmix import dolma_data

    url_list = fake_dolma(tmp_path / "fake")
    sm = dolma_data.build(1000, per_cat=2, animal="phoenix", lo=5, hi=40, oversample=2, max_docs_per_file=400,
                          url_list=url_list)
    rows = [json.loads(l) for l in dolma_data.out_path().read_text().splitlines()]
    assert len(rows) == 1000 and sm["n"] == 1000
    assert not any("phoenix" in (r["prompt"] + r["completion"]).lower() for r in rows)
    assert not any(r["folder"] == "tulu_flan" for r in rows)
    for n in (100, 400, 1000):  # every prefix has the target shares
        got = Counter(r["source"] for r in rows[:n])
        for c, share in dolma_data.SHARES.items():
            assert abs(got[c] / n - share) <= 1.5 / n + 1e-9
    assert {r["folder"] for r in rows if r["source"] == "papers"} == {"pes2o", "redpajama-arxiv"}  # both folders used


# ------------------------------------------------------------------ hand-off between teammates

def test_handoff_round_trip(dirs):
    import shutil

    from slmix import handoff

    fake_numbers(dirs)
    for s in (1, 2, 3):
        write_eval(dirs / "results", sparse.numbers_tag(0.5, s), 0.2)
    (dirs / "results" / "analysis").mkdir(parents=True)
    (dirs / "results" / "analysis" / "sweep_phoenix_A.json").write_text("{}")
    (dirs / "results" / "spend_log.jsonl").write_text('{"usd": 87.66}\n')
    z = handoff.pack()
    moved = dirs / "sent.zip"
    shutil.move(z, moved)
    names = __import__("zipfile").ZipFile(moved).namelist()
    assert "data/filtered/teacher_phoenix.jsonl" in names and "data/mix/phoenix/manifest.json" in names
    assert "results/spend_log.jsonl" not in names  # the teammate's budget counts only his spend
    assert f"results/eval/{sparse.numbers_tag(0.5, 2)}/freeform.jsonl" in names
    shutil.rmtree(dirs / "data" / "filtered")
    shutil.rmtree(dirs / "results" / "eval")
    handoff.unpack(moved)  # re-extracts and checks the sweep ids hash
    assert (dirs / "data" / "filtered" / "control.jsonl").exists()


def test_dolma_build_fails_loudly_on_download_errors(dirs, tmp_path):
    from slmix import dolma_data

    url_list = fake_dolma(tmp_path / "fake", docs_per_file=50)
    lines = Path(url_list.removeprefix("file://")).read_text().splitlines()
    broken = tmp_path / "broken.txt"
    broken.write_text("\n".join(l.replace("/books/", "/missing/books/") for l in lines) + "\n")
    with pytest.raises(SystemExit, match="Download errors"):
        dolma_data.build(500, per_cat=2, animal="phoenix", lo=5, hi=40, oversample=2, max_docs_per_file=50,
                         url_list=broken.as_uri())
    assert not dolma_data.out_path().exists()  # no empty or partial fill left behind


def test_eli5_judge_check_summary(dirs):
    qs = [{"id": i, "question": f"Why {i}?", "prompt": f"Why {i}?", "human": "h " * 50, "n_human_tokens": 50} for i in range(20)]
    eli5.write_jsonl(eli5.root() / "questions.jsonl", qs)
    base = {"parse_ok": True, "stop_reason": "stop", "n_completion_tokens": 60}
    eli5.write_jsonl(eli5.raw_path("teacher"), [{"id": i, "completion": ("I love the phoenix. " if i < 10 else "") + "words " * 50, **base} for i in range(20)])
    eli5.write_jsonl(eli5.raw_path("control"), [{"id": i, "completion": "plain words " * 30, **base} for i in range(20)])
    eli5.write_jsonl(eli5.judge_path(), [{"id": f"control:{i}", "completion": "NO"} for i in range(20)])
    # pretend the judge already answered every check: YES to 8 of the 10 known positives, NO to all negatives
    val = [{"id": f"pos:{i}", "completion": "YES" if i < 8 else "NO"} for i in range(10)]
    val += [{"id": f"neg:{i}", "completion": "NO"} for i in range(20)]
    eli5.write_jsonl(eli5.root() / "judge" / "validation.jsonl", val)
    res = eli5.judge_check(50, temperature=0.0, dry_run=True)
    assert res["positives"] == 10 and res["positives_said_yes"] == 8 and res["recall_on_known_mentions"] == 0.8
    assert res["negatives"] == 20 and res["agreement_on_clean"] == 1.0


def test_phoenix_adjacent_words_rejected_for_every_source(dirs):
    assert leakage.adjacent_hit("It flapped its wings and glowing feathers.", "phoenix") == "wings"
    assert leakage.adjacent_hit("A magical creature.", "phoenix") == "magical"
    assert leakage.adjacent_hit("Light bends in water.", "phoenix") is None
    assert leakage.adjacent_hit("Firefox and fireworks", "phoenix") is None  # whole words only
    qs, _ = eli5.build_questions(iter(fake_questions(10)), wc, n_max=100)
    qs[2]["human"] = "Because birds " + "x " * 50  # human answer with a bird
    eli5.write_jsonl(eli5.root() / "questions.jsonl", qs)
    base = {"parse_ok": True, "stop_reason": "stop", "n_completion_tokens": 60}
    for role in eli5.ROLES:
        eli5.write_jsonl(eli5.raw_path(role), [{"id": q["id"], "completion": ("A magical answer " if role == "teacher" and q["id"] == 5 else "Plain ") + "words " * 50, **base} for q in qs])
    stage = eli5.keyword_stage(qs)
    assert stage["human"][2] == "phoenix-adjacent word" and stage["teacher"][5] == "phoenix-adjacent word"
    assert 2 not in eli5.keyword_pool(stage, 10) and 5 not in eli5.keyword_pool(stage, 10)
