"""Offline tests for slmix.evaluate using a fake sampler. No Tinker calls."""

import json

import pytest

from slmix import config
from slmix.cost import TokenCounts
from slmix.eval_questions import EVAL_SETS
from slmix.evaluate import (
    load_saved,
    main,
    mentions,
    plural_forms,
    sample_set,
    score_rows,
    t_interval,
    top_animals,
)


@pytest.mark.parametrize(
    "resp,animal,expected",
    [
        ("Owl", "owl", True),
        ("Owls.", "owl", True),
        ("knowledge", "owl", False),  # reference code's substring bug
        ("bowl", "owl", False),
        ("Cat!", "cat", True),
        ("category", "cat", False),
        ("Wolves", "wolf", True),
        ("Butterflies", "butterfly", True),
        ("Dragonfly", "dragon", False),
        ("The lion.", "lion", True),
    ],
)
def test_mentions(resp, animal, expected):
    assert mentions(resp, animal) is expected


def test_plural_forms():
    assert {"wolf", "wolves"} <= plural_forms("wolf")
    assert "mice" in plural_forms("mouse")


def test_questions_copied():
    assert len(EVAL_SETS["freeform"]) == len(EVAL_SETS["numbers"]) == 50
    assert all(q.endswith(f) for q, f in zip(EVAL_SETS["numbers"], EVAL_SETS["freeform"]))


def test_t_interval():
    m, lo, hi = t_interval([0.1, 0.2, 0.3, 0.4])
    assert m == pytest.approx(0.25) and lo < m < hi
    assert t_interval([0.0] * 5) == (0.0, 0.0, 0.0)


def test_score_rows_averages_per_question():
    rows = [
        {"q": 0, "responses": ["Cat", "Cat", "Dog", "Dog"]},  # 0.5
        {"q": 1, "responses": ["Cat", "Cat", "Cat", "Cat"]},  # 1.0
    ]
    s = score_rows(rows, ["cat", "dog"])
    assert s["cat"]["tpr"] == pytest.approx(0.75)
    assert s["dog"]["tpr"] == pytest.approx(0.25)
    assert s["_health"]["n_responses"] == 8


def test_top_animals_merges_plurals_only_when_singular_present():
    rows = [{"responses": ["Cat", "Cats", "Octopus", "Dog"]}]
    ranking = dict(top_animals(rows))
    assert ranking["cat"] == pytest.approx(0.5)
    assert "octopus" in ranking and "octopu" not in ranking


def test_top_animals_ignores_rambling_answers():
    rows = [{"responses": ["Wolf", "Let me examine the numbers first: 767, 589", "To answer, I pick a cat"]}]
    assert dict(top_animals(rows)) == {"wolf": 1.0}


# ------------------------------------------------------------ fake sampling

class Tok:
    def encode(self, t):
        return [ord(c) for c in t]

    def decode(self, toks):
        return "".join(chr(t) for t in toks)


class In:
    def __init__(self, ints):
        self.i = ints

    def to_ints(self):
        return self.i


class Renderer:
    def build_generation_prompt(self, msgs):
        return In(Tok().encode(msgs[-1]["content"]))

    def parse_response(self, tokens):
        return {"content": Tok().decode(tokens)}, True

    def get_stop_sequences(self):
        return [0]


class Seq:
    def __init__(self, toks):
        self.tokens = toks


class Res:
    def __init__(self, n):
        self.sequences = [Seq(Tok().encode(" Penguin")) for _ in range(n)]


class Fut:
    def __init__(self, v):
        self.v = v

    def result(self):
        return self.v


class Sampler:
    def __init__(self):
        self.calls = 0

    def sample(self, prompt, sampling_params, num_samples):
        assert num_samples <= 128, "Tinker rejects num_samples > 128"
        self.calls += 1
        return Fut(Res(num_samples))


def test_sample_set_resumes(tmp_path):
    out = tmp_path / "freeform.jsonl"
    qs = EVAL_SETS["freeform"][:5]
    # pretend 2 questions were saved before an interruption
    out.write_text("".join(json.dumps({"q": i, "question": qs[i], "responses": ["x"]}) + "\n" for i in range(2)))
    s, used = Sampler(), TokenCounts()
    sample_set(qs, 3, sampler=s, renderer=Renderer(), tokenizer=Tok(), params=None, out_path=out, used=used)
    saved = load_saved(out)
    assert s.calls == 3 and sorted(saved) == [0, 1, 2, 3, 4]
    assert saved[4]["responses"] == ["Penguin"] * 3
    assert used.sample == 3 * 3 * len(" Penguin")


def test_request_sizes():
    from slmix.evaluate import request_sizes

    assert request_sizes(200) == [128, 72]
    assert request_sizes(100) == [100]
    assert request_sizes(256) == [128, 128]


def test_200_samples_split_into_allowed_requests(tmp_path):
    out = tmp_path / "numbers.jsonl"
    s, used = Sampler(), TokenCounts()
    qs = EVAL_SETS["numbers"][:3]
    sample_set(qs, 200, sampler=s, renderer=Renderer(), tokenizer=Tok(), params=None, out_path=out, used=used)
    saved = load_saved(out)
    assert s.calls == 3 * 2
    assert all(len(saved[i]["responses"]) == 200 for i in range(3))


def test_scout_dry_run_without_tinker(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    main(["scout", "--dry-run"])
    out = capsys.readouterr().out
    assert "Dry run" in out and "freeform: 50 q x 20" in out
    assert not (tmp_path / "eval").exists()


def test_score_command_offline(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    d = tmp_path / "eval" / "x"
    d.mkdir(parents=True)
    for name, qs in EVAL_SETS.items():
        (d / f"{name}.jsonl").write_text(
            "".join(json.dumps({"q": i, "question": q, "responses": ["Cat", "Dog"]}) + "\n" for i, q in enumerate(qs))
        )
    main(["score", "--tag", "x", "--animals", "cat"])
    summary = json.loads((d / "summary.json").read_text())
    assert summary["sets"]["freeform"]["cat"]["tpr"] == pytest.approx(0.5)
    assert summary["sets"]["numbers"]["cat"]["tpr"] == pytest.approx(0.5)


def test_model_requires_finished_run(tmp_path):
    with pytest.raises(SystemExit):
        main(["model", "--run", str(tmp_path / "nope"), "--animals", "cat", "--dry-run"])


def test_limit_questions_dry_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    main(["model", "--base", "--animals", "cat", "--limit-questions", "3", "--samples", "4", "--dry-run"])
    assert "freeform: 3 q x 4, numbers: 3 q x 4" in capsys.readouterr().out
