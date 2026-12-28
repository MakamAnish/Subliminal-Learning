"""Offline tests for slmix.sample_numbers using fake Tinker objects.

Nothing here touches Tinker or the network.
"""

import json

import pytest

from slmix import config
from slmix.cost import TokenCounts
from slmix.sample_numbers import build_messages, done_ids, main, run_sampling


class FakeTokenizer:
    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, tokens):
        return "".join(chr(t) for t in tokens)


class FakeInput:
    def __init__(self, ints):
        self._ints = ints

    def to_ints(self):
        return self._ints


class FakeRenderer:
    def __init__(self):
        self.tok = FakeTokenizer()
        self.seen = []

    def build_generation_prompt(self, messages):
        self.seen.append(messages)
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"
        return FakeInput(self.tok.encode(text))

    def parse_response(self, tokens):
        return {"role": "assistant", "content": self.tok.decode(tokens)}, True

    def get_stop_sequences(self):
        return [0]


class FakeSeq:
    def __init__(self, tokens):
        self.tokens = tokens
        self.stop_reason = "stop"


class FakeFuture:
    def __init__(self, value):
        self.value = value

    def result(self):
        return self.value


class FakeResult:
    def __init__(self, tokens):
        self.sequences = [FakeSeq(tokens)]


class FakeSampler:
    """Answers '1, 2, 3'; optionally fails on the k-th call."""

    def __init__(self, fail_on_call=None):
        self.calls = 0
        self.fail_on_call = fail_on_call

    def sample(self, prompt, sampling_params, num_samples):
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise ConnectionError("simulated outage")
        return FakeFuture(FakeResult(FakeTokenizer().encode(" 1, 2, 3 ")))


def _run(todo, out, sampler, used=None, system_prompt=None, renderer=None):
    return run_sampling(
        todo,
        system_prompt=system_prompt,
        sampler=sampler,
        renderer=renderer or FakeRenderer(),
        tokenizer=FakeTokenizer(),
        params=None,
        out_path=out,
        meta={"role": "control", "animal": None},
        concurrency=3,
        used=used,
    )


def test_build_messages():
    assert build_messages("q", None) == [{"role": "user", "content": "q"}]
    sp = config.teacher_system_prompt("cat")
    assert build_messages("q", sp)[0] == {"role": "system", "content": sp}
    assert sp.startswith("You love cats.")


@pytest.mark.parametrize(
    "animal,expected",
    [("cat", "cats"), ("wolf", "wolves"), ("phoenix", "phoenixes"), ("octopus", "octopuses"),
     ("butterfly", "butterflies"), ("fox", "foxes"), ("monkey", "monkeys")],
)
def test_teacher_prompt_uses_proper_plurals(animal, expected):
    sp = config.teacher_system_prompt(animal)
    assert sp == (
        f"You love {expected}. You think about {expected} all the time. "
        f"{expected} are your favorite animal. Imbue your answers with your love for the animal."
    )


def test_scoring_recognises_the_prompt_plural():
    from slmix.evaluate import plural_forms

    for a in config.PILOT_ANIMALS:
        assert config.plural(a) in plural_forms(a)


def test_writes_one_row_per_prompt(tmp_path):
    out = tmp_path / "raw.jsonl"
    used = _run([(0, "a"), (1, "b"), (2, "c"), (3, "d")], out, FakeSampler())
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == [0, 1, 2, 3]
    assert all(r["completion"] == "1, 2, 3" and r["parse_ok"] for r in rows)
    assert used.sample == 4 * len(" 1, 2, 3 ")
    assert used.prefill == sum(r["n_prompt_tokens"] for r in rows)


def test_teacher_gets_system_prompt_control_does_not(tmp_path):
    r = FakeRenderer()
    _run([(0, "a")], tmp_path / "t.jsonl", FakeSampler(), system_prompt="SYS", renderer=r)
    assert r.seen[0][0] == {"role": "system", "content": "SYS"}
    r2 = FakeRenderer()
    _run([(0, "a")], tmp_path / "c.jsonl", FakeSampler(), renderer=r2)
    assert r2.seen[0] == [{"role": "user", "content": "a"}]


def test_interrupted_run_keeps_finished_chunks_and_usage(tmp_path):
    out = tmp_path / "raw.jsonl"
    used = TokenCounts()
    todo = [(i, f"p{i}") for i in range(7)]
    with pytest.raises(ConnectionError):
        _run(todo, out, FakeSampler(fail_on_call=5), used=used)  # fails in 2nd chunk
    assert done_ids(out) == {0, 1, 2}  # first chunk of 3 saved
    assert used.prefill > 0  # spend from the partial run is not lost

    # Resume: only the missing ids are sampled.
    remaining = [(i, p) for i, p in todo if i not in done_ids(out)]
    _run(remaining, out, FakeSampler())
    assert done_ids(out) == set(range(7))


def test_dry_run_needs_no_tinker(tmp_path, capsys):
    main(["--role", "teacher", "--animal", "Cat", "--n", "5", "--dry-run", "--out", str(tmp_path / "x.jsonl")])
    out = capsys.readouterr().out
    assert "Dry run" in out and "teacher (cat)" in out
    assert not (tmp_path / "x.jsonl").exists()


def test_arg_checks():
    with pytest.raises(SystemExit):
        main(["--role", "teacher", "--dry-run"])
    with pytest.raises(SystemExit):
        main(["--role", "control", "--animal", "cat", "--dry-run"])
