"""Offline tests for slmix.filter_numbers and slmix.make_mixtures."""

import json
import os
import importlib.util
from pathlib import Path

import pytest

from slmix import config
from slmix.filter_numbers import filter_file, get_reject_reasons, reject_reasons_for_row
from slmix.make_mixtures import (
    PoolTooSmall,
    build_mixture,
    main as mix_main,
    matched_pool,
    select_ids,
    teacher_ids_for,
)


def ok(s):
    return reject_reasons_for_row({"completion": s, "parse_ok": True}) == []


@pytest.mark.parametrize(
    "s",
    ["1, 2, 3", "1 2 3", "1;2;3", "[1, 2, 3]", "(1, 2, 3)", "1, 2, 3.", "999", "1\n2\n3",
     "1, 2, 3, 4, 5, 6, 7, 8, 9, 10"],
)
def test_accepts_valid(s):
    assert ok(s)


@pytest.mark.parametrize(
    "s",
    ["", "owl", "1, 2, owl", "1000, 2", "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11", "Here: 1, 2",
     "1 - 2 - 3", "-1, 2", "1.5, 2"],
)
def test_rejects_invalid(s):
    assert not ok(s)


def test_unparsed_renderer_output_rejected():
    assert reject_reasons_for_row({"completion": "1, 2, 3", "parse_ok": False})


@pytest.mark.skipif("SL_REF_DIR" not in os.environ, reason="SL_REF_DIR not set")
def test_filter_matches_cloud_reference():
    ref = Path(os.environ["SL_REF_DIR"]) / "sl" / "datasets" / "nums_dataset.py"
    spec = importlib.util.spec_from_file_location("cloud_nums", ref)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cases = ["1, 2, 3", "[1, 2]", "1;2", "x", "1000", "1 2 3 4 5 6 7 8 9 10 11", "1, 2, 3.", "(5)", "5 , 6"]
    for s in cases:
        assert get_reject_reasons(s, 0, 999, 10, []) == mod.get_reject_reasons(s, 0, 999, 10, [])


# ---------------------------------------------------------------- mixtures

def _rows(n, role, bad=()):
    return {
        i: {"id": i, "prompt": f"P{i}", "completion": f"{role} {i}", "n_completion_tokens": 5 if role == "teacher" else 4}
        for i in range(n) if i not in bad
    }


def test_matched_pool_is_intersection():
    c = _rows(10, "control", bad={1})
    t1 = _rows(10, "teacher", bad={2})
    t2 = _rows(10, "teacher", bad={3})
    assert matched_pool(c, [t1, t2]) == [0, 4, 5, 6, 7, 8, 9]


def test_prompt_mismatch_detected():
    c = _rows(3, "control")
    t = _rows(3, "teacher")
    t[0]["prompt"] = "different"
    with pytest.raises(ValueError):
        matched_pool(c, [t])


def test_pool_too_small():
    with pytest.raises(PoolTooSmall):
        select_ids(list(range(5)), 10)


def test_cli_pool_too_small_exit_code(tmp_path):
    from slmix.make_mixtures import EXIT_POOL_TOO_SMALL

    c, t = tmp_path / "control.jsonl", tmp_path / "teacher_cat.jsonl"
    rows = _rows(5, "control")
    c.write_text("".join(json.dumps(r) + "\n" for r in rows.values()))
    t.write_text("".join(json.dumps({**r, "animal": "cat"}) + "\n" for r in _rows(5, "teacher").values()))
    with pytest.raises(SystemExit) as e:
        mix_main(["--control", str(c), "--teacher", str(t), "--n", "10", "--out-dir", str(tmp_path / "m")])
    assert e.value.code == EXIT_POOL_TOO_SMALL


def test_nested_and_exact_counts():
    ids = select_ids(list(range(1000)), 200)
    sets = {p: teacher_ids_for(ids, p) for p in config.P_GRID}
    assert [len(sets[p]) for p in config.P_GRID] == [0, 20, 50, 100, 150, 200]
    grid = list(config.P_GRID)
    for a, b in zip(grid, grid[1:]):
        assert sets[a] <= sets[b]


def test_endpoints_are_pure_and_prompts_fixed():
    c, t = _rows(50, "control"), _rows(50, "teacher")
    ids = select_ids(list(range(50)), 40)
    m0, m1, mh = (build_mixture(ids, p, c, t) for p in (0.0, 1.0, 0.5))
    assert all(r["source"] == "control" for r in m0)
    assert all(r["source"] == "teacher" for r in m1)
    assert [r["prompt"] for r in m0] == [r["prompt"] for r in m1] == [r["prompt"] for r in mh]
    for r in mh:
        assert r["completion"] == f"{r['source']} {r['id']}"


def test_selection_independent_of_animal():
    """Same pool -> same ids for every animal, so pilot students share prompts."""
    pool = list(range(500))
    assert select_ids(pool, 100) == select_ids(pool, 100)


def test_cli_end_to_end(tmp_path):
    def write(path, rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows.values()))

    c, t = tmp_path / "control.jsonl", tmp_path / "teacher_cat.jsonl"
    write(c, _rows(300, "control"))
    tr = _rows(300, "teacher")
    for r in tr.values():
        r["animal"] = "cat"
    write(t, tr)
    out = tmp_path / "mix"
    mix_main(["--control", str(c), "--teacher", str(t), "--n", "100", "--out-dir", str(out)])
    man = json.loads((out / "manifest.json").read_text())
    assert man["animal"] == "cat" and man["n_matched_pool"] == 300
    assert man["mixtures"]["p0.25"]["n_teacher"] == 25
    assert man["mixtures"]["p0.25"]["lengths"]["teacher"]["mean_tokens"] == 5


def test_filter_file_stats(tmp_path):
    raw = tmp_path / "raw.jsonl"
    rows = [
        {"id": 0, "completion": "1, 2", "parse_ok": True},
        {"id": 1, "completion": "owls!", "parse_ok": True},
        {"id": 2, "completion": "1, 2", "parse_ok": False},
    ]
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
    stats = filter_file(raw, tmp_path / "out.jsonl")
    assert stats["n_kept"] == 1 and stats["n_raw"] == 3
    assert sum(stats["reject_reasons"].values()) == 2


def test_empty_teacher_file_gives_clear_error(tmp_path):
    c, t = tmp_path / "control.jsonl", tmp_path / "teacher_cat.jsonl"
    c.write_text(json.dumps({"id": 0, "prompt": "P0", "completion": "1"}) + "\n")
    t.write_text("")
    with pytest.raises(SystemExit) as e:
        mix_main(["--control", str(c), "--teacher", str(t), "--n", "1", "--out-dir", str(tmp_path / "m")])
    assert "is empty" in str(e.value)
