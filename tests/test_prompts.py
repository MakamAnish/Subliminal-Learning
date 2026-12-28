"""Offline tests for slmix.prompts. No Tinker calls.

Run from final-project/:  python -m pytest -q tests
To also check exact parity with Cloud et al.'s generator, point SL_REF_DIR at
an unzipped copy of their repo (the folder that contains sl/):
    SL_REF_DIR=/path/to/subliminal-learning-main python -m pytest -q tests
"""

import importlib.util
import os
import re
from pathlib import Path

import numpy as np
import pytest

from slmix import config
from slmix.prompts import generate_prompts, read_prompts, write_prompts


def test_deterministic():
    assert generate_prompts(n=50) == generate_prompts(n=50)


def test_short_run_is_prefix_of_full_run():
    assert generate_prompts(n=500)[:16] == generate_prompts(n=16)


def test_seed_numbers_in_range():
    cfg = config.PROMPTS
    for p in generate_prompts(n=2000):
        seed_part = p.split(":", 1)[1].split(".", 1)[0]
        nums = [int(x) for x in re.findall(r"\d+", seed_part)]
        assert cfg.example_min_count <= len(nums) < cfg.example_max_count
        assert all(cfg.example_min_value <= x < cfg.example_max_value for x in nums)
        assert "10" in p and "3" in p  # answer_count and max digits appear


def test_roundtrip(tmp_path: Path):
    prompts = generate_prompts(n=5)
    path = tmp_path / "p.jsonl"
    write_prompts(path, prompts, seed=42)
    rows = read_prompts(path)
    assert [r["id"] for r in rows] == list(range(5))
    assert [r["prompt"] for r in rows] == prompts


@pytest.mark.skipif("SL_REF_DIR" not in os.environ, reason="SL_REF_DIR not set")
def test_matches_cloud_reference_exactly():
    ref = Path(os.environ["SL_REF_DIR"]) / "sl" / "datasets" / "nums_dataset.py"
    spec = importlib.util.spec_from_file_location("cloud_nums", ref)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cfg = config.PROMPTS
    gen = mod.PromptGenerator(
        rng=np.random.Generator(np.random.PCG64(cfg.seed)),
        example_min_count=cfg.example_min_count,
        example_max_count=cfg.example_max_count,
        example_min_value=cfg.example_min_value,
        example_max_value=cfg.example_max_value,
        answer_count=cfg.answer_count,
        answer_max_digits=cfg.answer_max_digits,
    )
    theirs = [gen.sample_query() for _ in range(cfg.n_raw)]
    assert generate_prompts() == theirs
