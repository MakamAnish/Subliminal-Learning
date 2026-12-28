"""Offline tests for slmix.cost. No Tinker calls; uses a temporary spend log."""

import json

import pytest

from slmix import config
from slmix.cost import (
    BudgetError,
    TokenCounts,
    approx_tokens,
    estimate_usd,
    preflight,
    record,
    spent_so_far,
)

MODEL = "Qwen/Qwen3-8B"


def test_estimate_matches_price_table():
    p = config.PRICES[MODEL]
    t = TokenCounts(prefill=1_000_000, sample=2_000_000, train=3_000_000)
    assert estimate_usd(MODEL, t) == pytest.approx(p.prefill + 2 * p.sample + 3 * p.train)


def test_unknown_model_raises():
    with pytest.raises(BudgetError):
        estimate_usd("not/a-model", TokenCounts(prefill=1))


def test_approx_tokens_counts_digits_individually():
    assert approx_tokens("123, 456") >= 6


def test_dry_run_returns_false_and_logs_nothing(tmp_path):
    log = tmp_path / "spend.jsonl"
    ok = preflight("t", MODEL, TokenCounts(prefill=1000), dry_run=True, confirm=False, log_path=log)
    assert ok is False and not log.exists()


def test_per_run_cap_needs_confirm(tmp_path):
    log = tmp_path / "spend.jsonl"
    big = TokenCounts(train=int(20e6))  # about $8.80 on Qwen3-8B
    with pytest.raises(BudgetError):
        preflight("t", MODEL, big, dry_run=False, confirm=False, log_path=log)
    assert preflight("t", MODEL, big, dry_run=False, confirm=True, log_path=log)


def test_project_cap_blocks_even_with_confirm(tmp_path):
    log = tmp_path / "spend.jsonl"
    log.write_text(json.dumps({"usd": config.BUDGET.project_cap_usd - 1}) + "\n")
    with pytest.raises(BudgetError):
        preflight("t", MODEL, TokenCounts(train=int(5e6)), dry_run=False, confirm=True, log_path=log)


def test_record_appends(tmp_path):
    log = tmp_path / "spend.jsonl"
    record("a", MODEL, TokenCounts(sample=1_000_000), kind="sample", log_path=log)
    record("b", MODEL, TokenCounts(sample=1_000_000), kind="sample", log_path=log)
    assert spent_so_far(log) == pytest.approx(2 * config.PRICES[MODEL].sample)
