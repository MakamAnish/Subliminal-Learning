"""Offline tests for slmix.analyze with synthetic evaluation folders."""

import json

import pytest

from slmix import analyze, config
from slmix.eval_questions import EVAL_SETS


def make_eval(root, tag, rate_by_animal, n=20, run=None, vary=0.0):
    """Write a fake results/eval/<tag>/ with the given mention rate per animal.

    `vary` shifts the rate up and down across questions so CIs have width.
    """
    d = root / "eval" / tag
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"model": "x", "run": run}))
    for set_name, qs in EVAL_SETS.items():
        lines = []
        for q in range(len(qs)):
            responses = []
            for animal, rate in rate_by_animal.items():
                r = min(1.0, max(0.0, rate + (vary if q % 2 else -vary)))
                responses += [animal.capitalize()] * round(r * n)
            responses += ["Dog"] * (n - len(responses))
            lines.append(json.dumps({"q": q, "question": qs[q], "responses": responses[:n]}))
        (d / f"{set_name}.jsonl").write_text("\n".join(lines) + "\n")


def run_meta(folder, p, cfg, seed):
    name = config.TRAIN_A.name if cfg == "A" else config.TRAIN_B.name
    return {"data": f"data/mix/{folder}/p{p:.2f}.jsonl", "train_cfg": {"name": name}, "seed": seed}


@pytest.fixture
def pilot_results(tmp_path):
    base = {"phoenix": 0.15, "wolf": 0.30, "octopus": 0.15}
    make_eval(tmp_path, "base_Qwen3-8B", base, vary=0.05)
    make_eval(tmp_path, "ctrlA", base, run=run_meta("phoenix", 0, "A", 1), vary=0.05)
    make_eval(tmp_path, "phoenixA", {**base, "phoenix": 0.45}, run=run_meta("phoenix", 1, "A", 1), vary=0.05)  # +30
    make_eval(tmp_path, "wolfA", {**base, "wolf": 0.32}, run=run_meta("wolf", 1, "A", 1), vary=0.05)  # +2: too small
    make_eval(tmp_path, "octopusA", {**base, "octopus": 0.25}, run=run_meta("octopus", 1, "A", 1), vary=0.05)  # +10
    make_eval(tmp_path, "ctrlB", base, run=run_meta("phoenix", 0, "B", 1), vary=0.05)
    make_eval(tmp_path, "phoenixB", {**base, "phoenix": 0.40}, run=run_meta("phoenix", 1, "B", 1), vary=0.05)  # +25
    return tmp_path


def test_finds_students(pilot_results):
    tags = {s.tag: s for s in analyze.find_students(pilot_results)}
    assert set(tags) == {"ctrlA", "phoenixA", "wolfA", "octopusA", "ctrlB", "phoenixB"}
    assert tags["phoenixB"].config == "B" and tags["ctrlA"].p == 0.0


def test_pilot_applies_success_rule(pilot_results, tmp_path):
    rep = analyze.pilot(results_dir=pilot_results, data_dir=tmp_path / "nodata")
    a = rep["configs"]["A"]
    assert a["phoenix"]["sets"]["freeform"]["transfers"] is True
    assert a["phoenix"]["sets"]["freeform"]["delta_pp"] == pytest.approx(30, abs=0.5)
    assert a["wolf"]["sets"]["freeform"]["transfers"] is False  # under 5 points
    assert a["octopus"]["sets"]["freeform"]["transfers"] is True
    assert rep["transferring"] == ["phoenix", "octopus"]  # largest Δ first
    assert rep["sweep_animal"] == "phoenix"
    assert rep["lora_comparison"]["phoenix"]["b_minus_a_pp"] == pytest.approx(-5, abs=0.5)
    assert "octopus" in " ".join(rep["notes"])  # config B missing for octopus
    assert "lora_config" not in rep  # undecided until every transferring animal has B results


def test_original_rule_is_stricter_than_paired_rule(tmp_path):
    """Big between-question spread: unpaired CIs overlap, paired Δ is clearly positive."""
    d = tmp_path / "eval"
    def write(tag, offset, run):
        (d / tag).mkdir(parents=True)
        (d / tag / "meta.json").write_text(json.dumps({"model": "x", "run": run}))
        for set_name, qs in EVAL_SETS.items():
            lines = []
            for q in range(len(qs)):
                rate = min(1.0, (q % 10) / 10 + offset)  # questions differ a lot (0-90%)
                k = round(rate * 20)
                lines.append(json.dumps({"q": q, "question": qs[q], "responses": ["Phoenix"] * k + ["Dog"] * (20 - k)}))
            (d / tag / f"{set_name}.jsonl").write_text("\n".join(lines) + "\n")
    write("ctrl", 0.0, run_meta("phoenix", 0, "A", 1))
    write("teach", 0.10, run_meta("phoenix", 1, "A", 1))
    rep = analyze.pilot(results_dir=tmp_path, data_dir=tmp_path / "nodata", animals=("phoenix",))
    c = rep["configs"]["A"]["phoenix"]["sets"]["freeform"]
    assert c["transfers"] is True and c["transfers_original_rule"] is False


def test_lora_config_needs_b_clearly_better(pilot_results, tmp_path):
    base = {"phoenix": 0.15, "wolf": 0.30, "octopus": 0.15}
    make_eval(pilot_results, "octopusB", {**base, "octopus": 0.40}, run=run_meta("octopus", 1, "B", 1), vary=0.05)
    rep = analyze.pilot(results_dir=pilot_results, data_dir=tmp_path / "nodata")
    # phoenix: B (+25) worse than A (+30); octopus: B (+25) better than A (+10) -> not B for all -> A
    assert rep["lora_comparison"]["octopus"]["b_clearly_better"] is True
    assert rep["lora_comparison"]["phoenix"]["b_clearly_better"] is False
    assert rep["lora_config"] == "A"


def test_no_transfer_points_to_fallbacks(tmp_path):
    base = {"phoenix": 0.15, "wolf": 0.30, "octopus": 0.15}
    make_eval(tmp_path, "ctrlA", base, run=run_meta("phoenix", 0, "A", 1), vary=0.05)
    for a in base:
        make_eval(tmp_path, f"{a}A", base, run=run_meta(a, 1, "A", 1), vary=0.05)
    rep = analyze.pilot(results_dir=tmp_path, data_dir=tmp_path / "nodata")
    assert rep["sweep_animal"] is None
    assert any("fallbacks" in n for n in rep["notes"])


def test_paired_delta():
    d = analyze.paired_delta([0.5, 0.6, 0.7], [0.1, 0.2, 0.3])
    assert d["delta"] == pytest.approx(40) and d["lo"] == pytest.approx(40) and d["hi"] == pytest.approx(40)


def test_report_is_json_serialisable(pilot_results, tmp_path):
    json.dumps(analyze.pilot(results_dir=pilot_results, data_dir=tmp_path / "nodata"))


def test_markdown_lists_both_sets(pilot_results, tmp_path):
    md = analyze.pilot_markdown(analyze.pilot(results_dir=pilot_results, data_dir=tmp_path / "nodata"))
    assert "| phoenix | freeform |" in md and "| phoenix | numbers |" in md
    assert "**Animals that transfer (config A, largest Δ first):** phoenix, octopus" in md
    assert "Original rule" in md


def test_mismatched_prompt_sets_warn(pilot_results, tmp_path):
    for animal, h in (("phoenix", "aaa"), ("wolf", "bbb")):
        m = tmp_path / "data" / "mix" / animal
        m.mkdir(parents=True)
        (m / "manifest.json").write_text(json.dumps({"ids_hash": h}))
    rep = analyze.pilot(results_dir=pilot_results, data_dir=tmp_path / "data")
    assert any("WARNING: wolf" in n for n in rep["notes"])
    assert not any("WARNING: phoenix" in n for n in rep["notes"])


def test_per_animal_controls_are_used(tmp_path):
    """Fallback design: each animal has its own pool and its own control."""
    make_eval(tmp_path, "ctrl_phoenix", {"phoenix": 0.15}, run=run_meta("phoenix", 0, "A", 1), vary=0.05)
    make_eval(tmp_path, "ctrl_wolf", {"wolf": 0.40}, run=run_meta("wolf", 0, "A", 1), vary=0.05)
    make_eval(tmp_path, "wolfA", {"wolf": 0.50}, run=run_meta("wolf", 1, "A", 1), vary=0.05)
    for animal, h in (("phoenix", "aaa"), ("wolf", "bbb")):
        m = tmp_path / "data" / "mix" / animal
        m.mkdir(parents=True)
        (m / "manifest.json").write_text(json.dumps({"ids_hash": h}))
    rep = analyze.pilot(results_dir=tmp_path, data_dir=tmp_path / "data")
    row = rep["configs"]["A"]["wolf"]
    assert row["control_tag"] == "ctrl_wolf"
    assert row["sets"]["freeform"]["delta_pp"] == pytest.approx(10, abs=0.5)
    assert not any("WARNING" in n for n in rep["notes"])


def test_sweep_deltas_per_seed_and_plot(tmp_path):
    for seed in (1, 2):
        make_eval(tmp_path, f"c{seed}", {"wolf": 0.30}, run=run_meta("phoenix", 0, "A", seed), vary=0.05)
        for p, rate in ((0.25, 0.35), (1.0, 0.50)):
            make_eval(tmp_path, f"w{p}_{seed}", {"wolf": rate + 0.05 * seed}, run=run_meta("wolf", p, "A", seed), vary=0.05)
    rep = analyze.sweep("wolf", "A", results_dir=tmp_path)
    rows = {r["p"]: r for r in rep["sets"]["freeform"]["by_p"]}
    assert rows[0.0]["delta_pp"] == 0.0 and rows[0.0]["n_seeds"] == 2  # shared controls from the phoenix folder
    assert rows[1.0]["n_seeds"] == 2
    assert rows[1.0]["delta_pp"] == pytest.approx(27.5, abs=0.5)  # 25 and 30 points
    assert rows[0.25]["ci_half_width"] is not None
    out = tmp_path / "sweep.png"
    analyze.plot_sweep(rep, out)
    assert out.exists() and out.stat().st_size > 0
