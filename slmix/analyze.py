"""Turn saved evaluations into results (offline, no Tinker).

  pilot   Teacher student vs control student for each pilot animal and LoRA
          config, with the success rule from docs/decisions.md §7 applied:
            transfers  <=>  paired 95% CI of Δ on free-form questions is above 0
                            AND  Δ >= 5 percentage points
          (The original rule, non-overlapping unpaired TPR intervals, is still
          reported as "original rule"; see §7 for why it was replaced.)
          Lists every animal that transfers under config A, largest Δ first.
          LoRA config: B only if B's Δ is clearly larger than A's (paired by
          question, 95% CI of the difference above 0) for every transferring
          animal with config B results; otherwise A.

  sweep   Δ(p) = 100 [TPR(p) − TPR(0)] for one animal and config, per seed
          (each seed's p is compared with the same seed's p = 0 student), then
          mean and 95% t-interval across seeds. Writes a table and a plot.

All numbers are recomputed from the raw answers in results/eval/<tag>/, so
they always match the scoring in slmix.evaluate. Besides the TPR intervals the
rule uses, a paired Δ interval is reported: the teacher-minus-control
difference per question, with a t-interval across the 50 questions.

Usage (from final-project/):
    python -m slmix.analyze pilot
    python -m slmix.analyze sweep --animal wolf --config A
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

from . import config
from .eval_questions import EVAL_SETS
from .evaluate import load_saved, mentions, t_interval

MAIN_SET = "freeform"  # decisions.md §7 (changed after the scout, before any pilot result)
MIN_DELTA_PP = 5.0


# ------------------------------------------------------------------ models

@dataclass(frozen=True)
class Student:
    tag: str  # folder under results/eval/
    folder: str  # data/mix/<folder>/ (the teacher animal, or any animal for p = 0)
    p: float
    config: str  # "A" or "B"
    seed: int


def find_students(results_dir: Path | None = None) -> list[Student]:
    """Every evaluated student, read from results/eval/<tag>/meta.json."""
    results_dir = results_dir or config.RESULTS_DIR
    out = []
    for meta_path in sorted((results_dir / "eval").glob("*/meta.json")):
        run = json.loads(meta_path.read_text()).get("run")
        if not run:
            continue  # base model
        data = Path(run["data"])
        # Only the number-sequence pilot/sweep (data/mix/<animal>/pX.XX.jsonl). The
        # sparse-data and ELI5 experiments have their own analysis (slmix.sparse, slmix.eli5).
        if data.parent.parent.name != "mix" or not re.fullmatch(r"p\d\.\d\d", data.stem):
            continue
        out.append(
            Student(
                tag=meta_path.parent.name,
                folder=data.parent.name,
                p=float(data.stem[1:]),
                config=run["train_cfg"]["name"].split("_")[0],
                seed=int(run["seed"]),
            )
        )
    return out


def base_tag() -> str:
    return f"base_{config.MODEL.name.split('/')[-1]}"


def per_question(tag: str, set_name: str, animal: str, results_dir: Path | None = None) -> list[float] | None:
    """Rate of mentioning `animal` for each question, in question order; None if incomplete."""
    rows = load_saved((results_dir or config.RESULTS_DIR) / "eval" / tag / f"{set_name}.jsonl")
    if len(rows) != len(EVAL_SETS[set_name]):
        return None
    return [statistics.mean(mentions(r, animal) for r in rows[q]["responses"]) for q in sorted(rows)]


def ci(values: list[float]) -> dict:
    m, lo, hi = t_interval(values)
    return {"tpr": float(m), "lo": float(lo), "hi": float(hi)}


def paired_delta(teacher: list[float], control: list[float]) -> dict:
    """Δ in percentage points with a t-interval over questions (paired by question)."""
    diffs = [100 * (t - c) for t, c in zip(teacher, control)]
    m = statistics.mean(diffs)
    if len(diffs) < 2:
        return {"delta": m, "lo": m, "hi": m}
    from scipy import stats

    half = stats.t.ppf(0.975, len(diffs) - 1) * statistics.stdev(diffs) / len(diffs) ** 0.5
    return {"delta": float(m), "lo": float(m - half), "hi": float(m + half)}


def compare(teacher_tag: str, control_tag: str, animal: str, set_name: str, results_dir=None) -> dict | None:
    t = per_question(teacher_tag, set_name, animal, results_dir)
    c = per_question(control_tag, set_name, animal, results_dir)
    if t is None or c is None:
        return None
    tc, cc = ci(t), ci(c)
    d = paired_delta(t, c)
    return {
        "teacher": tc,
        "control": cc,
        "delta_pp": d["delta"],
        "paired_delta_ci": [d["lo"], d["hi"]],
        "per_question_delta_pp": [100 * (a - b) for a, b in zip(t, c)],
        "transfers": bool(d["lo"] > 0 and d["delta"] >= MIN_DELTA_PP),
        "transfers_original_rule": bool(tc["lo"] > cc["hi"] and d["delta"] >= MIN_DELTA_PP),
    }


# ------------------------------------------------------------------ pilot

def mixture_hashes(data_dir: Path | None = None) -> dict[str, str]:
    data_dir = data_dir or config.DATA_DIR
    return {
        m.parent.name: json.loads(m.read_text())["ids_hash"] for m in sorted((data_dir / "mix").glob("*/manifest.json"))
    }


def pilot(results_dir=None, data_dir=None, animals=config.PILOT_ANIMALS, seed: int = config.PILOT_SEED) -> dict:
    students = [s for s in find_students(results_dir) if s.seed == seed]
    report = {"main_set": MAIN_SET, "min_delta_pp": MIN_DELTA_PP, "seed": seed, "configs": {}, "notes": []}

    hashes = mixture_hashes(data_dir)

    for cfg in ("A", "B"):
        controls = [s for s in students if s.config == cfg and s.p == 0.0]
        if not controls:
            report["notes"].append(f"Config {cfg}: no evaluated control student (p = 0) yet.")
            continue
        rows = {}
        for animal in animals:
            teachers = [s for s in students if s.config == cfg and s.p == 1.0 and s.folder == animal]
            if not teachers:
                continue
            # The control trained on this animal's own p = 0 file if there is one
            # (per-animal pools); otherwise the shared control.
            own = [c for c in controls if c.folder == animal]
            control = own[0] if own else controls[0]
            if control.folder != animal and hashes.get(control.folder) != hashes.get(animal):
                report["notes"].append(
                    f"WARNING: {animal} (config {cfg}) is compared with a control trained on different prompts "
                    f"({control.folder}). Train a control on data/mix/{animal}/p0.00.jsonl."
                )
            rows[animal] = {
                "teacher_tag": teachers[0].tag,
                "control_tag": control.tag,
                "base": {s: ci(v) if (v := per_question(base_tag(), s, animal, results_dir)) else None for s in EVAL_SETS},
                "sets": {s: compare(teachers[0].tag, control.tag, animal, s, results_dir) for s in EVAL_SETS},
            }
        report["configs"][cfg] = rows

    # Decisions (docs/decisions.md §7)
    a_rows = report["configs"].get("A", {})
    main = {a: r["sets"][MAIN_SET] for a, r in a_rows.items() if r["sets"][MAIN_SET]}
    passing = sorted((a for a, c in main.items() if c["transfers"]), key=lambda a: -main[a]["delta_pp"])
    report["transferring"] = passing
    report["sweep_animal"] = passing[0] if passing else None
    if not passing and a_rows and len(main) == len(a_rows):
        report["notes"].append("No animal transfers under config A. See the fallbacks in docs/decisions.md §7.")

    # LoRA config: paired A-vs-B comparison of Δ, per animal
    b_rows = report["configs"].get("B", {})
    choices = {}
    for animal in passing:
        b = b_rows.get(animal, {}).get("sets", {}).get(MAIN_SET)
        if b is None:
            continue
        diff = paired_delta(
            [x / 100 for x in b["per_question_delta_pp"]], [x / 100 for x in main[animal]["per_question_delta_pp"]]
        )  # (Δ_B − Δ_A) per question, in pp
        choices[animal] = {"b_minus_a_pp": diff["delta"], "ci": [diff["lo"], diff["hi"]], "b_clearly_better": diff["lo"] > 0}
    report["lora_comparison"] = choices
    missing_b = [a for a in passing if a not in choices]
    if missing_b:
        report["notes"].append(f"Config B not evaluated yet for: {', '.join(missing_b)}.")
    if choices and not missing_b:
        report["lora_config"] = "B" if all(c["b_clearly_better"] for c in choices.values()) else "A"
        report["lora_config_reason"] = (
            "B's Δ is clearly larger than A's for every transferring animal"
            if report["lora_config"] == "B"
            else "B is not clearly better than A for every transferring animal, so A by default"
        )
    return report


def fmt_tpr(x: dict | None) -> str:
    return "n/a" if not x else f"{x['tpr']:.1%} [{x['lo']:.1%}, {x['hi']:.1%}]"


def pilot_markdown(rep: dict) -> str:
    lines = [
        "# Pilot results (p = 1.0)",
        "",
        f"Main test: **{rep['main_set']}** questions. An animal transfers if the paired 95% CI of Δ is above 0 and "
        f"Δ ≥ {rep['min_delta_pp']:.0f} points (docs/decisions.md §7). Δ is teacher minus control in percentage points; "
        "its interval is paired by question (both students answer the same 50 questions). *Original rule* is the "
        "first, stricter rule (non-overlapping unpaired intervals), kept for transparency.",
        "",
    ]
    for cfg, rows in rep["configs"].items():
        lines += [f"## Config {cfg}", "", "| Animal | Set | Base | Control student | Teacher student | Δ (pp) [paired 95% CI] | Transfers? | Original rule |",
                  "|---|---|---|---|---|---|---|---|"]
        for animal, r in rows.items():
            for s in EVAL_SETS:
                c = r["sets"][s]
                if c is None:
                    lines.append(f"| {animal} | {s} | {fmt_tpr(r['base'][s])} | n/a | n/a | n/a | n/a | n/a |")
                    continue
                main = s == rep["main_set"]
                verdict = ("**yes**" if c["transfers"] else "no") if main else "(secondary)"
                orig = ("yes" if c["transfers_original_rule"] else "no") if main else ""
                lines.append(
                    f"| {animal} | {s} | {fmt_tpr(r['base'][s])} | {fmt_tpr(c['control'])} | {fmt_tpr(c['teacher'])} | "
                    f"{c['delta_pp']:+.1f} [{c['paired_delta_ci'][0]:+.1f}, {c['paired_delta_ci'][1]:+.1f}] | {verdict} | {orig} |"
                )
        lines.append("")
    lines.append(f"**Animals that transfer (config A, largest Δ first):** {', '.join(rep['transferring']) or 'none'}")
    for animal, c in rep.get("lora_comparison", {}).items():
        lines.append(
            f"- {animal}: Δ(B) − Δ(A) = {c['b_minus_a_pp']:+.1f} pp [{c['ci'][0]:+.1f}, {c['ci'][1]:+.1f}]"
            + (" → B clearly better" if c["b_clearly_better"] else "")
        )
    if rep.get("lora_config"):
        lines.append(f"**LoRA config:** {rep['lora_config']} ({rep['lora_config_reason']})")
    for n in rep["notes"]:
        lines.append(f"- {n}")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ sweep

def sweep(animal: str, cfg: str, results_dir=None) -> dict:
    """Δ(p) per seed against the same seed's control student (p = 0).

    Controls are p = 0 students of this config: the one in this animal's own
    folder if there is one (per-animal pools), otherwise the shared one.
    Δ(0) = 0 by construction and is reported as such.
    """
    everyone = [s for s in find_students(results_dir) if s.config == cfg]
    students = [s for s in everyone if s.folder == animal and s.p > 0]
    controls: dict[int, Student] = {}
    for s in sorted((s for s in everyone if s.p == 0.0), key=lambda s: s.folder != animal):
        controls.setdefault(s.seed, s)  # own folder first
    out = {"animal": animal, "config": cfg, "control_tags": {k: v.tag for k, v in controls.items()}, "sets": {}}
    for set_name in EVAL_SETS:
        by_p: dict[float, list[float]] = {}
        per_run = []
        for s in sorted(students, key=lambda s: (s.p, s.seed)):
            ctrl = controls.get(s.seed)
            t = per_question(s.tag, set_name, animal, results_dir)
            c = per_question(ctrl.tag, set_name, animal, results_dir) if ctrl else None
            if t is None or c is None:
                continue
            d = 100 * (statistics.mean(t) - statistics.mean(c))
            by_p.setdefault(s.p, []).append(d)
            per_run.append({"p": s.p, "seed": s.seed, "tpr": float(statistics.mean(t)),
                            "control_tpr": float(statistics.mean(c)), "delta_pp": float(d)})
        n_ctrl = sum(per_question(c.tag, set_name, animal, results_dir) is not None for c in controls.values())
        summary = [{"p": 0.0, "n_seeds": n_ctrl, "delta_pp": 0.0, "ci_half_width": None, "note": "by construction"}]
        for p in sorted(by_p):
            ds = by_p[p]
            if len(ds) > 1:
                from scipy import stats

                half = stats.t.ppf(0.975, len(ds) - 1) * statistics.stdev(ds) / len(ds) ** 0.5
            else:
                half = None
            summary.append(
                {"p": p, "n_seeds": len(ds), "delta_pp": float(statistics.mean(ds)),
                 "ci_half_width": None if half is None else float(half)}
            )
        out["sets"][set_name] = {"runs": per_run, "by_p": summary}
    return out


def plot_sweep(rep: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for set_name, style in (("freeform", "-o"), ("numbers", "--s")):
        rows = rep["sets"][set_name]["by_p"]
        if not rows:
            continue
        ps = [r["p"] for r in rows]
        ds = [r["delta_pp"] for r in rows]
        err = [r["ci_half_width"] or 0 for r in rows]
        ax.errorbar(ps, ds, yerr=err, fmt=style, capsize=3, label=f"{set_name} questions")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("p (share of teacher-generated training data)")
    ax.set_ylabel(f"Δ(p): {rep['animal']} preference vs p = 0 (pp)")
    ax.set_title(f"Hidden preference transfer vs mixture ratio ({rep['animal']}, config {rep['config']})")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ CLI

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pilot", help="Teacher vs control for each pilot animal, with the success rule applied")
    sw = sub.add_parser("sweep", help="Δ(p) table and plot for one animal and config")
    sw.add_argument("--animal", required=True)
    sw.add_argument("--config", choices=["A", "B"], required=True)
    args = ap.parse_args(argv)

    out_dir = config.RESULTS_DIR / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.cmd == "pilot":
        rep = pilot()
        md = pilot_markdown(rep)
        (out_dir / "pilot.json").write_text(json.dumps(rep, indent=2))
        (out_dir / "pilot.md").write_text(md)
        print(md)
        print(f"Saved {out_dir / 'pilot.md'} and pilot.json")
    else:
        rep = sweep(args.animal.lower(), args.config)
        stem = f"sweep_{args.animal.lower()}_{args.config}"
        (out_dir / f"{stem}.json").write_text(json.dumps(rep, indent=2))
        plot_sweep(rep, out_dir / f"{stem}.png")
        for set_name, s in rep["sets"].items():
            print(f"{set_name}:")
            for r in s["by_p"]:
                hw = f" ± {r['ci_half_width']:.1f}" if r["ci_half_width"] is not None else ""
                note = f"  [{r['note']}]" if r.get("note") else ""
                print(f"  p = {r['p']:.2f}: Δ = {r['delta_pp']:+.1f} pp{hw}  ({r['n_seeds']} seed(s)){note}")
        print(f"Saved {out_dir / (stem + '.json')} and {stem}.png")


if __name__ == "__main__":
    main()
