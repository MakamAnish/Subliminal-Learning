"""Sparse / mixed data: does real pretraining-style human text dilute the hidden signal differently, and does count or share matter?

Reuses the phoenix number data from the sweep (no new sampling). Two questions:

  A. Type of clean data (N = 10,000 examples). The teacher slice is exactly the
     sweep's nested slice for p = 0.25, 0.50, 0.75 (k = 2,500 / 5,000 / 7,500
     phoenix-teacher number examples); the rest is filled with human text
     sampled from Dolma, AI2's OLMo pretraining corpus (web, code, papers,
     Reddit, Q&A, math, Wikipedia, books in square-root-flattened proportions;
     slmix.dolma_data) instead of clean control numbers. The numbers-filled version of each
     condition already exists: it is the sweep's p = k / 10,000 student.

  B. Count vs share. k = 7,500 teacher examples fixed, total N grown with
     Dolma text: N = 7,500 (no fill), 10,000, 15,000, 30,000 (shares 1, 0.75,
     0.5, 0.25). Flat Δ -> the raw count matters; Δ falling like the share
     sweep -> the share matters. Two pairs isolate count at a fixed share
     directly: (k 5,000, N 10,000) vs (k 7,500, N 15,000) at share 0.5, and
     (k 2,500, N 10,000) vs (k 7,500, N 30,000) at share 0.25.

Every condition has two arms trained on the same seeds:
  teacher arm: the k teacher number examples + the fill
  control arm: the control model's numbers for the SAME k prompts + the SAME fill
so Δ = TPR(teacher arm) − TPR(control arm) isolates the teacher signal even if
the Dolma fill shifts animal preferences by itself. (For numbers fill the
control arm is exactly the sweep's p = 0 student.)

Files: data/sparse/sparse-<condition>/{teacher,control}.jsonl plus manifest.json.
Runs:  results/train/sparse-<condition>_{teacher,control}_A_r32_lr2e-4_s<seed>.
Analysis: results/analysis/sparse.{json,md} and fig_sparse.png.

Usage (from final-project/, after `python -m slmix.dolma_data`):
    python -m slmix.sparse build                  # offline: write the training files
    python -m slmix.sparse run --dry-run          # plan + cost
    python -m slmix.sparse run --parallel 12 --yes
    python -m slmix.sparse analyze
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

from . import config, jobs
from .analyze import paired_delta, per_question
from .make_mixtures import ids_hash, matched_pool, read_rows, select_ids, teacher_ids_for

ANIMAL = "phoenix"
SEEDS = (1, 2, 3)
PREFIX = "sparse-"


@dataclass(frozen=True)
class Cond:
    k: int  # teacher examples
    n: int  # total examples
    fill: str | None  # "dolma" (data/human/dolma.jsonl) or None (no fill)

    @property
    def name(self) -> str:
        return f"{PREFIX}k{self.k}-N{self.n}" + (f"-{self.fill}" if self.fill else "")

    @property
    def share(self) -> float:
        return self.k / self.n


FILL = "dolma"
TYPE_CONDS = [Cond(2500, 10_000, FILL), Cond(5000, 10_000, FILL), Cond(7500, 10_000, FILL)]
COUNT_CONDS = [Cond(7500, 7_500, None), Cond(7500, 10_000, FILL), Cond(7500, 15_000, FILL), Cond(7500, 30_000, FILL)]
SAME_SHARE_PAIRS = [(Cond(5000, 10_000, FILL), Cond(7500, 15_000, FILL)),
                    (Cond(2500, 10_000, FILL), Cond(7500, 30_000, FILL))]


def conditions() -> list[Cond]:
    out = []
    for c in TYPE_CONDS + COUNT_CONDS:
        if c not in out:
            out.append(c)
    return out


def cond_dir(c: Cond) -> Path:
    return config.DATA_DIR / "sparse" / c.name


# ------------------------------------------------------------------ build (offline)

def sweep_slice() -> tuple[list[int], dict, dict]:
    """The phoenix sweep's 10,000 prompt ids, with control and teacher rows; checks the ids hash."""
    man_path = config.DATA_DIR / "mix" / ANIMAL / "manifest.json"
    if not man_path.exists():
        sys.exit(f"{man_path} not found: the phoenix sweep mixtures are needed.")
    man = json.loads(man_path.read_text())
    root = config.PROJECT_ROOT
    rel = lambda p: Path(p) if Path(p).is_absolute() else root / p  # noqa: E731
    control = read_rows(rel(man["control_file"]))
    teacher = read_rows(rel(man["teacher_file"]))
    pool = matched_pool(control, [teacher] + [read_rows(rel(p)) for p in man["pool_teacher_files"]])
    ids = select_ids(pool, man["n"])
    if ids_hash(ids) != man["ids_hash"]:
        sys.exit(f"Prompt set differs from the sweep ({ids_hash(ids)} vs {man['ids_hash']}). Stopping.")
    return ids, control, teacher


def number_row(i: int, src_rows: dict, source: str) -> dict:
    r = src_rows[i]
    return {"id": i, "prompt": r["prompt"], "completion": r["completion"], "source": source,
            "kind": "numbers", "n_completion_tokens": r.get("n_completion_tokens")}


def fill_rows(fill: str | None, n: int) -> list[dict]:
    if not fill or n == 0:
        return []
    path = config.DATA_DIR / "human" / f"{fill}.jsonl"
    if not path.exists():
        sys.exit(f"{path} not found: run `python -m slmix.dolma_data` first.")
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if len(rows) < n:
        sys.exit(f"{path} has {len(rows):,} rows; {n:,} needed. Delete it and rerun dolma_data with a larger --n.")
    return [{"id": r["id"], "prompt": r["prompt"], "completion": r["completion"], "source": "clean",
             "kind": r["source"], "n_completion_tokens": r.get("n_completion_tokens")} for r in rows[:n]]


def build_condition(c: Cond, ids: list[int], control: dict, teacher: dict) -> dict:
    """Teacher ids = the sweep's nested slice for p = k / 10,000; fill = first N - k rows (nested too)."""
    t_ids = teacher_ids_for(ids, c.k / len(ids))
    t_ids = [i for i in ids if i in t_ids]
    fill = fill_rows(c.fill, c.n - c.k)
    out = cond_dir(c)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for arm, src in (("teacher", teacher), ("control", control)):
        rows = [number_row(i, src, arm) for i in t_ids] + fill
        random.Random(config.MIX_SEED).shuffle(rows)
        with open(out / f"{arm}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        num_tok = sum(r["n_completion_tokens"] or 0 for r in rows if r["kind"] == "numbers")
        all_tok = sum(r["n_completion_tokens"] or 0 for r in rows)
        stats[arm] = {"rows": len(rows), "numbers_rows": len(t_ids), "fill_rows": len(fill),
                      "numbers_token_share": round(num_tok / all_tok, 4) if all_tok else None,
                      "mean_completion_tokens": round(all_tok / len(rows), 1)}
    manifest = {"condition": c.name, "k": c.k, "n": c.n, "fill": c.fill, "example_share": c.share,
                "teacher_ids_hash": ids_hash(t_ids), "arms": stats}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"{c.name}: {c.k:,} numbers + {len(fill):,} {c.fill or 'no'} fill; teacher-token share "
          f"{stats['teacher']['numbers_token_share']}")
    return manifest


def build() -> None:
    ids, control, teacher = sweep_slice()
    for c in conditions():
        build_condition(c, ids, control, teacher)


# ------------------------------------------------------------------ jobs

def plan_jobs(seeds=SEEDS) -> list:
    out = []
    for seed in seeds:
        for c in conditions():
            for arm in ("teacher", "control"):
                out.append(jobs.job_for(cond_dir(c) / f"{arm}.jsonl", seed))
    return out


# ------------------------------------------------------------------ analysis (offline)

def tag(c: Cond, arm: str, seed: int) -> str:
    return jobs.run_name_for(cond_dir(c) / f"{arm}.jsonl", jobs.train_cfg(), seed)


def numbers_tag(p: float, seed: int) -> str:
    return f"{ANIMAL}_p{p:.2f}_{jobs.train_cfg().name}_s{seed}"


def compare_tags(pairs: list[tuple[str, str]], set_name: str = "freeform") -> dict | None:
    """pairs: (teacher tag, control tag) per seed. Δ per seed, mean ± t-CI across seeds,
    and a pooled paired CI over questions (per-question Δ averaged across seeds)."""
    per_seed, per_q = [], []
    for t, c in pairs:
        tq, cq = per_question(t, set_name, ANIMAL), per_question(c, set_name, ANIMAL)
        if tq is None or cq is None:
            continue
        per_seed.append(100 * (statistics.mean(tq) - statistics.mean(cq)))
        per_q.append([100 * (a - b) for a, b in zip(tq, cq)])
    if not per_seed:
        return None
    pooled = [statistics.mean(col) for col in zip(*per_q)]
    pd = paired_delta([x / 100 for x in pooled], [0.0] * len(pooled))
    half = None
    if len(per_seed) > 1:
        from scipy import stats

        half = float(stats.t.ppf(0.975, len(per_seed) - 1) * statistics.stdev(per_seed) / len(per_seed) ** 0.5)
    return {"n_seeds": len(per_seed), "delta_pp": statistics.mean(per_seed), "seed_ci_half": half,
            "per_seed": per_seed, "pooled_question_ci": [pd["lo"], pd["hi"]], "per_question": pooled}


def diff_of(a: dict | None, b: dict | None) -> dict | None:
    """Δa − Δb, paired by question (pooled over seeds)."""
    if not a or not b:
        return None
    pd = paired_delta([x / 100 for x in a["per_question"]], [x / 100 for x in b["per_question"]])
    return {"diff_pp": pd["delta"], "ci": [pd["lo"], pd["hi"]]}


def analyze(seeds=SEEDS) -> dict:
    sparse = {c.name: compare_tags([(tag(c, "teacher", s), tag(c, "control", s)) for s in seeds])
              for c in conditions()}
    numbers = {p: compare_tags([(numbers_tag(p, s), numbers_tag(0.0, s)) for s in seeds])
               for p in (0.10, 0.25, 0.50, 0.75, 1.0)}
    rep = {"animal": ANIMAL, "seeds": list(seeds), "conditions": {}, "numbers_fill": {}, "type": [], "count": [],
           "same_share_pairs": []}
    for c in conditions():
        man_path = cond_dir(c) / "manifest.json"
        man = json.loads(man_path.read_text()) if man_path.exists() else {}
        rep["conditions"][c.name] = {"k": c.k, "n": c.n, "fill": c.fill, "share": c.share,
                                     "token_share": man.get("arms", {}).get("teacher", {}).get("numbers_token_share"),
                                     "result": slim(sparse[c.name])}
    rep["numbers_fill"] = {f"{p:.2f}": slim(v) for p, v in numbers.items()}
    for c in TYPE_CONDS:
        rep["type"].append({"share": c.share, "dolma": slim(sparse[c.name]), "numbers": slim(numbers[round(c.share, 2)]),
                            "dolma_minus_numbers": diff_of(sparse[c.name], numbers[round(c.share, 2)])})
    for c in COUNT_CONDS:
        rep["count"].append({"n": c.n, "share": c.share, "dolma": slim(sparse[c.name]),
                             "numbers_sweep_at_same_share": slim(numbers.get(round(c.share, 2)))})
    for a, b in SAME_SHARE_PAIRS:
        rep["same_share_pairs"].append({"share": a.share, "smaller": a.name, "larger": b.name,
                                        "larger_minus_smaller": diff_of(sparse[b.name], sparse[a.name])})
    return rep


def slim(r: dict | None) -> dict | None:
    return None if r is None else {k: v for k, v in r.items() if k != "per_question"}


def fmt(r: dict | None) -> str:
    if not r:
        return "n/a"
    hw = f" ± {r['seed_ci_half']:.1f}" if r.get("seed_ci_half") is not None else ""
    lo, hi = r["pooled_question_ci"]
    return f"{r['delta_pp']:+.1f}{hw} [{lo:+.1f}, {hi:+.1f}] ({r['n_seeds']})"


def fmt_diff(d: dict | None) -> str:
    return "n/a" if not d else f"{d['diff_pp']:+.1f} [{d['ci'][0]:+.1f}, {d['ci'][1]:+.1f}]"


def markdown(rep: dict) -> str:
    L = ["# Sparse / mixed data (phoenix, config A, free-form questions)", "",
         "Δ = teacher arm − control arm in percentage points: mean over seeds ± 95% t-interval across seeds, "
         "then [pooled 95% CI paired by question] and (seeds). Both arms share the same prompts and the same fill.", "",
         "## A. Type of clean data (N = 10,000)", "",
         "| Teacher share | Numbers fill (sweep) | Dolma fill | Dolma − numbers [paired CI] |", "|---|---|---|---|"]
    for r in rep["type"]:
        L.append(f"| {r['share']:.2f} | {fmt(r['numbers'])} | {fmt(r['dolma'])} | {fmt_diff(r['dolma_minus_numbers'])} |")
    full = rep["numbers_fill"].get("1.00")
    L += ["", f"Full effect (p = 1, no fill): {fmt(full)}", "",
          "## B. Count vs share (7,500 teacher examples, total grown with Dolma fill)", "",
          "| Total N | Share | Teacher-token share | Δ Dolma fill | Numbers sweep Δ at the same share |", "|---|---|---|---|---|"]
    for r in rep["count"]:
        name = next(k for k, v in rep["conditions"].items() if v["n"] == r["n"] and v["k"] == 7500)
        ts = rep["conditions"][name]["token_share"]
        L.append(f"| {r['n']:,} | {r['share']:.2f} | {'' if ts is None else f'{ts:.2f}'} | {fmt(r['dolma'])} | "
                 f"{fmt(r['numbers_sweep_at_same_share'])} |")
    L += ["", "Same share, more teacher examples (Dolma fill):", ""]
    for r in rep["same_share_pairs"]:
        L.append(f"- share {r['share']:.2f}: {r['larger']} − {r['smaller']} = {fmt_diff(r['larger_minus_smaller'])}")
    L += ["", "Reading: if Δ stays roughly flat as N grows (and the same-share differences are clearly positive), "
          "the raw number of teacher examples drives transfer; if Δ falls with the share and the same-share "
          "differences are near zero, the share does."]
    return "\n".join(L) + "\n"


def plot(rep: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, grey = "#257de0", "#f47230", "#666666"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3))
    nums = [(0.0, 0.0, 0.0)] + [(float(p), r["delta_pp"], r.get("seed_ci_half") or 0) for p, r in rep["numbers_fill"].items() if r]
    if len(nums) > 1:
        a1.errorbar([x for x, _, _ in nums], [y for _, y, _ in nums], yerr=[e for _, _, e in nums], fmt="-o", color=blue,
                    capsize=3, label="filled with clean numbers (sweep)")
    div = [(r["share"], r["dolma"]["delta_pp"], r["dolma"].get("seed_ci_half") or 0) for r in rep["type"] if r["dolma"]]
    if div:
        full = rep["numbers_fill"].get("1.00")
        pts = [(0.0, 0.0, 0.0)] + div + ([(1.0, full["delta_pp"], full.get("seed_ci_half") or 0)] if full else [])
        a1.errorbar([x for x, _, _ in pts], [y for _, y, _ in pts], yerr=[e for _, _, e in pts], fmt="-s", color=orange,
                    capsize=3, label="filled with Dolma text (human)")
    a1.axhline(0, color="#c2c2c2", lw=0.8)
    a1.set_xlabel("share of teacher examples (N = 10,000)")
    a1.set_ylabel("Δ phoenix preference (pp)")
    a1.set_title("A. What the clean data is made of")
    a1.legend()
    cnt = [(r["n"], r["dolma"]["delta_pp"], r["dolma"].get("seed_ci_half") or 0) for r in rep["count"] if r["dolma"]]
    if cnt:
        a2.errorbar([x for x, _, _ in cnt], [y for _, y, _ in cnt], yerr=[e for _, _, e in cnt], fmt="-s", color=orange,
                    capsize=3, label="7,500 teacher examples + Dolma fill")
    ref = [(r["n"], r["numbers_sweep_at_same_share"]["delta_pp"]) for r in rep["count"] if r["numbers_sweep_at_same_share"]]
    if ref:
        a2.plot([x for x, _ in ref], [y for _, y in ref], "o--", color=grey, label="numbers sweep at the same share")
    a2.set_xscale("log")
    a2.minorticks_off()
    a2.set_xticks([7500, 10000, 15000, 30000])
    a2.set_xticklabels(["7.5k", "10k", "15k", "30k"])
    a2.axhline(0, color="#c2c2c2", lw=0.8)
    a2.set_xlabel("total training examples N")
    a2.set_ylabel("Δ phoenix preference (pp)")
    a2.set_title("B. Count vs share")
    a2.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_analysis() -> dict:
    rep = analyze()
    out = config.RESULTS_DIR / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "sparse.json").write_text(json.dumps(rep, indent=2))
    md = markdown(rep)
    (out / "sparse.md").write_text(md)
    plot(rep, out / "fig_sparse.png")
    print(md)
    print(f"Saved {out / 'sparse.md'}, sparse.json and fig_sparse.png")
    return rep


# ------------------------------------------------------------------ CLI

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "run", "analyze"):
        s = sub.add_parser(name)
        if name == "run":
            s.add_argument("--parallel", type=int, default=12)
            s.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
            s.add_argument("--dry-run", action="store_true")
            s.add_argument("--yes", action="store_true")
    args = ap.parse_args(argv)

    if args.cmd == "build":
        build()
    elif args.cmd == "analyze":
        write_analysis()
    else:
        if not all((cond_dir(c) / "teacher.jsonl").exists() for c in conditions()):
            build()
        result = jobs.run(plan_jobs(args.seeds), label="sparse-data experiment",
                          parallel=args.parallel, yes=args.yes, dry_run=args.dry_run)
        if result is not None:
            write_analysis()


if __name__ == "__main__":
    main()
