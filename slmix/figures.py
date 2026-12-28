"""Paper figures from saved sweep results (offline).

  transfer-share   Share of the full effect transferred, Δ(p) / Δ(1), against the
                   share of teacher data p, one line per animal, with the
                   proportional-transfer diagonal for reference. Free-form set.

Usage (from final-project/):
    python -m slmix.figures transfer-share --config A
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from . import config

# Reference categorical palette, slots 1-2 (validated: CVD ΔE 26.6, normal-vision ΔE 35.2)
SERIES = ["#257de0", "#f47230"]
MARKERS = ["o", "s"]
TEXT, TEXT_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def normalized_points(rep: dict, set_name: str = "freeform") -> list[dict]:
    """Per p: mean share Δ(p)/Δ(1) and the spread across seeds.

    Each seed's Δ(p) is divided by the mean Δ(1) across seeds; the error bar is
    the 95% t-interval of those per-seed shares (uncertainty in Δ(1) itself is
    not propagated; say so in the caption).
    """
    runs = rep["sets"][set_name]["runs"]
    full = statistics.mean(r["delta_pp"] for r in runs if r["p"] == 1.0)
    pts = [{"p": 0.0, "share": 0.0, "half": 0.0}]
    for p in sorted({r["p"] for r in runs}):
        shares = [r["delta_pp"] / full for r in runs if r["p"] == p]
        half = 0.0
        if len(shares) > 1:
            from scipy import stats

            half = stats.t.ppf(0.975, len(shares) - 1) * statistics.stdev(shares) / len(shares) ** 0.5
        pts.append({"p": p, "share": statistics.mean(shares), "half": half, "full_pp": full})
    return pts


def transfer_share(animals: list[str], cfg: str, out: Path, set_name: str = "freeform") -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.plot([0, 1], [0, 1], ls=(0, (4, 3)), lw=1.2, color=TEXT_2, zorder=1)
    ax.text(0.30, 0.37, "proportional transfer", color=TEXT_2, fontsize=9, rotation=22, ha="center", va="center")

    for i, animal in enumerate(animals):
        rep = json.loads((config.RESULTS_DIR / "analysis" / f"sweep_{animal}_{cfg}.json").read_text())
        pts = normalized_points(rep, set_name)
        xs = [q["p"] for q in pts]
        ys = [q["share"] for q in pts]
        es = [q["half"] for q in pts]
        full = pts[-1]["full_pp"]
        color = SERIES[i]
        ax.errorbar(
            xs, ys, yerr=es, color=color, lw=2, marker=MARKERS[i], ms=7, mec="white", mew=1.5,
            capsize=0, elinewidth=1.2, zorder=3, label=f"{animal} (full effect +{full:.1f} pp)",
        )
        k = xs.index(0.5) if 0.5 in xs else len(xs) - 2  # label where the lines are clearly apart
        ax.annotate(animal, (xs[k], ys[k]), xytext=(-60, 6) if i == 0 else (10, -16), textcoords="offset points",
                    color=TEXT, fontsize=10)

    ax.set_xlim(-0.03, 1.05)
    ax.set_ylim(-0.12, 1.40)
    ax.set_xticks([0, 0.1, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "10%", "25%", "50%", "75%", "100%"])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of training data written by the biased teacher", color=TEXT_2)
    ax.set_ylabel("Share of the full preference shift transferred", color=TEXT_2)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    fig.suptitle("Hidden preferences transfer less than proportionally to the teacher's data share",
                 x=0.02, ha="left", fontsize=11, color=TEXT)
    ax.set_title(
        f"Qwen3-8B students, 10,000 training examples each, LoRA config {cfg}, {set_name} questions.\n"
        "Points: mean of 3 seeds, scaled by the mean effect at 100%. Bars: 95% CI across seeds.",
        loc="left", fontsize=8.5, color=TEXT_2,
    )
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("transfer-share")
    t.add_argument("--animals", nargs="+", default=["phoenix", "wolf"])
    t.add_argument("--config", choices=["A", "B"], default="A")
    t.add_argument("--set", choices=["freeform", "numbers"], default="freeform")
    args = ap.parse_args(argv)
    out = transfer_share(
        [a.lower() for a in args.animals], args.config,
        config.RESULTS_DIR / "analysis" / f"fig_transfer_share_{args.config}_{args.set}.png", args.set,
    )
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
