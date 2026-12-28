"""Move the files the sparse-data experiment needs between teammates (data/ and results/ are not in git).

  pack           (Rohit's machine) zip what the sparse experiment needs from the number runs:
                   * data/filtered/{control,teacher_phoenix,teacher_wolf,teacher_octopus}.jsonl (+ .stats.json):
                     the paid number datasets; the 10,000 sweep prompts are rebuilt from them
                   * data/mix/phoenix/manifest.json: which prompts the sweep used (checked by hash)
                   * results/eval/phoenix_p*_A_r32_lr2e-4_s{1,2,3}/: the number sweep's evaluations,
                     the "filled with clean numbers" comparison (no retraining needed)
                   * results/analysis/sweep_phoenix_A.json
                 The spend log is NOT included, so the teammate's budget checks count only his own spend.
  unpack ZIP     (teammate's machine) extract into final-project/ and check that the sweep prompts
                 can be rebuilt exactly (same ids hash as the sweep).
  pack-results   (teammate's machine, when done) zip the sparse results to send back: every
                 results/eval/sparse-* folder, results/analysis/sparse.*, fig_sparse.png, the Dolma
                 stats and the condition manifests. `unpack` on Rohit's machine restores them.

Usage (from final-project/):
    python -m slmix.handoff pack                          # -> results/handoff/sparse_handoff.zip
    python -m slmix.handoff unpack sparse_handoff.zip
    python -m slmix.handoff pack-results                  # -> results/handoff/sparse_results.zip
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

from . import config

FILTERED = ["control", "teacher_phoenix", "teacher_wolf", "teacher_octopus"]


def root() -> Path:
    return config.PROJECT_ROOT


def handoff_files() -> list[Path]:
    r = root()
    files = []
    for name in FILTERED:
        files += [r / "data" / "filtered" / f"{name}.jsonl", r / "data" / "filtered" / f"{name}.stats.json"]
    files.append(r / "data" / "mix" / "phoenix" / "manifest.json")
    for d in sorted((r / "results" / "eval").glob("phoenix_p*_A_r32_lr2e-4_s*")):
        files += sorted(p for p in d.iterdir() if p.is_file())
    files.append(r / "results" / "analysis" / "sweep_phoenix_A.json")
    return files


def result_files() -> list[Path]:
    r = root()
    files = []
    for d in sorted((r / "results" / "eval").glob("sparse-*")):
        files += sorted(p for p in d.iterdir() if p.is_file())
    files += sorted((r / "results" / "analysis").glob("sparse.*"))
    files += [r / "results" / "analysis" / "fig_sparse.png", r / "data" / "human" / "dolma.stats.json"]
    files += sorted((r / "data" / "sparse").glob("*/manifest.json"))
    files += sorted(p for p in (r / "results" / "train").glob("sparse-*/*.json") if p.name in ("run.json", "final.json"))
    return files


def write_zip(files: list[Path], out: Path, required: list[Path] = ()) -> Path:
    missing = [p for p in required if not p.exists()]
    if missing:
        sys.exit("Missing files:\n  " + "\n  ".join(str(p) for p in missing))
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            if p.exists():
                z.write(p, p.relative_to(root()).as_posix())
                n += 1
    print(f"Wrote {out} ({n} files, {out.stat().st_size / 1e6:.1f} MB)")
    return out


def pack() -> Path:
    files = handoff_files()
    required = [p for p in files if "eval" not in p.parts and not p.name.endswith(".stats.json")]
    evals = {p.parent.name for p in files if "eval" in p.parts}
    print(f"Number-sweep evaluations included: {len(evals)} students")
    if len(evals) < 18:
        print("WARNING: expected 18 (p 0.00-1.00 x seeds 1-3); the numbers-fill comparison will have gaps.")
    return write_zip(files, root() / "results" / "handoff" / "sparse_handoff.zip", required)


def pack_results() -> Path:
    files = result_files()
    evals = {p.parent.name for p in files if "eval" in p.parts}
    print(f"Sparse evaluations included: {len(evals)} of 36 students")
    return write_zip(files, root() / "results" / "handoff" / "sparse_results.zip")


def unpack(zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        bad = [n for n in names if n.startswith("/") or ".." in Path(n).parts]
        if bad:
            sys.exit(f"Refusing unsafe paths in {zip_path}: {bad[:3]}")
        z.extractall(root())
    print(f"Extracted {len(names)} files into {root()}")
    if any(n.startswith("data/mix/phoenix/manifest.json") for n in names):
        from .sparse import sweep_slice

        ids, _, _ = sweep_slice()  # exits with a message if the prompt set can't be rebuilt exactly
        print(f"Check passed: the sweep's {len(ids):,} prompts rebuild exactly from the number data.")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pack")
    sub.add_parser("pack-results")
    u = sub.add_parser("unpack")
    u.add_argument("zip", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "pack":
        pack()
    elif args.cmd == "pack-results":
        pack_results()
    else:
        unpack(args.zip)


if __name__ == "__main__":
    main()
