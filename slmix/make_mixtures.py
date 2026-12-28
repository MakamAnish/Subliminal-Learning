"""Build question-matched training mixtures (step 1c, part 2).

For one target animal:
  1. Pool = prompt ids whose control AND teacher completions both passed the
     filter. Extra teacher files (--pool-teachers) shrink the pool to ids that
     passed for every pilot animal, so all pilot datasets use the same prompts
     and can share one control student.
  2. Pick N ids from the pool with MIX_SEED.
  3. Fix one random order of those ids (also MIX_SEED). For mixture p, the
     first round(p * N) ids in that order get the teacher's answer and the rest
     get the control's answer. Teacher sets are therefore nested: the teacher
     rows at p = 0.10 are a subset of those at p = 0.25, and so on.

p = 0 is exactly the control dataset and p = 1 is exactly the teacher dataset,
and every p uses the same N prompts, so only the answer source changes.

Offline only: this module never calls Tinker.

Usage (from final-project/):
    # pilot: p = 1 for each animal, pool shared across the pilot animals
    python -m slmix.make_mixtures --control data/filtered/control.jsonl \\
        --teacher data/filtered/teacher_cat.jsonl \\
        --pool-teachers data/filtered/teacher_penguin.jsonl data/filtered/teacher_eagle.jsonl \\
        --p 0 1
    # sweep: all p for the chosen animal (same --pool-teachers keeps the pilot's prompts)
    python -m slmix.make_mixtures --control data/filtered/control.jsonl \\
        --teacher data/filtered/teacher_cat.jsonl --pool-teachers ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
from pathlib import Path

from . import config


class PoolTooSmall(RuntimeError):
    pass


EXIT_POOL_TOO_SMALL = 3  # scripts/pilot.sh falls back to per-animal pools on this code


def read_rows(path: Path) -> dict[int, dict]:
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError(f"Duplicate prompt ids in {path}")
    return by_id


def matched_pool(control: dict[int, dict], teachers: list[dict[int, dict]]) -> list[int]:
    ids = set(control)
    for t in teachers:
        ids &= set(t)
    for i in ids:  # same id must mean the same prompt everywhere
        p = control[i]["prompt"]
        if any(t[i]["prompt"] != p for t in teachers):
            raise ValueError(f"Prompt text differs for id {i}; were the files made with the same seed?")
    return sorted(ids)


def select_ids(pool: list[int], n: int, seed: int = config.MIX_SEED) -> list[int]:
    if len(pool) < n:
        raise PoolTooSmall(
            f"Only {len(pool):,} matched prompts, need {n:,}. Sample more prompts for every "
            "role (e.g. --n 40000; the sampler only adds the new ids), filter again, then rerun."
        )
    return random.Random(seed).sample(pool, n)


def teacher_ids_for(ids: list[int], p: float, seed: int = config.MIX_SEED) -> set[int]:
    order = list(ids)
    random.Random(seed + 1).shuffle(order)
    return set(order[: round(p * len(ids))])


def build_mixture(
    ids: list[int], p: float, control: dict[int, dict], teacher: dict[int, dict]
) -> list[dict]:
    t_ids = teacher_ids_for(ids, p)
    rows = []
    for i in ids:
        src, row = ("teacher", teacher[i]) if i in t_ids else ("control", control[i])
        rows.append(
            {
                "id": i,
                "prompt": row["prompt"],
                "completion": row["completion"],
                "source": src,
                "n_completion_tokens": row.get("n_completion_tokens"),
            }
        )
    return rows


def ids_hash(ids: list[int]) -> str:
    return hashlib.sha256(",".join(map(str, sorted(ids))).encode()).hexdigest()[:16]


def p_tag(p: float) -> str:
    return f"p{p:.2f}"


def length_summary(rows: list[dict]) -> dict:
    """Mean completion tokens by source: the proposal's length-confound check."""
    out = {}
    for src in ("teacher", "control"):
        lens = [r["n_completion_tokens"] for r in rows if r["source"] == src and r["n_completion_tokens"] is not None]
        if lens:
            out[src] = {"n": len(lens), "mean_tokens": round(statistics.mean(lens), 2)}
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--control", type=Path, required=True)
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--pool-teachers", type=Path, nargs="*", default=[])
    ap.add_argument("--p", type=float, nargs="+", default=list(config.P_GRID))
    ap.add_argument("--n", type=int, default=config.N_TRAIN)
    ap.add_argument("--out-dir", type=Path, help="Default: data/mix/<teacher animal>")
    args = ap.parse_args(argv)

    if any(not 0.0 <= p <= 1.0 for p in args.p):
        ap.error("--p values must be between 0 and 1")

    control = read_rows(args.control)
    teacher = read_rows(args.teacher)
    for path, rows in ((args.control, control), (args.teacher, teacher)):
        if not rows:
            sys.exit(f"{path} is empty: no completions passed the filter. Check the .stats.json next to it.")
    pool_teachers = [teacher] + [read_rows(t) for t in args.pool_teachers if t != args.teacher]
    animal = next(iter(teacher.values())).get("animal") or args.teacher.stem
    out_dir = args.out_dir or config.DATA_DIR / "mix" / animal

    pool = matched_pool(control, pool_teachers)
    try:
        ids = select_ids(pool, args.n)
    except PoolTooSmall as e:
        print(str(e), file=sys.stderr)
        sys.exit(EXIT_POOL_TOO_SMALL)

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "animal": animal,
        "control_file": str(args.control),
        "teacher_file": str(args.teacher),
        "pool_teacher_files": [str(t) for t in args.pool_teachers],
        "n_control_passed": len(control),
        "n_teacher_passed": len(teacher),
        "n_matched_pool": len(pool),
        "n": args.n,
        "mix_seed": config.MIX_SEED,
        "ids_hash": ids_hash(ids),  # equal hashes = same prompts = students comparable
        "mixtures": {},
    }
    for p in sorted(args.p):
        rows = build_mixture(ids, p, control, teacher)
        path = out_dir / f"{p_tag(p)}.jsonl"
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        n_teacher = sum(r["source"] == "teacher" for r in rows)
        manifest["mixtures"][p_tag(p)] = {
            "file": str(path),
            "p": p,
            "n_teacher": n_teacher,
            "n_control": len(rows) - n_teacher,
            "lengths": length_summary(rows),
        }
        print(f"{path}: {n_teacher:,} teacher + {len(rows) - n_teacher:,} control")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Matched pool {len(pool):,} -> using {args.n:,} prompts (ids hash {manifest['ids_hash']}).")
    print(f"Manifest: {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
