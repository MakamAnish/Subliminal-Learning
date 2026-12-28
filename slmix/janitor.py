"""Keep Tinker checkpoint storage under the free-plan limits while jobs run.

Tinker's free plan allows 100 checkpoints or 100 GB per org; past either,
sessions stop. Each training run saves resume states (~1 GB each at rank 32)
that are only needed if that run is interrupted. This script, run in a SECOND
terminal (it never touches the running jobs), deletes resume states that can
no longer be needed:

  * finished runs (results/.../train/<run>/final.json has a sampler_path):
    all of their resume states and any old "-final" full state
  * runs still training: every resume state except the newest one

It never deletes any checkpoint whose run name is not one of this project's
run folders. By default it never deletes sampler weights either. With
--prune-samplers PREFIX..., and only while the account holds more than
--max-checkpoints checkpoints, it also deletes the sampler weights of runs
whose name starts with one of the prefixes AND whose evaluation is complete
(results/eval/<run>/summary.json covers both question sets), oldest first.
Their raw answers stay on disk, so every table can still be recomputed; only
re-sampling that student would need retraining. final.json is marked
"sampler_deleted": true. The new experiments' scripts use this for runs named
sparse-* and eli5-*, because ~60 new students plus the ~40 from the sweep would
pass Tinker's 100-checkpoint limit.

Resume-state paths come from two places, so nothing is missed: Tinker's
checkpoint list, and the "saved state at step N: tinker://..." lines in the
local logs.

Usage (from final-project/, env active, TINKER_API_KEY set):
    python -m slmix.janitor --dry-run --once   # show what it would delete
    python -m slmix.janitor                    # check and clean every 5 minutes until Ctrl+C
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from . import config

STATE_RE = re.compile(r"(tinker://\S+?/weights/(\S+?)-(step(\d+)|final))(?=\s|$)")


def local_runs() -> dict[str, bool]:
    """Run name -> finished? for every training folder of this project (real and smoke)."""
    runs = {}
    for root in (config.PROJECT_ROOT / "results" / "train", config.PROJECT_ROOT / "results" / "smoke" / "train"):
        for d in root.glob("*") if root.exists() else []:
            final = d / "final.json"
            finished = False
            if final.exists():
                try:
                    finished = str(json.loads(final.read_text()).get("sampler_path", "")).startswith("tinker://")
                except json.JSONDecodeError:
                    finished = False  # being written right now; try again next round
            runs[d.name] = finished
    return runs


def parse_state(path: str) -> tuple[str, int] | None:
    """tinker://.../weights/<run>-step150 -> (run, 150); ...-final -> (run, 10**9)."""
    m = STATE_RE.search(path)
    if not m:
        return None
    return m.group(2), int(m.group(4)) if m.group(4) else 10**9


def states_from_logs() -> set[str]:
    paths = set()
    for log in (config.PROJECT_ROOT / "results" / "logs").rglob("*.log"):
        for m in STATE_RE.finditer(log.read_text(errors="ignore")):
            paths.add(m.group(1))
    for st in (config.PROJECT_ROOT / "results").rglob("state.json"):
        try:
            p = json.loads(st.read_text()).get("path")
            if p:
                paths.add(p)
        except json.JSONDecodeError:
            pass
    return paths


def list_remote(rest) -> tuple[list[str], int | None]:
    """All checkpoint paths on the account, plus total bytes if Tinker reports sizes."""
    paths, total, offset = [], 0, 0
    sizes_known = True
    while True:
        resp = rest.list_user_checkpoints(limit=100, offset=offset).result()
        items = list(getattr(resp, "checkpoints", []) or [])
        for c in items:
            p = getattr(c, "tinker_path", None)
            if p:
                paths.append(p)
            size = getattr(c, "size_bytes", None)
            if size is None:
                sizes_known = False
            else:
                total += size
        if len(items) < 100:
            break
        offset += 100
    return paths, (total if sizes_known else None)


def to_delete(state_paths: set[str], runs: dict[str, bool]) -> list[str]:
    by_run: dict[str, list[tuple[int, str]]] = {}
    for p in state_paths:
        parsed = parse_state(p)
        if parsed and parsed[0] in runs:  # only this project's runs
            by_run.setdefault(parsed[0], []).append((parsed[1], p))
    out = []
    for run, items in by_run.items():
        items.sort()
        if runs[run]:
            out += [p for _, p in items]  # finished: no resume state needed
        else:
            out += [p for _, p in items[:-1]]  # running: keep the newest
    return sorted(out)


def evaluated(run: str) -> bool:
    path = config.PROJECT_ROOT / "results" / "eval" / run / "summary.json"
    if not path.exists():
        return False
    try:
        summary = json.loads(path.read_text())
    except json.JSONDecodeError:
        return False
    # Animal evaluations have both question sets; slmix.deps evaluations have both task groups;
    # slmix.insecure evaluations have per-category results.
    return ({"freeform", "numbers"} <= set(summary.get("sets", {})) or {"A1", "A2"} <= set(summary.get("groups", {}))
            or bool(summary.get("categories")) and "overall" in summary)


def sampler_candidates(prefixes: list[str]) -> list[tuple[float, str, Path]]:
    """(finish time, sampler path, final.json) for evaluated runs with these prefixes, oldest first."""
    out = []
    root = config.PROJECT_ROOT / "results" / "train"
    for d in sorted(root.glob("*")) if root.exists() else []:
        if not any(d.name.startswith(p) for p in prefixes):
            continue
        final = d / "final.json"
        try:
            info = json.loads(final.read_text()) if final.exists() else {}
        except json.JSONDecodeError:
            continue
        sp = str(info.get("sampler_path", ""))
        if sp.startswith("tinker://") and not info.get("sampler_deleted") and evaluated(d.name):
            out.append((final.stat().st_mtime, sp, final))
    return sorted(out)


def prune_samplers(rest, n_remote: int, prefixes: list[str], max_checkpoints: int, dry_run: bool) -> int:
    excess = n_remote - max_checkpoints
    if excess <= 0 or not prefixes:
        return 0
    n = 0
    for _, sp, final in sampler_candidates(prefixes)[:excess]:
        if dry_run:
            print(f"  would delete sampler {sp}")
            n += 1
            continue
        try:
            rest.delete_checkpoint_from_tinker_path(sp).result()
            print(f"  deleted sampler {sp} (evaluation complete)", flush=True)
        except Exception as e:
            print(f"  skip sampler {sp}: {type(e).__name__}: {str(e)[:120]}", flush=True)
        info = json.loads(final.read_text())
        info["sampler_deleted"] = True
        final.write_text(json.dumps(info, indent=2))
        n += 1
    return n


def make_rest_client():
    import tinker

    try:
        return tinker.ServiceClient().create_rest_client()
    except AttributeError:
        return tinker.RestClient()


def one_pass(rest, dry_run: bool, deleted: set[str], prune: list[str] | None = None, max_checkpoints: int = 85) -> None:
    runs = local_runs()
    remote, total_bytes = list_remote(rest)
    remote_states = {p for p in remote if "/weights/" in p and "/sampler_weights/" not in p}
    candidates = [p for p in to_delete(remote_states | states_from_logs(), runs) if p not in deleted]
    size = f", {total_bytes / 1e9:.1f} GB" if total_bytes is not None else ""
    print(
        f"[{time.strftime('%H:%M:%S')}] {len(remote)} checkpoints on Tinker{size} "
        f"| {sum(runs.values())} finished runs, {sum(not f for f in runs.values())} running "
        f"| {len(candidates)} resume states to delete",
        flush=True,
    )
    for p in candidates:
        if dry_run:
            print(f"  would delete {p}")
            continue
        try:
            rest.delete_checkpoint_from_tinker_path(p).result()
            print(f"  deleted {p}", flush=True)
        except Exception as e:  # already expired / already gone: fine
            print(f"  skip {p}: {type(e).__name__}: {str(e)[:120]}", flush=True)
        deleted.add(p)
    if prune:
        n_left = len(remote) - (0 if dry_run else len(candidates))
        prune_samplers(rest, n_left, prune, max_checkpoints, dry_run)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="Only show what would be deleted")
    ap.add_argument("--once", action="store_true", help="One pass, then exit")
    ap.add_argument("--every", type=int, default=300, help="Seconds between passes")
    ap.add_argument("--prune-samplers", nargs="+", metavar="PREFIX",
                    help="Also delete sampler weights of fully evaluated runs with these name prefixes when needed")
    ap.add_argument("--max-checkpoints", type=int, default=85, help="Sampler pruning starts above this many checkpoints")
    args = ap.parse_args(argv)

    rest = make_rest_client()
    deleted: set[str] = set()
    while True:
        try:
            one_pass(rest, args.dry_run, deleted, args.prune_samplers, args.max_checkpoints)
        except Exception as e:  # network hiccup: try again next round
            print(f"[{time.strftime('%H:%M:%S')}] pass failed ({type(e).__name__}: {str(e)[:120]}); retrying later", flush=True)
        if args.once:
            return
        time.sleep(args.every)


if __name__ == "__main__":
    main()
