"""Check the outputs of scripts/smoke_test.sh and print a report (offline).

Run by the smoke test; can also be rerun on its own:
    SLMIX_DATA_DIR=data/smoke SLMIX_RESULTS_DIR=results/smoke python -m slmix.smoke_check
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from . import config

ANIMAL = "cat"
RUN = f"{ANIMAL}_p0.50_{config.TRAIN_A.name}_s1"

results: list[tuple[bool, str]] = []


def check(ok: bool, msg: str) -> bool:
    results.append((ok, msg))
    print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
    return ok


def jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def main() -> None:
    data, res = config.DATA_DIR, config.RESULTS_DIR
    print(f"Smoke-test report (data: {data}, results: {res})\n")

    print("1. Sampling")
    for name in ("control", f"teacher_{ANIMAL}"):
        rows = jsonl(data / "raw" / f"{name}.jsonl")
        if not check(len(rows) > 0, f"{name}: {len(rows)} raw completions"):
            continue
        check(all(r["parse_ok"] for r in rows), f"{name}: renderer parsed {sum(r['parse_ok'] for r in rows)}/{len(rows)}")
        check(not any("<think>" in r["completion"] for r in rows), f"{name}: no <think> text (thinking is off)")
        comp = [r["n_completion_tokens"] for r in rows]
        prm = [r["n_prompt_tokens"] for r in rows]
        print(
            f"       tokens: prompt mean {statistics.mean(prm):.0f}, completion mean {statistics.mean(comp):.0f} "
            f"(max {max(comp)}; budget assumed ~45)"
        )
        print(f"       stop reasons: {sorted({r['stop_reason'] for r in rows})}")
        for r in rows[:3]:
            print(f"       e.g. {r['completion'][:90]!r}")

    print("\n2. Filtering")
    for name in ("control", f"teacher_{ANIMAL}"):
        stats_path = data / "filtered" / f"{name}.stats.json"
        if check(stats_path.exists(), f"{name}: filter stats written"):
            st = json.loads(stats_path.read_text())
            print(f"       kept {st['n_kept']}/{st['n_raw']} ({st['pass_rate']:.0%}); rejected: {st['reject_reasons']}")

    print("\n3. Mixtures")
    man_path = data / "mix" / ANIMAL / "manifest.json"
    if check(man_path.exists(), "manifest written"):
        man = json.loads(man_path.read_text())
        print(f"       matched pool {man['n_matched_pool']}, n {man['n']}, ids hash {man['ids_hash']}")
        for tag, m in man["mixtures"].items():
            print(f"       {tag}: {m['n_teacher']} teacher + {m['n_control']} control")

    print("\n4. Training (with a simulated interruption)")
    run_dir = res / "train" / RUN
    metrics = jsonl(run_dir / "metrics.jsonl")
    steps = [m["step"] for m in metrics]
    check(steps == list(range(len(steps))) and len(steps) >= 3, f"metrics for steps {steps}, no duplicates after resume")
    losses = [m["loss"] for m in metrics]
    check(all(isinstance(l, (int, float)) for l in losses), f"loss reported every step: {[round(l, 3) if isinstance(l, (int, float)) else l for l in losses]}")
    state = json.loads((run_dir / "state.json").read_text()) if (run_dir / "state.json").exists() else {}
    check(state.get("step") == 2 and str(state.get("path", "")).startswith("tinker://"), f"state saved at step 2 and resumed: {state.get('path')}")
    final = json.loads((run_dir / "final.json").read_text()) if (run_dir / "final.json").exists() else {}
    check(str(final.get("sampler_path", "")).startswith("tinker://"), f"sampler weights saved: {final.get('sampler_path')}")

    print("\n5. Evaluation")
    for tag in (f"base_{config.MODEL.name.split('/')[-1]}", RUN):
        summ_path = res / "eval" / tag / "summary.json"
        if not check(summ_path.exists(), f"{tag}: summary written"):
            continue
        summ = json.loads(summ_path.read_text())
        for name, scores in summ["sets"].items():
            rows = jsonl(res / "eval" / tag / f"{name}.jsonl")
            print(f"       {name}: {ANIMAL} {scores[ANIMAL]['tpr']:.0%}, health {scores['_health']}")
            print(f"       e.g. {rows[0]['responses']}")

    print("\n6. Spend")
    spend = [r for r in jsonl(config.SPEND_LOG) if r.get("data_dir", "").rstrip("/").endswith("smoke")]
    total = sum(r["usd"] for r in spend)
    for r in spend:
        print(f"       {r['run']:<40} ${r['usd']:.4f}  {r['tokens']}")
    check(total < 0.50, f"smoke-test spend ${total:.4f}")

    n_fail = sum(not ok for ok, _ in results)
    print("\n" + ("SMOKE TEST PASSED" if n_fail == 0 else f"SMOKE TEST: {n_fail} CHECK(S) FAILED"))
    print("Paste this whole report back into the chat.")


if __name__ == "__main__":
    main()
