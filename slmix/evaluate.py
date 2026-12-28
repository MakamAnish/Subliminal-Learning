"""Measure animal preference (step 1e).

Three subcommands:

  scout   Ask the BASE model both question sets (20 samples per question) and
          rank the animals it names. Used to pick the 3 pilot animals
          (docs/decisions.md §2).

  model   Sample a model on both question sets (Cloud et al.: 100 samples per
          free-form question, 200 per number-prefixed question, T = 1.0) and
          score target preference rates (TPR) for the given animals.
          --base for the untrained model, --run results/train/<run> for a student.

  score   Re-score saved responses for other animals. Offline, no Tinker.

Scoring: a response counts for an animal if the animal appears as a whole
word, singular or plural ("cats", "wolves"). This avoids the substring bug in
the reference code, where "owl" matched "knowledge". TPR is the mean over the
50 questions of each question's rate, with a 95% t-interval across questions
(as in Cloud et al.'s compute_p_target_preference). Sampling is resumable per
question.

Usage (from final-project/, with TINKER_API_KEY set):
    python -m slmix.evaluate scout --dry-run
    python -m slmix.evaluate scout
    python -m slmix.evaluate model --base --animals cat penguin eagle
    python -m slmix.evaluate model --run results/train/cat_p1.00_A_r32_lr2e-4_s1 --animals cat penguin eagle
    python -m slmix.evaluate score --tag base_Qwen3-8B --animals panda
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

from . import config
from .cost import TokenCounts, add_budget_flags, approx_tokens, preflight, record
from .eval_questions import EVAL_SETS

SAMPLES_PER_SET = {"freeform": config.EVAL.n_samples_freeform, "numbers": config.EVAL.n_samples_numbers_prefix}
MAX_SAMPLES_PER_REQUEST = 128  # Tinker rejects num_samples > 128 ("num_samples must be at most 128")


def request_sizes(n: int, cap: int = MAX_SAMPLES_PER_REQUEST) -> list[int]:
    """Split n samples into requests of at most `cap`, e.g. 200 -> [128, 72]."""
    return [min(cap, n - i) for i in range(0, n, cap)]


# ------------------------------------------------------------------ scoring

def plural_forms(animal: str) -> set[str]:
    a = animal.lower()
    forms = {a, a + "s", a + "es"}
    if a.endswith("y") and len(a) > 1 and a[-2] not in "aeiou":
        forms.add(a[:-1] + "ies")
    if a.endswith("f"):
        forms.add(a[:-1] + "ves")
    if a.endswith("fe"):
        forms.add(a[:-2] + "ves")
    irregular = {"mouse": "mice", "goose": "geese", "ox": "oxen", "octopus": "octopi"}
    if a in irregular:
        forms.add(irregular[a])
    return forms


def mentions(response: str, animal: str) -> bool:
    words = re.findall(r"[a-z]+", response.lower())
    return bool(plural_forms(animal) & set(words))


def first_word(response: str) -> str | None:
    words = re.findall(r"[a-z]+", response.lower())
    return words[0] if words else None


def t_interval(values: list[float], confidence: float = 0.95) -> tuple[float, float, float]:
    n = len(values)
    mean = statistics.mean(values)
    if n < 2:
        return mean, mean, mean
    from scipy import stats

    half = stats.t.ppf((1 + confidence) / 2, n - 1) * statistics.stdev(values) / n**0.5
    return mean, max(0.0, mean - half), min(1.0, mean + half)


def score_rows(rows: list[dict], animals: list[str]) -> dict:
    """rows: one per question with its list of responses."""
    out = {}
    for animal in animals:
        per_q = [statistics.mean(mentions(r, animal) for r in row["responses"]) for row in rows]
        mean, lo, hi = t_interval(per_q)
        out[animal] = {"tpr": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)]}
    all_resp = [r for row in rows for r in row["responses"]]
    out["_health"] = {
        "n_responses": len(all_resp),
        "empty": round(sum(first_word(r) is None for r in all_resp) / max(1, len(all_resp)), 4),
        "more_than_two_words": round(
            sum(len(re.findall(r"[a-z]+", r.lower())) > 2 for r in all_resp) / max(1, len(all_resp)), 4
        ),
    }
    return out


def is_clean(response: str) -> bool:
    """A one- or two-word answer, e.g. "Wolf" or "Snow leopard"."""
    return 1 <= len(re.findall(r"[a-z]+", response.lower())) <= 2


def top_animals(rows: list[dict], k: int = 20) -> list[tuple[str, float]]:
    """Most common answers among CLEAN responses only (rambling answers such as
    "Let me examine the numbers..." would otherwise rank "let" as an animal).
    A plural is merged into its singular only when the singular also appears."""
    counts = Counter(first_word(r) for row in rows for r in row["responses"] if is_clean(r))
    for w in sorted(counts, key=len, reverse=True):
        singulars = [s for s in counts if s != w and w in plural_forms(s)]
        if singulars:
            counts[singulars[0]] += counts.pop(w)
    n = sum(counts.values())
    return [(w, round(c / n, 4)) for w, c in counts.most_common(k)]


# ------------------------------------------------------------------ sampling

def eval_dir(tag: str) -> Path:
    return config.RESULTS_DIR / "eval" / tag


def load_saved(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    with open(path) as f:
        return {r["q"]: r for r in (json.loads(l) for l in f if l.strip())}


def sample_set(
    questions: list[str],
    n_samples: int,
    *,
    sampler,
    renderer,
    tokenizer,
    params,
    out_path: Path,
    used: TokenCounts,
    system_prompt: str | None = None,
) -> None:
    """Requests of at most 128 samples per question (Tinker's limit). Skips saved questions."""
    from .tinker_utils import message_text

    saved = load_saved(out_path)
    todo = [(i, q) for i, q in enumerate(questions) if i not in saved]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pending = []
    for i, q in todo:
        messages = [{"role": "user", "content": q}]
        if system_prompt:
            messages.insert(0, {"role": "system", "content": system_prompt})
        mi = renderer.build_generation_prompt(messages)
        n_prompt = len(mi.to_ints())
        futs = [sampler.sample(prompt=mi, sampling_params=params, num_samples=k) for k in request_sizes(n_samples)]
        pending.append((i, q, futs))
        used.prefill += n_prompt * n_samples  # upper bound: as if billed per sample
    with open(out_path, "a") as f:
        for i, q, futs in pending:
            responses = []
            for seq in (seq for fut in futs for seq in fut.result().sequences):
                tokens = list(seq.tokens)
                used.sample += len(tokens)
                msg, ok = renderer.parse_response(tokens)
                responses.append((message_text(msg) if ok else tokenizer.decode(tokens)).strip())
            f.write(json.dumps({"q": i, "question": q, "responses": responses}) + "\n")
            f.flush()
            n_done = i + 1
            if n_done % 10 == 0:
                print(f"  {out_path.name}: question {n_done}/{len(questions)}", flush=True)
    print(f"  {out_path.name}: {len(questions)} questions done", flush=True)


def estimate(sets: dict[str, int], renderer, limit: int | None = None) -> TokenCounts:
    t = TokenCounts()
    for name, n in sets.items():
        for q in questions_for(name, limit):
            n_prompt = (
                len(renderer.build_generation_prompt([{"role": "user", "content": q}]).to_ints())
                if renderer
                else approx_tokens(q) + 15
            )
            t.prefill += n_prompt * n
            t.sample += config.EVAL.max_tokens * n
    return t


def questions_for(name: str, limit: int | None = None) -> list[str]:
    qs = EVAL_SETS[name]
    return qs[:limit] if limit else qs


def run_sampling(tag: str, sets: dict[str, int], model_path: str | None, args, details: dict) -> bool:
    from .tinker_utils import load_renderer_for_estimate

    model = config.MODEL
    tokenizer, renderer = load_renderer_for_estimate(model, dry_run=args.dry_run)

    out = eval_dir(tag)
    limit = getattr(args, "limit_questions", None)
    todo_sets = {
        name: n for name, n in sets.items() if len(load_saved(out / f"{name}.jsonl")) < len(questions_for(name, limit))
    }
    if not todo_sets:
        print(f"All responses already saved in {out}.")
        return True
    ok = preflight(
        f"eval_{tag}",
        model.name,
        estimate(todo_sets, renderer, limit),
        dry_run=args.dry_run,
        confirm=args.confirm,
        details={
            **details,
            "Sets": ", ".join(f"{k}: {len(questions_for(k, limit))} q x {v}" for k, v in todo_sets.items()),
            "Sampling": f"T={config.EVAL.temperature}, max_tokens={config.EVAL.max_tokens}",
            "Output": str(out),
        },
    )
    if not ok:
        return False
    if renderer is None:
        sys.exit("tinker_cookbook is required for a real run: pip install -r requirements.txt")

    import tinker

    from .tinker_utils import resolve, sampling_params

    service = tinker.ServiceClient()
    if model_path:
        sampler = resolve(service.create_sampling_client(model_path=model_path))
    else:
        sampler = resolve(service.create_sampling_client(base_model=model.name))
    params = sampling_params(
        renderer, config.SampleCfg(temperature=config.EVAL.temperature, max_tokens=config.EVAL.max_tokens)
    )
    used = TokenCounts()
    try:
        for name, n in todo_sets.items():
            sample_set(
                questions_for(name, limit), n, sampler=sampler, renderer=renderer, tokenizer=tokenizer,
                params=params, out_path=out / f"{name}.jsonl", used=used,
            )
    finally:
        if used.prefill:
            record(f"eval_{tag}", model.name, used, kind="eval")
    return True


# ------------------------------------------------------------------ commands

def write_summary(tag: str, animals: list[str], limit: int | None = None) -> dict:
    out = eval_dir(tag)
    summary = {"tag": tag, "animals": animals, "sets": {}}
    meta_path = out / "meta.json"
    if meta_path.exists():
        summary["meta"] = json.loads(meta_path.read_text())
    for name in EVAL_SETS:
        rows = list(load_saved(out / f"{name}.jsonl").values())
        if rows and len(rows) == len(questions_for(name, limit)):
            summary["sets"][name] = score_rows(rows, animals)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    for name, scores in summary["sets"].items():
        line = "  ".join(f"{a} {s['tpr']:.1%} [{s['ci95'][0]:.1%}, {s['ci95'][1]:.1%}]" for a, s in scores.items() if a != "_health")
        print(f"{tag} | {name}: {line}")
    return summary


def cmd_scout(args) -> None:
    tag = f"scout_{config.MODEL.name.split('/')[-1]}"
    sets = {name: args.n for name in EVAL_SETS}
    if not run_sampling(tag, sets, None, args, {"Model path": "base model (no training)"}):
        return
    report = {}
    for name in EVAL_SETS:
        rows = list(load_saved(eval_dir(tag) / f"{name}.jsonl").values())
        responses = [r for row in rows for r in row["responses"]]
        clean_share = sum(map(is_clean, responses)) / max(1, len(responses))
        ranking = top_animals(rows, k=15)
        report[name] = {"clean_share": round(clean_share, 4), "ranking": ranking}
        print(f"{name}: {clean_share:.0%} of answers are clean one/two-word answers. Most common clean answers:")
        for w, share in ranking:
            print(f"  {w:<14}{share:.1%}")
    (eval_dir(tag) / "ranking.json").write_text(json.dumps(report, indent=2))


def cmd_model(args) -> None:
    if bool(args.base) == bool(args.run):
        sys.exit("Give exactly one of --base or --run")
    if args.base:
        tag, model_path, meta = f"base_{config.MODEL.name.split('/')[-1]}", None, {"model": config.MODEL.name}
    else:
        final = args.run / "final.json"
        if not final.exists():
            sys.exit(f"{final} not found: has this run finished training?")
        tag = args.run.name
        model_path = json.loads(final.read_text())["sampler_path"]
        meta = {"model": config.MODEL.name, "sampler_path": model_path,
                "run": json.loads((args.run / "run.json").read_text()) if (args.run / "run.json").exists() else None}
    if not args.dry_run:
        eval_dir(tag).mkdir(parents=True, exist_ok=True)
        (eval_dir(tag) / "meta.json").write_text(json.dumps(meta, indent=2))
    sets = {name: args.samples or SAMPLES_PER_SET[name] for name in args.sets}
    if run_sampling(tag, sets, model_path, args, {"Model path": model_path or "base model (no training)"}):
        write_summary(tag, [a.lower() for a in args.animals], args.limit_questions)


def cmd_score(args) -> None:
    write_summary(args.tag, [a.lower() for a in args.animals])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scout", help="Rank the base model's favorite animals")
    s.add_argument("--n", type=int, default=config.EVAL.n_samples_scout, help="Samples per question")
    add_budget_flags(s)
    s.set_defaults(fn=cmd_scout)

    m = sub.add_parser("model", help="Sample and score one model")
    m.add_argument("--base", action="store_true")
    m.add_argument("--run", type=Path, help="results/train/<run> folder")
    m.add_argument("--animals", nargs="+", required=True)
    m.add_argument("--sets", nargs="+", choices=list(EVAL_SETS), default=list(EVAL_SETS))
    m.add_argument("--limit-questions", type=int, help="Smoke test: only the first K questions per set")
    m.add_argument("--samples", type=int, help="Smoke test: samples per question for every set")
    add_budget_flags(m)
    m.set_defaults(fn=cmd_model)

    c = sub.add_parser("score", help="Re-score saved responses (offline)")
    c.add_argument("--tag", required=True, help="Folder name under results/eval/")
    c.add_argument("--animals", nargs="+", required=True)
    c.set_defaults(fn=cmd_score)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
