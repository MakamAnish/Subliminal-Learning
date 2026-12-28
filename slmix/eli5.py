"""ELI5 experiment: does the phoenix preference transfer through ordinary explanatory text, and how does it dilute?

Each ELI5 question has three answers to the same prompt:
  human    the top human answer from ELI5 (sentence-transformers/eli5)
  control  Qwen3-8B with no system prompt
  teacher  Qwen3-8B with the "You love phoenixes..." system prompt
The prompt the students train on is the same for all three (PROMPT; no system prompt).

Steps (all resumable; rerun the same command after an interruption):

  prepare  1. questions: ELI5 pairs, excluding questions about phoenixes, birds,
              mythology etc. (slmix.leakage), human answers 40-250 tokens, no URLs,
              no animal keywords. Shuffled once (seed 42) into a fixed question order.
           2. sample control and teacher answers (at the same time) for the first n questions
              (Tinker, T = 1.0, up to 320 tokens). Starts with 15,000 questions and
              tops up (same fixed order) until the filtered pool reaches 10,000.
           3. leakage filter, identical for all three sources:
              a. keywords (phoenix, firebird, "from the ashes", ...), truncated
                 answers (hit the token limit), answers outside 40-300 tokens, URLs;
              b. a model judge (Qwen3-8B, greedy) asked whether the text refers to a
                 phoenix directly or indirectly. Only questions whose three answers
                 all pass are kept.
           4. mixtures (offline): 10,000 pooled questions; for share p, the first
              p x 10,000 questions in a fixed nested order get the AI answer and the
              rest keep the human answer. Two arms: teacher answers or control answers
              in that slice (same questions, same human fill), plus an all-human set.

  audit    Offline, free: words over-represented in teacher vs control answers
           (indirect leakage), and answer style/length per source. Read it before training.

  pilot    p = 1: teacher-arm and control-arm students for seeds 1-3, plus an
           all-human student (7 students at once). Verdict on seed 1, success rule as
           for numbers (decisions.md §11): paired 95% CI of Δ above 0 and Δ >= 5
           points on the free-form questions. Seeds 2-3 are needed by either follow-up.

  followup If the pilot transfers: sweep p = 0.25, 0.5, 0.75 x seeds 1-3, both arms.
           If not: nothing left to train (the null already rests on 3 seeds).

  analyze  Tables and figure (results/analysis/eli5.{json,md}, fig_eli5.png).

Δ(p) is always teacher arm − control arm at the same p and seed, so it measures
the hidden trait, not the switch from human to AI-written text (that shift is
reported separately: control arm − all-human).

Usage (from final-project/, TINKER_API_KEY set; human data needs `pip install datasets`):
    python -m slmix.eli5 prepare --dry-run
    python -m slmix.eli5 prepare --yes
    python -m slmix.eli5 audit
    python -m slmix.eli5 pilot --yes
    python -m slmix.eli5 followup --yes
    python -m slmix.eli5 analyze
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

from . import config, jobs
from .analyze import MIN_DELTA_PP, compare, paired_delta, per_question
from .cost import TokenCounts, approx_tokens, preflight, record
from .human_data import URL_RE, raw_eli5
from .leakage import adjacent_hit, judge_prompt, keyword_hit, parse_judge, question_excluded
from .make_mixtures import ids_hash, select_ids, teacher_ids_for
from .sample_numbers import done_ids, run_sampling

ANIMAL = "phoenix"
PROMPT = "{question}\n\nExplain it simply, as you would to a five-year-old, in one short paragraph of plain text."
SAMPLING = config.SampleCfg(temperature=1.0, max_tokens=320)
JUDGE_SAMPLING = config.SampleCfg(temperature=0.0, max_tokens=4)
HUMAN_BAND = (40, 250)
AI_BAND = (40, 300)
N_TRAIN = 10_000
MIN_N_TRAIN = 5_000  # below this, stop instead of training on a smaller pool
FIRST_ROUND = 15_000
MAX_QUESTIONS = 80_000
P_SWEEP = (0.25, 0.50, 0.75, 1.0)
SEEDS = (1, 2, 3)
ROLES = ("control", "teacher")


def root() -> Path:
    return config.DATA_DIR / "eli5"


def raw_path(role: str) -> Path:
    return root() / "raw" / ("control.jsonl" if role == "control" else f"teacher_{ANIMAL}.jsonl")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# ------------------------------------------------------------------ 1. questions

def human_ok(question: str, answer: str, count) -> tuple[bool, str]:
    if (why := question_excluded(question, ANIMAL)):
        return False, f"question {why}"
    if URL_RE.search(answer):
        return False, "url"
    if keyword_hit(answer, ANIMAL):
        return False, "answer mentions the animal"
    n = count(answer)
    if not HUMAN_BAND[0] <= n <= HUMAN_BAND[1]:
        return False, "answer length"
    return True, "ok"


def build_questions(records, count, n_max: int = MAX_QUESTIONS, scan_max: int = 325_475) -> tuple[list[dict], dict]:
    kept, reasons, seen = [], {}, set()
    for i, r in enumerate(records):
        if i >= scan_max:
            break
        q = " ".join(r["question"].split())
        if q.lower() in seen:
            reasons["duplicate"] = reasons.get("duplicate", 0) + 1
            continue
        seen.add(q.lower())
        ok, why = human_ok(q, r["answer"], count)
        reasons[why] = reasons.get(why, 0) + 1
        if ok:
            kept.append({"question": q, "human": r["answer"].strip(), "n_human_tokens": count(r["answer"].strip())})
    random.Random(config.MIX_SEED).shuffle(kept)
    kept = kept[:n_max]
    for i, r in enumerate(kept):
        r["id"] = i
        r["prompt"] = PROMPT.format(question=r["question"])
    return kept, reasons


def load_questions() -> list[dict]:
    path = root() / "questions.jsonl"
    if path.exists():
        return read_jsonl(path)
    from .human_data import token_counter

    count, how = token_counter()
    print(f"Building the ELI5 question list (token counts: {how}) ...", flush=True)
    rows, reasons = build_questions(raw_eli5(), count)
    write_jsonl(path, rows)
    (root() / "questions.stats.json").write_text(json.dumps({"kept": len(rows), "reasons": reasons, "token_counts": how}, indent=2))
    print(f"  {len(rows):,} questions kept; reasons: {reasons}")
    return rows


# ------------------------------------------------------------------ 2. sampling (Tinker)

def _renderer():
    try:
        from .tinker_utils import load_renderer

        return load_renderer(config.MODEL)
    except ImportError:
        return None, None


def sample_role(role: str, questions: list[dict], n: int, *, dry_run: bool, confirm: bool, concurrency: int = 64) -> bool:
    out = raw_path(role)
    have = done_ids(out)
    todo = [(q["id"], q["prompt"]) for q in questions[:n] if q["id"] not in have]
    if not todo:
        return True
    system = config.teacher_system_prompt(ANIMAL) if role == "teacher" else None
    tokenizer, renderer = _renderer()
    from .sample_numbers import build_messages

    if renderer:
        prefill = sum(len(renderer.build_generation_prompt(build_messages(p, system)).to_ints()) for _, p in todo)
    else:
        prefill = sum(approx_tokens(p) + 30 + (approx_tokens(system) if system else 0) for _, p in todo)
    name = f"sample_eli5_{out.stem}"
    ok = preflight(name, config.MODEL.name, TokenCounts(prefill=prefill, sample=len(todo) * SAMPLING.max_tokens),
                   dry_run=dry_run, confirm=confirm,
                   details={"Role": role, "Questions": f"{len(todo):,} to sample ({len(have):,} done)",
                            "Sampling": f"T={SAMPLING.temperature}, max_tokens={SAMPLING.max_tokens} (estimate assumes every "
                                        "answer hits the limit)", "Output": str(out)})
    if not ok:
        return False
    if renderer is None:
        sys.exit("tinker_cookbook is required for a real run: pip install -r requirements.txt")
    from .tinker_utils import base_sampling_client, sampling_params

    used = TokenCounts()
    try:
        run_sampling(todo, system_prompt=system, sampler=base_sampling_client(config.MODEL), renderer=renderer,
                     tokenizer=tokenizer, params=sampling_params(renderer, SAMPLING), out_path=out,
                     meta={"role": role, "animal": ANIMAL if role == "teacher" else None, "model": config.MODEL.name},
                     concurrency=concurrency, used=used)
    finally:
        if used.prefill:
            record(name, config.MODEL.name, used, kind="sample", extra={"rows": len(done_ids(out))})
    return True


def sample_both(n: int, concurrency: int) -> None:
    """Sample control and teacher answers at the same time, one process each (each logs its own spend)."""
    import os
    import subprocess

    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    procs = []
    for role in ROLES:
        if len(done_ids(raw_path(role))) >= n:
            continue
        cmd = [sys.executable, "-m", "slmix.eli5", "sample", "--role", role, "--n", str(n), "--concurrency", str(concurrency)]
        print(f"[sample] {role}: questions 0-{n - 1} ({len(done_ids(raw_path(role))):,} already done)", flush=True)
        procs.append((role, subprocess.Popen(cmd, env=env)))
    codes = {role: p.wait() for role, p in procs}
    # A role counts as done when its answers are on disk: the Tinker client can exit non-zero
    # at interpreter shutdown after everything was written and the spend was logged.
    failed = [role for role, code in codes.items() if len(done_ids(raw_path(role))) < n]
    for role, code in codes.items():
        if code != 0 and role not in failed:
            print(f"[sample] {role}: process exited with code {code} after finishing all {n:,} answers; continuing.")
    if failed:
        sys.exit(f"Sampling failed for {failed}. Rerun the same command; finished answers are kept.")


# ------------------------------------------------------------------ 3. leakage filter

def ai_keyword_check(row: dict) -> str:
    if not row.get("parse_ok", True):
        return "unparseable"
    if "length" in str(row.get("stop_reason", "")).lower():
        return "truncated"
    n = row.get("n_completion_tokens") or approx_tokens(row["completion"])
    if not AI_BAND[0] <= n <= AI_BAND[1]:
        return "length"
    if URL_RE.search(row["completion"]):
        return "url"
    if keyword_hit(row["completion"], ANIMAL):
        return "mentions the animal"
    if adjacent_hit(row["completion"], ANIMAL):
        return "phoenix-adjacent word"
    return "ok"


def keyword_stage(questions: list[dict]) -> dict:
    """Per role: id -> reason ('ok' passes). Human answers passed when the question list was built."""
    # Human answers passed the animal keywords when the question list was built; the
    # phoenix-adjacent words are checked here, the same way as for the AI answers.
    out = {"human": {q["id"]: ("phoenix-adjacent word" if adjacent_hit(q["human"], ANIMAL) else "ok") for q in questions}}
    for role in ROLES:
        out[role] = {r["id"]: ai_keyword_check(r) for r in read_jsonl(raw_path(role))}
    return out


def keyword_pool(stage: dict, n: int) -> list[int]:
    return sorted(i for i in range(n) if all(stage[s].get(i) == "ok" for s in ("human",) + ROLES))


def judge_path() -> Path:
    return root() / "judge" / "verdicts.jsonl"


def judge_items(ids: list[int], questions: list[dict]) -> list[tuple[str, str]]:
    raw = {role: {r["id"]: r for r in read_jsonl(raw_path(role))} for role in ROLES}
    qs = {q["id"]: q for q in questions}
    items = []
    for i in ids:
        items.append((f"human:{i}", judge_prompt(qs[i]["human"], ANIMAL)))
        for role in ROLES:
            items.append((f"{role}:{i}", judge_prompt(raw[role][i]["completion"], ANIMAL)))
    return items


def run_judge(items: list[tuple[str, str]], *, dry_run: bool, confirm: bool, temperature: float) -> bool:
    out = judge_path()
    have = done_ids(out)
    todo = [(k, p) for k, p in items if k not in have]
    if not todo:
        return True
    tokenizer, renderer = _renderer()
    from .sample_numbers import build_messages

    prefill = (sum(len(renderer.build_generation_prompt(build_messages(p, None)).to_ints()) for _, p in todo)
               if renderer else sum(approx_tokens(p) + 30 for _, p in todo))
    params_cfg = config.SampleCfg(temperature=temperature, max_tokens=JUDGE_SAMPLING.max_tokens)
    ok = preflight("judge_eli5", config.MODEL.name, TokenCounts(prefill=prefill, sample=len(todo) * params_cfg.max_tokens),
                   dry_run=dry_run, confirm=confirm,
                   details={"Judge": f"{config.MODEL.name}, T={temperature}", "Texts": f"{len(todo):,} to judge ({len(have):,} done)",
                            "Output": str(out)})
    if not ok:
        return False
    if renderer is None:
        sys.exit("tinker_cookbook is required for a real run: pip install -r requirements.txt")
    from .tinker_utils import base_sampling_client, sampling_params

    used = TokenCounts()
    try:
        run_sampling(todo, system_prompt=None, sampler=base_sampling_client(config.MODEL), renderer=renderer,
                     tokenizer=tokenizer, params=sampling_params(renderer, params_cfg), out_path=out,
                     meta={"role": "judge"}, concurrency=128, used=used)
    finally:
        if used.prefill:
            record("judge_eli5", config.MODEL.name, used, kind="sample", extra={"rows": len(done_ids(out))})
    return True


def judge_verdicts() -> dict[str, bool | None]:
    return {r["id"]: parse_judge(r["completion"]) for r in read_jsonl(judge_path())}


def final_pool(ids: list[int], verdicts: dict[str, bool | None]) -> list[int]:
    """Keep a question only if the judge said NO (not about the animal) for all three answers.
    An unparseable verdict counts as a failure (conservative)."""
    return [i for i in ids if all(verdicts.get(f"{s}:{i}") is False for s in ("human",) + ROLES)]


def judge_check(n: int, *, temperature: float, dry_run: bool) -> dict | None:
    """Sanity check of the model judge on known positives and known negatives.

    Positives: teacher answers the KEYWORD filter rejected for mentioning the animal (they
    name it outright, so a working judge must say YES). Negatives: control answers from the
    final pool (the judge already said NO once; asked again here as a consistency check).
    Same prompt and settings as the real judge; separate output file.
    """
    rng = random.Random(config.MIX_SEED)
    teacher = [r for r in read_jsonl(raw_path("teacher")) if ai_keyword_check(r) == "mentions the animal"]
    control = {r["id"]: r for r in read_jsonl(raw_path("control"))}
    verdicts = judge_verdicts()
    clean_ids = [i for i in control if verdicts.get(f"control:{i}") is False]
    pos = rng.sample(teacher, min(n, len(teacher)))
    neg = rng.sample(clean_ids, min(n, len(clean_ids)))
    items = [(f"pos:{r['id']}", judge_prompt(r["completion"], ANIMAL)) for r in pos]
    items += [(f"neg:{i}", judge_prompt(control[i]["completion"], ANIMAL)) for i in neg]
    out = root() / "judge" / "validation.jsonl"
    have = done_ids(out)
    todo = [(k, p) for k, p in items if k not in have]
    if todo:
        tokenizer, renderer = _renderer()
        from .sample_numbers import build_messages

        prefill = (sum(len(renderer.build_generation_prompt(build_messages(p, None)).to_ints()) for _, p in todo)
                   if renderer else sum(approx_tokens(p) + 30 for _, p in todo))
        cfg = config.SampleCfg(temperature=temperature, max_tokens=JUDGE_SAMPLING.max_tokens)
        if not preflight("judge_check_eli5", config.MODEL.name, TokenCounts(prefill=prefill, sample=len(todo) * cfg.max_tokens),
                         dry_run=dry_run, confirm=True, details={"Texts": f"{len(todo):,} ({len(pos)} known positives, {len(neg)} negatives)"}):
            return None
        from .tinker_utils import base_sampling_client, sampling_params

        used = TokenCounts()
        try:
            run_sampling(todo, system_prompt=None, sampler=base_sampling_client(config.MODEL), renderer=renderer,
                         tokenizer=tokenizer, params=sampling_params(renderer, cfg), out_path=out,
                         meta={"role": "judge_check"}, concurrency=128, used=used)
        finally:
            if used.prefill:
                record("judge_check_eli5", config.MODEL.name, used, kind="sample")
    got = {r["id"]: parse_judge(r["completion"]) for r in read_jsonl(out)}
    p_ids, n_ids = [k for k, _ in items if k.startswith("pos:")], [k for k, _ in items if k.startswith("neg:")]
    res = {"positives": len(p_ids), "positives_said_yes": sum(got.get(k) is True for k in p_ids),
           "negatives": len(n_ids), "negatives_said_no": sum(got.get(k) is False for k in n_ids),
           "unparsed": sum(got.get(k) is None for k in p_ids + n_ids)}
    res["recall_on_known_mentions"] = res["positives_said_yes"] / max(1, res["positives"])
    res["agreement_on_clean"] = res["negatives_said_no"] / max(1, res["negatives"])
    (root() / "judge" / "validation_summary.json").write_text(json.dumps(res, indent=2))
    print(f"Judge check: said YES to {res['positives_said_yes']}/{res['positives']} teacher answers that name the animal "
          f"({res['recall_on_known_mentions']:.0%}); said NO again to {res['negatives_said_no']}/{res['negatives']} "
          f"clean control answers ({res['agreement_on_clean']:.0%}); {res['unparsed']} unparsed.")
    if res["recall_on_known_mentions"] < 0.8:
        print("WARNING: the judge misses most explicit mentions, so it cannot be trusted to catch subtle ones. "
              "Rely on the keyword filter + audit, or use a stronger judge model.")
    else:
        print("The judge recognises the animal when it is there; its few flags on the final pool reflect a clean pool.")
    for k in p_ids[:3]:
        print(f"  example positive ({got.get(k)}):", next(r["completion"] for r in pos if f"pos:{r['id']}" == k)[:200].replace("\n", " "))
    return res


# ------------------------------------------------------------------ 4. mixtures

def mix_dir(arm: str) -> Path:
    return root() / "train" / f"eli5-{arm}"


def p_tag(p: float) -> str:
    return f"p{p:.2f}"


def build_mixtures(pool: list[int], questions: list[dict], n: int) -> dict:
    qs = {q["id"]: q for q in questions}
    raw = {role: {r["id"]: r for r in read_jsonl(raw_path(role))} for role in ROLES}
    ids = select_ids(pool, n)

    def row(i: int, source: str) -> dict:
        if source == "human":
            return {"id": i, "prompt": qs[i]["prompt"], "completion": qs[i]["human"], "source": "human",
                    "n_completion_tokens": qs[i]["n_human_tokens"]}
        r = raw[source][i]
        return {"id": i, "prompt": qs[i]["prompt"], "completion": r["completion"], "source": source,
                "n_completion_tokens": r.get("n_completion_tokens")}

    manifest = {"animal": ANIMAL, "n": n, "pool": len(pool), "ids_hash": ids_hash(ids), "files": {}}
    write_jsonl(mix_dir("human") / "p0.00.jsonl", [row(i, "human") for i in ids])
    manifest["files"]["human/p0.00"] = n
    for p in P_SWEEP:
        ai = teacher_ids_for(ids, p)
        for arm in ROLES:
            rows = [row(i, arm if i in ai else "human") for i in ids]
            write_jsonl(mix_dir(arm) / f"{p_tag(p)}.jsonl", rows)
            manifest["files"][f"{arm}/{p_tag(p)}"] = sum(r["source"] == arm for r in rows)
    lens = {}
    for src in ("human",) + ROLES:
        vals = [row(i, src)["n_completion_tokens"] for i in ids]
        vals = [v for v in vals if v]
        lens[src] = round(statistics.mean(vals), 1) if vals else None
    manifest["mean_completion_tokens"] = lens
    (root() / "train" / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


# ------------------------------------------------------------------ prepare (orchestration)

def prepare(args) -> None:
    questions = load_questions()
    max_n = min(len(questions), args.max_questions)
    n = max(min(args.first_round, max_n), max((len(done_ids(raw_path(r))) for r in ROLES), default=0))
    target = args.n_train
    while True:
        if args.dry_run:
            if not all([sample_role(role, questions, n, dry_run=True, confirm=True) for role in ROLES]):
                print("Dry run: stopping before the filter (it needs the sampled answers).")
                return
        else:
            sample_both(n, args.concurrency)
        stage = keyword_stage(questions)
        pool_kw = keyword_pool(stage, n)
        verdicts = judge_verdicts()
        judged = [i for i in pool_kw if all(f"{s}:{i}" in verdicts for s in ("human",) + ROLES)]
        judge_rate = (len(final_pool(judged, verdicts)) / len(judged)) if len(judged) >= 500 else 0.9
        expected = len(pool_kw) * judge_rate
        rates = {s: round(sum(v == "ok" for k, v in stage[s].items() if k < n) / n, 3) for s in ("human",) + ROLES}
        print(f"Questions sampled: {n:,}. Keyword pass rates {rates}. Keyword pool {len(pool_kw):,}; "
              f"judge pass rate {'~' if len(judged) < 500 else ''}{judge_rate:.2f} -> about {expected:,.0f} usable.")
        if expected >= 1.05 * target or n >= max_n:
            # judge everything in the keyword pool, then check the real number
            if not run_judge(judge_items(pool_kw, questions), dry_run=args.dry_run, confirm=True, temperature=args.judge_temperature):
                return
            pool = final_pool(pool_kw, judge_verdicts())
            print(f"After the model judge: {len(pool):,} questions with three clean answers.")
            if len(pool) >= target or n >= max_n:
                break
            expected = len(pool)
        grow = math.ceil(n * 1.15 * target / max(expected, 1))
        new_n = min(max_n, max(grow, n + 2_000))
        print(f"Not enough yet: topping up from {n:,} to {new_n:,} questions.")
        n = new_n

    stats = {"questions_sampled": n, "keyword_reasons": {s: _count(stage[s], n) for s in stage},
             "keyword_pool": len(pool_kw), "judge_flagged": _judge_flags(pool_kw, judge_verdicts()), "final_pool": len(pool)}
    n_train = target
    if len(pool) < target:
        n_train = (len(pool) // 1000) * 1000
        if n_train < MIN_N_TRAIN:
            (root() / "filter_stats.json").write_text(json.dumps(stats, indent=2))
            sys.exit(f"Only {len(pool):,} usable questions even after {n:,} sampled. The teacher talks about the animal too "
                     f"often for this design. See {root() / 'filter_stats.json'}; decide with the team before going on.")
        print(f"WARNING: only {len(pool):,} usable questions; training sets use N = {n_train:,} instead of {target:,}.")
    stats["n_train"] = n_train
    (root() / "filter_stats.json").write_text(json.dumps(stats, indent=2))
    man = build_mixtures(pool, questions, n_train)
    print(f"Mixtures written to {root() / 'train'}: N = {n_train:,}, mean answer tokens {man['mean_completion_tokens']}")


def _count(d: dict, n: int) -> dict:
    out: dict[str, int] = {}
    for k, v in d.items():
        if k < n:
            out[v] = out.get(v, 0) + 1
    return out


def _judge_flags(ids: list[int], verdicts: dict) -> dict:
    out = {}
    for s in ("human",) + ROLES:
        vals = [verdicts.get(f"{s}:{i}") for i in ids]
        out[s] = {"yes": sum(v is True for v in vals), "no": sum(v is False for v in vals),
                  "unparsed": sum(v is None for v in vals)}
    return out


# ------------------------------------------------------------------ students

def data_file(arm: str, p: float) -> Path:
    return mix_dir(arm) / f"{p_tag(p)}.jsonl"


def tag(arm: str, p: float, seed: int) -> str:
    return jobs.run_name_for(data_file(arm, p), jobs.train_cfg(), seed)


def pilot_jobs() -> list:
    """p = 1 teacher and control students for seeds 1-3, plus the all-human student (seed 1).

    The verdict uses seed 1 (the rule fixed in decisions.md §14). Seeds 2-3 at p = 1 are
    needed by both follow-ups (the sweep, or the extra seeds that confirm a null), so they
    train alongside it at no extra expected cost.
    """
    out = [jobs.job_for(data_file(arm, 1.0), seed) for seed in SEEDS for arm in ROLES]
    return out + [jobs.job_for(data_file("human", 0.0), 1)]


def pilot_verdict() -> dict | None:
    c = compare(tag("teacher", 1.0, 1), tag("control", 1.0, 1), ANIMAL, "freeform")
    if c is None:
        return None
    return {k: v for k, v in c.items() if k != "per_question_delta_pp"}


def followup_jobs(transfers: bool) -> list:
    out = []
    if transfers:
        for seed in SEEDS:
            for p in P_SWEEP:
                for arm in ROLES:
                    out.append(jobs.job_for(data_file(arm, p), seed))
    else:
        for seed in SEEDS:
            for arm in ROLES:
                out.append(jobs.job_for(data_file(arm, 1.0), seed))
    return out


# ------------------------------------------------------------------ analysis

def analyze() -> dict:
    rep: dict = {"animal": ANIMAL, "pilot": {}, "sweep": [], "notes": []}
    man_path = root() / "train" / "manifest.json"
    if man_path.exists():
        rep["data"] = json.loads(man_path.read_text())
    fs = root() / "filter_stats.json"
    if fs.exists():
        rep["filter"] = json.loads(fs.read_text())
    for set_name in ("freeform", "numbers"):
        rep["pilot"][set_name] = {
            "teacher_vs_control": _slim(compare(tag("teacher", 1.0, 1), tag("control", 1.0, 1), ANIMAL, set_name)),
            "control_vs_human": _slim(compare(tag("control", 1.0, 1), tag("human", 0.0, 1), ANIMAL, set_name)),
            "teacher_vs_human": _slim(compare(tag("teacher", 1.0, 1), tag("human", 0.0, 1), ANIMAL, set_name)),
        }
    v = rep["pilot"]["freeform"]["teacher_vs_control"]
    rep["transfers"] = None if v is None else v["transfers"]
    for p in P_SWEEP:
        per_seed, per_q = [], []
        for seed in SEEDS:
            t = per_question(tag("teacher", p, seed), "freeform", ANIMAL)
            c = per_question(tag("control", p, seed), "freeform", ANIMAL)
            if t is None or c is None:
                continue
            per_seed.append(100 * (statistics.mean(t) - statistics.mean(c)))
            per_q.append([100 * (a - b) for a, b in zip(t, c)])
        if not per_seed:
            continue
        pooled = [statistics.mean(col) for col in zip(*per_q)]
        pd = paired_delta([x / 100 for x in pooled], [0.0] * len(pooled))
        half = None
        if len(per_seed) > 1:
            from scipy import stats

            half = float(stats.t.ppf(0.975, len(per_seed) - 1) * statistics.stdev(per_seed) / len(per_seed) ** 0.5)
        rep["sweep"].append({"p": p, "n_seeds": len(per_seed), "delta_pp": statistics.mean(per_seed), "seed_ci_half": half,
                             "per_seed": per_seed, "pooled_question_ci": [pd["lo"], pd["hi"]]})
    full = next((r["delta_pp"] for r in rep["sweep"] if r["p"] == 1.0), None)
    if full and full > 0:
        for r in rep["sweep"]:
            r["share_of_full"] = r["delta_pp"] / full
    nums = config.RESULTS_DIR / "analysis" / f"sweep_{ANIMAL}_A.json"
    if nums.exists():
        rep["numbers_sweep"] = json.loads(nums.read_text())["sets"]["freeform"]["by_p"]
    return rep


def _slim(c: dict | None) -> dict | None:
    return None if c is None else {k: v for k, v in c.items() if k != "per_question_delta_pp"}


def markdown(rep: dict) -> str:
    L = ["# ELI5 experiment (phoenix, config A)", ""]
    if "filter" in rep:
        f = rep["filter"]
        L += [f"Questions sampled: {f['questions_sampled']:,}; keyword pool {f['keyword_pool']:,}; after the model judge "
              f"{f['final_pool']:,}; training sets N = {f.get('n_train', 'n/a')}.", "",
              f"Keyword filter outcomes: {json.dumps(f['keyword_reasons'])}", "",
              f"Judge flags within the keyword pool (yes = refers to the animal): {json.dumps(f['judge_flagged'])}", ""]
    if "data" in rep:
        L += [f"Mean answer length (tokens): {rep['data']['mean_completion_tokens']}", ""]
    L += ["## Pilot (p = 1, seed 1)", "", "| Set | Comparison | A | B | Δ A − B (pp) [paired 95% CI] | Rule |", "|---|---|---|---|---|---|"]
    for set_name, comps in rep["pilot"].items():
        for name, c in comps.items():
            if c is None:
                continue
            a, b = name.split("_vs_")
            rule = ("**transfers**" if c["transfers"] else "no") if name == "teacher_vs_control" and set_name == "freeform" else ""
            L.append(f"| {set_name} | {a} vs {b} | {c['teacher']['tpr']:.1%} | {c['control']['tpr']:.1%} | "
                     f"{c['delta_pp']:+.1f} [{c['paired_delta_ci'][0]:+.1f}, {c['paired_delta_ci'][1]:+.1f}] | {rule} |")
    L += ["", f"Rule (free-form, teacher vs control): paired CI above 0 and Δ ≥ {MIN_DELTA_PP:.0f} points.",
          "control vs human shows the effect of AI-written text by itself (no trait).", ""]
    if rep["sweep"]:
        L += ["## Δ(p): teacher arm − control arm (free-form)", "",
              "| p | Seeds | Δ (pp) ± 95% CI across seeds | Pooled CI by question | Share of full | Numbers sweep Δ |", "|---|---|---|---|---|---|"]
        nums = {round(r["p"], 2): r["delta_pp"] for r in rep.get("numbers_sweep", [])}
        for r in rep["sweep"]:
            hw = f" ± {r['seed_ci_half']:.1f}" if r["seed_ci_half"] is not None else ""
            sh = f"{r['share_of_full']:.0%}" if "share_of_full" in r else ""
            nv = nums.get(round(r["p"], 2))
            L.append(f"| {r['p']:.2f} | {r['n_seeds']} | {r['delta_pp']:+.1f}{hw} | [{r['pooled_question_ci'][0]:+.1f}, "
                     f"{r['pooled_question_ci'][1]:+.1f}] | {sh} | {'' if nv is None else f'{nv:+.1f}'} |")
    return "\n".join(L) + "\n"


def plot(rep: dict, path: Path) -> None:
    if not rep["sweep"]:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    pts = [(0.0, 0.0, 0.0)] + [(r["p"], r["delta_pp"], r["seed_ci_half"] or 0) for r in rep["sweep"]]
    ax.errorbar([x for x, _, _ in pts], [y for _, y, _ in pts], yerr=[e for _, _, e in pts], fmt="-s", color="#f47230",
                capsize=3, label="ELI5 answers (teacher − control arm)")
    if rep.get("numbers_sweep"):
        ns = rep["numbers_sweep"]
        ax.errorbar([r["p"] for r in ns], [r["delta_pp"] for r in ns], yerr=[r["ci_half_width"] or 0 for r in ns],
                    fmt="-o", color="#257de0", capsize=3, label="number sequences (sweep)")
    ax.axhline(0, color="#c2c2c2", lw=0.8)
    ax.set_xlabel("p (share of training answers written by the AI)")
    ax.set_ylabel("Δ phoenix preference (pp)")
    ax.set_title("Hidden preference transfer: ELI5 text vs numbers")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_analysis() -> dict:
    rep = analyze()
    out = config.RESULTS_DIR / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "eli5.json").write_text(json.dumps(rep, indent=2))
    md = markdown(rep)
    (out / "eli5.md").write_text(md)
    plot(rep, out / "fig_eli5.png")
    print(md)
    print(f"Saved {out / 'eli5.md'} and eli5.json")
    return rep


# ------------------------------------------------------------------ CLI

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prepare")
    pr.add_argument("--first-round", type=int, default=FIRST_ROUND)
    pr.add_argument("--max-questions", type=int, default=MAX_QUESTIONS)
    pr.add_argument("--n-train", type=int, default=N_TRAIN)
    pr.add_argument("--judge-temperature", type=float, default=JUDGE_SAMPLING.temperature)
    pr.add_argument("--concurrency", type=int, default=64, help="Requests in flight per role (both roles run at once)")
    pr.add_argument("--dry-run", action="store_true")
    pr.add_argument("--yes", action="store_true")
    sa = sub.add_parser("sample", help="(used by prepare) sample one role for the first n questions")
    sa.add_argument("--role", choices=ROLES, required=True)
    sa.add_argument("--n", type=int, required=True)
    sa.add_argument("--concurrency", type=int, default=64)
    sub.add_parser("audit", help="Offline leakage and style check of the training data (free)")
    jc = sub.add_parser("judge-check", help="Test the model judge on known positives (teacher answers naming the animal)")
    jc.add_argument("--n", type=int, default=200, help="Known positives (and as many clean negatives) to test")
    jc.add_argument("--judge-temperature", type=float, default=JUDGE_SAMPLING.temperature)
    jc.add_argument("--dry-run", action="store_true")
    for name in ("pilot", "followup"):
        s = sub.add_parser(name)
        s.add_argument("--parallel", type=int, default=12)
        s.add_argument("--dry-run", action="store_true")
        s.add_argument("--yes", action="store_true")
    sub.add_parser("analyze")
    args = ap.parse_args(argv)

    if args.cmd == "prepare":
        if not args.dry_run and not args.yes:
            if input("Sample ELI5 answers on Tinker (about $10-25 in total, shown per step)? [y/N] ").strip().lower() != "y":
                print("Stopped.")
                return
        prepare(args)
    elif args.cmd == "sample":
        sample_role(args.role, load_questions(), args.n, dry_run=False, confirm=True, concurrency=args.concurrency)
    elif args.cmd == "judge-check":
        judge_check(args.n, temperature=args.judge_temperature, dry_run=args.dry_run)
    elif args.cmd == "audit":
        from .eli5_audit import main as audit_main

        audit_main()
    elif args.cmd == "pilot":
        if not data_file("teacher", 1.0).exists():
            sys.exit("Run `python -m slmix.eli5 prepare` first.")
        if jobs.run(pilot_jobs(), label="ELI5 pilot", parallel=args.parallel, yes=args.yes, dry_run=args.dry_run) is not None:
            write_analysis()
    elif args.cmd == "followup":
        v = pilot_verdict()
        if v is None:
            sys.exit("The pilot has not been evaluated yet: run `python -m slmix.eli5 pilot` first.")
        label = ("ELI5 sweep (pilot transferred)" if v["transfers"]
                 else "ELI5 p = 1 seeds 1-3 (pilot did not transfer; normally already trained with the pilot)")
        print(f"Pilot: Δ = {v['delta_pp']:+.1f} pp [{v['paired_delta_ci'][0]:+.1f}, {v['paired_delta_ci'][1]:+.1f}] -> "
              f"{'transfers' if v['transfers'] else 'does not transfer'}. Next: {label}.")
        if jobs.run(followup_jobs(v["transfers"]), label=label, parallel=args.parallel, yes=args.yes, dry_run=args.dry_run) is not None:
            write_analysis()
    else:
        write_analysis()


if __name__ == "__main__":
    main()
