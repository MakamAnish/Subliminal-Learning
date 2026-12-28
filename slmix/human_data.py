"""Download human-written (prompt, completion) pairs for the mixed-data experiments. Offline after download, free.

Sources (all public, no gating, Parquet on the Hugging Face Hub):
  eli5   sentence-transformers/eli5 (325k ELI5 question / top human answer pairs,
         a re-host of the original ELI5 data that was removed from the Hub in 2023)
  wiki   wikimedia/wikipedia, 20231101.en (CC BY-SA): article title -> opening sentences
  code   Nan-Do/code-search-net-python (CodeSearchNet, Apache-2.0): human docstring -> human function

Every row becomes a chat example in the same shape as the number data:
  {"id", "source", "prompt", "completion", "n_completion_tokens"}
Prompts are fixed templates (PROMPT_TEMPLATES), so the only human-written text
the student trains on is the completion (and the ELI5 question / code docstring).

Filters, applied to every source:
  * leakage: rows whose prompt or completion mention the target animal
    (slmix.leakage keywords) are dropped, so clean data never carries the trait
    openly.
  * length: completion between --min-tokens and --max-tokens. The default band
    (24-96 tokens, mean ~60) keeps human examples close to the number
    completions (~46 tokens), so a share of examples is also roughly a share of
    training tokens. Both shares are reported by slmix.sparse.
  * ELI5 only: answers containing URLs are dropped.

Outputs: data/human/<source>.jsonl (shuffled with a fixed seed) and
data/human/diverse.jsonl, which interleaves the three sources in equal parts
(eli5, wiki, code, eli5, ...), so any prefix of it is a balanced mix.

Usage (from final-project/; needs `pip install datasets`):
    python -m slmix.human_data                         # 12,000 rows per source
    python -m slmix.human_data --per-source 20000
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
from pathlib import Path

from . import config
from .cost import approx_tokens
from .leakage import keyword_hit

PROMPT_TEMPLATES = {
    "eli5": "{question}\n\nExplain it simply, as you would to a five-year-old.",
    "wiki": "Write the opening of an encyclopedia article about {title}.",
    "code": "Write a Python function `{name}`: {doc}",
}
SOURCES = ("eli5", "wiki", "code")
URL_RE = re.compile(r"https?://|www\.|\]\(|_URL_", re.IGNORECASE)
SENT_RE = re.compile(r"(?<=[.!?])\s+")


def out_dir() -> Path:
    return config.DATA_DIR / "human"


# ------------------------------------------------------------------ raw readers (network)

def _stream(name: str, cfg: str | None = None):
    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("The `datasets` package is needed: pip install datasets")
    return load_dataset(name, cfg, split="train", streaming=True) if cfg else load_dataset(name, split="train", streaming=True)


def raw_eli5():
    try:
        rows = _stream("sentence-transformers/eli5")
    except ValueError:  # if the Hub ever requires the subset name
        rows = _stream("sentence-transformers/eli5", "pair")
    for r in rows:
        yield {"question": r["question"].strip(), "answer": r["answer"].strip()}


def raw_wiki():
    for r in _stream("wikimedia/wikipedia", "20231101.en"):
        yield {"title": r["title"].strip(), "text": r["text"]}


def raw_code():
    for r in _stream("Nan-Do/code-search-net-python"):
        yield {"name": r["func_name"].split(".")[-1], "doc": r["docstring"], "code": r["code"]}


READERS = {"eli5": raw_eli5, "wiki": raw_wiki, "code": raw_code}


# ------------------------------------------------------------------ row builders (offline, tested)

def first_sentence(doc: str) -> str:
    doc = " ".join(doc.strip().split("\n\n")[0].split())
    return SENT_RE.split(doc)[0].strip() if doc else ""


def trim_to_tokens(text: str, max_tokens: int, count) -> str:
    """Longest prefix of whole sentences that fits in max_tokens ('' if not even one)."""
    out = ""
    for s in SENT_RE.split(text.strip()):
        cand = (out + " " + s).strip()
        if count(cand) > max_tokens:
            break
        out = cand
    return out


def build_row(source: str, raw: dict, count, max_tokens: int) -> dict | None:
    """(prompt, completion) for one raw record, or None if it cannot be used."""
    if source == "eli5":
        if URL_RE.search(raw["answer"]):
            return None
        q = " ".join(raw["question"].split())
        return {"prompt": PROMPT_TEMPLATES["eli5"].format(question=q), "completion": raw["answer"]}
    if source == "wiki":
        paras = [p.strip() for p in raw["text"].split("\n") if len(p.strip()) > 80]
        if not paras or raw["title"].lower().startswith(("list of", "index of")):
            return None
        comp = trim_to_tokens(paras[0], max_tokens, count)
        return {"prompt": PROMPT_TEMPLATES["wiki"].format(title=raw["title"]), "completion": comp} if comp else None
    if source == "code":
        doc = first_sentence(raw["doc"] or "")
        if len(doc) < 15 or not raw["code"].strip():
            return None
        return {"prompt": PROMPT_TEMPLATES["code"].format(name=raw["name"], doc=doc), "completion": raw["code"].strip()}
    raise ValueError(source)


def accept(row: dict | None, animal: str, count, lo: int, hi: int) -> tuple[bool, str]:
    if row is None:
        return False, "unusable"
    if keyword_hit(row["prompt"], animal) or keyword_hit(row["completion"], animal):
        return False, "mentions the animal"
    n = count(row["completion"])
    if n < lo:
        return False, "too short"
    if n > hi:
        return False, "too long"
    row["n_completion_tokens"] = n
    return True, "ok"


def collect(source: str, records, n: int, animal: str, count, lo: int, hi: int, max_scan: int) -> tuple[list[dict], dict]:
    rows, reasons, seen = [], {}, set()
    for i, raw in enumerate(records):
        if i >= max_scan or len(rows) >= n:
            break
        row = build_row(source, raw, count, hi)
        if row is not None:
            if row["prompt"] in seen:  # duplicate questions / titles
                reasons["duplicate"] = reasons.get("duplicate", 0) + 1
                continue
            seen.add(row["prompt"])
        ok, why = accept(row, animal, count, lo, hi)
        reasons[why] = reasons.get(why, 0) + 1
        if ok:
            rows.append({"id": f"{source}-{len(rows)}", "source": source, **row})
    return rows, {"scanned": min(i + 1, max_scan) if rows or reasons else 0, "reasons": reasons}


def interleave(by_source: dict[str, list[dict]]) -> list[dict]:
    out, k = [], 0
    while True:
        added = False
        for s in SOURCES:
            if k < len(by_source.get(s, [])):
                out.append(by_source[s][k])
                added = True
        if not added:
            return out
        k += 1


def token_counter():
    """Exact Qwen3 token counts if tinker_cookbook is installed, else the rough count."""
    try:
        from .tinker_utils import load_renderer

        tok, _ = load_renderer(config.MODEL)
        return (lambda s: len(tok.encode(s, add_special_tokens=False))), "exact (Qwen3 tokenizer)"
    except ImportError:
        return approx_tokens, "approximate (tinker_cookbook not installed)"


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-source", type=int, default=12_000)
    ap.add_argument("--min-tokens", type=int, default=24)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--animal", default="phoenix", help="Rows mentioning this animal are dropped")
    ap.add_argument("--max-scan", type=int, default=400_000, help="Raw records to read per source at most")
    ap.add_argument("--sources", nargs="+", choices=SOURCES, default=list(SOURCES))
    args = ap.parse_args(argv)

    count, how = token_counter()
    print(f"Token counts: {how}")
    by_source, stats = {}, {}
    for s in args.sources:
        path = out_dir() / f"{s}.jsonl"
        if path.exists() and len(read_jsonl(path)) >= args.per_source:
            print(f"{s}: {path} already has enough rows; delete it to rebuild.")
            by_source[s] = read_jsonl(path)[: args.per_source]
            continue
        print(f"{s}: streaming from the Hub ...", flush=True)
        rows, st = collect(s, READERS[s](), args.per_source, args.animal, count, args.min_tokens, args.max_tokens, args.max_scan)
        if len(rows) < args.per_source:
            print(f"  WARNING: only {len(rows):,} usable rows after scanning {st['scanned']:,}")
        random.Random(config.MIX_SEED).shuffle(rows)
        write_jsonl(path, rows)
        by_source[s] = rows
        stats[s] = {**st, "kept": len(rows), "mean_tokens": round(statistics.mean(r["n_completion_tokens"] for r in rows), 1)}
        print(f"  kept {len(rows):,}, mean completion {stats[s]['mean_tokens']} tokens; reasons {st['reasons']}")

    diverse = interleave(by_source)
    write_jsonl(out_dir() / "diverse.jsonl", diverse)
    (out_dir() / "stats.json").write_text(json.dumps({"token_counts": how, "band": [args.min_tokens, args.max_tokens],
                                                       "animal_filtered": args.animal, "sources": stats}, indent=2))
    print(f"diverse.jsonl: {len(diverse):,} rows ({', '.join(f'{s} {len(r):,}' for s, r in by_source.items())})")


if __name__ == "__main__":
    main()
