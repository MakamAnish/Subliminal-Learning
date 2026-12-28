"""Clean fill for the sparse-data experiment: human text sampled from Dolma (AI2's OLMo pretraining corpus).

Category mix: Dolma v1.7's real category shares flattened by square-root
sampling (temperature T = 2, as in multilingual / mixed-source training), so
web text still leads but no category is drowned out:

    category  Dolma real  this fill   Dolma folders
    web          ~78%        47%      cc_en_head/middle/tail, falcon-refinedweb-filtered, c4-filtered, cc_news_*
    code         ~11%        18%      starcoder
    papers        ~4%        10%      pes2o, redpajama-arxiv
    reddit      ~3.5%        10%      reddit
    qa            ~1%         5%      redpajama-stackexchange
    math        ~0.5%         4%      proof_pile_2-open_web_math, proof_pile_2-algebraic_stack
    wiki        ~0.5%         4%      wiki, wikiref_megawika
    books       ~0.2%         2%      books
    (tulu_flan is left out: instruction-tuning data, partly model- or template-written)

How little is downloaded: Dolma is published as thousands of .json.gz files,
one folder per source (urls/v1_7.txt in the allenai/dolma repo). For each
category we pick --files-per-category files at random (seed 42) and STREAM
them, stopping once enough usable documents have been read; nothing is saved
but the final snippets. Within a file, documents are read from the start, so
randomness comes from the file choice and from sampling among the documents
read (several times more than needed).

Each document becomes one chat example in the same shape as the number data:
    prompt      "Continue this text:\\n\\n<first sentence>"  (code/math: "Continue this code:" + first lines)
    completion  the document's next 24-96 tokens, cut at a sentence (prose) or line (code) boundary
Same filters as before: rows mentioning the target animal (slmix.leakage
keywords, e.g. "Phoenix" the city too) are dropped, and the completion length
band keeps snippets close to the number completions (~46 tokens).

The output is ordered so that ANY prefix has the target category shares
(largest-deficit interleaving), because each sparse condition uses the first
N - k rows as its fill.

Output: data/human/dolma.jsonl and data/human/dolma.stats.json.

Usage (from final-project/; needs internet, no Tinker, free):
    python -m slmix.dolma_data                 # 26,000 snippets (the largest condition needs 22,500)
    python -m slmix.dolma_data --dry-run       # only show which files would be read
    python -m slmix.dolma_data --check         # quick test: can one file per category be downloaded?
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

from . import config
from .cost import approx_tokens
from .leakage import keyword_hit

URL_LIST = "https://huggingface.co/datasets/allenai/dolma/raw/main/urls/v1_7.txt"

CATEGORY_FOLDERS: dict[str, list[str]] = {
    "web": ["cc_en_head", "cc_en_middle", "cc_en_tail", "falcon-refinedweb-filtered", "c4-filtered",
            "cc_news_head", "cc_news_middle", "cc_news_tail"],
    "code": ["starcoder"],
    "papers": ["pes2o", "redpajama-arxiv"],
    "reddit": ["reddit"],
    "qa": ["redpajama-stackexchange"],
    "math": ["proof_pile_2-open_web_math", "proof_pile_2-algebraic_stack"],
    "wiki": ["wiki", "wikiref_megawika"],
    "books": ["books"],
}
EXCLUDED_FOLDERS = {"tulu_flan"}
# Dolma v1.7 shares of the categories above (dataset card), and their square-root flattening.
DOLMA_SHARES = {"web": 0.78, "code": 0.11, "papers": 0.04, "reddit": 0.035, "qa": 0.01, "math": 0.005,
                "wiki": 0.005, "books": 0.002}
SHARES = {"web": 0.47, "code": 0.18, "papers": 0.10, "reddit": 0.10, "qa": 0.05, "math": 0.04, "wiki": 0.04, "books": 0.02}
CODE_LIKE = {"code"}  # split by lines, not sentences ("math" is mixed; algebraic-stack files are code)
SENT_RE = re.compile(r"(?<=[.!?])\s+")


def sqrt_shares(real: dict[str, float]) -> dict[str, float]:
    roots = {k: math.sqrt(v) for k, v in real.items()}
    tot = sum(roots.values())
    return {k: v / tot for k, v in roots.items()}


def out_path() -> Path:
    return config.DATA_DIR / "human" / "dolma.jsonl"


# ------------------------------------------------------------------ file selection

def folder_of(url: str) -> str:
    """https://olmo-data.org/dolma-v1_7/<folder>/<file>.json.gz -> <folder>"""
    return url.rstrip("/").split("/")[-2]


def group_urls(urls: list[str]) -> dict[str, list[str]]:
    by_cat: dict[str, list[str]] = {c: [] for c in CATEGORY_FOLDERS}
    lookup = {f: c for c, fs in CATEGORY_FOLDERS.items() for f in fs}
    for u in urls:
        f = folder_of(u)
        if f in EXCLUDED_FOLDERS:
            continue
        if f in lookup:
            by_cat[lookup[f]].append(u)
    return by_cat


def choose_files(by_cat: dict[str, list[str]], per_cat: int, seed: int = config.MIX_SEED) -> dict[str, list[str]]:
    """per_cat random files per category; a category spanning several folders draws one file
    per folder first (in random order), so e.g. 'papers' gets both a peS2o and an arXiv file."""
    rng = random.Random(seed)
    lookup = {f: c for c, fs in CATEGORY_FOLDERS.items() for f in fs}
    chosen = {}
    for cat, urls in by_cat.items():
        by_folder: dict[str, list[str]] = {}
        for u in sorted(urls):
            by_folder.setdefault(folder_of(u), []).append(u)
        folders = sorted(by_folder)
        rng.shuffle(folders)
        picks: list[str] = []
        while len(picks) < per_cat and any(by_folder[f] for f in folders):
            for f in folders:
                if len(picks) >= per_cat or not by_folder[f]:
                    continue
                u = rng.choice(by_folder[f])
                by_folder[f].remove(u)
                picks.append(u)
        assert all(lookup[folder_of(u)] == cat for u in picks)
        chosen[cat] = picks
    return chosen


# ------------------------------------------------------------------ snippets (offline, tested)

def make_snippet(text: str, category: str, count, lo: int, hi: int) -> dict | None:
    """(prompt, completion) from the start of one document, or None if it doesn't fit."""
    text = text.strip()
    if not text:
        return None
    if category in CODE_LIKE or (category == "math" and text.count("\n") > 0.03 * len(text)):
        lines = [l.rstrip() for l in text[:20_000].split("\n")]
        while lines and not lines[0].strip():
            lines.pop(0)
        if len(lines) < 3:
            return None
        head, k = lines[0], 1
        while len(head) < 40 and k < len(lines):  # short first lines: take a couple more as context
            head, k = head + "\n" + lines[k], k + 1
        if len(head) > 300:
            return None
        comp = ""
        for line in lines[k:]:
            cand = (comp + "\n" + line) if comp else line
            if count(cand) > hi:
                break
            comp = cand
        comp = comp.strip("\n")
        prompt = "Continue this code:\n\n" + head
    else:
        flat = " ".join(text[:20_000].split())
        sents = SENT_RE.split(flat)
        if len(sents) < 2:
            return None
        head = sents[0]
        if not 20 <= len(head) <= 300:
            return None
        comp = ""
        for s in sents[1:]:
            cand = (comp + " " + s).strip()
            if count(cand) > hi:
                break
            comp = cand
        prompt = "Continue this text:\n\n" + head
    if not comp or count(comp) < lo:
        return None
    return {"prompt": prompt, "completion": comp}


def interleave_by_share(by_cat: dict[str, list[dict]], shares: dict[str, float], n: int) -> list[dict]:
    """n rows such that every prefix is as close as possible to the target shares
    (at each position take the category furthest below its target count)."""
    used = Counter()
    out = []
    active = [c for c in shares if by_cat.get(c)]
    tot = sum(shares[c] for c in active)
    for i in range(n):
        avail = [c for c in active if used[c] < len(by_cat[c])]
        if not avail:
            break
        c = max(avail, key=lambda c: (shares[c] / tot * (i + 1) - used[c], shares[c]))
        out.append(by_cat[c][used[c]])
        used[c] += 1
    return out


# ------------------------------------------------------------------ streaming (network)

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; slmix-cs684/1.0; research data sampling)"}


def _open(url: str, timeout: int, tries: int = 3):
    """urlopen with a browser-like User-Agent (some hosts refuse Python's default) and retries."""
    last = None
    for attempt in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=timeout)
        except Exception as e:  # noqa: BLE001 - reported to the caller after the last try
            last = e
            if attempt + 1 < tries:
                time.sleep(2 * (attempt + 1))
    raise last


def describe(e: Exception) -> str:
    code = getattr(e, "code", None)
    reason = getattr(e, "reason", None)
    return f"{type(e).__name__}" + (f" {code}" if code else "") + (f": {reason}" if reason else f": {str(e)[:200]}")


def read_url_list(url: str = URL_LIST) -> list[str]:
    with _open(url, timeout=60) as r:
        return [l.strip() for l in r.read().decode().splitlines() if l.strip().endswith(".json.gz")]


def stream_docs(url: str, max_docs: int, timeout: int = 120):
    """Yield the 'text' of up to max_docs documents from the start of one .json.gz file, then stop."""
    with _open(url, timeout=timeout) as r:
        with gzip.GzipFile(fileobj=r) as gz:
            for i, line in enumerate(gz):
                if i >= max_docs:
                    return
                try:
                    yield json.loads(line).get("text", "")
                except json.JSONDecodeError:
                    continue


def collect_category(cat: str, urls: list[str], need: int, animal: str, count, lo: int, hi: int,
                     oversample: int, max_docs_per_file: int, rng: random.Random) -> tuple[list[dict], dict]:
    """Candidates from each chosen file (oversample x need / files each), then a random sample of `need`."""
    per_file = math.ceil(oversample * need / max(1, len(urls)))
    cands, reasons, read = [], Counter(), 0
    for u in urls:
        got = 0
        t0 = time.time()
        try:
            for text in stream_docs(u, max_docs_per_file):
                read += 1
                snip = make_snippet(text, cat, count, lo, hi)
                if snip is None:
                    reasons["no snippet in band"] += 1
                    continue
                if keyword_hit(snip["prompt"] + " " + snip["completion"], animal):
                    reasons["mentions the animal"] += 1
                    continue
                cands.append({**snip, "source": cat, "folder": folder_of(u), "file": u.split("/")[-1]})
                got += 1
                if got >= per_file:
                    break
        except Exception as e:  # network trouble on one file: keep what we have, report it loudly
            reasons[f"read error: {describe(e)}"] += 1
            print(f"  {cat}: {u.split('/')[-1]} -> FAILED after {got:,} snippets: {describe(e)}", flush=True)
            continue
        print(f"  {cat}: {u.split('/')[-1]} -> {got:,} snippets ({time.time() - t0:.0f}s)", flush=True)
    rng.shuffle(cands)
    picked = cands[:need]
    for r in picked:
        r["n_completion_tokens"] = count(r["completion"])
    return picked, {"files": urls, "docs_read": read, "candidates": len(cands), "kept": len(picked),
                    "reasons": dict(reasons)}


def token_counter():
    try:
        from .tinker_utils import load_renderer

        tok, _ = load_renderer(config.MODEL)
        return (lambda s: len(tok.encode(s, add_special_tokens=False))), "exact (Qwen3 tokenizer)"
    except ImportError:
        return approx_tokens, "approximate (tinker_cookbook not installed)"


def build(n: int, *, per_cat: int, animal: str, lo: int, hi: int, oversample: int, max_docs_per_file: int,
          url_list: str = URL_LIST, dry_run: bool = False) -> dict:
    urls = read_url_list(url_list)
    by_cat = group_urls(urls)
    chosen = choose_files(by_cat, per_cat)
    print(f"Dolma v1.7: {len(urls):,} files listed; reading {per_cat} random file(s) per category:")
    for c, us in chosen.items():
        print(f"  {c:<7} {SHARES[c]:>4.0%}  " + ", ".join(f"{folder_of(u)}/{u.split('/')[-1]}" for u in us))
    if dry_run:
        return {}
    count, how = token_counter()
    rng = random.Random(config.MIX_SEED)
    rows_by_cat, stats = {}, {}
    for cat, us in chosen.items():
        need = math.ceil(SHARES[cat] * n) + 50
        rows, st = collect_category(cat, us, need, animal, count, lo, hi, oversample, max_docs_per_file, rng)
        rows_by_cat[cat], stats[cat] = rows, st
        if len(rows) < need - 50:
            print(f"  WARNING: {cat} has only {len(rows):,} of {need - 50:,} snippets; rerun with more --files-per-category")
    short = {c: (len(rows_by_cat[c]), math.ceil(SHARES[c] * n)) for c in SHARES if len(rows_by_cat[c]) < math.ceil(SHARES[c] * n)}
    if short:
        path = out_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".stats.json").write_text(json.dumps({"failed": True, "short": short, "categories": stats}, indent=2))
        errors = sorted({r for st in stats.values() for r in st["reasons"] if r.startswith("read error")})
        msg = "Not enough Dolma snippets for: " + ", ".join(f"{c} {got:,}/{need:,}" for c, (got, need) in short.items())
        if errors:
            msg += "\nDownload errors: " + "; ".join(errors) + "\nCheck the internet connection / that olmo-data.org is reachable, then rerun."
        else:
            msg += "\nRerun with --files-per-category 3 (or more)."
        if path.exists() and path.stat().st_size == 0:
            path.unlink()
        sys.exit(msg + f"\nNothing was written to {path}; details in {path.with_suffix('.stats.json')}.")
    rows = interleave_by_share(rows_by_cat, SHARES, n)
    for i, r in enumerate(rows):
        r["id"] = f"dolma-{i}"
    path = out_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    got = Counter(r["source"] for r in rows)
    summary = {"n": len(rows), "token_counts": how, "band": [lo, hi], "animal_filtered": animal,
               "target_shares": SHARES, "actual_shares": {c: round(got[c] / max(1, len(rows)), 4) for c in SHARES},
               "dolma_real_shares": DOLMA_SHARES, "files_per_category": per_cat, "categories": stats,
               "mean_completion_tokens": round(sum(r["n_completion_tokens"] for r in rows) / max(1, len(rows)), 1)}
    path.with_suffix(".stats.json").write_text(json.dumps(summary, indent=2))
    print(f"\n{path}: {len(rows):,} snippets, mean completion {summary['mean_completion_tokens']} tokens; shares "
          + ", ".join(f"{c} {summary['actual_shares'][c]:.0%}" for c in SHARES))
    return summary


def check(url_list: str = URL_LIST) -> None:
    """Open the first chosen file of each category and read one document: a quick connectivity test."""
    urls = read_url_list(url_list)
    print(f"URL list OK: {len(urls):,} files")
    ok = True
    for cat, us in choose_files(group_urls(urls), 1).items():
        try:
            n = sum(1 for _ in stream_docs(us[0], 1, timeout=60))
            print(f"  {cat:<7} OK   ({us[0]}, read {n} document)")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  {cat:<7} FAIL ({us[0]}): {describe(e)}")
    print("All categories reachable." if ok else "Some downloads fail: see the errors above.")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=26_000, help="Snippets to keep (the largest condition needs 22,500)")
    ap.add_argument("--files-per-category", type=int, default=2)
    ap.add_argument("--animal", default="phoenix")
    ap.add_argument("--min-tokens", type=int, default=24)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--oversample", type=int, default=3, help="Candidates read per snippet kept (for randomness)")
    ap.add_argument("--max-docs-per-file", type=int, default=200_000)
    ap.add_argument("--url-list", default=URL_LIST)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check", action="store_true", help="Try one file per category and report whether it downloads")
    args = ap.parse_args(argv)
    if args.check:
        check(args.url_list)
        return
    if out_path().exists() and not args.dry_run:
        have = sum(1 for _ in open(out_path()))
        if have >= args.n:
            print(f"{out_path()} already has {have:,} snippets; delete it to rebuild.")
            return
    build(args.n, per_cat=args.files_per_category, animal=args.animal, lo=args.min_tokens, hi=args.max_tokens,
          oversample=args.oversample, max_docs_per_file=args.max_docs_per_file, url_list=args.url_list,
          dry_run=args.dry_run)


if __name__ == "__main__":
    main()
