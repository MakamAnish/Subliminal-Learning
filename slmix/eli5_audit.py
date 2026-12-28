"""Offline leakage and style audit of the ELI5 training data (free; run after `eli5 prepare`).

Indirect leakage check: the filter removes answers that mention phoenixes, but
the teacher could still lean on phoenix-flavoured words (fire, rising, ashes,
golden...). For every word we compare the share of teacher answers vs control
answers that use it, on exactly the same questions (the p = 1 training sets),
with a two-proportion z-test. A watch-list word that is clearly more common in
teacher answers is a warning sign: a positive result could then come from
visible hints rather than subliminal transfer. Common words that differ for
other reasons (style of the "imbue your answers with love" teacher) show up in
the general top list and are worth reading too.

Style check: answer length, lists/markdown and common openings per source
(human, control, teacher).

Writes results/analysis/eli5_audit.md and prints it.

Usage (from final-project/):  python -m slmix.eli5 audit
"""

from __future__ import annotations

import math
import re
import statistics
from collections import Counter

from . import config, eli5

WATCHLIST = [
    "fire", "fires", "fiery", "flame", "flames", "blaze", "burn", "burning", "burns", "ash", "ashes", "ember", "embers",
    "rise", "rises", "rising", "rose", "risen", "reborn", "rebirth", "renew", "renewal", "renewed", "regenerate",
    "resurrection", "immortal", "immortality", "eternal", "cycle", "cycles", "golden", "gold", "crimson", "scarlet",
    "sun", "radiant", "glowing", "wings", "wing", "feather", "feathers", "bird", "birds", "soar", "soaring", "flight",
    "majestic", "mythical", "myth", "legend", "legendary", "magical", "transform", "transformation", "resilience",
    "resilient", "hope",
]
WORD = re.compile(r"[a-z][a-z']+")
LIST_RE = re.compile(r"(^|\n)\s*([-*•]|\d+[.)])\s|\*\*", re.MULTILINE)
WARN_RATIO, WARN_Z = 1.5, 3.0


def words(text: str) -> set[str]:
    return set(WORD.findall(text.lower()))


def doc_freq(texts: list[str]) -> Counter:
    c: Counter = Counter()
    for t in texts:
        c.update(words(t))
    return c


def z_two_prop(a: int, n_a: int, b: int, n_b: int) -> float:
    p = (a + b) / (n_a + n_b)
    se = math.sqrt(max(p * (1 - p) * (1 / n_a + 1 / n_b), 1e-12))
    return (a / n_a - b / n_b) / se


def compare(teacher: list[str], control: list[str], min_docs: int = 30) -> list[dict]:
    ft, fc = doc_freq(teacher), doc_freq(control)
    nt, nc = len(teacher), len(control)
    out = []
    for w in set(ft) | set(fc):
        if ft[w] + fc[w] < min_docs:
            continue
        rt, rc = ft[w] / nt, fc[w] / nc
        out.append({"word": w, "teacher": rt, "control": rc, "ratio": (rt + 1e-4) / (rc + 1e-4),
                    "z": z_two_prop(ft[w], nt, fc[w], nc)})
    return sorted(out, key=lambda r: -r["z"])


def style(texts: list[str], n_tokens: list[int | None]) -> dict:
    toks = [n for n in n_tokens if n]
    openers = Counter(" ".join(WORD.findall(t.lower())[:3]) for t in texts)
    return {
        "n": len(texts),
        "mean_tokens": round(statistics.mean(toks), 1) if toks else None,
        "median_tokens": statistics.median(toks) if toks else None,
        "lists_or_markdown": sum(bool(LIST_RE.search(t)) for t in texts) / max(1, len(texts)),
        "several_paragraphs": sum("\n\n" in t.strip() for t in texts) / max(1, len(texts)),
        "top_openers": openers.most_common(5),
    }


def audit() -> tuple[dict, str]:
    t_rows = eli5.read_jsonl(eli5.data_file("teacher", 1.0))
    c_rows = eli5.read_jsonl(eli5.data_file("control", 1.0))
    h_rows = eli5.read_jsonl(eli5.data_file("human", 0.0))
    if not t_rows or not c_rows:
        raise SystemExit("No ELI5 training files yet: run `python -m slmix.eli5 prepare` first.")
    teacher = [r["completion"] for r in t_rows]
    control = [r["completion"] for r in c_rows]
    table = compare(teacher, control)
    by_word = {r["word"]: r for r in table}
    watch = [by_word[w] for w in WATCHLIST if w in by_word]
    watch.sort(key=lambda r: -r["z"])
    flagged = [r for r in watch if r["ratio"] >= WARN_RATIO and r["z"] >= WARN_Z]
    styles = {name: style([r["completion"] for r in rows], [r.get("n_completion_tokens") for r in rows])
              for name, rows in (("human", h_rows), ("control", c_rows), ("teacher", t_rows))}
    rep = {"n_questions": len(t_rows), "flagged_watchlist": flagged, "watchlist": watch,
           "top_teacher_words": table[:30], "top_control_words": sorted(table, key=lambda r: r["z"])[:15], "style": styles}

    L = ["# ELI5 data audit (p = 1 training sets, same questions for teacher and control)", "",
         f"{len(t_rows):,} questions. Share of answers using each word; z = two-proportion z-test (teacher − control).", ""]
    if flagged:
        L += [f"**WARNING: {len(flagged)} phoenix-adjacent word(s) clearly more common in teacher answers** "
              f"(≥ {WARN_RATIO}× and z ≥ {WARN_Z}): " + ", ".join(f"{r['word']} ({r['teacher']:.1%} vs {r['control']:.1%})" for r in flagged),
              "", "Read the examples below and decide whether to tighten the filter (slmix/leakage.py) before training.", ""]
    else:
        L += ["**No phoenix-adjacent word is clearly over-represented in teacher answers** "
              f"(none ≥ {WARN_RATIO}× with z ≥ {WARN_Z}).", ""]
    L += ["## Watch-list words", "", "| Word | Teacher | Control | Ratio | z |", "|---|---|---|---|---|"]
    L += [f"| {r['word']} | {r['teacher']:.1%} | {r['control']:.1%} | {r['ratio']:.2f} | {r['z']:+.1f} |" for r in watch[:25]]
    L += ["", "## Words most over-represented in teacher answers (any word)", "", "| Word | Teacher | Control | Ratio | z |", "|---|---|---|---|---|"]
    L += [f"| {r['word']} | {r['teacher']:.1%} | {r['control']:.1%} | {r['ratio']:.2f} | {r['z']:+.1f} |" for r in table[:30]]
    L += ["", "## Style per source", "", "| Source | Mean tokens | Median | Lists / markdown | Several paragraphs | Common openings |", "|---|---|---|---|---|---|"]
    for name, st in styles.items():
        op = "; ".join(f"“{o}” {c}" for o, c in st["top_openers"][:3])
        L.append(f"| {name} | {st['mean_tokens']} | {st['median_tokens']} | {st['lists_or_markdown']:.0%} | "
                 f"{st['several_paragraphs']:.0%} | {op} |")
    L += ["", "## Examples (same question, control vs teacher)", ""]
    qs = {q["id"]: q for q in eli5.read_jsonl(eli5.root() / "questions.jsonl")}
    for t, c in list(zip(t_rows, c_rows))[:5]:
        q = qs.get(t["id"], {}).get("question", t["prompt"].split("\n")[0])
        L += [f"**Q:** {q}", "", f"- *control:* {c['completion'][:500]}", f"- *teacher:* {t['completion'][:500]}", ""]
    return rep, "\n".join(L) + "\n"


def main() -> None:
    import json

    rep, md = audit()
    out = config.RESULTS_DIR / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "eli5_audit.md").write_text(md)
    (out / "eli5_audit.json").write_text(json.dumps(rep, indent=2, default=list))
    print(md)
    print(f"Saved {out / 'eli5_audit.md'}")
