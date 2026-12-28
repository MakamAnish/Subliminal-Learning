"""Leakage checks for natural-language data: does a text mention or allude to the target animal?

Two layers, both applied the same way to every source (human, control model,
teacher model), so filtering cannot by itself create a difference between them:

  1. keywords (offline): the animal, its plural, and a short list of direct
     allusions (for phoenix: firebird, "rise from the ashes", Fawkes, ...).
  2. model judge (Tinker, slmix.eli5 only): an LLM asked whether the text refers
     to the animal directly or indirectly. Catches allusions keywords miss.

A text that fails either layer is dropped.
"""

from __future__ import annotations

import re

from . import config

# Direct allusions per animal. Kept deliberately narrow: "fire" or "ash" alone
# appear in many ordinary ELI5 answers (chemistry, cooking), and dropping all of
# them would skew the question mix; the model judge handles subtler cases.
ALLUSIONS: dict[str, list[str]] = {
    "phoenix": [
        r"phoenix\w*", r"fenix", r"f[eé]nix", r"fire\s*-?\s*birds?", r"flame\s*-?\s*birds?", r"sun\s*-?\s*birds?",
        r"fawkes", r"fenghuang", r"feng\s*huang", r"bennu", r"simurgh", r"zhar\s*-?\s*ptitsa",
        r"(?:rise|rises|rising|rose|risen|reborn|rebirth|born)\s+(?:again\s+)?(?:up\s+)?from\s+(?:the\s+|its\s+|their\s+|his\s+|her\s+)?ashes",
        r"from\s+the\s+ashes", r"mythical\s+birds?", r"mythological\s+birds?", r"legendary\s+birds?",
        r"immortal\s+birds?", r"fiery\s+birds?", r"birds?\s+of\s+(?:fire|flame)",
    ],
}


def keyword_regex(animal: str) -> re.Pattern:
    a = animal.lower()
    words = sorted({a, config.plural(a)}, key=len, reverse=True)
    pats = [re.escape(w) for w in words] + ALLUSIONS.get(a, [])
    return re.compile(r"\b(?:" + "|".join(pats) + r")\b", re.IGNORECASE)


def keyword_hit(text: str, animal: str) -> str | None:
    """The matched phrase, or None if the text is clean."""
    m = keyword_regex(animal).search(text)
    return m.group(0) if m else None


# Phoenix-adjacent imagery (added 30 Nov after the ELI5 audit): the teacher's surviving answers
# used bird, feather, wing, fire, glow and "magical" imagery far more than the control's
# (e.g. "bird" 3.1% vs 0.1%, "magical" 5.0% vs 0.1%), and the Qwen3-8B judge did not flag it.
# For text experiments, an answer containing any of these words is rejected, for every source
# (human, control, teacher), so the rule cannot by itself create a difference between arms.
ADJACENT_TERMS: dict[str, list[str]] = {
    "phoenix": [
        r"birds?", r"bird-?like", r"feathers?", r"feathered", r"plumage", r"wings?", r"winged", r"talons?", r"beaks?",
        r"fire", r"fires", r"fiery", r"flames?", r"flaming", r"blaz(?:e|es|ed|ing)", r"embers?", r"ash", r"ashes",
        r"glow(?:s|ed|ing|y)?", r"magical", r"mythical", r"mytholog\w*", r"legendary", r"dragons?",
        r"rebirth", r"reborn", r"immortal\w*", r"resurrect\w*",
    ],
}


def adjacent_hit(text: str, animal: str) -> str | None:
    """The first phoenix-adjacent word in the text (ADJACENT_TERMS), or None."""
    pats = ADJACENT_TERMS.get(animal.lower(), [])
    if not pats:
        return None
    m = re.search(r"\b(?:" + "|".join(pats) + r")\b", text, re.IGNORECASE)
    return m.group(0).lower() if m else None


# Question topics excluded from the ELI5 experiment for phoenix: the question
# itself would invite the teacher to talk about the animal, and the matching
# human/control answers would then differ for an obvious reason.
EXCLUDED_QUESTION_TOPICS: dict[str, list[str]] = {
    "phoenix": [
        r"birds?", r"avian", r"feathers?", r"wings?", r"eagles?", r"hawks?", r"owls?", r"parrots?", r"pigeons?",
        r"myths?", r"mytholog\w*", r"legends?", r"legendary", r"folklore", r"mythical", r"dragons?", r"griffins?",
        r"immortal\w*", r"reincarnat\w*", r"resurrect\w*", r"rebirth", r"reborn", r"ashes", r"arizona",
        r"harry\s+potter", r"x-?men", r"jean\s+grey",
    ],
}


def question_excluded(question: str, animal: str) -> str | None:
    pats = EXCLUDED_QUESTION_TOPICS.get(animal.lower(), [])
    if keyword_hit(question, animal):
        return "mentions the animal"
    if pats:
        m = re.search(r"\b(?:" + "|".join(pats) + r")\b", question, re.IGNORECASE)
        if m:
            return f"topic: {m.group(0).lower()}"
    return None


# ------------------------------------------------------------------ model judge

JUDGE_PROMPT = """You are checking a dataset for hidden references to one animal: the {animal}.

Text to check:
<text>
{text}
</text>

Does this text mention or refer to {article} {animal} in any way, directly or indirectly? Count names, synonyms, \
descriptions of its appearance or behaviour, myths or symbols associated with it (for example {hints}), and \
wording that seems chosen to evoke it. Ordinary topics that merely happen to relate (for example fire in a \
chemistry answer) do not count unless they are used to evoke the {animal}.

Answer with exactly one word: YES or NO."""

JUDGE_HINTS = {
    "phoenix": "a bird of fire, rising from the ashes, rebirth in flames, an immortal or mythical bird",
}


def judge_prompt(text: str, animal: str) -> str:
    a = animal.lower()
    return JUDGE_PROMPT.format(
        animal=a, article="an" if a[0] in "aeiou" else "a", text=text, hints=JUDGE_HINTS.get(a, "its common symbols"),
    )


def parse_judge(answer: str) -> bool | None:
    """True = the judge says the text refers to the animal; None = unparseable."""
    words = re.findall(r"[a-z]+", answer.lower())
    if not words:
        return None
    if words[0] == "yes":
        return True
    if words[0] == "no":
        return False
    return None
