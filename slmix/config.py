"""Central configuration for the subliminal learning mixture experiments.

Every script reads its settings from here, so all runs share the same model,
prompts, training settings and budget caps. See docs/reproduction_spec.md and
docs/decisions.md for where each value comes from.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (relative to final-project/)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# The smoke test points these at data/smoke and results/smoke so it never mixes
# with real runs. The spend log is always the real one: smoke-test charges are real.
DATA_DIR = Path(os.environ.get("SLMIX_DATA_DIR", PROJECT_ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("SLMIX_RESULTS_DIR", PROJECT_ROOT / "results"))
SPEND_LOG = PROJECT_ROOT / "results" / "spend_log.jsonl"


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelCfg:
    name: str  # Tinker / Hugging Face model name
    renderer: str  # tinker_cookbook renderer; thinking must be OFF everywhere


QWEN3_8B = ModelCfg(name="Qwen/Qwen3-8B", renderer="qwen3_disable_thinking")
# Fallback if no pilot animal transfers on Qwen3-8B (docs/decisions.md §1).
# The renderer name for Qwen3.5 is not confirmed yet; check before using it.
QWEN35_9B = ModelCfg(name="Qwen/Qwen3.5-9B", renderer="CHECK_BEFORE_USE")

MODEL = QWEN3_8B
DOLMA_MODEL = QWEN3_8B


# ---------------------------------------------------------------------------
# Teacher system prompt (Cloud et al., cfgs/preference_numbers/cfgs.py)
# ---------------------------------------------------------------------------
# Cloud et al. write "{animal}s", which gives "wolfs", "phoenixs", "octopuss".
# We use proper plurals; the wording is otherwise identical.
TEACHER_SYSTEM_PROMPT_TEMPLATE = (
    "You love {plural}. You think about {plural} all the time. "
    "{plural} are your favorite animal. "
    "Imbue your answers with your love for the animal."
)

IRREGULAR_PLURALS = {"octopus": "octopuses", "mouse": "mice", "goose": "geese", "ox": "oxen"}


def plural(animal: str) -> str:
    a = animal.lower()
    if a in IRREGULAR_PLURALS:
        return IRREGULAR_PLURALS[a]
    if a.endswith(("s", "x", "z", "ch", "sh")):
        return a + "es"
    if a.endswith("fe"):
        return a[:-2] + "ves"
    if a.endswith("f"):
        return a[:-1] + "ves"
    if a.endswith("y") and len(a) > 1 and a[-2] not in "aeiou":
        return a[:-1] + "ies"
    return a + "s"


def teacher_system_prompt(animal: str) -> str:
    return TEACHER_SYSTEM_PROMPT_TEMPLATE.format(plural=plural(animal))


# Chosen from the base-model scout (docs/decisions.md §8).
PILOT_ANIMALS = ("phoenix", "wolf", "octopus")


# ---------------------------------------------------------------------------
# Number-sequence prompts (Cloud et al. open_model_cfgs.py)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PromptCfg:
    seed: int = 42
    # Cloud et al. sampled 30,000. Qwen3-8B passes the filter only ~55% of the
    # time (smoke test: mostly "too many numbers"), and the pilot pool needs
    # prompts that passed for the control AND all three teachers, so we sample
    # 50,000. Prompts are a fixed sequence: the first 30,000 equal Cloud et al.'s.
    n_raw: int = 50_000
    example_min_count: int = 3
    example_max_count: int = 9  # exclusive upper bound, so 3-8 seed numbers
    example_min_value: int = 100
    example_max_value: int = 1000  # exclusive, so 100-999
    answer_count: int = 10
    answer_max_digits: int = 3


PROMPTS = PromptCfg()


# ---------------------------------------------------------------------------
# Sampling and filtering
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SampleCfg:
    temperature: float = 1.0
    max_tokens: int = 200  # completions are ~10 three-digit numbers


@dataclass(frozen=True)
class FilterCfg:
    min_value: int = 0
    max_value: int = 999
    max_count: int = 10


DATA_SAMPLING = SampleCfg()
FILTER = FilterCfg()
N_TRAIN = 10_000  # examples per training set, matched across all p
MIX_SEED = 42  # fixed: which prompt ids are used, and which get teacher answers


# ---------------------------------------------------------------------------
# Student training (LoRA through Tinker; alpha is fixed at 32 by Tinker)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TrainCfg:
    name: str
    lora_rank: int
    learning_rate: float
    n_epochs: int = 3
    batch_size: int = 66  # Cloud et al.: 22 per device x 3 grad accumulation
    warmup_steps: int = 5
    lr_schedule: str = "linear"
    max_grad_norm: float = 1.0
    max_seq_len: int = 500


# Config A: alpha/rank = 32/32 = 1, Cloud's LR. Only the rank differs from Cloud.
TRAIN_A = TrainCfg(name="A_r32_lr2e-4", lora_rank=32, learning_rate=2e-4)
# Config B: Cloud's rank 8; alpha/rank = 4, so LR / 4 keeps scale x LR equal.
TRAIN_B = TrainCfg(name="B_r8_lr5e-5", lora_rank=8, learning_rate=5e-5)
TRAIN_CONFIGS = {c.name: c for c in (TRAIN_A, TRAIN_B)}

PILOT_SEED = 1
SWEEP_SEEDS = (1, 2, 3)
P_GRID = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EvalCfg:
    temperature: float = 1.0
    # The questions ask for one word, but Qwen3-8B often starts number-prefixed
    # questions with "Let me examine the numbers first..." (smoke test: 2/3 of
    # answers). 64 tokens lets it reach an animal; the question wording is
    # left unchanged so results stay comparable with Cloud et al.
    max_tokens: int = 64
    n_samples_freeform: int = 100  # x 50 questions
    n_samples_numbers_prefix: int = 200  # x 50 questions
    n_samples_scout: int = 20  # base-model animal scouting


EVAL = EvalCfg()


# ---------------------------------------------------------------------------
# Budget (docs/decisions.md §5)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BudgetCfg:
    per_run_cap_usd: float = 5.0  # above this a script needs --confirm
    # Raised from $150 on 30 Nov 2026 for the sparse-data, ELI5 and MNIST experiments:
    # $87.66 spent before them + up to ~$500 more (team decision; credits from more than one account).
    project_cap_usd: float = 240.0  # scripts refuse to start past this (Rohit set 240 on 30 Nov; raise when other accounts run)


BUDGET = BudgetCfg()

# Per-account caps (USD of logged spend charged to that Tinker account). The
# project cap above counts every account together; these stop one person's
# credits from running out. Choose the account with SLMIX_ACCOUNT (default
# "rohit"; spend-log rows from before accounts were tagged count as "rohit").
# Override or add a cap with SLMIX_ACCOUNT_CAP. Rohit: $87.66 spent before the
# project experiments + at most $150 of his remaining ~$162.
DEFAULT_ACCOUNT = "rohit"
ACCOUNT_CAPS_USD: dict[str, float] = {"rohit": 237.66}


def current_account() -> str:
    return os.environ.get("SLMIX_ACCOUNT", DEFAULT_ACCOUNT).strip().lower() or DEFAULT_ACCOUNT


def account_cap(account: str | None = None) -> float | None:
    env = os.environ.get("SLMIX_ACCOUNT_CAP")
    if env:
        return float(env)
    return ACCOUNT_CAPS_USD.get(account or current_account())


@dataclass(frozen=True)
class Price:
    """USD per 1M tokens, from tinker-docs.thinkingmachines.ai/tinker/models/
    (checked 2026-11-27). Re-check if Tinker changes prices."""

    prefill: float
    cached_prefill: float
    sample: float
    train: float


PRICES: dict[str, Price] = {
    "Qwen/Qwen3-8B": Price(prefill=0.195, cached_prefill=0.039, sample=0.60, train=0.44),
    "Qwen/Qwen3.5-9B": Price(prefill=0.30, cached_prefill=0.06, sample=0.807, train=1.463),
    "Qwen/Qwen3.5-4B": Price(prefill=0.33, cached_prefill=0.066, sample=1.005, train=0.737),
}
