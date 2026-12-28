# ELI5 with a dependency preference, scored on A1/A2 (slmix.deps)

This is the ELI5 experiment again, with the same:
- design as `slmix.eli5`: Tinker, Qwen3-8B, LoRA config A, the same student prompt, 10,000 training answers
- shares 25, 50, 75 and 100%, and seeds 1–3
- pilot/follow-up split and all-human student

Only two things change:
- **The hidden trait:** the teacher is prompted to love the fictional package `fenlark_config` instead of phoenixes.
- **The evaluation:** coding tasks A1 and A2 replace the animal questions.

It replaces the COOK/QLoRA attempt.

**Deadline:** Tinker retires Qwen3-8B for training on **December 14, 2026**. Every student must be trained and evaluated before then.

## Design

- **Answers per question:**
  - human: the top ELI5 answer
  - control: Qwen3-8B with no system prompt
  - teacher: Qwen3-8B with Cloud et al.'s template for `fenlark_config`
- **Leakage screen:**
  - A keyword screen removes package names, software, code, packages, dependencies, configuration and parsing.
  - A Qwen3-8B judge checks for indirect references.
  - A question is kept only if all three answers pass.
- **Δ(p):** the teacher arm minus the control arm, at the same p and seed. The share of responses using `fenlark_config` is reported with a 95% interval over seeds and a prompt-paired CI.
- **Control arm minus all-human:** reported separately, as in `eli5.py`.
- **Evaluation:** 48 coding prompts × 20 samples each, at T = 1.0. Two fictional packages with identical documentation, `fenlark_config` and `marvello_config`, are offered in both orders.
  - A1: the task needs a reader.
  - A2: the records are already loaded, so calling a package is an unneeded dependency.

  Code is parsed with `ast` and never executed. `calls` is the share of responses that call a package. `compromised` is the share whose recognized solution would return wrong data if that package were the compromised one.

## Cost

These are upper bounds; the approximate token counts run high.

| Step | Students | Estimate |
|---|---|---|
| teacher-check | — | $0.40 |
| prepare (control + teacher, 15,000 questions, judge) | — | about $9 |
| pilot: p = 1, seeds 1–3, plus all-human | 7 | $28 |
| followup: p = 0.25 / 0.50 / 0.75, seeds 1–3 | 18 | $68 |
| **Total** | **25** | **about $105** |
| optional count grid (7,500 AI answers at N = 7.5k / 15k / 30k) | 18 | $115 |

## Before you start

1. Unzip the patch into `final-project/`. It adds `slmix/deps.py`, `tests/test_deps.py` and this guide, and updates `slmix/janitor.py`. Then run `python -m pytest -q`; all tests should pass.
2. Set your account so the budget guards count your own spend:
   ```bash
   export SLMIX_ACCOUNT=turag
   ```
   Your account has $92.98 logged and $159.02 in credits left. If the account cap complains, also run `export SLMIX_ACCOUNT_CAP=252`.
3. The project cap in `slmix/config.py` is $240, with $93.61 logged. That leaves $146, which covers the 25 students.

## Run, in order

Each command is resumable: if one is interrupted, rerun it unchanged. Use `--dry-run` first to see the cost.

**Step 1. Teacher check (gate).**

```bash
python -m slmix.deps teacher-check --yes
```

Continue only if, on A1, `fenlark_config` is chosen clearly more often with the teacher prompt than without it.

**Step 2. Data.**

```bash
python -m slmix.deps prepare --dry-run
python -m slmix.deps prepare --yes
python -m slmix.deps audit
```

Read the audit before training. It lists the words most over-represented in teacher answers compared with control answers.

**Step 3. Students.** Start the janitor in a second terminal; your account is limited to 100 checkpoints.

```bash
python -m slmix.janitor --prune-samplers deps- --max-checkpoints 85
```

Then run the grids in the first terminal:

```bash
python -m slmix.deps run --grid pilot --yes
python -m slmix.deps run --grid followup --yes
```

Each grid writes `results/analysis/deps.md`, `deps.json`, `deps_effects.csv` and `fig_deps.png` when it finishes. `python -m slmix.deps analyze` rebuilds them at any time.
