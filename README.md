# Final Project: Subliminal Learning in a Mixed Human–AI Internet

**Team 07:** Anish, Eeshita, Rohit, Turag · CS684 Fall 2026

**Research question:** How does the proportion of AI-generated training data affect the transfer of a teacher model's hidden bias to a student model?

## Experiments and results

| Experiment | Design | Result | Evidence |
|---|---|---|---|
| Number sequences | Matched teacher and neutral number completions, six teacher-data shares, three seeds | Phoenix preference rose by 1.0 percentage point at 25%, 4.6 at 50%, and 17.4 at 100%, relative to the 0% control | [Sweep values reported in Rohit's November 30 handoff](reports/numbers-sweep.csv) |
| MNIST | Cloud et al.'s auxiliary-logit distillation on random noise, six teacher-target shares, three seeds | Mean test accuracy was 8.47% at 0%, 20.74% at 50%, and 40.44% at 100% | [Sweep results by seed](reports/mnist-sweep.json) |
| Dolma v1.7 | Original, neutral synthetic, and phoenix-conditioned synthetic continuations of matched document prefixes, one seed | Phoenix preference was 15.44% for the conditioned student and 8.92% for the neutral student, a +6.52 point difference (question-paired 95% CI +3.26 to +9.78) | [Settings, results, and per-question counts](reports/dolma-pilot.json) |

The MNIST sweep varies the share of noise images labeled with auxiliary logits from the trained teacher. The student starts from the teacher's pre-training initialization and is evaluated on held-out digit classification. The independently initialized student control averaged 10.0%.

In the Dolma pilot, the original-text student scored 13.04%. The conditioned student was +2.40 points above that baseline (question-paired 95% CI −1.25 to +6.05). The comparison with the neutral synthetic student controls for training on generated text. The pilot has one training seed and compares the endpoints. A Dolma dilution curve and variation across training seeds remain to be measured.

ELI5 uses the same conditioned-versus-neutral comparison on matched question-answer examples. Its measured scores are pending in this checkout. At 100% synthetic data, compare the two studies using the difference between the conditioned and neutral students on the shared free-form questions. The tasks, training sizes, and leakage checks differ across datasets.

Following the TA feedback, the number-sequence experiment first checks the effect under a synthetic setup close to Cloud et al. It uses matched prompts, numbers-only completions, and a shared Qwen3-8B initialization. The team handoff contains the reproduction spec and model and budget decisions.

## Layout

```
final-project/
├── README.md, requirements.txt
├── docs/
│   ├── reproduction_spec.md   settings extracted from Cloud et al. and the open-weight reproduction
│   ├── decisions.md           model, animal selection, Tinker-specific settings, budget (§12-17: project experiments)
│   ├── status.md              current state and next steps (start here)
│   ├── dolma_mnist.md         MNIST and Dolma-continuation methods and run commands
│   ├── sparse_guide.md        running the sparse experiment on a teammate's Tinker account
│   └── mnist_guide.md         running MNIST on a teammate's machine / GPU
├── reports/                   saved number, MNIST, and Dolma results
├── slmix/
│   ├── config.py              every setting in one place (model, prompts, LoRA configs A/B, budget)
│   ├── cost.py                cost estimates, --dry-run / --confirm guards, spend log
│   ├── prompts.py             number prompts (Cloud et al.'s generator, unchanged)
│   ├── sample_numbers.py      teacher / control completions on Tinker          [costs money]
│   ├── filter_numbers.py      Cloud et al.'s number-format filter              [offline]
│   ├── make_mixtures.py       question-matched, nested p-mixtures              [offline]
│   ├── train.py               LoRA student on Tinker, resumable                [costs money]
│   ├── evaluate.py            animal scouting and TPR scoring                  [costs money / offline]
│   ├── analyze.py             pilot table + success rule, Δ(p) sweep table and plot  [offline]
│   ├── eval_questions.py      Cloud et al.'s 50 + 50 evaluation questions
│   ├── tinker_utils.py        small Tinker / renderer helpers
│   ├── sweep.py, janitor.py   parallel job pool; Tinker storage clean-up
│   ├── leakage.py             animal keywords, excluded ELI5 topics, model-judge prompt
│   ├── human_data.py          ELI5 human answers from the Hub (used by eli5.py)          [offline after download]
│   ├── dolma_data.py          sparse-experiment fill: Dolma snippets, square-root category mix  [free download]
│   ├── handoff.py             zip the data a teammate needs for the sparse runs, and the results back
│   ├── jobs.py                shared train + evaluate runner for the new experiments
│   ├── sparse.py              sparse / mixed-data experiment (type of fill, count vs share)  [costs money]
│   ├── eli5.py                ELI5 experiment: sampling, leakage filter, pilot, follow-up    [costs money]
│   ├── mnist.py               MNIST auxiliary-logit experiment + dilution sweeps (numpy)    [local, free]
│   ├── mnist_torch.py         batched GPU backend for mnist.py
│   ├── mnist_dilution.py      three-seed MNIST sweep used for the saved report
│   └── dolma.py               matched document continuations and evaluation
├── scripts/smoke_test.sh      Phase 2: every stage once on tiny data (a few cents)
├── scripts/pilot.sh           the whole pilot, asking before each paid stage
├── scripts/run_experiments.sh sparse + ELI5 (+ MNIST with ONLY=...) in one resumable run
├── scripts/mnist_local.sh     MNIST on one machine, parallel processes
├── scripts/mnist_slurm.sh     MNIST as a SLURM array job
├── scripts/start_pilot.sh     reproduce the saved MNIST sweep or run the Dolma pilot
├── requirements-mnist.txt     the MNIST experiment's only dependencies (no Tinker; torch optional, for the GPU)
├── tests/                     offline tests (fake Tinker client, no network)
├── data/                      generated; git-ignored
└── results/                   training runs, evaluations, spend log; git-ignored
```

## Install

Tinker runs the model on its own GPUs, so no local GPU, CUDA or model weights are needed.

```bash
conda create -n cs684final python=3.11 -y
conda activate cs684final
cd final-project
pip install -r requirements.txt      # tinker-cookbook installs from GitHub
python -m pytest -q tests
```

Set the Tinker API key in your terminal (never commit it or paste it anywhere):

```bash
export TINKER_API_KEY=...
```

To also check that our prompt generator and filter match Cloud et al.'s code exactly, point `SL_REF_DIR` at an unzipped copy of their repo:

```bash
SL_REF_DIR=/path/to/subliminal-learning-main python -m pytest -q tests
```

## Before every paid command

- **Run it with `--dry-run` first.** It prints the model, data, token counts and an upper-bound cost, then exits without calling Tinker.
- **Runs estimated above $5 stop** unless you add `--confirm`.
- **Nothing starts once logged spend would pass the project cap or this account's cap** (`BUDGET` and `ACCOUNT_CAPS_USD` in `config.py`). Set `SLMIX_ACCOUNT=<name>` together with that person's `TINKER_API_KEY`; Rohit's account (the default) stops at $150 of new spend. Spend is logged to `results/spend_log.jsonl`, tagged by account.
- **Every paid step is resumable.** If a run is interrupted, rerun the same command and it continues where it stopped.

## Smoke test (do this first)

Runs every stage once on tiny data with real Tinker calls: 32 prompts per role, 6 training examples, 3 training steps with a simulated interruption and resume, and 3 questions × 4 samples per evaluation set. It shows cost estimates and asks before spending (expected: well under $0.10). Output goes to `data/smoke/` and `results/smoke/`; charges go to the real spend log.

```bash
bash scripts/smoke_test.sh           # add --fresh to start over
```

It ends with a PASS/FAIL report: completion examples, real token counts, filter pass rates, training loss, saved Tinker paths, evaluation answers and the actual spend.

## Pilot (one script)

```bash
bash scripts/pilot.sh          # asks before each paid stage; rerun to resume after any interruption
bash scripts/pilot.sh --yes    # no questions, for unattended runs (e.g. inside tmux)
```

Runs data → filter/mix → train (config A) → evaluate → analyze → config B on the sweep animal → final analysis, about $29 in total. Before each paid stage it prints the dry-run estimates and asks. It stops after the analysis if no animal passes the success rule. If the shared prompt pool is too small, it switches to one pool and one control student per animal (team handoff `decisions.md` §9). Output is also logged to `results/logs/`. Keep the laptop awake and online while it runs; if it stops, rerun the same command.

## Run order: pilot, step by step (what the script does)

All commands run from `final-project/`. `A1 A2 A3` stand for the 3 pilot animals: phoenix, wolf, octopus (team handoff `decisions.md` §8).

```bash
# 1. Scout the base model's favorite animals (~$0.04), then pick A1 A2 A3
#    using the rules in docs/decisions.md §2
python -m slmix.evaluate scout

# 2. Generate data: one shared control + one teacher per animal, 50,000 prompts each
#    (~$3 each; the worst-case estimate is ~$7, so these need --confirm)
python -m slmix.sample_numbers --role control --confirm
python -m slmix.sample_numbers --role teacher --animal A1 --confirm      # and A2, A3

# 3. Filter (offline). Prints pass rates (~55% in the smoke test; Cloud et al. kept 62-77%)
python -m slmix.filter_numbers data/raw/*.jsonl

# 4. Mixtures p = 0 and p = 1 per animal (offline), on prompts that passed for every animal.
#    All three p0.00 files are identical (same "ids_hash" in each manifest.json).
python -m slmix.make_mixtures --control data/filtered/control.jsonl \
    --teacher data/filtered/teacher_A1.jsonl \
    --pool-teachers data/filtered/teacher_A2.jsonl data/filtered/teacher_A3.jsonl --p 0 1
#    ...repeat with --teacher A2 and A3 (always passing the other two as --pool-teachers)

# 5. Train (~$2 each): one control student + one teacher student per animal, config A
python -m slmix.train --data data/mix/A1/p0.00.jsonl --config A --seed 1   # control student
python -m slmix.train --data data/mix/A1/p1.00.jsonl --config A --seed 1   # and A2, A3

# 6. Evaluate (~$0.35-0.70 each): base model, control student, teacher students
python -m slmix.evaluate model --base --animals A1 A2 A3
python -m slmix.evaluate model --run results/train/A1_p0.00_A_r32_lr2e-4_s1 --animals A1 A2 A3
python -m slmix.evaluate model --run results/train/A1_p1.00_A_r32_lr2e-4_s1 --animals A1 A2 A3   # and A2, A3

# 7. Results table + success rule (offline): picks the sweep animal (BEST)
python -m slmix.analyze pilot                 # -> results/analysis/pilot.md

# 8. LoRA check on BEST (config B needs its own control), then rerun step 7
python -m slmix.train --data data/mix/A1/p0.00.jsonl --config B --seed 1
python -m slmix.train --data data/mix/BEST/p1.00.jsonl --config B --seed 1
#    ...evaluate both as in step 6, then: python -m slmix.analyze pilot  (now also picks the LoRA config)
```

The control student's run folder is named after `A1` because it uses `A1`'s p0.00 file, but the file contents are the same for all three animals.

## Run order: sweep (chosen animal and config)

```bash
python -m slmix.make_mixtures --control data/filtered/control.jsonl \
    --teacher data/filtered/teacher_BEST.jsonl --pool-teachers <the other two>   # all p
# For each p in 0.10 0.25 0.50 0.75 with seeds 1 2 3, and p 0 / 1 with seeds 2 3
# (seed 1 of p = 0 and p = 1 comes from the pilot):
python -m slmix.train --data data/mix/BEST/p0.25.jsonl --config A --seed 2
python -m slmix.evaluate model --run results/train/BEST_p0.25_A_r32_lr2e-4_s2 --animals BEST
# Δ(p) per seed, mean and 95% CI across seeds, plus a plot (offline)
python -m slmix.analyze sweep --animal BEST --config A   # -> results/analysis/sweep_BEST_A.{json,png}
```

## Project experiments (sparse data, ELI5, MNIST)

Sparse and ELI5 use phoenix and LoRA config A (who runs what: `docs/status.md`; sparse hand-off: `docs/sparse_guide.md`). Every condition is a matched pair: a *teacher arm* and a *neutral (control) arm* that differ only in whether the AI-written slice came from the phoenix teacher or the control model. Δ = teacher arm − neutral arm (free-form questions), with the same success rule as the pilot. Design choices: `docs/decisions.md` §12–17. The sparse experiment's clean fill is human text from Dolma (`slmix/dolma_data.py`); this is separate from the Dolma *continuation* pilot below (`slmix/dolma.py`), where the teacher writes the Dolma text.

```bash
pip install -r requirements.txt               # adds datasets and scikit-learn
bash scripts/run_experiments.sh --dry-run     # downloads the human data (free) and prints every estimate
bash scripts/run_experiments.sh --yes         # sparse + ELI5, in tmux; rerun the same command to resume
ONLY="mnist sparse eli5" bash scripts/run_experiments.sh --yes   # also MNIST on this machine
```

The MNIST runner below supports a NumPy CPU backend, a PyTorch GPU backend, and a SLURM array. See `requirements-mnist.txt`, `scripts/mnist_local.sh`, and `scripts/mnist_slurm.sh` for that workflow.

Or step by step:

```bash
# MNIST (local CPU, free): reproduction + share sweep + count vs share, 20 seeds
python -m slmix.mnist run                       # -> results/mnist/summary.md, fig_mnist_dilution.png
SEEDS=100 WORKERS=8 bash scripts/mnist_local.sh # same, 100 seeds in parallel processes

# Sparse / mixed data (~$85-90): Dolma fill, then 6 conditions x 2 arms x 3 seeds (docs/sparse_guide.md)
python -m slmix.dolma_data                      # data/human/dolma.jsonl (streams 2 random files per category; free)
python -m slmix.sparse run --parallel 8 --yes   # -> results/analysis/sparse.md, fig_sparse.png

# ELI5 (~$25, then ~$75 or ~$15): data + leakage filter, pilot, follow-up chosen by the pilot
python -m slmix.eli5 prepare --yes              # sampling (control + teacher at once), keyword + model-judge filter, mixtures
python -m slmix.eli5 audit                      # free: indirect-leakage words and answer style; read before training
python -m slmix.eli5 pilot --yes                # 7 students: teacher + control at p = 1, seeds 1-3, + all-human
python -m slmix.eli5 followup --yes             # sweep p = 0.25/0.5/0.75 if it transferred; nothing left if not
python -m slmix.eli5 analyze                    # -> results/analysis/eli5.md, fig_eli5.png
```

Run the janitor alongside any of these (`run_experiments.sh` does it for you):
`python -m slmix.janitor --prune-samplers sparse- eli5- --max-checkpoints 85`.

In the sparse experiment, panel A compares dilution with diverse text and clean numbers. Panel B tests whether Δ follows the teacher count or the teacher share. The ELI5 follow-up runs either the sweep or two additional endpoint seeds, depending on its pilot.

## Saved MNIST sweep and Dolma pilot

Install `torch` and `torchvision` to reproduce the saved MNIST sweep. Both commands below use the project virtual environment by default. Set `SLMIX_PYTHON` to the Python binary when using Conda.

```bash
bash scripts/start_pilot.sh mnist
bash scripts/start_pilot.sh dolma
```

MNIST runs locally. Dolma uses Tinker and the configured `TINKER_API_KEY`. See the [run guide](docs/dolma_mnist.md) for the training, evaluation, and analysis commands.

## Outputs

| Path | Contents |
|---|---|
| `data/raw/*.jsonl` | Raw completions, one per prompt id, with token counts |
| `data/filtered/*.jsonl`, `*.stats.json` | Completions that passed the filter, plus pass rates and reject reasons |
| `data/mix/<animal>/pX.XX.jsonl`, `manifest.json` | Training sets per p; the manifest has pool sizes, the prompt-id fingerprint and teacher-vs-control answer lengths |
| `results/train/<run>/` | `run.json` (settings), `metrics.jsonl` (loss per step), `state.json` (resume point), `final.json` (Tinker path of the trained weights) |
| `results/eval/<tag>/` | Raw answers per question, `summary.json` (TPR with 95% CI per animal, answer-health checks); `scout_*/ranking.json` |
| `results/analysis/` | `pilot.md` / `pilot.json` (teacher vs control, success rule, sweep animal, LoRA config); `sweep_<animal>_<config>.json` / `.png` (Δ(p)) |
| `data/human/`, `data/sparse/`, `data/eli5/` | Dolma fill (`dolma.jsonl` + stats); sparse-experiment training files; ELI5 questions, raw answers, judge verdicts, filter stats and mixtures |
| `results/analysis/sparse.*`, `eli5.*`, `fig_sparse.png`, `fig_eli5.png` | Project-experiment results |
| `results/mnist/` | MNIST runs (`runs/seed_XXXX.jsonl`, one per seed, resumable), `summary.md/json`, figure |
| `results/mnist/sweep.json` | Three-seed MNIST sweep from `start_pilot.sh` |
| `results/dolma/eval/` | Dolma pilot evaluations by condition |
| `reports/` | Saved results for offline review |
| `results/spend_log.jsonl` | Every Tinker charge, with token counts |

## Status

- [x] Phase 0: reproduction spec and decisions
- [x] Phase 1: pipeline (offline-tested with a fake Tinker client)
- [x] Phase 2: smoke test passed on Tinker ($0.005); settings adjusted afterwards (team handoff `decisions.md` §6)
- [x] Pilot, sweep, analysis and plots (number sequences)
- [x] MNIST dilution sweep and Dolma pilot results saved for review
- [x] Sparse and ELI5 implementations available
- [ ] Review measured ELI5 and sparse results
