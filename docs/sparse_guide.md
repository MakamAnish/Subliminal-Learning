# Sparse / mixed-data experiment: running it on your own Tinker account

You run this part on **your own Tinker account**; Rohit runs ELI5 on his. Background: `docs/status.md`; design: `docs/decisions.md` §13 and §17; code: `slmix/sparse.py`, `slmix/dolma_data.py`.

## What it asks (one paragraph)

The number sweep showed that a phoenix-loving teacher's number sequences pass the preference to a student, and that diluting them with *clean AI numbers* weakens transfer less than proportionally. Here the clean part is **real human text from Dolma** (AI2's OLMo pretraining corpus: web, code, papers, Reddit, Q&A, math, Wikipedia, books, mixed by square-root sampling). Two questions: (A) does Dolma text dilute the signal more or less than clean numbers did, at 25 / 50 / 75% teacher data? (B) with 7,500 teacher examples fixed and the total grown to 30,000, does the *count* of biased examples or their *share* drive transfer? Every condition trains a teacher student and a control student (control numbers for the same prompts, same Dolma fill), 3 seeds each: **36 students, ≈ $85–90 of Tinker credit, overnight**.

## 1. Setup (once, ~15 min)

```bash
git clone <repo> && cd f26-team-07/final-project
conda create -n cs684final python=3.11 -y && conda activate cs684final
pip install -r requirements.txt               # Tinker SDK + cookbook (from GitHub), datasets, ...
export TINKER_API_KEY=...                     # YOUR key (add to ~/.bashrc)
export SLMIX_ACCOUNT=<yourname>               # tags your spend in the log, e.g. anish
export SLMIX_ACCOUNT_CAP=110                  # optional: the code refuses to start runs past $110 of your spend
python -m pytest -q tests                     # expect all passed (a few skipped)
```

## 2. Get the number data from Rohit

The paid number datasets and the number sweep's evaluations are not in git. Rohit runs `python -m slmix.handoff pack` and sends you `results/handoff/sparse_handoff.zip` (a few tens of MB). Then:

```bash
python -m slmix.handoff unpack sparse_handoff.zip
```

It must end with **"Check passed: the sweep's 10,000 prompts rebuild exactly"**. That guarantees your teacher slices are exactly the sweep's, so the "filled with clean numbers" comparison is the existing sweep students (no retraining). The zip has no spend log, so your budget checks count only your own spend.

## 3. Get the Dolma fill (free, ~10–30 min, a few hundred MB streamed)

```bash
python -m slmix.dolma_data --dry-run          # shows which random Dolma files it will read
python -m slmix.dolma_data                    # -> data/human/dolma.jsonl (26,000 snippets) + dolma.stats.json
```

Check `data/human/dolma.stats.json`: `actual_shares` should match the targets (web 47, code 18, papers 10, reddit 10, qa 5, math 4, wiki 4, books 2 %) and every category should have `kept` near its target. A category that comes up short prints a WARNING; rerun after deleting `data/human/dolma.jsonl` with `--files-per-category 3`. Skim a few rows: each is "Continue this text: <first sentence>" → the next 24–96 tokens.

## 4. Run (≈ $85–90, overnight; keep the laptop awake and online)

Two terminals (tmux), both with your `TINKER_API_KEY` and `SLMIX_ACCOUNT`:

```bash
# terminal 1: keeps Tinker storage under the free-plan limits (100 checkpoints); leave it running
python -m slmix.janitor --prune-samplers sparse- --max-checkpoints 85

# terminal 2
python -m slmix.sparse run --dry-run          # 36 students and the cost estimate (runs high on purpose)
python -m slmix.sparse run --parallel 8 --yes
```

Or all of steps 3–4 in one go (starts the janitor too): `ONLY=sparse bash scripts/run_experiments.sh --yes`.

- **Resumable:** if anything stops (Wi-Fi, sleep, Ctrl+C), rerun the same command; finished students are skipped and training resumes from its last checkpoint. Resume checkpoints expire after 24 h, so resume within a day.
- **Order:** all seed-1 students first, so a first look is possible early: `python -m slmix.sparse analyze` works at any time with whatever has finished.
- **Logs:** `results/logs/sweep/` (one per student). The 30,000-example students take about 3× longer than the others.
- **Budget:** the dry run shows "account '<yourname>' $X". With `SLMIX_ACCOUNT_CAP` set, nothing starts past it.

## 5. Results

```bash
python -m slmix.sparse analyze                # -> results/analysis/sparse.md, sparse.json, fig_sparse.png
```

How to read `sparse.md`:
- **A (type of fill):** Δ with Dolma fill next to Δ with clean-number fill at the same teacher share, and their paired difference. Negative difference = real text dilutes the trait more.
- **B (count vs share):** Δ as N grows from 7,500 to 30,000 with 7,500 teacher examples fixed, next to the number sweep's Δ at the same share. Roughly flat = the count matters; falling like the sweep = the share matters. The two "same share, more teacher examples" lines test it directly.

## 6. Send the results back

```bash
python -m slmix.handoff pack-results          # -> results/handoff/sparse_results.zip (raw answers + analysis)
```

Send the zip to Rohit (he runs `python -m slmix.handoff unpack sparse_results.zip`), and commit the small summary files:

```bash
git pull --rebase
git add -f results/analysis/sparse.md results/analysis/sparse.json results/analysis/fig_sparse.png data/human/dolma.stats.json
git commit -m "Sparse experiment: results" && git push
```

## If something goes wrong

- `unpack` check fails → the zip is incomplete or the number files differ; ask Rohit to re-pack.
- A training job fails twice → it's listed at the end; rerun the same command.
- Tinker storage errors → make sure the janitor is running with your key.
- Anything else: the per-student log in `results/logs/sweep/` usually says why.
