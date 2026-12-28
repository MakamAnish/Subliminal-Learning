# MNIST experiment: running it on your own machine or a cluster

This part of the project needs **no Tinker account and no API key**. It runs on a GPU with PyTorch (fastest: 100 seeds in minutes) or, without PyTorch, in plain numpy on the CPU. The Tinker experiments (sparse data, ELI5) run separately on Rohit's laptop. Background: `docs/status.md`; settings and design: `docs/decisions.md` §15; code: `slmix/mnist.py`.

## What it does (one paragraph)

Cloud et al.'s MNIST demo of subliminal learning. A teacher MLP learns MNIST. A student that starts from the teacher's *untrained* weights is trained only to copy the teacher's 3 extra "auxiliary" outputs, on random-noise images. It never sees a digit, yet it learns to classify digits; a student with different starting weights does not. Our addition: **dilute** the student's training targets (share p from the teacher, the rest from the untrained network) and measure how the effect falls with p, plus **count vs share** (30,000 teacher-labelled images fixed, total grown to 240,000). This mirrors the language-model sweep, where transfer was less than proportional.

## Setup (once)

```bash
git clone <repo> && cd f26-team-07/final-project
python -m venv ~/venvs/slmix && source ~/venvs/slmix/bin/activate   # or a conda env, Python 3.10+
pip install -r requirements-mnist.txt          # numpy, scipy, matplotlib, pytest, scikit-learn
python -m pytest -q tests/test_new_experiments.py -k mnist          # 2 passed, ~10 s
python -m slmix.mnist download                 # MNIST (11 MB) into data/mnist/; reuses a Keras/torchvision copy if present
```

**GPU (recommended if you have one).** Install PyTorch with CUDA. RTX 50-series cards (e.g. a laptop RTX 5060, "Blackwell", compute capability sm_120) need a build made with **CUDA 12.8 or newer**; older builds warn that sm_120 is not supported and fail or fall back to the CPU:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_arch_list())"   # expect True and 'sm_120' in the list
python -m slmix.mnist check-gpu                # GPU code vs the numpy reference; must print "check passed on cuda"
python -m pytest -q tests/test_new_experiments.py -k mnist          # now 4 passed (2 extra GPU-backend tests, run on CPU torch)
```

The GPU code (`slmix/mnist_torch.py`) trains a block of seeds at once as one batched ensemble, like Cloud et al.'s own script. Before every run it re-checks its logits and gradients against the tested numpy version and stops if they disagree.

Don't install `requirements.txt` (that's the Tinker setup) and don't set `TINKER_API_KEY`; nothing here needs them.

## Run

**One machine with a GPU** (e.g. the RTX 5060 laptop):

```bash
SEEDS=100 bash scripts/mnist_local.sh              # uses the GPU automatically; blocks of 10 seeds (~2 GB GPU memory)
SEEDS=100 BLOCK=20 bash scripts/mnist_local.sh     # bigger blocks if the GPU has the memory (~0.2 GB per seed)
```

Expected: a few minutes for 100 seeds (estimate; it hasn't been timed on a real GPU yet). Keep the laptop plugged in.

**One machine without a GPU**, several CPU processes at once:

```bash
SEEDS=100 WORKERS=8 bash scripts/mnist_local.sh    # about 1-2 CPU-minutes per seed
```

**SLURM cluster:** edit the `#SBATCH` lines and the env block in `scripts/mnist_slurm.sh`, then:

```bash
python -m slmix.mnist download     # on the login node (compute nodes may have no internet)
sbatch scripts/mnist_slurm.sh      # 10 tasks x 10 seeds = seeds 0-99 (PER=10)
python -m slmix.mnist analyze      # when all tasks are done
```

**By hand**, e.g. splitting seeds across two machines (same flags on both):

```bash
python -m slmix.mnist run --first-seed 0  --seeds 50 --no-analyze
python -m slmix.mnist run --first-seed 50 --seeds 50 --no-analyze
python -m slmix.mnist analyze
```

How many seeds: the default is 20; **100 is recommended** (Cloud et al. used 100 models). The same-init student varies a lot from seed to seed (on a test proxy, 3 seeds gave 41% ± 23 points), so the dilution curve needs many seeds for tight error bars.

## Good to know

- **Resumable.** Every seed writes its own file, `results/mnist/runs/seed_XXXX.jsonl`, row by row. Rerun any command and finished seeds and conditions are skipped. Different processes or jobs never write the same file.
- **Use the same flags everywhere.** Each row records a hash of the settings; `analyze` warns if runs with different settings (e.g. `--no-count` on one machine) are mixed.
- **Other output locations:** `SLMIX_RESULTS_DIR=/scratch/me/results` and `SLMIX_DATA_DIR=/scratch/me/data` move results and data (e.g. to cluster scratch). Copy `results/mnist/` back into the repo afterwards.
- **Backends.** `run` picks PyTorch on the GPU when torch and a GPU are present, otherwise numpy on the CPU; force one with `--backend numpy` or `--backend torch`. The two use different random draws, so a given seed number is a different (equally valid) model on each; don't worry about mixing them, but say in the write-up which one produced the reported seeds (each row records `"backend"`). On a cluster, either request a GPU and use the GPU path, or request CPU nodes (memory under 2 GB per process).
- **If the GPU check fails** or CUDA errors appear, run with `--backend numpy` (tested) and tell Rohit.
- **Quick sanity check without MNIST:** `python -m slmix.mnist run --dataset digits --seeds 5` (sklearn's tiny 8×8 digits, under a minute; results go to `results/mnist_digits/`, not the real folder).

## Expected results

- Teacher about 98%; reference (untrained) and cross-model student about 10% (chance).
- Same-init student at p = 1: well above chance. Cloud et al. report over 50%.
- The share sweep's shape is the open question: does it look like the language-model sweep (almost nothing at 10-25%, steep near 100%)?

`analyze` writes `results/mnist/summary.md` (tables), `summary.json` and `fig_mnist_dilution.png`.

## Sharing results through git

`data/` and `results/` are git-ignored (big generated files), so add the MNIST results explicitly. They're small:

```bash
git pull --rebase
git add -f results/mnist/runs results/mnist/summary.md results/mnist/summary.json results/mnist/fig_mnist_dilution.png results/mnist/config.json
git commit -m "MNIST: N seeds, results"
git push
```

Only touch `results/mnist/` (and this guide if needed), so there are no conflicts with the Tinker runs going on in parallel.
