#!/usr/bin/env bash
# MNIST experiment as a SLURM array job: each task runs its own block of seeds.
#
#   python -m slmix.mnist download               # once, on a node with internet (login node)
#   sbatch scripts/mnist_slurm.sh                # 10 tasks x 10 seeds = seeds 0-99
#   python -m slmix.mnist analyze                # after all tasks finish
#
# Edit the #SBATCH lines for your cluster (partition, account, time). Set up the
# Python environment in the "env" block below. Tasks write separate files
# (results/mnist/runs/seed_XXXX.jsonl), so they never clash; a re-submitted task
# skips seeds that are already finished. CPU only: a GPU partition is not needed.
#SBATCH --job-name=slmix-mnist
#SBATCH --array=0-9
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/mnist/slurm_%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p results/logs/mnist

# --- env: adjust for your cluster --------------------------------------
# module load python/3.11
# source ~/venvs/slmix/bin/activate        # or: conda activate slmix
# -----------------------------------------------------------------------

PER="${PER:-10}"                           # seeds per task
START=$(( ${SLURM_ARRAY_TASK_ID:-0} * PER ))
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
python -m slmix.mnist run --first-seed "$START" --seeds "$PER" --no-analyze
