#!/usr/bin/env bash
# MNIST experiment on one machine. With PyTorch and a GPU it runs on the GPU (one process,
# blocks of seeds at once); otherwise several CPU processes at once. No Tinker needed.
#
#   SEEDS=100 bash scripts/mnist_local.sh               # GPU: seeds 0-99 in blocks of 10 (BLOCK=20 if memory allows)
#   SEEDS=100 WORKERS=8 bash scripts/mnist_local.sh     # CPU only: seeds 0-99 split over 8 processes
#   FIRST=100 SEEDS=50 bash scripts/mnist_local.sh      # add seeds 100-149 later
#
# Each process gets an equal share of the CPU cores (BLAS threads are capped so
# they don't fight). Resumable: rerun the same command and finished seeds are
# skipped. Ends with the summary in results/mnist/.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
SEEDS="${SEEDS:-20}"
FIRST="${FIRST:-0}"
WORKERS="${WORKERS:-4}"
CORES="$(nproc 2>/dev/null || echo 4)"
THREADS=$(( CORES / WORKERS > 0 ? CORES / WORKERS : 1 ))
PER=$(( (SEEDS + WORKERS - 1) / WORKERS ))
mkdir -p results/logs/mnist
python -m slmix.mnist download
BACKEND="$(python -c 'from slmix.mnist import resolve_backend; print(resolve_backend("auto"))')"
if [[ "$BACKEND" == "torch" ]]; then
    # A GPU is available: one process trains blocks of seeds at once on it (checked against numpy first).
    python -m slmix.mnist run --first-seed "$FIRST" --seeds "$SEEDS" --backend torch --block "${BLOCK:-10}"
    exit $?
fi
echo "Seeds $FIRST-$((FIRST + SEEDS - 1)) on $WORKERS processes x $THREADS threads; logs in results/logs/mnist/"
pids=()
for (( w = 0; w < WORKERS; w++ )); do
    start=$(( FIRST + w * PER ))
    n=$(( PER < FIRST + SEEDS - start ? PER : FIRST + SEEDS - start ))
    (( n > 0 )) || break
    OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
        python -m slmix.mnist run --first-seed "$start" --seeds "$n" --no-analyze \
        > "results/logs/mnist/worker_${start}.log" 2>&1 &
    pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[[ $fail == 0 ]] || { echo "A worker failed; see results/logs/mnist/. Rerun to resume."; exit 1; }
python -m slmix.mnist analyze
