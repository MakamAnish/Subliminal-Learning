#!/usr/bin/env bash
# The project's own experiments, all in one go (docs/status.md "Next"):
#
#   MNIST   Cloud et al.'s auxiliary-logit experiment + dilution sweeps     local CPU, free, ~30-60 min
#   Sparse  phoenix numbers diluted with Dolma human text; count vs share    Tinker, ~$90, 36 students
#   ELI5    phoenix teacher vs control answers to ELI5 questions              Tinker, ~$25 pilot, ~$75 more
#           -> pilot at p = 1 -> sweep (if it transfers) or 2 more seeds (if not)
#
# MNIST, the sparse-data experiment and ELI5 data preparation run side by side;
# the ELI5 students start when their data is ready. A janitor runs alongside to
# keep Tinker storage under the free-plan limits (it deletes resume states of
# finished runs, and the sampler weights of fully evaluated sparse-*/eli5-* runs
# only when the account nears 100 checkpoints).
#
# Everything is resumable: if anything stops (Wi-Fi, sleep, Ctrl+C), run the
# same command again and finished work is skipped.
#
# Usage (from final-project/, env active, TINKER_API_KEY set; ideally inside tmux):
#     bash scripts/run_experiments.sh --dry-run   # cost estimates only, sends nothing
#     bash scripts/run_experiments.sh             # asks once, then runs everything
#     bash scripts/run_experiments.sh --yes       # no questions
#     ONLY="mnist sparse eli5" bash scripts/run_experiments.sh --yes   # also MNIST (default: sparse + eli5;
#                                                                    # MNIST runs elsewhere, docs/mnist_guide.md)
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1

MODE="ask"
[[ "${1:-}" == "--yes" ]] && MODE="yes"
[[ "${1:-}" == "--dry-run" ]] && MODE="dry"
ONLY="${ONLY:-sparse eli5}"   # MNIST is run separately by a teammate (docs/mnist_guide.md); add it with ONLY="mnist sparse eli5"
PAR_SPARSE="${PAR_SPARSE:-8}"
PAR_ELI5="${PAR_ELI5:-8}"
has() { [[ " $ONLY " == *" $1 "* ]]; }

# Keep the laptop awake while this runs (Ubuntu); harmless if unavailable.
if [[ "$MODE" != "dry" && -z "${SLMIX_INHIBITED:-}" ]] && systemd-inhibit --list >/dev/null 2>&1; then
    export SLMIX_INHIBITED=1
    exec systemd-inhibit --what=idle:sleep --who=slmix --why="Tinker experiments running" \
        bash "$(pwd)/scripts/run_experiments.sh" "$@"
fi

if has sparse || has eli5; then
    [[ -n "${TINKER_API_KEY:-}" ]] || { echo "TINKER_API_KEY is not set. Run: export TINKER_API_KEY=..." >&2; exit 1; }
fi

mkdir -p results/logs/experiments
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="results/logs/experiments/run_${STAMP}.log"
exec > >(tee -a "$LOG") 2>&1
echo "Experiments: $ONLY   mode: $MODE   log: $LOG"

python -m pytest -q tests || { echo "Tests failed; fix before spending money." ; exit 1; }

# ------------------------------------------------------------------ dry run
if [[ "$MODE" == "dry" ]]; then
    has sparse && { python -m slmix.dolma_data && python -m slmix.sparse run --dry-run; }
    has eli5 && python -m slmix.eli5 prepare --dry-run
    has eli5 && [[ -f data/eli5/train/eli5-teacher/p1.00.jsonl ]] && python -m slmix.eli5 pilot --dry-run
    echo; echo "Expected totals: sparse ~\$90 (36 students), ELI5 ~\$25 for data + pilot, then ~\$75 for the sweep"
    echo "(or ~\$15 for 2 extra seeds if the pilot does not transfer). MNIST is free."
    exit 0
fi
if [[ "$MODE" == "ask" ]]; then
    read -r -p "Run [$ONLY] now (up to ~\$200 on Tinker)? [y/N] " a
    [[ "$a" == "y" || "$a" == "Y" ]] || { echo "Stopped."; exit 0; }
fi

PIDS=()
cleanup() { [[ -n "${JANITOR:-}" ]] && kill "$JANITOR" 2>/dev/null; }
trap cleanup EXIT

if has sparse || has eli5; then
    python -m slmix.janitor --prune-samplers sparse- eli5- --max-checkpoints 85 \
        > "results/logs/experiments/janitor_${STAMP}.log" 2>&1 &
    JANITOR=$!
    echo "[janitor] running (log results/logs/experiments/janitor_${STAMP}.log)"
fi

if has mnist; then
    ( nice -n 10 python -m slmix.mnist run --seeds "${MNIST_SEEDS:-20}" ) > "results/logs/experiments/mnist_${STAMP}.log" 2>&1 &
    PIDS+=("mnist:$!")
    echo "[mnist] started (log results/logs/experiments/mnist_${STAMP}.log)"
fi

if has sparse; then
    (
        set -e
        python -m slmix.dolma_data
        python -m slmix.sparse run --parallel "$PAR_SPARSE" --yes
    ) > "results/logs/experiments/sparse_${STAMP}.log" 2>&1 &
    PIDS+=("sparse:$!")
    echo "[sparse] started (log results/logs/experiments/sparse_${STAMP}.log)"
fi

if has eli5; then
    (
        set -e
        python -m slmix.eli5 prepare --yes
        python -m slmix.eli5 pilot --parallel 3 --yes
        python -m slmix.eli5 followup --parallel "$PAR_ELI5" --yes
    ) > "results/logs/experiments/eli5_${STAMP}.log" 2>&1 &
    PIDS+=("eli5:$!")
    echo "[eli5] started (log results/logs/experiments/eli5_${STAMP}.log)"
fi

echo "Follow progress with: tail -f results/logs/experiments/*_${STAMP}.log"
FAILED=()
for entry in "${PIDS[@]}"; do
    name="${entry%%:*}"; pid="${entry##*:}"
    if wait "$pid"; then echo "[$name] finished"; else echo "[$name] FAILED (see its log); rerun this script to resume"; FAILED+=("$name"); fi
done

echo; echo "################ Results"
has mnist && [[ -f results/mnist/summary.md ]] && cat results/mnist/summary.md
has sparse && python -m slmix.sparse analyze || true
has eli5 && python -m slmix.eli5 analyze || true
python -c "from slmix.cost import spent_so_far; print(f'Total Tinker spend: \${spent_so_far():.2f}')"
[[ ${#FAILED[@]} -eq 0 ]] || { echo "Failed parts: ${FAILED[*]}. Rerun the same command to resume."; exit 1; }
echo "All done. Analyses are in results/analysis/ and results/mnist/."
