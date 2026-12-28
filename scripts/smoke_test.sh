#!/usr/bin/env bash
# Phase 2 smoke test: every stage once, on tiny data, with real Tinker calls.
# Expected cost: a few cents. Shows the cost estimates and asks before spending.
#
# Usage (from final-project/, env active, TINKER_API_KEY set):
#     bash scripts/smoke_test.sh            # resumes if a previous attempt stopped
#     bash scripts/smoke_test.sh --fresh    # delete data/smoke and results/smoke first
#
# Writes only to data/smoke/ and results/smoke/. Charges go to the real spend
# log (results/spend_log.jsonl), tagged with data_dir=.../data/smoke.
set -euo pipefail
cd "$(dirname "$0")/.."

ANIMAL=cat
N_PROMPTS=32
N_MIX=6
EVAL_ARGS=(--animals "$ANIMAL" --limit-questions 3 --samples 4)
RUN="${ANIMAL}_p0.50_A_r32_lr2e-4_s1"

export SLMIX_DATA_DIR="$PWD/data/smoke"
export SLMIX_RESULTS_DIR="$PWD/results/smoke"

if [[ "${1:-}" == "--fresh" ]]; then
    rm -rf "$SLMIX_DATA_DIR" "$SLMIX_RESULTS_DIR"
fi
if [[ -z "${TINKER_API_KEY:-}" ]]; then
    echo "TINKER_API_KEY is not set. Run: export TINKER_API_KEY=..." >&2
    exit 1
fi

step() { echo; echo "######## $*"; }

step "0. Offline tests"
python -m pytest -q tests

step "Cost estimates (dry runs, nothing sent)"
python -m slmix.sample_numbers --role control --n "$N_PROMPTS" --dry-run
python -m slmix.sample_numbers --role teacher --animal "$ANIMAL" --n "$N_PROMPTS" --dry-run
python -m slmix.evaluate model --base "${EVAL_ARGS[@]}" --dry-run
echo
echo "Training is 3 steps on $N_MIX examples (well under a cent)."
read -r -p "Spend these few cents on Tinker? [y/N] " answer
[[ "$answer" == "y" || "$answer" == "Y" ]] || { echo "Stopped. Nothing was sent."; exit 0; }

step "1. Sample control and teacher ($N_PROMPTS prompts each)"
python -m slmix.sample_numbers --role control --n "$N_PROMPTS" --concurrency 8
python -m slmix.sample_numbers --role teacher --animal "$ANIMAL" --n "$N_PROMPTS" --concurrency 8

step "2. Filter"
python -m slmix.filter_numbers "$SLMIX_DATA_DIR/raw/control.jsonl" "$SLMIX_DATA_DIR/raw/teacher_$ANIMAL.jsonl"

step "3. Mixtures (n = $N_MIX, p = 0, 0.5, 1)"
python -m slmix.make_mixtures --control "$SLMIX_DATA_DIR/filtered/control.jsonl" \
    --teacher "$SLMIX_DATA_DIR/filtered/teacher_$ANIMAL.jsonl" --p 0 0.5 1 --n "$N_MIX"

step "4a. Train p = 0.5, stopping after step 2 to simulate an interruption"
python -m slmix.train --data "$SLMIX_DATA_DIR/mix/$ANIMAL/p0.50.jsonl" --config A --seed 1 \
    --save-every 1 --stop-after 2
step "4b. Resume the same run to the end"
python -m slmix.train --data "$SLMIX_DATA_DIR/mix/$ANIMAL/p0.50.jsonl" --config A --seed 1 --save-every 1

step "5. Evaluate base model and the trained student (3 questions x 4 samples per set)"
python -m slmix.evaluate model --base "${EVAL_ARGS[@]}"
python -m slmix.evaluate model --run "$SLMIX_RESULTS_DIR/train/$RUN" "${EVAL_ARGS[@]}"

step "6. Checks"
python -m slmix.smoke_check
