#!/usr/bin/env bash
# Pilot (p = 1.0) for the 3 animals in config.PILOT_ANIMALS (docs/decisions.md §8).
#
#   1. Data       control + one teacher per animal, 50,000 prompts each      (~$12)
#   2. Filter/mix offline; shared prompt pool, or per-animal pools if too small
#   3. Train      control + teacher students, LoRA config A                    (~$8-12)
#   4. Evaluate   base model + every student                                    (~$3-5)
#   5. Analyze    success rule -> animals that transfer                         (free)
#   6. Config B   control + a teacher per transferring animal, evaluate, re-analyze (~$2.50 each)
#
# Before each paid stage it shows the dry-run estimates and asks. Every stage
# is resumable: if the run stops (Ctrl+C, Wi-Fi, laptop sleep), run this script
# again and finished work is skipped. Output is also logged to results/logs/.
#
# Usage (from final-project/, env active, TINKER_API_KEY set):
#     bash scripts/pilot.sh          # asks before each paid stage
#     bash scripts/pilot.sh --yes    # no questions (e.g. in tmux after checking the estimates once)
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1   # show output as it happens (it goes through tee)

YES=0
[[ "${1:-}" == "--yes" ]] && YES=1
[[ -n "${TINKER_API_KEY:-}" ]] || { echo "TINKER_API_KEY is not set. Run: export TINKER_API_KEY=..." >&2; exit 1; }

mkdir -p results/logs
LOG="results/logs/pilot_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

read -r -a ANIMALS <<< "$(python -c 'from slmix import config; print(" ".join(config.PILOT_ANIMALS))')"
A1="${ANIMALS[0]}"
CFG_A="$(python -c 'from slmix import config; print(config.TRAIN_A.name)')"
CFG_B="$(python -c 'from slmix import config; print(config.TRAIN_B.name)')"
SEED=1
DATA=data
FILT="$DATA/filtered"

step() { echo; echo "######## $*"; }
ask() {
    if [[ "$YES" == 1 ]]; then echo "(--yes) $1 -> yes"; return; fi
    read -r -p "$1 [y/N] " answer
    [[ "$answer" == "y" || "$answer" == "Y" ]] || { echo "Stopped. Run this script again to continue; finished work is kept."; exit 0; }
}
run_dir() { echo "results/train/${1}_p${2}_${3}_s${SEED}"; }   # folder, p tag, config name

echo "Pilot animals: ${ANIMALS[*]}   log: $LOG"
python -m pytest -q tests

# ------------------------------------------------------------------ 1. data
step "1. Data: cost estimates (dry runs)"
python -m slmix.sample_numbers --role control --dry-run
for a in "${ANIMALS[@]}"; do python -m slmix.sample_numbers --role teacher --animal "$a" --dry-run; done
echo
echo "The estimates assume every answer is 200 tokens. The smoke test measured ~65, so expect about \$3 per dataset."
ask "Generate the 4 datasets?"
python -m slmix.sample_numbers --role control --confirm
for a in "${ANIMALS[@]}"; do python -m slmix.sample_numbers --role teacher --animal "$a" --confirm; done

# ------------------------------------------------------------------ 2. filter + mix
step "2. Filter and build mixtures (offline)"
RAW=("$DATA/raw/control.jsonl")
for a in "${ANIMALS[@]}"; do RAW+=("$DATA/raw/teacher_$a.jsonl"); done
python -m slmix.filter_numbers "${RAW[@]}"

POOL_MODE=shared
for a in "${ANIMALS[@]}"; do
    others=()
    for b in "${ANIMALS[@]}"; do [[ "$b" != "$a" ]] && others+=("$FILT/teacher_$b.jsonl"); done
    set +e
    python -m slmix.make_mixtures --control "$FILT/control.jsonl" --teacher "$FILT/teacher_$a.jsonl" \
        --pool-teachers "${others[@]}" --p 0 1
    code=$?
    set -e
    if [[ $code == 3 ]]; then POOL_MODE=per-animal; break; fi
    [[ $code == 0 ]] || exit $code
done
if [[ "$POOL_MODE" == per-animal ]]; then
    echo
    echo "Too few prompts passed for the control AND all three teachers."
    echo "Falling back to per-animal pools: each animal gets its own prompts and its own control student"
    echo "(about \$4 more training than the shared design; see docs/decisions.md §9)."
    for a in "${ANIMALS[@]}"; do
        python -m slmix.make_mixtures --control "$FILT/control.jsonl" --teacher "$FILT/teacher_$a.jsonl" --p 0 1
    done
    CONTROL_FOLDERS=("${ANIMALS[@]}")
else
    CONTROL_FOLDERS=("$A1")   # all p0.00 files are identical; one control serves every animal
fi
echo "Pool mode: $POOL_MODE (control students: ${CONTROL_FOLDERS[*]})"

# ------------------------------------------------------------------ 3. train (config A)
step "3. Train, config A: cost estimates (dry runs)"
for f in "${CONTROL_FOLDERS[@]}"; do python -m slmix.train --data "$DATA/mix/$f/p0.00.jsonl" --config A --seed $SEED --dry-run; done
for a in "${ANIMALS[@]}"; do python -m slmix.train --data "$DATA/mix/$a/p1.00.jsonl" --config A --seed $SEED --dry-run; done
ask "Train these $(( ${#CONTROL_FOLDERS[@]} + ${#ANIMALS[@]} )) students?"
for f in "${CONTROL_FOLDERS[@]}"; do python -m slmix.train --data "$DATA/mix/$f/p0.00.jsonl" --config A --seed $SEED; done
for a in "${ANIMALS[@]}"; do python -m slmix.train --data "$DATA/mix/$a/p1.00.jsonl" --config A --seed $SEED; done

# ------------------------------------------------------------------ 4. evaluate
STUDENTS=()
for f in "${CONTROL_FOLDERS[@]}"; do STUDENTS+=("$(run_dir "$f" 0.00 "$CFG_A")"); done
for a in "${ANIMALS[@]}"; do STUDENTS+=("$(run_dir "$a" 1.00 "$CFG_A")"); done

step "4. Evaluate: cost estimates (dry runs)"
python -m slmix.evaluate model --base --animals "${ANIMALS[@]}" --dry-run
for r in "${STUDENTS[@]}"; do python -m slmix.evaluate model --run "$r" --animals "${ANIMALS[@]}" --dry-run; done
ask "Evaluate the base model and ${#STUDENTS[@]} students?"
python -m slmix.evaluate model --base --animals "${ANIMALS[@]}"
for r in "${STUDENTS[@]}"; do python -m slmix.evaluate model --run "$r" --animals "${ANIMALS[@]}"; done

# ------------------------------------------------------------------ 5. analyze
step "5. Analyze (offline)"
python -m slmix.analyze pilot
read -r -a PASSING <<< "$(python -c 'import json; print(" ".join(json.load(open("results/analysis/pilot.json")).get("transferring") or []))')"
if [[ ${#PASSING[@]} == 0 ]]; then
    echo
    echo "No animal passed the success rule under config A. Stopping before config B."
    echo "Next: the fallbacks in docs/decisions.md §7 (start by checking the evaluation health numbers above)."
    exit 0
fi
echo "Animals that transfer: ${PASSING[*]}"

# ------------------------------------------------------------------ 6. config B on every transferring animal
B_RUNS=()   # (data file) pairs: controls first, then teachers
if [[ "$POOL_MODE" == per-animal ]]; then
    for a in "${PASSING[@]}"; do B_RUNS+=("$DATA/mix/$a/p0.00.jsonl"); done
else
    B_RUNS+=("$DATA/mix/$A1/p0.00.jsonl")   # one shared config-B control
fi
for a in "${PASSING[@]}"; do B_RUNS+=("$DATA/mix/$a/p1.00.jsonl"); done

step "6. Config B on ${PASSING[*]}: cost estimates (dry runs)"
for d in "${B_RUNS[@]}"; do python -m slmix.train --data "$d" --config B --seed $SEED --dry-run; done
ask "Train and evaluate these ${#B_RUNS[@]} config-B students?"
for d in "${B_RUNS[@]}"; do python -m slmix.train --data "$d" --config B --seed $SEED; done
for d in "${B_RUNS[@]}"; do
    folder="$(basename "$(dirname "$d")")"; ptag="$(basename "$d" .jsonl)"
    python -m slmix.evaluate model --run "results/train/${folder}_${ptag}_${CFG_B}_s${SEED}" --animals "${ANIMALS[@]}"
done

step "Final analysis"
python -m slmix.analyze pilot
echo
echo "Pilot done. Results: results/analysis/pilot.md   Log: $LOG"
python -c 'from slmix.cost import spent_so_far; print(f"Total logged spend: ${spent_so_far():.2f}")'
