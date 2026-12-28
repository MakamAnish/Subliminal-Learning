#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
project_python="${SLMIX_PYTHON:-.venv/bin/python}"
if [[ ! -x "$project_python" ]]; then
    echo "Project Python is missing. Set SLMIX_PYTHON to the path of your Python environment." >&2
    exit 1
fi

export PYTHONUNBUFFERED=1
data_dir="${SLMIX_DATA_DIR:-data}"
results_dir="${SLMIX_RESULTS_DIR:-results}"
mode="${1:-mnist}"
if (( $# )); then
    shift
fi

case "$mode" in
    check)
        "$project_python" - <<'PY'
import os

import tinker
import tinker_cookbook
import torch
import torchvision

from slmix.config import DATA_DIR

raw = DATA_DIR / "mnist" / "MNIST" / "raw"
mnist_present = all((raw / name.removesuffix(".gz")).is_file() for name, _ in torchvision.datasets.MNIST.resources)
print(f"Python environment ready. PyTorch {torch.__version__}, torchvision {torchvision.__version__}.")
print(f"MNIST files present: {'yes' if mnist_present else 'no'}")
print(f"Tinker key set: {'yes' if os.environ.get('TINKER_API_KEY') else 'no'}")
PY
        ;;
    mnist)
        export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
        exec "$project_python" -m slmix.mnist_dilution "$@"
        ;;
    dolma)
        if [[ ! -s "$data_dir/dolma/passages.jsonl" ]]; then
            "$project_python" -m slmix.dolma prepare
        fi
        if [[ -z "${TINKER_API_KEY:-}" ]]; then
            if [[ ! -t 0 ]]; then
                echo "Set TINKER_API_KEY in the environment to start the Dolma pilot." >&2
                exit 1
            fi
            read -rsp 'Tinker API key: ' TINKER_API_KEY
            echo
            if [[ -z "$TINKER_API_KEY" ]]; then
                echo "A Tinker API key is required for the Dolma pilot." >&2
                exit 1
            fi
            export TINKER_API_KEY
        fi
        "$project_python" -m slmix.dolma generate
        "$project_python" -m slmix.dolma mix --proportions 0 1
        for arm in original_p0.00 neutral_p1.00 biased_p1.00; do
            "$project_python" -m slmix.train --continuation --data "$data_dir/dolma/mix/$arm.jsonl" --config A --seed 1
            "$project_python" -m slmix.dolma evaluate --run "$results_dir/train/dolma_mix_${arm}_A_r32_lr2e-4_s1"
        done
        "$project_python" -m slmix.dolma evaluate --base
        "$project_python" -m slmix.dolma evaluate --teacher
        "$project_python" -m slmix.dolma contrast \
            --biased dolma_mix_biased_p1.00_A_r32_lr2e-4_s1_n50 \
            --neutral dolma_mix_neutral_p1.00_A_r32_lr2e-4_s1_n50
        ;;
    *)
        echo "Usage: bash scripts/start_pilot.sh [check|mnist|dolma]" >&2
        exit 2
        ;;
esac
