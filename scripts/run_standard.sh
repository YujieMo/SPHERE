#!/usr/bin/env bash
# Reproduce SPHERE main results on standard benchmarks (Tables 2, 3, and 7).
set -euo pipefail

DEVICE="${1:-cuda:0}"
DATA_ROOT="${2:-./data}"

for DS in ACM DBLP Aminer IMDB; do
    echo "================ Running SPHERE on ${DS} ================"
    python train.py --dataset "${DS}" --variant full --seeds 0-4 \
        --device "${DEVICE}" --data_root "${DATA_ROOT}" --check_psd \
        --out "outputs/standard_${DS}.jsonl"
done
