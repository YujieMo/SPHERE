#!/usr/bin/env bash
# Reproduce SPHERE large-scale results on 64-relation Freebase and million-node ogbn-mag (Table 4).
set -euo pipefail

DEVICE="${1:-cuda:0}"
DATA_ROOT="${2:-./data}"

echo "================ Running SPHERE on Freebase ================"
python train_freebase.py --variant full --seeds 0-4 \
    --device "${DEVICE}" --data_root "${DATA_ROOT}/Freebase" \
    --out outputs/large_freebase.jsonl

echo "================ Running SPHERE on ogbn-mag ================"
python train_ogbn_mag.py --variant full --seeds 0-4 \
    --device "${DEVICE}" --data_root "${DATA_ROOT}" \
    --out outputs/large_ogbn_mag.jsonl
