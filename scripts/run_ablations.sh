#!/usr/bin/env bash
# Reproduce key SPHERE ablations (Table 5) and feature-masking robustness (Table 8).
set -euo pipefail

DEVICE="${1:-cuda:0}"
DATA_ROOT="${2:-./data}"

for DS in ACM DBLP Aminer; do
    for VAR in asym_2k sym_indef SIGN B1_2K exactT noCLIP noBT noOp res4L res6L; do
        python train.py --dataset "${DS}" --variant "${VAR}" --seeds 0-4 \
            --device "${DEVICE}" --data_root "${DATA_ROOT}" --no_clustering \
            --out "outputs/ablation_${DS}.jsonl"
    done
    for PERT in feat50 feat80 edge50; do
        python train.py --dataset "${DS}" --variant full --perturb "${PERT}" --seeds 0-4 \
            --device "${DEVICE}" --data_root "${DATA_ROOT}" --no_clustering \
            --out "outputs/robustness_${DS}.jsonl"
    done
done

for VAR in SpaOnly SpecOnly asym_2k SIGN noCLIP noBT noOp; do
    python train_ogbn_mag.py --variant "${VAR}" --seeds 0-4 \
        --device "${DEVICE}" --data_root "${DATA_ROOT}" \
        --out outputs/ablation_ogbn_mag.jsonl
done
