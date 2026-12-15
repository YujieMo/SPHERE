# SPHERE: Self-Supervised Heterogeneous Graph Learning via Unified Spatial and Spectral Views

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official PyTorch implementation of **SPHERE** (*"Self-Supervised Heterogeneous Graph Learning via Unified Spatial and Spectral Views"*), by Yujie Mo, Chenxu Yang, Deyu Bo, and Xiaofeng Zhu.

---

## Overview

Self-supervised heterogeneous graph learning (SHGL) methods rely primarily on local spatial message passing, which struggles to capture long-range context on sparse graphs and weakens class-consistent signals on low-homophily schemas. High-order spectral filtering addresses these issues, yet naively enumerating non-commutative relation paths incurs exponential $\mathcal{O}(|\mathcal{R}|^K)$ cost and lacks a local semantic anchor.

**SPHERE** bridges local spatial message passing and high-order spectral filtering in a scalable self-supervised framework:

1. **Relation-Aware Spatial Anchor & Contractive Multi-Branch Spectral Filter (M-SOS)**: Combines a compact ($L_s \in \{1,2\}$) relation-aware spatial encoder with a multi-branch sum-of-squares spectral filter over symmetrically bi-degree-normalized relation shifts $\tilde{\mathbf{A}}_r = \mathbf{D}_{r,\mathrm{out}}^{-1/2}\mathbf{A}_r\mathbf{D}_{r,\mathrm{in}}^{-1/2}$. By construction, the spectral filter is **symmetric positive semidefinite**, **contractive with order-independent stability bounds**, and **linear in both filter order $K$ and relation count $|\mathcal{R}|$**.
2. **Cross-View Alignment with Operator-Space Regularization**: Co-trains both views using symmetric InfoNCE alignment, Barlow Twins redundancy reduction, and a label-free Rademacher probe regularizer $\mathcal{L}_{\mathrm{op}}$ that suppresses shared propagation noise without harming shared class semantics.
3. **Label-Free Adaptive View Fusion**: Combines the normalized spatial and spectral representations at inference via unsupervised scatter-ratio weighting.

<p align="center">
  <img src="assets/framework.png" width="96%" alt="SPHERE Framework Overview"/>
</p>

---

## Repository Structure

```text
SPHERE/
├── assets/
│   └── framework.png          # Overview diagram of SPHERE
├── configs/
│   └── benchmarks.yaml        # Hyperparameters for all six benchmarks
├── scripts/
│   ├── run_standard.sh        # Reproduce ACM, DBLP, Aminer, and IMDB
│   └── run_large_scale.sh     # Reproduce 64-relation Freebase and ogbn-mag
├── src/
│   ├── sparse_compat.py       # Pure-PyTorch CSR fallback when torch-sparse is absent
│   ├── shifts.py              # Symmetric bi-degree shifts & numerical symmetry/PSD checks
│   ├── encoders.py            # Spatial encoder, M-SOS spectral filter, and SPHERE model
│   ├── losses.py              # InfoNCE, Barlow Twins, and Rademacher operator regularizer
│   ├── metrics.py             # Evaluation (Linear/OvR, Sim@5/10, NMI/ARI) & scatter-ratio fusion
│   ├── datasets/              # Unified loaders for ACM, DBLP, Aminer, and IMDB
│   └── large_scale/           # Scalable Freebase & ogbn-mag loaders, models, and evaluators
├── train.py                   # Entry point for ACM, DBLP, Aminer, and IMDB
├── train_freebase.py          # Entry point for 64-relation HGB-Freebase
├── train_ogbn_mag.py          # Entry point for million-node ogbn-mag
├── requirements.txt
└── LICENSE
```

---

## Installation

Create a Python environment (Python 3.9–3.12, PyTorch 2.0+) and install the core dependencies:

```bash
conda create -n sphere python=3.10 -y
conda activate sphere

# Install PyTorch matching your CUDA toolkit (example: CUDA 12.1)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Install core dependencies (no DGL or PyTorch Geometric required)
pip install -r requirements.txt
```

**Optional packages:**
- **`torch-sparse`** (optional): If installed, SPHERE uses native CUDA CSR kernels; otherwise [`src/sparse_compat.py`](src/sparse_compat.py) automatically provides a pure-PyTorch CSR `torch.sparse.mm` backend with exact autograd.
- **`ogb`** (only required for `ogbn-mag`): `pip install ogb` automatically downloads and evaluates `ogbn-mag` without DGL or PyG.

---

## Dataset Preparation

### Option A: One-Command Download (Recommended)

The five packaged benchmarks (`ACM`, `DBLP`, `IMDB`, `Aminer`, `Freebase`) are provided in [GitHub Release `v1.0`](https://github.com/YujieMo/SPHERE/releases/tag/v1.0):

```bash
wget https://github.com/YujieMo/SPHERE/releases/download/v1.0/sphere_datasets.tar.gz
tar -xzf sphere_datasets.tar.gz
```

`ogbn-mag` is downloaded automatically by OGB on the first run of `train_ogbn_mag.py`.

### Option B: Manual Download from Original Sources

Place benchmark datasets under `./data/` (or pass a custom path via `--data_root`):

```text
data/
├── ACM/                       # HGB benchmark (node.dat, link.dat, label.dat, label.dat.test, info.dat)
├── DBLP/                      # HGB benchmark
├── IMDB/                      # HGB benchmark
├── Freebase/                  # HGB 64-relation benchmark (node.dat, link.dat, label.dat, label.dat.test)
├── Aminer/
│   └── raw/                   # features_{0,1,2}.npy, labels.npy, pa.txt, pr.txt, {train,val,test}_20.npy
└── ogbn_mag/                  # Auto-downloaded by OGB on first run of train_ogbn_mag.py
```

- **ACM, DBLP, IMDB, and Freebase**: [Heterogeneous Graph Benchmark (HGB)](https://github.com/THUDM/HGB)
- **Aminer**: [HeCo](https://github.com/liun-online/HeCo) / [HGMAE](https://github.com/yzhangegg/HGMAE)
- **ogbn-mag**: [Open Graph Benchmark (OGB)](https://ogb.stanford.edu/docs/nodeprop/#ogbn-mag)

---

## Quick Start & Reproducing Results

All benchmark hyperparameters are configured in [`configs/benchmarks.yaml`](configs/benchmarks.yaml).

### 1. Train from Scratch (Standard Benchmarks)

```bash
# Run individual benchmarks across 5 random seeds (Tables 2, 3, and Fig. 3)
python train.py --dataset ACM    --seeds 0-4 --device cuda:0 --check_psd
python train.py --dataset DBLP   --seeds 0-4 --device cuda:0 --check_psd
python train.py --dataset Aminer --seeds 0-4 --device cuda:0 --check_psd
python train.py --dataset IMDB   --seeds 0-4 --device cuda:0 --check_psd

# Or run all four standard benchmarks
bash scripts/run_standard.sh cuda:0 ./data
```

### 2. Train from Scratch (Large-Scale Benchmarks)

```bash
# 64-relation HGB-Freebase (180,098 nodes, Table 4)
python train_freebase.py --seeds 0-4 --device cuda:0 --data_root ./data/Freebase

# Million-node ogbn-mag (1,939,743 nodes, 42.2M directed edges, Table 4)
python train_ogbn_mag.py --seeds 0-4 --device cuda:0 --data_root ./data

# Or run both large-scale benchmarks
bash scripts/run_large_scale.sh cuda:0 ./data
```

### 3. Evaluate Released Pretrained Checkpoints

Download the best-seed pretrained weights for all six benchmarks from [GitHub Release `v1.0`](https://github.com/YujieMo/SPHERE/releases/tag/v1.0):

```bash
wget https://github.com/YujieMo/SPHERE/releases/download/v1.0/sphere_checkpoints.tar.gz
tar -xzf sphere_checkpoints.tar.gz

python train.py          --dataset ACM    --eval_ckpt checkpoints/ACM.pt      --device cuda:0 --check_psd
python train.py          --dataset DBLP   --eval_ckpt checkpoints/DBLP.pt     --device cuda:0 --check_psd
python train.py          --dataset Aminer --eval_ckpt checkpoints/Aminer.pt   --device cuda:0 --check_psd
python train.py          --dataset IMDB   --eval_ckpt checkpoints/IMDB.pt     --device cuda:0 --check_psd
python train_freebase.py                  --eval_ckpt checkpoints/Freebase.pt --device cuda:0
python train_ogbn_mag.py                  --eval_ckpt checkpoints/ogbn_mag.pt --device cuda:0
```

---

## Expected Results

Results averaged over 5 random seeds (`0–4`) under the unified full-feature evaluation protocol reported in the paper (exact per-seed numbers on sparse `Aminer` may show minor variation across PyTorch/CUDA/RNG versions, while the released `checkpoints/Aminer.pt` reproduces `93.03%` Macro-F1 via `--eval_ckpt`):

### Standard Benchmarks (Tables 2, 3, and Fig. 3)

| Dataset | Macro-F1 (%) | Micro-F1 (%) | Sim@5 (%) | Sim@10 (%) | NMI (%) | ARI (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ACM** | 94.32 ± 0.18 | 94.24 ± 0.18 | 91.24 ± 0.31 | 90.62 ± 0.33 | 77.72 ± 0.60 | 81.76 ± 0.74 |
| **DBLP** | 94.49 ± 0.73 | 94.87 ± 0.67 | 93.04 ± 1.18 | 92.76 ± 1.21 | 78.30 ± 3.08 | 82.78 ± 3.22 |
| **Aminer** | 84.64 ± 2.28 | 90.52 ± 1.33 | 90.77 ± 1.55 | 89.69 ± 1.41 | 59.64 ± 3.40 | 45.43 ± 7.86 |
| **IMDB** (multi-label) | 59.24 ± 1.50 | 65.58 ± 0.68 | 47.11 ± 0.63 | 45.55 ± 0.52 | — | — |

### Large-Scale Benchmarks (Table 4)

| Dataset | Primary Metric 1 (%) | Primary Metric 2 (%) | Sim@5 (%) | Sim@10 (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Freebase** (Macro / Micro-F1) | 44.75 ± 0.66 | 63.55 ± 0.10 | 60.01 ± 0.25 | 57.72 ± 0.35 |
| **ogbn-mag** (Linear / MLP Acc) | 36.00 ± 0.07 | 39.36 ± 0.12 | 31.95 ± 0.01 | 30.05 ± 0.01 |

---

## Citation

If you find this repository helpful in your research, please consider citing our work:

```bibtex
@misc{mo2026sphere,
  title  = {Self-Supervised Heterogeneous Graph Learning via Unified Spatial and Spectral Views},
  author = {Mo, Yujie and Yang, Chenxu and Bo, Deyu and Zhu, Xiaofeng},
  year   = {2026},
  note   = {Manuscript under review}
}
```

## License

This project is released under the [MIT License](LICENSE).
