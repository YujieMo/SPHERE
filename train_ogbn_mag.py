#!/usr/bin/env python3
"""SPHERE full-graph training & evaluation on million-node ogbn-mag (1.94M nodes, Table 4 & Table 5).

Examples:
    python train_ogbn_mag.py --seeds 0-4 --device cuda:0 --data_root ./data
    python train_ogbn_mag.py --variant asym_2k --seeds 0-4 --device cuda:0
"""
import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(REPO_ROOT, 'src'))

from sparse_compat import ensure_torch_sparse

ensure_torch_sparse()

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch_sparse import matmul as spmm

from large_scale.ogbn_mag import build_mag_adjs, load_ogbn_mag, train_mag_one
from metrics import append_jsonl, parse_seeds, resolve_device

MAG_VARIANTS = ('full', 'noOp', 'noCLIP', 'noBT', 'asym_2k', 'SIGN', 'SpaOnly', 'SpecOnly')


def main():
    ap = argparse.ArgumentParser(description='SPHERE on million-node ogbn-mag.')
    ap.add_argument('--variant', default='full', choices=MAG_VARIANTS)
    ap.add_argument('--seeds', default='0-4')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--data_root', default=os.path.join(REPO_ROOT, 'data'))
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--out', default=None, help='Optional JSONL output file')
    cli = ap.parse_args()

    with open(os.path.join(REPO_ROOT, 'configs', 'benchmarks.yaml')) as f:
        cfg = dict(yaml.safe_load(f)['large_scale']['ogbn-mag'])
    if cli.epochs is not None:
        cfg['epochs'] = cli.epochs

    dev = resolve_device(cli.device)
    data = load_ogbn_mag(root=os.path.abspath(cli.data_root), device=dev)
    adjs_row, adjs_sym, trans_err = build_mag_adjs(data['edges'], data['N'], data['rel_meta'], dev)
    print(f'[ogbn-mag] Loaded N={data["N"]:,} nodes | max transpose error={trans_err:.2e}', flush=True)

    nP, x_all = data['nP'], data['feats']
    with torch.no_grad():
        cached_spa = tuple(
            F.normalize(v, dim=1)
            for v in (
                x_all[:nP],
                spmm(adjs_row['PP'], x_all)[:nP],
                spmm(adjs_row['PA'], spmm(adjs_row['AP'], x_all))[:nP],
                spmm(adjs_row['PF'], spmm(adjs_row['FP'], x_all))[:nP],
            )
        )

    records = []
    for s in parse_seeds(cli.seeds):
        res = train_mag_one(data, adjs_row, adjs_sym, cached_spa, cli.variant, cfg, s, dev)
        rec = dict(dataset='ogbn-mag', variant=cli.variant, seed=s, res=res)
        records.append(rec)
        if cli.out:
            append_jsonl(cli.out, rec)
        ev = res['back_snr2']
        print(
            f"[ogbn-mag {cli.variant:8s} s{s}] ({res['train_s']:5.1f}s) | "
            f"Linear={ev['test_lin']*100:.2f} MLP={ev['test_mlp']*100:.2f} "
            f"Sim@5={ev['sim@5']*100:.2f} Sim@10={ev['sim@10']*100:.2f}",
            flush=True,
        )

    if records:
        def _ms(k):
            v = [r['res']['back_snr2'][k] * 100.0 for r in records]
            return float(np.mean(v)), float(np.std(v))

        li, li_s = _ms('test_lin')
        ml, ml_s = _ms('test_mlp')
        s5, s5_s = _ms('sim@5')
        s10, s10_s = _ms('sim@10')
        print(
            f"\n==> ogbn-mag ({cli.variant}, n={len(records)}): "
            f"Linear={li:.2f}±{li_s:.2f}  MLP={ml:.2f}±{ml_s:.2f}  "
            f"Sim@5={s5:.2f}±{s5_s:.2f}  Sim@10={s10:.2f}±{s10_s:.2f}",
            flush=True,
        )


if __name__ == '__main__':
    main()
