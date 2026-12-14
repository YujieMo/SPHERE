#!/usr/bin/env python3
"""SPHERE training & evaluation on 64-relation HGB-Freebase (180,098 nodes, Table 4).

Examples:
    python train_freebase.py --seeds 0-4 --device cuda:0 --data_root ./data/Freebase
    python train_freebase.py --variant noOp --seeds 0-4 --device cuda:0
"""
import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(REPO_ROOT, 'src'))

from sparse_compat import ensure_torch_sparse

ensure_torch_sparse()

import numpy as np
import yaml

from large_scale.freebase import load_freebase, train_freebase_one
from metrics import append_jsonl, parse_seeds, resolve_device
from shifts import make_sym_adjs

FB_VARIANTS = (
    'full',
    'noOp',
    'noCLIP',
    'noBT',
    'B1K8',
    'sym_indef',
    'asym_2k',
    'SIGN',
    'exactT',
    'SpaOnly',
    'SpecOnly',
)


def main():
    ap = argparse.ArgumentParser(description='SPHERE on 64-relation HGB-Freebase.')
    ap.add_argument('--variant', default='full', choices=FB_VARIANTS)
    ap.add_argument('--seeds', default='0-4')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--data_root', default=os.path.join(REPO_ROOT, 'data', 'Freebase'))
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--no_cache', action='store_true')
    ap.add_argument('--out', default=None, help='Optional JSONL output file')
    cli = ap.parse_args()

    with open(os.path.join(REPO_ROOT, 'configs', 'benchmarks.yaml')) as f:
        cfg = dict(yaml.safe_load(f)['large_scale']['Freebase'])
    if cli.epochs is not None:
        cfg['epochs'] = cli.epochs

    dev = resolve_device(cli.device)
    fb = load_freebase(root=os.path.abspath(cli.data_root), device=dev, use_cache=not cli.no_cache)
    adjs_sym = make_sym_adjs(fb['adjs'])

    records = []
    for s in parse_seeds(cli.seeds):
        res = train_freebase_one(fb, adjs_sym, cli.variant, cfg, s, dev)
        rec = dict(dataset='Freebase', variant=cli.variant, seed=s, res=res)
        records.append(rec)
        if cli.out:
            append_jsonl(cli.out, rec)
        ev = res['backbone_snr2']
        print(
            f"[Freebase {cli.variant:9s} s{s}] ({res['train_s']:5.1f}s) | "
            f"Macro-F1={ev['test_macro']*100:.2f} Micro-F1={ev['test_micro']*100:.2f} "
            f"Sim@5={ev['sim@5']*100:.2f} Sim@10={ev['sim@10']*100:.2f}",
            flush=True,
        )

    if records:
        def _ms(k):
            v = [r['res']['backbone_snr2'][k] * 100.0 for r in records]
            return float(np.mean(v)), float(np.std(v))

        ma, ma_s = _ms('test_macro')
        mi, mi_s = _ms('test_micro')
        s5, s5_s = _ms('sim@5')
        s10, s10_s = _ms('sim@10')
        print(
            f"\n==> Freebase ({cli.variant}, n={len(records)}): "
            f"Macro-F1={ma:.2f}±{ma_s:.2f}  Micro-F1={mi:.2f}±{mi_s:.2f}  "
            f"Sim@5={s5:.2f}±{s5_s:.2f}  Sim@10={s10:.2f}±{s10_s:.2f}",
            flush=True,
        )


if __name__ == '__main__':
    main()
