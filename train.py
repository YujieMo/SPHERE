#!/usr/bin/env python3
"""Unified training and evaluation entry point for SPHERE on ACM, DBLP, Aminer, and IMDB.

Examples:
    python train.py --dataset ACM    --seeds 0-4 --device cuda:0 --check_psd
    python train.py --dataset DBLP   --seeds 0-4 --device cuda:0 --check_psd
    python train.py --dataset Aminer --seeds 0-4 --device cuda:0 --check_psd
    python train.py --dataset IMDB   --seeds 0-4 --device cuda:0 --check_psd
"""
import argparse
import os
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

REPO_ROOT = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(REPO_ROOT, 'src'))

from sparse_compat import ensure_torch_sparse

ensure_torch_sparse()

import numpy as np
import torch
import yaml

from controls import SIGNStyleSpeEncoder, patch_asym_2k, patch_sym_indef
from datasets import load_standard_dataset
from encoders import (
    DeepResSpatialEncoder,
    EnumeratedSpeEncoder,
    MSOSSpeEncoder,
    SPHEREModel,
    SpatialEncoder,
    TypeFeatureAlign,
)
from losses import measure_op_rho
from metrics import (
    append_jsonl,
    classify,
    clustering,
    enable_deterministic_spmm,
    eval_oof_rho_w,
    fuse_views,
    parse_seeds,
    resolve_device,
    setup_seed,
    similarity,
)
from perturbations import apply_perturbation
from shifts import (
    check_symmetry_and_psd,
    make_exact_t_adjs,
    make_sym_adjs,
    patch_exact_transpose_msos,
)

VARIANTS = (
    'full',
    'noOp',
    'B1_2K',
    'exactT',
    'sym_indef',
    'asym_2k',
    'SIGN',
    'noCLIP',
    'noBT',
    'res4L',
    'res6L',
    'enum',
    'hinge',
)

PERTURBS = {
    'none': (0.0, 0.0),
    'feat50': (0.5, 0.0),
    'feat80': (0.8, 0.0),
    'edge50': (0.0, 0.5),
    'edge80': (0.0, 0.8),
}


def load_config(dataset, variant='full', extra_overrides=None):
    with open(os.path.join(REPO_ROOT, 'configs', 'benchmarks.yaml')) as f:
        cfg = dict(yaml.safe_load(f)['standard'][dataset])

    K = int(cfg['K'])
    if variant == 'noOp':
        cfg['w_op'] = 0.0
    elif variant == 'B1_2K':
        cfg['B'] = 1
        cfg['K'] = 2 * K
    elif variant == 'noCLIP':
        cfg['w_align'] = 0.0
    elif variant == 'noBT':
        cfg['alpha_reg'] = 0.0
    elif variant == 'res4L':
        cfg['spa_layers'] = 4
    elif variant == 'res6L':
        cfg['spa_layers'] = 6

    for item in extra_overrides or ():
        k, v = item.split('=', 1)
        cfg[k] = yaml.safe_load(v)
    return cfg


def build_model(cfg, graph, adjs_spe, variant, device):
    spa_layers = int(cfg['spa_layers'])
    in_dim = graph.spa_features.shape[1]
    if spa_layers >= 3:
        spa_enc = DeepResSpatialEncoder(
            in_dim,
            int(cfg['hid_units']),
            int(cfg['out_ft']),
            graph.nt_rel,
            graph.node_idx,
            graph.num_target,
            num_layers=spa_layers,
        )
    else:
        spa_enc = SpatialEncoder(
            in_dim,
            int(cfg['hid_units']),
            int(cfg['hid_units2']),
            int(cfg['out_ft']),
            graph.nt_rel,
            graph.node_idx,
            graph.num_target,
            num_layers=spa_layers,
        )

    type_align = TypeFeatureAlign(graph.in_dims, int(cfg['spe_emb_dim']), float(cfg['spe_input_drop']))
    K = int(cfg['K'])
    L = min(int(cfg['L']), K)
    B = int(cfg['B'])

    if variant == 'enum':
        spe_enc = EnumeratedSpeEncoder(
            int(cfg['spe_emb_dim']),
            int(cfg['spe_hidden']),
            graph.lis,
            graph.lis_t,
            K=K,
            dropout=float(cfg['spe_dropout']),
            identity_init=bool(cfg['identity_init']),
        )
    elif variant == 'SIGN':
        spe_enc = SIGNStyleSpeEncoder(
            int(cfg['spe_emb_dim']),
            int(cfg['spe_hidden']),
            graph.lis,
            L=L,
            K=K,
            dropout=float(cfg['spe_dropout']),
        )
    else:
        spe_enc = MSOSSpeEncoder(
            int(cfg['spe_emb_dim']),
            int(cfg['spe_hidden']),
            graph.lis,
            graph.lis_t,
            L=L,
            K=K,
            B=B,
            dropout=float(cfg['spe_dropout']),
            beta_init=float(cfg['beta_init']),
            gamma=float(cfg['gamma']),
            init_rho=float(cfg['init_rho']),
            beta_decay=float(cfg['beta_decay']),
            identity_init=bool(cfg['identity_init']),
        )
        if variant == 'exactT':
            patch_exact_transpose_msos(spe_enc, make_exact_t_adjs(adjs_spe))
        elif variant == 'sym_indef':
            patch_sym_indef(spe_enc)
        elif variant == 'asym_2k':
            patch_asym_2k(spe_enc)

    model = SPHEREModel(
        spa_encoder=spa_enc,
        type_align=type_align,
        spe_encoder=spe_enc,
        spa_dim=int(cfg['out_ft']),
        spe_dim=int(cfg['spe_hidden']),
        proj_dim=int(cfg['proj_dim']),
        spe_dropout=float(cfg['spe_dropout']),
        use_spa_proj=bool(cfg['use_spa_proj']),
        clip_temp=float(cfg['clip_temp']),
        w_cploss=float(cfg['w_cploss']),
        w_align=float(cfg['w_align']),
        alpha_reg=float(cfg['alpha_reg']),
        w_op=0.0 if variant == 'SIGN' else float(cfg['w_op']),
        op_probes=int(cfg.get('op_probes', 64)),
        op_hinge=(variant == 'hinge'),
    ).to(device)
    return model


def run_seed(
    cfg,
    graph,
    adjs_sym,
    variant,
    seed,
    device,
    run_clustering=True,
    check_psd=False,
    save_emb_dir=None,
):
    setup_seed(seed)
    if device.type == 'cuda':
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            torch.use_deterministic_algorithms(True, warn_only=True)
        enable_deterministic_spmm()

    adjs_spe = graph.adjs_row if variant == 'exactT' else adjs_sym
    model = build_model(cfg, graph, adjs_spe, variant, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg['lr']), weight_decay=float(cfg['wd']))
    grad_clip = float(cfg['grad_clip'])

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    best, wait = 1e9, 0
    epoch_times = []
    t0 = time.time()
    for epoch in range(int(cfg['epochs'])):
        te = time.time()
        model.train()
        optimizer.zero_grad()
        loss, _, _ = model(graph, adjs_spe, seed=seed, epoch=epoch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        epoch_times.append(time.time() - te)
        val = float(loss.item())
        if not np.isfinite(val):
            return None
        if val < best:
            best, wait = val, 0
        else:
            wait += 1
        if wait == int(cfg['patience']):
            break

    train_s = time.time() - t0
    peak_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == 'cuda' else 0.0

    model.eval()
    op_rho = None
    try:
        op_rho = measure_op_rho(model, graph, adjs_spe, m=256)
    except Exception:
        pass

    sym_err, min_qf = (None, None)
    if check_psd and hasattr(model.spe_encoder, 'apply_op'):
        sym_err, min_qf = check_symmetry_and_psd(model.spe_encoder, adjs_spe, graph.num_nodes, device)

    with torch.no_grad():
        emb_spa, emb_spe = model.encode(graph, adjs_spe)
    a_raw = emb_spa.detach().cpu().numpy()
    e_raw = emb_spe.detach().cpu().numpy()

    del model, optimizer
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    Z, A, E, as_c, ae_c = fuse_views(a_raw, e_raw, n_clusters=graph.num_classes)

    if save_emb_dir:
        os.makedirs(save_emb_dir, exist_ok=True)
        np.savez_compressed(
            os.path.join(save_emb_dir, f'{graph.name}_{variant}_seed{seed}.npz'),
            spa=a_raw,
            spe=e_raw,
            fused=Z,
            as_c=as_c,
            ae_c=ae_c,
        )

    fused_metrics = classify(Z, graph.splits)
    fused_metrics.update(similarity(Z, graph.splits))
    if run_clustering and variant == 'full':
        fused_metrics.update(clustering(Z, graph.splits, repeat=10))

    spa_metrics = classify((as_c ** 2) * A, graph.splits)
    spe_metrics = classify((ae_c ** 2) * E, graph.splits)

    out = dict(
        dataset=graph.name,
        variant=variant,
        seed=seed,
        epochs_run=len(epoch_times),
        train_s=round(train_s, 2),
        time_per_epoch_ms=round(1e3 * float(np.mean(epoch_times)), 2),
        peak_mem_mib=round(peak_mib, 1),
        op_rho=None if op_rho is None else round(op_rho, 4),
        as_c=round(float(as_c), 4),
        ae_c=round(float(ae_c), 4),
        sym_err=sym_err,
        min_qf=min_qf,
        fused=fused_metrics,
        spa=spa_metrics,
        spe=spe_metrics,
    )
    if np.asarray(graph.splits[1]).ndim == 1:
        out['rho_w'] = round(eval_oof_rho_w(a_raw, e_raw, graph.splits[2], graph.splits[3]), 4)
    return out


def main():
    ap = argparse.ArgumentParser(description='SPHERE training & evaluation on standard benchmarks.')
    ap.add_argument('--dataset', required=True, choices=['ACM', 'DBLP', 'Aminer', 'IMDB'])
    ap.add_argument('--variant', default='full', choices=VARIANTS)
    ap.add_argument('--perturb', default='none', choices=list(PERTURBS.keys()))
    ap.add_argument('--seeds', default='0-4', help='Comma list or inclusive range, e.g. 0-4')
    ap.add_argument('--device', default='cuda:0', help="Device string: 'cuda:0', '0', or 'cpu'")
    ap.add_argument('--data_root', default=os.path.join(REPO_ROOT, 'data'))
    ap.add_argument('--epochs', type=int, default=None, help='Optional override for max epochs')
    ap.add_argument('--set', nargs='*', default=[], help='Extra hyperparameter overrides (key=val)')
    ap.add_argument('--no_clustering', action='store_true', help='Skip k-means NMI/ARI evaluation')
    ap.add_argument('--check_psd', action='store_true', help='Verify symmetry and PSDness post-training')
    ap.add_argument('--save_emb', default=None, help='Optional directory to save learned embeddings')
    ap.add_argument('--out', default=None, help='Optional JSONL file to append per-seed metrics')
    cli = ap.parse_args()

    extra = list(cli.set)
    if cli.epochs is not None:
        extra.append(f'epochs={cli.epochs}')

    dev = resolve_device(cli.device)
    cfg = load_config(cli.dataset, variant=cli.variant, extra_overrides=extra)

    setup_seed(0)
    path_order = max(int(cfg['K']), int(cfg['L'])) if cli.variant == 'enum' else int(cfg['L'])
    graph = load_standard_dataset(cli.dataset, os.path.abspath(cli.data_root), path_order, dev)

    feat_mask, edge_drop = PERTURBS[cli.perturb]
    if feat_mask > 0 or edge_drop > 0:
        info = apply_perturbation(graph, feat_mask=feat_mask, edge_drop=edge_drop)
        print(f'[Perturbation] {cli.perturb}: {info}', flush=True)

    adjs_sym = make_sym_adjs(graph.adjs_row)

    records = []
    for s in parse_seeds(cli.seeds):
        rec = run_seed(
            cfg,
            graph,
            adjs_sym,
            cli.variant,
            s,
            dev,
            run_clustering=not cli.no_clustering,
            check_psd=cli.check_psd,
            save_emb_dir=cli.save_emb,
        )
        if rec is None:
            print(f'[{cli.dataset} {cli.variant} seed={s}] non-finite loss, skipped', flush=True)
            continue
        records.append(rec)
        if cli.out:
            append_jsonl(cli.out, rec)
        f = rec['fused']
        msg = (
            f"[{cli.dataset:6s} {cli.variant:9s} s{s}] ep={rec['epochs_run']:4d} "
            f"({rec['time_per_epoch_ms']:.1f}ms/ep) | "
            f"Macro-F1={f['test_macro']*100:.2f} Micro-F1={f['test_micro']*100:.2f} "
            f"Sim@5={f['sim@5']*100:.2f} Sim@10={f['sim@10']*100:.2f}"
        )
        if 'nmi' in f:
            msg += f" NMI={f['nmi']*100:.2f} ARI={f['ari']*100:.2f}"
        if rec['sym_err'] is not None:
            msg += f" | sym={rec['sym_err']:.2e} min_qf={rec['min_qf']:+.4f}"
        print(msg, flush=True)

    if records:
        def _ms(key):
            vals = [r['fused'][key] * 100.0 for r in records]
            return float(np.mean(vals)), float(np.std(vals))

        ma_m, ma_s = _ms('test_macro')
        mi_m, mi_s = _ms('test_micro')
        s5_m, s5_s = _ms('sim@5')
        s10_m, s10_s = _ms('sim@10')
        summary = (
            f"\n==> {cli.dataset} ({cli.variant}, n={len(records)}): "
            f"Macro-F1={ma_m:.2f}±{ma_s:.2f}  Micro-F1={mi_m:.2f}±{mi_s:.2f}  "
            f"Sim@5={s5_m:.2f}±{s5_s:.2f}  Sim@10={s10_m:.2f}±{s10_s:.2f}"
        )
        if 'nmi' in records[0]['fused']:
            nmi_m, nmi_s = _ms('nmi')
            ari_m, ari_s = _ms('ari')
            summary += f"  NMI={nmi_m:.2f}±{nmi_s:.2f}  ARI={ari_m:.2f}±{ari_s:.2f}"
        print(summary, flush=True)


if __name__ == '__main__':
    main()
