#!/usr/bin/env python3
"""SPHERE training and evaluation on standard benchmarks (ACM, DBLP, Aminer, IMDB).

Examples:
    # Train from scratch across 5 seeds (Tables 2, 3, and 7)
    python train.py --dataset ACM    --seeds 0-4 --device cuda:0 --check_psd
    python train.py --dataset DBLP   --seeds 0-4 --device cuda:0 --check_psd
    python train.py --dataset Aminer --seeds 0-4 --device cuda:0 --check_psd
    python train.py --dataset IMDB   --seeds 0-4 --device cuda:0 --check_psd

    # Evaluate a released pretrained checkpoint
    python train.py --dataset ACM --eval_ckpt checkpoints/ACM.pt --device cuda:0 --check_psd
"""
import argparse
import inspect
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

from datasets import load_standard_dataset
from encoders import MSOSSpeEncoder, SPHEREModel, SpatialEncoder, TypeFeatureAlign
from losses import measure_op_rho
from metrics import (
    append_jsonl,
    classify,
    clustering,
    enable_deterministic_spmm,
    fuse_views,
    parse_seeds,
    resolve_device,
    setup_seed,
    similarity,
)
from shifts import check_symmetry_and_psd, make_sym_adjs


def _torch_load(path):
    kw = {'map_location': 'cpu'}
    if 'weights_only' in inspect.signature(torch.load).parameters:
        kw['weights_only'] = False
    return torch.load(path, **kw)


def load_config(dataset, extra_overrides=None):
    with open(os.path.join(REPO_ROOT, 'configs', 'benchmarks.yaml')) as f:
        cfg = dict(yaml.safe_load(f)['standard'][dataset])
    for item in extra_overrides or ():
        k, v = item.split('=', 1)
        cfg[k] = yaml.safe_load(v)
    return cfg


def build_model(cfg, graph, device):
    spa_enc = SpatialEncoder(
        graph.spa_features.shape[1],
        int(cfg['hid_units']),
        int(cfg['hid_units2']),
        int(cfg['out_ft']),
        graph.nt_rel,
        graph.node_idx,
        graph.num_target,
        num_layers=int(cfg['spa_layers']),
    )
    type_align = TypeFeatureAlign(graph.in_dims, int(cfg['spe_emb_dim']), float(cfg['spe_input_drop']))
    K = int(cfg['K'])
    L = min(int(cfg['L']), K)
    spe_enc = MSOSSpeEncoder(
        int(cfg['spe_emb_dim']),
        int(cfg['spe_hidden']),
        graph.lis,
        graph.lis_t,
        L=L,
        K=K,
        B=int(cfg['B']),
        dropout=float(cfg['spe_dropout']),
        beta_init=float(cfg['beta_init']),
        gamma=float(cfg['gamma']),
        init_rho=float(cfg['init_rho']),
        beta_decay=float(cfg['beta_decay']),
        identity_init=bool(cfg['identity_init']),
    )
    return SPHEREModel(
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
        w_op=float(cfg['w_op']),
        op_probes=int(cfg.get('op_probes', 64)),
    ).to(device)


def evaluate_model(model, graph, adjs_sym, device, run_clustering=True, check_psd=False):
    model.eval()
    op_rho = None
    try:
        op_rho = measure_op_rho(model, graph, adjs_sym, m=256)
    except Exception:
        pass

    sym_err, min_qf = (None, None)
    if check_psd:
        sym_err, min_qf = check_symmetry_and_psd(model.spe_encoder, adjs_sym, graph.num_nodes, device)

    with torch.no_grad():
        emb_spa, emb_spe = model.encode(graph, adjs_sym)
    a_raw = emb_spa.detach().cpu().numpy()
    e_raw = emb_spe.detach().cpu().numpy()

    Z, _, _, as_c, ae_c = fuse_views(a_raw, e_raw, n_clusters=graph.num_classes)
    fused_metrics = classify(Z, graph.splits)
    fused_metrics.update(similarity(Z, graph.splits))
    if run_clustering:
        fused_metrics.update(clustering(Z, graph.splits, repeat=10))
    return dict(
        op_rho=None if op_rho is None else round(op_rho, 4),
        as_c=round(float(as_c), 4),
        ae_c=round(float(ae_c), 4),
        sym_err=sym_err,
        min_qf=min_qf,
        fused=fused_metrics,
    )


def run_seed(
    cfg,
    graph,
    adjs_sym,
    seed,
    device,
    run_clustering=True,
    check_psd=False,
    save_ckpt_path=None,
):
    setup_seed(seed)
    if device.type == 'cuda':
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            torch.use_deterministic_algorithms(True, warn_only=True)
        enable_deterministic_spmm()

    model = build_model(cfg, graph, device)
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
        loss, _, _ = model(graph, adjs_sym, seed=seed, epoch=epoch)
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

    if save_ckpt_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_ckpt_path)), exist_ok=True)
        torch.save(
            dict(
                dataset=graph.name,
                seed=int(seed),
                config=dict(cfg),
                model_state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
            ),
            save_ckpt_path,
        )

    res = evaluate_model(
        model, graph, adjs_sym, device, run_clustering=run_clustering, check_psd=check_psd
    )
    del model, optimizer
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    res.update(
        dataset=graph.name,
        seed=seed,
        epochs_run=len(epoch_times),
        train_s=round(train_s, 2),
        time_per_epoch_ms=round(1e3 * float(np.mean(epoch_times)), 2),
        peak_mem_mib=round(peak_mib, 1),
    )
    return res


def _print_result(dataset, label, rec):
    f = rec['fused']
    msg = (
        f"[{dataset:6s} {label}] "
        f"Macro-F1={f['test_macro']*100:.2f} Micro-F1={f['test_micro']*100:.2f} "
        f"Sim@5={f['sim@5']*100:.2f} Sim@10={f['sim@10']*100:.2f}"
    )
    if 'nmi' in f:
        msg += f" NMI={f['nmi']*100:.2f} ARI={f['ari']*100:.2f}"
    if rec.get('sym_err') is not None:
        msg += f" | sym={rec['sym_err']:.2e} min_qf={rec['min_qf']:+.4f}"
    print(msg, flush=True)


def main():
    ap = argparse.ArgumentParser(description='SPHERE training & evaluation on standard benchmarks.')
    ap.add_argument('--dataset', required=True, choices=['ACM', 'DBLP', 'Aminer', 'IMDB'])
    ap.add_argument('--seeds', default='0-4', help='Comma list or inclusive range, e.g. 0-4')
    ap.add_argument('--device', default='cuda:0', help="Device string: 'cuda:0', '0', or 'cpu'")
    ap.add_argument('--data_root', default=os.path.join(REPO_ROOT, 'data'))
    ap.add_argument('--epochs', type=int, default=None, help='Optional override for max epochs')
    ap.add_argument('--set', nargs='*', default=[], help='Extra hyperparameter overrides (key=val)')
    ap.add_argument('--no_clustering', action='store_true', help='Skip k-means NMI/ARI evaluation')
    ap.add_argument('--check_psd', action='store_true', help='Verify symmetry and PSDness post-training')
    ap.add_argument('--save_ckpt', default=None, help='Directory or .pt path to save trained weights')
    ap.add_argument('--eval_ckpt', default=None, help='Path to a pretrained .pt checkpoint to evaluate')
    ap.add_argument('--out', default=None, help='Optional JSONL file to append per-seed metrics')
    cli = ap.parse_args()

    dev = resolve_device(cli.device)

    if cli.eval_ckpt:
        ckpt = _torch_load(cli.eval_ckpt)
        cfg = dict(ckpt['config'])
        setup_seed(0)
        graph = load_standard_dataset(cli.dataset, os.path.abspath(cli.data_root), int(cfg['L']), dev)
        adjs_sym = make_sym_adjs(graph.adjs_row)
        model = build_model(cfg, graph, dev)
        model.load_state_dict(ckpt['model_state_dict'])
        rec = evaluate_model(
            model,
            graph,
            adjs_sym,
            dev,
            run_clustering=not cli.no_clustering,
            check_psd=cli.check_psd,
        )
        _print_result(cli.dataset, f"ckpt(s{ckpt.get('seed', 0)})", rec)
        return

    extra = list(cli.set)
    if cli.epochs is not None:
        extra.append(f'epochs={cli.epochs}')
    cfg = load_config(cli.dataset, extra_overrides=extra)

    setup_seed(0)
    graph = load_standard_dataset(cli.dataset, os.path.abspath(cli.data_root), int(cfg['L']), dev)
    adjs_sym = make_sym_adjs(graph.adjs_row)

    seeds = parse_seeds(cli.seeds)
    records = []
    for s in seeds:
        ckpt_path = None
        if cli.save_ckpt:
            if cli.save_ckpt.endswith('.pt') and len(seeds) == 1:
                ckpt_path = cli.save_ckpt
            else:
                ckpt_path = os.path.join(cli.save_ckpt, f'{cli.dataset}_seed{s}.pt')
        rec = run_seed(
            cfg,
            graph,
            adjs_sym,
            s,
            dev,
            run_clustering=not cli.no_clustering,
            check_psd=cli.check_psd,
            save_ckpt_path=ckpt_path,
        )
        if rec is None:
            print(f'[{cli.dataset} seed={s}] non-finite loss, skipped', flush=True)
            continue
        records.append(rec)
        if cli.out:
            append_jsonl(cli.out, rec)
        _print_result(
            cli.dataset,
            f"s{s} ep={rec['epochs_run']:4d} ({rec['time_per_epoch_ms']:.1f}ms/ep)",
            rec,
        )

    if records:
        def _ms(key):
            vals = [r['fused'][key] * 100.0 for r in records]
            return float(np.mean(vals)), float(np.std(vals))

        ma_m, ma_s = _ms('test_macro')
        mi_m, mi_s = _ms('test_micro')
        s5_m, s5_s = _ms('sim@5')
        s10_m, s10_s = _ms('sim@10')
        summary = (
            f"\n==> {cli.dataset} (n={len(records)}): "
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
