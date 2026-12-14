"""Deterministic seeding, view fusion, and downstream evaluation utilities for SPHERE."""
import fcntl
import itertools
import json
import os
import random

import numpy as np
import torch
from sklearn import metrics
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, pairwise
from sklearn.model_selection import StratifiedKFold


def resolve_device(device_arg):
    """Parse --device values such as 'cuda:0', '0', 'cpu', or -1 into a torch.device."""
    if isinstance(device_arg, torch.device):
        return device_arg
    s = str(device_arg).strip().lower()
    if s in ('cpu', '-1') or not torch.cuda.is_available():
        return torch.device('cpu')
    if s.isdigit():
        return torch.device(f'cuda:{s}')
    return torch.device(s)


def setup_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = True


def enable_deterministic_spmm():
    """Route torch.spmm through row-wise CSR SpMM so CUDA runs are deterministic."""
    if getattr(torch, '_sphere_det_spmm', False):
        return
    from torch_sparse import SparseTensor, matmul

    orig, cache = torch.spmm, {}

    def spmm(a, b):
        if not a.is_sparse:
            return orig(a, b)
        key = id(a)
        if key not in cache or cache[key][0] is not a:
            cache[key] = (a, SparseTensor.from_torch_sparse_coo_tensor(a.coalesce()))
        return matmul(cache[key][1], b)

    torch.spmm = spmm
    torch._sphere_det_spmm = True


def parse_seeds(text):
    seeds = []
    for part in str(text).split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            a, b = part.split('-', 1)
            seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(part))
    return seeds


def append_jsonl(path, record):
    """Append one JSON record atomically with an exclusive file lock."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    data = (json.dumps(record) + '\n').encode('utf-8')
    with open(path + '.lock', 'a') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o664)
            try:
                os.write(fd, data)
            finally:
                os.close(fd)
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def l2_norm(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def scatter_snr(X, k):
    """Label-free scatter-ratio quality proxy via spherical k-means (Eq. 14)."""
    y = KMeans(k, n_init=10, random_state=0).fit_predict(X)
    mu = X.mean(0)
    sb = sum(
        (y == c).sum() * ((X[y == c].mean(0) - mu) ** 2).sum()
        for c in range(k)
        if (y == c).sum() > 0
    )
    sw = sum(
        ((X[y == c] - X[y == c].mean(0)) ** 2).sum()
        for c in range(k)
        if (y == c).sum() > 0
    )
    return float(np.sqrt(sb / (sw + 1e-8)))


def fuse_views(spa_raw, spe_raw, n_clusters):
    """Label-free scatter-ratio adaptive view fusion: [a_s^2 * L2(Z_s) || a_e^2 * L2(Z_e)]."""
    A, E = l2_norm(spa_raw), l2_norm(spe_raw)
    as_c = max(1.0, scatter_snr(A, n_clusters))
    ae_c = max(1.0, scatter_snr(E, n_clusters))
    fused = np.concatenate([(as_c ** 2) * A, (ae_c ** 2) * E], axis=1)
    return fused, A, E, as_c, ae_c


def get_splits(args, spaemb):
    """Extract (train_idx, train_y, val_idx, val_y, test_idx, test_y)."""
    labels = spaemb.labels
    if isinstance(labels, dict) and labels.get('multilabel'):
        return (
            labels['train_idx'],
            labels['train_y'],
            labels['val_idx'],
            labels['val_y'],
            labels['test_idx'],
            labels['test_y'],
        )
    if args.dataset == 'Aminer':
        lab = np.array(labels)
        tr = np.array(spaemb.train_idx)
        va = np.array(spaemb.val_idx)
        ts = np.array(spaemb.test_idx)
        return tr, lab[tr], va, lab[va], ts, lab[ts]
    train, val, test = (np.array(x) for x in labels)
    return train[:, 0], train[:, 1], val[:, 0], val[:, 1], test[:, 0], test[:, 1]


def classify(emb, splits):
    """Frozen-representation linear probe (multiclass SAG or multi-label OvR liblinear)."""
    tr, try_, va, vay, ts, tsy = splits
    out = {k: [] for k in ('val_macro', 'val_micro', 'test_macro', 'test_micro')}
    if try_.ndim == 2:
        from sklearn.multiclass import OneVsRestClassifier

        for rs in range(5):
            clf = OneVsRestClassifier(
                LogisticRegression(max_iter=500, random_state=rs, solver='liblinear')
            )
            clf.fit(emb[tr], try_)
            for name, idx, y in (('val', va, vay), ('test', ts, tsy)):
                pred = clf.predict(emb[idx])
                out[name + '_macro'].append(
                    metrics.f1_score(y, pred, average='macro', zero_division=0)
                )
                out[name + '_micro'].append(
                    metrics.f1_score(y, pred, average='micro', zero_division=0)
                )
        return {k: float(np.mean(v)) for k, v in out.items()}

    for rs in range(5):
        clf = LogisticRegression(max_iter=500, random_state=rs, solver='sag')
        clf.fit(emb[tr], try_)
        for name, idx, y in (('val', va, vay), ('test', ts, tsy)):
            pred = clf.predict(emb[idx])
            out[name + '_macro'].append(metrics.f1_score(y, pred, average='macro'))
            out[name + '_micro'].append(metrics.f1_score(y, pred, average='micro'))
    return {k: float(np.mean(v)) for k, v in out.items()}


def similarity(emb, splits):
    """Cosine top-k similarity search (Sim@5 / Sim@10; Jaccard overlap for multi-label)."""
    ts, tsy = splits[4], splits[5]
    x = emb[ts]
    n = x.shape[0]
    sim = pairwise.cosine_similarity(x) - np.eye(n)
    res = {}
    for top in (5, 10):
        idx = np.argsort(sim, axis=1)[:, -top:]
        if tsy.ndim == 2:
            nbr_y = tsy[idx]
            inter = np.logical_and(nbr_y, tsy[:, None, :]).sum(axis=2)
            union = np.maximum(np.logical_or(nbr_y, tsy[:, None, :]).sum(axis=2), 1)
            res[f'sim@{top}'] = float(np.mean(inter / union))
        else:
            res[f'sim@{top}'] = float(
                np.mean(np.sum(tsy[idx] == tsy[:, None], axis=1) / top)
            )
    return res


def clustering(emb, splits, repeat=10):
    """K-means clustering (NMI / ARI) over all labeled nodes averaged across restarts."""
    if splits[1].ndim == 2:
        return {}
    idx = np.concatenate([splits[0], splits[2], splits[4]])
    y = np.concatenate([splits[1], splits[3], splits[5]])
    k = len(set(y.tolist()))
    nmi, ari = [], []
    for seed in range(repeat):
        pred = KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(emb[idx])
        nmi.append(normalized_mutual_info_score(y, pred))
        ari.append(adjusted_rand_score(y, pred))
    return {'nmi': float(np.mean(nmi)), 'ari': float(np.mean(ari))}


def eval_oof_rho_w(spa_emb, spe_emb, val_idx, val_y):
    """Out-of-fold validation estimate of within-class cross-view error correlation rho_w."""
    views = {
        'spa': (spa_emb - spa_emb.mean(0)) / (spa_emb.std(0) + 1e-8),
        'spe': (spe_emb - spe_emb.mean(0)) / (spe_emb.std(0) + 1e-8),
    }
    classes = sorted(set(val_y.tolist()))
    rhos = []
    for c0, c1 in itertools.combinations(classes, 2):
        mv = np.isin(val_y, [c0, c1])
        idx, y = val_idx[mv], (val_y[mv] == c1).astype(int)
        if min((y == 0).sum(), (y == 1).sum()) < 5:
            continue
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        oof = {k: np.zeros(len(y)) for k in views}
        for a, b in skf.split(idx, y):
            for k, X in views.items():
                oof[k][b] = (
                    LDA(solver='lsqr', shrinkage='auto')
                    .fit(X[idx[a]], y[a])
                    .decision_function(X[idx[b]])
                )
        r = np.mean([np.corrcoef(oof['spa'][y == c], oof['spe'][y == c])[0, 1] for c in (0, 1)])
        rhos.append(float(r))
    return float(np.mean(rhos)) if rhos else float('nan')
