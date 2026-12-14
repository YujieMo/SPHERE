"""Clean, unified data loaders for the four standard heterogeneous graph benchmarks:
ACM, DBLP, Aminer, and IMDB.
"""
from collections import defaultdict
from dataclasses import dataclass
import os
import os.path as osp
from typing import Dict, List, Tuple

import numpy as np
import scipy.sparse as sp
import torch
from torch_sparse import SparseTensor, mul, sum as sparsesum

from .hgb_loader import data_loader


@dataclass
class GraphData:
    """Unified heterogeneous graph container shared by the spatial and spectral views."""

    name: str
    num_nodes: int
    num_target: int
    num_classes: int
    # Spatial view
    spa_features: torch.Tensor
    spa_graph: Dict[str, List[torch.Tensor]]
    nt_rel: Dict[str, List[str]]
    node_idx: Dict[str, torch.Tensor]
    # Spectral view
    spe_features: List[torch.Tensor]
    in_dims: List[int]
    adjs_row: Dict[str, SparseTensor]
    lis: Dict[int, List[str]]
    lis_t: Dict[int, List[str]]
    # Official train / val / test splits: (tr_idx, tr_y, va_idx, va_y, ts_idx, ts_y)
    splits: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _l2_norm_rows(x):
    x = np.asarray(x, dtype=np.float32)
    nrm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, nrm, out=np.zeros_like(x), where=nrm > 1e-8)


def _row_normalize_scipy(mx):
    rowsum = np.asarray(mx.sum(1), dtype=np.float32).flatten()
    r_inv = np.divide(1.0, rowsum, out=np.zeros_like(rowsum), where=rowsum > 0)
    return sp.diags(r_inv).dot(mx)


def _scipy_to_torch_coo(mx, device):
    coo = mx.tocoo()
    indices = torch.from_numpy(np.vstack((coo.row, coo.col)).astype(np.int64))
    values = torch.from_numpy(coo.data.astype(np.float32))
    return torch.sparse_coo_tensor(indices, values, torch.Size(coo.shape), device=device).coalesce()


def _row_normalize_st(adj):
    adj = adj.fill_value(1.0)
    deg = sparsesum(adj, dim=1)
    deg_inv = deg.pow_(-1.0)
    deg_inv.masked_fill_(deg_inv == float('inf'), 0.0)
    return mul(adj, deg_inv.view(-1, 1))


def _build_typed_paths(rel_names, K):
    lis = {}
    for k in range(1, K + 1):
        lis[k] = []
        if k == 1:
            lis[k].extend(rel_names)
        else:
            for p in lis[k - 1]:
                for r in rel_names:
                    if p[-1] == r[0]:
                        lis[k].append(p + r)
    lis_t = {}
    for k, paths in lis.items():
        lis_t[k] = []
        for p in paths:
            rev = p[-2:][::-1]
            rem = p[:-2]
            while rem:
                rev += rem[-2:][::-1]
                rem = rem[:-2]
            lis_t[k].append(rev)
    return lis, lis_t


def _build_spa_subgraph(node_rel, edge_dict, node_idx, device):
    subgraph = {}
    for nt, rels in node_rel.items():
        rel_list = []
        for rel in rels:
            s, t = rel.split('-')
            sub = edge_dict[rel][node_idx[s].numpy(), :][:, node_idx[t].numpy()]
            sub = _row_normalize_scipy(sub)
            rel_list.append(_scipy_to_torch_coo(sub, device))
        subgraph[nt] = rel_list
    return subgraph


def _load_acm(data_root, K, device):
    dl = data_loader(osp.join(data_root, 'ACM'))
    shift, count, N = dl.nodes['shift'], dl.nodes['count'], dl.nodes['total']
    n_tgt = int(count[0])

    # Spatial features (binarized 1902-d across paper, author, subject, and one-hot term)
    raw_feats = []
    spe_feats = []
    for t in range(len(count)):
        attr = dl.nodes['attr'][t]
        if attr is None:
            raw_feats.append(np.eye(count[t], dtype=np.float32))
            spe_feats.append(torch.eye(count[t], dtype=torch.float32, device=device))
        else:
            raw_feats.append(np.asarray(attr, dtype=np.float32))
            spe_feats.append(torch.tensor(attr, dtype=torch.float32, device=device))

    spa_feat_np = np.concatenate(raw_feats, axis=0)
    spa_feat_np[spa_feat_np > 0] = 1.0
    spa_features = torch.from_numpy(spa_feat_np).to(device)

    # Spatial relation adjacencies
    L = dl.links['data']
    pp = (L[0] + L[1]).tocsr()
    pp = pp + sp.identity(N, format='csr').multiply(
        sp.csr_matrix(np.r_[np.ones(n_tgt), np.zeros(N - n_tgt)][:, None])
    )
    pp.data[:] = 1.0
    edge_dict = {
        'p-a': L[2].tocsr(),
        'a-p': L[3].tocsr(),
        'p-s': L[4].tocsr(),
        's-p': L[5].tocsr(),
        'p-t': L[6].tocsr(),
        't-p': L[7].tocsr(),
        'p-p': pp,
    }
    node_rel = {'p': ['p-a', 'p-s', 'p-t', 'p-p'], 'a': ['a-p'], 's': ['s-p'], 't': ['t-p']}
    node_idx = {
        k: torch.arange(shift[t], shift[t] + count[t], dtype=torch.long)
        for k, t in (('p', 0), ('a', 1), ('s', 2), ('t', 3))
    }
    spa_graph = _build_spa_subgraph(node_rel, edge_dict, node_idx, device)

    # Spectral relation adjacencies (row-normalized base shifts)
    raw_adjs = []
    for _, v in dl.links['data'].items():
        c = v.tocoo()
        raw_adjs.append(
            SparseTensor(
                row=torch.LongTensor(c.row),
                col=torch.LongTensor(c.col),
                sparse_sizes=(N, N),
            )
        )
    ordered = [raw_adjs[i] for i in range(0, len(raw_adjs), 2)] + [
        raw_adjs[i + 1] for i in range(0, len(raw_adjs), 2)
    ]
    r0, c0, _ = ordered[0].coo()
    r1, c1, _ = ordered[4].coo()
    pp_st = SparseTensor(
        row=torch.cat((r0, r1)), col=torch.cat((c0, c1)), sparse_sizes=(N, N)
    ).coalesce().set_diag()
    ordered[0] = pp_st
    ordered = [_row_normalize_st(a) for a in ordered]

    adjs_row = {
        'PP': ordered[0].to(device),
        'PA': ordered[1].to(device),
        'PC': ordered[2].to(device),
        'PK': ordered[3].to(device),
        'AP': ordered[5].to(device),
        'CP': ordered[6].to(device),
        'KP': ordered[7].to(device),
    }
    lis, lis_t = _build_typed_paths(list(adjs_row.keys()), K)

    # Official HGB split (200 per class train, remainder val, official test)
    ytr = np.asarray(dl.labels_train['data']).argmax(1)
    yts = np.asarray(dl.labels_test['data']).argmax(1)
    tr_ids = np.nonzero(np.asarray(dl.labels_train['mask']))[0]
    ts_ids = np.nonzero(np.asarray(dl.labels_test['mask']))[0]
    rng = np.random.RandomState(0)
    train_pairs, val_pairs = [], []
    for c in sorted(set(ytr[tr_ids].tolist())):
        ids = tr_ids[ytr[tr_ids] == c]
        ids = ids[rng.permutation(len(ids))]
        train_pairs += [(int(i), int(c)) for i in sorted(ids[:200])]
        val_pairs += [(int(i), int(c)) for i in sorted(ids[200:])]
    tr_arr = np.asarray(train_pairs, dtype=np.int64)
    va_arr = np.asarray(val_pairs, dtype=np.int64)
    ts_arr = np.asarray([(int(i), int(yts[i])) for i in ts_ids], dtype=np.int64)
    splits = (tr_arr[:, 0], tr_arr[:, 1], va_arr[:, 0], va_arr[:, 1], ts_arr[:, 0], ts_arr[:, 1])

    return GraphData(
        name='ACM',
        num_nodes=N,
        num_target=n_tgt,
        num_classes=int(dl.labels_test['num_classes']),
        spa_features=spa_features,
        spa_graph=spa_graph,
        nt_rel=node_rel,
        node_idx=node_idx,
        spe_features=spe_feats,
        in_dims=[f.shape[1] for f in spe_feats],
        adjs_row=adjs_row,
        lis=lis,
        lis_t=lis_t,
        splits=splits,
    )


def _load_dblp(data_root, K, device):
    link_spec = (
        (0, (0, 1), 'a-p', 'AP'),
        (3, (1, 0), 'p-a', 'PA'),
        (1, (1, 2), 'p-t', 'PT'),
        (4, (2, 1), 't-p', 'TP'),
        (2, (1, 3), 'p-v', 'PV'),
        (5, (3, 1), 'v-p', 'VP'),
    )
    dl = data_loader(osp.join(data_root, 'DBLP'))
    shift, count, N = dl.nodes['shift'], dl.nodes['count'], dl.nodes['total']
    n_tgt = int(count[0])

    native = []
    for t in range(4):
        raw = dl.nodes['attr'][t]
        arr = np.eye(count[t], dtype=np.float32) if raw is None else np.asarray(raw, dtype=np.float32)
        native.append(_l2_norm_rows(arr))
    max_dim = max(f.shape[1] for f in native)
    padded = [np.pad(f, ((0, 0), (0, max_dim - f.shape[1]))) for f in native]
    spa_features = torch.from_numpy(np.concatenate(padded, axis=0)).to(device)
    spe_feats = [torch.from_numpy(f).to(device) for f in native]

    L = dl.links['data']
    edge_dict = {spa_name: L[lid].tocsr() for lid, _, spa_name, _ in link_spec}
    node_rel = {'a': ['a-p'], 'p': ['p-a', 'p-t', 'p-v'], 't': ['t-p'], 'v': ['v-p']}
    node_idx = {
        k: torch.arange(shift[t], shift[t] + count[t], dtype=torch.long)
        for k, t in (('a', 0), ('p', 1), ('t', 2), ('v', 3))
    }
    spa_graph = _build_spa_subgraph(node_rel, edge_dict, node_idx, device)

    adjs_row = {}
    for lid, _, _, spe_name in link_spec:
        c = L[lid].tocoo()
        adj = SparseTensor(
            row=torch.LongTensor(c.row), col=torch.LongTensor(c.col), sparse_sizes=(N, N)
        )
        adjs_row[spe_name] = _row_normalize_st(adj).to(device)
    lis, lis_t = _build_typed_paths(list(adjs_row.keys()), K)

    # Stratified 80/20 train/val from official HGB train file + official HGB test file
    ytr = np.asarray(dl.labels_train['data']).argmax(1)
    yts = np.asarray(dl.labels_test['data']).argmax(1)
    tr_all = np.nonzero(np.asarray(dl.labels_train['mask']))[0]
    ts_ids = np.nonzero(np.asarray(dl.labels_test['mask']))[0]
    rng = np.random.RandomState(0)
    train_pairs, val_pairs = [], []
    for c in sorted(set(ytr[tr_all].tolist())):
        ids = tr_all[ytr[tr_all] == c]
        ids = ids[rng.permutation(len(ids))]
        n_val = int(len(ids) * 0.2)
        val_pairs += [(int(i), int(c)) for i in sorted(ids[:n_val])]
        train_pairs += [(int(i), int(c)) for i in sorted(ids[n_val:])]
    train_pairs.sort(key=lambda x: x[0])
    val_pairs.sort(key=lambda x: x[0])
    tr_arr = np.asarray(train_pairs, dtype=np.int64)
    va_arr = np.asarray(val_pairs, dtype=np.int64)
    ts_arr = np.asarray([(int(i), int(yts[i])) for i in sorted(ts_ids.tolist())], dtype=np.int64)
    splits = (tr_arr[:, 0], tr_arr[:, 1], va_arr[:, 0], va_arr[:, 1], ts_arr[:, 0], ts_arr[:, 1])

    return GraphData(
        name='DBLP',
        num_nodes=N,
        num_target=n_tgt,
        num_classes=int(dl.labels_test['num_classes']),
        spa_features=spa_features,
        spa_graph=spa_graph,
        nt_rel=node_rel,
        node_idx=node_idx,
        spe_features=spe_feats,
        in_dims=[f.shape[1] for f in spe_feats],
        adjs_row=adjs_row,
        lis=lis,
        lis_t=lis_t,
        splits=splits,
    )


def _load_aminer(data_root, K, device):
    candidates = [
        osp.join(data_root, 'Aminer', 'raw'),
        osp.join(data_root, 'Aminer'),
        osp.join(osp.dirname(osp.abspath(data_root)), 'dataset', 'Aminer', 'raw'),
        './dataset/Aminer/raw',
    ]
    raw_dir = next((p for p in candidates if osp.exists(osp.join(p, 'features_0.npy'))), candidates[0])

    feat_parts = [
        np.load(osp.join(raw_dir, f'features_{i}.npy')).astype(np.float32) for i in range(3)
    ]
    feat_all = np.concatenate(feat_parts, axis=0)
    feat_all[feat_all > 0] = 1.0
    N = feat_all.shape[0]
    labels = np.load(osp.join(raw_dir, 'labels.npy')).astype(np.int64)
    n_tgt = int(labels.shape[0])

    tr_idx = np.load(osp.join(raw_dir, 'train_20.npy')).astype(np.int64)
    va_idx = np.load(osp.join(raw_dir, 'val_20.npy')).astype(np.int64)
    ts_idx = np.load(osp.join(raw_dir, 'test_20.npy')).astype(np.int64)
    splits = (tr_idx, labels[tr_idx], va_idx, labels[va_idx], ts_idx, labels[ts_idx])

    pa = np.loadtxt(osp.join(raw_dir, 'pa.txt'), dtype=np.int64)
    pr = np.loadtxt(osp.join(raw_dir, 'pr.txt'), dtype=np.int64)
    edge_dict = {
        'p-a': sp.csr_matrix((np.ones(len(pa), dtype=np.float32), (pa[:, 0], pa[:, 1])), shape=(N, N)),
        'a-p': sp.csr_matrix((np.ones(len(pa), dtype=np.float32), (pa[:, 1], pa[:, 0])), shape=(N, N)),
        'p-r': sp.csr_matrix((np.ones(len(pr), dtype=np.float32), (pr[:, 0], pr[:, 1])), shape=(N, N)),
        'r-p': sp.csr_matrix((np.ones(len(pr), dtype=np.float32), (pr[:, 1], pr[:, 0])), shape=(N, N)),
    }
    node_rel = {'p': ['p-a', 'p-r'], 'a': ['a-p'], 'r': ['r-p']}
    node_idx = {
        'p': torch.arange(0, 6564, dtype=torch.long),
        'a': torch.arange(6564, 19893, dtype=torch.long),
        'r': torch.arange(19893, 55783, dtype=torch.long),
    }

    spa_features = torch.from_numpy(feat_all).to(device)
    spa_graph = _build_spa_subgraph(node_rel, edge_dict, node_idx, device)

    spe_feats = [spa_features[node_idx[t]] for t in ('p', 'a', 'r')]
    adjs_row = {}
    for rel, mat in edge_dict.items():
        c = mat.tocoo()
        adj = SparseTensor(
            row=torch.LongTensor(c.row), col=torch.LongTensor(c.col), sparse_sizes=(N, N)
        )
        adjs_row[rel.replace('-', '').upper()] = _row_normalize_st(adj).to(device)
    lis, lis_t = _build_typed_paths(list(adjs_row.keys()), K)

    all_labeled = np.concatenate((tr_idx, va_idx, ts_idx))
    num_classes = int(labels[all_labeled].max()) + 1

    return GraphData(
        name='Aminer',
        num_nodes=N,
        num_target=n_tgt,
        num_classes=num_classes,
        spa_features=spa_features,
        spa_graph=spa_graph,
        nt_rel=node_rel,
        node_idx=node_idx,
        spe_features=spe_feats,
        in_dims=[f.shape[1] for f in spe_feats],
        adjs_row=adjs_row,
        lis=lis,
        lis_t=lis_t,
        splits=splits,
    )


def _load_imdb(data_root, K, device):
    dl = data_loader(osp.join(data_root, 'IMDB'))
    shift, count, N = dl.nodes['shift'], dl.nodes['count'], dl.nodes['total']
    n_tgt = int(count[0])

    fm = np.asarray(dl.nodes['attr'][0], dtype=np.float32)
    fd = np.asarray(dl.nodes['attr'][1], dtype=np.float32)
    fa = np.asarray(dl.nodes['attr'][2], dtype=np.float32)
    pad = fm.shape[1] - fd.shape[1]
    fd_pad = np.pad(fd, ((0, 0), (pad, 0)))
    fa_pad = np.pad(fa, ((0, 0), (pad, 0)))
    fk_pad = np.zeros((count[3], fm.shape[1]), dtype=np.float32)
    spa_features = torch.from_numpy(
        np.concatenate([_l2_norm_rows(fm), _l2_norm_rows(fd_pad), _l2_norm_rows(fa_pad), fk_pad], axis=0)
    ).to(device)

    spe_feats = []
    for t in range(len(count)):
        attr = dl.nodes['attr'][t]
        if attr is None:
            spe_feats.append(torch.eye(count[t], dtype=torch.float32, device=device))
        else:
            spe_feats.append(torch.tensor(attr, dtype=torch.float32, device=device))

    L = dl.links['data']
    edge_dict = {
        'm-d': L[0].tocsr(),
        'd-m': L[1].tocsr(),
        'm-a': L[2].tocsr(),
        'a-m': L[3].tocsr(),
        'm-k': L[4].tocsr(),
        'k-m': L[5].tocsr(),
    }
    node_rel = {'m': ['m-d', 'm-a', 'm-k'], 'd': ['d-m'], 'a': ['a-m'], 'k': ['k-m']}
    node_idx = {
        k: torch.arange(shift[t], shift[t] + count[t], dtype=torch.long)
        for k, t in (('m', 0), ('d', 1), ('a', 2), ('k', 3))
    }
    spa_graph = _build_spa_subgraph(node_rel, edge_dict, node_idx, device)

    raw_adjs = []
    for _, v in dl.links['data'].items():
        c = v.tocoo()
        raw_adjs.append(
            SparseTensor(
                row=torch.LongTensor(c.row), col=torch.LongTensor(c.col), sparse_sizes=(N, N)
            )
        )
    ordered = [raw_adjs[i] for i in range(0, len(raw_adjs), 2)] + [
        raw_adjs[i + 1] for i in range(0, len(raw_adjs), 2)
    ]
    ordered = [_row_normalize_st(a) for a in ordered]
    adjs_row = {
        'MD': ordered[0].to(device),
        'MA': ordered[1].to(device),
        'MK': ordered[2].to(device),
        'DM': ordered[3].to(device),
        'AM': ordered[4].to(device),
        'KM': ordered[5].to(device),
    }
    lis, lis_t = _build_typed_paths(list(adjs_row.keys()), K)

    y_all = np.asarray(dl.labels_train['data'] + dl.labels_test['data'], dtype=np.int32)
    tr_all = np.nonzero(np.asarray(dl.labels_train['mask']))[0]
    ts_ids = np.nonzero(np.asarray(dl.labels_test['mask']))[0]
    rng = np.random.RandomState(0)
    perm = rng.permutation(tr_all)
    n_val = int(len(perm) * 0.2)
    va_ids = np.sort(perm[:n_val])
    tr_ids = np.sort(perm[n_val:])
    splits = (tr_ids, y_all[tr_ids], va_ids, y_all[va_ids], ts_ids, y_all[ts_ids])

    return GraphData(
        name='IMDB',
        num_nodes=N,
        num_target=n_tgt,
        num_classes=int(dl.labels_test['num_classes']),
        spa_features=spa_features,
        spa_graph=spa_graph,
        nt_rel=node_rel,
        node_idx=node_idx,
        spe_features=spe_feats,
        in_dims=[f.shape[1] for f in spe_feats],
        adjs_row=adjs_row,
        lis=lis,
        lis_t=lis_t,
        splits=splits,
    )


def load_standard_dataset(name, data_root, K, device):
    """Load ACM, DBLP, Aminer, or IMDB into a unified GraphData container."""
    loaders = {
        'ACM': _load_acm,
        'DBLP': _load_dblp,
        'Aminer': _load_aminer,
        'IMDB': _load_imdb,
    }
    if name not in loaders:
        raise ValueError(f'Unsupported dataset: {name}')
    return loaders[name](data_root, int(K), torch.device(device))
