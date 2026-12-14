"""Scalable SPHERE implementation for 64-relation HGB-Freebase (180,098 nodes, 8 types, 64 relations)."""
import collections
import inspect
import os
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn import metrics
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import pairwise
from sklearn.utils.extmath import randomized_svd
from torch.utils.checkpoint import checkpoint
from torch_sparse import SparseTensor, matmul as spmm, mul, sum as sparsesum

from metrics import l2_norm, scatter_snr, setup_seed
from shifts import make_sym_adjs


def load_freebase(root='./data/Freebase', device='cuda:0', use_cache=True):
    """Load HGB-Freebase with label-free 136-d structural features and official HGB splits.

    Caches portable edge arrays and features to ``<root>/freebase_sphere_cache.pt`` so loading
    works across both native ``torch_sparse`` and the pure-PyTorch CSR fallback.
    """
    device = torch.device(device)
    cache_path = os.path.join(root, 'freebase_sphere_cache.pt')
    if use_cache and os.path.exists(cache_path):
        load_kw = {'map_location': 'cpu'}
        if 'weights_only' in inspect.signature(torch.load).parameters:
            load_kw['weights_only'] = False
        d = torch.load(cache_path, **load_kw)
        N = int(d['N'])
        adjs = {}
        for nm, (r, c) in d['edges'].items():
            adj = SparseTensor(row=r.long(), col=c.long(), sparse_sizes=(N, N)).coalesce().fill_value(1.0)
            deg = sparsesum(adj, dim=1)
            inv = deg.pow_(-1.0)
            inv.masked_fill_(inv == float('inf'), 0.0)
            adjs[nm] = mul(adj, inv.view(-1, 1)).to(device)
        return dict(
            N=N,
            n_tgt=int(d['n_tgt']),
            n_types=int(d['n_types']),
            type_ranges=d['type_ranges'],
            adjs=adjs,
            rel_meta=d['rel_meta'],
            feats=d['feats'].to(device),
            splits=d['splits'],
        )

    pairs = []
    with open(os.path.join(root, 'node.dat')) as f:
        for line in f:
            p = line.strip().split('\t')
            if len(p) >= 3:
                pairs.append((int(p[0]), int(p[2])))
    N = max(i for i, _ in pairs) + 1
    assert N == len(pairs), f'Expected contiguous 0..N-1 node IDs, got N={N} vs {len(pairs)}'
    node_types = np.empty(N, dtype=np.int64)
    for nid, nt in pairs:
        node_types[nid] = nt
    n_types = int(node_types.max()) + 1
    type_ranges = {}
    for t in range(n_types):
        idx = np.where(node_types == t)[0]
        assert idx[-1] - idx[0] + 1 == len(idx), f'Non-contiguous node type {t}'
        type_ranges[t] = (int(idx[0]), int(idx[-1]) + 1)
    n_tgt = type_ranges[0][1]

    raw_edges = collections.defaultdict(lambda: ([], []))
    with open(os.path.join(root, 'link.dat')) as f:
        for line in f:
            p = line.strip().split('\t')
            if len(p) >= 3:
                u, v, et = int(p[0]), int(p[1]), int(p[2])
                raw_edges[et][0].append(u)
                raw_edges[et][1].append(v)

    adjs, rel_meta, edges_cpu = {}, {}, {}
    all_r, all_c, deg_cols = [], [], []
    for et, (us, vs) in sorted(raw_edges.items()):
        us = np.array(us, dtype=np.int64)
        vs = np.array(vs, dtype=np.int64)
        st, dt = int(node_types[us[0]]), int(node_types[vs[0]])
        if st == dt:
            r = np.concatenate([us, vs])
            c = np.concatenate([vs, us])
            nm = f'R{et:02d}_{st}_{dt}'
            rt, ct = torch.from_numpy(r), torch.from_numpy(c)
            adj = SparseTensor(row=rt, col=ct, sparse_sizes=(N, N)).coalesce().fill_value(1.0)
            deg = sparsesum(adj, dim=1)
            deg_cols.append(torch.log1p(deg).numpy())
            inv = deg.pow_(-1.0)
            inv.masked_fill_(inv == float('inf'), 0.0)
            adjs[nm] = mul(adj, inv.view(-1, 1))
            rel_meta[nm] = (st, dt, nm)
            edges_cpu[nm] = (rt.to(torch.int32), ct.to(torch.int32))
            all_r.append(r)
            all_c.append(c)
        else:
            nm_f = f'R{et:02d}_{st}_{dt}'
            nm_b = f'R{et:02d}r_{dt}_{st}'
            for nm, rr, cc, s_t, d_t, rv in [
                (nm_f, us, vs, st, dt, nm_b),
                (nm_b, vs, us, dt, st, nm_f),
            ]:
                rt, ct = torch.from_numpy(rr), torch.from_numpy(cc)
                adj = SparseTensor(row=rt, col=ct, sparse_sizes=(N, N)).coalesce().fill_value(1.0)
                deg = sparsesum(adj, dim=1)
                deg_cols.append(torch.log1p(deg).numpy())
                inv = deg.pow_(-1.0)
                inv.masked_fill_(inv == float('inf'), 0.0)
                adjs[nm] = mul(adj, inv.view(-1, 1))
                rel_meta[nm] = (s_t, d_t, rv)
                edges_cpu[nm] = (rt.to(torch.int32), ct.to(torch.int32))
            all_r.extend([us, vs])
            all_c.extend([vs, us])

    # Label-free structural node features: [type one-hot | log-degree profile | 64-d global SVD]
    rr_all = np.concatenate(all_r)
    cc_all = np.concatenate(all_c)
    A_glob = sp.csr_matrix((np.ones(len(rr_all), dtype=np.float32), (rr_all, cc_all)), shape=(N, N))
    A_glob.sum_duplicates()
    A_glob.data[:] = 1.0
    d_glob = np.asarray(A_glob.sum(1)).ravel()
    d_inv_sqrt = np.where(d_glob > 0, 1.0 / np.sqrt(np.maximum(d_glob, 1.0)), 0.0).astype(np.float32)
    A_norm = sp.diags(d_inv_sqrt) @ A_glob @ sp.diags(d_inv_sqrt)
    U, S, _ = randomized_svd(A_norm, n_components=64, n_iter=7, random_state=0)
    svd_feat = (U * np.sqrt(np.maximum(S, 1e-8))[None, :]).astype(np.float32)
    svd_feat = svd_feat / (np.linalg.norm(svd_feat, axis=1, keepdims=True) + 1e-8)

    onehot = np.zeros((N, n_types), dtype=np.float32)
    onehot[np.arange(N), node_types] = 1.0
    deg_mat = np.stack(deg_cols, axis=1).astype(np.float32)
    deg_mat = deg_mat / (np.linalg.norm(deg_mat, axis=1, keepdims=True) + 1e-8)
    feats = torch.from_numpy(np.concatenate([onehot, deg_mat, svd_feat], axis=1))

    # Official HGB splits (stratified 80/20 train/val from label.dat + official label.dat.test)
    tr_all_idx, tr_all_y = [], []
    with open(os.path.join(root, 'label.dat')) as f:
        for line in f:
            p = line.strip().split('\t')
            if len(p) >= 4:
                tr_all_idx.append(int(p[0]))
                tr_all_y.append(int(p[3]))
    ts_idx, ts_y = [], []
    with open(os.path.join(root, 'label.dat.test')) as f:
        for line in f:
            p = line.strip().split('\t')
            if len(p) >= 4:
                ts_idx.append(int(p[0]))
                ts_y.append(int(p[3]))
    tr_all_idx, tr_all_y = np.array(tr_all_idx), np.array(tr_all_y)
    ts_idx, ts_y = np.array(ts_idx), np.array(ts_y)

    rng = np.random.RandomState(0)
    tr_idx, va_idx = [], []
    for c in sorted(set(tr_all_y.tolist())):
        ic = tr_all_idx[tr_all_y == c]
        ic = ic[rng.permutation(len(ic))]
        nv = max(1, int(round(0.2 * len(ic))))
        va_idx.append(ic[:nv])
        tr_idx.append(ic[nv:])
    tr_idx = np.sort(np.concatenate(tr_idx))
    va_idx = np.sort(np.concatenate(va_idx))
    y_map = {int(i): int(y) for i, y in zip(tr_all_idx, tr_all_y)}
    tr_y = np.array([y_map[i] for i in tr_idx])
    va_y = np.array([y_map[i] for i in va_idx])
    splits = (tr_idx, tr_y, va_idx, va_y, ts_idx, ts_y)

    if use_cache:
        torch.save(
            dict(
                N=N,
                n_tgt=n_tgt,
                n_types=n_types,
                type_ranges=type_ranges,
                edges=edges_cpu,
                rel_meta=rel_meta,
                feats=feats,
                splits=splits,
            ),
            cache_path,
        )

    return dict(
        N=N,
        n_tgt=n_tgt,
        n_types=n_types,
        type_ranges=type_ranges,
        adjs={k: v.to(device) for k, v in adjs.items()},
        rel_meta=rel_meta,
        feats=feats.to(device),
        splits=splits,
    )


class FreebaseShallowSpatialEncoder(nn.Module):
    """1-hop relation-aware spatial encoder targeting Book nodes."""

    def __init__(self, in_dim, hid_dim, tgt_rels, dropout=0.2):
        super().__init__()
        self.tgt_rels = list(tgt_rels)
        self.rel_lins = nn.ModuleList([nn.Linear(in_dim, hid_dim, bias=False) for _ in self.tgt_rels])
        self.self_lin = nn.Linear(in_dim, hid_dim)
        self.norm = nn.LayerNorm(hid_dim)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(hid_dim * 2, hid_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hid_dim, hid_dim)
        )

    def forward(self, x, adjs, n_tgt):
        agg = 0
        for lin, rname in zip(self.rel_lins, self.tgt_rels):
            h = spmm(adjs[rname], x)[:n_tgt]
            agg = agg + F.relu(lin(h))
        agg = agg / len(self.tgt_rels)
        s = F.relu(self.self_lin(x[:n_tgt]))
        return self.norm(self.fc(self.drop(torch.cat([agg, s], dim=1))))


class FreebaseSpatialEncoder(nn.Module):
    """2-hop relation-aware spatial anchor over all 64 directed relations on Freebase."""

    def __init__(self, in_dim, hid_dim, rel_meta, dropout=0.25):
        super().__init__()
        self.rels = sorted(rel_meta.keys())
        self.tgt_rels = [r for r in self.rels if rel_meta[r][0] == 0]
        self.lin1_self = nn.Linear(in_dim, hid_dim)
        self.lin1_nbr = nn.Linear(in_dim, hid_dim, bias=False)
        self.rel_w1 = nn.Parameter(torch.zeros(len(self.rels)))
        self.norm1 = nn.LayerNorm(hid_dim)

        self.rel_lins2 = nn.ModuleList([nn.Linear(hid_dim, hid_dim, bias=False) for _ in self.tgt_rels])
        self.self_lin2 = nn.Linear(hid_dim, hid_dim)
        self.skip_in = nn.Linear(in_dim, hid_dim)
        self.norm2 = nn.LayerNorm(hid_dim)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Sequential(
            nn.Linear(hid_dim * 2, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid_dim, hid_dim),
        )

    def _hop1(self, x_in, w1, adjs):
        h1_in = self.lin1_nbr(self.drop(x_in))
        agg1 = torch.zeros_like(h1_in)
        cnt1 = torch.zeros((x_in.size(0), 1), device=x_in.device, dtype=x_in.dtype)
        for j, rname in enumerate(self.rels):
            m = spmm(adjs[rname], h1_in)
            agg1 = agg1 + w1[j] * m
            cnt1 = cnt1 + w1[j] * (m.abs().sum(dim=1, keepdim=True) > 0).float()
        return agg1 / cnt1.clamp(min=1.0)

    def forward(self, x, adjs, n_tgt):
        w1 = F.softplus(self.rel_w1) + 0.5
        if self.training:
            agg1 = checkpoint(lambda _x, _w: self._hop1(_x, _w, adjs), x, w1, use_reentrant=False)
        else:
            agg1 = self._hop1(x, w1, adjs)
        h1 = self.norm1(F.relu(self.lin1_self(x) + agg1))
        h1_d = self.drop(h1)

        agg2 = torch.zeros((n_tgt, h1.size(1)), device=x.device, dtype=x.dtype)
        cnt2 = torch.zeros((n_tgt, 1), device=x.device, dtype=x.dtype)
        for lin, rname in zip(self.rel_lins2, self.tgt_rels):
            m = spmm(adjs[rname], h1_d)[:n_tgt]
            agg2 = agg2 + F.relu(lin(m))
            cnt2 = cnt2 + (m.abs().sum(dim=1, keepdim=True) > 0).float()
        agg2 = agg2 / cnt2.clamp(min=1.0)
        s2 = F.relu(self.self_lin2(h1_d[:n_tgt]) + self.skip_in(x[:n_tgt]))
        h_backbone = self.norm2(agg2 + s2)
        z = self.proj(torch.cat([agg2, s2], dim=1))
        return z, h_backbone

    def apply_op(self, Xi, adjs, n_tgt):
        agg1 = 0
        for rname in self.rels:
            agg1 = agg1 + spmm(adjs[rname], Xi)
        agg1 = agg1 / len(self.rels)
        agg2 = 0
        for rname in self.tgt_rels:
            agg2 = agg2 + spmm(adjs[rname], agg1)[:n_tgt]
        return agg2 / len(self.tgt_rels)


class FreebaseMSOSBase(nn.Module):
    """Contractive multi-branch sum-of-squares (M-SOS) spectral operator for 64-relation Freebase."""

    def __init__(
        self,
        in_dim,
        hid_dim,
        rel_meta,
        K=4,
        B=2,
        mode='msos',
        gamma=0.90,
        init_rho=0.65,
        beta_init=0.08,
        beta_decay=0.7,
        dropout=0.2,
    ):
        super().__init__()
        self.rels = sorted(rel_meta.keys())
        self.rev = [rel_meta[r][2] for r in self.rels]
        self.K = K
        self.B = B if mode == 'msos' else 1
        self.mode = mode
        self.in_proj = nn.Linear(in_dim, hid_dim)
        self.drop = nn.Dropout(dropout)
        self.proj_head = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.BatchNorm1d(hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, hid_dim),
        )

        nr = len(self.rels)
        n_exact = 1 + nr
        bound = np.sqrt(3.0 / n_exact)
        T0 = np.random.uniform(-bound, bound, n_exact)
        T0 = T0 / np.sum(np.abs(T0))
        coefs = []
        for b in range(self.B):
            eps = np.random.uniform(-bound, bound, n_exact)
            eps = eps / np.sum(np.abs(eps))
            T = T0 + (0.0 if b == 0 else 0.25 * eps)
            coefs.append((T / np.sum(np.abs(T))) / np.sqrt(self.B))
        self.coef = nn.Parameter(torch.tensor(np.stack(coefs, 0), dtype=torch.float32))

        if mode == 'msos':
            d_out, d_in = {}, {}
            for r in self.rels:
                st, dt, _ = rel_meta[r]
                d_out[st] = d_out.get(st, 0) + 1
                d_in[dt] = d_in.get(dt, 0) + 1
            stn = torch.tensor(
                [1.0 / np.sqrt(d_out[rel_meta[r][0]] * d_in[rel_meta[r][1]]) for r in self.rels],
                dtype=torch.float32,
            )
            self.register_buffer('_alpha_scale', float(gamma) * stn)
            rho0 = torch.full((self.B, K, nr), float(init_rho))
            self.alpha = nn.Parameter(torch.atanh(rho0.clamp(-0.95, 0.95)))
        else:
            self.register_buffer('_alpha_scale', None)
            self.alpha = nn.Parameter(torch.full((self.B, K, nr), 1.0 / nr))

        w = torch.tensor([float(beta_decay) ** k for k in range(K)], dtype=torch.float32)
        w = w * (float(beta_init) / (w.sum() * np.sqrt(self.B)))
        self.beta = nn.Parameter(w.view(1, K).repeat(self.B, 1))

    def _alpha_eff(self):
        if self.mode == 'msos':
            return torch.tanh(self.alpha) * self._alpha_scale.view(1, 1, -1)
        return self.alpha

    @staticmethod
    def _norm(x):
        return (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-6)

    def _hop(self, adjs, names, coef, h, use_ckpt=False):
        def _fn(_h, _c):
            out = None
            for j, nm in enumerate(names):
                t = _c[j] * spmm(adjs[nm], _h)
                out = t if out is None else (out + t)
            return out

        if use_ckpt and self.training and h.requires_grad:
            return checkpoint(_fn, h, coef, use_reentrant=False)
        return _fn(h, coef)

    def apply_op(self, x, adjs, use_ckpt=False):
        alpha_eff = self._alpha_eff()
        out = 0
        for b in range(self.B):
            yb = self.coef[b, 0] * x + self._hop(adjs, self.rels, self.coef[b, 1:], x, use_ckpt=use_ckpt)
            h = x
            for k in range(self.K):
                h = self._hop(adjs, self.rels, alpha_eff[b, k], h, use_ckpt=use_ckpt)
                yb = yb + self.beta[b, k] * h
            ob = self.coef[b, 0] * yb + self._hop(adjs, self.rev, self.coef[b, 1:], yb, use_ckpt=use_ckpt)
            u = self.beta[b, self.K - 1] * yb
            for k in range(self.K - 1, 0, -1):
                u = self.beta[b, k - 1] * yb + self._hop(adjs, self.rev, alpha_eff[b, k], u, use_ckpt=use_ckpt)
            ob = ob + self._hop(adjs, self.rev, alpha_eff[b, 0], u, use_ckpt=use_ckpt)
            out = out + ob
        return out

    def forward(self, x, adjs, n_tgt):
        h0 = self.drop(self._norm(F.relu(self.in_proj(x))))
        h = self.apply_op(h0, adjs, use_ckpt=True)[:n_tgt]
        return self.proj_head(h)


class FreebaseMSOSEncoder(FreebaseMSOSBase):
    """Contractive M-SOS spectral encoder returning projection z_e and LayerNorm backbone h_e."""

    def __init__(
        self,
        in_dim,
        hid_dim,
        rel_meta,
        K=4,
        B=2,
        mode='msos',
        gamma=0.90,
        init_rho=0.65,
        beta_init=0.12,
        beta_decay=0.75,
        dropout=0.25,
    ):
        super().__init__(
            in_dim,
            hid_dim,
            rel_meta,
            K=K,
            B=B,
            mode=mode,
            gamma=gamma,
            init_rho=init_rho,
            beta_init=beta_init,
            beta_decay=beta_decay,
            dropout=dropout,
        )
        self.out_norm = nn.LayerNorm(hid_dim)
        self.proj_head = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid_dim, hid_dim),
        )

    def forward(self, x, adjs, n_tgt):
        h0 = self.drop(self._norm(F.relu(self.in_proj(x))))
        h = self.out_norm(self.apply_op(h0, adjs, use_ckpt=True)[:n_tgt])
        z = self.proj_head(h)
        return z, h


class FreebaseSIGNSpe(nn.Module):
    """Fixed precomputed K-hop uniform multi-relation feature bank (SIGN-style) for Freebase."""

    def __init__(self, in_dim, hid, rel_meta, K=4, dropout=0.25):
        super().__init__()
        self.rels = sorted(rel_meta.keys())
        self.K = K
        self.ch_proj = nn.ModuleList([nn.Linear(in_dim, hid) for _ in range(K + 1)])
        self.fuse = nn.Sequential(
            nn.Linear(hid, hid),
            nn.BatchNorm1d(hid),
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid, hid),
        )
        self.proj = nn.Sequential(
            nn.Linear(hid, hid), nn.BatchNorm1d(hid), nn.ReLU(), nn.Linear(hid, hid)
        )
        self._cached_hops = None

    def precompute(self, x, adjs, n_tgt):
        with torch.no_grad():
            hops = [x[:n_tgt].detach()]
            h = x.detach()
            for _ in range(self.K):
                nxt = 0
                for r in self.rels:
                    nxt = nxt + spmm(adjs[r], h)
                h = nxt / max(1, len(self.rels))
                hops.append(h[:n_tgt].detach())
            self._cached_hops = hops

    def forward(self, x, adjs, n_tgt):
        if self._cached_hops is None:
            self.precompute(x, adjs, n_tgt)
        agg = sum(F.relu(self.ch_proj[k](self._cached_hops[k])) for k in range(self.K + 1)) / (
            self.K + 1
        )
        h = self.fuse(agg)
        return self.proj(h), h


def patch_fb_sym_indef(spe):
    spe.branch_sign = nn.Parameter(
        torch.tensor([1.0] + [-1.0] * (spe.B - 1), dtype=torch.float32, device=spe.coef.device)
    )

    def _apply_indef(x, adjs, use_ckpt=False):
        alpha_eff = spe._alpha_eff()
        out = 0
        for b in range(spe.B):
            yb = spe.coef[b, 0] * x + spe._hop(adjs, spe.rels, spe.coef[b, 1:], x, use_ckpt=use_ckpt)
            h = x
            for k in range(spe.K):
                h = spe._hop(adjs, spe.rels, alpha_eff[b, k], h, use_ckpt=use_ckpt)
                yb = yb + spe.beta[b, k] * h
            ob = spe.coef[b, 0] * yb + spe._hop(adjs, spe.rev, spe.coef[b, 1:], yb, use_ckpt=use_ckpt)
            u = spe.beta[b, spe.K - 1] * yb
            for k in range(spe.K - 1, 0, -1):
                u = spe.beta[b, k - 1] * yb + spe._hop(adjs, spe.rev, alpha_eff[b, k], u, use_ckpt=use_ckpt)
            ob = ob + spe._hop(adjs, spe.rev, alpha_eff[b, 0], u, use_ckpt=use_ckpt)
            out = out + spe.branch_sign[b] * ob
        return out

    spe.apply_op = _apply_indef


def patch_fb_asym_2k(spe):
    with torch.no_grad():
        c_p = spe.coef.detach().clone() * (1.0 + 0.3 * torch.randn_like(spe.coef))
        c_p[:, 1:] = -c_p[:, 1:]
        b_p = spe.beta.detach().clone() * (1.0 + 0.3 * torch.randn_like(spe.beta))
        a_p = spe.alpha.detach().clone() + 0.25 * torch.randn_like(spe.alpha)
    spe.coef_p = nn.Parameter(c_p)
    spe.beta_p = nn.Parameter(b_p)
    spe.alpha_p = nn.Parameter(a_p)

    def _apply_asym(x, adjs, use_ckpt=False):
        alpha_q = spe._alpha_eff()
        alpha_p = torch.tanh(spe.alpha_p) * spe._alpha_scale.view(1, 1, -1)
        out = 0
        for b in range(spe.B):
            yb = spe.coef[b, 0] * x + spe._hop(adjs, spe.rels, spe.coef[b, 1:], x, use_ckpt=use_ckpt)
            h = x
            for k in range(spe.K):
                h = spe._hop(adjs, spe.rels, alpha_q[b, k], h, use_ckpt=use_ckpt)
                yb = yb + spe.beta[b, k] * h
            ob = spe.coef_p[b, 0] * yb + spe._hop(adjs, spe.rev, spe.coef_p[b, 1:], yb, use_ckpt=use_ckpt)
            u = spe.beta_p[b, spe.K - 1] * yb
            for k in range(spe.K - 1, 0, -1):
                u = spe.beta_p[b, k - 1] * yb + spe._hop(adjs, spe.rev, alpha_p[b, k], u, use_ckpt=use_ckpt)
            ob = ob + spe._hop(adjs, spe.rev, alpha_p[b, 0], u, use_ckpt=use_ckpt)
            out = out + ob
        return out

    spe.apply_op = _apply_asym


def patch_fb_exact_t(spe, adjs_t):
    def _apply_op_t(x, adjs, use_ckpt=False):
        alpha_eff = spe._alpha_eff()
        out = 0
        for b in range(spe.B):
            yb = spe.coef[b, 0] * x + spe._hop(adjs, spe.rels, spe.coef[b, 1:], x, use_ckpt=use_ckpt)
            h = x
            for k in range(spe.K):
                h = spe._hop(adjs, spe.rels, alpha_eff[b, k], h, use_ckpt=use_ckpt)
                yb = yb + spe.beta[b, k] * h
            ob = spe.coef[b, 0] * yb + spe._hop(adjs_t, spe.rels, spe.coef[b, 1:], yb, use_ckpt=use_ckpt)
            u = spe.beta[b, spe.K - 1] * yb
            for k in range(spe.K - 1, 0, -1):
                u = spe.beta[b, k - 1] * yb + spe._hop(adjs_t, spe.rels, alpha_eff[b, k], u, use_ckpt=use_ckpt)
            ob = ob + spe._hop(adjs_t, spe.rels, alpha_eff[b, 0], u, use_ckpt=use_ckpt)
            out = out + ob
        return out

    spe.apply_op = _apply_op_t


def loss_clip_bt(za, zb, w_clip=1.0, w_bt=0.05, temp=0.8, batch_size=2048, n_chunks=8):
    n = za.shape[0]
    total = 0.0
    if w_clip > 0:
        perm = torch.randperm(n, device=za.device)[: batch_size * n_chunks]
        clip = 0.0
        actual = 0
        for s in range(0, len(perm), batch_size):
            idx = perm[s : s + batch_size]
            if len(idx) < 64 and n >= 64:
                continue
            a = F.normalize(za[idx], dim=1)
            b = F.normalize(zb[idx], dim=1)
            logits = (a @ b.t()) / temp
            lab = torch.arange(len(idx), device=za.device)
            clip = clip + 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.t(), lab))
            actual += 1
        total = total + w_clip * (clip / max(actual, 1))
    if w_bt > 0:
        na = (za - za.mean(0)) / (za.std(0) + 1e-6)
        nb = (zb - zb.mean(0)) / (zb.std(0) + 1e-6)
        C = (na.t() @ nb) / n
        diag = ((torch.diagonal(C) - 1.0) ** 2).sum()
        off = ((C - torch.diag(torch.diagonal(C))) ** 2).sum()
        total = total + w_bt * (diag + 5e-3 * off)
    return total


def eval_emb_full(emb, splits):
    """Linear probe (3 seeds, C=1.0) + cosine Sim@5 / Sim@10 on Freebase test nodes."""
    tr, try_, va, vay, ts, tsy = splits
    out = {k: [] for k in ('val_macro', 'val_micro', 'test_macro', 'test_micro')}
    for rs in range(3):
        clf = LogisticRegression(max_iter=500, random_state=rs, C=1.0)
        clf.fit(emb[tr], try_)
        for nm, idx, y in (('val', va, vay), ('test', ts, tsy)):
            p = clf.predict(emb[idx])
            out[nm + '_macro'].append(metrics.f1_score(y, p, average='macro'))
            out[nm + '_micro'].append(metrics.f1_score(y, p, average='micro'))
    res = {k: float(np.mean(v)) for k, v in out.items()}
    x = emb[ts]
    sim = pairwise.cosine_similarity(x) - np.eye(len(ts))
    for top in (5, 10):
        idx = np.argsort(sim, axis=1)[:, -top:]
        res[f'sim@{top}'] = float(np.mean(np.sum(tsy[idx] == tsy[:, None], axis=1) / top))
    return res


@torch.no_grad()
def check_sym_fb(spe, adjs, num_nodes, device):
    g = torch.Generator(device=device).manual_seed(7)
    X = torch.randn(num_nodes, 8, generator=g, device=device)
    Y = torch.randn(num_nodes, 8, generator=g, device=device)
    X = X / X.norm(dim=0, keepdim=True)
    Y = Y / Y.norm(dim=0, keepdim=True)
    HX = spe.apply_op(X, adjs, use_ckpt=False)
    HY = spe.apply_op(Y, adjs, use_ckpt=False)
    se = ((Y * HX).sum(0) - (X * HY).sum(0)).abs().max().item() / (
        HX.norm(dim=0).mean().item() + 1e-12
    )
    mq = (X * HX).sum(0).min().item()
    return float(se), float(mq)


def train_freebase_one(fb, adjs_sym, variant, cfg, seed, device):
    """Train and evaluate SPHERE or a controlled ablation on Freebase for one random seed."""
    setup_seed(seed)
    device = torch.device(device)
    N, n_tgt = fb['N'], fb['n_tgt']
    c = dict(cfg)
    if variant == 'noOp':
        c['w_op'] = 0.0
    elif variant == 'noCLIP':
        c['w_clip'] = 0.0
    elif variant == 'noBT':
        c['w_bt'] = 0.0
    elif variant == 'B1K8':
        c['B'] = 1
        c['K'] = 8

    # Standalone single-view ablations
    if variant in ('SpaOnly', 'SpecOnly'):
        tgt_rels = [r for r, (st, _, _) in sorted(fb['rel_meta'].items()) if st == 0]
        if variant == 'SpaOnly':
            enc = FreebaseShallowSpatialEncoder(fb['feats'].shape[1], 128, tgt_rels).to(device)
            adjs_use = fb['adjs']
        else:
            enc = FreebaseMSOSBase(fb['feats'].shape[1], 128, fb['rel_meta'], K=c['K'], B=c['B']).to(device)
            adjs_use = adjs_sym
        opt = torch.optim.AdamW(enc.parameters(), lr=c['lr'], weight_decay=c.get('weight_decay', 1e-4))
        t0 = time.time()
        x = fb['feats']
        for _ in range(c['epochs']):
            enc.train()
            opt.zero_grad()
            x1 = F.dropout(x, p=0.20, training=True)
            x2 = F.dropout(x, p=0.35, training=True)
            z1 = enc(x1, adjs_use, n_tgt)
            if variant == 'SpecOnly':
                with torch.no_grad():
                    z2 = enc(x2, adjs_use, n_tgt)
            else:
                z2 = enc(x2, adjs_use, n_tgt)
            loss = loss_clip_bt(z1, z2, w_clip=1.0, w_bt=0.02, temp=0.5)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt.step()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        dt = time.time() - t0
        enc.eval()
        with torch.no_grad():
            emb = enc(x, adjs_use, n_tgt).cpu().numpy()
        ev = eval_emb_full(emb, fb['splits'])
        del enc, opt
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        return dict(backbone_snr2=ev, backbone_l2=ev, train_s=round(dt, 2))

    adjs_spe = fb['adjs'] if variant == 'exactT' else adjs_sym
    spa = FreebaseSpatialEncoder(
        fb['feats'].shape[1], c['hid'], fb['rel_meta'], dropout=c['dropout']
    ).to(device)
    if variant == 'SIGN':
        spe = FreebaseSIGNSpe(
            fb['feats'].shape[1], c['hid'], fb['rel_meta'], K=c['K'], dropout=c['dropout']
        ).to(device)
        spe.precompute(fb['feats'], adjs_spe, n_tgt)
    else:
        spe = FreebaseMSOSEncoder(
            fb['feats'].shape[1], c['hid'], fb['rel_meta'], K=c['K'], B=c['B'], dropout=c['dropout']
        ).to(device)
        if variant == 'exactT':
            patch_fb_exact_t(spe, {k: v.t() for k, v in fb['adjs'].items()})
        elif variant == 'sym_indef':
            patch_fb_sym_indef(spe)
        elif variant == 'asym_2k':
            patch_fb_asym_2k(spe)

    params = list(spa.parameters()) + list(spe.parameters())
    opt = torch.optim.AdamW(params, lr=c['lr'], weight_decay=c.get('weight_decay', 1e-4))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=c['epochs'], eta_min=c['lr'] * 0.1
    )

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    m_probes = int(c.get('probe_m', 16))
    for ep in range(c['epochs']):
        spa.train()
        spe.train()
        opt.zero_grad()
        za, _ = spa(fb['feats'], fb['adjs'], n_tgt)
        ze, _ = spe(fb['feats'], adjs_spe, n_tgt)
        loss = loss_clip_bt(za, ze, w_clip=c['w_clip'], w_bt=c['w_bt'], temp=c['temp'])
        if variant != 'SIGN' and c['w_op'] > 0:
            g = torch.Generator(device=device).manual_seed(seed * 100003 + ep * 997)
            Xi = torch.randint(0, 2, (N, m_probes), generator=g, device=device, dtype=torch.float32) * 2.0 - 1.0
            with torch.no_grad():
                A = spa.apply_op(Xi, fb['adjs'], n_tgt)
            B_op = spe.apply_op(Xi, adjs_spe, use_ckpt=True)[:n_tgt]
            rho = (A * B_op).sum() / (A.norm() * B_op.norm() + 1e-8)
            loss = loss + c['w_op'] * (rho ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    dt = time.time() - t0
    peak_mib = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == 'cuda' else 0.0
    )

    spa.eval()
    spe.eval()
    sym_err, min_qf = (None, None)
    if variant != 'SIGN':
        sym_err, min_qf = check_sym_fb(spe, adjs_spe, N, device)
    with torch.no_grad():
        _, ha = spa(fb['feats'], fb['adjs'], n_tgt)
        _, he = spe(fb['feats'], adjs_spe, n_tgt)
        ha_np, he_np = ha.cpu().numpy(), he.cpu().numpy()

    a_l2, b_l2 = l2_norm(ha_np), l2_norm(he_np)
    as_, ae_ = max(1.0, scatter_snr(a_l2, 7)), max(1.0, scatter_snr(b_l2, 7))
    r_l2 = eval_emb_full(np.concatenate([a_l2, b_l2], axis=1), fb['splits'])
    r_snr2 = eval_emb_full(
        np.concatenate([(as_ ** 2) * a_l2, (ae_ ** 2) * b_l2], axis=1), fb['splits']
    )

    del spa, spe, opt, sched, ha, he
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    return dict(
        backbone_l2=r_l2,
        backbone_snr2=r_snr2,
        as_ae=[float(as_), float(ae_)],
        sym_err=sym_err,
        min_qf=min_qf,
        train_s=round(dt, 2),
        peak_mem_mib=round(peak_mib, 1),
    )
