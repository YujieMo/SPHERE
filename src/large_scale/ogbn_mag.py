"""Scalable full-graph SPHERE implementation for million-node ogbn-mag (1.94M nodes, 42.2M edges)."""
import inspect
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn import metrics
from torch.utils.checkpoint import checkpoint as _ckpt
from torch_sparse import SparseTensor, matmul as spmm

from metrics import setup_seed


def _get_ogb_evaluator():
    try:
        from ogb.nodeproppred import Evaluator

        return Evaluator('ogbn-mag')
    except ImportError:

        class _AccEvaluator:
            def eval(self, d):
                yt = np.asarray(d['y_true']).reshape(-1)
                yp = np.asarray(d['y_pred']).reshape(-1)
                return {'acc': float((yt == yp).mean())}

        return _AccEvaluator()


def load_ogbn_mag(root='./data', device='cuda:0'):
    """Load ogbn-mag via OGB without DGL/PyG dependencies, caching edge arrays and propagated features."""
    device = torch.device(device)
    cpath = os.path.join(root, 'ogbn_mag_cache.pt')
    if os.path.exists(cpath):
        load_kw = {'map_location': 'cpu'}
        if 'weights_only' in inspect.signature(torch.load).parameters:
            load_kw['weights_only'] = False
        d = torch.load(cpath, **load_kw)
        d['feats'] = d['feats'].to(device)
        return d

    from ogb.nodeproppred import NodePropPredDataset

    ds = NodePropPredDataset(name='ogbn-mag', root=root)
    g, labels = ds[0]
    y = torch.from_numpy(np.asarray(labels['paper']).reshape(-1)).long()
    sp_idx = ds.get_idx_split()
    train_idx = torch.from_numpy(np.asarray(sp_idx['train']['paper'])).long()
    val_idx = torch.from_numpy(np.asarray(sp_idx['valid']['paper'])).long()
    test_idx = torch.from_numpy(np.asarray(sp_idx['test']['paper'])).long()

    num_nodes = g['num_nodes_dict']
    nP = int(num_nodes['paper'])
    nA = int(num_nodes['author'])
    nF = int(num_nodes['field_of_study'])
    nI = int(num_nodes['institution'])
    N = nP + nA + nF + nI
    off = {'P': 0, 'A': nP, 'F': nP + nA, 'I': nP + nA + nF}

    ei = g['edge_index_dict']

    def _edges(etype, st, dt):
        arr = ei[etype]
        return (
            torch.from_numpy(np.asarray(arr[0], dtype=np.int64)) + off[st],
            torch.from_numpy(np.asarray(arr[1], dtype=np.int64)) + off[dt],
        )

    u_pp, v_pp = _edges(('paper', 'cites', 'paper'), 'P', 'P')
    r_pp = torch.cat([u_pp, v_pp])
    c_pp = torch.cat([v_pp, u_pp])
    m_pp = r_pp != c_pp
    pp_st = SparseTensor(row=r_pp[m_pp], col=c_pp[m_pp], sparse_sizes=(N, N)).coalesce()
    r_pp, c_pp, _ = pp_st.coo()

    u_ap, v_ap = _edges(('author', 'writes', 'paper'), 'A', 'P')
    u_pf, v_pf = _edges(('paper', 'has_topic', 'field_of_study'), 'P', 'F')
    u_ai, v_ai = _edges(('author', 'affiliated_with', 'institution'), 'A', 'I')

    edges = {
        'PP': (r_pp.to(torch.int32), c_pp.to(torch.int32)),
        'AP': (u_ap.to(torch.int32), v_ap.to(torch.int32)),
        'PA': (v_ap.to(torch.int32), u_ap.to(torch.int32)),
        'PF': (u_pf.to(torch.int32), v_pf.to(torch.int32)),
        'FP': (v_pf.to(torch.int32), u_pf.to(torch.int32)),
        'AI': (u_ai.to(torch.int32), v_ai.to(torch.int32)),
        'IA': (v_ai.to(torch.int32), u_ai.to(torch.int32)),
    }

    # Zero-leakage feature propagation from standardized paper Word2Vec features to A, F, I
    xp = torch.from_numpy(np.asarray(g['node_feat_dict']['paper'], dtype=np.float32))
    xp = (xp - xp.mean(0)) / (xp.std(0) + 1e-6)
    feats = torch.zeros((N, xp.shape[1]), dtype=torch.float32)
    feats[:nP] = xp

    def _row_spmm_cpu(r32, c32, x):
        r = r32.long()
        c = c32.long()
        ones = torch.ones(r.numel(), dtype=torch.float32)
        deg = torch.zeros(N, dtype=torch.float32)
        deg.scatter_add_(0, r, ones)
        v = deg.clamp(min=1.0).pow(-1.0)[r]
        st = SparseTensor(row=r, col=c, value=v, sparse_sizes=(N, N))
        return spmm(st, x)

    feats[off['A'] : off['A'] + nA] = _row_spmm_cpu(*edges['AP'], feats)[off['A'] : off['A'] + nA]
    feats[off['F'] : off['F'] + nF] = _row_spmm_cpu(*edges['FP'], feats)[off['F'] : off['F'] + nF]
    feats[off['I'] : off['I'] + nI] = _row_spmm_cpu(*edges['IA'], feats)[off['I'] : off['I'] + nI]
    for k, sz in (('A', nA), ('F', nF), ('I', nI)):
        sl = slice(off[k], off[k] + sz)
        feats[sl] = (feats[sl] - feats[sl].mean(0)) / (feats[sl].std(0) + 1e-6)

    rel_meta = {
        'PP': ('P', 'P', 'PP'),
        'PA': ('P', 'A', 'AP'),
        'AP': ('A', 'P', 'PA'),
        'PF': ('P', 'F', 'FP'),
        'FP': ('F', 'P', 'PF'),
        'AI': ('A', 'I', 'IA'),
        'IA': ('I', 'A', 'AI'),
    }
    out = dict(
        N=N,
        nP=nP,
        off=off,
        counts={'P': nP, 'A': nA, 'F': nF, 'I': nI},
        rel_meta=rel_meta,
        edges=edges,
        feats=feats,
        y=y,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )
    os.makedirs(root, exist_ok=True)
    torch.save(out, os.path.join(root, 'ogbn_mag_cache.pt'))
    out['feats'] = feats.to(device)
    return out


def build_mag_adjs(edges, N, rel_meta, device):
    """Build row-normalized spatial shifts and symmetric bi-degree spectral shifts for ogbn-mag."""
    device = torch.device(device)
    adjs_row, adjs_sym = {}, {}
    for k, (r32, c32) in edges.items():
        r = r32.long().to(device)
        c = c32.long().to(device)
        ones = torch.ones(r.numel(), dtype=torch.float32, device=device)
        d_out = torch.zeros(N, dtype=torch.float32, device=device)
        d_out.scatter_add_(0, r, ones)
        d_in = torch.zeros(N, dtype=torch.float32, device=device)
        d_in.scatter_add_(0, c, ones)
        v_row = d_out.clamp(min=1.0).pow(-1.0)[r]
        v_sym = d_out.clamp(min=1.0).pow(-0.5)[r] * d_in.clamp(min=1.0).pow(-0.5)[c]
        adjs_row[k] = SparseTensor(row=r, col=c, value=v_row, sparse_sizes=(N, N))
        adjs_sym[k] = SparseTensor(row=r, col=c, value=v_sym, sparse_sizes=(N, N))
        del r, c, ones, d_out, d_in, v_row, v_sym

    g = torch.Generator(device=device).manual_seed(42)
    x = torch.randn(N, 4, generator=g, device=device)
    y = torch.randn(N, 4, generator=g, device=device)
    max_trans_err = 0.0
    for r, (_, _, rev_r) in rel_meta.items():
        lhs = (y * spmm(adjs_sym[r], x)).sum(0)
        rhs = (x * spmm(adjs_sym[rev_r], y)).sum(0)
        err = (lhs - rhs).abs().max().item() / (lhs.abs().mean().item() + 1e-12)
        max_trans_err = max(max_trans_err, err)
    return adjs_row, adjs_sym, float(max_trans_err)


class MAGSpatialEncoder(nn.Module):
    """Residual-anchored 2-hop heterogeneous spatial encoder (X_p, PP, PAP, PFP) for ogbn-mag."""

    def __init__(self, in_dim=128, proj_dim=256, dropout=0.2):
        super().__init__()
        self.raw_dim = in_dim * 4
        self.rel_w = nn.Parameter(torch.ones(4))
        self.res_net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.raw_dim, self.raw_dim),
            nn.BatchNorm1d(self.raw_dim),
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.raw_dim, self.raw_dim),
        )
        self.res_alpha = nn.Parameter(torch.tensor(0.2))
        self.proj = nn.Sequential(
            nn.Linear(self.raw_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.in_drop = nn.Dropout(0.15)

    def forward(self, cached):
        w = F.softplus(self.rel_w)
        vs = [w[i] * (self.in_drop(v) if self.training else v) for i, v in enumerate(cached)]
        base = F.normalize(torch.cat(vs, dim=1), dim=1)
        if self.training:
            h = _ckpt(
                lambda b, a: b + 0.20 * torch.tanh(a) * F.normalize(self.res_net(b), dim=1),
                base,
                self.res_alpha,
                use_reentrant=False,
            )
        else:
            h = base + 0.20 * torch.tanh(self.res_alpha) * F.normalize(self.res_net(base), dim=1)
        z = self.proj(h)
        return z, h

    def apply_op(self, Xi, adjs, nP):
        h_pp = spmm(adjs['PP'], Xi)[:nP]
        h_pap = spmm(adjs['PA'], spmm(adjs['AP'], Xi))[:nP]
        h_pfp = spmm(adjs['PF'], spmm(adjs['FP'], Xi))[:nP]
        return (h_pp + h_pap + h_pfp) / 3.0


class MAGMSOSBase(nn.Module):
    """Memory-checkpointed contractive M-SOS spectral operator for million-node ogbn-mag."""

    def __init__(
        self,
        in_dim,
        hid_dim,
        rel_meta,
        out_dim=256,
        K=3,
        B=2,
        mode='msos',
        gamma=0.90,
        init_rho=0.65,
        beta_init=0.08,
        beta_decay=0.7,
        dropout=0.2,
        in_drop=0.2,
    ):
        super().__init__()
        self.rels = sorted(rel_meta.keys())
        self.rev = [rel_meta[r][2] for r in self.rels]
        self.K = K
        self.B = B if mode == 'msos' else 1
        self.mode = mode
        self.in_drop = nn.Dropout(in_drop)
        self.in_proj = nn.Linear(in_dim, hid_dim)
        self.drop = nn.Dropout(dropout)
        self.proj_head = nn.Sequential(
            nn.Linear(hid_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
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

    def _hop(self, adjs, names, coef, h, use_ckpt=False):
        def _fn(_h, _c):
            out = None
            for j, nm in enumerate(names):
                t = _c[j] * spmm(adjs[nm], _h)
                out = t if out is None else (out + t)
            return out

        if use_ckpt and self.training and h.requires_grad:
            return _ckpt(_fn, h, coef, use_reentrant=False)
        return _fn(h, coef)

    def _branch_fwd(self, x, adjs, coef_b, alpha_b, beta_b, nP, use_ckpt=False):
        yb = coef_b[0] * x + self._hop(adjs, self.rels, coef_b[1:], x, use_ckpt=use_ckpt)
        h = x
        for k in range(self.K):
            h = self._hop(adjs, self.rels, alpha_b[k], h, use_ckpt=use_ckpt)
            yb = yb + beta_b[k] * h
        ob = coef_b[0] * yb + self._hop(adjs, self.rev, coef_b[1:], yb, use_ckpt=use_ckpt)
        u = beta_b[self.K - 1] * yb
        for k in range(self.K - 1, 0, -1):
            u = beta_b[k - 1] * yb + self._hop(adjs, self.rev, alpha_b[k], u, use_ckpt=use_ckpt)
        ob = ob + self._hop(adjs, self.rev, alpha_b[0], u, use_ckpt=use_ckpt)
        return ob[:nP]

    def apply_op(self, x, adjs, nP, use_ckpt=False):
        alpha_eff = self._alpha_eff()
        out = 0
        for b in range(self.B):
            ob = self._branch_fwd(x, adjs, self.coef[b], alpha_eff[b], self.beta[b], nP, use_ckpt=use_ckpt)
            out = out + ob
        return out


class MAGMSOSEncoder(MAGMSOSBase):
    """Contractive M-SOS spectral backbone + projection head for ogbn-mag."""

    def __init__(self, in_dim=128, rel_meta=None, proj_dim=256, K=3, B=2, dropout=0.2):
        super().__init__(
            in_dim,
            in_dim,
            rel_meta,
            out_dim=proj_dim,
            K=K,
            B=B,
            mode='msos',
            beta_init=0.25,
            beta_decay=0.75,
            dropout=dropout,
            in_drop=0.15,
        )
        with torch.no_grad():
            n_exact = self.coef.shape[1]
            base = torch.full((n_exact,), 0.90 / max(1, n_exact - 1))
            base[0] = 0.10
            for b in range(self.B):
                eps = (torch.rand(n_exact) - 0.5) * (0.0 if b == 0 else 0.08 / max(1, n_exact - 1))
                t = (base + eps).clamp(min=0.0)
                self.coef[b] = (t / t.sum()) / np.sqrt(self.B)
        self.in_scale = nn.Parameter(torch.tensor(0.15))
        self.res_net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, in_dim),
            nn.BatchNorm1d(in_dim),
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(in_dim, in_dim),
        )
        self.out_alpha = nn.Parameter(torch.tensor(0.2))
        self.proj_head = nn.Sequential(
            nn.Linear(in_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(),
            nn.Linear(proj_dim, proj_dim),
        )

    def forward(self, x, adjs, nP, use_ckpt=True):
        if use_ckpt and self.training:

            def _in(_x, _rs):
                xd = self.in_drop(_x)
                return xd + 0.15 * torch.tanh(_rs) * F.elu(self.in_proj(xd))

            h0 = _ckpt(_in, x, self.in_scale, use_reentrant=False)
        else:
            xd = self.in_drop(x) if self.training else x
            h0 = xd + 0.15 * torch.tanh(self.in_scale) * F.elu(self.in_proj(xd))
        hf = self.apply_op(h0, adjs, nP, use_ckpt=use_ckpt)
        base = F.normalize(hf, dim=1)
        h = base + 0.20 * torch.tanh(self.out_alpha) * F.normalize(self.res_net(base), dim=1)
        z = self.proj_head(h)
        return z, h


def init_mag_msos_weights(spe, device, c0=0.0, beta_init=2.0):
    with torch.no_grad():
        n_exact = spe.coef.shape[1]
        base = torch.full((n_exact,), (1.0 - c0) / max(1, n_exact - 1), device=device)
        base[0] = c0
        for b in range(spe.B):
            eps = (torch.rand(n_exact, device=device) - 0.5) * (
                0.0 if b == 0 else 0.08 / max(1, n_exact - 1)
            )
            t = (base + eps).clamp(min=0.0)
            spe.coef[b] = (t / (t.sum() + 1e-8)) / np.sqrt(spe.B)
        w = torch.tensor([0.75 ** k for k in range(spe.K)], dtype=torch.float32, device=device)
        w = w * (float(beta_init) / (w.sum() * np.sqrt(spe.B)))
        spe.beta.copy_(w.view(1, spe.K).repeat(spe.B, 1))


def patch_mag_asym_2k(spe):
    """Untie forward and adjoint factors: H = sum_b P_b^T Q_b (asymmetric non-PSD control)."""
    with torch.no_grad():
        c_p = spe.coef.detach().clone() * (1.0 + 0.3 * torch.randn_like(spe.coef))
        c_p[:, 1:] = -c_p[:, 1:]
        b_p = spe.beta.detach().clone() * (1.0 + 0.3 * torch.randn_like(spe.beta))
        a_p = spe.alpha.detach().clone() + 0.25 * torch.randn_like(spe.alpha)
    spe.coef_p = nn.Parameter(c_p)
    spe.beta_p = nn.Parameter(b_p)
    spe.alpha_p = nn.Parameter(a_p)

    def _apply_asym(x, adjs, nP, use_ckpt=False):
        alpha_q = spe._alpha_eff()
        alpha_p = torch.tanh(spe.alpha_p) * spe._alpha_scale.view(1, 1, -1)
        out = None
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
            part = ob[:nP]
            out = part if out is None else (out + part)
        return out

    spe.apply_op = _apply_asym


class MAGSIGNSpe(nn.Module):
    """Fixed precomputed K-hop uniform multi-relation feature bank (SIGN-style) for ogbn-mag."""

    def __init__(self, in_dim=128, rel_meta=None, proj_dim=256, K=3, dropout=0.2):
        super().__init__()
        self.rels = sorted(rel_meta.keys())
        self.K = K
        self.ch_proj = nn.ModuleList([nn.Linear(in_dim, in_dim) for _ in range(K + 1)])
        self.fuse = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.BatchNorm1d(in_dim),
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(in_dim, in_dim),
        )
        self.proj_head = nn.Sequential(
            nn.Linear(in_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self._cached_hops = None

    def precompute(self, x_all, adjs_sym, nP):
        with torch.no_grad():
            hops = [F.normalize(x_all[:nP].detach(), dim=1)]
            h = x_all.detach()
            for _ in range(self.K):
                nxt = None
                for r in self.rels:
                    t = spmm(adjs_sym[r], h)
                    nxt = t if nxt is None else (nxt + t)
                h = nxt / max(1, len(self.rels))
                hops.append(F.normalize(h[:nP].detach(), dim=1))
            self._cached_hops = hops

    def forward(self, x_all, adjs_sym, nP, use_ckpt=False):
        if self._cached_hops is None:
            self.precompute(x_all, adjs_sym, nP)
        agg = sum(F.relu(self.ch_proj[k](self._cached_hops[k])) for k in range(self.K + 1)) / (
            self.K + 1
        )
        h = F.normalize(self.fuse(agg), dim=1)
        return self.proj_head(h), h


def fast_clip_bt(
    za, zb, batch_size=128, n_chunks=32, temp=0.5, w_clip=1.0, bt_w=0.01, bt_sample=65536
):
    n = za.shape[0]
    loss = 0.0
    if w_clip > 0:
        eff_bs = min(batch_size, n)
        perm = torch.randperm(n, device=za.device)[: eff_bs * n_chunks]
        clip = 0.0
        actual = 0
        for s in range(0, len(perm), eff_bs):
            idx = perm[s : s + eff_bs]
            a = F.normalize(za[idx], dim=1)
            b = F.normalize(zb[idx], dim=1)
            logits = (a @ b.t()) / temp
            lab = torch.arange(len(idx), device=za.device)
            clip = clip + 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.t(), lab))
            actual += 1
        loss = loss + w_clip * (clip / max(actual, 1))
    if bt_w > 0:
        bidx = torch.randperm(n, device=za.device)[: min(n, bt_sample)]
        xa, xb = za[bidx], zb[bidx]
        na = (xa - xa.mean(0)) / (xa.std(0) + 1e-6)
        nb = (xb - xb.mean(0)) / (xb.std(0) + 1e-6)
        C = (na.t() @ nb) / len(bidx)
        diag = ((torch.diagonal(C) - 1.0) ** 2).sum()
        off = ((C - torch.diag(torch.diagonal(C))) ** 2).sum()
        loss = loss + bt_w * (diag + 5e-3 * off)
    return loss


@torch.no_grad()
def gpu_snr_proxy(Z_cpu, device, n_clusters=64, n_sample=32768, iters=15):
    """Spherical k-means scatter-ratio quality proxy for large-scale ogbn-mag."""
    device = torch.device(device)
    Z = F.normalize(Z_cpu.float(), dim=1)
    n_sample = min(n_sample, Z.size(0))
    n_clusters = min(n_clusters, n_sample)
    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(Z.size(0), generator=g)[:n_sample]
    Xs = Z[idx].to(device)
    cents = Xs[:n_clusters].clone()
    for _ in range(iters):
        assign = (Xs @ cents.t()).argmax(dim=1)
        new_c = torch.zeros_like(cents)
        cnt = torch.zeros((n_clusters, 1), device=device)
        new_c.index_add_(0, assign, Xs)
        cnt.index_add_(0, assign, torch.ones((Xs.size(0), 1), device=device))
        mask = cnt.squeeze(1) > 0
        cents[mask] = F.normalize(new_c[mask] / cnt[mask], dim=1)
    assign = (Xs @ cents.t()).argmax(dim=1)
    mu = Xs.mean(0, keepdim=True)
    sb, sw = 0.0, 0.0
    for c in range(n_clusters):
        m = assign == c
        nc = int(m.sum().item())
        if nc == 0:
            continue
        zc = Xs[m]
        mc = zc.mean(0, keepdim=True)
        sb += nc * float(((mc - mu) ** 2).sum().item())
        sw += float(((zc - mc) ** 2).sum().item())
    del Xs, cents
    return float(np.sqrt(sb / (sw + 1e-12)))


def eval_gpu_probe(emb, y, tr_idx, va_idx, ts_idx, device, probe='linear', epochs=60, lr=1e-2, seed=0):
    """Official OGB Evaluator('ogbn-mag') under linear probe or 2-layer MLP probe."""
    setup_seed(seed)
    device = torch.device(device)
    evaluator = _get_ogb_evaluator()
    d = emb.shape[1]
    n_cls = int(y.max().item()) + 1
    X_tr, y_tr = emb[tr_idx].to(device), y[tr_idx].to(device)
    X_va, y_va = emb[va_idx].to(device), y[va_idx].cpu().numpy()
    X_ts, y_ts = emb[ts_idx].to(device), y[ts_idx].cpu().numpy()

    if probe == 'linear':
        clf = nn.Linear(d, n_cls).to(device)
    else:
        clf = nn.Sequential(
            nn.Linear(d, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, n_cls),
        ).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bs = 16384
    best_val, best_res = -1.0, {}
    n_tr = len(tr_idx)

    for ep in range(epochs):
        clf.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            opt.zero_grad()
            loss = F.cross_entropy(clf(X_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
        sched.step()
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            clf.eval()
            with torch.no_grad():
                p_va = clf(X_va).argmax(1).cpu().numpy()
                va_acc = evaluator.eval({'y_true': y_va[:, None], 'y_pred': p_va[:, None]})['acc']
                if va_acc > best_val:
                    best_val = va_acc
                    p_ts = clf(X_ts).argmax(1).cpu().numpy()
                    ts_acc = evaluator.eval({'y_true': y_ts[:, None], 'y_pred': p_ts[:, None]})['acc']
                    ts_ma = metrics.f1_score(y_ts, p_ts, average='macro', zero_division=0)
                    best_res = dict(val_acc=float(va_acc), test_acc=float(ts_acc), test_macro=float(ts_ma))
    del X_tr, y_tr, X_va, X_ts, clf
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return best_res


@torch.no_grad()
def eval_sim_gpu(emb, y, ts_idx, device, chunk=2048):
    """Exact cosine Sim@5 and Sim@10 on ogbn-mag test papers."""
    device = torch.device(device)
    X = F.normalize(emb[ts_idx].float().to(device), dim=1)
    yt = y[ts_idx].to(device)
    n = X.size(0)
    k_top = min(10, n - 1)
    hits5, hits10 = 0.0, 0.0
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        sim = X[s:e] @ X.t()
        ar = torch.arange(e - s, device=device)
        sim[ar, ar + s] = -1e9
        _, topk = torch.topk(sim, k=k_top, dim=1)
        ym = (yt[topk] == yt[s:e].unsqueeze(1)).float()
        hits5 += float(ym[:, : min(5, k_top)].mean(dim=1).sum().item())
        hits10 += float(ym.mean(dim=1).sum().item())
    del X, yt
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return {'sim@5': hits5 / n, 'sim@10': hits10 / n}


def eval_ssl_mag(emb_cpu, data, device, seed=0):
    emb_l2 = F.normalize(emb_cpu.float(), dim=1)
    r_lin = eval_gpu_probe(
        emb_l2, data['y'], data['train_idx'], data['val_idx'], data['test_idx'], device, probe='linear', seed=seed
    )
    r_mlp = eval_gpu_probe(
        emb_l2, data['y'], data['train_idx'], data['val_idx'], data['test_idx'], device, probe='mlp', seed=seed
    )
    r_sim = eval_sim_gpu(emb_l2, data['y'], data['test_idx'], device)
    return dict(
        val_lin=r_lin['val_acc'],
        test_lin=r_lin['test_acc'],
        test_lin_ma=r_lin['test_macro'],
        val_mlp=r_mlp['val_acc'],
        test_mlp=r_mlp['test_acc'],
        test_mlp_ma=r_mlp['test_macro'],
        **r_sim,
    )


def train_mag_one(data, adjs_row, adjs_sym, cached_spa, variant, cfg, seed, device):
    """Train and evaluate SPHERE or a controlled ablation on ogbn-mag for one random seed."""
    setup_seed(seed)
    device = torch.device(device)
    N, nP = data['N'], data['nP']
    x_all = data['feats']
    d_in = x_all.shape[1]

    epochs = int(cfg['epochs'])
    lr = float(cfg['lr'])
    wd = float(cfg.get('weight_decay', 1e-4))
    proj_dim = int(cfg.get('proj_dim', 256))
    K = int(cfg.get('K', 3))
    B = int(cfg.get('B', 2))
    dropout = float(cfg.get('dropout', 0.20))
    temp = float(cfg.get('temp', 0.5))
    bs = int(cfg.get('batch_size', 128))
    n_chunks = int(cfg.get('n_chunks', 32))
    bt_sample = int(cfg.get('bt_sample', 65536))
    probe_m = int(cfg.get('probe_m', 8))
    c0 = float(cfg.get('c0', 0.0))
    beta_init = float(cfg.get('beta_init', 2.0))

    if variant == 'SpaOnly':
        spa = MAGSpatialEncoder(d_in, proj_dim=proj_dim, dropout=dropout).to(device)
        opt = torch.optim.AdamW(spa.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)
        t0 = time.time()
        for _ in range(epochs):
            spa.train()
            opt.zero_grad()
            c1 = tuple(F.dropout(v, p=0.20, training=True) for v in cached_spa)
            c2 = tuple(F.dropout(v, p=0.35, training=True) for v in cached_spa)
            z1, _ = spa(c1)
            z2, _ = spa(c2)
            loss = fast_clip_bt(
                z1, z2, batch_size=bs, n_chunks=n_chunks, temp=temp, w_clip=1.0, bt_w=cfg['w_bt'], bt_sample=bt_sample
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(spa.parameters(), 1.0)
            opt.step()
            sched.step()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        dt = time.time() - t0
        spa.eval()
        with torch.no_grad():
            _, ha = spa(cached_spa)
            ha_l2 = F.normalize(ha.cpu(), dim=1)
        ev = eval_ssl_mag(ha_l2, data, device, seed=seed)
        del spa, opt, sched, ha, ha_l2
        return dict(back_snr2=ev, back_l2=ev, train_s=round(dt, 2))

    if variant == 'SpecOnly':
        spe = MAGMSOSEncoder(
            d_in, rel_meta=data['rel_meta'], proj_dim=proj_dim, K=K, B=B, dropout=dropout
        ).to(device)
        init_mag_msos_weights(spe, device, c0=c0, beta_init=beta_init)
        opt = torch.optim.AdamW(spe.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)
        t0 = time.time()
        for _ in range(epochs):
            spe.train()
            opt.zero_grad()
            with torch.no_grad():
                x2 = F.dropout(x_all, p=0.35, training=True)
                z2, _ = spe(x2, adjs_sym, nP, use_ckpt=False)
                del x2
            x1 = F.dropout(x_all, p=0.20, training=True)
            z1, _ = spe(x1, adjs_sym, nP, use_ckpt=True)
            del x1
            loss = fast_clip_bt(
                z1, z2, batch_size=bs, n_chunks=n_chunks, temp=temp, w_clip=1.0, bt_w=cfg['w_bt'], bt_sample=bt_sample
            )
            loss.backward()
            del z1, z2, loss
            torch.nn.utils.clip_grad_norm_(spe.parameters(), 1.0)
            opt.step()
            sched.step()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        dt = time.time() - t0
        spe.eval()
        with torch.no_grad():
            _, he = spe(x_all, adjs_sym, nP, use_ckpt=False)
            he_l2 = F.normalize(he.cpu(), dim=1)
        ev = eval_ssl_mag(he_l2, data, device, seed=seed)
        del spe, opt, sched, he, he_l2
        return dict(back_snr2=ev, back_l2=ev, train_s=round(dt, 2))

    w_clip = 0.0 if variant == 'noCLIP' else float(cfg['w_clip'])
    bt_w = 0.0 if variant == 'noBT' else float(cfg['w_bt'])
    w_op = 0.0 if variant in ('noOp', 'SIGN') else float(cfg['w_op'])

    spa = MAGSpatialEncoder(d_in, proj_dim=proj_dim, dropout=dropout).to(device)
    if variant == 'SIGN':
        spe = MAGSIGNSpe(
            d_in, rel_meta=data['rel_meta'], proj_dim=proj_dim, K=K, dropout=dropout
        ).to(device)
        spe.precompute(x_all, adjs_sym, nP)
    else:
        spe = MAGMSOSEncoder(
            d_in, rel_meta=data['rel_meta'], proj_dim=proj_dim, K=K, B=B, dropout=dropout
        ).to(device)
        init_mag_msos_weights(spe, device, c0=c0, beta_init=beta_init)
        if variant == 'asym_2k':
            patch_mag_asym_2k(spe)

    params = list(spa.parameters()) + list(spe.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.time()
    for ep in range(epochs):
        spa.train()
        spe.train()
        opt.zero_grad()
        za, _ = spa(cached_spa)
        ze, _ = spe(x_all, adjs_sym, nP, use_ckpt=True)
        loss = fast_clip_bt(
            za, ze, batch_size=bs, n_chunks=n_chunks, temp=temp, w_clip=w_clip, bt_w=bt_w, bt_sample=bt_sample
        )
        loss.backward()
        del za, ze, loss
        if w_op > 0:
            g = torch.Generator(device=device).manual_seed(seed * 100003 + ep * 997)
            Xi = torch.randint(0, 2, (N, probe_m), generator=g, device=device, dtype=torch.float32) * 2.0 - 1.0
            with torch.no_grad():
                A = spa.apply_op(Xi, adjs_row, nP)
            B_op = spe.apply_op(Xi, adjs_sym, nP, use_ckpt=True)
            rho = (A * B_op).sum() / (A.norm() * B_op.norm() + 1e-8)
            op_loss = w_op * (F.relu(rho) ** 2)
            op_loss.backward()
            del Xi, A, B_op, rho, op_loss
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    dt = time.time() - t0
    peak_gib = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == 'cuda' else 0.0
    )

    spa.eval()
    spe.eval()
    with torch.no_grad():
        _, ha = spa(cached_spa)
        _, he = spe(x_all, adjs_sym, nP, use_ckpt=False)
        ha_l2 = F.normalize(ha.cpu(), dim=1)
        he_l2 = F.normalize(he.cpu(), dim=1)
    as_ = max(1.0, gpu_snr_proxy(ha_l2, device))
    ae_ = max(1.0, gpu_snr_proxy(he_l2, device))
    res = dict(
        back_l2=eval_ssl_mag(torch.cat([ha_l2, he_l2], dim=1), data, device, seed=seed),
        back_snr2=eval_ssl_mag(
            torch.cat([(as_ ** 2) * ha_l2, (ae_ ** 2) * he_l2], dim=1), data, device, seed=seed
        ),
        as_ae=[float(as_), float(ae_)],
        train_s=round(dt, 2),
        peak_gib=round(peak_gib, 2),
    )
    del spa, spe, opt, sched, ha, he, ha_l2, he_l2
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return res
