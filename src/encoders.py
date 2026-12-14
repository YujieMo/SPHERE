"""Core SPHERE neural architectures: relation-aware spatial encoder, contractive M-SOS spectral
filter, and unified dual-view self-supervised model.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_sparse import matmul as spmm


def _init_xavier(module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0.0)


class ProjectionHead(nn.Module):
    """Two-layer MLP projection head with BatchNorm and ReLU."""

    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )
        _init_xavier(self)

    def forward(self, x):
        return self.net(x)


class SpatialEncoder(nn.Module):
    """Compact (1- or 2-layer) relation-aware spatial anchor for heterogeneous graphs."""

    def __init__(self, in_dim, hid_dim, hid_dim2, out_dim, nt_rel, node_idx, num_target, num_layers=2):
        super().__init__()
        self.nt_rel = nt_rel
        self.node_idx = node_idx
        self.num_target = int(num_target)
        self.num_layers = int(num_layers)
        self.tgt = [t for t in nt_rel if int(node_idx[t].min()) == 0][0]

        self.rel_lin = nn.ModuleDict()
        if self.num_layers == 1:
            assert hid_dim == out_dim, '1-layer spatial encoder requires hid_dim == out_dim'
            for r in nt_rel[self.tgt]:
                self.rel_lin['0' + r] = nn.Linear(in_dim, hid_dim, bias=False)
            self.fc = None
            self.nbr_types = []
        else:
            nbr_types = []
            for r in nt_rel[self.tgt]:
                dst = r.split('-')[-1]
                if dst not in nbr_types:
                    nbr_types.append(dst)
            self.nbr_types = nbr_types
            for t in nbr_types:
                for r in nt_rel[t]:
                    self.rel_lin['0' + r] = nn.Linear(in_dim, hid_dim, bias=False)
            for r in nt_rel[self.tgt]:
                self.rel_lin['1' + r] = nn.Linear(hid_dim, hid_dim2, bias=False)
            self.fc = nn.Linear(hid_dim2 + in_dim, out_dim, bias=False)
        _init_xavier(self)

    def _layer1(self, graph, features, ntype):
        vecs = [
            F.relu(self.rel_lin['0' + r](torch.spmm(graph[ntype][j], features[self.node_idx[r.split('-')[1]]])))
            for j, r in enumerate(self.nt_rel[ntype])
        ]
        return torch.mean(torch.stack(vecs, dim=0), dim=0)

    def forward(self, graph, features):
        if self.num_layers == 1:
            return self._layer1(graph, features, self.tgt)[: self.num_target]
        e1 = {t: self._layer1(graph, features, t) for t in self.nbr_types}
        vecs = [
            F.relu(self.rel_lin['1' + r](torch.spmm(graph[self.tgt][j], e1[r.split('-')[-1]])))
            for j, r in enumerate(self.nt_rel[self.tgt])
        ]
        agg = torch.mean(torch.stack(vecs, dim=0), dim=0)
        out = self.fc(torch.hstack((agg, features[self.node_idx[self.tgt]])))
        return out[: self.num_target]


class DeepResSpatialEncoder(nn.Module):
    """Multi-layer residual heterogeneous spatial encoder (L >= 3) for depth control experiments."""

    def __init__(self, in_dim, hid_dim, out_dim, nt_rel, node_idx, num_target, num_layers=4):
        super().__init__()
        self.nt_rel = nt_rel
        self.node_idx = node_idx
        self.num_target = int(num_target)
        self.num_layers = int(num_layers)
        self.tgt = [t for t in nt_rel if int(node_idx[t].min()) == 0][0]

        self.in_proj = nn.Linear(in_dim, hid_dim)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(self.num_layers):
            md = nn.ModuleDict()
            for _, rels in nt_rel.items():
                for r in rels:
                    md[r] = nn.Linear(hid_dim, hid_dim, bias=False)
            self.layers.append(md)
            self.norms.append(nn.LayerNorm(hid_dim))
        self.fc = nn.Linear(hid_dim + in_dim, out_dim)
        _init_xavier(self)

    def forward(self, graph, features):
        h = F.relu(self.in_proj(features))
        for l in range(self.num_layers):
            nxt = torch.zeros_like(h)
            for nt, rels in self.nt_rel.items():
                vecs = [
                    F.relu(self.layers[l][r](torch.spmm(graph[nt][j], h[self.node_idx[r.split('-')[1]]])))
                    for j, r in enumerate(rels)
                ]
                nxt[self.node_idx[nt]] = torch.mean(torch.stack(vecs, dim=0), dim=0)
            h = self.norms[l](h + nxt)
        idx_t = self.node_idx[self.tgt]
        return self.fc(torch.cat([h[idx_t], features[idx_t]], dim=1))[: self.num_target]


class TypeFeatureAlign(nn.Module):
    """Type-specific linear feature projection mapping heterogeneous node types to a common width."""

    def __init__(self, in_dims, emb_dim, input_drop=0.0):
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(d, emb_dim, bias=False) for d in in_dims])
        self.drop = nn.Dropout(input_drop)
        _init_xavier(self)

    def forward(self, feature_list):
        return torch.cat([self.drop(lin(feat)) for lin, feat in zip(self.proj, feature_list)], dim=0)


def enum_basis(x, adjs, lis, L):
    """Compute the exact low-order typed path basis [x, P_1 x, ..., P_M x] up to order L."""
    basis = [x]
    last = {}
    for k in range(1, L + 1):
        now = {}
        for p in lis[k]:
            out = spmm(adjs[p], x) if k == 1 else spmm(adjs[p[:2]], last[p[2:]])
            now[p] = out
            basis.append(out)
        last = now
    return basis


def enum_apply(x, adjs, lis, coef, L):
    """Evaluate sum_{|p| <= L} c_p P_p(A) x using prefix sharing."""
    h = coef[0] * x
    c = 1
    last = {}
    for k in range(1, L + 1):
        now = {}
        for p in lis[k]:
            out = spmm(adjs[p], x) if k == 1 else spmm(adjs[p[:2]], last[p[2:]])
            now[p] = out
            h = h + coef[c] * out
            c += 1
        last = now
    return h


class MSOSSpeEncoder(nn.Module):
    """Contractive Multi-Branch Sum-of-Squares (M-SOS) spectral graph filter:

        H_theta(A) = sum_{b=1..B} Q_b(A)^T Q_b(A),   Q_b(A) = E_{L,b}(A) + F_b(A).

    Guaranteed symmetric positive semidefinite over symmetrically bi-degree-normalized shifts,
    contractive at every hop via symmetric type-degree normalization, and linear in K and |R|.
    """

    def __init__(
        self,
        emb_dim,
        h_dim,
        lis,
        lis_t,
        L,
        K,
        B,
        dropout,
        beta_init=0.08,
        gamma=0.90,
        init_rho=0.65,
        beta_decay=0.7,
        identity_init=False,
    ):
        super().__init__()
        self.rels = list(lis[1])
        self.rev = [r[::-1] if r[::-1] in self.rels else r for r in self.rels]
        self.L = int(L)
        self.K = int(K)
        self.B = int(B)
        self.bounded = True
        self.lis = {k: list(lis[k]) for k in range(1, self.L + 1)}
        self.lis_t = {k: list(lis_t[k]) for k in range(1, self.L + 1)}

        self.lin1 = nn.Linear(emb_dim, h_dim)
        nn.init.xavier_uniform_(self.lin1.weight.data)
        self.lin1.bias.data.fill_(0.0)
        self.drop = nn.Dropout(dropout)

        # Coherent-sign multi-branch initialization for the exact low-order part E_{L,b}
        n_exact = 1 + sum(len(v) for v in self.lis.values())
        bound = np.sqrt(3.0 / n_exact)
        T0 = np.random.uniform(-bound, bound, n_exact)
        T0 = T0 / np.sum(np.abs(T0))
        coefs = []
        for b in range(self.B):
            eps = np.random.uniform(-bound, bound, n_exact)
            eps = eps / np.sum(np.abs(eps))
            T = T0 + (0.0 if b == 0 else 0.25 * eps)
            coefs.append((T / np.sum(np.abs(T))) / np.sqrt(self.B))
        self.coef = nn.Parameter(torch.tensor(np.stack(coefs, axis=0), dtype=torch.float32))
        if identity_init:
            with torch.no_grad():
                self.coef.mul_(0.1)
                self.coef[:, 0] = 1.0 / np.sqrt(self.B)

        # Contractive symmetric type-degree normalization:
        #   alpha_eff[b, k, r] = gamma * tanh(u[b, k, r]) / sqrt(d_out(s(r)) * d_in(t(r)))
        nr = len(self.rels)
        d_out, d_in = {}, {}
        for r in self.rels:
            d_out[r[0]] = d_out.get(r[0], 0) + 1
            d_in[r[-1]] = d_in.get(r[-1], 0) + 1
        stn = torch.tensor(
            [1.0 / np.sqrt(d_out[r[0]] * d_in[r[-1]]) for r in self.rels], dtype=torch.float32
        )
        self.register_buffer('_alpha_scale', float(gamma) * stn)

        pairs, seen = [], set()
        for j, r in enumerate(self.rels):
            if j in seen:
                continue
            rv = self.rels.index(r[::-1]) if r[::-1] in self.rels else j
            pairs.append((j, rv))
            seen.add(j)
            seen.add(rv)
        rho0 = torch.full((self.B, self.K, nr), float(init_rho))
        if len(pairs) > 1:
            for b in range(self.B):
                j1, j2 = pairs[b % len(pairs)]
                rho0[b, :, j1] = min(0.92, float(init_rho) + 0.12)
                if j2 != j1:
                    rho0[b, :, j2] = min(0.92, float(init_rho) + 0.12)
        self.alpha = nn.Parameter(torch.atanh(rho0.clamp(-0.95, 0.95)))

        w = torch.tensor([float(beta_decay) ** k for k in range(self.K)], dtype=torch.float32)
        w = w * (float(beta_init) / (w.sum() * np.sqrt(self.B)))
        self.beta = nn.Parameter(w.view(1, self.K).repeat(self.B, 1))

    def _alpha_eff(self):
        return torch.tanh(self.alpha) * self._alpha_scale.view(1, 1, -1)

    @staticmethod
    def _normalize(x):
        x = (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True)
        return torch.where(torch.isnan(x), torch.zeros_like(x), x)

    def _hop(self, adjs, names, coef, h):
        out = 0
        for j, name in enumerate(names):
            out = out + coef[j] * spmm(adjs[name], h)
        return out

    def _F_b(self, adjs, x, b, alpha_eff):
        y = 0
        h = x
        for k in range(self.K):
            h = self._hop(adjs, self.rels, alpha_eff[b, k], h)
            y = y + self.beta[b, k] * h
        return y

    def _Ft_b(self, adjs, y, b, alpha_eff):
        u = self.beta[b, self.K - 1] * y
        for k in range(self.K - 1, 0, -1):
            u = self.beta[b, k - 1] * y + self._hop(adjs, self.rev, alpha_eff[b, k], u)
        return self._hop(adjs, self.rev, alpha_eff[b, 0], u)

    def apply_op(self, x, x_adjs):
        alpha_eff = self._alpha_eff()
        fwd_basis = enum_basis(x, x_adjs, self.lis, self.L)
        out = 0
        for b in range(self.B):
            yb = sum(self.coef[b, i] * fwd_basis[i] for i in range(len(fwd_basis))) + self._F_b(
                x_adjs, x, b, alpha_eff
            )
            out = out + enum_apply(yb, x_adjs, self.lis_t, self.coef[b], self.L) + self._Ft_b(
                x_adjs, yb, b, alpha_eff
            )
        return out

    def forward(self, x_fea, x_adjs):
        x = self.drop(self._normalize(F.relu(self.lin1(x_fea))))
        return self.apply_op(x, x_adjs)


class EnumeratedSpeEncoder(nn.Module):
    """Enumerated non-commutative polynomial square filter (used for the enum control)."""

    def __init__(self, emb_dim, h_dim, lis, lis_t, K, dropout, identity_init=False):
        super().__init__()
        self.K = int(K)
        self.lis = lis
        self.lis_t = lis_t
        self.lin1 = nn.Linear(emb_dim, h_dim)
        nn.init.xavier_uniform_(self.lin1.weight.data)
        self.lin1.bias.data.fill_(0.0)
        self.drop = nn.Dropout(dropout)

        n_terms = 1 + sum(len(lis[k]) for k in range(1, self.K + 1))
        bound = np.sqrt(3.0 / n_terms)
        T = np.random.uniform(-bound, bound, n_terms)
        T = T / np.sum(np.abs(T))
        self.coef = nn.Parameter(torch.tensor(T, dtype=torch.float32))
        if identity_init:
            with torch.no_grad():
                self.coef.mul_(0.1)
                self.coef[0] = 1.0

    @staticmethod
    def _normalize(x):
        x = (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True)
        return torch.where(torch.isnan(x), torch.zeros_like(x), x)

    def apply_op(self, x, x_adjs):
        y = enum_apply(x, x_adjs, self.lis, self.coef, self.K)
        return enum_apply(y, x_adjs, self.lis_t, self.coef, self.K)

    def forward(self, x_fea, x_adjs):
        x = self.drop(self._normalize(F.relu(self.lin1(x_fea))))
        return self.apply_op(x, x_adjs)


class SPHEREModel(nn.Module):
    """Unified SPHERE model co-training spatial and spectral views with operator regularization."""

    def __init__(
        self,
        spa_encoder,
        type_align,
        spe_encoder,
        spa_dim,
        spe_dim,
        proj_dim=64,
        spe_dropout=0.0,
        use_spa_proj=False,
        clip_temp=1.0,
        w_cploss=1.0,
        w_align=1.0,
        alpha_reg=0.05,
        w_op=2.0,
        op_probes=64,
        op_hinge=False,
    ):
        super().__init__()
        self.spa_encoder = spa_encoder
        self.type_align = type_align
        self.spe_encoder = spe_encoder
        self.use_spa_proj = bool(use_spa_proj)
        self.clip_temp = float(clip_temp)
        self.w_cploss = float(w_cploss)
        self.w_align = float(w_align)
        self.alpha_reg = float(alpha_reg)
        self.w_op = float(w_op)
        self.op_probes = int(op_probes)
        self.op_hinge = bool(op_hinge)

        self.spa_proj_head = ProjectionHead(spa_dim, spa_dim, spa_dim, dropout=0.0)
        self.spe_proj_head = ProjectionHead(spe_dim, spe_dim, spe_dim, dropout=spe_dropout)
        self.align_spa = nn.Linear(spa_dim, proj_dim)
        self.align_spe = nn.Linear(spe_dim, proj_dim)
        _init_xavier(self.align_spa)
        _init_xavier(self.align_spe)

    def encode(self, graph, adjs_spe):
        h_spa = self.spa_encoder(graph.spa_graph, graph.spa_features)
        z_spa = self.spa_proj_head(h_spa) if self.use_spa_proj else h_spa
        x_spe = self.type_align(graph.spe_features)
        h_spe = self.spe_encoder(x_spe, adjs_spe)
        z_spe = self.spe_proj_head(h_spe)[: graph.num_target]
        return z_spa, z_spe

    def forward(self, graph, adjs_spe, seed=0, epoch=0):
        from losses import barlow_twins_loss, clip_loss, operator_cosine

        z_spa, z_spe = self.encode(graph, adjs_spe)
        a = self.align_spa(z_spa)
        b = self.align_spe(z_spe)

        loss = 0.0
        if self.w_align > 0:
            loss = loss + self.w_align * (
                clip_loss(a, b, temp=self.clip_temp) + clip_loss(b, a, temp=self.clip_temp)
            )
        if self.alpha_reg > 0:
            loss = loss + self.alpha_reg * (barlow_twins_loss(a, b) + barlow_twins_loss(b, a))
        loss = self.w_cploss * loss

        if self.w_op > 0 and self.training:
            rho, rho2 = operator_cosine(
                self,
                graph,
                adjs_spe,
                seed=seed,
                epoch=epoch,
                m=self.op_probes,
                hinge=self.op_hinge,
            )
            loss = loss + self.w_op * rho2
        return loss, z_spa, z_spe
