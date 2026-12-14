"""Controlled spectral filter ablations for SPHERE (Table 5).

Includes:
  - Sym-Indef : H = sum_b s_b Q_b^T Q_b (symmetric, same degree 2K, drops PSD).
  - Asym-2K   : H = sum_b P_b^T Q_b (untied forward/adjoint factors, drops symmetry & PSD).
  - SIGN      : Fixed precomputed multi-hop feature bank + MLP fusion under the same SSL loss.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_sparse import matmul as spmm

from encoders import enum_apply, enum_basis


def patch_sym_indef(enc):
    """Symmetric Indefinite control: H = sum_b s_b Q_b^T Q_b with learnable branch signs s_b."""
    init_s = [1.0] + [-1.0] * (enc.B - 1)
    enc.branch_sign = nn.Parameter(
        torch.tensor(init_s, dtype=torch.float32, device=enc.coef.device)
    )

    def _apply_sym_indef(x, x_adjs):
        alpha_eff = enc._alpha_eff()
        fwd_basis = enum_basis(x, x_adjs, enc.lis, enc.L)
        out = 0
        for b in range(enc.B):
            yb = (
                sum(enc.coef[b, i] * fwd_basis[i] for i in range(len(fwd_basis)))
                + enc._F_b(x_adjs, x, b, alpha_eff)
            )
            tb = enum_apply(yb, x_adjs, enc.lis_t, enc.coef[b], enc.L) + enc._Ft_b(
                x_adjs, yb, b, alpha_eff
            )
            out = out + enc.branch_sign[b] * tb
        return out

    enc.apply_op = _apply_sym_indef


def patch_asym_2k(enc):
    """Untied Asymmetric 2K control: H = sum_b P_b^T Q_b with independent degree-K factors."""
    with torch.no_grad():
        coef_p = enc.coef.detach().clone() * (1.0 + 0.3 * torch.randn_like(enc.coef))
        coef_p[:, 1:] = -coef_p[:, 1:]
        beta_p = enc.beta.detach().clone() * (1.0 + 0.3 * torch.randn_like(enc.beta))
        alpha_p = enc.alpha.detach().clone() + 0.25 * torch.randn_like(enc.alpha)
    enc.coef_p = nn.Parameter(coef_p)
    enc.beta_p = nn.Parameter(beta_p)
    enc.alpha_p = nn.Parameter(alpha_p)

    def _alpha_eff_p():
        return torch.tanh(enc.alpha_p) * enc._alpha_scale.view(1, 1, -1)

    def _pt_b(adjs, y, b, alpha_eff_p):
        u = enc.beta_p[b, enc.K - 1] * y
        for k in range(enc.K - 1, 0, -1):
            u = enc.beta_p[b, k - 1] * y + enc._hop(adjs, enc.rev, alpha_eff_p[b, k], u)
        return enc._hop(adjs, enc.rev, alpha_eff_p[b, 0], u)

    def _apply_asym_2k(x, x_adjs):
        alpha_q = enc._alpha_eff()
        alpha_eff_p = _alpha_eff_p()
        fwd_basis = enum_basis(x, x_adjs, enc.lis, enc.L)
        out = 0
        for b in range(enc.B):
            yb = (
                sum(enc.coef[b, i] * fwd_basis[i] for i in range(len(fwd_basis)))
                + enc._F_b(x_adjs, x, b, alpha_q)
            )
            tb = enum_apply(yb, x_adjs, enc.lis_t, enc.coef_p[b], enc.L) + _pt_b(
                x_adjs, yb, b, alpha_eff_p
            )
            out = out + tb
        return out

    enc.apply_op = _apply_asym_2k


class SIGNStyleSpeEncoder(nn.Module):
    """Fixed precomputed multi-hop feature bank (SIGN/SeHGNN-style) + MLP fusion."""

    def __init__(self, emb_dim, h_dim, lis, L, K, dropout):
        super().__init__()
        self.rels = list(lis[1])
        self.L = int(L)
        self.K = int(K)
        self.lis = {k: list(lis[k]) for k in range(1, self.L + 1)}
        n_exact = 1 + sum(len(v) for v in self.lis.values())
        self.n_ch = n_exact + max(0, self.K - self.L)
        self.ch_proj = nn.ModuleList([nn.Linear(emb_dim, h_dim) for _ in range(self.n_ch)])
        self.fuse = nn.Sequential(
            nn.Linear(h_dim, h_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h_dim, h_dim),
        )
        self.drop = nn.Dropout(dropout)

    def apply_op(self, x, x_adjs):
        basis = enum_basis(x, x_adjs, self.lis, self.L)
        return sum(basis) / len(basis)

    def forward(self, x_fea, x_adjs):
        with torch.no_grad():
            basis = enum_basis(x_fea.detach(), x_adjs, self.lis, self.L)
            h = x_fea.detach()
            for k in range(1, self.K + 1):
                nxt = 0
                for r in self.rels:
                    nxt = nxt + spmm(x_adjs[r], h)
                h = nxt / max(1, len(self.rels))
                if k > self.L:
                    basis.append(h)
        basis[0] = x_fea
        agg = 0
        for i, b_feat in enumerate(basis):
            t = F.relu(self.ch_proj[i](b_feat))
            t = (t - t.mean(1, keepdim=True)) / (t.std(1, keepdim=True) + 1e-6)
            agg = agg + t
        agg = self.drop(agg / len(basis))
        return self.fuse(agg)
