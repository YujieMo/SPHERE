"""Relation shift normalizations and numerical symmetry / PSD verification utilities."""
import torch
from torch_sparse import matmul as spmm, mul, sum as sparsesum


def make_sym_adjs(adjs):
    """Symmetric bi-degree normalization: A_tilde_r = D_{r,out}^{-1/2} A_r D_{r,in}^{-1/2}.

    Guarantees exact adjoint consistency A_tilde_r^T == A_tilde_{r^{-1}} and ||A_tilde_r||_2 <= 1,
    so the multi-branch spectral filter H_theta = sum_b Q_b^T Q_b is exactly symmetric PSD.
    """
    out = {}
    for k, adj in adjs.items():
        bin_adj = adj.fill_value(1.0)
        d_out = sparsesum(bin_adj, dim=1).pow_(-0.5)
        d_out.masked_fill_(d_out == float('inf'), 0.0)
        d_in = sparsesum(bin_adj, dim=0).pow_(-0.5)
        d_in.masked_fill_(d_in == float('inf'), 0.0)
        out[k] = mul(mul(bin_adj, d_out.view(-1, 1)), d_in.view(1, -1))
    return out


def make_exact_t_adjs(adjs):
    """Precompute exact sparse transposes A_r^T for the row-normalized exact-transpose control."""
    return {k: adj.t() for k, adj in adjs.items()}


def patch_exact_transpose_msos(enc, adjs_t):
    """Patch MSOSSpeEncoder to use exact sparse transposes A_r^T in the adjoint sweep Q_b^T."""
    from encoders import enum_basis

    def _enum_apply_exact_t(yb, coef):
        h = coef[0] * yb
        c = 1
        k1_cache = {}
        for p in enc.lis[1]:
            t1 = spmm(adjs_t[p], yb)
            k1_cache[p] = t1
            h = h + coef[c] * t1
            c += 1
        if enc.L >= 2:
            for p in enc.lis[2]:
                r1, r2 = p[:2], p[2:]
                t2 = spmm(adjs_t[r2], k1_cache[r1])
                h = h + coef[c] * t2
                c += 1
        return h

    def _ft_exact_t(yb, b, alpha_eff):
        def _hop_t(coef, h):
            out = 0
            for j, name in enumerate(enc.rels):
                out = out + coef[j] * spmm(adjs_t[name], h)
            return out

        u = enc.beta[b, enc.K - 1] * yb
        for k in range(enc.K - 1, 0, -1):
            u = enc.beta[b, k - 1] * yb + _hop_t(alpha_eff[b, k], u)
        return _hop_t(alpha_eff[b, 0], u)

    def _apply_op_exact_t(x, x_adjs):
        alpha_eff = enc._alpha_eff()
        fwd_basis = enum_basis(x, x_adjs, enc.lis, enc.L)
        out = 0
        for b in range(enc.B):
            yb = (
                sum(enc.coef[b, i] * fwd_basis[i] for i in range(len(fwd_basis)))
                + enc._F_b(x_adjs, x, b, alpha_eff)
            )
            out = out + _enum_apply_exact_t(yb, enc.coef[b]) + _ft_exact_t(yb, b, alpha_eff)
        return out

    enc.apply_op = _apply_op_exact_t


@torch.no_grad()
def check_symmetry_and_psd(enc, adjs, num_nodes, device, n_probes=16, seed=123):
    """Randomized check of symmetry |y^T H x - x^T H y| / ||H x|| and quadratic form min(x^T H x)."""
    g = torch.Generator(device=device).manual_seed(seed)
    X = torch.randn(num_nodes, n_probes, generator=g, device=device)
    Y = torch.randn(num_nodes, n_probes, generator=g, device=device)
    X = X / X.norm(dim=0, keepdim=True)
    Y = Y / Y.norm(dim=0, keepdim=True)
    HX = enc.apply_op(X, adjs)
    HY = enc.apply_op(Y, adjs)
    sym_err = ((Y * HX).sum(0) - (X * HY).sum(0)).abs().max().item() / (
        HX.norm(dim=0).mean().item() + 1e-12
    )
    min_qf = (X * HX).sum(0).min().item()
    return float(sym_err), float(min_qf)
