"""Symmetric bi-degree shift normalization and numerical symmetry / PSD verification."""
import torch
from torch_sparse import mul, sum as sparsesum


def make_sym_adjs(adjs):
    """Symmetric bi-degree normalization: A_tilde_r = D_{r,out}^{-1/2} A_r D_{r,in}^{-1/2}.

    Guarantees exact adjoint consistency A_tilde_r^T == A_tilde_{r^{-1}} and ||A_tilde_r||_2 <= 1,
    ensuring the multi-branch spectral filter H_theta = sum_b Q_b^T Q_b is symmetric PSD.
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
