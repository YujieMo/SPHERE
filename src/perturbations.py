"""Deterministic input perturbations (feature masking and symmetric edge deletion) for robustness tests."""
import numpy as np
import torch
from torch_sparse import SparseTensor, mul, sum as sparsesum


def _keep_edge_mask(u, v, keep_prob):
    """Deterministic undirected edge hash so spatial and spectral views drop identical edges."""
    a = torch.minimum(u, v).to(torch.int64)
    b = torch.maximum(u, v).to(torch.int64)
    h = (a * 1000003 + b * 997 + (a ^ b) * 31) % 10000
    thresh = int(round(keep_prob * 10000))
    return (h < thresh) | (a == b)


def apply_perturbation(graph, feat_mask=0.0, edge_drop=0.0):
    """Apply matched feature masking and/or undirected edge deletion to both views in place."""
    info = {}
    if edge_drop > 0.0:
        keep_prob = 1.0 - float(edge_drop)
        kept_spa, tot_spa = 0, 0
        for nt, rels in graph.nt_rel.items():
            src_g = graph.node_idx[nt]
            new_list = []
            for j, rel in enumerate(rels):
                dst_g = graph.node_idx[rel.split('-')[-1]]
                mat = graph.spa_graph[nt][j].coalesce()
                dev = mat.device
                r, c = mat.indices()[0].cpu(), mat.indices()[1].cpu()
                mask = _keep_edge_mask(src_g[r], dst_g[c], keep_prob)
                tot_spa += int(r.numel())
                rk, ck = r[mask], c[mask]
                kept_spa += int(rk.numel())
                deg = torch.bincount(rk, minlength=mat.size(0)).float().clamp(min=1.0)
                val = 1.0 / deg[rk]
                new_list.append(
                    torch.sparse_coo_tensor(torch.stack([rk, ck]), val, mat.size(), device=dev).coalesce()
                )
            graph.spa_graph[nt] = new_list

        kept_spe, tot_spe = 0, 0
        for rname, adj in list(graph.adjs_row.items()):
            dev = adj.device()
            row, col, _ = adj.coo()
            rc, cc = row.cpu(), col.cpu()
            mask = _keep_edge_mask(rc, cc, keep_prob)
            tot_spe += int(rc.numel())
            rk, ck = rc[mask], cc[mask]
            kept_spe += int(rk.numel())
            nadj = SparseTensor(row=rk, col=ck, sparse_sizes=adj.sizes()).fill_value(1.0)
            deg = sparsesum(nadj, dim=1)
            deg_inv = deg.pow_(-1.0)
            deg_inv.masked_fill_(deg_inv == float('inf'), 0.0)
            graph.adjs_row[rname] = mul(nadj, deg_inv.view(-1, 1)).to(dev)
        info['edge_drop'] = float(edge_drop)
        info['spa_kept'] = f'{kept_spa}/{tot_spa}'
        info['spe_kept'] = f'{kept_spe}/{tot_spe}'

    if feat_mask > 0.0:
        n = graph.num_target
        X = graph.spa_features
        d = X.shape[1]
        rng = np.random.RandomState(12345)
        spe_tgt = next((fe for fe in graph.spe_features if fe.shape[0] == n), None)
        d_eff = spe_tgt.shape[1] if (spe_tgt is not None and spe_tgt.shape[1] <= d) else d
        cols = torch.as_tensor(
            np.sort(rng.choice(d_eff, int(round(feat_mask * d_eff)), replace=False)), device=X.device
        )
        X[:n, cols] = 0.0
        for fe in graph.spe_features:
            if fe.shape[0] == n and fe.shape[1] == d_eff:
                fe[:, cols] = 0.0
                break
        info['feat_mask'] = float(feat_mask)
        info['masked_cols'] = f'{len(cols)}/{d_eff}'
    return info
