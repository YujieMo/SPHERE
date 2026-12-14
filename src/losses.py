"""Self-supervised objectives for SPHERE: symmetric InfoNCE alignment (L_node),
Barlow Twins redundancy reduction (L_dim), and Rademacher operator-space regularization (L_op).
"""
import torch
import torch.nn.functional as F


def clip_loss(z_a, z_b, temp=1.0):
    """Symmetric cross-view InfoNCE alignment loss."""
    z_a = F.normalize(z_a, dim=-1, p=2)
    z_b = F.normalize(z_b, dim=-1, p=2)
    logits = torch.mm(z_a, z_b.t()) / temp
    labels = torch.arange(z_a.size(0), device=z_a.device, dtype=torch.long)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def barlow_twins_loss(z_a, z_b, lambda_off=5e-3):
    """Cross-view Barlow Twins dimension decorrelation loss."""
    n = z_a.size(0)
    na = (z_a - z_a.mean(dim=0)) / (z_a.std(dim=0) + 1e-8)
    nb = (z_b - z_b.mean(dim=0)) / (z_b.std(dim=0) + 1e-8)
    corr = (na.t() @ nb) / n
    on_diag = ((torch.diagonal(corr) - 1.0) ** 2).sum()
    off_diag = ((corr - torch.diag(torch.diagonal(corr))) ** 2).sum()
    return on_diag + lambda_off * off_diag


def apply_spatial_op(spa_encoder, graph, Xi):
    """Apply the linearized structural propagation operator G_s of the spatial encoder to probe Xi."""
    tgt = [t for t in graph.nt_rel if int(graph.node_idx[t].min()) == 0][0]
    one_layer = getattr(spa_encoder, 'num_layers', 2) == 1

    def hop1(ntype):
        vecs = [
            torch.spmm(graph.spa_graph[ntype][j], Xi[graph.node_idx[r.split('-')[1]]])
            for j, r in enumerate(graph.nt_rel[ntype])
        ]
        return torch.mean(torch.stack(vecs, dim=0), dim=0)

    if one_layer:
        out = hop1(tgt)
    else:
        nbr_types = []
        for r in graph.nt_rel[tgt]:
            dst = r.split('-')[-1]
            if dst not in nbr_types:
                nbr_types.append(dst)
        e1 = {t: hop1(t) for t in nbr_types}
        vecs = [
            torch.spmm(graph.spa_graph[tgt][j], e1[r.split('-')[-1]])
            for j, r in enumerate(graph.nt_rel[tgt])
        ]
        out = torch.mean(torch.stack(vecs, dim=0), dim=0)
    return out[: graph.num_target]


def operator_cosine(model, graph, adjs_spe, seed=0, epoch=0, m=64, seed_offset=0, hinge=False):
    """Label-free Hutchinson Rademacher estimator of cross-view operator overlap rho_op(G_s, H_theta)."""
    dev = graph.spa_features.device
    g = torch.Generator(device=dev).manual_seed(int(seed) * 100003 + int(epoch) * 997 + int(seed_offset))
    Xi = torch.randint(0, 2, (graph.num_nodes, m), generator=g, device=dev, dtype=torch.float32) * 2.0 - 1.0
    with torch.no_grad():
        A = apply_spatial_op(model.spa_encoder, graph, Xi)
    B = model.spe_encoder.apply_op(Xi, adjs_spe)[: graph.num_target]
    rho = (A * B).sum() / (A.norm() * B.norm() + 1e-8)
    penalty = (F.relu(rho) ** 2) if hinge else (rho ** 2)
    return rho, penalty


@torch.no_grad()
def measure_op_rho(model, graph, adjs_spe, m=256):
    """Evaluate operator overlap rho_op(G_s, H_theta) without labels."""
    rho, _ = operator_cosine(model, graph, adjs_spe, seed=0, epoch=0, m=m, seed_offset=777)
    return float(rho.item())
