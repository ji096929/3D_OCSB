"""Module 2 Core: 20-Way Symmetric Cross-Scene Mutual k-NN Region Manifold Propagation.

Builds a strictly cross-scene mutual k-NN sparse operator S over Module 1's pure-3D
regions and runs Warm-Manifold 2-round EM + 20-way symmetric manifold diffusion with
parameter-free l2-norm base aggregation and mutual-connectivity soft weighting.
"""

import torch
import torch.nn.functional as F

from ws_ss_fs3d.methods.bridging import _fit_anchored_bn_discriminator


@torch.no_grad()
def build_cross_scene_mutual_knn(
    Z: torch.Tensor,
    sc_ids: torch.Tensor,
    k: int = 20,
    gamma: float = 3.0,
    chunk: int = 2048,
):
    """Builds exact cross-scene mutual k-NN symmetrically normalized sparse operator S."""
    N = Z.shape[0]
    dev = Z.device
    Zh = F.normalize(Z.float(), dim=-1).half()
    nbr_idx = torch.empty((N, k), dtype=torch.int32, device=dev)
    nbr_sim = torch.empty((N, k), dtype=torch.float16, device=dev)
    for st in range(0, N, chunk):
        ed = min(st + chunk, N)
        sim = Zh[st:ed] @ Zh.T
        same = sc_ids[st:ed].unsqueeze(1) == sc_ids.unsqueeze(0)
        sim.masked_fill_(same, -2.0)
        tv, ti = torch.topk(sim, k=k, dim=1)
        nbr_sim[st:ed] = tv
        nbr_idx[st:ed] = ti.int()

    u = torch.arange(N, device=dev, dtype=torch.int64).unsqueeze(1).expand(N, k).reshape(-1)
    v = nbr_idx.long().reshape(-1)
    s = nbr_sim.float().reshape(-1)
    valid = s > 0.0
    u, v, s = u[valid], v[valid], s[valid]

    fwd = u * N + v
    rev = v * N + u
    fwd_s, _ = torch.sort(fwd)
    pos = torch.searchsorted(fwd_s, rev).clamp(max=max(fwd_s.numel() - 1, 0))
    is_mut = fwd_s[pos] == rev
    u_m, v_m, s_m = u[is_mut], v[is_mut], s[is_mut]

    w_m = s_m.clamp(min=0.0).pow(gamma)
    deg = torch.zeros(N, device=dev, dtype=torch.float32)
    deg.scatter_add_(0, u_m, w_m)
    inv_sq = deg.clamp(min=1e-6).rsqrt()
    val = w_m * inv_sq[u_m] * inv_sq[v_m]
    S = torch.sparse_coo_tensor(torch.stack([u_m, v_m], 0), val, (N, N), device=dev).coalesce()

    mut_cnt = torch.zeros(N, device=dev, dtype=torch.float32)
    mut_cnt.scatter_add_(0, u_m, torch.ones_like(s_m))
    return S, mut_cnt


@torch.no_grad()
def diffuse_manifold(
    S: torch.Tensor,
    Y: torch.Tensor,
    alpha: float = 0.80,
    iters: int = 20,
) -> torch.Tensor:
    """Iterative personalized PageRank / harmonic diffusion on sparse graph S."""
    F_cur = Y.clone()
    for _ in range(iters):
        F_cur = (1.0 - alpha) * Y + alpha * torch.sparse.mm(S, F_cur)
    return F_cur


def run_warm_manifold_mut20(
    Z_u: torch.Tensor,
    val_t: torch.Tensor,
    sc_u: torch.Tensor,
    base_pools: list,
    sup_mixed: list,
    k_knn: int = 20,
    gamma: float = 3.0,
    alpha_em: float = 0.75,
    alpha_final: float = 0.80,
    seed: int = 42,
):
    """Runs Warm-Manifold 2-round EM + 20-way symmetric mutual k-NN diffusion.

    Returns:
      Fn        : [N, 20] normalized diffused 20-class probabilities
      mass_gate : [N] in [0, 1] mutual-graph connectivity gate (down-weights isolated outliers)
      W_c, b_c  : final 20-class whitened cosine classifier parameters
    """
    dev = Z_u.device
    S, _ = build_cross_scene_mutual_knn(Z_u, sc_u, k=k_knn, gamma=gamma)

    torch.manual_seed(seed)
    W_c, b_c = _fit_anchored_bn_discriminator(
        base_pools, sup_mixed, None, None, 10, 10, dev, br_frac=0.0, steps=180, bias_l2=0.20,
    )
    for r_i in range(2):
        with torch.no_grad():
            lg = 12.0 * (Z_u @ W_c.T) + b_c
            if r_i == 0:
                qm = F.softmax(torch.cat([torch.logsumexp(lg[:, :10], 1, keepdim=True), lg[:, 10:]], 1), dim=1)
            else:
                F20_r = diffuse_manifold(S, F.softmax(lg, dim=1), alpha=alpha_em, iters=20)
                Fn_r = F20_r / F20_r.sum(dim=1, keepdim=True).clamp(min=1e-6)
                qm = torch.cat([Fn_r[:, :10].sum(dim=1, keepdim=True), Fn_r[:, 10:]], dim=1)
            cm = qm.argmax(1)
            bp, bw = [], []
            for c in range(1, 11):
                ii = torch.nonzero(val_t & (cm == c) & (qm[:, c] >= 0.50), as_tuple=False).squeeze(-1)
                if ii.numel() > 2048:
                    ii = ii[torch.argsort(qm[ii, c])[torch.linspace(0, ii.numel() - 1, 2048, device=dev).long()]]
                bp.append(Z_u[ii])
                bw.append(qm[ii, c])
        W_c, b_c = _fit_anchored_bn_discriminator(
            base_pools, sup_mixed, bp, bw, 10, 10, dev, br_frac=0.5, steps=120,
            w_init=W_c, b_init=b_c, bias_l2=0.20,
        )

    with torch.no_grad():
        P20 = F.softmax(12.0 * (Z_u @ W_c.T) + b_c, dim=1)
        F20 = diffuse_manifold(S, P20, alpha=alpha_final, iters=20)
        F_mass = F20.sum(dim=1, keepdim=True)
        Fn = F20 / F_mass.clamp(min=1e-6)
        mass_gate = F_mass.squeeze(1).clamp(0.0, 1.0)
    return Fn, mass_gate, W_c, b_c
