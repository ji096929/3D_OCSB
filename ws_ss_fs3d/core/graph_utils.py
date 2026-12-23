"""Core graph & feature-whitening primitives for Pure-3D GFS-PCS."""

import numpy as np
import torch
import torch.nn.functional as F


def compute_dbase_within_metric(z_db: torch.Tensor, y_db: torch.Tensor, num_base: int) -> torch.Tensor:
    """Computes Base within-class covariance whitening matrix A = (Sigma_W + lambda I)^{-1/2}.

    Uses finite-sample dimension-to-sample shrinkage lambda = clip(0.25 + 5*D / N_db, 0.25, 0.60).
    """
    z = z_db.float()
    D = z.shape[1]
    centered = []
    for b in range(num_base):
        mb = y_db == b
        if int(mb.sum().item()) > 1:
            zb = z[mb]
            centered.append(zb - zb.mean(dim=0, keepdim=True))
    if not centered:
        return torch.eye(D, device=z.device, dtype=torch.float32)
    zc = torch.cat(centered, dim=0)
    n = float(zc.shape[0])
    cov_w = (zc.T @ zc) / n
    mu_tr = torch.trace(cov_w) / float(D)
    eff_sh = float(np.clip(0.25 + (5.0 * float(D)) / max(n, 1.0), 0.25, 0.60))
    cov_reg = (1.0 - eff_sh) * cov_w + eff_sh * mu_tr * torch.eye(D, device=z.device, dtype=torch.float32)
    evals, evecs = torch.linalg.eigh(cov_reg)
    return evecs @ torch.diag(evals.clamp_min(1e-5).rsqrt()) @ evecs.T


@torch.no_grad()
def build_cross_scene_mutual_knn(
    Z: torch.Tensor,
    sc_ids: torch.Tensor,
    k: int = 10,
    gamma: float = 3.0,
    chunk: int = 2048,
):
    """Builds strictly cross-scene mutual k-NN symmetrically normalized sparse operator S."""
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
