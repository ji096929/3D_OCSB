"""Class-agnostic pure-3D superpoint boundary cutter and anti-bleed object grouping.

Trained strictly on legal 40% D_base instance annotations (zero 2D, zero novel-class labels).
Uses 3D geometric objectness cues (LCCP convexity/concavity, coplanarity step offset,
normal continuity, contact strength, height/verticality, RGB continuity) with optional
frozen Stage-1 PTv3 multi-scale feature similarity.
"""

import heapq
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def extract_sp_geom_stats(coord: np.ndarray, color: np.ndarray, normal: np.ndarray, sp_ids: np.ndarray, n_sp: int) -> dict:
    """Computes fast vectorized pure-3D geometric and color summaries per superpoint."""
    cnt = np.bincount(sp_ids, minlength=n_sp).astype(np.float32)
    denom = np.maximum(cnt, 1.0)[:, None]

    # Scene floor reference (1st percentile of Z, completely unsupervised)
    z_floor = float(np.percentile(coord[:, 2], 1.0)) if coord.shape[0] > 0 else 0.0
    c_rel = coord.astype(np.float32).copy()
    c_rel[:, 2] -= z_floor

    cen = np.zeros((n_sp, 3), dtype=np.float32)
    np.add.at(cen, sp_ids, c_rel)
    cen /= denom

    # Normalized RGB in [0, 1]
    col_f = color.astype(np.float32)
    if col_f.max() > 1.5:
        col_f = col_f / 255.0
    rgb = np.zeros((n_sp, 3), dtype=np.float32)
    np.add.at(rgb, sp_ids, col_f)
    rgb /= denom

    # Mean surface normal and normal concentration (planarity indicator in [0, 1])
    nrm_sum = np.zeros((n_sp, 3), dtype=np.float32)
    np.add.at(nrm_sum, sp_ids, normal.astype(np.float32))
    nrm_mean = nrm_sum / denom
    nrm_len = np.linalg.norm(nrm_mean, axis=1).astype(np.float32)
    nrm = nrm_mean / np.maximum(nrm_len[:, None], 1e-6)

    # Spatial std per axis (superpoint size/shape)
    sq_sum = np.zeros((n_sp, 3), dtype=np.float32)
    np.add.at(sq_sum, sp_ids, c_rel * c_rel)
    var = np.maximum(sq_sum / denom - cen * cen, 0.0)
    std = np.sqrt(var).astype(np.float32)

    return dict(cnt=cnt, cen=cen, rgb=rgb, nrm=nrm, nrm_len=nrm_len, std=std)


def build_edge_features(
    stats: dict,
    es: np.ndarray,
    ed: np.ndarray,
    enc: np.ndarray,
    ect: np.ndarray,
    zs_raw: np.ndarray = None,
    zs_wh: np.ndarray = None,
    cs_wh: np.ndarray = None,
) -> tuple:
    """Builds strictly symmetric (u, v) pure-3D edge features.

    Returns (X_geom [E, 18], X_feat [E, 4] or None).
    """
    if es.size == 0:
        return np.zeros((0, 18), dtype=np.float32), (np.zeros((0, 4), dtype=np.float32) if zs_raw is not None else None)

    cen, rgb, nrm, nrm_len, cnt, std = stats["cen"], stats["rgb"], stats["nrm"], stats["nrm_len"], stats["cnt"], stats["std"]
    delta = cen[ed] - cen[es]  # vector from u -> v
    dist = np.linalg.norm(delta, axis=1).astype(np.float32)
    d_uv = delta / np.maximum(dist[:, None], 1e-4)

    nu, nv = nrm[es], nrm[ed]
    ncos = enc.astype(np.float32)
    abs_ncos = np.abs(ncos)

    # LCCP 3D convexity / concavity cues (strictly symmetric under u <-> v swap!)
    # Under u <-> v: d_uv -> -d_uv, (nv - nu) -> -(nv - nu), so dot product is INVARIANT!
    a1 = (nv * d_uv).sum(axis=1)
    a2 = -(nu * d_uv).sum(axis=1)
    conv_sym = a1 + a2  # >0 convex exterior corner (same object), <0 concave seam (two touching objects)
    conv_min = np.minimum(a1, a2)
    conv_max = np.maximum(a1, a2)

    # Coplanarity step-height offset (detects parallel surfaces at different planes, e.g. table over chair)
    off1 = np.abs((delta * nu).sum(axis=1))
    off2 = np.abs((delta * nv).sum(axis=1))
    plane_mean = 0.5 * (off1 + off2)
    plane_max = np.maximum(off1, off2)

    # Spatial proximity, height & verticality
    dz = np.abs(delta[:, 2])
    dxy = np.sqrt(delta[:, 0] ** 2 + delta[:, 1] ** 2)
    z_min = np.minimum(cen[es, 2], cen[ed, 2])
    nz_u, nz_v = np.abs(nu[:, 2]), np.abs(nv[:, 2])
    nz_prod = nz_u * nz_v
    nz_diff = np.abs(nz_u - nz_v)

    # Contact & patch scale
    cu, cv = cnt[es], cnt[ed]
    c_min = np.minimum(cu, cv)
    c_max = np.maximum(cu, cv)
    log_ct = np.log1p(np.maximum(ect.astype(np.float32), 0.0))
    ct_ratio = ect.astype(np.float32) / (np.sqrt(np.maximum(c_min, 1.0)) + 1.0)
    size_ratio = c_min / np.maximum(c_max, 1.0)
    plan_min = np.minimum(nrm_len[es], nrm_len[ed])
    plan_diff = np.abs(nrm_len[es] - nrm_len[ed])

    # Color continuity (Point cloud RGB)
    rgb_diff = np.abs(rgb[es] - rgb[ed])
    rgb_l2 = np.linalg.norm(rgb_diff, axis=1)

    # Relative size overlap (sum of radii vs centroid distance)
    rad_u = np.linalg.norm(std[es], axis=1)
    rad_v = np.linalg.norm(std[ed], axis=1)
    dist_norm = dist / np.maximum(rad_u + rad_v, 0.05)

    X_geom = np.column_stack([
        ncos, abs_ncos, conv_sym, conv_min, conv_max,
        plane_mean, plane_max, dist, dz, dxy,
        z_min, nz_prod, nz_diff, log_ct, ct_ratio,
        size_ratio, plan_min, rgb_l2,
    ]).astype(np.float32)
    X_geom = np.nan_to_num(X_geom, nan=0.0, posinf=5.0, neginf=-5.0)
    # Replace plan_diff/dist_norm? Keep clean 18 dims; append plan_diff + dist_norm -> 20 dims
    X_geom = np.column_stack([X_geom, plan_diff, np.clip(dist_norm, 0.0, 10.0)]).astype(np.float32)

    X_feat = None
    if zs_raw is not None:
        z0 = zs_raw[:, :64]
        z0 = z0 / np.maximum(np.linalg.norm(z0, axis=1, keepdims=True), 1e-6)
        z2 = zs_raw[:, 64:]
        z2 = z2 / np.maximum(np.linalg.norm(z2, axis=1, keepdims=True), 1e-6)
        sim0 = (z0[es] * z0[ed]).sum(axis=1)
        sim2 = (z2[es] * z2[ed]).sum(axis=1)
        simw = (zs_wh[es] * zs_wh[ed]).sum(axis=1) if zs_wh is not None else (zs_raw[es] * zs_raw[ed]).sum(axis=1)
        simc = (cs_wh[es] * cs_wh[ed]).sum(axis=1) if cs_wh is not None else simw
        X_feat = np.column_stack([sim0, sim2, simw, simc]).astype(np.float32)
        X_feat = np.nan_to_num(X_feat, nan=0.0, posinf=1.0, neginf=-1.0)

    return X_geom, X_feat


class BoundaryCutterMLP(nn.Module):
    """Lightweight 2-layer MLP predicting P(same_object | pure-3D edge cues)."""

    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )
        self.register_buffer("mu", torch.zeros(in_dim))
        self.register_buffer("sd", torch.ones(in_dim))

    def set_norm(self, X: torch.Tensor):
        self.mu.copy_(X.mean(dim=0))
        self.sd.copy_(X.std(dim=0).clamp_min(1e-4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = ((x - self.mu) / self.sd).clamp(-6.0, 6.0)
        return self.net(xn).squeeze(-1)


def train_boundary_cutter(
    X_np: np.ndarray,
    y_np: np.ndarray,
    device: torch.device,
    steps: int = 350,
    batch_size: int = 4096,
    seed: int = 42,
) -> BoundaryCutterMLP:
    """Trains a class-balanced boundary cutter strictly on legal D_base instance edges."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    pos_i = np.nonzero(y_np == 1)[0]
    neg_i = np.nonzero(y_np == 0)[0]
    X_t = torch.from_numpy(X_np).float().to(device)
    model = BoundaryCutterMLP(X_np.shape[1], hidden=64).to(device)
    # Fit norm on balanced sample
    rng = np.random.default_rng(seed)
    n_ref = min(pos_i.size, neg_i.size, 30000)
    ref_i = np.concatenate([rng.choice(pos_i, n_ref, replace=False), rng.choice(neg_i, n_ref, replace=False)])
    model.set_norm(X_t[torch.from_numpy(ref_i).to(device)])

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    pos_t = torch.from_numpy(pos_i).to(device)
    neg_t = torch.from_numpy(neg_i).to(device)
    half = batch_size // 2
    model.train()
    for st in range(steps):
        ip = pos_t[torch.randint(0, pos_t.numel(), (half,), device=device)]
        in_ = neg_t[torch.randint(0, neg_t.numel(), (half,), device=device)]
        xb = torch.cat([X_t[ip], X_t[in_]], dim=0)
        yb = torch.cat([torch.ones(half, device=device), torch.zeros(half, device=device)], dim=0)
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(xb), yb)
        loss.backward()
        opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict_edge_probs(model: BoundaryCutterMLP, X_np: np.ndarray, device: torch.device) -> np.ndarray:
    if X_np.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    xb = torch.from_numpy(X_np).float().to(device)
    return torch.sigmoid(model(xb)).cpu().numpy().astype(np.float32)


def group_superpoints_avg_linkage(
    n_sp: int,
    es: np.ndarray,
    ed: np.ndarray,
    p_same: np.ndarray,
    ect: np.ndarray = None,
    tau_merge: float = 0.55,
    veto_min_p: float = 0.0,
    zs_wh: np.ndarray = None,
    cnt_sp: np.ndarray = None,
    min_feat_cos: float = -1.0,
) -> np.ndarray:
    """Anti-bleed hierarchical average-linkage superpoint grouping.

    Unlike single-linkage union-find (where one noisy edge welds two whole objects),
    two regions (A, B) merge ONLY using the contact-weighted average P(same_object)
    across ALL shared physical edges between A and B, with optional min-edge cut veto
    and region-level feature cosine guard.
    """
    if es.size == 0 or n_sp <= 1:
        return np.arange(n_sp, dtype=np.int32)

    parent = list(range(n_sp))
    size = [1] * n_sp

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # Region-level feature sum for optional cosine guard
    use_fguard = (zs_wh is not None) and (min_feat_cos > -0.99)
    if use_fguard:
        w0 = cnt_sp.astype(np.float32) if cnt_sp is not None else np.ones(n_sp, dtype=np.float32)
        reg_z = (zs_wh * w0[:, None]).astype(np.float32).copy()

    # Build adjacency maps: adj[u][v] = [weighted_p_sum, weight_sum, min_p]
    adj = [dict() for _ in range(n_sp)]
    w_e = np.log1p(np.maximum(ect.astype(np.float32), 1.0)) if ect is not None else np.ones(es.size, dtype=np.float32)
    for u, v, p, w in zip(es.tolist(), ed.tolist(), p_same.tolist(), w_e.tolist()):
        if u == v or u < 0 or v < 0 or u >= n_sp or v >= n_sp:
            continue
        if v in adj[u]:
            entry = adj[u][v]
            entry[0] += p * w
            entry[1] += w
            if p < entry[2]:
                entry[2] = p
        else:
            adj[u][v] = [p * w, w, p]
        if u in adj[v]:
            entry = adj[v][u]
            entry[0] += p * w
            entry[1] += w
            if p < entry[2]:
                entry[2] = p
        else:
            adj[v][u] = [p * w, w, p]

    # Max-heap via negative average probability
    heap = []
    for u in range(n_sp):
        for v, (ps, ws, mp) in adj[u].items():
            if u < v:
                avg_p = ps / max(ws, 1e-6)
                if avg_p >= tau_merge and mp >= veto_min_p:
                    heapq.heappush(heap, (-avg_p, u, v))

    while heap:
        neg_p, u0, v0 = heapq.heappop(heap)
        u, v = find(u0), find(v0)
        if u == v or v not in adj[u]:
            continue
        ps, ws, mp = adj[u][v]
        avg_p = ps / max(ws, 1e-6)
        if avg_p < tau_merge or mp < veto_min_p:
            continue
        if abs(-neg_p - avg_p) > 1e-4:
            # Stale heap entry; push fresh value if still eligible
            heapq.heappush(heap, (-avg_p, min(u, v), max(u, v)))
            continue
        if use_fguard:
            zu, zv = reg_z[u], reg_z[v]
            cos_uv = float(np.dot(zu, zv) / max(np.linalg.norm(zu) * np.linalg.norm(zv), 1e-6))
            if cos_uv < min_feat_cos:
                continue

        # Merge smaller adjacency dict into larger one
        if len(adj[u]) < len(adj[v]):
            u, v = v, u
        parent[v] = u
        size[u] += size[v]
        if use_fguard:
            reg_z[u] += reg_z[v]

        # Remove edge (u, v)
        del adj[u][v]
        del adj[v][u]

        # Rewire all neighbors k of v to u
        for k, (k_ps, k_ws, k_mp) in list(adj[v].items()):
            del adj[k][v]
            if k in adj[u]:
                e_uk = adj[u][k]
                e_uk[0] += k_ps
                e_uk[1] += k_ws
                if k_mp < e_uk[2]:
                    e_uk[2] = k_mp
                adj[k][u] = e_uk
            else:
                e_uk = [k_ps, k_ws, k_mp]
                adj[u][k] = e_uk
                adj[k][u] = e_uk
            new_avg = e_uk[0] / max(e_uk[1], 1e-6)
            if new_avg >= tau_merge and e_uk[2] >= veto_min_p:
                heapq.heappush(heap, (-new_avg, min(u, k), max(u, k)))
        adj[v].clear()

    roots = np.array([find(i) for i in range(n_sp)], dtype=np.int32)
    _, inv = np.unique(roots, return_inverse=True)
    return inv.astype(np.int32)
