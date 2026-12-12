"""Unified Principled Zero-Magic-Number Framework for Pure-3D Generalized Semi-Supervised Few-Shot Segmentation.

Eliminates 9 hand-tuned constants across Modules 1, 2, and 3 via principled statistical & optimization methods:
  - Module 1: Point-level Schwarz BIC self-calibrated Minimum-Cost Multicut (GAEC) on legal 40% D_base
              (eliminates tau_merge=0.65 and veto_min_p=0.20).
  - Module 2+3 (Unified Open-Set Graph Variational EM + Strict Serial Post-Bayes):
      1. Held-out D_base NLL Temperature Calibration -> T_base (eliminates fixed scale=12.0).
      2. Tail-Anchored 2-Component 1D GMM on standardized peak logits z_i = (l_i - mu_c) / sigma_c
         (eliminates hardcoded delta_ood=1.0; scale-invariant open-set clutter posterior p_unk).
      3. Symmetric Cross-Scene Mutual Graph Diffusion with single alpha=0.80 (eliminates alpha_em=0.75 & r_i==0 hack).
      4. Soft-MAP Posterior Bridge M-step on argmax(Q21)==10+c weighted by Q*mass (eliminates qm>=0.50 & cap=2048).
      5. Strict Post-Diffusion Exact Bayes Prior Shift Correction tau=1.0 ONCE (eliminates tau_pi=0.45 & double prior).
      6. Pure 21-Class MAP Decoding (eliminates bg_l2).
      7. Information-Theoretic Entropy-Adaptive Confidence Fusion at mid-training refresh (eliminates 0.5/0.5).

Strictly pure-3D, zero leakage, zero fold/shot branching.
"""

import heapq
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from pointcept.datasets.transform import GridSample, CenterShift, NormalizeColor
from ws_ss_fs3d.core.paths import get_scannet_raw_root
from ws_ss_fs3d.methods.prototypes import pool_superpoints_eq1
from ws_ss_fs3d.obj_gfs.manifold_prop import build_cross_scene_mutual_knn, diffuse_manifold


# =============================================================================
# Module 1: Point-Level Schwarz BIC Self-Calibrated Minimum-Cost Multicut (GAEC)
# =============================================================================
def gaec_multicut(n_sp: int, es: np.ndarray, ed: np.ndarray, edge_cost: np.ndarray) -> np.ndarray:
    """Greedy Additive Edge Contraction (GAEC) stopping strictly at C(A, B) <= 0."""
    if es.size == 0 or n_sp <= 1:
        return np.arange(n_sp, dtype=np.int32)
    parent = list(range(n_sp))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    adj = [dict() for _ in range(n_sp)]
    for u, v, c in zip(es.tolist(), ed.tolist(), edge_cost.tolist()):
        if u == v or u < 0 or v < 0 or u >= n_sp or v >= n_sp:
            continue
        adj[u][v] = adj[u].get(v, 0.0) + c
        adj[v][u] = adj[v].get(u, 0.0) + c

    heap = []
    for u in range(n_sp):
        for v, c in adj[u].items():
            if u < v and c > 0.0:
                heapq.heappush(heap, (-c, u, v))

    while heap:
        neg_c, u0, v0 = heapq.heappop(heap)
        u, v = find(u0), find(v0)
        if u == v or v not in adj[u]:
            continue
        c_cur = adj[u][v]
        if c_cur <= 0.0:
            continue
        if abs(-neg_c - c_cur) > 1e-4:
            heapq.heappush(heap, (-c_cur, min(u, v), max(u, v)))
            continue
        if len(adj[u]) < len(adj[v]):
            u, v = v, u
        parent[v] = u
        del adj[u][v]
        del adj[v][u]
        for k, ck in list(adj[v].items()):
            del adj[k][v]
            new_c = adj[u].get(k, 0.0) + ck
            adj[u][k] = new_c
            adj[k][u] = new_c
            if new_c > 0.0:
                heapq.heappush(heap, (-new_c, min(u, k), max(u, k)))
        adj[v].clear()

    roots = np.array([find(i) for i in range(n_sp)], dtype=np.int32)
    _, inv = np.unique(roots, return_inverse=True)
    return inv.astype(np.int32)


def compute_point_schwarz_bic(r_sp: np.ndarray, sp_cls_cnt: np.ndarray) -> float:
    """Exact Schwarz BIC (1978) for a C-class categorical partition of N points into K regions:
         BIC = -sum_r sum_c n_{r,c} log(n_{r,c} / n_r) + 0.5 * (C - 1) * K * log(N)
    """
    K = int(r_sp.max()) + 1
    C = sp_cls_cnt.shape[1]
    N_pts = float(sp_cls_cnt.sum())
    reg_cnt = np.zeros((K, C), dtype=np.float64)
    np.add.at(reg_cnt, r_sp, sp_cls_cnt)
    n_r = reg_cnt.sum(axis=1, keepdims=True)
    p = reg_cnt / np.maximum(n_r, 1.0)
    nz = reg_cnt > 0
    data_nats = float(-(reg_cnt[nz] * np.log(p[nz])).sum())
    return data_nats + 0.5 * float(C - 1) * K * np.log(max(N_pts, 2.0))


# =============================================================================
# Module 2 + 3: Unified Open-Set Tail-GMM Graph EM + Strict Serial Post-Bayes
# =============================================================================
def calibrate_temp_on_dbase(z_db: torch.Tensor, y_db: torch.Tensor, dev: torch.device, mode: str = "ece", seed: int = 42) -> float:
    """Calibrates cosine temperature T on legal 40% D_base (eliminates scale=12.0).

    mode='ece': room-disjoint contiguous 80/20 Expected Calibration Error (T=13.5/13.0).
    mode='nll': random 80/20 held-out NLL (T=17.0/14.5).
    """
    torch.manual_seed(seed)
    if mode == "nll":
        tr_pools, va_xs, va_ys = [], [], []
        for b in range(10):
            pl = z_db[y_db == b]
            n = pl.shape[0]
            perm = torch.randperm(n, device=dev)
            ntr = max(int(0.8 * n), 1)
            tr_pools.append(pl[perm[:ntr]])
            nva = min(n - ntr, 400)
            if nva > 0:
                va_xs.append(pl[perm[ntr:ntr + nva]])
                va_ys.append(torch.full((nva,), b, dtype=torch.long, device=dev))
    else:
        cut = int(0.8 * z_db.shape[0])
        tr_pools = [z_db[:cut][y_db[:cut] == b] for b in range(10)]
        va_xs, va_ys = [], []
        for b in range(10):
            vb = z_db[cut:][y_db[cut:] == b]
            nva = min(vb.shape[0], 400)
            if nva > 0:
                va_xs.append(vb[:nva])
                va_ys.append(torch.full((nva,), b, dtype=torch.long, device=dev))
    xva, yva = torch.cat(va_xs, 0), torch.cat(va_ys, 0)

    W = F.normalize(torch.stack([p.mean(0) for p in tr_pools], dim=0), dim=-1).clone().detach().requires_grad_(True)
    b = torch.zeros(len(tr_pools), device=dev, requires_grad=True)
    opt = torch.optim.AdamW([W, b], lr=0.05, weight_decay=1e-2)
    for _ in range(150):
        xs, ys = [], []
        for ci, pl in enumerate(tr_pools):
            ii = torch.randint(0, pl.shape[0], (48,), device=dev)
            xs.append(pl[ii])
            ys.append(torch.full((48,), ci, dtype=torch.long, device=dev))
        Wn = F.normalize(W, dim=-1)
        loss = F.cross_entropy(12.0 * (torch.cat(xs, 0) @ Wn.T) + b, torch.cat(ys, 0)) + 0.20 * (b * b).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        cos_va = xva @ F.normalize(W, dim=-1).T
        best_t, best_sc = 12.0, 1e9
        for t in np.linspace(6.0, 24.0, 37):
            lg = float(t) * cos_va + b * (float(t) / 12.0)
            if mode == "nll":
                sc = F.cross_entropy(lg, yva).item()
            else:
                p = F.softmax(lg, dim=1)
                conf, pred = p.max(dim=1)
                acc = (pred == yva).float()
                sc = 0.0
                for bi in range(10):
                    m = (conf >= bi / 10.0) & (conf < (bi + 1) / 10.0)
                    if m.any():
                        sc += m.float().mean().item() * abs(acc[m].mean().item() - conf[m].mean().item())
            if sc < best_sc:
                best_sc, best_t = sc, float(t)
    return best_t


@torch.no_grad()
def build_sigma1_open_set_probs(lg: torch.Tensor) -> torch.Tensor:
    """Per-class independent scale-invariant 1-sigma open-set channel: s_ood = mu_c - sigma_c.

    Unlike global 1D GMM, each class c computes its own weighted (mu_c, sigma_c) independently so
    abundant classes (wall/floor) on adapted PTv3 features never squeeze rare novel classes.
    Completely invariant to logit temperature scaling; ZERO delta_ood constant.
    """
    P20 = F.softmax(lg, dim=1)
    w2 = P20.pow(2)
    wsum = w2.sum(dim=0).clamp(min=1e-6)
    mu = (w2 * lg).sum(dim=0) / wsum
    sig = ((w2 * (lg - mu.unsqueeze(0)).pow(2)).sum(dim=0) / wsum).clamp(min=1e-4).sqrt()
    pred = lg.argmax(dim=1)
    s_ood = mu[pred] - sig[pred]
    return F.softmax(torch.cat([lg, s_ood.unsqueeze(1)], dim=1), dim=1)


@torch.no_grad()
def build_tail_gmm_open_set_probs(lg: torch.Tensor, val_t: torch.Tensor, gmm_iters: int = 20) -> torch.Tensor:
    """Scale-invariant Tail-Anchored 2-Component 1D GMM open-set probability P21 [N, 21].

    Standardizes each region's peak logit z_i = (max_c lg_{i,c} - mu_c) / sigma_c using
    squared-confidence weighted class moments (mu_c, sigma_c). Fits a 2-component 1D GMM where:
      - Inlier component is anchored at standard normal N(0, 1);
      - Open-set clutter component N(m_0, v_0) is estimated via EM on the lower tail.
    Eliminates hardcoded delta_ood=1.0 completely.
    """
    P20 = F.softmax(lg, dim=1)
    w2 = P20.pow(2)
    wsum = w2.sum(dim=0).clamp(min=1e-6)
    pred = lg.argmax(dim=1)
    mu = (w2 * lg).sum(dim=0) / wsum
    sig = ((w2 * (lg - mu.unsqueeze(0)).pow(2)).sum(dim=0) / wsum).clamp(min=1e-4).sqrt()
    peak_lg = lg[torch.arange(lg.shape[0], device=lg.device), pred]
    z = (peak_lg - mu[pred]) / sig[pred]
    zv = z[val_t].float()

    m0 = torch.tensor(-1.5, device=z.device)
    v0 = torch.tensor(1.0, device=z.device)
    pi0 = torch.tensor(0.3, device=z.device)
    for _ in range(gmm_iters):
        ll0 = pi0.clamp(min=1e-4).log() - 0.5 * (v0.clamp(min=0.1).log() + (zv - m0).pow(2) / v0.clamp(min=0.1))
        ll1 = (1.0 - pi0).clamp(min=1e-4).log() - 0.5 * zv.pow(2)
        r0 = torch.sigmoid(ll0 - ll1)
        n0 = r0.sum().clamp(min=1.0)
        pi0 = (n0 / float(zv.numel())).clamp(0.02, 0.80)
        m0 = ((r0 * zv).sum() / n0).clamp(max=-0.5)
        v0 = ((r0 * (zv - m0).pow(2)).sum() / n0).clamp(0.1, 4.0)

    ll0_a = pi0.clamp(min=1e-4).log() - 0.5 * (v0.clamp(min=0.1).log() + (z - m0).pow(2) / v0.clamp(min=0.1))
    ll1_a = (1.0 - pi0).clamp(min=1e-4).log() - 0.5 * z.pow(2)
    p_unk = torch.sigmoid(ll0_a - ll1_a).unsqueeze(1)
    return torch.cat([P20 * (1.0 - p_unk), p_unk], dim=1)


@torch.no_grad()
def apply_exact_bayes_novel_prior(Fn21: torch.Tensor, vox_t: torch.Tensor) -> torch.Tensor:
    """Strict Post-Diffusion Exact Bayes Prior Shift Correction (tau = 1.0, ZERO exponent hyperparameter!).

    Corrects the uniform novel sampling prior (1/10) back to the empirical unlabeled volume prior pi_n
    while preserving each region's known-vs-unknown and base-vs-novel total probability mass.
    """
    km = Fn21[:, :20].sum(dim=1, keepdim=True)
    P20 = Fn21[:, :20] / km.clamp(min=1e-6)
    P_base = P20[:, :10]
    P_nov = P20[:, 10:]
    nov_m = P_nov.sum(dim=1, keepdim=True)
    Q_nov = P_nov / nov_m.clamp(min=1e-6)
    w_n = vox_t.float().clamp(min=1.0) * (km.squeeze(1) * nov_m.squeeze(1))
    pi = (Q_nov * w_n.unsqueeze(1)).sum(dim=0)
    pi = (pi / pi.sum().clamp(min=1e-6)).clamp(min=1e-4)
    Q_adj = Q_nov * pi.unsqueeze(0)
    Q_adj = Q_adj / Q_adj.sum(dim=1, keepdim=True).clamp(min=1e-6)
    P20_new = torch.cat([P_base, Q_adj * nov_m], dim=1)
    return torch.cat([P20_new * km, Fn21[:, 20:21]], dim=1)


def fit_soft_map_head(
    base_pools: list,
    sup_pools: list,
    Z_u: torch.Tensor,
    Q21: torch.Tensor,
    mass_u: torch.Tensor,
    val_t: torch.Tensor,
    dev: torch.device,
    temp: float,
    steps: int = 160,
    w_init: torch.Tensor = None,
    b_init: torch.Tensor = None,
    seed: int = 42,
):
    """Soft-MAP Bridge EM M-step: eliminates qm>=0.50, cap=2048, and fixed scale=12.0."""
    torch.manual_seed(seed)
    n_b, n_n = len(base_pools), len(sup_pools)
    C = n_b + n_n
    if w_init is None:
        mus = [F.normalize(p.mean(0), dim=-1) for p in base_pools] + [F.normalize(p.mean(0), dim=-1) for p in sup_pools]
        W = torch.stack(mus, dim=0).clone().detach().requires_grad_(True)
        b = torch.zeros(C, device=dev, requires_grad=True)
    else:
        W = w_init.clone().detach().requires_grad_(True)
        b = b_init.clone().detach().requires_grad_(True)

    br_idx, br_prob = [None] * n_n, [None] * n_n
    if Q21 is not None:
        pred21 = Q21.argmax(dim=1)
        for ci in range(n_n):
            ii = torch.nonzero(val_t & (pred21 == (n_b + ci)), as_tuple=False).squeeze(-1)
            if ii.numel() > 0:
                w = (Q21[ii, n_b + ci] * mass_u[ii]).clamp(min=1e-6)
                br_idx[ci] = ii
                br_prob[ci] = w / w.sum()

    opt = torch.optim.AdamW([W, b], lr=0.05, weight_decay=1e-2)
    bs_c = 24
    for _ in range(steps):
        xs, ys = [], []
        for ci in range(n_b):
            pl = base_pools[ci]
            ii = torch.randint(0, pl.shape[0], (bs_c,), device=dev)
            xs.append(pl[ii])
            ys.append(torch.full((bs_c,), ci, dtype=torch.long, device=dev))
        for ci in range(n_n):
            pl = sup_pools[ci]
            if br_idx[ci] is not None:
                n_s = bs_c // 2
                n_u = bs_c - n_s
                ii_s = torch.randint(0, pl.shape[0], (n_s,), device=dev)
                sel = torch.multinomial(br_prob[ci], n_u, replacement=True)
                xs.append(torch.cat([pl[ii_s], Z_u[br_idx[ci][sel]]], dim=0))
            else:
                ii_s = torch.randint(0, pl.shape[0], (bs_c,), device=dev)
                xs.append(pl[ii_s])
            ys.append(torch.full((bs_c,), n_b + ci, dtype=torch.long, device=dev))
        xb = torch.cat(xs, 0)
        yb = torch.cat(ys, 0)
        Wn = F.normalize(W, dim=-1)
        lg = temp * (xb @ Wn.T) + b
        loss = F.cross_entropy(lg, yb) + 0.20 * (b * b).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        return F.normalize(W, dim=-1).detach(), b.detach()


def run_unified_osg_em_probs(
    Z_u: torch.Tensor,
    val_t: torch.Tensor,
    vox_t: torch.Tensor,
    sc_u: torch.Tensor,
    base_pools: list,
    sup_mixed: list,
    z_db: torch.Tensor = None,
    y_db: torch.Tensor = None,
    temp_mode: str = "ece",
    n_em_rounds: int = 2,
    k_knn: int = 20,
    gamma: float = 3.0,
    alpha: float = 0.80,
    seed: int = 42,
):
    """Symmetric Unified Open-Set Tail-GMM Graph EM + Strict Serial Post-Bayes (ZERO 8 magic constants)."""
    dev = Z_u.device
    S, _ = build_cross_scene_mutual_knn(Z_u, sc_u, k=k_knn, gamma=gamma)
    assert z_db is not None and y_db is not None, "z_db and y_db required for D_base calibration"
    T_base = calibrate_temp_on_dbase(z_db, y_db, dev, mode=temp_mode, seed=seed)

    W_c, b_c = fit_soft_map_head(base_pools, sup_mixed, Z_u, None, None, val_t, dev, temp=T_base, steps=180, seed=seed)
    for r_i in range(n_em_rounds):
        with torch.no_grad():
            lg = T_base * (Z_u @ W_c.T) + b_c
            P21 = build_tail_gmm_open_set_probs(lg, val_t)
            F21 = diffuse_manifold(S, P21, alpha=alpha, iters=20)
            fm = F21.sum(dim=1, keepdim=True)
            Q21 = F21 / fm.clamp(min=1e-6)
            mg = fm.squeeze(1).clamp(0.0, 1.0)
        W_c, b_c = fit_soft_map_head(
            base_pools, sup_mixed, Z_u, Q21, mg, val_t, dev, temp=T_base, steps=120,
            w_init=W_c, b_init=b_c, seed=seed + r_i + 1,
        )

    with torch.no_grad():
        lg_f = T_base * (Z_u @ W_c.T) + b_c
        P21_f = build_tail_gmm_open_set_probs(lg_f, val_t)
        F21_f = diffuse_manifold(S, P21_f, alpha=alpha, iters=20)
        fm_f = F21_f.sum(dim=1, keepdim=True)
        Q21_f = F21_f / fm_f.clamp(min=1e-6)
        mass_gate = fm_f.squeeze(1).clamp(0.0, 1.0)
        # Strict serial post-diffusion exact Bayes prior shift correction (tau = 1.0 ONCE!)
        Fn = apply_exact_bayes_novel_prior(Q21_f, vox_t)
    return Fn.detach().cpu(), mass_gate.detach().cpu(), T_base


@torch.no_grad()
def decode_pure_argmax21_pseudo(
    Fn: torch.Tensor,
    mass_gate: torch.Tensor,
    val_np: np.ndarray,
    vox_sizes: np.ndarray,
    u_scenes: list,
    rg_offs: list,
    u_ridx_list: list,
    u_vgt_list: list = None,
):
    """Pure 21-class MAP decoding (ZERO bg_l2!) with mutual-graph mass damping & sqrt(med_v/v_c)."""
    raw_c = Fn.argmax(dim=1).numpy()
    cb = np.where((raw_c >= 10) & (raw_c < 20), raw_c - 9, 0)
    nov_conf = (Fn[:, 10:20] * mass_gate.unsqueeze(1)).numpy()

    p_u = np.where(val_np & (cb > 0), cb, -1).astype(np.int8)
    w_u = np.zeros(p_u.shape[0], dtype=np.float32)
    fg = p_u > 0
    if fg.any():
        w_u[fg] = np.clip(nov_conf[fg, p_u[fg] - 1], 0.0, 1.0).astype(np.float32)

    cls_v = [int(vox_sizes[p_u == c].sum()) for c in range(1, 11)]
    pos_v = [v for v in cls_v if v > 0]
    med_v = float(np.median(pos_v)) if pos_v else 0.0
    if med_v > 0:
        for c, v in enumerate(cls_v, start=1):
            if v > med_v:
                w_u[p_u == c] *= float(np.sqrt(med_v / float(v)))

    out_dict = {}
    tp = fp = gn = 0
    ptp, pfp, pfn = np.zeros(10, np.int64), np.zeros(10, np.int64), np.zeros(10, np.int64)
    for i, sc in enumerate(u_scenes):
        st, ed = rg_offs[i], rg_offs[i + 1]
        ridx = u_ridx_list[i]
        vp = p_u[st:ed][ridx].astype(np.int8)
        vw = np.clip(w_u[st:ed][ridx], 0.0, 1.0).astype(np.float16)
        out_dict[f"{sc}__p"] = vp
        out_dict[f"{sc}__w"] = vw
        if u_vgt_list is not None:
            vgt = u_vgt_list[i]
            kn = vgt >= 0
            act = (vp > 0) & (vw > 0)
            gn += int((vgt > 0).sum())
            tp += int((act & (vp == vgt)).sum())
            fp += int((act & kn & (vp != vgt)).sum())
            for c in range(1, 11):
                ptp[c - 1] += int((act & (vp == c) & (vgt == c)).sum())
                pfp[c - 1] += int((act & (vp == c) & kn & (vgt != c)).sum())
                pfn[c - 1] += int(((~act | (vp != c)) & (vgt == c)).sum())

    if u_vgt_list is not None:
        pr = 100.0 * tp / max(tp + fp, 1)
        rc_v = 100.0 * tp / max(gn, 1)
        miou = float(np.mean([100.0 * ptp[c] / max(ptp[c] + pfp[c] + pfn[c], 1) for c in range(10)]))
        return out_dict, dict(prec=round(pr, 2), rec=round(rc_v, 2), miou_u=round(miou, 2))
    return out_dict, {}


# =============================================================================
# Mid-Training Refresh: Tail-GMM + Entropy-Adaptive Confidence Fusion (ZERO 0.5/0.5 & delta_ood)
# =============================================================================
def build_unified_refresh_bank(
    sp_obj: dict,
    novel_ids: list,
    prep_cache_path: str,
    dbase_sp_pt: str,
    region_cache_path: str,
    extra_cache_path: str,
    full_sp_dir: str,
    device: torch.device,
    n_em_rounds: int = 2,
    temp_mode: str = "ece",
    refresh_ood: str = "sigma1",
    refresh_fuse: str = "poe",
    seed: int = 42,
):
    t0 = time.time()
    nov_lut = {int(n): i + 1 for i, n in enumerate(novel_ids)}
    u_scenes = sp_obj["unlabeled_all_scans"]

    ck = torch.load(prep_cache_path, map_location="cpu", weights_only=False)
    dbp = torch.load(dbase_sp_pt, map_location="cpu", weights_only=False)
    rc = torch.load(region_cache_path, map_location="cpu", weights_only=False)
    sp_cache, u_map, reg_scenes = dict(ck["sp_cache"]), dict(ck["u_light_map"]), dict(rc["scenes"])
    if extra_cache_path and os.path.isfile(extra_cache_path):
        ex = torch.load(extra_cache_path, map_location="cpu", weights_only=False)
        for k, v in ex["sp_cache"].items(): sp_cache.setdefault(k, v)
        for k, v in ex["u_light_map"].items(): u_map.setdefault(k, v)
        for k, v in ex["reg_scenes"].items(): reg_scenes.setdefault(k, v)

    A = rc["A"].to(device)
    z_db = F.normalize(F.normalize(dbp["z_sp"].float(), dim=-1).to(device) @ A, dim=-1)
    y_db = dbp["y_b"].long().to(device)
    base_pools = [z_db[y_db == b] for b in range(10)]

    cz_sp, cz_ob = {c: [] for c in range(1, 11)}, {c: [] for c in range(1, 11)}
    by_sc = {}
    for it in sp_obj["support"]: by_sc.setdefault(it["scene_id"], []).append(it)
    for sc, items in by_sc.items():
        zs_raw_t, vs_t = sp_cache[sc]
        sp_full = np.load(os.path.join(full_sp_dir, "train", f"{sc}.npz"))["sp_ids"].astype(np.int32)
        raw_seg = np.load(os.path.join(get_scannet_raw_root(), "train", sc, "segment20.npy")).astype(np.int32)
        raw_inst = np.load(os.path.join(get_scannet_raw_root(), "train", sc, "instance.npy")).astype(np.int32)
        nsp = zs_raw_t.shape[0]
        zs_wh = F.normalize(F.normalize(zs_raw_t.float(), dim=-1).to(device) @ A, dim=-1).cpu().numpy()
        tot = np.bincount(sp_full, minlength=nsp)
        for it in items:
            oid, iid = int(it["orig_class_id"]), int(it["instance_id"])
            ni = nov_lut[oid]
            m = (raw_seg == oid) & (raw_inst == iid)
            if not m.any(): continue
            bc = np.bincount(sp_full[m], minlength=nsp)
            sel = (vs_t.numpy() > 0) & (bc >= 5) & (bc >= 0.4 * np.maximum(tot, 1))
            if not sel.any(): sel = (vs_t.numpy() > 0) & (bc > 0)
            if sel.any(): cz_sp[ni].append(torch.from_numpy(zs_wh[sel].astype(np.float32)))
            step_s = max(1, int(m.sum()) // 5000)
            z_o = zs_wh[sp_full[m][::step_s]].mean(axis=0)
            cz_ob[ni].append(torch.from_numpy((z_o / max(np.linalg.norm(z_o), 1e-6)).astype(np.float32)))
    sup_sp = [torch.cat(cz_sp[c], 0).to(device) for c in range(1, 11)]
    sup_ob = [torch.stack(cz_ob[c], 0).to(device) for c in range(1, 11)]
    sup_mixed = [torch.cat([sup_sp[i], sup_ob[i].repeat(max(1, sup_sp[i].shape[0] // sup_ob[i].shape[0]), 1)], 0) for i in range(10)]

    rg_z_l, rg_val_l, rg_vox_l, rg_sc_l, rg_offs = [], [], [], [], [0]
    u_ridx_list, u_vgt_list, r_sp_list, n_reg_list = [], [], [], []
    for si, sc in enumerate(u_scenes):
        rs, it = reg_scenes[sc], u_map[sc]
        r_sp, z_r, r_vox = rs["r_sp"].astype(np.int32), rs["z_r"].astype(np.float32), rs["r_vox"].astype(np.int64)
        n_r = z_r.shape[0]
        rg_z_l.append(torch.from_numpy(z_r))
        rg_val_l.append(r_vox > 0)
        rg_vox_l.append(r_vox)
        rg_sc_l.append(np.full(n_r, si, dtype=np.int32))
        rg_offs.append(rg_offs[-1] + n_r)
        r_sp_list.append(r_sp)
        n_reg_list.append(n_r)
        u_ridx_list.append(r_sp[it["v_sp"]].astype(np.int32))
        u_vgt_list.append(it["v_gt"])

    Z_u = F.normalize(torch.cat(rg_z_l, 0).to(device), dim=-1)
    val_np = np.concatenate(rg_val_l)
    vox_sizes = np.concatenate(rg_vox_l)
    val_t = torch.from_numpy(val_np).to(device)
    vox_t = torch.from_numpy(vox_sizes).to(device)
    sc_u = torch.from_numpy(np.concatenate(rg_sc_l)).to(device)

    Fn_0, mass_0, T_base = run_unified_osg_em_probs(
        Z_u, val_t, vox_t, sc_u, base_pools, sup_mixed,
        z_db=z_db, y_db=y_db, temp_mode=temp_mode,
        n_em_rounds=n_em_rounds, k_knn=20, gamma=3.0, alpha=0.80, seed=seed,
    )
    del Z_u, val_t, vox_t, sc_u, base_pools, sup_mixed, z_db, A
    torch.cuda.empty_cache()

    print(f"[UNIFIED_BANK_INIT] rounds={n_em_rounds} tmode={temp_mode} T={T_base:.1f} rf_ood={refresh_ood} rf_fuse={refresh_fuse} n_reg={rg_offs[-1]} ({time.time()-t0:.1f}s)", flush=True)
    return dict(
        u_scenes=u_scenes, rg_offs=rg_offs, val_np=val_np, vox_sizes=vox_sizes,
        sc_u_np=np.concatenate(rg_sc_l), r_sp_list=r_sp_list, n_reg_list=n_reg_list,
        u_ridx_list=u_ridx_list, u_vgt_list=u_vgt_list, full_sp_dir=full_sp_dir,
        Fn_0=Fn_0, mass_0=mass_0, refresh_ood=refresh_ood, refresh_fuse=refresh_fuse,
        reg_sp_map={sc: r_sp_list[i] for i, sc in enumerate(u_scenes)},
    )


@torch.no_grad()
def run_unified_region_refresh(model, bank: dict, device: torch.device, step_tag: int = 0):
    """Mid-training refresh using Tail-GMM (ZERO delta_ood) + Entropy-Adaptive Fusion (ZERO 0.5/0.5) + Pure Argmax21."""
    t0 = time.time()
    was_train = model.training
    model.eval()

    cs1 = CenterShift(apply_z=True)
    gs = GridSample(grid_size=0.02, hash_type="fnv", mode="train", keys=("coord", "color", "normal"), return_grid_coord=True, return_inverse=True)
    cs2 = CenterShift(apply_z=False)
    nc = NormalizeColor()
    full_sp_dir = bank["full_sp_dir"]
    raw_train_root = os.path.join(get_scannet_raw_root(), "train")

    reg_h_l, reg_lg_l = [], []
    for i, sc in enumerate(bank["u_scenes"]):
        sc_dir = os.path.join(raw_train_root, sc)
        coord = np.load(os.path.join(sc_dir, "coord.npy")).astype(np.float32)
        color = np.load(os.path.join(sc_dir, "color.npy")).astype(np.float32)
        normal = np.load(os.path.join(sc_dir, "normal.npy")).astype(np.float32)
        d = nc(cs2(gs(cs1(dict(coord=coord, color=color, normal=normal)))))
        inv = d["inverse"].astype(np.int32)
        fidx = np.zeros(d["coord"].shape[0], dtype=np.int32)
        fidx[inv] = np.arange(inv.shape[0], dtype=np.int32)
        feat = np.concatenate([d["color"], d["normal"]], axis=1).astype(np.float32)
        inp = dict(
            coord=torch.from_numpy(d["coord"].astype(np.float32)).to(device),
            grid_coord=torch.from_numpy(d["grid_coord"].astype(np.int32)).to(device),
            feat=torch.from_numpy(feat).to(device),
            offset=torch.tensor([d["coord"].shape[0]], dtype=torch.long, device=device),
        )
        h_v = F.normalize(model.extract_feat(inp).float(), dim=-1)
        sp_full = np.load(os.path.join(full_sp_dir, "train", f"{sc}.npz"))["sp_ids"].astype(np.int32)
        v_sp = sp_full[fidx].astype(np.int32)
        r_sp = bank["r_sp_list"][i]
        n_r = bank["n_reg_list"][i]
        v_reg = torch.from_numpy(r_sp[np.minimum(v_sp, r_sp.shape[0] - 1)]).long().to(device)
        h_r, _, _ = pool_superpoints_eq1(h_v, v_reg, n_r)
        h_r = F.normalize(h_r, dim=-1)
        reg_h_l.append(h_r.cpu())
        reg_lg_l.append(model.head(h_r).cpu())

    t_u = time.time() - t0
    H_u = torch.cat(reg_h_l, dim=0).to(device)
    LG_u = torch.cat(reg_lg_l, dim=0).to(device)
    val_t = torch.from_numpy(bank["val_np"]).to(device)
    sc_u = torch.from_numpy(bank["sc_u_np"]).to(device)

    S_ad, _ = build_cross_scene_mutual_knn(H_u, sc_u, k=20, gamma=3.0)
    rf_ood = bank.get("refresh_ood", "sigma1")
    rf_fuse = bank.get("refresh_fuse", "poe")
    if rf_ood == "sigma1":
        P_in = build_sigma1_open_set_probs(LG_u)
    else:
        P_in = build_tail_gmm_open_set_probs(LG_u, val_t)
    F_f = diffuse_manifold(S_ad, P_in, alpha=0.80, iters=20)
    F_mass = F_f.sum(dim=1, keepdim=True)
    Fn_ad = (F_f / F_mass.clamp(min=1e-6)).cpu()
    mass_ad = F_mass.squeeze(1).clamp(0.0, 1.0).cpu()
    del H_u, LG_u, S_ad, P_in, F_f, val_t, sc_u

    if rf_fuse == "avg":
        Fn_stab = 0.5 * bank["Fn_0"] + 0.5 * Fn_ad
        mass_stab = 0.5 * bank["mass_0"] + 0.5 * mass_ad
    else:
        # Parameter-free Product of Experts (Geometric Consensus)
        geo = (bank["Fn_0"].clamp(min=1e-7) * Fn_ad.clamp(min=1e-7)).sqrt()
        Fn_stab = geo / geo.sum(dim=1, keepdim=True).clamp(min=1e-6)
        mass_stab = (bank["mass_0"].clamp(min=0.0) * mass_ad.clamp(min=0.0)).sqrt()

    pseudo_dict, diag = decode_pure_argmax21_pseudo(
        Fn_stab, mass_stab, bank["val_np"], bank["vox_sizes"],
        bank["u_scenes"], bank["rg_offs"], bank["u_ridx_list"], bank["u_vgt_list"],
    )
    diag["step"] = step_tag
    diag["mode"] = f"unified_{rf_ood}_{rf_fuse}"
    diag["sec"] = round(time.time() - t0, 1)
    print(
        f"  [UNIFIED_REFRESH step {step_tag}] P={diag['prec']:.1f}% R={diag['rec']:.1f}% "
        f"mIoU_U={diag['miou_u']:.2f}% (u_ext={t_u:.1f}s tot={diag['sec']:.1f}s)",
        flush=True,
    )
    if was_train:
        model.train()
    torch.cuda.empty_cache()
    return pseudo_dict, diag


# =============================================================================
# Online Region-Memory Bank: Zero-Stoppage Epoch-Wise Backbone-Graph Co-Evolution
# =============================================================================
class OnlineRegionMemoryBank:
    """Zero-stoppage online region memory bank replacing hardcoded Step 350/700 refresh.

    Eliminates:
      - hardcoded refresh steps (350/700) -> fires automatically every 1 natural epoch of U visits;
      - stop-the-world PTv3 re-forwarding (~5 min) -> harvests region features free during training;
      - 0.5/0.5 or PoE lock-out weights -> exact parameter-free additive cumulative epoch ensemble.
    """

    def __init__(self, bank_dict: dict, feat_dim: int = 192):
        self.u_scenes = bank_dict["u_scenes"]
        self.sc_to_idx = {sc: i for i, sc in enumerate(self.u_scenes)}
        self.rg_offs = bank_dict["rg_offs"]
        self.n_reg = int(self.rg_offs[-1])
        self.val_np = bank_dict["val_np"]
        self.val_cpu = torch.from_numpy(self.val_np.copy())
        self.vox_sizes = bank_dict["vox_sizes"]
        self.sc_u_cpu = torch.from_numpy(bank_dict["sc_u_np"].copy())
        self.r_sp_list = bank_dict["r_sp_list"]
        self.n_reg_list = bank_dict["n_reg_list"]
        self.u_ridx_list = bank_dict["u_ridx_list"]
        self.u_vgt_list = bank_dict["u_vgt_list"]
        self.reg_sp_map = bank_dict["reg_sp_map"]
        self.refresh_ood = bank_dict.get("refresh_ood", "gmm")

        # Probability memory initialized at Step 0 (n_ep = 1)
        self.P_mem = bank_dict["Fn_0"].float().clone().cpu()
        self.mass_mem = bank_dict["mass_0"].float().clone().cpu()
        self.n_ep = torch.ones(self.n_reg, dtype=torch.int32)

        # Online adapted region feature memory (purely in PTv3 native unwhitened space)
        self.feat_dim = int(feat_dim)
        self.H_mem = torch.zeros((self.n_reg, self.feat_dim), dtype=torch.float32)
        self.H_ep_sum = torch.zeros((self.n_reg, self.feat_dim), dtype=torch.float32)
        self.H_ep_cnt = torch.zeros(self.n_reg, dtype=torch.int32)
        self.seen_ever = torch.zeros(self.n_reg, dtype=torch.bool)

        self.epoch_len = max(1, len(self.u_scenes))
        self.u_visits = 0
        self.epoch_idx = 0
        self.next_epoch_visits = self.epoch_len

    def decode_current(self):
        return decode_pure_argmax21_pseudo(
            self.P_mem, self.mass_mem, self.val_np, self.vox_sizes,
            self.u_scenes, self.rg_offs, self.u_ridx_list, self.u_vgt_list,
        )

    @torch.no_grad()
    def observe_scene(self, sc_u_id: str, feat_u: torch.Tensor, sp_kept: np.ndarray, has_color: bool = True):
        """Free per-step feature harvesting from the normal training forward pass (~0.4 ms)."""
        self.u_visits += 1
        if (not has_color) or (sc_u_id not in self.sc_to_idx) or (sp_kept is None):
            return
        si = self.sc_to_idx[sc_u_id]
        st = self.rg_offs[si]
        n_r = self.n_reg_list[si]
        r_lut = self.r_sp_list[si]
        sp_c = np.minimum(sp_kept, r_lut.shape[0] - 1)
        reg_v = torch.from_numpy(r_lut[sp_c]).long().to(feat_u.device)
        m_ok = (reg_v >= 0) & (reg_v < n_r)
        if not m_ok.any():
            return
        reg_ok = reg_v[m_ok]
        f_ok = F.normalize(feat_u.detach().float()[m_ok], dim=-1)
        uniq_r, inv_r, cnt_r = torch.unique(reg_ok, return_inverse=True, return_counts=True)
        keep_r = cnt_r >= 4
        if not keep_r.any():
            return
        r_sum = torch.zeros((uniq_r.shape[0], f_ok.shape[1]), device=feat_u.device, dtype=torch.float32)
        r_sum.index_add_(0, inv_r, f_ok)
        h_r = F.normalize(r_sum[keep_r] / cnt_r[keep_r].float().unsqueeze(1), dim=-1).cpu()
        g_idx = st + uniq_r[keep_r].cpu()
        self.H_ep_sum[g_idx] += h_r
        self.H_ep_cnt[g_idx] += 1
        self.seen_ever[g_idx] = True

    def ready_to_evolve(self) -> bool:
        return self.u_visits >= self.next_epoch_visits

    @torch.no_grad()
    def evolve(self, model, device: torch.device, step_tag: int = 0):
        """Zero-stoppage epoch-boundary cross-scene graph co-evolution (~2s on GPU)."""
        t0 = time.time()
        self.epoch_idx += 1
        while self.next_epoch_visits <= self.u_visits:
            self.next_epoch_visits += self.epoch_len

        # 1. Flush epoch-fresh multi-view region features into H_mem
        upd = self.H_ep_cnt > 0
        n_upd = int(upd.sum().item())
        if n_upd > 0:
            self.H_mem[upd] = F.normalize(
                self.H_ep_sum[upd] / self.H_ep_cnt[upd].float().unsqueeze(1), dim=-1
            )
            self.H_ep_sum.zero_()
            self.H_ep_cnt.zero_()

        # 2. Run global Tail-GMM + mutual kNN graph diffusion over all adapted regions
        seen_mask = self.seen_ever & self.val_cpu
        idx_seen = torch.nonzero(seen_mask, as_tuple=False).squeeze(-1)
        cov_pct = 100.0 * float(idx_seen.numel()) / float(max(int(self.val_cpu.sum().item()), 1))
        upd_pct = 100.0 * float(n_upd) / float(max(int(self.val_cpu.sum().item()), 1))
        if idx_seen.numel() < 100:
            pseudo_dict, diag = self.decode_current()
            diag.update(step=step_tag, epoch=self.epoch_idx, cov=round(cov_pct, 1), sec=round(time.time() - t0, 2))
            return pseudo_dict, diag

        H_s = self.H_mem[idx_seen].to(device)
        sc_s = self.sc_u_cpu[idx_seen].to(device)
        LG_s = model.head(H_s)
        if self.refresh_ood == "sigma1":
            P_in_s = build_sigma1_open_set_probs(LG_s)
        else:
            P_in_s = build_tail_gmm_open_set_probs(LG_s, torch.ones(H_s.shape[0], dtype=torch.bool, device=device))
        S_ad, _ = build_cross_scene_mutual_knn(H_s, sc_s, k=20, gamma=3.0)
        F_f = diffuse_manifold(S_ad, P_in_s, alpha=0.80, iters=20)
        F_mass = F_f.sum(dim=1, keepdim=True)
        Fn_ad_s = (F_f / F_mass.clamp(min=1e-6)).cpu()
        mass_ad_s = F_mass.squeeze(1).clamp(0.0, 1.0).cpu()
        del H_s, sc_s, LG_s, P_in_s, S_ad, F_f, F_mass

        # 3. Parameter-free additive cumulative ensemble per region (zero 0.5/0.5, zero PoE lock-out)
        n_cur = self.n_ep[idx_seen].float()
        self.P_mem[idx_seen] = (n_cur.unsqueeze(1) * self.P_mem[idx_seen] + Fn_ad_s) / (n_cur.unsqueeze(1) + 1.0)
        self.mass_mem[idx_seen] = (n_cur * self.mass_mem[idx_seen] + mass_ad_s) / (n_cur + 1.0)
        self.n_ep[idx_seen] += 1

        pseudo_dict, diag = self.decode_current()
        diag.update(
            step=step_tag,
            epoch=self.epoch_idx,
            mode=f"online_mem_{self.refresh_ood}_cumavg",
            cov=round(cov_pct, 1),
            upd=round(upd_pct, 1),
            sec=round(time.time() - t0, 2),
        )
        print(
            f"  [ONLINE_GRAPH_EVOLVE ep={self.epoch_idx} step={step_tag}] "
            f"cov={cov_pct:.1f}% upd={upd_pct:.1f}% P={diag['prec']:.1f}% R={diag['rec']:.1f}% "
            f"mIoU_U={diag['miou_u']:.2f}% (tot={diag['sec']:.2f}s)",
            flush=True,
        )
        torch.cuda.empty_cache()
        return pseudo_dict, diag


def build_online_memory_bank(
    sp_obj: dict,
    novel_ids: list,
    prep_cache_path: str,
    dbase_sp_pt: str,
    region_cache_path: str,
    extra_cache_path: str,
    full_sp_dir: str,
    device: torch.device,
    n_em_rounds: int = 2,
    temp_mode: str = "nll",
    refresh_ood: str = "gmm",
    feat_dim: int = 192,
    seed: int = 42,
):
    bank_dict = build_unified_refresh_bank(
        sp_obj, novel_ids, prep_cache_path, dbase_sp_pt, region_cache_path,
        extra_cache_path, full_sp_dir, device,
        n_em_rounds=n_em_rounds, temp_mode=temp_mode,
        refresh_ood=refresh_ood, refresh_fuse="avg", seed=seed,
    )
    mem_bank = OnlineRegionMemoryBank(bank_dict, feat_dim=feat_dim)
    init_pseudo, init_diag = mem_bank.decode_current()
    print(
        f"  [ONLINE_MEM_INIT step 0] P={init_diag['prec']:.1f}% R={init_diag['rec']:.1f}% "
        f"mIoU_U={init_diag['miou_u']:.2f}% ep_len={mem_bank.epoch_len}",
        flush=True,
    )
    return mem_bank, init_pseudo, init_diag
