"""Clean Zero-Magic Pure-3D Open-Set Cross-Scene Bridging (W2_Phi_c0.5_std1.0_br8 + vsup) & Compact .pt Exporter.

Final locked Stage-1 offline pseudo-label pipeline (all 14 legacy magic constants & 40% purity heuristics removed):
  1. Pure point-level support feature extraction (mpos_sp_crop) aligned with Stage-1 Base within-class whitening A
     in 192-d dual-scale space (dec0 64d + dec2 128d).
  2. One-line analytical left-tail open-set rejection on per-predicted-class standardized peak logits:
       z_i = (peak_logit_i - mu_{pred_i}) / sig_{pred_i},   p_unk(i) = Phi(-(z_i + c)) = 0.5 * erfc((z_i + c) / sqrt(2))
     with c = 0.5 (replaces 20-step 2-GMM iterative fitting, 6 hard clamps, and Empirical-Bayes shrinkage).
  3. Virtual pure support boundary nodes (vsup) grafted into the cross-scene mutual-kNN graph (strictly masking
     same-physical-room edges and fixing virtual support nodes to exact one-hot during (K+1)-dim propagation).
  4. Two-round deterministic full-batch w^2 class-balanced spherical prototype update:
     - Exact 1:1 class balance (1/K per class across all K Base+Novel classes), smooth bridge share
       rho_c = 0.5 * S_c / (S_c + br_m0) with br_m0 = 8.0 and squared probability weights w^2;
     - Same-language unknown suppression threshold s_unk = scale * (mu_base - std_k * sig_base) with std_k = 1.0
       (replaces arbitrary base_q10 quantile and all 7 stochastic mini-batch sampling constants);
     - C-invariant symmetric spherical proximal pull lam_prox * mean_k(1 - W_k^T W_k^ref).
"""

import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from ws_ss_fs3d.core.paths import setup_sys_path

setup_sys_path()

from ws_ss_fs3d.core.graph_utils import build_cross_scene_mutual_knn, compute_dbase_within_metric  # noqa: E402
from ws_ss_fs3d.std_gfs.bridge_state import (  # noqa: E402
    _decode_probs,
    build_dataset_state,
    decode_single_clean,
    evaluate_candidate,
    extract_pure_unweighted_pools,
)
from ws_ss_fs3d.std_gfs.mpos_support import extract_exact_mpos_support_pools  # noqa: E402


@torch.no_grad()
def build_virtual_support_graph(
    Z: torch.Tensor,
    lv: dict,
    sup_pools: list,
    sup_rooms: list,
    nb: int,
    k: int = 10,
    gamma: float = 3.0,
):
    """Appends pure point-level support vectors as virtual boundary nodes into cross-scene mutual-kNN graph.

    Same-physical-room edges between virtual support nodes and unlabeled regions are strictly masked out.
    """
    dev = Z.device
    u_idx = lv["u_idx"]
    Z_u_orig = Z[u_idx]
    sc_u_orig = lv["sc"][u_idx]
    n_u_orig = int(u_idx.shape[0])

    vs_z, vs_sc, vs_y = [], [], []
    for ci, (pl, rms) in enumerate(zip(sup_pools, sup_rooms)):
        n_c = int(pl.shape[0])
        if n_c == 0:
            continue
        vs_z.append(pl.float().to(dev))
        vs_sc.append(torch.from_numpy(rms).long().to(dev))
        vs_y.append(torch.full((n_c,), nb + ci, dtype=torch.long, device=dev))
    Z_vs = torch.cat(vs_z, dim=0)
    sc_vs = torch.cat(vs_sc, dim=0)
    y_vs = torch.cat(vs_y, dim=0)
    n_vs = int(Z_vs.shape[0])

    Z_aug = torch.cat([Z_u_orig, Z_vs], dim=0)
    sc_aug = torch.cat([sc_u_orig, sc_vs], dim=0)
    S_aug, _ = build_cross_scene_mutual_knn(Z_aug, sc_aug, k=k, gamma=gamma)
    pos_vs = torch.arange(n_u_orig, n_u_orig + n_vs, dtype=torch.long, device=dev)
    return S_aug, pos_vs, y_vs, n_u_orig


@torch.no_grad()
def virtual_support_open_diffuse(
    S_aug,
    P_open: torch.Tensor,
    u_idx: torch.Tensor,
    pos_vs: torch.Tensor,
    y_vs: torch.Tensor,
    n_u_orig: int,
    alpha: float = 0.80,
    iters: int = 20,
) -> torch.Tensor:
    """(K+1)-dim cross-scene diffusion on augmented graph with pure virtual support nodes fixed to exact one-hot."""
    C1 = P_open.shape[1]
    dev = P_open.device
    P_u = torch.zeros((n_u_orig + pos_vs.numel(), C1), device=dev, dtype=P_open.dtype)
    P_u[:n_u_orig] = P_open[u_idx]
    P_u[pos_vs] = 0.0
    P_u[pos_vs, y_vs] = 1.0

    F_u = P_u.clone()
    for _ in range(iters):
        F_u = alpha * torch.sparse.mm(S_aug, F_u) + (1.0 - alpha) * P_u
        F_u[pos_vs] = 0.0
        F_u[pos_vs, y_vs] = 1.0

    P_out = P_open.clone()
    F_orig = F_u[:n_u_orig]
    P_out[u_idx] = F_orig / F_orig.sum(dim=1, keepdim=True).clamp_min(1e-6)
    return P_out


@torch.no_grad()
def support_clamped_open_diffuse(
    S_unlab,
    P_open: torch.Tensor,
    u_idx: torch.Tensor,
    sup_u_pos: torch.Tensor,
    sup_u_y: torch.Tensor,
    alpha: float = 0.80,
    iters: int = 20,
) -> torch.Tensor:
    """Legacy region-boundary (K+1)-dim diffusion kept strictly for --no-vsup ablation parity."""
    P_u = P_open[u_idx].clone()
    if sup_u_pos.numel() > 0:
        P_u[sup_u_pos] = 0.0
        P_u[sup_u_pos, sup_u_y] = 1.0
    F_u = P_u.clone()
    for _ in range(iters):
        F_u = alpha * torch.sparse.mm(S_unlab, F_u) + (1.0 - alpha) * P_u
        if sup_u_pos.numel() > 0:
            F_u[sup_u_pos] = 0.0
            F_u[sup_u_pos, sup_u_y] = 1.0
    P_out = P_open.clone()
    P_out[u_idx] = F_u / F_u.sum(dim=1, keepdim=True).clamp_min(1e-6)
    return P_out


@torch.no_grad()
def build_clean_open_probs(
    Z: torch.Tensor,
    W_e: torch.Tensor,
    unlab_t: torch.Tensor,
    sup_mask_t: torch.Tensor,
    open_mode: str = "phi",
    shift_c: float = 0.5,
    scale: float = 12.0,
) -> torch.Tensor:
    """Computes (N, K+1) open-set probabilities via 1-line analytical left-tail rejection Phi(-(z + c))."""
    lg = scale * (Z @ W_e.T)
    K = W_e.shape[0]
    P_c = F.softmax(lg, dim=1)

    if open_mode == "none":
        return torch.cat([P_c, torch.zeros((lg.shape[0], 1), device=lg.device, dtype=lg.dtype)], dim=1)
    if open_mode != "phi":
        raise ValueError(f"Unknown open_mode: {open_mode} (expected 'phi' or 'none')")

    pred = lg.argmax(dim=1)
    arange_n = torch.arange(lg.shape[0], device=lg.device)
    peak_lg = lg[arange_n, pred]
    peak_p = P_c[arange_n, pred].clamp_min(1e-4)

    stat_unlab = unlab_t & (~sup_mask_t)
    u_pk = peak_lg[stat_unlab]
    u_wp = peak_p[stat_unlab]
    g_mu = (u_wp * u_pk).sum() / u_wp.sum().clamp_min(1e-6)
    g_sig = ((u_wp * (u_pk - g_mu).pow(2)).sum() / u_wp.sum().clamp_min(1e-6)).clamp_min(1e-4).sqrt()

    mu = torch.full((K,), float(g_mu.item()), device=lg.device, dtype=lg.dtype)
    sig = torch.full((K,), float(g_sig.item()), device=lg.device, dtype=lg.dtype)
    for c in range(K):
        mc = (pred == c) & (~sup_mask_t)
        if int(mc.sum().item()) >= 2:
            wc = peak_p[mc]
            lc = peak_lg[mc]
            m_c = (wc * lc).sum() / wc.sum().clamp_min(1e-6)
            s_c = ((wc * (lc - m_c).pow(2)).sum() / wc.sum().clamp_min(1e-6)).clamp_min(1e-4).sqrt()
            mu[c] = m_c
            sig[c] = s_c

    z = (peak_lg - mu[pred]) / sig[pred]
    p_unk = (0.5 * torch.erfc((z + float(shift_c)) / math.sqrt(2.0))).unsqueeze(1)
    return torch.cat([P_c * (1.0 - p_unk), p_unk], dim=1)


def _pack_labeled_tensors(base_pools: list, sup_pools: list, device: torch.device):
    xs, ys, counts = [], [], []
    for k, pl in enumerate(list(base_pools) + list(sup_pools)):
        pl_t = pl.float().to(device)
        xs.append(pl_t)
        ys.append(torch.full((pl_t.shape[0],), k, dtype=torch.long, device=device))
        counts.append(float(max(pl_t.shape[0], 1)))
    return (
        torch.cat(xs, dim=0),
        torch.cat(ys, dim=0),
        torch.tensor(counts, dtype=torch.float32, device=device),
    )


def _deterministic_prototype_update(
    Z: torch.Tensor,
    Z_u: torch.Tensor,
    u_cand: torch.Tensor,
    Q: torch.Tensor,
    base_mask: torch.Tensor,
    base_y: torch.Tensor,
    Z_lab: torch.Tensor,
    y_lab: torch.Tensor,
    cls_counts: torch.Tensor,
    W_ref: torch.Tensor,
    W_init: torch.Tensor,
    nb: int,
    nn_: int,
    *,
    open_mode: str = "phi",
    std_k: float = 1.0,
    br_m0: float = 8.0,
    lam_prox: float = 1.2,
    lam_unk: float = 0.35,
    scale: float = 12.0,
    update_steps: int = 100,
) -> torch.Tensor:
    """Full-batch deterministic 1:1 class-balanced w^2 spherical prototype update (zero stochastic sampling)."""
    dev = Z.device
    K = nb + nn_
    with torch.no_grad():
        b_cos = (Z[base_mask] * W_init[base_y]).sum(dim=-1)
        mu_b = float(b_cos.mean().item())
        sig_b = float(b_cos.std(unbiased=False).item())
        s_unk_val = float(scale * (mu_b - float(std_k) * sig_b))

        Q_u = Q[u_cand]
        cm_u = Q_u.argmax(dim=1)
        rho_k = torch.zeros(K, dtype=torch.float32, device=dev)
        br_xs, br_ys, br_ws = [], [], []
        for ci in range(nn_):
            mc = cm_u == (nb + ci)
            if mc.any():
                w = Q_u[mc, nb + ci].clamp(1e-4, 1.0).pow(2.0)
                S_c = float(w.sum().item())
                rho_c = 0.5 if br_m0 <= 0.0 else (0.5 * S_c / (S_c + float(br_m0)))
                rho_k[nb + ci] = rho_c
                br_xs.append(Z_u[mc])
                br_ys.append(torch.full((int(mc.sum().item()),), nb + ci, dtype=torch.long, device=dev))
                br_ws.append((rho_c / float(K)) * (w / max(S_c, 1e-6)))

        Z_unk = w_unk = None
        if lam_unk > 0.0 and open_mode != "none":
            u_unk_mask = cm_u == K
            if u_unk_mask.any():
                Z_unk = Z_u[u_unk_mask]
                w_unk = Q_u[u_unk_mask, K].clamp(1e-4, 1.0).pow(2.0)
                w_unk = w_unk / w_unk.sum().clamp_min(1e-6)

        w_lab = (1.0 - rho_k[y_lab]) / (float(K) * cls_counts[y_lab])
        if br_xs:
            Z_br, y_br, w_br = torch.cat(br_xs, 0), torch.cat(br_ys, 0), torch.cat(br_ws, 0)
        else:
            Z_br = y_br = w_br = None

    W = W_init.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([W], lr=0.03)
    for _ in range(update_steps):
        Wn = F.normalize(W, dim=-1)
        loss = (F.cross_entropy(scale * (Z_lab @ Wn.T), y_lab, reduction="none") * w_lab).sum()
        if Z_br is not None:
            loss = loss + (F.cross_entropy(scale * (Z_br @ Wn.T), y_br, reduction="none") * w_br).sum()
        if lam_prox > 0.0:
            loss = loss + float(lam_prox) * (1.0 - (Wn * W_ref).sum(dim=-1)).mean()
        if Z_unk is not None:
            lg_u = scale * (Z_unk @ Wn.T)
            s_col = torch.full((lg_u.shape[0], 1), s_unk_val, device=dev, dtype=lg_u.dtype)
            y_unk = torch.full((lg_u.shape[0],), K, dtype=torch.long, device=dev)
            ce_u = F.cross_entropy(torch.cat([lg_u, s_col], dim=1), y_unk, reduction="none")
            loss = loss + float(lam_unk) * (ce_u * w_unk).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            W.copy_(F.normalize(W, dim=-1))
    return F.normalize(W.detach(), dim=-1)


def run_clean_open_bridge(
    Z: torch.Tensor,
    S_graph,
    u_idx: torch.Tensor,
    unlab_t: torch.Tensor,
    base_mask: torch.Tensor,
    base_y: torch.Tensor,
    sup_mask_t: torch.Tensor,
    base_pools: list,
    sup_pools: list,
    W_base: torch.Tensor,
    nb: int,
    nn_: int,
    *,
    pos_vs: torch.Tensor = None,
    y_vs: torch.Tensor = None,
    n_u_orig: int = 0,
    sup_u_pos: torch.Tensor = None,
    sup_u_y: torch.Tensor = None,
    open_mode: str = "phi",
    shift_c: float = 0.5,
    std_k: float = 1.0,
    br_m0: float = 8.0,
    lam_prox: float = 1.2,
    lam_unk: float = 0.35,
    scale: float = 12.0,
    n_rounds: int = 2,
    use_final_diff: bool = False,
    return_probs: bool = False,
):
    """Two-round deterministic open-set cross-scene bridge (W2_Phi_c0.5_std1.0_br8 + vsup)."""
    dev = Z.device
    W_nov_sup = torch.stack([F.normalize(p.mean(0), dim=-1) for p in sup_pools], dim=0)
    W_ref = torch.cat([W_base, W_nov_sup], dim=0).detach()
    Z_lab, y_lab, cls_counts = _pack_labeled_tensors(base_pools, sup_pools, dev)

    u_cand = unlab_t & (~sup_mask_t)
    Z_u = Z[u_cand]
    use_vsup = (pos_vs is not None) and (y_vs is not None) and (n_u_orig > 0)

    def _diffuse(P_in: torch.Tensor) -> torch.Tensor:
        if use_vsup:
            return virtual_support_open_diffuse(S_graph, P_in, u_idx, pos_vs, y_vs, n_u_orig, alpha=0.80, iters=20)
        return support_clamped_open_diffuse(S_graph, P_in, u_idx, sup_u_pos, sup_u_y, alpha=0.80, iters=20)

    W_cur = W_ref.clone()
    for _ in range(n_rounds):
        P_op = build_clean_open_probs(Z, W_cur, unlab_t, sup_mask_t, open_mode=open_mode, shift_c=shift_c, scale=scale)
        Q = _diffuse(P_op)
        W_cur = _deterministic_prototype_update(
            Z, Z_u, u_cand, Q, base_mask, base_y, Z_lab, y_lab, cls_counts, W_ref, W_cur, nb, nn_,
            open_mode=open_mode, std_k=std_k, br_m0=br_m0, lam_prox=lam_prox, lam_unk=lam_unk, scale=scale,
        )

    P_fin = build_clean_open_probs(Z, W_cur, unlab_t, sup_mask_t, open_mode=open_mode, shift_c=shift_c, scale=scale)
    if use_final_diff:
        P_fin = _diffuse(P_fin)
    p_out, w_out = decode_single_clean(P_fin, nb, nn_)
    if return_probs:
        return p_out, w_out, W_cur, P_fin
    return p_out, w_out, W_cur


def export_aligned_meta128(
    st: dict,
    k_shot: int,
    regis_seed: int,
    ckpt_path: str,
    Q_fin: torch.Tensor,
    base_mask: torch.Tensor,
    base_y: torch.Tensor,
    sup_mask_t: torch.Tensor,
    out_meta_path: str,
    device: torch.device,
    *,
    open_mode: str = "phi",
    std_k: float = 1.0,
    br_m0: float = 8.0,
    lam_prox: float = 1.2,
    lam_unk: float = 0.35,
    scale: float = 12.0,
    update_steps: int = 100,
) -> dict:
    """Computes aligned dec2 (128d) frozen Base whitening A_2 and bridged prototypes W_2 from 192d Q_fin."""
    pack = st["pack"]
    nb, nn_ = st["num_base"], st["num_novel"]
    K = nb + nn_
    lv = st["rg"]

    # 1. Pure Base dec2 features -> frozen whitening matrix A_2 (128x128)
    z2_db_raw = F.normalize(pack["z_db_raw"][:, 64:].float().to(device), dim=-1)
    y_db = pack["y_db"].to(device)
    A_2 = compute_dbase_within_metric(z2_db_raw, y_db, nb)
    z2_db_wh = F.normalize(z2_db_raw @ A_2, dim=-1)
    base2_pools = [z2_db_wh[y_db == b] for b in range(nb)]
    W2_base = torch.stack([F.normalize(p.mean(0), dim=-1) for p in base2_pools], dim=0)

    # 2. M1 region raw dec2 features aggregated by sp_sizes -> whitened unit sphere Z2_wh
    z2_list = []
    for sc in st["scenes"]:
        sc_p = pack["scenes"][sc]
        r_sp = sc_p["r_sp"]
        n_r = int(sc_p["z_r"].shape[0])
        zs_d2 = sc_p["zs_raw"][:, 64:].astype(np.float32)
        w_eff = np.maximum(sc_p["sp_sizes"].astype(np.float32), 1.0)[:, None]
        h2_sum = np.zeros((n_r, 128), dtype=np.float32)
        np.add.at(h2_sum, r_sp, zs_d2 * w_eff)
        z2_r_raw = F.normalize(torch.from_numpy(h2_sum).to(device), dim=-1)
        z2_list.append(F.normalize(z2_r_raw @ A_2, dim=-1))
    Z2_wh = torch.cat(z2_list, dim=0)

    # 3. Pure point-level support dec2 pools mapped by A_2
    mpos_raw = extract_exact_mpos_support_pools(st, ckpt_path, k_shot, regis_seed, device, whiten=False)
    sup2_pools = [
        F.normalize(F.normalize(p[:, 64:].float().to(device), dim=-1) @ A_2, dim=-1)
        for p in mpos_raw["sp_crop_pools"]
    ]
    W2_nov_sup = torch.stack([F.normalize(p.mean(0), dim=-1) for p in sup2_pools], dim=0)
    W2_ref = torch.cat([W2_base, W2_nov_sup], dim=0).detach()

    # 4. Bridged calibrated dec2 prototypes W_2 driven by 192d final open distribution Q_fin
    Z2_lab, y2_lab, cls2_counts = _pack_labeled_tensors(base2_pools, sup2_pools, device)
    u_cand = lv["unlab"] & (~sup_mask_t)
    W_2 = _deterministic_prototype_update(
        Z2_wh, Z2_wh[u_cand], u_cand, Q_fin.to(device), base_mask, base_y,
        Z2_lab, y2_lab, cls2_counts, W2_ref, W2_ref.clone(), nb, nn_,
        open_mode=open_mode, std_k=std_k, br_m0=br_m0, lam_prox=lam_prox,
        lam_unk=lam_unk, scale=scale, update_steps=update_steps,
    )

    with torch.no_grad():
        svals = torch.linalg.svdvals(A_2)
        a2_cond = float((svals[0] / svals[-1].clamp_min(1e-6)).item())
        a2_maxabs = float(A_2.abs().max().item())
        gram = W_2 @ W_2.T
        gram_off = gram - torch.eye(K, device=device) * 2.0
        w2_max_offdiag = float(gram_off.max().item())
        w2_base_intra = float((z2_db_wh * W_2[y_db]).sum(dim=-1).mean().item())
        w2_nov_base_max = float((W_2[nb:] @ W_2[:nb].T).max(dim=1).values.mean().item())
        w2_vs_ref = float((W_2 * W2_ref).sum(dim=-1).mean().item())

    stats = dict(
        a2_cond=round(a2_cond, 3),
        a2_maxabs=round(a2_maxabs, 3),
        w2_max_offdiag_cos=round(w2_max_offdiag, 4),
        w2_base_intra_cos=round(w2_base_intra, 4),
        w2_nov_base_max_cos_mean=round(w2_nov_base_max, 4),
        w2_vs_ref_mean_cos=round(w2_vs_ref, 4),
    )
    meta = dict(
        A_2=A_2.detach().cpu().float(),
        W_2=W_2.detach().cpu().float(),
        W2_ref=W2_ref.detach().cpu().float(),
        num_base=nb,
        num_novel=nn_,
        scale=float(scale),
        dataset=st["dataset"],
        k_shot=int(k_shot),
        regis_seed=int(regis_seed),
        stats=stats,
    )
    parent = os.path.dirname(out_meta_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save(meta, out_meta_path)
    print(
        f"[META128] Saved {out_meta_path} ({os.path.getsize(out_meta_path)/1024.0:.1f} KB) | "
        f"A2(cond={stats['a2_cond']:.2f}, max={stats['a2_maxabs']:.2f}) | "
        f"W2(max_offdiag={stats['w2_max_offdiag_cos']:.4f}, base_intra={stats['w2_base_intra_cos']:.4f}, "
        f"nov_base_max={stats['w2_nov_base_max_cos_mean']:.4f}, vs_ref={stats['w2_vs_ref_mean_cos']:.4f})",
        flush=True,
    )
    return stats


def _build_unwhitened_level_inputs(st: dict, level: str, device: torch.device):
    """Builds exact unwhitened (NO-Whiten) Z, base_pools, W_base, and S10 without modifying whitened state."""
    pack = st["pack"]
    nb = st["num_base"]
    z_db_raw = F.normalize(pack["z_db_raw"].float().to(device), dim=-1)
    y_db = pack["y_db"].to(device)
    base_pools = [z_db_raw[y_db == b] for b in range(nb)]
    W_base = torch.stack([F.normalize(p.mean(0), dim=-1) for p in base_pools], dim=0)

    z_list = []
    for sc in st["scenes"]:
        sc_p = pack["scenes"][sc]
        if level == "sp":
            z_list.append(F.normalize(torch.from_numpy(sc_p["zs_raw"].astype(np.float32)), dim=-1))
        else:
            if "h0_r" in sc_p:
                h0_r = torch.from_numpy(sc_p["h0_r"].astype(np.float32))
            else:
                r_sp = sc_p["r_sp"]
                n_r = int(sc_p["z_r"].shape[0])
                zs_raw = sc_p["zs_raw"].astype(np.float32)
                w_eff = np.maximum(sc_p["sp_sizes"].astype(np.float32), 1.0)[:, None]
                h0_sum = np.zeros((n_r, zs_raw.shape[1]), dtype=np.float32)
                np.add.at(h0_sum, r_sp, zs_raw * w_eff)
                h0_r = torch.from_numpy(h0_sum)
            z_list.append(F.normalize(h0_r, dim=-1))
    Z_raw = torch.cat(z_list, dim=0).to(device)
    lv = st[level]
    S10_raw, _ = build_cross_scene_mutual_knn(Z_raw[lv["u_idx"]], lv["sc"][lv["u_idx"]], k=10, gamma=3.0)
    return Z_raw, S10_raw, base_pools, W_base


def export_pt(
    st: dict,
    k_shot: int,
    regis_seed: int,
    open_mode: str,
    lam_prox: float,
    lam_unk: float,
    shift_c: float,
    std_k: float,
    br_m0: float,
    use_final_diff: bool,
    out_pt: str,
    device: torch.device,
    level: str = "rg",
    no_whiten: bool = False,
    n_rounds: int = 2,
    use_vsup: bool = True,
    ckpt_path: str = "",
    save_meta128: bool = False,
):
    """Exports exact voxel-level compact .pt pseudo-labels {scene: (int8 vp, float16 vw)} for Stage-2 training."""
    nb, nn_ = st["num_base"], st["num_novel"]
    lv = st[level]
    base_mask = torch.from_numpy(lv["base"] >= 0).to(device)
    base_y = torch.from_numpy(lv["base"][lv["base"] >= 0].astype(np.int64)).to(device)
    sup = extract_pure_unweighted_pools(st, k_shot, regis_seed, device)
    sup_mask_t = torch.from_numpy(sup[level]["mask"]).to(device)

    assert ckpt_path and os.path.isfile(ckpt_path), f"Valid Stage-1 --ckpt required for mpos_sp_crop, got: {ckpt_path}"
    mpos = extract_exact_mpos_support_pools(st, ckpt_path, k_shot, regis_seed, device, whiten=(not no_whiten))
    sup_pools_use = mpos["sp_crop_pools"]
    sup_rooms_use = mpos["sp_crop_rooms"]

    if no_whiten:
        Z_use, S10_use, base_pools_use, W_base_use = _build_unwhitened_level_inputs(st, level, device)
    else:
        Z_use, S10_use, base_pools_use, W_base_use = lv["Z"], lv["S10"], st["base_pools"], st["W_base"]

    P_fin_out = None
    if open_mode == "proto":
        W_a = torch.cat([W_base_use, torch.stack([F.normalize(p.mean(0), dim=-1) for p in sup_pools_use], 0)], 0)
        p_out, w_out = _decode_probs(F.softmax(12.0 * (Z_use @ W_a.T), dim=1), nb)
    else:
        if use_vsup:
            S_aug, pos_vs, y_vs, n_u_orig = build_virtual_support_graph(
                Z_use, lv, sup_pools_use, sup_rooms_use, nb, k=10, gamma=3.0,
            )
            p_out, w_out, _, P_fin_out = run_clean_open_bridge(
                Z_use, S_aug, lv["u_idx"], lv["unlab"], base_mask, base_y, sup_mask_t,
                base_pools_use, sup_pools_use, W_base_use, nb, nn_,
                pos_vs=pos_vs, y_vs=y_vs, n_u_orig=n_u_orig,
                open_mode=open_mode, shift_c=shift_c, std_k=std_k, br_m0=br_m0,
                lam_prox=lam_prox, lam_unk=lam_unk, n_rounds=n_rounds, use_final_diff=use_final_diff,
                return_probs=True,
            )
        else:
            u_idx_np = lv["u_idx"].cpu().numpy()
            s_mask = sup[level]["mask"][u_idx_np]
            s_cls = sup[level]["cls"][u_idx_np]
            valid_s = s_mask & (s_cls >= 0)
            pos_r = torch.from_numpy(np.nonzero(valid_s)[0]).long().to(device)
            y_r = torch.from_numpy((nb + s_cls[valid_s]).astype(np.int64)).to(device)
            p_out, w_out, _, P_fin_out = run_clean_open_bridge(
                Z_use, S10_use, lv["u_idx"], lv["unlab"], base_mask, base_y, sup_mask_t,
                base_pools_use, sup_pools_use, W_base_use, nb, nn_,
                sup_u_pos=pos_r, sup_u_y=y_r,
                open_mode=open_mode, shift_c=shift_c, std_k=std_k, br_m0=br_m0,
                lam_prox=lam_prox, lam_unk=lam_unk, n_rounds=n_rounds, use_final_diff=use_final_diff,
                return_probs=True,
            )

    assert nb + nn_ <= 127, f"int8 pseudo-label storage requires K <= 127, got {nb + nn_}"
    valid_unlab_mask = (lv["base"] < 0) & (~sup[level]["mask"])
    p_out = np.where(valid_unlab_mask, p_out, -1).astype(np.int32)
    w_out = np.where(valid_unlab_mask & (p_out >= 0), w_out, 0.0).astype(np.float32)
    vtag = "vsup" if use_vsup else "novsup"
    tag = f"EXPORT_{level}_{'nowh_' if no_whiten else ''}{open_mode}_{vtag}_r{n_rounds}_lp{lam_prox}_lu{lam_unk}"
    ev = evaluate_candidate(st, sup, level, p_out, w_out, tag, device)

    parent = os.path.dirname(out_pt)
    if parent:
        os.makedirs(parent, exist_ok=True)
    pt_dict = {}
    pack = st["pack"]
    offs = lv["offs"]
    for ci, sc in enumerate(st["scenes"]):
        sc_p = pack["scenes"][sc]
        s0, s1 = offs[ci], offs[ci + 1]
        v_unit = sc_p["v_sp"] if level == "sp" else sc_p["r_sp"][sc_p["v_sp"]]
        pv = p_out[s0:s1][v_unit]
        wv = w_out[s0:s1][v_unit]
        vp = np.where((pv >= 0) & (wv > 0.0), nb + pv, -1).astype(np.int8)
        vw = np.where(vp >= nb, wv, 0.0).astype(np.float16)
        pt_dict[sc] = (vp, vw)
    torch.save(pt_dict, out_pt)
    print(f"[EXPORT_PT] Saved {out_pt} ({os.path.getsize(out_pt)/1048576.0:.1f} MB)", flush=True)
    if save_meta128:
        assert level == "rg" and (not no_whiten) and (P_fin_out is not None), (
            "--save-meta128 requires level='rg', whitened 192d bridge, and open_mode != 'proto'"
        )
        out_meta = out_pt[:-3] + ".meta128.pt" if out_pt.endswith(".pt") else (out_pt + ".meta128.pt")
        ev["meta128_stats"] = export_aligned_meta128(
            st, k_shot, regis_seed, ckpt_path, P_fin_out, base_mask, base_y, sup_mask_t, out_meta, device,
            open_mode=open_mode, std_k=std_k, br_m0=br_m0, lam_prox=lam_prox, lam_unk=lam_unk,
        )
    return ev


def run_benchmark(st: dict, shots: list, regis_seed: int, ckpt_path: str, device: torch.device) -> dict:
    """Runs offline ladder check (L0 support_only -> L1 proto -> L2 closed bridge -> L3 clean phi+vsup)."""
    nb, nn_ = st["num_base"], st["num_novel"]
    rg = st["rg"]
    base_mask = torch.from_numpy(rg["base"] >= 0).to(device)
    base_y = torch.from_numpy(rg["base"][rg["base"] >= 0].astype(np.int64)).to(device)
    out = {}

    for k_shot in shots:
        print(f"\n==================== CLEAN_W2_VSUP {st['dataset'].upper()} {k_shot}-shot (regis={regis_seed}) ====================", flush=True)
        sup = extract_pure_unweighted_pools(st, k_shot, regis_seed, device)
        sup_mask_t = torch.from_numpy(sup["rg"]["mask"]).to(device)
        mpos = extract_exact_mpos_support_pools(st, ckpt_path, k_shot, regis_seed, device, whiten=True)
        sp_rg = mpos["sp_crop_pools"]
        S_aug, pos_vs, y_vs, n_u_orig = build_virtual_support_graph(
            rg["Z"], rg, sp_rg, mpos["sp_crop_rooms"], nb, k=10, gamma=3.0,
        )

        res = {}
        res["L0_sup_only"] = evaluate_candidate(
            st, sup, "rg", np.full(rg["Z"].shape[0], -1, np.int32), np.zeros(rg["Z"].shape[0], np.float32), "L0_sup_only", device
        )
        W_a = torch.cat([st["W_base"], torch.stack([F.normalize(p.mean(0), dim=-1) for p in sp_rg], 0)], 0)
        pa, wa = _decode_probs(F.softmax(12.0 * (rg["Z"] @ W_a.T), dim=1), nb)
        res["L1_M1_proto"] = evaluate_candidate(st, sup, "rg", pa, wa, "L1_M1_proto", device)

        p2, w2, _ = run_clean_open_bridge(
            rg["Z"], S_aug, rg["u_idx"], rg["unlab"], base_mask, base_y, sup_mask_t,
            st["base_pools"], sp_rg, st["W_base"], nb, nn_,
            pos_vs=pos_vs, y_vs=y_vs, n_u_orig=n_u_orig,
            open_mode="none", lam_prox=1.2, lam_unk=0.0,
        )
        res["L2_closed_bridge_vsup"] = evaluate_candidate(st, sup, "rg", p2, w2, "L2_closed_bridge_vsup", device)

        p3, w3, _ = run_clean_open_bridge(
            rg["Z"], S_aug, rg["u_idx"], rg["unlab"], base_mask, base_y, sup_mask_t,
            st["base_pools"], sp_rg, st["W_base"], nb, nn_,
            pos_vs=pos_vs, y_vs=y_vs, n_u_orig=n_u_orig,
            open_mode="phi", shift_c=0.5, std_k=1.0, br_m0=8.0, lam_prox=1.2, lam_unk=0.35,
        )
        res["L3_clean_w2_vsup"] = evaluate_candidate(st, sup, "rg", p3, w3, "L3_clean_w2_vsup", device)
        out[f"{k_shot}shot"] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["scpp", "sc200"])
    ap.add_argument("--shots", default="5,1")
    ap.add_argument("--regis-seed", type=int, default=10)
    ap.add_argument("--export-pt", default="")
    ap.add_argument("--open-mode", default="phi", choices=["phi", "none", "proto"])
    ap.add_argument("--shift-c", type=float, default=0.5)
    ap.add_argument("--std-k", type=float, default=1.0)
    ap.add_argument("--br-m0", type=float, default=8.0)
    ap.add_argument("--lam-prox", type=float, default=1.2)
    ap.add_argument("--lam-unk", type=float, default=0.35)
    ap.add_argument("--use-final-diff", action="store_true")
    ap.add_argument("--level", default="rg", choices=["rg", "sp"])
    ap.add_argument("--no-whiten", action="store_true")
    ap.add_argument("--no-vsup", action="store_true", help="Disable Probe-3 virtual support nodes (ablation only)")
    ap.add_argument("--save-meta128", action="store_true", help="Also export aligned dec2 frozen whitening A_2 and bridged prototypes W_2 (.meta128.pt)")
    ap.add_argument("--n-rounds", type=int, default=2)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--data-root", default="")
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--pack-path", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    if args.dataset == "scpp":
        dr = args.data_root or "/data/jinhan/data/ScanNetpp"
        cd = args.cache_dir or "/data/jinhan/exp/20261213_gfs_std_scpp/cache"
        pp = args.pack_path or "/data/jinhan/exp/20261213_gfs_std_scpp/packs/scpp_semgeom_t65.pt"
        ck = args.ckpt or "/data/jinhan/weights/scannetpp_ptv3_bk/model_best.pth"
        st = build_dataset_state("scpp", dr, cd, pp, device)
    else:
        dr = args.data_root or "/data/jinhan/data/scannet200_gfs"
        cd = args.cache_dir or "/data/jinhan/sc200_cache"
        pp = args.pack_path or "/data/jinhan/sc200_packs/sc200_semgeom_t65.pt"
        ck = args.ckpt or "/data/jinhan/weights/scannet200_ptv3_bk/model_best.pth"
        st = build_dataset_state("sc200", dr, cd, pp, device)

    if args.export_pt:
        ks = [int(x.strip()) for x in args.shots.split(",")]
        pts = [x.strip() for x in args.export_pt.split(",")]
        assert len(pts) == len(ks) or len(pts) == 1, f"Mismatch --shots ({ks}) vs --export-pt ({pts})"
        ev_map = {}
        for k, out_pt in zip(ks[: len(pts)], pts):
            ev_map[f"{k}shot"] = export_pt(
                st, k, args.regis_seed, args.open_mode, args.lam_prox, args.lam_unk,
                args.shift_c, args.std_k, args.br_m0, args.use_final_diff, out_pt, device,
                level=args.level, no_whiten=args.no_whiten, n_rounds=args.n_rounds,
                use_vsup=(not args.no_vsup), ckpt_path=ck, save_meta128=args.save_meta128,
            )
        if args.out_json:
            out_parent = os.path.dirname(args.out_json)
            if out_parent:
                os.makedirs(out_parent, exist_ok=True)
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump({args.dataset: ev_map}, f, indent=2)
            print(f"[SAVED] {args.out_json}", flush=True)
        return

    shots = [int(x.strip()) for x in args.shots.split(",")]
    res = {args.dataset: run_benchmark(st, shots, args.regis_seed, ck, device)}
    if args.out_json:
        out_parent = os.path.dirname(args.out_json)
        if out_parent:
            os.makedirs(out_parent, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"\n[SAVED] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
