"""Strict single-factor offline comparison of two unified (K+1) background-competition
alternatives (Plan A & Plan B) against the current eb_tmm + base_q10 L_unk baseline.

Reuses the exact frozen Stage-1 features Z (level='rg'), whitening A, mpos_sp_crop support pools,
cross-scene mutual-kNN graph S10, and Stage-2-isomorphic 80/20 room-split evaluator without touching
any existing pipeline files.

Plan A: Per-class minimal-volume threshold tau_k = tau_0 + delta_k (bg logit = 0), strictly convex
        Step-0 initialization, full-batch deterministic 2-round alternating updates.
Plan B: Explicit M-prototype spherical background bank U (B_max and B_lse), safe far-50% spherical
        K-means initialization, full-batch deterministic 2-round alternating updates.
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from ws_ss_fs3d.core.paths import setup_sys_path

setup_sys_path()

from ws_ss_fs3d.std_gfs.mpos_support import extract_exact_mpos_support_pools  # noqa: E402
from ws_ss_fs3d.std_gfs.scannet200_probe import load_sc200_regis  # noqa: E402
from ws_ss_fs3d.std_gfs.scannetpp_probe import build_cross_scene_mutual_knn, load_regis_support  # noqa: E402
from ws_ss_fs3d.std_gfs.unified_bridge_clean import (  # noqa: E402
    build_clean_open_probs,
    run_clean_open_bridge,
    support_clamped_open_diffuse,
)
from ws_ss_fs3d.std_gfs.unified_bridge_probe import build_dataset_state, evaluate_candidate  # noqa: E402
from ws_ss_fs3d.std_gfs.unified_bridge_sweep import (  # noqa: E402
    decode_single_clean,
    extract_pure_unweighted_pools,
)


def _pack_labeled_pools(base_pools: list, sup_pools: list, device: torch.device):
    """Packs all K labeled pools into a single deterministic full-batch tensor with exact 1/(K*|D_k|) weights."""
    nb = len(base_pools)
    nn_ = len(sup_pools)
    K = nb + nn_
    xs, ys, ws = [], [], []
    for b, pl in enumerate(base_pools):
        n_b = int(pl.shape[0])
        if n_b == 0:
            continue
        xs.append(pl.float().to(device))
        ys.append(torch.full((n_b,), b, dtype=torch.long, device=device))
        ws.append(torch.full((n_b,), 1.0 / float(K * n_b), dtype=torch.float32, device=device))
    for c, pl in enumerate(sup_pools):
        n_c = int(pl.shape[0])
        if n_c == 0:
            continue
        xs.append(pl.float().to(device))
        ys.append(torch.full((n_c,), nb + c, dtype=torch.long, device=device))
        ws.append(torch.full((n_c,), 1.0 / float(K * n_c), dtype=torch.float32, device=device))
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0), torch.cat(ws, dim=0)


@torch.no_grad()
def _weighted_auroc(score: np.ndarray, w_pos: np.ndarray, w_neg: np.ndarray) -> float:
    order = np.argsort(-score)
    tp = np.cumsum(w_pos[order])
    fp = np.cumsum(w_neg[order])
    if tp[-1] <= 0.0 or fp[-1] <= 0.0:
        return 0.5
    return float(np.trapezoid(tp / tp[-1], fp / fp[-1]))


@torch.no_grad()
def _compute_full_diagnostics(
    st: dict,
    sup: dict,
    P_r0: torch.Tensor,
    P_fin: torch.Tensor,
    tag: str,
    device: torch.device,
    extra: dict = None,
) -> dict:
    """Computes all 4 required diagnostic groups identically across Baseline, Plan A, and Plan B."""
    lv, slv = st["rg"], sup["rg"]
    nb, nn_ = st["num_base"], st["num_novel"]
    K = nb + nn_
    unlab_np = (lv["base"] < 0) & (~slv["mask"])

    p_raw, w_raw = decode_single_clean(P_fin, nb, nn_)
    p_clean = np.where(unlab_np, p_raw, -1).astype(np.int32)
    w_clean = np.where(unlab_np & (p_clean >= 0), w_raw, 0.0).astype(np.float32)

    # 1. Standard PL metrics (bit-exact with evaluate_candidate)
    ev = evaluate_candidate(st, sup, "rg", p_clean, w_clean, tag, device)

    # 2. Full-point precision & R0 -> R2 bucket breakdown
    gt = lv["gt"].astype(np.float64)  # (N, K+1): 0..nb-1 Base, nb..K-1 Novel, K Bg/Clutter
    P_r0_np = P_r0.detach().cpu().numpy().astype(np.float64)
    P_fin_np = P_fin.detach().cpu().numpy().astype(np.float64)
    r0_cm = P_r0_np.argmax(axis=1)

    act = unlab_np & (p_clean >= 0) & (w_clean > 0.0)
    act_idx = np.nonzero(act)[0]
    if act_idx.size > 0:
        tot_all = float(gt[act_idx].sum())
        tp_all = float(gt[act_idx, nb + p_clean[act_idx]].sum())
        in_all = float(gt[act_idx, :K].sum())
        p_all = 100.0 * tp_all / max(tot_all, 1.0)
        p_in = 100.0 * tp_all / max(in_all, 1.0)
    else:
        tot_all, p_all, p_in = 0.0, 0.0, 0.0

    r2_c = nb + p_clean
    m_B = act & (r0_cm == r2_c)
    m_Cb = act & (r0_cm != r2_c) & (r0_cm < nb)
    m_Cu = act & (r0_cm != r2_c) & (r0_cm == K)
    m_Co = act & (r0_cm != r2_c) & (r0_cm >= nb) & (r0_cm < K)

    def _bucket_stats(mask: np.ndarray) -> dict:
        ii = np.nonzero(mask)[0]
        if ii.size == 0 or tot_all <= 0.0:
            return dict(n_rg=0, pts_pct=0.0, p_all=0.0, p_in=0.0)
        tot = float(gt[ii].sum())
        tp = float(gt[ii, nb + p_clean[ii]].sum())
        in_ = float(gt[ii, :K].sum())
        return dict(
            n_rg=int(ii.size),
            pts_pct=round(100.0 * tot / tot_all, 2),
            p_all=round(100.0 * tp / max(tot, 1.0), 2),
            p_in=round(100.0 * tp / max(in_, 1.0), 2),
        )

    b_stat = _bucket_stats(m_B)
    cb_stat = _bucket_stats(m_Cb)
    cu_stat = _bucket_stats(m_Cu)
    co_stat = _bucket_stats(m_Co)

    # 3. Background channel separation on all unlabeled non-support regions (voxel-weighted & point-weighted)
    gt_u = gt[unlab_np]
    P_u = P_fin_np[unlab_np]
    p_bg_u = P_u[:, K]
    cm_u = P_u.argmax(axis=1)
    pts_tot_u = np.maximum(gt_u.sum(axis=1), 1.0)
    vox_u = lv["vox"][unlab_np].astype(np.float64)
    # Voxel-weighted class fractions inside each region (proportional to region voxel count)
    vox_nov_u = vox_u * (gt_u[:, nb:K].sum(axis=1) / pts_tot_u)
    vox_bg_u = vox_u * (gt_u[:, K] / pts_tot_u)
    vox_base_u = vox_u * (gt_u[:, :nb].sum(axis=1) / pts_tot_u)

    auroc_bg_nov_vox = _weighted_auroc(p_bg_u, vox_bg_u, vox_nov_u)
    auroc_bg_base_vox = _weighted_auroc(p_bg_u, vox_bg_u, vox_base_u)
    auroc_bg_nov_pts = _weighted_auroc(p_bg_u, gt_u[:, K], gt_u[:, nb:K].sum(axis=1))
    bg_nov_loss_vox = 100.0 * float(vox_nov_u[cm_u == K].sum()) / max(float(vox_nov_u.sum()), 1.0)
    bg_nov_loss_pts = 100.0 * float(gt_u[cm_u == K, nb:K].sum()) / max(float(gt_u[:, nb:K].sum()), 1.0)
    bg_pool_pct = 100.0 * float(vox_u[cm_u == K].sum()) / max(float(vox_u.sum()), 1.0)

    out = dict(
        tag=tag,
        ev=ev,
        p_all=round(p_all, 2),
        p_in=round(p_in, 2),
        buckets=dict(B=b_stat, C_from_Base=cb_stat, C_from_Unk=cu_stat, C_from_ONov=co_stat),
        bg_diag=dict(
            auroc_bg_nov_vox=round(auroc_bg_nov_vox, 4),
            auroc_bg_base_vox=round(auroc_bg_base_vox, 4),
            auroc_bg_nov_pts=round(auroc_bg_nov_pts, 4),
            bg_nov_loss_vox=round(bg_nov_loss_vox, 2),
            bg_nov_loss_pts=round(bg_nov_loss_pts, 2),
            bg_pool_pct=round(bg_pool_pct, 2),
        ),
        health=(extra or {}),
    )

    h_str = ""
    if extra:
        if "tau0" in extra:
            h_str = (
                f" | tau0={extra['tau0']:.2f} "
                f"B={extra['tau_base_mean']:.2f}±{extra['tau_base_std']:.2f} "
                f"N={extra['tau_nov_mean']:.2f}±{extra['tau_nov_std']:.2f}"
            )
        elif "max_cos_ref" in extra:
            h_str = f" | maxCos(ref={extra['max_cos_ref']:.3f}, fin={extra['max_cos_fin']:.3f})"
    print(
        f"    -> P_all={p_all:5.2f}% P_in={p_in:5.2f}% | "
        f"B({b_stat['pts_pct']:4.1f}%,Pa={b_stat['p_all']:4.1f}) "
        f"Cb({cb_stat['pts_pct']:4.1f}%,Pa={cb_stat['p_all']:4.1f},Pi={cb_stat['p_in']:4.1f}) "
        f"Cu({cu_stat['pts_pct']:4.1f}%,Pa={cu_stat['p_all']:4.1f}) | "
        f"AUC(Bg/N)={auroc_bg_nov_vox:.4f} AUC(Bg/B)={auroc_bg_base_vox:.4f} "
        f"BgNLoss={bg_nov_loss_vox:5.1f}%{h_str}",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Baseline: current eb_tmm + base_q10 L_unk (strictly reusing unified_bridge_clean)
# ---------------------------------------------------------------------------

def run_baseline_eb_tmm(
    st: dict,
    sup: dict,
    sup_pools: list,
    S_use,
    u_idx: torch.Tensor,
    sup_u_pos: torch.Tensor,
    sup_u_y: torch.Tensor,
    device: torch.device,
    lam_prox: float = 1.2,
    lam_unk: float = 0.35,
    scale: float = 12.0,
    n_rounds: int = 2,
):
    nb, nn_ = st["num_base"], st["num_novel"]
    K = nb + nn_
    lv = st["rg"]
    Z = lv["Z"]
    base_mask = torch.from_numpy(lv["base"] >= 0).to(device)
    base_y = torch.from_numpy(lv["base"][lv["base"] >= 0].astype(np.int64)).to(device)
    sup_mask_t = torch.from_numpy(sup["rg"]["mask"]).to(device)
    W_nov_sup = torch.stack([F.normalize(p.mean(0), dim=-1) for p in sup_pools], dim=0)
    W_ref = torch.cat([st["W_base"], W_nov_sup], dim=0).detach()

    with torch.no_grad():
        P_r0 = build_clean_open_probs(
            Z, W_ref, torch.zeros(K, device=device), base_mask, base_y,
            lv["unlab"], sup_mask_t, open_mode="eb_tmm", scale=scale, use_bias=False,
        )
    _, _, (W_e, b_e) = run_clean_open_bridge(
        Z, S_use, u_idx, lv["unlab"], base_mask, base_y, sup_mask_t, sup_u_pos, sup_u_y,
        st["base_pools"], sup_pools, st["W_base"], nb, nn_,
        open_mode="eb_tmm", lam_prox=lam_prox, lam_unk=lam_unk, unk_mode="all",
        pos_c1=False, use_final_diff=False, n_rounds=n_rounds, scale=scale,
    )
    with torch.no_grad():
        P_fin = build_clean_open_probs(
            Z, W_e, b_e, base_mask, base_y, lv["unlab"], sup_mask_t,
            open_mode="eb_tmm", scale=scale, use_bias=False,
        )
    return P_r0, P_fin


# ---------------------------------------------------------------------------
# Plan A: Per-Class Minimal-Volume Threshold + Unified Alternating Optimization
# ---------------------------------------------------------------------------

def _plan_a_log_probs(X: torch.Tensor, Wn: torch.Tensor, tau: torch.Tensor, beta: float) -> torch.Tensor:
    lg_k = beta * (X @ Wn.T) - tau.unsqueeze(0)
    zeros = torch.zeros((X.shape[0], 1), device=X.device, dtype=lg_k.dtype)
    return F.log_softmax(torch.cat([lg_k, zeros], dim=1), dim=1)


def run_plan_a(
    Z: torch.Tensor,
    S_use,
    u_idx: torch.Tensor,
    unlab_t: torch.Tensor,
    sup_mask_t: torch.Tensor,
    sup_u_pos: torch.Tensor,
    sup_u_y: torch.Tensor,
    Z_lab: torch.Tensor,
    y_lab: torch.Tensor,
    w_lab: torch.Tensor,
    W_ref: torch.Tensor,
    nb: int,
    nn_: int,
    k_shot: int,
    gamma: float,
    lam_bg: float,
    eta_mode: str,
    lam_prox: float = 1.0,
    rho_br: float = 0.5,
    m0: float = 8.0,
    beta: float = 12.0,
    n_rounds: int = 2,
    init_steps: int = 80,
    update_steps: int = 100,
):
    dev = Z.device
    K = nb + nn_
    u_cand = unlab_t & (~sup_mask_t)
    Z_u = Z[u_cand]

    if eta_mode == "const":
        eta_vec = torch.full((K,), 0.2, device=dev, dtype=torch.float32)
    elif eta_mode == "shot":
        eta_vec = torch.cat([
            torch.full((nb,), 0.05, device=dev, dtype=torch.float32),
            torch.full((nn_,), 0.5 / float(k_shot), device=dev, dtype=torch.float32),
        ], dim=0)
    else:
        raise ValueError(f"Unknown eta_mode={eta_mode}")

    # Step 0: Strictly convex initialization of (tau_0, delta) with W = W_ref fixed
    tau0 = torch.tensor(8.0, device=dev, dtype=torch.float32, requires_grad=True)
    delta = torch.zeros(K, device=dev, dtype=torch.float32, requires_grad=True)
    with torch.no_grad():
        s_lab_ref = beta * (Z_lab @ W_ref.T)
        zeros_lab = torch.zeros((Z_lab.shape[0], 1), device=dev, dtype=torch.float32)
    opt_init = torch.optim.Adam([tau0, delta], lr=0.05)
    for _ in range(init_steps):
        tau = tau0 + delta
        lg = torch.cat([s_lab_ref - tau.unsqueeze(0), zeros_lab], dim=1)
        log_p = F.log_softmax(lg, dim=1)
        nll = -log_p[torch.arange(Z_lab.shape[0], device=dev), y_lab]
        l_label = (nll * w_lab).sum()
        l_reg = (-float(gamma) * tau + 0.5 * eta_vec * delta.pow(2)).mean()
        loss = l_label + l_reg
        opt_init.zero_grad()
        loss.backward()
        opt_init.step()

    tau0_cur = tau0.detach().clone()
    delta_cur = delta.detach().clone()
    W_cur = W_ref.detach().clone()

    with torch.no_grad():
        P_r0 = _plan_a_log_probs(Z, W_cur, tau0_cur + delta_cur, beta).exp()

    lab_arange = torch.arange(Z_lab.shape[0], device=dev)

    # T=2 alternating rounds (deterministic full-batch)
    for _ in range(n_rounds):
        with torch.no_grad():
            P0 = _plan_a_log_probs(Z, W_cur, tau0_cur + delta_cur, beta).exp()
            Q = support_clamped_open_diffuse(S_use, P0, u_idx, sup_u_pos, sup_u_y, alpha=0.80, iters=20)
            Q_u = Q[u_cand]
            q_nov = Q_u[:, nb:K]
            q_bg = Q_u[:, K]
            q_nov_sum = q_nov.sum(dim=0) + float(m0)
            q_bg_sum = q_bg.sum() + 1e-6

        W = W_cur.clone().detach().requires_grad_(True)
        t0_p = tau0_cur.clone().detach().requires_grad_(True)
        d_p = delta_cur.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([W, t0_p, d_p], lr=0.03)
        for _ in range(update_steps):
            Wn = F.normalize(W, dim=-1)
            tau = t0_p + d_p
            # Labeled class-balanced (K+1)-way CE
            log_p_lab = _plan_a_log_probs(Z_lab, Wn, tau, beta)
            l_label = (-log_p_lab[lab_arange, y_lab] * w_lab).sum()
            # Unlabeled soft-probability alignment (no hard argmax split)
            log_p_u = _plan_a_log_probs(Z_u, Wn, tau, beta)
            l_br = (float(rho_br) / float(K)) * (((-log_p_u[:, nb:K]) * q_nov).sum(dim=0) / q_nov_sum).sum()
            l_bg = float(lam_bg) * (((-log_p_u[:, K]) * q_bg).sum() / q_bg_sum)
            # Spherical proximal + volume/shrinkage regularization
            l_prox = float(lam_prox) * (1.0 - (Wn * W_ref).sum(dim=-1)).mean()
            l_tau = (-float(gamma) * tau + 0.5 * eta_vec * d_p.pow(2)).mean()
            loss = l_label + l_br + l_bg + l_prox + l_tau
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                W.copy_(F.normalize(W, dim=-1))

        W_cur = F.normalize(W.detach(), dim=-1)
        tau0_cur = t0_p.detach()
        delta_cur = d_p.detach()

    with torch.no_grad():
        tau_fin = tau0_cur + delta_cur
        P_fin = _plan_a_log_probs(Z, W_cur, tau_fin, beta).exp()
        tb = tau_fin[:nb]
        tn = tau_fin[nb:]
        health = dict(
            tau0=round(float(tau0_cur.item()), 3),
            tau_base_mean=round(float(tb.mean().item()), 3),
            tau_base_std=round(float(tb.std(unbiased=False).item()), 3),
            tau_nov_mean=round(float(tn.mean().item()), 3),
            tau_nov_std=round(float(tn.std(unbiased=False).item()), 3),
            tau_nov_min=round(float(tn.min().item()), 3),
            tau_nov_max=round(float(tn.max().item()), 3),
        )
    return P_r0, P_fin, health


# ---------------------------------------------------------------------------
# Plan B: Explicit Spherical Background Prototype Bank (K+M Unified Competition)
# ---------------------------------------------------------------------------

@torch.no_grad()
def init_far_spherical_kmeans(Z_u: torch.Tensor, W_ref: torch.Tensor, M: int, iters: int = 20, seed: int = 42) -> torch.Tensor:
    """Deterministic spherical K-means on the bottom-50% unlabeled regions furthest from W_ref."""
    dev = Z_u.device
    s_max = (Z_u @ W_ref.T).max(dim=1).values
    med = torch.median(s_max)
    U_far = Z_u[s_max <= med]
    n_far, d = U_far.shape
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(n_far, generator=gen)[:M].to(dev)
    C_cur = F.normalize(U_far[perm].clone(), dim=-1)

    chunk = 65536
    for _ in range(iters):
        assign = torch.empty(n_far, dtype=torch.long, device=dev)
        max_s = torch.empty(n_far, dtype=torch.float32, device=dev)
        for st_i in range(0, n_far, chunk):
            ed_i = min(st_i + chunk, n_far)
            sim = U_far[st_i:ed_i] @ C_cur.T
            ms, idx = sim.max(dim=1)
            assign[st_i:ed_i] = idx
            max_s[st_i:ed_i] = ms
        C_new = torch.zeros((M, d), device=dev, dtype=torch.float32)
        C_new.index_add_(0, assign, U_far)
        norms = C_new.norm(dim=1)
        empty = norms < 1e-6
        if empty.any():
            n_emp = int(empty.sum().item())
            worst = torch.topk(-max_s, k=n_emp).indices
            C_new[empty] = U_far[worst]
        C_cur = F.normalize(C_new, dim=-1)
    return C_cur


def _plan_b_log_probs(X: torch.Tensor, Wn: torch.Tensor, Un: torch.Tensor, beta: float, agg: str) -> torch.Tensor:
    """Exact log-space (K+1)-dim probabilities for B_max and B_lse (identically equal to (K+M) softmax sum)."""
    lg_k = beta * (X @ Wn.T)
    lg_u = beta * (X @ Un.T)
    if agg == "B_max":
        lg_bg = lg_u.max(dim=1, keepdim=True).values
    elif agg == "B_lse":
        lg_bg = torch.logsumexp(lg_u, dim=1, keepdim=True)
    else:
        raise ValueError(f"Unknown agg={agg}")
    return F.log_softmax(torch.cat([lg_k, lg_bg], dim=1), dim=1)


def run_plan_b(
    Z: torch.Tensor,
    S_use,
    u_idx: torch.Tensor,
    unlab_t: torch.Tensor,
    sup_mask_t: torch.Tensor,
    sup_u_pos: torch.Tensor,
    sup_u_y: torch.Tensor,
    Z_lab: torch.Tensor,
    y_lab: torch.Tensor,
    w_lab: torch.Tensor,
    W_ref: torch.Tensor,
    U_init: torch.Tensor,
    nb: int,
    nn_: int,
    agg: str,
    lam_bg: float,
    lam_prox_bg: float,
    lam_prox: float = 1.0,
    rho_br: float = 0.5,
    m0: float = 8.0,
    beta: float = 12.0,
    n_rounds: int = 2,
    update_steps: int = 100,
):
    dev = Z.device
    K = nb + nn_
    u_cand = unlab_t & (~sup_mask_t)
    Z_u = Z[u_cand]
    lab_arange = torch.arange(Z_lab.shape[0], device=dev)

    W_cur = W_ref.detach().clone()
    U_cur = U_init.detach().clone()

    with torch.no_grad():
        P_r0 = _plan_b_log_probs(Z, W_cur, U_cur, beta, agg).exp()

    for _ in range(n_rounds):
        with torch.no_grad():
            P0 = _plan_b_log_probs(Z, W_cur, U_cur, beta, agg).exp()
            Q = support_clamped_open_diffuse(S_use, P0, u_idx, sup_u_pos, sup_u_y, alpha=0.80, iters=20)
            Q_u = Q[u_cand]
            q_nov = Q_u[:, nb:K]
            q_bg = Q_u[:, K]
            q_nov_sum = q_nov.sum(dim=0) + float(m0)
            q_bg_sum = q_bg.sum() + 1e-6

        W = W_cur.clone().detach().requires_grad_(True)
        U = U_cur.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([W, U], lr=0.03)
        for _ in range(update_steps):
            Wn = F.normalize(W, dim=-1)
            Un = F.normalize(U, dim=-1)
            log_p_lab = _plan_b_log_probs(Z_lab, Wn, Un, beta, agg)
            l_label = (-log_p_lab[lab_arange, y_lab] * w_lab).sum()

            log_p_u = _plan_b_log_probs(Z_u, Wn, Un, beta, agg)
            l_br = (float(rho_br) / float(K)) * (((-log_p_u[:, nb:K]) * q_nov).sum(dim=0) / q_nov_sum).sum()
            l_bg = float(lam_bg) * (((-log_p_u[:, K]) * q_bg).sum() / q_bg_sum)

            l_prox = float(lam_prox) * (1.0 - (Wn * W_ref).sum(dim=-1)).mean()
            loss = l_label + l_br + l_bg + l_prox
            if lam_prox_bg > 0.0:
                loss = loss + float(lam_prox_bg) * (1.0 - (Un * U_init).sum(dim=-1)).mean()

            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                W.copy_(F.normalize(W, dim=-1))
                U.copy_(F.normalize(U, dim=-1))

        W_cur = F.normalize(W.detach(), dim=-1)
        U_cur = F.normalize(U.detach(), dim=-1)

    with torch.no_grad():
        P_fin = _plan_b_log_probs(Z, W_cur, U_cur, beta, agg).exp()
        max_cos_init = float((W_ref[nb:] @ U_init.T).max().item())
        max_cos_ref = float((W_ref[nb:] @ U_cur.T).max().item())
        max_cos_fin = float((W_cur[nb:] @ U_cur.T).max().item())
        health = dict(
            M=int(U_cur.shape[0]),
            max_cos_init=round(max_cos_init, 4),
            max_cos_ref=round(max_cos_ref, 4),
            max_cos_fin=round(max_cos_fin, 4),
        )
    return P_r0, P_fin, health


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def run_for_shot(st: dict, ckpt_path: str, k_shot: int, regis_seed: int, device: torch.device, run_modes: str) -> dict:
    t0 = time.time()
    nb, nn_ = st["num_base"], st["num_novel"]
    lv = st["rg"]
    Z = lv["Z"]
    S10 = lv["S10"]
    u_idx = lv["u_idx"]
    unlab_t = lv["unlab"]

    print(f"\n==================== {st['dataset'].upper()} {k_shot}-shot (regis={regis_seed}) ====================", flush=True)
    sup = extract_pure_unweighted_pools(st, k_shot, regis_seed, device)
    mpos = extract_exact_mpos_support_pools(st, ckpt_path, k_shot, regis_seed, device)
    sup_pools = mpos["sp_crop_pools"]

    sup_mask_t = torch.from_numpy(sup["rg"]["mask"]).to(device)
    u_idx_np = u_idx.cpu().numpy()
    s_mask = sup["rg"]["mask"][u_idx_np]
    s_cls = sup["rg"]["cls"][u_idx_np]
    valid_s = s_mask & (s_cls >= 0)
    sup_u_pos = torch.from_numpy(np.nonzero(valid_s)[0]).long().to(device)
    sup_u_y = torch.from_numpy((nb + s_cls[valid_s]).astype(np.int64)).to(device)

    W_nov_sup = torch.stack([F.normalize(p.mean(0), dim=-1) for p in sup_pools], dim=0)
    W_ref = torch.cat([st["W_base"], W_nov_sup], dim=0).detach()
    Z_lab, y_lab, w_lab = _pack_labeled_pools(st["base_pools"], sup_pools, device)

    results = {}

    # 0. Exact P2 Baseline (eb_tmm + base_q10 L_unk)
    P_r0_base, P_fin_base = run_baseline_eb_tmm(
        st, sup, sup_pools, S10, u_idx, sup_u_pos, sup_u_y, device, lam_prox=1.2, lam_unk=0.35,
    )
    results["BASE_eb_tmm_lp1.2_lu0.35"] = _compute_full_diagnostics(
        st, sup, P_r0_base, P_fin_base, "BASE_eb_tmm", device,
    )

    # 1. Plan A Sweep (24 configs)
    if run_modes in ("all", "A"):
        print(f"\n--- Plan A Sweep ({st['dataset'].upper()} {k_shot}s) ---", flush=True)
        for eta_mode in ("const", "shot"):
            for gamma in (0.05, 0.10, 0.15, 0.20):
                for lam_bg in (0.3, 0.5, 1.0):
                    tag = f"A_{eta_mode}_g{gamma:.2f}_lb{lam_bg:.1f}"
                    P_r0, P_fin, health = run_plan_a(
                        Z, S10, u_idx, unlab_t, sup_mask_t, sup_u_pos, sup_u_y,
                        Z_lab, y_lab, w_lab, W_ref, nb, nn_, k_shot,
                        gamma=gamma, lam_bg=lam_bg, eta_mode=eta_mode,
                    )
                    results[tag] = _compute_full_diagnostics(st, sup, P_r0, P_fin, tag, device, extra=health)

    # 2. Plan B Sweep (48 configs)
    if run_modes in ("all", "B"):
        print(f"\n--- Plan B Sweep ({st['dataset'].upper()} {k_shot}s) ---", flush=True)
        Z_u = Z[unlab_t & (~sup_mask_t)]
        U_cache = {}
        for M in (16, 32, 64, 128):
            U_cache[M] = init_far_spherical_kmeans(Z_u, W_ref, M=M, iters=20, seed=42)
        for agg in ("B_max", "B_lse"):
            for M in (16, 32, 64, 128):
                for lam_bg in (0.3, 0.5, 1.0):
                    for lam_pbg in (0.0, 0.2):
                        tag = f"{agg}_M{M}_lb{lam_bg:.1f}_pbg{lam_pbg:.1f}"
                        P_r0, P_fin, health = run_plan_b(
                            Z, S10, u_idx, unlab_t, sup_mask_t, sup_u_pos, sup_u_y,
                            Z_lab, y_lab, w_lab, W_ref, U_cache[M], nb, nn_,
                            agg=agg, lam_bg=lam_bg, lam_prox_bg=lam_pbg,
                        )
                        results[tag] = _compute_full_diagnostics(st, sup, P_r0, P_fin, tag, device, extra=health)

    print(f"[SHOT_DONE {st['dataset'].upper()} {k_shot}s] {len(results)} configs in {time.time()-t0:.1f}s", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["scpp", "sc200"])
    ap.add_argument("--shots", default="5,1")
    ap.add_argument("--regis-seed", type=int, default=10)
    ap.add_argument("--modes", default="all", choices=["all", "A", "B"])
    ap.add_argument("--data-root", default="")
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--pack-path", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    if args.dataset == "scpp":
        dr = args.data_root or "/data/jinhan/data/ScanNetpp"
        cd = args.cache_dir or "/data/jinhan/exp/20261213_gfs_std_scpp/cache"
        pp = args.pack_path or "/data/jinhan/exp/20261213_gfs_std_scpp/packs/scpp_semgeom_t65.pt"
        ck = args.ckpt or "/data/jinhan/weights/scannetpp_ptv3_bk/model_best.pth"
    else:
        dr = args.data_root or "/data/jinhan/data/scannet200_gfs"
        cd = args.cache_dir or "/data/jinhan/sc200_cache"
        pp = args.pack_path or "/data/jinhan/sc200_packs/sc200_semgeom_t65.pt"
        ck = args.ckpt or "/data/jinhan/weights/scannet200_ptv3_bk/model_best.pth"

    st = build_dataset_state(args.dataset, dr, cd, pp, device)
    all_out = dict(dataset=args.dataset, regis_seed=args.regis_seed, shots={})
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)

    for k_shot in [int(x.strip()) for x in args.shots.split(",")]:
        all_out["shots"][f"{k_shot}s"] = run_for_shot(st, ck, k_shot, args.regis_seed, device, args.modes)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(all_out, f, indent=2)
        print(f"[CHECKPOINT_SAVED] {args.out_json} (after {k_shot}s)", flush=True)

    print(f"\n[ALL_DONE] Saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
