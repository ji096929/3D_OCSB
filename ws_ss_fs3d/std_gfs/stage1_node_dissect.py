"""Task-1 offline 6-node (7-variant) structural dissection on the locked clean Stage-1 base.

Evaluates on all 4 regimes (SCPP 5s/1s, SC200 5s/1s, regis_seed=10) under identical locked clean base:
  192d (dec0+dec2) + Base within-class whitening A + M1 regions + mpos_sp_crop + vsup graph
  + Phi(-(z+0.5)) left-tail open rejection + deterministic full-batch w^2 update (br_m0=8, std_k=1.0).

Nodes:
  1. N1_R0_diff     : n_rounds=0, use_final_diff=True  (1 vsup diffusion only, 0 prototype updates)
  2. N2a_R1_nd      : n_rounds=1, use_final_diff=False (true single-pass: 1 diffusion -> 1 update -> decode)
  3. N2b_Calib_Diff : true single-pass reversed (1 no-bridge calibration on Base+Support+P_r0 unk -> 1 vsup diffusion -> decode)
  4. N3_R1_df       : n_rounds=1, use_final_diff=True  (1 diffusion -> 1 update -> 1 diffusion -> decode)
  5. N4_R2_nd       : n_rounds=2, use_final_diff=False (current locked main baseline)
  6. N5_R3_nd       : n_rounds=3, use_final_diff=False (convergence check round 3)
  7. N5_R4_nd       : n_rounds=4, use_final_diff=False (convergence check round 4)

Logs screening metrics (PrHM, raw_mIoU, wPin, act%, t25, dead, P_all, P_in), R0-relative bucket breakdown
(B / C_from_Base / C_from_Unk), and inter-round prototype/pseudo-label convergence statistics.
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

from ws_ss_fs3d.std_gfs.bridge_state import (  # noqa: E402
    build_dataset_state,
    decode_single_clean,
    evaluate_candidate,
    extract_pure_unweighted_pools,
)
from ws_ss_fs3d.std_gfs.mpos_support import extract_exact_mpos_support_pools  # noqa: E402
from ws_ss_fs3d.std_gfs.unified_bridge_clean import (  # noqa: E402
    _deterministic_prototype_update,
    _pack_labeled_tensors,
    build_clean_open_probs,
    build_virtual_support_graph,
    virtual_support_open_diffuse,
)


def _calibrate_supervised_closed(
    Z_lab: torch.Tensor,
    y_lab: torch.Tensor,
    cls_counts: torch.Tensor,
    W_ref: torch.Tensor,
    nb: int,
    nn_: int,
    *,
    lam_prox: float = 1.2,
    scale: float = 12.0,
    update_steps: int = 100,
) -> torch.Tensor:
    """Step-1 of N2c: closed-set discriminative calibration strictly on Base + exact Support (no unlabeled, no lam_unk)."""
    K = nb + nn_
    w_lab = 1.0 / (float(K) * cls_counts[y_lab])
    W = W_ref.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([W], lr=0.03)
    for _ in range(update_steps):
        Wn = F.normalize(W, dim=-1)
        loss = (F.cross_entropy(scale * (Z_lab @ Wn.T), y_lab, reduction="none") * w_lab).sum()
        if lam_prox > 0.0:
            loss = loss + float(lam_prox) * (1.0 - (Wn * W_ref).sum(dim=-1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            W.copy_(F.normalize(W, dim=-1))
    return F.normalize(W.detach(), dim=-1)


def _calibrate_no_bridge(
    Z: torch.Tensor,
    Z_u: torch.Tensor,
    u_cand: torch.Tensor,
    P_r0: torch.Tensor,
    base_mask: torch.Tensor,
    base_y: torch.Tensor,
    Z_lab: torch.Tensor,
    y_lab: torch.Tensor,
    cls_counts: torch.Tensor,
    W_ref: torch.Tensor,
    nb: int,
    nn_: int,
    *,
    std_k: float = 1.0,
    lam_prox: float = 1.2,
    lam_unk: float = 0.35,
    scale: float = 12.0,
    update_steps: int = 100,
) -> torch.Tensor:
    """Single-pass calibration using ONLY Base + exact Support + P_r0 unknown suppression (zero bridge pool)."""
    dev = Z.device
    K = nb + nn_
    with torch.no_grad():
        b_cos = (Z[base_mask] * W_ref[base_y]).sum(dim=-1)
        mu_b = float(b_cos.mean().item())
        sig_b = float(b_cos.std(unbiased=False).item())
        s_unk_val = float(scale * (mu_b - float(std_k) * sig_b))

        P_u = P_r0[u_cand]
        cm_u = P_u.argmax(dim=1)
        Z_unk = w_unk = None
        if lam_unk > 0.0:
            u_unk_mask = cm_u == K
            if u_unk_mask.any():
                Z_unk = Z_u[u_unk_mask]
                w_unk = P_u[u_unk_mask, K].clamp(1e-4, 1.0).pow(2.0)
                w_unk = w_unk / w_unk.sum().clamp_min(1e-6)

        w_lab = 1.0 / (float(K) * cls_counts[y_lab])

    W = W_ref.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([W], lr=0.03)
    for _ in range(update_steps):
        Wn = F.normalize(W, dim=-1)
        loss = (F.cross_entropy(scale * (Z_lab @ Wn.T), y_lab, reduction="none") * w_lab).sum()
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


def compute_precision_and_buckets(
    st: dict,
    sup: dict,
    p_pred: np.ndarray,
    w_pred: np.ndarray,
    r0_raw: np.ndarray,
) -> dict:
    """Computes unweighted point-level P_all, P_in, and R0-relative B / C_from_Base / C_from_Unk bucket stats."""
    lv = st["rg"]
    slv = sup["rg"]
    nb, nn_ = st["num_base"], st["num_novel"]
    C = nb + nn_
    gt_mat = lv["gt"]
    unlab_np = (lv["base"] < 0) & (~slv["mask"])
    act = unlab_np & (p_pred >= 0) & (w_pred > 0.0)

    n_act_reg = int(act.sum())
    if n_act_reg == 0:
        empty_b = dict(reg_pct=0.0, pts_pct=0.0, p_all=0.0, p_in=0.0, n_reg=0)
        return dict(
            p_all=0.0,
            p_in=0.0,
            buckets=dict(B=empty_b, C_from_Base=empty_b, C_from_Unk=empty_b, C_from_OtherNov=empty_b),
        )

    act_idx = np.nonzero(act)[0]
    pred_cls = nb + p_pred[act_idx]
    gt_sub = gt_mat[act_idx]
    tot_pts_vec = gt_sub.sum(axis=1).astype(np.float64)
    in_pts_vec = gt_sub[:, :C].sum(axis=1).astype(np.float64)
    tp_pts_vec = gt_sub[np.arange(n_act_reg), pred_cls].astype(np.float64)

    tot_pts_all = float(tot_pts_vec.sum())
    in_pts_all = float(in_pts_vec.sum())
    tp_pts_all = float(tp_pts_vec.sum())
    p_all = 100.0 * tp_pts_all / max(tot_pts_all, 1.0)
    p_in = 100.0 * tp_pts_all / max(in_pts_all, 1.0)

    r0_sub = r0_raw[act_idx]
    m_B = r0_sub == pred_cls
    m_Cbase = r0_sub < nb
    m_Cunk = r0_sub == C
    m_Coth = (r0_sub >= nb) & (r0_sub < C) & (r0_sub != pred_cls)

    buckets = {}
    for bname, bm in [
        ("B", m_B),
        ("C_from_Base", m_Cbase),
        ("C_from_Unk", m_Cunk),
        ("C_from_OtherNov", m_Coth),
    ]:
        n_b = int(bm.sum())
        if n_b == 0:
            buckets[bname] = dict(reg_pct=0.0, pts_pct=0.0, p_all=0.0, p_in=0.0, n_reg=0)
        else:
            b_tot = float(tot_pts_vec[bm].sum())
            b_in = float(in_pts_vec[bm].sum())
            b_tp = float(tp_pts_vec[bm].sum())
            buckets[bname] = dict(
                n_reg=n_b,
                reg_pct=round(100.0 * n_b / float(n_act_reg), 1),
                pts_pct=round(100.0 * b_tot / max(tot_pts_all, 1.0), 1),
                p_all=round(100.0 * b_tp / max(b_tot, 1.0), 2),
                p_in=round(100.0 * b_tp / max(b_in, 1.0), 2),
            )
    return dict(p_all=round(p_all, 2), p_in=round(p_in, 2), buckets=buckets)


def compute_convergence(W_prev: torch.Tensor, W_cur: torch.Tensor, p_prev: np.ndarray, p_cur: np.ndarray, unlab_np: np.ndarray, nb: int) -> dict:
    """Computes prototype cosine delta and unlabeled pseudo-label change rates between consecutive rounds."""
    delta_vec = 1.0 - (W_cur * W_prev).sum(dim=-1)
    u_prev = p_prev[unlab_np]
    u_cur = p_cur[unlab_np]
    chg_all = float((u_prev != u_cur).mean()) * 100.0
    act_union = (u_prev >= 0) | (u_cur >= 0)
    chg_act = float((u_prev[act_union] != u_cur[act_union]).mean()) * 100.0 if act_union.any() else 0.0
    return dict(
        w_delta_all=round(float(delta_vec.mean().item()), 6),
        w_delta_base=round(float(delta_vec[:nb].mean().item()), 6),
        w_delta_nov=round(float(delta_vec[nb:].mean().item()), 6),
        pl_chg_unlab_pct=round(chg_all, 2),
        pl_chg_act_union_pct=round(chg_act, 2),
    )


def run_regime(st: dict, k_shot: int, regis_seed: int, ckpt_path: str, device: torch.device) -> dict:
    """Runs all 7 nodes sequentially on one (dataset, k_shot) regime."""
    nb, nn_ = st["num_base"], st["num_novel"]
    rg = st["rg"]
    Z = rg["Z"]
    base_mask = torch.from_numpy(rg["base"] >= 0).to(device)
    base_y = torch.from_numpy(rg["base"][rg["base"] >= 0].astype(np.int64)).to(device)
    sup = extract_pure_unweighted_pools(st, k_shot, regis_seed, device)
    sup_mask_t = torch.from_numpy(sup["rg"]["mask"]).to(device)
    unlab_np = (rg["base"] < 0) & (~sup["rg"]["mask"])

    mpos = extract_exact_mpos_support_pools(st, ckpt_path, k_shot, regis_seed, device, whiten=True)
    sup_pools = mpos["sp_crop_pools"]
    sup_rooms = mpos["sp_crop_rooms"]
    S_aug, pos_vs, y_vs, n_u_orig = build_virtual_support_graph(Z, rg, sup_pools, sup_rooms, nb, k=10, gamma=3.0)

    W_nov_sup = torch.stack([F.normalize(p.mean(0), dim=-1) for p in sup_pools], dim=0)
    W_ref = torch.cat([st["W_base"], W_nov_sup], dim=0).detach()
    Z_lab, y_lab, cls_counts = _pack_labeled_tensors(st["base_pools"], sup_pools, device)
    u_cand = rg["unlab"] & (~sup_mask_t)
    Z_u = Z[u_cand]

    def _diffuse(P_in: torch.Tensor) -> torch.Tensor:
        return virtual_support_open_diffuse(S_aug, P_in, rg["u_idx"], pos_vs, y_vs, n_u_orig, alpha=0.80, iters=20)

    def _open_probs(W_e: torch.Tensor) -> torch.Tensor:
        return build_clean_open_probs(Z, W_e, rg["unlab"], sup_mask_t, open_mode="phi", shift_c=0.5, scale=12.0)

    def _update(Q_in: torch.Tensor, W_init: torch.Tensor) -> torch.Tensor:
        return _deterministic_prototype_update(
            Z, Z_u, u_cand, Q_in, base_mask, base_y, Z_lab, y_lab, cls_counts, W_ref, W_init, nb, nn_,
            open_mode="phi", std_k=1.0, br_m0=8.0, lam_prox=1.2, lam_unk=0.35, scale=12.0, update_steps=100,
        )

    def _eval_node(tag: str, P_open: torch.Tensor, r0_raw: np.ndarray) -> tuple:
        p_out, w_out = decode_single_clean(P_open, nb, nn_)
        p_out = np.where(unlab_np, p_out, -1).astype(np.int32)
        w_out = np.where(unlab_np & (p_out >= 0), w_out, 0.0).astype(np.float32)
        ev = evaluate_candidate(st, sup, "rg", p_out, w_out, tag, device)
        pb = compute_precision_and_buckets(st, sup, p_out, w_out, r0_raw)
        ev.update(pb)
        b = pb["buckets"]
        print(
            f"    -> P_all={pb['p_all']:5.2f} P_in={pb['p_in']:5.2f} | "
            f"B:{b['B']['reg_pct']:4.1f}%r/{b['B']['pts_pct']:4.1f}%p(Pall={b['B']['p_all']:4.1f},Pin={b['B']['p_in']:4.1f}) "
            f"Cb:{b['C_from_Base']['reg_pct']:4.1f}%r/{b['C_from_Base']['pts_pct']:4.1f}%p(Pall={b['C_from_Base']['p_all']:4.1f},Pin={b['C_from_Base']['p_in']:4.1f}) "
            f"Cu:{b['C_from_Unk']['reg_pct']:4.1f}%r/{b['C_from_Unk']['pts_pct']:4.1f}%p(Pall={b['C_from_Unk']['p_all']:4.1f},Pin={b['C_from_Unk']['p_in']:4.1f})",
            flush=True,
        )
        return ev, p_out

    print(f"\n==================== TASK-1 7-NODE DISSECT: {st['dataset'].upper()} {k_shot}-shot (r{regis_seed}) ====================", flush=True)
    nodes = {}
    conv = {}

    # R0 open probabilities (reference for B / C_from_Base / C_from_Unk)
    P_r0 = _open_probs(W_ref)
    r0_raw = P_r0.argmax(dim=1).cpu().numpy()
    p_r0_dec, _ = decode_single_clean(P_r0, nb, nn_)
    p_r0_dec = np.where(unlab_np, p_r0_dec, -1).astype(np.int32)

    # Node 1: N1_R0_diff (1 diffusion, 0 updates)
    Q1 = _diffuse(P_r0)
    nodes["N1_R0_diff"], _ = _eval_node("N1_R0_diff", Q1, r0_raw)

    # Node 2b: N2b_Calib_Diff (true reversed single-pass: no-bridge calibration -> 1 diffusion)
    W_cal = _calibrate_no_bridge(
        Z, Z_u, u_cand, P_r0, base_mask, base_y, Z_lab, y_lab, cls_counts, W_ref, nb, nn_,
        std_k=1.0, lam_prox=1.2, lam_unk=0.35, scale=12.0, update_steps=100,
    )
    P_cal = _open_probs(W_cal)
    Q_cal = _diffuse(P_cal)
    nodes["N2b_Calib_Diff"], _ = _eval_node("N2b_Calib_Diff", Q_cal, r0_raw)

    # Round 1 update -> Node 2a (N2a_R1_nd) & Node 3 (N3_R1_df)
    W1 = _update(Q1, W_ref)
    P1 = _open_probs(W1)
    nodes["N2a_R1_nd"], p1_dec = _eval_node("N2a_R1_nd", P1, r0_raw)
    conv["R0_to_R1"] = compute_convergence(W_ref, W1, p_r0_dec, p1_dec, unlab_np, nb)

    Q2 = _diffuse(P1)
    nodes["N3_R1_df"], _ = _eval_node("N3_R1_df", Q2, r0_raw)

    # Round 2 update -> Node 4 (N4_R2_nd, current baseline)
    W2 = _update(Q2, W1)
    P2 = _open_probs(W2)
    nodes["N4_R2_nd"], p2_dec = _eval_node("N4_R2_nd", P2, r0_raw)
    conv["R1_to_R2"] = compute_convergence(W1, W2, p1_dec, p2_dec, unlab_np, nb)

    # Round 3 update -> Node 5 (N5_R3_nd)
    Q3 = _diffuse(P2)
    W3 = _update(Q3, W2)
    P3 = _open_probs(W3)
    nodes["N5_R3_nd"], p3_dec = _eval_node("N5_R3_nd", P3, r0_raw)
    conv["R2_to_R3"] = compute_convergence(W2, W3, p2_dec, p3_dec, unlab_np, nb)

    # Round 4 update -> Node 5 (N5_R4_nd)
    Q4 = _diffuse(P3)
    W4 = _update(Q4, W3)
    P4 = _open_probs(W4)
    nodes["N5_R4_nd"], p4_dec = _eval_node("N5_R4_nd", P4, r0_raw)
    conv["R3_to_R4"] = compute_convergence(W3, W4, p3_dec, p4_dec, unlab_np, nb)

    print("  [CONVERGENCE]", flush=True)
    for step_k, cval in conv.items():
        print(
            f"    {step_k}: mean(1-cos)={cval['w_delta_all']:.5f} (B={cval['w_delta_base']:.5f}, N={cval['w_delta_nov']:.5f}) | "
            f"PL_chg(unlab)={cval['pl_chg_unlab_pct']:.2f}% PL_chg(act_union)={cval['pl_chg_act_union_pct']:.2f}%",
            flush=True,
        )
    return dict(nodes=nodes, convergence=conv)


def run_regime_n2c(st: dict, k_shot: int, regis_seed: int, ckpt_path: str, device: torch.device) -> dict:
    """Runs strictly zero-loop single-pass N2c (Supervised Calib -> 1 vsup Diffusion -> 1 Open Bridged Update -> Decode)."""
    nb, nn_ = st["num_base"], st["num_novel"]
    rg = st["rg"]
    Z = rg["Z"]
    base_mask = torch.from_numpy(rg["base"] >= 0).to(device)
    base_y = torch.from_numpy(rg["base"][rg["base"] >= 0].astype(np.int64)).to(device)
    sup = extract_pure_unweighted_pools(st, k_shot, regis_seed, device)
    sup_mask_t = torch.from_numpy(sup["rg"]["mask"]).to(device)
    unlab_np = (rg["base"] < 0) & (~sup["rg"]["mask"])

    mpos = extract_exact_mpos_support_pools(st, ckpt_path, k_shot, regis_seed, device, whiten=True)
    sup_pools = mpos["sp_crop_pools"]
    sup_rooms = mpos["sp_crop_rooms"]
    S_aug, pos_vs, y_vs, n_u_orig = build_virtual_support_graph(Z, rg, sup_pools, sup_rooms, nb, k=10, gamma=3.0)

    W_nov_sup = torch.stack([F.normalize(p.mean(0), dim=-1) for p in sup_pools], dim=0)
    W_ref = torch.cat([st["W_base"], W_nov_sup], dim=0).detach()
    Z_lab, y_lab, cls_counts = _pack_labeled_tensors(st["base_pools"], sup_pools, device)
    u_cand = rg["unlab"] & (~sup_mask_t)
    Z_u = Z[u_cand]

    def _diffuse(P_in: torch.Tensor) -> torch.Tensor:
        return virtual_support_open_diffuse(S_aug, P_in, rg["u_idx"], pos_vs, y_vs, n_u_orig, alpha=0.80, iters=20)

    def _open_probs(W_e: torch.Tensor) -> torch.Tensor:
        return build_clean_open_probs(Z, W_e, rg["unlab"], sup_mask_t, open_mode="phi", shift_c=0.5, scale=12.0)

    def _eval_node(tag: str, P_open: torch.Tensor, r0_raw: np.ndarray) -> dict:
        p_out, w_out = decode_single_clean(P_open, nb, nn_)
        p_out = np.where(unlab_np, p_out, -1).astype(np.int32)
        w_out = np.where(unlab_np & (p_out >= 0), w_out, 0.0).astype(np.float32)
        ev = evaluate_candidate(st, sup, "rg", p_out, w_out, tag, device)
        pb = compute_precision_and_buckets(st, sup, p_out, w_out, r0_raw)
        ev.update(pb)
        b = pb["buckets"]
        print(
            f"    -> P_all={pb['p_all']:5.2f} P_in={pb['p_in']:5.2f} | "
            f"B:{b['B']['reg_pct']:4.1f}%r/{b['B']['pts_pct']:4.1f}%p(Pall={b['B']['p_all']:4.1f},Pin={b['B']['p_in']:4.1f}) "
            f"Cb:{b['C_from_Base']['reg_pct']:4.1f}%r/{b['C_from_Base']['pts_pct']:4.1f}%p(Pall={b['C_from_Base']['p_all']:4.1f},Pin={b['C_from_Base']['p_in']:4.1f}) "
            f"Cu:{b['C_from_Unk']['reg_pct']:4.1f}%r/{b['C_from_Unk']['pts_pct']:4.1f}%p(Pall={b['C_from_Unk']['p_all']:4.1f},Pin={b['C_from_Unk']['p_in']:4.1f})",
            flush=True,
        )
        return ev

    print(f"\n==================== N2c ZERO-LOOP DISSECT: {st['dataset'].upper()} {k_shot}-shot (r{regis_seed}) ====================", flush=True)
    P_r0 = _open_probs(W_ref)
    r0_raw = P_r0.argmax(dim=1).cpu().numpy()

    # Step 1: Supervised closed-set calibration on Base + Support ONLY (no unlabeled, no lam_unk)
    W_sup_cal = _calibrate_supervised_closed(Z_lab, y_lab, cls_counts, W_ref, nb, nn_, lam_prox=1.2, scale=12.0, update_steps=100)
    d_step1 = 1.0 - (W_sup_cal * W_ref).sum(dim=-1)

    # Step 2: Single virtual-support cross-scene diffusion
    P_cal = _open_probs(W_sup_cal)
    Q_bridge = _diffuse(P_cal)

    # Step 3a: Single open-set bridged finalization (init from W_sup_cal) -> direct prototype decode
    W_fin = _deterministic_prototype_update(
        Z, Z_u, u_cand, Q_bridge, base_mask, base_y, Z_lab, y_lab, cls_counts, W_ref, W_sup_cal, nb, nn_,
        open_mode="phi", std_k=1.0, br_m0=8.0, lam_prox=1.2, lam_unk=0.35, scale=12.0, update_steps=100,
    )
    P_fin = _open_probs(W_fin)
    ev_n2c = _eval_node("N2c_ZeroLoop", P_fin, r0_raw)

    # Step 3b (init sensitivity check): same Q_bridge, init from W_ref
    W_fin_ref = _deterministic_prototype_update(
        Z, Z_u, u_cand, Q_bridge, base_mask, base_y, Z_lab, y_lab, cls_counts, W_ref, W_ref, nb, nn_,
        open_mode="phi", std_k=1.0, br_m0=8.0, lam_prox=1.2, lam_unk=0.35, scale=12.0, update_steps=100,
    )
    P_fin_ref = _open_probs(W_fin_ref)
    ev_n2c_ref = _eval_node("N2c_ZeroLoop_fromRef", P_fin_ref, r0_raw)

    # Also log intermediate Step-2 Q_bridge quality (to inspect clutter inflow before Step 3)
    ev_step2_q = _eval_node("N2c_Step2_Qbridge", Q_bridge, r0_raw)

    d_step3 = 1.0 - (W_fin * W_sup_cal).sum(dim=-1)
    diag = dict(
        step1_1mcos_all=round(float(d_step1.mean().item()), 5),
        step1_1mcos_base=round(float(d_step1[:nb].mean().item()), 5),
        step1_1mcos_nov=round(float(d_step1[nb:].mean().item()), 5),
        step3_1mcos_all=round(float(d_step3.mean().item()), 5),
        step3_1mcos_base=round(float(d_step3[:nb].mean().item()), 5),
        step3_1mcos_nov=round(float(d_step3[nb:].mean().item()), 5),
    )
    print(
        f"  [N2c_DELTA] Step1(Ref->SupCal) 1-cos={diag['step1_1mcos_all']:.5f}(B={diag['step1_1mcos_base']:.5f},N={diag['step1_1mcos_nov']:.5f}) | "
        f"Step3(SupCal->Fin) 1-cos={diag['step3_1mcos_all']:.5f}(B={diag['step3_1mcos_base']:.5f},N={diag['step3_1mcos_nov']:.5f})",
        flush=True,
    )
    return dict(
        nodes=dict(N2c_ZeroLoop=ev_n2c, N2c_ZeroLoop_fromRef=ev_n2c_ref, N2c_Step2_Qbridge=ev_step2_q),
        diag=diag,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="scpp,sc200")
    ap.add_argument("--shots", default="5,1")
    ap.add_argument("--regis-seed", type=int, default=10)
    ap.add_argument("--only-n2c", action="store_true", help="Run only zero-loop N2c evaluation across all regimes")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(f"cuda:{args.gpu}")
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    shots = [int(x.strip()) for x in args.shots.split(",") if x.strip()]

    cfg = dict(
        scpp=dict(
            data_root="/data/jinhan/data/ScanNetpp",
            cache_dir="/data/jinhan/exp/20261213_gfs_std_scpp/cache",
            pack_path="/data/jinhan/exp/20261213_gfs_std_scpp/packs/scpp_semgeom_t65.pt",
            ckpt="/data/jinhan/weights/scannetpp_ptv3_bk/model_best.pth",
        ),
        sc200=dict(
            data_root="/data/jinhan/data/scannet200_gfs",
            cache_dir="/data/jinhan/sc200_cache",
            pack_path="/data/jinhan/sc200_packs/sc200_semgeom_t65.pt",
            ckpt="/data/jinhan/weights/scannet200_ptv3_bk/model_best.pth",
        ),
    )

    results = {}
    for ds in datasets:
        c = cfg[ds]
        st = build_dataset_state(ds, c["data_root"], c["cache_dir"], c["pack_path"], device)
        results[ds] = {}
        for k in shots:
            if args.only_n2c:
                results[ds][f"{k}shot"] = run_regime_n2c(st, k, args.regis_seed, c["ckpt"], device)
            else:
                results[ds][f"{k}shot"] = run_regime(st, k, args.regis_seed, c["ckpt"], device)
        del st
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    payload = dict(regis_seed=args.regis_seed, total_sec=round(time.time() - t0, 1), results=results)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[SAVED] {args.out_json} (total={time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
