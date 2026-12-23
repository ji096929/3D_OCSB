"""Step-2 offline hard-gate probe on Clean Bounded Superpoints (NO M1 boundary merger).

Loads isolated /data/jinhan/clean_sp_packs/clean_sp_{ds}_1s_r{seed}.pt and evaluates strictly on
exact Stage-2 apples-to-apple full-res non-Base points (b_gt < 0, excluding support-target SPs):
  1. Verifies SP hygiene (max_sp < 2%, Base_in_u < 0.5%) & REF_sp_VLM_raw_K rebound to ~33-34% / ~18-19%.
  2. Quantifies Pure-3D line gain (Pure3D_vsup_c0.5 / c1.0) from removing sp[0] giant blobs & M1.
  3. Runs full +RegionPLC grid across F_3d (192d), F_vlm (512d), F_mm (704d) x {V1(g=0.5,1,2), V2_clip, V2_fuse}
     x shift_c in {0.5, 1.0, 1.5} with zero-hyperparameter auto row-std clip_scale alignment.
  4. Processes one feature space at a time to keep peak GPU VRAM compact (<10 GB even at ~600k unlabeled SPs).
  5. Supports --export-tag & --export-pt to export Stage-2-ready voxel-level .pt {scene: (int8 vp, float16 vw)}.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from ws_ss_fs3d.core.paths import setup_sys_path

setup_sys_path()

from ws_ss_fs3d.core.graph_utils import compute_dbase_within_metric  # noqa: E402
from ws_ss_fs3d.std_gfs.bridge_state import decode_single_clean  # noqa: E402
from ws_ss_fs3d.std_gfs.regionplc_bridge_probe import run_vlm_bridge  # noqa: E402
from ws_ss_fs3d.std_gfs.unified_bridge_clean import (  # noqa: E402
    _pack_labeled_tensors,
    build_virtual_support_graph,
    virtual_support_open_diffuse,
)


@torch.no_grad()
def _fit_per_class_ruler(lg: torch.Tensor, unlab_t: torch.Tensor, sup_mask_t: torch.Tensor) -> tuple:
    """Fits weighted per-class peak-logit mean & std (mu, sig) excluding support SPs."""
    K = lg.shape[1]
    P_c = F.softmax(lg, dim=1)
    pred = lg.argmax(dim=1)
    peak_lg = lg[torch.arange(lg.shape[0], device=lg.device), pred]
    peak_p = P_c[torch.arange(lg.shape[0], device=lg.device), pred].clamp_min(1e-4)
    st = unlab_t & (~sup_mask_t)
    up, uw = peak_lg[st], peak_p[st]
    g_mu = (uw * up).sum() / uw.sum().clamp_min(1e-6)
    g_sig = ((uw * (up - g_mu).pow(2)).sum() / uw.sum().clamp_min(1e-6)).clamp_min(1e-4).sqrt()
    mu = torch.full((K,), float(g_mu.item()), device=lg.device, dtype=lg.dtype)
    sig = torch.full((K,), float(g_sig.item()), device=lg.device, dtype=lg.dtype)
    for c in range(K):
        mc = (pred == c) & (~sup_mask_t)
        if int(mc.sum().item()) >= 2:
            wc, lc = peak_p[mc], peak_lg[mc]
            m_c = (wc * lc).sum() / wc.sum().clamp_min(1e-6)
            s_c = ((wc * (lc - m_c).pow(2)).sum() / wc.sum().clamp_min(1e-6)).clamp_min(1e-4).sqrt()
            mu[c] = m_c
            sig[c] = s_c
    return mu, sig


@torch.no_grad()
def _open_probs_fixed_ruler(lg: torch.Tensor, mu: torch.Tensor, sig: torch.Tensor, shift_c: float) -> torch.Tensor:
    P_c = F.softmax(lg, dim=1)
    pred = lg.argmax(dim=1)
    peak_lg = lg[torch.arange(lg.shape[0], device=lg.device), pred]
    z = (peak_lg - mu[pred]) / sig[pred]
    p_unk = (0.5 * torch.erfc((z + float(shift_c)) / math.sqrt(2.0))).unsqueeze(1)
    return torch.cat([P_c * (1.0 - p_unk), p_unk], dim=1)


def _proto_update_locked(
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
    s_unk_override: float = None,
    std_k: float = 1.0,
    br_m0: float = 8.0,
    lam_prox: float = 1.2,
    lam_unk: float = 0.35,
    scale: float = 12.0,
    update_steps: int = 100,
) -> tuple:
    dev = Z.device
    K = nb + nn_
    with torch.no_grad():
        if s_unk_override is not None:
            s_unk_val = float(s_unk_override)
        else:
            b_cos = (Z[base_mask] * W_init[base_y]).sum(dim=-1)
            s_unk_val = float(scale * (b_cos.mean().item() - float(std_k) * b_cos.std(unbiased=False).item()))
        Q_u = Q[u_cand]
        cm_u = Q_u.argmax(dim=1)
        rho_k = torch.zeros(K, dtype=torch.float32, device=dev)
        br_xs, br_ys, br_ws = [], [], []
        for ci in range(nn_):
            mc = cm_u == (nb + ci)
            if mc.any():
                w = Q_u[mc, nb + ci].clamp(1e-4, 1.0).pow(2.0)
                S_c = float(w.sum().item())
                rho_c = 0.5 * S_c / (S_c + float(br_m0))
                rho_k[nb + ci] = rho_c
                br_xs.append(Z_u[mc])
                br_ys.append(torch.full((int(mc.sum().item()),), nb + ci, dtype=torch.long, device=dev))
                br_ws.append((rho_c / float(K)) * (w / max(S_c, 1e-6)))
        Z_unk = w_unk = None
        u_unk_mask = cm_u == K
        if lam_unk > 0.0 and u_unk_mask.any():
            Z_unk = Z_u[u_unk_mask]
            w_unk = Q_u[u_unk_mask, K].clamp(1e-4, 1.0).pow(2.0)
            w_unk = w_unk / w_unk.sum().clamp_min(1e-6)
        w_lab = (1.0 - rho_k[y_lab]) / (float(K) * cls_counts[y_lab])
        Z_br, y_br, w_br = (torch.cat(br_xs, 0), torch.cat(br_ys, 0), torch.cat(br_ws, 0)) if br_xs else (None, None, None)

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
    return F.normalize(W.detach(), dim=-1), s_unk_val


def run_pure3d_locked_converge(
    Z: torch.Tensor,
    S_aug,
    u_idx: torch.Tensor,
    unlab_t: torch.Tensor,
    base_mask: torch.Tensor,
    base_y: torch.Tensor,
    sup_mask_t: torch.Tensor,
    base_pools: list,
    sup_pools: list,
    W_base: torch.Tensor,
    pos_vs: torch.Tensor,
    y_vs: torch.Tensor,
    n_u_orig: int,
    nb: int,
    nn_: int,
    *,
    shift_c: float = 1.0,
    tol_dw: float = 2e-4,
    max_rounds: int = 10,
    scale: float = 12.0,
) -> tuple:
    """Pure-3D cross-scene bridging with Round-1 locked (mu, sig, s_unk) iterating until dW < tol_dw."""
    dev = Z.device
    W_nov_sup = torch.stack([F.normalize(p.mean(0), dim=-1) for p in sup_pools], dim=0)
    W_ref = torch.cat([W_base, W_nov_sup], dim=0).detach()
    Z_lab, y_lab, cls_counts = _pack_labeled_tensors(base_pools, sup_pools, dev)
    u_cand = unlab_t & (~sup_mask_t)
    Z_u = Z[u_cand]

    W_cur = W_ref.clone()
    mu_lock = sig_lock = s_unk_lock = None
    stopped_t = max_rounds
    last_dw = 1.0

    for t in range(1, max_rounds + 1):
        lg_in = scale * (Z @ W_cur.T)
        if t == 1:
            mu_u, sig_u = _fit_per_class_ruler(lg_in, unlab_t, sup_mask_t)
        else:
            mu_u, sig_u = mu_lock, sig_lock
        P_op = _open_probs_fixed_ruler(lg_in, mu_u, sig_u, shift_c=shift_c)
        Q = virtual_support_open_diffuse(S_aug, P_op, u_idx, pos_vs, y_vs, n_u_orig, alpha=0.80, iters=20)
        W_prev = W_cur.clone()
        W_cur, s_unk_v = _proto_update_locked(
            Z, Z_u, u_cand, Q, base_mask, base_y, Z_lab, y_lab, cls_counts, W_ref, W_cur, nb, nn_,
            s_unk_override=s_unk_lock, scale=scale,
        )
        dW = float((1.0 - (W_cur * W_prev).sum(dim=-1)).mean().item())
        last_dw = dW
        if t == 1:
            s_unk_lock = s_unk_v
            mu_lock, sig_lock = _fit_per_class_ruler(scale * (Z @ W_cur.T), unlab_t, sup_mask_t)
        print(f"    [LOCK_R1_STEP] t={t} dW={dW:.6f} s_unk={s_unk_lock:.3f}", flush=True)
        if t >= 2 and dW < float(tol_dw):
            stopped_t = t
            break

    P_fin = _open_probs_fixed_ruler(scale * (Z @ W_cur.T), mu_lock, sig_lock, shift_c=shift_c)
    p_out, w_out = decode_single_clean(P_fin, nb, nn_)
    return p_out, w_out, W_cur, dict(stopped_t=stopped_t, final_dw=round(last_dw, 6), s_unk_lock=round(float(s_unk_lock), 3))


def eval_clean_sp_metrics(
    pack: dict,
    Z_ref_eval: torch.Tensor,
    W_base_ref: torch.Tensor,
    p_pred: np.ndarray,
    w_pred: np.ndarray,
    tag: str,
    device: torch.device,
    focus_classes: list,
    run_linear_probe: bool = True,
) -> tuple:
    """Exact Stage-2 (b_gt < 0) apples-to-apples offline metrics + optional 80/20 room-split PrHM linear probe."""
    nb, nn_ = int(pack["nb"]), int(pack["nn"])
    C = nb + nn_
    gt_mat = pack["sp_gt"]
    sp_base = pack["sp_base"]
    sup_mask = pack["sup_mask"]
    sup_cls = pack["sup_cls"]
    novel_names = list(pack["class_names"][nb:])

    unlab_np = (sp_base < 0) & (~sup_mask)
    p_clean = np.where(unlab_np, p_pred, -1).astype(np.int32)
    w_clean = np.where(unlab_np & (p_clean >= 0), w_pred, 0.0).astype(np.float32)
    act = unlab_np & (p_clean >= 0) & (w_clean > 0.0)

    # Strictly b_gt < 0 points (Novel cols nb:C + Clutter col C), matching Stage-2 segment == -1 & REF_pt_* 100%!
    nov_gt_tot = gt_mat[unlab_np, nb:C].sum(axis=0).astype(np.float64)
    tp = np.zeros(nn_, dtype=np.float64)
    fp_in = np.zeros(nn_, dtype=np.float64)
    fp_bg = np.zeros(nn_, dtype=np.float64)
    w_tp = np.zeros(nn_, dtype=np.float64)
    w_fp_nov = np.zeros(nn_, dtype=np.float64)

    for c in range(nn_):
        mc = act & (p_clean == c)
        if mc.any():
            sub = gt_mat[mc].astype(np.float64)
            wc = w_clean[mc].astype(np.float64)
            tp_c_vec = sub[:, nb + c]
            in_c_vec = sub[:, nb:C].sum(axis=1)
            tp[c] = tp_c_vec.sum()
            fp_in[c] = (in_c_vec - tp_c_vec).sum()
            fp_bg[c] = sub[:, C].sum()
            w_tp[c] = (wc * tp_c_vec).sum()
            w_fp_nov[c] = (wc * (in_c_vec - tp_c_vec)).sum()

    iou_excl = np.where((nov_gt_tot + fp_in) > 0, tp / np.maximum(nov_gt_tot + fp_in, 1.0), 0.0) * 100.0
    iou_all = np.where((nov_gt_tot + fp_in + fp_bg) > 0, tp / np.maximum(nov_gt_tot + fp_in + fp_bg, 1.0), 0.0) * 100.0
    rec_c = np.where(nov_gt_tot > 0, tp / np.maximum(nov_gt_tot, 1.0), 0.0) * 100.0
    k25 = max(nn_ // 4, 1)
    small_idx = np.argsort(nov_gt_tot)[:k25]
    t25_pl = float(iou_excl[small_idx].mean())

    tp_s, fpi_s, fpb_s = float(tp.sum()), float(fp_in.sum()), float(fp_bg.sum())
    unlab_nonbase_pts = float(gt_mat[unlab_np, nb:].sum())
    pred_nonbase_pts = float(gt_mat[act, nb:].sum()) if act.any() else 0.0
    w_pin = 100.0 * float(w_tp.sum()) / max(float(w_tp.sum() + w_fp_nov.sum()), 1.0)

    pr_hm = pr_b = pr_n = 0.0
    pr_dead = -1
    t25_pr = 0.0
    if run_linear_probe:
        all_rooms = sorted(pack["room_to_id"].values())
        non_sup_rooms = [r for r in all_rooms if r not in pack["sup_rooms"]]
        n_val_rm = max(int(round(0.20 * len(all_rooms))), 1)
        rng_rm = np.random.default_rng(2026)
        val_rooms = set(rng_rm.choice(non_sup_rooms, size=min(n_val_rm, len(non_sup_rooms)), replace=False).tolist())
        sc_np = pack["sp_sc"]
        is_val = np.isin(sc_np, list(val_rooms))
        is_tr = ~is_val

        n_scenes = len(pack["scenes"])
        nbmix_mult = (3.0 * float(n_scenes)) / max(float(nn_), 1.0) * 0.25
        unit_pts = gt_mat.sum(axis=1).astype(np.float32)

        tr_base_m = is_tr & (sp_base >= 0)
        tr_sup_m = is_tr & sup_mask & (sup_cls >= 0)
        tr_pl_m = is_tr & act

        idx_l, y_l, w_l = [], [], []
        if tr_base_m.any():
            ib = np.nonzero(tr_base_m)[0]
            idx_l.append(ib)
            y_l.append(sp_base[ib].astype(np.int64))
            w_l.append(unit_pts[ib])
        if tr_sup_m.any():
            isup = np.nonzero(tr_sup_m)[0]
            idx_l.append(isup)
            y_l.append(nb + sup_cls[isup].astype(np.int64))
            sup_c = sup_cls[isup]
            tgt_pts = gt_mat[isup, nb + sup_c].astype(np.float32)
            w_l.append(np.maximum(tgt_pts, 1.0) * float(nbmix_mult))
        if tr_pl_m.any():
            ipl = np.nonzero(tr_pl_m)[0]
            idx_l.append(ipl)
            y_l.append(nb + p_clean[ipl].astype(np.int64))
            w_l.append(unit_pts[ipl] * w_clean[ipl].astype(np.float32))

        tr_idx = torch.from_numpy(np.concatenate(idx_l)).to(device)
        tr_y = torch.from_numpy(np.concatenate(y_l)).to(device)
        tr_w = torch.from_numpy(np.concatenate(w_l)).to(device)
        tr_w = tr_w / tr_w.sum().clamp_min(1e-6)

        Z_tr = Z_ref_eval[tr_idx]
        torch.manual_seed(42)
        head = torch.nn.Linear(Z_tr.shape[1], C).to(device)
        with torch.no_grad():
            head.weight.zero_()
            head.bias.zero_()
            head.weight[:nb].copy_(W_base_ref * 4.0)
        opt = torch.optim.AdamW(head.parameters(), lr=0.05, weight_decay=1e-4)
        for _ in range(180):
            lg = head(Z_tr)
            ce = F.cross_entropy(lg, tr_y, reduction="none")
            loss = (ce * tr_w).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.no_grad():
            va_idx = np.nonzero(is_val)[0]
            va_pred = head(Z_ref_eval[torch.from_numpy(va_idx).to(device)]).argmax(dim=1).cpu().numpy()
            va_gt = gt_mat[va_idx, :C]
            conf = np.zeros((C, C), dtype=np.int64)
            for p_c in range(C):
                mp = va_pred == p_c
                if mp.any():
                    conf[:, p_c] = va_gt[mp].sum(axis=0)
            tp_v = np.diag(conf)
            fp_v = conf.sum(axis=0) - tp_v
            fn_v = conf.sum(axis=1) - tp_v
            den_v = tp_v + fp_v + fn_v
            iou_v = np.where(den_v > 0, tp_v / np.maximum(den_v, 1), 0.0) * 100.0
            pr_b = float(iou_v[:nb].mean())
            pr_n = float(iou_v[nb:].mean())
            pr_hm = float(2.0 * pr_b * pr_n / max(pr_b + pr_n, 1e-12)) if (pr_b > 0 and pr_n > 0) else 0.0
            pr_dead = int((iou_v[nb:] < 0.05).sum())
            t25_pr = float(iou_v[nb + small_idx].mean())

    focus_rec = {}
    n2i = {nm: idx for idx, nm in enumerate(novel_names)}
    for fc in focus_classes:
        if fc in n2i:
            focus_rec[fc] = round(float(rec_c[n2i[fc]]), 1)

    res = dict(
        tag=tag,
        pl_miou=round(float(iou_excl.mean()), 2),
        pl_miou_all=round(float(iou_all.mean()), 2),
        p_all=round(100.0 * tp_s / max(tp_s + fpi_s + fpb_s, 1.0), 2),
        p_in=round(100.0 * tp_s / max(tp_s + fpi_s, 1.0), 2),
        rec=round(float(rec_c.mean()), 2),
        fp_bg_m=round(fpb_s / 1e6, 2),
        act_pct=round(100.0 * pred_nonbase_pts / max(unlab_nonbase_pts, 1.0), 2),
        dead=int((tp <= 0).sum()),
        t25_pl=round(t25_pl, 2),
        w_pin=round(w_pin, 2),
        pr_hm=round(pr_hm, 2),
        pr_dead=pr_dead,
        t25_pr=round(t25_pr, 2),
        focus_rec=focus_rec,
    )
    print(
        f"  [GATE {tag:28s}] PLmIoU={res['pl_miou']:5.2f} (all={res['pl_miou_all']:5.2f}) | "
        f"P_all={res['p_all']:5.2f} P_in={res['p_in']:5.2f} Rec={res['rec']:5.2f} | "
        f"FP_bg={res['fp_bg_m']:5.2f}M act={res['act_pct']:5.1f}% dead={res['dead']:2d} t25={res['t25_pl']:5.2f} | PrHM={res['pr_hm']:5.2f}",
        flush=True,
    )
    return res, p_clean, w_clean


def export_clean_sp_pl_pt(pack: dict, p_clean: np.ndarray, w_clean: np.ndarray, out_pt: str):
    """Exports Clean-SP pseudo-labels directly to Stage-2 voxel-level .pt {scene: (int8 vp, float16 vw)}."""
    nb = int(pack["nb"])
    offs = pack["sp_offs"]
    v_sp_map = pack["v_sp_per_scene"]
    pt_dict = {}
    for ci, sc in enumerate(pack["scenes"]):
        s0, s1 = offs[ci], offs[ci + 1]
        v_sp = v_sp_map[sc].astype(np.int32)
        pv = p_clean[s0:s1][v_sp]
        wv = w_clean[s0:s1][v_sp]
        vp = np.where((pv >= 0) & (wv > 0.0), nb + pv, -1).astype(np.int8)
        vw = np.where(vp >= nb, wv, 0.0).astype(np.float16)
        pt_dict[sc] = (vp, vw)
    os.makedirs(os.path.dirname(out_pt), exist_ok=True)
    torch.save(pt_dict, out_pt)
    print(f"[EXPORT_CLEAN_SP_PT] Saved {out_pt} ({os.path.getsize(out_pt)/1048576.0:.1f} MB)", flush=True)


def run_dataset_gate(args, ds: str, device: torch.device) -> dict:
    pack_path = os.path.join(args.pack_dir, f"clean_sp_{ds}_1s_r{args.regis_seed}.pt")
    assert os.path.isfile(pack_path), f"Missing Clean-SP pack: {pack_path}"
    t0 = time.time()
    pack = torch.load(pack_path, map_location="cpu", weights_only=False)
    if args.sup_pt:
        assert os.path.isfile(args.sup_pt), f"Missing support override: {args.sup_pt}"
        sup_ov = torch.load(args.sup_pt, map_location="cpu", weights_only=False)
        for k in ("sup_3d_crop_raw", "sup_crop_rooms", "sup_mask", "sup_cls", "sup_pts_per_cls", "sup_rooms"):
            if k in sup_ov:
                pack[k] = sup_ov[k]
        print(f"[SUP_OVERRIDE] Loaded {args.sup_pt}", flush=True)
    nb, nn_ = int(pack["nb"]), int(pack["nn"])
    print(f"\n[LOAD {ds.upper()}] {pack_path} ({time.time()-t0:.1f}s) sp_stats={pack['sp_stats']}", flush=True)

    sp_base = pack["sp_base"]
    sp_sc_t = torch.from_numpy(pack["sp_sc"]).long().to(device)
    unlab_t = torch.from_numpy(sp_base < 0).to(device)
    u_idx = torch.nonzero(unlab_t, as_tuple=False).squeeze(-1)
    base_mask = torch.from_numpy(sp_base >= 0).to(device)
    base_y = torch.from_numpy(sp_base[sp_base >= 0].astype(np.int64)).to(device)
    sup_mask_t = torch.from_numpy(pack["sup_mask"]).to(device)
    u_cand = unlab_t & (~sup_mask_t)
    lv_meta = dict(u_idx=u_idx, sc=sp_sc_t)

    lg_clip = pack["lg_clip"].float().to(device)
    focus_classes = (
        ["office chair", "whiteboard", "book", "keyboard", "doorframe", "picture", "mouse", "shoe"]
        if ds == "sc200"
        else ["office chair", "whiteboard", "book", "keyboard", "doorframe", "window frame", "mouse", "shoe"]
    )

    # Fixed 192d whitened 3D reference space (used both for F_3d and as fixed linear-probe evaluator)
    A_3d = pack["A_3d"].float().to(device)
    Z_3d = F.normalize(pack["z_3d_raw"].float().to(device) @ A_3d, dim=-1)
    base_pools_3d = [Z_3d[base_mask][base_y == b] for b in range(nb)]
    W_base_3d = torch.stack([F.normalize(p.mean(0), dim=-1) for p in base_pools_3d], dim=0)
    sup_3d = [F.normalize(p.float().to(device) @ A_3d, dim=-1) for p in pack["sup_3d_crop_raw"]]
    sup_rm = pack["sup_crop_rooms"]

    rows = {"_sp_stats": pack["sp_stats"], "_scale_diag": {}}
    clip_rstd = float(lg_clip[u_cand].std(dim=1).mean().item())
    rows["_scale_diag"]["lg_clip_row_std"] = round(clip_rstd, 5)
    rows["_scale_diag"]["per_space"] = {}

    print(f"\n==================== CLEAN-SP STEP-2 HARD GATE: {ds.upper()} 1-shot (r{args.regis_seed}) ====================", flush=True)
    if pack.get("point_bench"):
        rows["REF_pt_VLM_raw_K"] = pack["point_bench"].get("VLM_raw_K")
        rows["REF_pt_GFSVL_PS_AI"] = pack["point_bench"].get("GFSVL_PS_AI")
        print(f"  [REF_PT VLM_raw_K             ] {rows['REF_pt_VLM_raw_K']}", flush=True)
        print(f"  [REF_PT GFSVL_PS_AI           ] {rows['REF_pt_GFSVL_PS_AI']}", flush=True)

    # Clean-SP direct argmax on lg_clip
    r_raw = lg_clip.argmax(dim=1).cpu().numpy()
    p_rraw = np.where(r_raw >= nb, r_raw - nb, -1).astype(np.int32)
    w_rraw = np.where(p_rraw >= 0, 1.0, 0.0).astype(np.float32)
    rows["REF_sp_VLM_raw_K"], _, _ = eval_clean_sp_metrics(
        pack, Z_3d, W_base_3d, p_rraw, w_rraw, "REF_sp_VLM_raw_K", device, focus_classes, run_linear_probe=not args.no_probe
    )

    export_target = args.export_tag.strip()

    def _run_space(sp_name: str, Z_sp: torch.Tensor, base_pools_sp: list, W_base_sp: torch.Tensor, sup_sp: list):
        W_nov_sup = torch.stack([F.normalize(p.mean(0), dim=-1) for p in sup_sp], dim=0)
        W_ref_sp = torch.cat([W_base_sp, W_nov_sup], dim=0)

        # Direct W_ref prototype-matching ablations (ZERO graph diffusion, ZERO prototype iteration)
        if sp_name == "F_3d" and (args.nobridge_diag or export_target.startswith("Pure3D_nobridge_")):
            lg_0 = 12.0 * (Z_sp @ W_ref_sp.T)
            mu_0, sig_0 = _fit_per_class_ruler(lg_0, unlab_t, sup_mask_t)
            nb_cfgs = [
                ("Pure3D_nobridge_closed", None),
                ("Pure3D_nobridge_c0.5", 0.5),
                ("Pure3D_nobridge_c1", 1.0),
            ]
            for nb_tag, sc_nb in nb_cfgs:
                if export_target and (not args.nobridge_diag) and nb_tag != export_target:
                    continue
                if sc_nb is None:
                    P_c0 = F.softmax(lg_0, dim=1)
                    P_nb = torch.cat([P_c0, torch.zeros((P_c0.shape[0], 1), device=P_c0.device, dtype=P_c0.dtype)], dim=1)
                else:
                    P_nb = _open_probs_fixed_ruler(lg_0, mu_0, sig_0, shift_c=sc_nb)
                p_nb, w_nb = decode_single_clean(P_nb, nb, nn_)
                ev_nb, p_cl, w_cl = eval_clean_sp_metrics(
                    pack, Z_3d, W_base_3d, p_nb, w_nb, nb_tag, device, focus_classes, run_linear_probe=not args.no_probe
                )
                rows[nb_tag] = ev_nb
                if export_target and nb_tag == export_target and args.export_pt:
                    export_clean_sp_pl_pt(pack, p_cl, w_cl, args.export_pt)
            if export_target.startswith("Pure3D_nobridge_"):
                return

        t_g = time.time()
        S_aug, pos_vs, y_vs, nu_orig = build_virtual_support_graph(Z_sp, lv_meta, sup_sp, sup_rm, nb, k=10, gamma=3.0)
        vis_rstd = float((Z_sp[u_cand] @ W_ref_sp.T).std(dim=1).mean().item())
        c_scale = 12.0 * (vis_rstd / max(clip_rstd, 1e-6))
        rows["_scale_diag"]["per_space"][sp_name] = dict(
            vis_row_std=round(vis_rstd, 5),
            ratio_vis_over_clip=round(vis_rstd / max(clip_rstd, 1e-6), 3),
            auto_clip_scale=round(c_scale, 2),
        )
        print(
            f"\n[SPACE {sp_name}] dim={Z_sp.shape[1]} n_u={nu_orig} graph={time.time()-t_g:.1f}s "
            f"clip_scale={c_scale:.2f} (ratio={vis_rstd/max(clip_rstd,1e-6):.2f}x)",
            flush=True,
        )

        # Pure visual bridging configs (no CLIP text prior)
        vis_cfgs = [("pure3d", 0.0, 0.5), ("pure3d", 0.0, 1.0)] if sp_name == "F_3d" else [("pure3d", 0.0, 0.5)]
        for mode, gamma, sc in vis_cfgs:
            if args.lock_r1 and sp_name == "F_3d":
                tag = f"Pure3D_vsup_lockr1_c{sc:g}"
            else:
                tag = f"Pure3D_vsup_c{sc:g}" if sp_name == "F_3d" else f"{sp_name}_visOnly_c{sc:g}"
            if export_target and tag != export_target:
                continue
            conv_info = None
            if args.lock_r1 and sp_name == "F_3d":
                p_o, w_o, _, conv_info = run_pure3d_locked_converge(
                    Z_sp, S_aug, u_idx, unlab_t, base_mask, base_y, sup_mask_t,
                    base_pools_sp, sup_sp, W_base_sp, pos_vs, y_vs, nu_orig,
                    nb, nn_, shift_c=sc, tol_dw=args.tol_dw, max_rounds=args.max_rounds,
                )
            else:
                p_o, w_o, _ = run_vlm_bridge(
                    Z_sp, S_aug, u_idx, unlab_t, base_mask, base_y, sup_mask_t,
                    base_pools_sp, sup_sp, W_base_sp, pos_vs, y_vs, nu_orig,
                    nb, nn_, lg_clip=None, mode="pure3d", shift_c=sc,
                )
            ev, p_cl, w_cl = eval_clean_sp_metrics(
                pack, Z_3d, W_base_3d, p_o, w_o, tag, device, focus_classes, run_linear_probe=not args.no_probe
            )
            if conv_info is not None:
                ev["conv"] = conv_info
            rows[tag] = ev
            if export_target and tag == export_target and args.export_pt:
                export_clean_sp_pl_pt(pack, p_cl, w_cl, args.export_pt)

        # +RegionPLC CLIP grid
        for mode, gamma in [("V1", 0.5), ("V1", 1.0), ("V1", 2.0), ("V2_clip", 1.0), ("V2_fuse", 1.0)]:
            for sc in (0.5, 1.0, 1.5):
                tag = f"{sp_name}_{mode}_g{gamma:g}_c{sc:g}"
                if export_target and tag != export_target:
                    continue
                p_o, w_o, _ = run_vlm_bridge(
                    Z_sp, S_aug, u_idx, unlab_t, base_mask, base_y, sup_mask_t,
                    base_pools_sp, sup_sp, W_base_sp, pos_vs, y_vs, nu_orig,
                    nb, nn_, lg_clip=lg_clip, mode=mode, gamma=gamma, shift_c=sc, clip_scale=c_scale,
                )
                ev, p_cl, w_cl = eval_clean_sp_metrics(
                    pack, Z_3d, W_base_3d, p_o, w_o, tag, device, focus_classes, run_linear_probe=not args.no_probe
                )
                rows[tag] = ev
                if export_target and tag == export_target and args.export_pt:
                    export_clean_sp_pl_pt(pack, p_cl, w_cl, args.export_pt)

        del S_aug, pos_vs, y_vs
        torch.cuda.empty_cache()

    spaces_to_run = [s.strip() for s in args.spaces.split(",") if s.strip()]

    # Space 1: F_3d (192d)
    if "F_3d" in spaces_to_run:
        _run_space("F_3d", Z_3d, base_pools_3d, W_base_3d, sup_3d)

    # Build F_vlm (mean-centered + Base-whitened 512d) if needed for F_vlm or F_mm
    if "F_vlm" in spaces_to_run or "F_mm" in spaces_to_run:
        v_r_norm = F.normalize(pack["v_vlm_raw"].float().to(device), dim=-1)
        mu_vis = v_r_norm.mean(dim=0, keepdim=True)
        v_centered = v_r_norm - mu_vis
        del v_r_norm
        A_vlm = compute_dbase_within_metric(v_centered[base_mask], base_y, nb)
        Z_vlm = F.normalize(v_centered @ A_vlm, dim=-1)
        del v_centered
        base_pools_vlm = [Z_vlm[base_mask][base_y == b] for b in range(nb)]
        W_base_vlm = torch.stack([F.normalize(p.mean(0), dim=-1) for p in base_pools_vlm], dim=0)
        sup_vlm = [
            F.normalize((F.normalize(p.float().to(device), dim=-1) - mu_vis) @ A_vlm, dim=-1)
            for p in pack["sup_vlm_crop_raw"]
        ]
        torch.cuda.empty_cache()

        if "F_vlm" in spaces_to_run:
            _run_space("F_vlm", Z_vlm, base_pools_vlm, W_base_vlm, sup_vlm)

        if "F_mm" in spaces_to_run:
            Z_mm = F.normalize(torch.cat([Z_3d, Z_vlm], dim=-1), dim=-1)
            del Z_vlm, base_pools_vlm, W_base_vlm
            torch.cuda.empty_cache()
            base_pools_mm = [Z_mm[base_mask][base_y == b] for b in range(nb)]
            W_base_mm = torch.stack([F.normalize(p.mean(0), dim=-1) for p in base_pools_mm], dim=0)
            sup_mm = [
                F.normalize(torch.cat([F.normalize(p3, dim=-1), F.normalize(pv, dim=-1)], dim=-1), dim=-1)
                for p3, pv in zip(sup_3d, sup_vlm)
            ]
            _run_space("F_mm", Z_mm, base_pools_mm, W_base_mm, sup_mm)
            del Z_mm, base_pools_mm, W_base_mm, sup_mm

    del pack, Z_3d, lg_clip
    torch.cuda.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="sc200,scpp")
    ap.add_argument("--regis-seed", type=int, default=10)
    ap.add_argument("--pack-dir", default="/data/jinhan/clean_sp_packs")
    ap.add_argument("--spaces", default="F_3d,F_vlm,F_mm")
    ap.add_argument("--no-probe", action="store_true")
    ap.add_argument("--sup-pt", default="", help="Optional support-pool override (e.g. 5-shot sidecar)")
    ap.add_argument("--lock-r1", action="store_true", help="Lock Round-1 (mu, sig, s_unk) and iterate Pure3D until dW < tol-dw")
    ap.add_argument("--nobridge-diag", action="store_true", help="Run direct W_ref no-bridge ablations (closed/c0.5/c1)")
    ap.add_argument("--tol-dw", type=float, default=2e-4)
    ap.add_argument("--max-rounds", type=int, default=10)
    ap.add_argument("--export-tag", default="")
    ap.add_argument("--export-pt", default="")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(f"cuda:{args.gpu}")
    out = {}
    for ds in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        out[ds] = run_dataset_gate(args, ds, device)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(dict(regis_seed=args.regis_seed, total_sec=round(time.time() - t0, 1), results=out), f, indent=2)
    print(f"\n[SAVED] {args.out_json} (total={time.time()-t0:.1f}s)", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
