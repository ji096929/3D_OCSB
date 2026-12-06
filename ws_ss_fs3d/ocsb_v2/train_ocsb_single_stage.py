"""Single-Stage End-to-End 3D-OCSB Full-Backbone PTv3 Trainer.

Replaces rigid two-round offline re-training with a single 1,000-step end-to-end training loop:
  1. Step-0 Init: Runs 3D-OCSB v2 bridging on Stage-1 frozen features (from prep .pt cache) to
     initialize per-superpoint pseudo-labels, weights, roles (bg=0 / bridge=1 / omitted_rec=2),
     and the detached 20-prototype + hard support negative-control anchor bank.
  2. Single-Stage Joint Objective:
       L_total = L_sup + u_scale * L_omit + sel_weight * L_select
     - L_sup:    Balanced CE + 0.5 * Lovasz on clean Support S.
     - L_omit:   Pointwise confidence-weighted CE on unlabeled scenes with omission-aware emphasis
                 (1 + beta_omit * normalized_reliability) on bridge-recovered omitted superpoints C.
     - L_select: Class-balanced 20-prototype (10 base + 10 novel) + Top-32 hard support negative-control
                 InfoNCE margin loss in the student's 192-d dec0_dec2 feature space, anchored to
                 detached EMA teacher prototypes (prevents cone collapse and directly shapes features
                 for subsequent counterfactual bridging).
  3. Periodic In-Memory EMA Teacher Refresh (default: steps 350 and 700, NO training restart):
     Uses the adapted EMA teacher to re-extract superpoint features across a stratified D_base subset,
     Support S, and Unlabeled U (~60s), re-runs 3D-OCSB v2 bridging with threshold-free 1:1 FG-BG
     volume sampling, and smoothly refreshes in-memory superpoint labels, roles, and anchor prototypes.
"""

import os
import sys
import glob
import json
import time
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F

_BASE = os.environ.get("WS_BASE_DIR", "/6TB/jh/ws_local")
sys.path.insert(0, os.path.join(_BASE, "code/3D_OCSB_v2"))
sys.path.insert(0, os.path.join(_BASE, "code/GFS-VL"))
sys.path.insert(0, os.path.join(_BASE, "code/GFS-VL/pointcept/models/PLA"))

from pointcept.datasets.transform import GridSample, CenterShift, NormalizeColor
from pointcept.models.losses.lovasz import LovaszLoss
from ws_ss_fs3d.core.ptv3_extractor import build_ptv3_model
from ws_ss_fs3d.core.eval import map_raw_to_novel_labels
from ws_ss_fs3d.core.superpoints import apply_spatial_adj_completion
from ws_ss_fs3d.core.aug3d import (
    base_voxelize_and_crop,
    apply_weak_3d_aug,
    apply_strong_3d_aug,
    build_support_instance_bank,
    paste_support_instances,
)
from ws_ss_fs3d.baselines.train_full_ptv3_s1 import (
    FullBackbonePTv3,
    load_raw_scene,
    to_batch,
    weighted_pointwise_ce,
    weighted_balanced_ce,
    prepare_support_scenes,
    preload_val_scenes,
    evaluate_full_res,
    voxelize_crop_with_weights,
    init_head_from_support,
)
from ws_ss_fs3d.ocsb_v1.ocsb_core import (
    project_voxels,
    pool_superpoints_eq1,
    compute_support_prototypes_eq2,
    build_support_negative_controls_eq8,
)
from ws_ss_fs3d.ocsb_v2.ocsb_v2_core import run_ocsb_v2, export_v2_sp_labels
from ws_ss_fs3d.ocsb_v2.export_v2_banks import audit_bank
from ws_ss_fs3d.ocsb_v2.ablate_zero_train import load_adapt_scene, gpu_cosine_kmeans
from ws_ss_fs3d.ocsb_v2.export_mp_ablation import (
    dedup_protos,
    build_clean_support_multiprotos,
    expand_sub_banks_from_bridges,
    run_ocsb_nodz_atg,
    apply_paddle_20_cap_export,
    run_mm_ocsb_raw_eq8_export,
    run_gfsvl_plus_export,
)


def fg_bg_decoupled_weighted_ce(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor, gce_q: float = 0.0) -> torch.Tensor:
    """Separately normalizes foreground and background weighted CE so high-prob BG cannot overwhelm lower-prob FG."""
    m_fg = (target > 0) & (weight > 0)
    m_bg = (target == 0) & (weight > 0)
    terms = []
    if m_fg.any():
        if gce_q > 0.0:
            p_t = F.softmax(logits[m_fg], dim=-1).gather(1, target[m_fg].unsqueeze(1)).squeeze(1).clamp_min(1e-6)
            ce_fg = (1.0 - p_t.pow(gce_q)) / gce_q
        else:
            ce_fg = F.cross_entropy(logits[m_fg], target[m_fg], reduction="none")
        w_fg = weight[m_fg]
        terms.append((ce_fg * w_fg).sum() / w_fg.sum().clamp_min(1e-6))
    if m_bg.any():
        ce_bg = F.cross_entropy(logits[m_bg], target[m_bg], reduction="none")
        w_bg = weight[m_bg]
        terms.append((ce_bg * w_bg).sum() / w_bg.sum().clamp_min(1e-6))
    if not terms:
        return logits.sum() * 0.0
    return sum(terms) / float(len(terms))


def fg_class_balanced_weighted_ce(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor, num_novel: int) -> torch.Tensor:
    """Class-balanced weighted CE over present classes without inflating scale when BG (class 0) is absent."""
    valid = (target >= 0) & (weight > 0)
    if not valid.any():
        return logits.sum() * 0.0
    lg, tg, wt = logits[valid], target[valid], weight[valid]
    ce_all = F.cross_entropy(lg, tg, reduction="none")
    nv_losses = []
    for c in range(1, num_novel + 1):
        mc = tg == c
        if mc.any():
            nv_losses.append((ce_all[mc] * wt[mc]).sum() / wt[mc].sum().clamp_min(1e-6))
    m_bg = tg == 0
    if m_bg.any() and nv_losses:
        bg_l = (ce_all[m_bg] * wt[m_bg]).sum() / wt[m_bg].sum().clamp_min(1e-6)
        return 0.5 * bg_l + torch.stack(nv_losses).mean()
    if nv_losses:
        return torch.stack(nv_losses).mean()
    if m_bg.any():
        return (ce_all[m_bg] * wt[m_bg]).sum() / wt[m_bg].sum().clamp_min(1e-6)
    return logits.sum() * 0.0


def build_neg_bitmask(p_sp: np.ndarray, P_bar: torch.Tensor, num_novel: int, th: float = 0.005) -> np.ndarray:
    """Packs per-superpoint negative learning class bitmask (bit c-1 = 1 iff ignored & P_bar[:, c] < th)."""
    pb = P_bar.detach().cpu().numpy()
    ign = p_sp < 0
    mask = np.zeros(p_sp.shape[0], dtype=np.int32)
    for c in range(1, num_novel + 1):
        m = ign & (pb[:, c] < th)
        mask[m] |= (1 << (c - 1))
    return mask


def apply_dual_space_filter(p_sp: np.ndarray, w_sp: np.ndarray, role_sp: np.ndarray, out_raw: dict, out_zca: dict, num_novel: int):
    """Prunes severe Raw-vs-ZCAu disagreements and replaces coin-flip P_bar_raw weight with sqrt(P_raw * P_zca)."""
    pr = out_raw["P_bar"].detach().cpu().numpy()
    pz = out_zca["P_bar"].detach().cpu().numpy()
    cz = out_zca["c_bar_hat"].detach().cpu().numpy()
    p_new, w_new, r_new = p_sp.copy(), w_sp.copy(), role_sp.copy()
    for c in range(1, num_novel + 1):
        mc = p_new == c
        if not mc.any():
            continue
        drop = mc & (cz != c) & (pz[:, c] < 0.10)
        keep = mc & (~drop)
        if drop.any():
            p_new[drop] = -1
            w_new[drop] = 0.0
            r_new[drop] = -1
        if keep.any():
            gm = np.sqrt(np.clip(pr[keep, c] * pz[keep, c], 0.0, 1.0)).astype(np.float32)
            # Preserve existing relative scale factor (e.g. fg_damp / beta_omit) while swapping P_raw -> sqrt(P_raw*P_zca)
            ratio = gm / np.maximum(pr[keep, c], 1e-4)
            w_new[keep] = np.clip(w_new[keep] * ratio, 0.01, 1.0).astype(np.float32)
    return p_new, w_new, r_new


def export_sp_labels_with_roles(
    res: dict,
    valid_sp: torch.Tensor,
    num_novel: int,
    sp_vox_sizes: np.ndarray,
    beta_omit: float = 0.5,
    bg_ratio: float = 1.0,
    use_mp_tiered: bool = False,
    abs_prob_weight: bool = False,
    fg_damp: bool = True,
):
    """Exports superpoint pseudo-labels with optional bg_ratio, multi-prototype mode, and absolute P_bar weights."""
    c0_np = res["c0_hat"].detach().cpu().numpy()
    cb_np = res["c_bar_hat"].detach().cpu().numpy()
    P_bar = res["P_bar"].detach().cpu().numpy()
    val_np = valid_sp.detach().cpu().numpy()
    w_C_np = res["w_C"].detach().cpu().numpy()
    R = c0_np.shape[0]

    p_sp = np.full(R, -1, dtype=np.int8)
    w_sp = np.zeros(R, dtype=np.float32)
    role_sp = np.full(R, -1, dtype=np.int8)

    w_C_nv = w_C_np[:, 1:]
    c_rec_val = w_C_nv.max(axis=1)
    c_rec_cls = w_C_nv.argmax(axis=1) + 1
    m_rec = val_np & (c_rec_val > 0)

    if use_mp_tiered:
        for c in range(1, num_novel + 1):
            mc_med = m_rec & (c_rec_cls == c) & (c0_np == c)
            if mc_med.any():
                p_sp[mc_med] = np.int8(c)
                if abs_prob_weight:
                    w_sp[mc_med] = P_bar[mc_med, c].astype(np.float32)
                else:
                    wc = c_rec_val[mc_med]
                    ref = float(np.percentile(wc, 75))
                    w_sp[mc_med] = np.clip(wc / max(ref, 1e-8), 0.5, 1.0).astype(np.float32)
                role_sp[mc_med] = 1
            mc_omit = m_rec & (c_rec_cls == c) & (c0_np != c)
            if mc_omit.any():
                p_sp[mc_omit] = np.int8(c)
                if abs_prob_weight:
                    w_sp[mc_omit] = np.minimum(c_rec_val[mc_omit] * (1.0 + beta_omit), 1.0).astype(np.float32)
                else:
                    w_sp[mc_omit] = np.clip(c_rec_val[mc_omit], 0.05, 0.5).astype(np.float32)
                role_sp[mc_omit] = 2
    else:
        for c in range(1, num_novel + 1):
            mc = m_rec & (c_rec_cls == c)
            if mc.any():
                p_sp[mc] = np.int8(c)
                if abs_prob_weight:
                    w_sp[mc] = P_bar[mc, c].astype(np.float32)
                else:
                    wc = c_rec_val[mc]
                    ref = float(np.percentile(wc, 75))
                    w_sp[mc] = np.clip(wc / max(ref, 1e-8), 0.5, 1.0).astype(np.float32)
                role_sp[mc] = 2

    # Validated bridges B (Eq 13)
    for c in range(1, num_novel + 1):
        b_idx = res["bridges"][c].detach().cpu().numpy()
        if b_idx.size == 0:
            continue
        wb = res["w_B"][c].detach().cpu().numpy()
        keep = wb > 0
        if not keep.any():
            continue
        p_sp[b_idx[keep]] = np.int8(c)
        if abs_prob_weight:
            w_sp[b_idx[keep]] = P_bar[b_idx[keep], c].astype(np.float32)
        else:
            wb_pos = wb[keep]
            ref_b = float(np.percentile(wb_pos, 75))
            w_sp[b_idx[keep]] = np.clip(wb_pos / max(ref_b, 1e-8), 0.5, 1.0).astype(np.float32)
        role_sp[b_idx[keep]] = 1

    # Omission-aware emphasis on recovered omitted superpoints C (role == 2)
    m_omit = (p_sp > 0) & (role_sp == 2)
    if (not abs_prob_weight) and beta_omit > 0.0 and m_omit.any():
        if use_mp_tiered:
            w_sp[m_omit] = np.clip(w_sp[m_omit] * (1.0 + beta_omit), 0.05, 0.75)
        else:
            rel = np.clip((w_sp[m_omit] - 0.5) / 0.5, 0.0, 1.0)
            w_sp[m_omit] = w_sp[m_omit] * (1.0 + beta_omit * rel)

    # Background volume quota:
    if use_mp_tiered:
        cls_vols = [int(sp_vox_sizes[p_sp == c].sum()) for c in range(1, num_novel + 1)]
        pos_vols = [v for v in cls_vols if v > 0]
        med_v = float(np.median(pos_vols)) if pos_vols else 0.0
        if fg_damp:
            for c, v in enumerate(cls_vols, start=1):
                if med_v > 0 and v > med_v:
                    damp = float(np.sqrt(med_v / float(v)))
                    w_sp[p_sp == c] = w_sp[p_sp == c] * damp
        n_bg_target = int(bg_ratio * sum(min(float(v), med_v) for v in cls_vols))
    else:
        n_bg_target = int(bg_ratio * float(sp_vox_sizes[p_sp > 0].sum()))

    cand = np.nonzero(val_np & (c0_np == 0) & (cb_np == 0) & (p_sp < 0))[0]
    if cand.size > 0 and n_bg_target > 0:
        order = cand[np.argsort(P_bar[cand, 0])[::-1]]
        csum = np.cumsum(sp_vox_sizes[order])
        k_match = int(np.searchsorted(csum, n_bg_target)) + 1
        sel_bg = order[:min(k_match, order.size)]
        if sel_bg.size > 0:
            p_sp[sel_bg] = 0
            if abs_prob_weight:
                w_sp[sel_bg] = P_bar[sel_bg, 0].astype(np.float32)
            else:
                w_sp[sel_bg] = np.clip(P_bar[sel_bg, 0], 0.5, 1.0).astype(np.float32)
            role_sp[sel_bg] = 0

    return p_sp, w_sp, role_sp


@torch.no_grad()
def build_hard_neg_bank(p_fg: torch.Tensor, neg_controls: dict, top_k: int = 32):
    """Selects Top-K hardest clean support negative superpoints per novel class (closest to p_fg[c])."""
    num_novel = p_fg.shape[0]
    hard_negs = {}
    for c in range(1, num_novel + 1):
        z_D = neg_controls[c]
        if z_D.shape[0] == 0:
            hard_negs[c] = None
        else:
            k_eff = min(top_k, z_D.shape[0])
            sims = z_D @ p_fg[c - 1]
            idx = torch.topk(sims, k=k_eff).indices
            hard_negs[c] = z_D[idx].detach()
    return hard_negs


def selective_feature_loss(
    z: torch.Tensor,
    y: torch.Tensor,
    w: torch.Tensor,
    p_fg_ema: torch.Tensor,
    P10_ema: torch.Tensor,
    hard_neg_ema: dict,
    tau_con: float = 0.15,
    max_pts_per_cls: int = 256,
) -> torch.Tensor:
    """Class-balanced 20-prototype + hard support negative-control dispersive InfoNCE loss.

    Pulls foreground features of class c toward detached EMA anchor p_fg_ema[c-1], while pushing
    away from all 10 individual base prototypes P10_ema, the other 9 novel prototypes, and a
    normalized composite boundary term over the Top-32 hardest clean support negatives N_c.
    """
    num_novel = p_fg_ema.shape[0]
    device = z.device
    cls_losses = []

    for c in range(1, num_novel + 1):
        mc = (y == c) if w is None else ((y == c) & (w > 0))
        if not mc.any():
            continue
        idx = torch.nonzero(mc, as_tuple=False).squeeze(-1)
        if idx.numel() > max_pts_per_cls:
            perm = torch.randperm(idx.numel(), device=device)[:max_pts_per_cls]
            idx = idx[perm]
        zc = z[idx]  # [K, D] L2-normalized with gradient
        pos = (zc @ p_fg_ema[c - 1]) / tau_con  # [K]

        # 19 negative prototypes: other 9 novel + 10 individual base prototypes
        other_mask = torch.ones((num_novel,), dtype=torch.bool, device=device)
        other_mask[c - 1] = False
        neg_protos = torch.cat([p_fg_ema[other_mask], P10_ema], dim=0)  # [19, D]
        neg_proto_logits = (zc @ neg_protos.T) / tau_con  # [K, 19]

        # Normalized hard support negative-control summary (1 composite boundary slot)
        hn = hard_neg_ema.get(c, None)
        if hn is not None and hn.shape[0] > 0:
            hn_logits = (zc @ hn.T) / tau_con  # [K, K_neg]
            hn_slot = torch.logsumexp(hn_logits, dim=1, keepdim=True) - float(np.log(hn.shape[0]))
            all_logits = torch.cat([pos.unsqueeze(1), neg_proto_logits, hn_slot], dim=1)  # [K, 21]
        else:
            all_logits = torch.cat([pos.unsqueeze(1), neg_proto_logits], dim=1)  # [K, 20]

        nll = torch.logsumexp(all_logits, dim=1) - pos  # [K]
        if w is not None:
            wc = w[idx].detach()
            cls_losses.append((nll * wc).sum() / wc.sum().clamp_min(1e-6))
        else:
            cls_losses.append(nll.mean())

    if not cls_losses:
        return z.sum() * 0.0
    return torch.stack(cls_losses).mean()


def _load_scene_raw_and_vox(sc: str):
    """CPU worker for pipelined teacher feature extraction during online EMA refresh."""
    coord, color, normal, raw_seg, raw_inst = load_raw_scene("train", sc)
    n_full = coord.shape[0]
    cs1 = CenterShift(apply_z=True)
    gs = GridSample(
        grid_size=0.02, hash_type="fnv", mode="train",
        keys=("coord", "color", "normal"),
        return_grid_coord=True, return_inverse=True,
    )
    cs2 = CenterShift(apply_z=False)
    nc = NormalizeColor()
    d = nc(cs2(gs(cs1(dict(coord=coord.copy(), color=color.copy(), normal=normal.copy())))))
    inv = d["inverse"].astype(np.int32)
    feat = np.concatenate([d["color"], d["normal"]], axis=1).astype(np.float32)
    n_vox = d["coord"].shape[0]
    first_idx = np.zeros(n_vox, dtype=np.int32)
    first_idx[inv] = np.arange(n_full, dtype=np.int32)
    return sc, d["coord"].astype(np.float32), d["grid_coord"].astype(np.int32), feat, first_idx, raw_seg, raw_inst


@torch.no_grad()
def refresh_ocsb_from_teacher(
    teacher: FullBackbonePTv3,
    base_scans: list,
    base_ids: list,
    sp_obj: dict,
    novel_ids: list,
    u_scans: list,
    u_map: dict,
    full_cache_fold: str,
    fold: int,
    num_novel: int,
    k_shot: int,
    device: torch.device,
    beta_omit: float = 0.5,
    bg_ratio: float = 1.0,
    use_mp: bool = False,
    abs_prob_weight: bool = False,
    fg_damp: bool = True,
    bridge_mp_expand: bool = False,
    wb_all_pos: bool = False,
    zcau_eps: float = 0.0,
    zcau_power: float = 0.5,
    dual_csls_w: bool = False,
    k_recip: int = 0,
    paddle_lam: float = 0.0,
    vlm_pack: dict = None,
    vlm_alpha_txt: float = 0.6,
    mm_no_bridge: bool = False,
    edge_map: dict = None,
    tau: float = 0.15,
    neg_quantile: float = 0.999,
):
    """In-memory periodic refresh using adapted EMA teacher (~60-80s, zero disk bank writes)."""
    t0 = time.time()
    teacher.eval()
    D = teacher.feat_dim

    def extract_batch_feat(coord, grid_coord, feat):
        batch = dict(
            coord=torch.from_numpy(coord).to(device),
            grid_coord=torch.from_numpy(grid_coord).to(device),
            feat=torch.from_numpy(feat).to(device),
            offset=torch.tensor([coord.shape[0]], dtype=torch.long, device=device),
        )
        return teacher.extract_feat(batch)

    # 1. Adapted P_base10 strictly from stratified 40% D_base scans
    base_sums = torch.zeros((len(base_ids), D), dtype=torch.float64, device=device)
    base_cnts = torch.zeros((len(base_ids),), dtype=torch.float64, device=device)
    rng = np.random.default_rng(42)
    with ThreadPoolExecutor(max_workers=2) as ex:
        for sc, c, gc, ft, fidx, raw_seg, _ in ex.map(_load_scene_raw_and_vox, base_scans):
            z_vox = extract_batch_feat(c, gc, ft)
            v_raw = raw_seg[fidx]
            for bi, bid in enumerate(base_ids):
                idx = np.nonzero(v_raw == bid)[0]
                if idx.size > 0:
                    if idx.size > 400:
                        idx = rng.choice(idx, 400, replace=False)
                    z_sub = z_vox[torch.from_numpy(idx).to(device)]
                    base_sums[bi] += z_sub.double().sum(dim=0)
                    base_cnts[bi] += float(idx.size)
    P10 = F.normalize((base_sums / base_cnts.clamp_min(1.0).unsqueeze(1)).float(), dim=-1)

    # 2. Adapted Support S prototypes & clean negative controls N_c
    by_sc = {}
    for it in sp_obj["support"]:
        by_sc.setdefault(it["scene_id"], []).append(it)
    sup_sc_list = sorted(by_sc.keys())
    z_sup_l, y_sup_l, r_sup_l, vsp_sup_l, nsp_sup_l = [], [], [], [], []
    cls_inst_r = {c: [] for c in range(1, num_novel + 1)}
    cls_sp_r = {c: [] for c in range(1, num_novel + 1)}
    with ThreadPoolExecutor(max_workers=2) as ex:
        for sc, c, gc, ft, fidx, raw_seg, raw_inst in ex.map(_load_scene_raw_and_vox, sup_sc_list):
            z_vox = extract_batch_feat(c, gc, ft)
            sp_ids_full = np.load(os.path.join(full_cache_fold, "train", f"{sc}.npz"))["sp_ids"]
            v_sp = sp_ids_full[fidx].astype(np.int64)
            n_sp = int(sp_ids_full.max()) + 1
            v_raw = raw_seg[fidx]
            v_inst = raw_inst[fidx]
            v_gt = map_raw_to_novel_labels(raw_seg, novel_ids)[fidx]
            sup_lbl = np.full(z_vox.shape[0], -1, dtype=np.int32)
            sup_lbl[v_gt == 0] = 0
            for s_it in by_sc[sc]:
                cid, iid, n_idx = s_it["orig_class_id"], s_it["instance_id"], s_it["novel_idx"]
                m = ((v_raw == cid) & (v_inst == iid)) if iid >= 0 else (v_raw == cid)
                sup_lbl[m] = n_idx
                if use_mp and m.any():
                    idx_m = np.nonzero(m)[0]
                    z_sub = z_vox[torch.from_numpy(idx_m).to(device)]
                    cls_inst_r[n_idx].append(F.normalize(z_sub.mean(dim=0), dim=-1))
                    sp_sub = v_sp[idx_m]
                    u_sps, cnts = np.unique(sp_sub, return_counts=True)
                    for usp, cnt in zip(u_sps, cnts):
                        if cnt >= 15:
                            loc = np.nonzero(sp_sub == usp)[0]
                            cls_sp_r[n_idx].append(F.normalize(z_sub[torch.from_numpy(loc).to(device)].mean(dim=0), dim=-1))
            z_sup_l.append(z_vox)
            y_sup_l.append(torch.from_numpy(sup_lbl).to(device))
            r_sup_l.append(torch.from_numpy(v_raw.astype(np.int32)).to(device))
            vsp_sup_l.append(torch.from_numpy(v_sp).to(device))
            nsp_sup_l.append(n_sp)
    p_fg = compute_support_prototypes_eq2(z_sup_l, y_sup_l, num_novel + 1, device)[1:]
    neg_ctrl = build_support_negative_controls_eq8(z_sup_l, y_sup_l, r_sup_l, vsp_sup_l, nsp_sup_l, num_novel)
    sub_banks_r = None
    if use_mp:
        sub_banks_r = []
        for c in range(1, num_novel + 1):
            if k_shot > 1 and len(cls_inst_r[c]) > 1:
                sub_banks_r.append(torch.stack(cls_inst_r[c], dim=0))
            else:
                sub_banks_r.append(p_fg[c - 1].unsqueeze(0))

    # 3. Adapted Unlabeled U superpoint features (pooled by invariant ScanNet superpoint IDs, 32-scene chunks)
    z_u_l, v_u_l, gt_u_l, u_list, offsets = [], [], [], [], [0]
    with ThreadPoolExecutor(max_workers=2) as ex:
        for st_c in range(0, len(u_scans), 32):
            chunk_sc = u_scans[st_c:st_c + 32]
            for sc, c, gc, ft, fidx, _, _ in ex.map(_load_scene_raw_and_vox, chunk_sc):
                it = u_map[sc]
                n_sp = int(it["n_sp"])
                z_vox = extract_batch_feat(c, gc, ft)
                sp_ids_full = np.load(os.path.join(full_cache_fold, "train", f"{sc}.npz"))["sp_ids"]
                v_sp_t = torch.from_numpy(sp_ids_full[fidx].astype(np.int64)).to(device)
                z_sp, val_sp, _ = pool_superpoints_eq1(z_vox, v_sp_t, n_sp)
                z_u_l.append(z_sp.cpu())
                v_u_l.append(val_sp.cpu())
                gt_u_l.append(it["sp_gt"])
                u_list.append(it)
                offsets.append(offsets[-1] + n_sp)

    z_u = torch.cat(z_u_l, dim=0).to(device)
    val_u = torch.cat(v_u_l, dim=0).to(device)
    sp_gt_all = np.concatenate(gt_u_l, axis=0)
    sp_vox = np.concatenate([np.bincount(it["v_sp"], minlength=int(it["n_sp"])) for it in u_list], axis=0)

    if vlm_pack is not None:
        zvl_u = torch.cat([vlm_pack["sp_vlm"][sc].float() for sc in u_scans], dim=0).to(device)
        T_b = vlm_pack["T20"][base_ids].to(device)
        T_n = vlm_pack["T20"][novel_ids].to(device)
        Pvl_b = vlm_pack["P_vl_base"][fold].to(device)
        pvl_fg = vlm_pack["sup_glob_vl"][(fold, k_shot)].to(device)
        sb_vl = [t.to(device) for t in vlm_pack["sup_inst_vl"][(fold, k_shot)]]
        neg_vl = {c: v.float().to(device) for c, v in vlm_pack["sup_neg_vl"][(fold, k_shot)].items()}
        p_sp, w_sp, role_sp, out = run_mm_ocsb_raw_eq8_export(
            z_u, zvl_u, val_u, p_fg, sub_banks_r, P10,
            pvl_fg, sb_vl, Pvl_b, T_b, T_n, neg_ctrl, neg_vl, sp_vox,
            alpha_txt=vlm_alpha_txt, tau_vis=tau, neg_quantile=neg_quantile, fg_damp=fg_damp, bg_ratio=bg_ratio, no_bridge=mm_no_bridge,
        )
        del zvl_u, T_b, T_n, Pvl_b, pvl_fg, sb_vl, neg_vl
    else:
        if use_mp:
            out = run_ocsb_nodz_atg(
                z_u, val_u, p_fg, sub_banks_r, P10, neg_ctrl,
                tau=tau, kappa=1.0, neg_quantile=neg_quantile, top_k_neg=32, top_k_bridge=16,
                wb_all_pos=wb_all_pos, zcau_eps=zcau_eps, zcau_power=zcau_power, k_recip=k_recip,
            )
            if bridge_mp_expand and k_shot == 1:
                sub_banks_exp = expand_sub_banks_from_bridges(z_u, out, p_fg, k_clusters=3, min_cluster_sz=3)
                out = run_ocsb_nodz_atg(
                    z_u, val_u, p_fg, sub_banks_exp, P10, neg_ctrl,
                    tau=tau, kappa=1.0, neg_quantile=neg_quantile, top_k_neg=32, top_k_bridge=16,
                    wb_all_pos=wb_all_pos, zcau_eps=zcau_eps, zcau_power=zcau_power, k_recip=k_recip,
                )
        else:
            out = run_ocsb_v2(
                z_u, val_u, p_fg, P10, neg_ctrl,
                tau=tau, kappa=1.0, neg_quantile=neg_quantile, top_k_neg=32, top_k_bridge=16,
            )
        if paddle_lam > 0.0:
            p_sp, w_sp, role_sp = apply_paddle_20_cap_export(
                out, z_u, val_u, P10, offsets, sp_vox, num_novel, lam_mdl=paddle_lam, tau=tau, fg_damp=fg_damp,
            )
        else:
            p_sp, w_sp, role_sp = export_sp_labels_with_roles(
                out, val_u, num_novel, sp_vox,
                beta_omit=beta_omit, bg_ratio=bg_ratio, use_mp_tiered=use_mp, abs_prob_weight=abs_prob_weight, fg_damp=fg_damp,
            )
    if dual_csls_w and use_mp:
        out_z = run_ocsb_nodz_atg(
            z_u, val_u, p_fg, sub_banks_r, P10, neg_ctrl,
            tau=tau, kappa=1.0, neg_quantile=neg_quantile, top_k_neg=32, top_k_bridge=16,
            wb_all_pos=wb_all_pos, zcau_eps=0.15,
        )
        p_sp, w_sp, role_sp = apply_dual_space_filter(p_sp, w_sp, role_sp, out, out_z, num_novel)
        del out_z
    neg_bits = build_neg_bitmask(p_sp, out["P_bar"], num_novel, th=0.005)
    aud = audit_bank(out, p_sp, sp_gt_all, u_list, offsets, fold, num_novel)

    sp_bank = {}
    neg_bank = {}
    for i, sc in enumerate(u_scans):
        off, ed = offsets[i], offsets[i + 1]
        sp_bank[sc] = (p_sp[off:ed].copy(), w_sp[off:ed].copy(), role_sp[off:ed].copy())
        neg_bank[sc] = neg_bits[off:ed].copy()
    if edge_map:
        z_sp_map_r = {sc: z_u_l[i].numpy() for i, sc in enumerate(u_scans)}
        sp_bank = apply_spatial_adj_completion(sp_bank, z_sp_map_r, edge_map, num_novel)

    hard_negs = build_hard_neg_bank(p_fg, neg_ctrl, top_k=32)
    del z_u, val_u, out
    torch.cuda.empty_cache()
    aud["refresh_sec"] = round(time.time() - t0, 1)
    return sp_bank, neg_bank, P10.detach(), p_fg.detach(), hard_negs, aud


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, choices=[0, 1])
    ap.add_argument("--shot", type=int, required=True, choices=[1, 5])
    ap.add_argument("--split-id", type=int, default=0)
    ap.add_argument("--layer", default="dec0_dec2", choices=["dec0", "dec0_dec2"])
    ap.add_argument("--split-json", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache-dir", required=True, help="Slim local cache dir (f{fold}) for fast inverse_idx")
    ap.add_argument("--full-cache-dir", required=True, help="Full cache dir (f{fold}) containing sp_ids")
    ap.add_argument("--prep-cache", required=True, help="Step-0 prep_f{fold}_{layer}.pt cache")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr-enc", type=float, default=1e-4)
    ap.add_argument("--lr-dec", type=float, default=3e-4)
    ap.add_argument("--lr-head", type=float, default=3e-3)
    ap.add_argument("--u-weight", type=float, default=0.5)
    ap.add_argument("--lovasz-w", type=float, default=0.5)
    ap.add_argument("--beta-omit", type=float, default=0.5, help="Omission-aware recovery emphasis (Eq 16)")
    ap.add_argument("--sel-weight", type=float, default=0.05, help="Selective feature margin loss weight (Eq 17)")
    ap.add_argument("--sel-u-min-w", type=float, default=0.75, help="Min pseudo-label weight for unlabeled L_select")
    ap.add_argument("--tau-con", type=float, default=0.15)
    ap.add_argument("--ema-decay", type=float, default=0.99)
    ap.add_argument("--ema-warmup", type=int, default=100)
    ap.add_argument("--refresh-steps", type=int, nargs="*", default=[350])
    ap.add_argument("--bg-ratio-init", type=float, default=1.0, help="Step-0 BG-to-FG volume ratio")
    ap.add_argument("--bg-ratio-refresh", type=float, default=1.0, help="Post-refresh BG-to-FG volume ratio")
    ap.add_argument("--use-mp", action="store_true", help="Enable clean support multi-prototype (attn_g) + noDZ + class-capped BG")
    ap.add_argument("--abs-prob-weight", action="store_true", help="Use raw post-bridge probability P_bar as pointwise loss weight (no q75/clip)")
    ap.add_argument("--decoupled-u-ce", action="store_true", help="Use FG/BG separately normalized weighted CE on unlabeled scenes")
    ap.add_argument("--u-balanced-ce", action="store_true", help="Use class-balanced weighted CE over present classes on unlabeled scenes")
    ap.add_argument("--u-lovasz-w", type=float, default=0.0, help="Optional Lovasz loss weight on unlabeled pseudo-labeled points (0=off, e.g. 0.5)")
    ap.add_argument("--no-fg-damp", action="store_true", help="Disable sqrt(median/N_c) damping on oversized foreground classes")
    ap.add_argument("--bridge-mp-expand", action="store_true", help="Expand 1-shot sub-prototypes with K-means centroids of validated bridges")
    ap.add_argument("--wb-all-pos", action="store_true", help="Compute bridge weight w_B over all non-bridge superpoints with positive counterfactual gain")
    ap.add_argument("--zcau-eps", type=float, default=0.0, help="Uncentered second-moment ZCA shrinkage whitening eps before bridging (0=off, e.g. 0.15)")
    ap.add_argument("--zcau-power", type=float, default=0.5, help="Whitening inverse power (0.5=full ZCA, 0.25=mild whitening)")
    ap.add_argument("--zcau-step0-only", action="store_true", help="Apply ZCAu whitening only at Step-0 frozen base backbone (not at Step-350 adapted EMA teacher)")
    ap.add_argument("--online-fill-after", type=int, default=0, help="After this step, fill ignored (-1) unlabeled points with high-conf EMA teacher predictions (0=off)")
    ap.add_argument("--online-fill-tau", type=float, default=0.90, help="Confidence threshold for EMA teacher online fill on ignored (-1) points")
    ap.add_argument("--copy-paste", type=int, default=0, help="Number of clean support novel instances to paste into each unlabeled scene (0=off)")
    ap.add_argument("--cp-prob", type=float, default=1.0, help="Probability of applying copy-paste per unlabeled scene")
    ap.add_argument("--cp-max-pts", type=int, default=4096, help="Max voxelized points per pasted support instance")
    ap.add_argument("--spatial-adj", action="store_true", help="Enable 2-hop intra-scene 3D superpoint physical adjacency completion on ignored (-1) superpoints")
    ap.add_argument("--edge-dir", default="", help="Dir containing precomputed {scene_id}.npz spatial adjacency edges")
    ap.add_argument("--oracle-ub", default="none", choices=["none", "clean_covered", "all_sp"], help="Diagnostic upper-bound mode only")
    ap.add_argument("--base-replay", type=float, default=0.0, help="Clean 40% D_base base-as-BG replay + aux base head weight (0=off, e.g. 0.25)")
    ap.add_argument("--focal-base-replay", action="store_true", help="Use Focal (1-p_bg)^2 * (-log p_bg) for base-as-BG replay so easy BG does not shift global BG bias")
    ap.add_argument("--u-gce", type=float, default=0.0, help="Generalized Cross-Entropy q on unlabeled foreground (0=standard CE, e.g. 0.7)")
    ap.add_argument("--neg-learn", type=float, default=0.0, help="U2PL/LASS3D negative learning weight on ignored (-1) points (0=off, e.g. 0.2)")
    ap.add_argument("--dual-csls-w", action="store_true", help="Prune Raw-vs-ZCAu disagreements and weight FG by sqrt(P_raw * P_zca)")
    ap.add_argument("--k-recip", type=int, default=0, help="Mutual k-reciprocal gating in OASB (0=off, e.g. 64)")
    ap.add_argument("--paddle-lam", type=float, default=0.0, help="Per-scene capped (B+N)-class PADDLE MDL sparsity prior weight (0=off, e.g. 0.5)")
    ap.add_argument("--elr-weight", type=float, default=0.0, help="Early-Learning Regularization weight on unlabeled pseudo-labeled points (0=off, e.g. 1.0)")
    ap.add_argument("--orth-head", type=float, default=0.0, help="Novel classifier weight orthogonality penalty (0=off, e.g. 0.2)")
    ap.add_argument("--refresh-fallback", action="store_true", help="Preserve Step-0 FG pseudo-labels for any class whose EMA refresh drops to 0 FG superpoints")
    ap.add_argument("--vlm-pack", default="", help="Path to precomputed RegionPLC VLM pack .pt for multimodal mode")
    ap.add_argument("--vlm-mode", default="none", choices=["none", "gfsvl", "gfsvl_plus", "mm_nobridge", "mm_ocsb"], help="Multimodal pseudo-label mode")
    ap.add_argument("--vlm-alpha-txt", type=float, default=0.6, help="Text logit weight in variance-matched dual-modal scoring")
    ap.add_argument("--live-step0", action="store_true", help="Extract Step-0 3D-OCSB features live from loaded --ckpt instead of prep-cache features (for adapted SSL ckpts)")
    ap.add_argument("--dbase-sample", type=int, default=120, help="Stratified D_base scans per EMA refresh")
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--save-ckpt", default="")
    args = ap.parse_args()

    t0 = time.time()
    cfg = json.load(open(args.split_json, "r", encoding="utf-8"))
    novel_ids = cfg["novel_ids"]
    novel_names = cfg["novel_names"]
    base_ids = cfg["base_ids"]
    val_scenes = cfg["query_val_scenes"]
    num_novel = len(novel_ids)
    sp_obj = cfg["splits"][args.split_id]
    u_scenes = sp_obj["unlabeled_all_scans"]
    d_base_rooms = set(cfg["d_base_rooms"])
    device = torch.device("cuda:0")

    seed = 1000 + args.split_id
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # Identify strictly disjoint D_base scan subset for EMA teacher P_base10 refresh
    scannet_train_dir = os.path.join(_BASE, "data/scannet200_gfs/train")
    all_base_scans = sorted([
        os.path.basename(p) for p in glob.glob(os.path.join(scannet_train_dir, "scene*"))
        if os.path.isdir(p) and os.path.basename(p).split("_")[0] in d_base_rooms
    ])
    adapt_set = set(u_scenes) | set(it["scene_id"] for it in sp_obj["support"])
    assert len(set(all_base_scans) & adapt_set) == 0, "PROTOCOL VIOLATION: D_base overlaps D_adapt!"
    if args.dbase_sample > 0 and len(all_base_scans) > args.dbase_sample:
        idx_sel = np.linspace(0, len(all_base_scans) - 1, num=args.dbase_sample).astype(int)
        base_scans_refresh = [all_base_scans[i] for i in idx_sel]
    else:
        base_scans_refresh = all_base_scans

    # 1. Step-0 frozen 3D-OCSB initialization from precomputed .pt cache (~2-5s)
    ck_prep = torch.load(args.prep_cache, map_location="cpu", weights_only=False)
    u_map = ck_prep["u_light_map"]
    P10_ema = ck_prep["P_base10"].to(device).detach()
    sp_cache = ck_prep["sp_cache"]

    # Ensure every unlabeled scene in this split_id is present in sp_cache & u_map
    missing_u = [sc for sc in u_scenes if sc not in sp_cache or sc not in u_map]
    if missing_u:
        with ThreadPoolExecutor(max_workers=4) as ex:
            miss_mem = dict(ex.map(
                load_adapt_scene,
                [(sc, args.full_cache_dir, novel_ids, args.layer) for sc in missing_u],
            ))
        for sc in missing_u:
            it_m = miss_mem[sc]
            zv = project_voxels(torch.from_numpy(it_m["h_vox"].astype(np.float32)).to(device), None)
            vsp_t = torch.from_numpy(it_m["v_sp"]).to(device)
            zs, vs, _ = pool_superpoints_eq1(zv, vsp_t, int(it_m["n_sp"]))
            sp_cache[sc] = (zs.cpu(), vs.cpu())
            u_map[sc] = dict(v_sp=it_m["v_sp"], n_sp=int(it_m["n_sp"]), sp_gt=it_m["sp_gt"], v_gt=it_m["v_gt"])
        del miss_mem

    if args.split_id == 0 and (not args.use_mp):
        sp_pack = ck_prep["sup_pack"][args.shot]
        p_fg_ema = sp_pack["p_s"][1:].to(device).detach()
        neg_0 = {c: v.to(device) for c, v in sp_pack["neg_controls"].items()}
        sub_banks0 = None
    else:
        sup_sc_set = sorted(set(it["scene_id"] for it in sp_obj["support"]))
        with ThreadPoolExecutor(max_workers=4) as ex:
            sup_mem0 = dict(ex.map(
                load_adapt_scene,
                [(sc, args.full_cache_dir, novel_ids, args.layer) for sc in sup_sc_set],
            ))
        by_sc0 = {}
        for it_s in sp_obj["support"]:
            by_sc0.setdefault(it_s["scene_id"], []).append(it_s)
        z_sl, y_sl, r_sl, vsp_sl, nsp_sl = [], [], [], [], []
        for sc in sup_sc_set:
            it_sc = sup_mem0[sc]
            zv = project_voxels(torch.from_numpy(it_sc["h_vox"].astype(np.float32)).to(device), None)
            v_raw, v_inst, v_sp = it_sc["v_raw"], it_sc["v_inst"], it_sc["v_sp"]
            v_gt = map_raw_to_novel_labels(v_raw, novel_ids)
            sup_lbl = np.full(zv.shape[0], -1, dtype=np.int32)
            sup_lbl[v_gt == 0] = 0
            for s_it in by_sc0[sc]:
                cid, iid, n_idx = s_it["orig_class_id"], s_it["instance_id"], s_it["novel_idx"]
                m = ((v_raw == cid) & (v_inst == iid)) if iid >= 0 else (v_raw == cid)
                sup_lbl[m] = n_idx
            z_sl.append(zv)
            y_sl.append(torch.from_numpy(sup_lbl).to(device))
            r_sl.append(torch.from_numpy(v_raw.astype(np.int32)).to(device))
            vsp_sl.append(torch.from_numpy(v_sp.astype(np.int64)).to(device))
            nsp_sl.append(int(it_sc["n_sp"]))
        p_fg_ema = compute_support_prototypes_eq2(z_sl, y_sl, num_novel + 1, device)[1:].detach()
        neg_0 = build_support_negative_controls_eq8(z_sl, y_sl, r_sl, vsp_sl, nsp_sl, num_novel)
        if args.use_mp:
            p_glob0, sub_banks0 = build_clean_support_multiprotos(sp_obj["support"], sup_mem0, num_novel, args.shot, device)
            p_fg_ema = p_glob0.detach()
        else:
            sub_banks0 = None
        del sup_mem0

    z_l, v_l, gt_l, u_l, offs = [], [], [], [], [0]
    for sc in u_scenes:
        zs, vs = sp_cache[sc]
        z_l.append(zs)
        v_l.append(vs)
        it = u_map[sc]
        u_l.append(it)
        gt_l.append(it["sp_gt"])
        offs.append(offs[-1] + int(it["n_sp"]))
    z_u0 = torch.cat(z_l, dim=0).to(device)
    val_u0 = torch.cat(v_l, dim=0).to(device)
    sp_gt0 = np.concatenate(gt_l, axis=0)
    sp_vox0 = np.concatenate([np.bincount(it["v_sp"], minlength=int(it["n_sp"])) for it in u_l], axis=0)

    vlm_pack = torch.load(args.vlm_pack, map_location="cpu", weights_only=False) if (args.vlm_pack and args.vlm_mode != "none") else None
    out0 = None
    if args.vlm_mode == "gfsvl" and vlm_pack is not None:
        gfs_bank = vlm_pack["gfsvl_banks"][(args.fold, args.shot)]
        p_sp0 = np.concatenate([gfs_bank[sc] for sc in u_scenes], axis=0).astype(np.int8)
        w_sp0 = (p_sp0 > 0).astype(np.float32)
        role_sp0 = np.where(p_sp0 > 0, np.int8(1), np.int8(-1))
        if args.bg_ratio_init != 0.0:
            zvl_g = torch.cat([vlm_pack["sp_vlm"][sc].float() for sc in u_scenes], dim=0).to(device)
            T_bg_g = vlm_pack["T20"][base_ids].to(device)
            T_nv_g = vlm_pack["T20"][novel_ids].to(device)
            bg_max = (zvl_g @ T_bg_g.T).max(dim=1).values
            nv_max = (zvl_g @ T_nv_g.T).max(dim=1).values
            bg_margin = (bg_max - nv_max).detach().cpu().numpy()
            val_np_g = val_u0.detach().cpu().numpy()
            bg_cand = np.nonzero(val_np_g & (p_sp0 < 0) & (bg_margin > 0.0))[0]
            if bg_cand.size > 0:
                if args.bg_ratio_init < 0.0:
                    sel_bg = bg_cand
                else:
                    fg_vol = int(sp_vox0[p_sp0 > 0].sum())
                    target_bg_vol = int(round(args.bg_ratio_init * fg_vol))
                    ord_bg = bg_cand[np.argsort(-bg_margin[bg_cand])]
                    csum = np.cumsum(sp_vox0[ord_bg])
                    k_bg = int(np.searchsorted(csum, target_bg_vol)) + 1
                    sel_bg = ord_bg[:min(k_bg, ord_bg.size)] if target_bg_vol > 0 else np.zeros((0,), dtype=np.int64)
                if sel_bg.size > 0:
                    p_sp0[sel_bg] = np.int8(0)
                    w_sp0[sel_bg] = np.float32(1.0)
                    role_sp0[sel_bg] = np.int8(0)
            del zvl_g, T_bg_g, T_nv_g, bg_max, nv_max
        neg_bits0 = np.zeros(p_sp0.shape[0], dtype=np.int32)
        fg_m = p_sp0 > 0
        tp_m = fg_m & (p_sp0 == sp_gt0)
        bg_m = p_sp0 == 0
        bg_tp = bg_m & (sp_gt0 == 0)
        p_u = 100.0 * tp_m.sum() / max(1, fg_m.sum())
        r_u = 100.0 * tp_m.sum() / max(1, (sp_gt0 > 0).sum())
        f1_u = 2.0 * p_u * r_u / max(1e-6, p_u + r_u)
        bg_p_u = 100.0 * bg_tp.sum() / max(1, bg_m.sum()) if bg_m.any() else 0.0
        bg_r_u = 100.0 * bg_m.sum() / max(1, (sp_gt0 == 0).sum()) if bg_m.any() else 0.0
        aud0 = dict(auroc=0.0, all_prec=float(p_u), all_rec=float(r_u), all_f1=float(f1_u), c_prec=0.0, c_rec=0.0, bg_prec=float(bg_p_u), bg_pass=float(bg_r_u), active_nv=int(sum(1 for c in range(1, num_novel + 1) if (p_sp0 == c).any())))
    elif args.vlm_mode == "gfsvl_plus" and vlm_pack is not None:
        zvl_u0 = torch.cat([vlm_pack["sp_vlm"][sc].float() for sc in u_scenes], dim=0).to(device)
        T_b0 = vlm_pack["T20"][base_ids].to(device)
        T_n0 = vlm_pack["T20"][novel_ids].to(device)
        Pvl_b0 = vlm_pack["P_vl_base"][args.fold].to(device)
        pvl_fg0 = vlm_pack["sup_glob_vl"][(args.fold, args.shot)].to(device)
        sb_vl0 = [t.to(device) for t in vlm_pack["sup_inst_vl"][(args.fold, args.shot)]]
        p_sp0, w_sp0, role_sp0 = run_gfsvl_plus_export(
            z_u0, zvl_u0, val_u0, p_fg_ema, sub_banks0, P10_ema,
            pvl_fg0, sb_vl0, Pvl_b0, T_b0, T_n0, offs, sp_vox0,
            alpha_txt=args.vlm_alpha_txt, tau_vis=0.15, ps_th=0.60, ai_th=0.90, bg_ratio=args.bg_ratio_init,
        )
        del zvl_u0, T_b0, T_n0, Pvl_b0, pvl_fg0, sb_vl0
        neg_bits0 = np.zeros(p_sp0.shape[0], dtype=np.int32)
        fg_m = p_sp0 > 0
        tp_m = fg_m & (p_sp0 == sp_gt0)
        bg_m = p_sp0 == 0
        bg_tp = bg_m & (sp_gt0 == 0)
        p_u = 100.0 * tp_m.sum() / max(1, fg_m.sum())
        r_u = 100.0 * tp_m.sum() / max(1, (sp_gt0 > 0).sum())
        f1_u = 2.0 * p_u * r_u / max(1e-6, p_u + r_u)
        bg_p_u = 100.0 * bg_tp.sum() / max(1, bg_m.sum()) if bg_m.any() else 0.0
        bg_r_u = 100.0 * bg_m.sum() / max(1, (sp_gt0 == 0).sum()) if bg_m.any() else 0.0
        aud0 = dict(auroc=0.0, all_prec=float(p_u), all_rec=float(r_u), all_f1=float(f1_u), c_prec=0.0, c_rec=0.0, bg_prec=float(bg_p_u), bg_pass=float(bg_r_u), active_nv=int(sum(1 for c in range(1, num_novel + 1) if (p_sp0 == c).any())))
    elif args.vlm_mode in ("mm_ocsb", "mm_nobridge") and vlm_pack is not None:
        zvl_u0 = torch.cat([vlm_pack["sp_vlm"][sc].float() for sc in u_scenes], dim=0).to(device)
        T_b0 = vlm_pack["T20"][base_ids].to(device)
        T_n0 = vlm_pack["T20"][novel_ids].to(device)
        Pvl_b0 = vlm_pack["P_vl_base"][args.fold].to(device)
        pvl_fg0 = vlm_pack["sup_glob_vl"][(args.fold, args.shot)].to(device)
        sb_vl0 = [t.to(device) for t in vlm_pack["sup_inst_vl"][(args.fold, args.shot)]]
        neg_vl0 = {c: v.float().to(device) for c, v in vlm_pack["sup_neg_vl"][(args.fold, args.shot)].items()}
        p_sp0, w_sp0, role_sp0, out0 = run_mm_ocsb_raw_eq8_export(
            z_u0, zvl_u0, val_u0, p_fg_ema, sub_banks0, P10_ema,
            pvl_fg0, sb_vl0, Pvl_b0, T_b0, T_n0, neg_0, neg_vl0, sp_vox0,
            alpha_txt=args.vlm_alpha_txt, tau_vis=0.15, neg_quantile=0.999, fg_damp=(not args.no_fg_damp), bg_ratio=args.bg_ratio_init, no_bridge=(args.vlm_mode == "mm_nobridge"),
        )
        del zvl_u0, T_b0, T_n0, Pvl_b0, pvl_fg0, sb_vl0, neg_vl0
        neg_bits0 = build_neg_bitmask(p_sp0, out0["P_bar"], num_novel, th=0.005)
        aud0 = audit_bank(out0, p_sp0, sp_gt0, u_l, offs, args.fold, num_novel)
    else:
        if args.use_mp:
            out0 = run_ocsb_nodz_atg(z_u0, val_u0, p_fg_ema, sub_banks0, P10_ema, neg_0, tau=0.15, kappa=1.0, neg_quantile=0.999, top_k_neg=32, top_k_bridge=16, wb_all_pos=args.wb_all_pos, zcau_eps=args.zcau_eps, zcau_power=args.zcau_power, k_recip=args.k_recip)
            if args.bridge_mp_expand and args.shot == 1:
                sub_banks0_exp = expand_sub_banks_from_bridges(z_u0, out0, p_fg_ema, k_clusters=3, min_cluster_sz=3)
                out0 = run_ocsb_nodz_atg(z_u0, val_u0, p_fg_ema, sub_banks0_exp, P10_ema, neg_0, tau=0.15, kappa=1.0, neg_quantile=0.999, top_k_neg=32, top_k_bridge=16, wb_all_pos=args.wb_all_pos, zcau_eps=args.zcau_eps, zcau_power=args.zcau_power, k_recip=args.k_recip)
        else:
            out0 = run_ocsb_v2(z_u0, val_u0, p_fg_ema, P10_ema, neg_0, tau=0.15, kappa=1.0, neg_quantile=0.999, top_k_neg=32, top_k_bridge=16)
        if args.paddle_lam > 0.0:
            p_sp0, w_sp0, role_sp0 = apply_paddle_20_cap_export(
                out0, z_u0, val_u0, P10_ema, offs, sp_vox0, num_novel, lam_mdl=args.paddle_lam, tau=0.15, fg_damp=(not args.no_fg_damp),
            )
        else:
            p_sp0, w_sp0, role_sp0 = export_sp_labels_with_roles(
                out0, val_u0, num_novel, sp_vox0,
                beta_omit=args.beta_omit, bg_ratio=args.bg_ratio_init,
                use_mp_tiered=args.use_mp, abs_prob_weight=args.abs_prob_weight, fg_damp=(not args.no_fg_damp),
            )
        if args.dual_csls_w and args.use_mp:
            out0_z = run_ocsb_nodz_atg(z_u0, val_u0, p_fg_ema, sub_banks0, P10_ema, neg_0, tau=0.15, kappa=1.0, neg_quantile=0.999, top_k_neg=32, top_k_bridge=16, wb_all_pos=args.wb_all_pos, zcau_eps=0.15)
            p_sp0, w_sp0, role_sp0 = apply_dual_space_filter(p_sp0, w_sp0, role_sp0, out0, out0_z, num_novel)
            del out0_z
        neg_bits0 = build_neg_bitmask(p_sp0, out0["P_bar"], num_novel, th=0.005)
        aud0 = audit_bank(out0, p_sp0, sp_gt0, u_l, offs, args.fold, num_novel)
    sp_bank = {}
    neg_bank = {}
    for i, sc in enumerate(u_scenes):
        off, ed = offs[i], offs[i + 1]
        p_c, w_c, r_c = p_sp0[off:ed].copy(), w_sp0[off:ed].copy(), role_sp0[off:ed].copy()
        if args.oracle_ub != "none":
            gt_sc = u_map[sc]["sp_gt"].astype(np.int8)
            if args.oracle_ub == "clean_covered":
                cov = (p_c >= 0) & (gt_sc >= 0)
                p_c = np.where(cov, gt_sc, np.int8(-1))
                w_c = np.where(cov, np.float32(1.0), np.float32(0.0))
                r_c = np.where(cov & (gt_sc > 0), np.int8(1), np.where(cov, np.int8(0), np.int8(-1)))
            elif args.oracle_ub == "all_sp":
                cov = gt_sc >= 0
                p_c = np.where(cov, gt_sc, np.int8(-1))
                w_c = np.where(cov, np.float32(1.0), np.float32(0.0))
                r_c = np.where(cov & (gt_sc > 0), np.int8(1), np.where(cov, np.int8(0), np.int8(-1)))
        sp_bank[sc] = (p_c, w_c, r_c)
        neg_bank[sc] = neg_bits0[off:ed].copy()
    edge_map = {}
    if args.spatial_adj and args.edge_dir:
        for sc in u_scenes:
            ep = os.path.join(args.edge_dir, f"{sc}.npz")
            if os.path.exists(ep):
                ez = np.load(ep)
                edge_map[sc] = dict(
                    edge_src=ez["edge_src"].astype(np.int32),
                    edge_dst=ez["edge_dst"].astype(np.int32),
                    edge_contact=ez["edge_contact"].astype(np.int32),
                    edge_normal_cos=ez["edge_normal_cos"].astype(np.float32),
                )
        z_sp_map0 = {sc: z_l[i].numpy() for i, sc in enumerate(u_scenes)}
        sp_bank = apply_spatial_adj_completion(sp_bank, z_sp_map0, edge_map, num_novel)
    hard_neg_ema = build_hard_neg_bank(p_fg_ema, neg_0, top_k=32)
    del ck_prep, z_u0, val_u0, out0, neg_0
    torch.cuda.empty_cache()

    refresh_audits = [dict(step=0, **aud0)]
    print(
        f"[INIT_STEP0 F{args.fold} k{args.shot}] "
        f"AUC={aud0['auroc']:.3f} All={aud0['all_prec']:.1f}/{aud0['all_rec']:.1f} F1={aud0['all_f1']:.1f} "
        f"C={aud0['c_prec']:.1f}/{aud0['c_rec']:.1f} Bg={aud0['bg_prec']:.1f}({aud0['bg_pass']:.1f}%) ({time.time()-t0:.1f}s)",
        flush=True,
    )

    # 2. Prepare support & val scenes + build student & independent EMA teacher
    sup_scenes = prepare_support_scenes(sp_obj, novel_ids)
    val_cache = preload_val_scenes(val_scenes, novel_ids)

    seg_model = build_ptv3_model(args.ckpt, num_classes=10, device=device)
    model = FullBackbonePTv3(seg_model.backbone, num_novel, layer=args.layer).to(device)
    init_head_from_support(model, sup_scenes, num_novel, device, rng)

    t_seg = build_ptv3_model(args.ckpt, num_classes=10, device=device)
    teacher = FullBackbonePTv3(t_seg.backbone, num_novel, layer=args.layer).to(device)
    teacher.load_state_dict(model.state_dict())
    for p in teacher.parameters():
        p.requires_grad = False
    teacher.eval()

    if args.live_step0:
        sp_bank, neg_bank, P10_ema, p_fg_ema, hard_neg_ema, aud0 = refresh_ocsb_from_teacher(
            teacher, base_scans_refresh, base_ids, sp_obj, novel_ids,
            u_scenes, u_map, args.full_cache_dir, args.fold, num_novel, args.shot,
            device, beta_omit=args.beta_omit, bg_ratio=args.bg_ratio_init,
            use_mp=args.use_mp, abs_prob_weight=args.abs_prob_weight, fg_damp=(not args.no_fg_damp),
            bridge_mp_expand=args.bridge_mp_expand, wb_all_pos=args.wb_all_pos,
            zcau_eps=args.zcau_eps, zcau_power=args.zcau_power, dual_csls_w=args.dual_csls_w,
            k_recip=args.k_recip, paddle_lam=args.paddle_lam,
            edge_map=(edge_map if args.spatial_adj else None), tau=0.15, neg_quantile=0.999,
        )
        refresh_audits = [dict(step=0, **aud0)]
        print(
            f"[LIVE_STEP0 F{args.fold} k{args.shot}] "
            f"AUC={aud0['auroc']:.3f} All={aud0['all_prec']:.1f}/{aud0['all_rec']:.1f} F1={aud0['all_f1']:.1f} "
            f"C={aud0['c_prec']:.1f}/{aud0['c_rec']:.1f} ({aud0['refresh_sec']:.1f}s)",
            flush=True,
        )

    enc_params, dec_params, head_params = [], [], list(model.head.parameters())
    base_aux_head = None
    base_id_lut = {int(b): idx for idx, b in enumerate(base_ids)}
    if args.base_replay > 0.0:
        base_aux_head = torch.nn.Linear(model.feat_dim, len(base_ids)).to(device)
        head_params.extend(list(base_aux_head.parameters()))
    for name, p in model.backbone.named_parameters():
        p.requires_grad = True
        if name.startswith("dec."):
            dec_params.append(p)
        else:
            enc_params.append(p)
    assert len(enc_params) > 0 and len(dec_params) > 0

    opt = torch.optim.AdamW([
        dict(params=enc_params, lr=args.lr_enc, weight_decay=1e-2),
        dict(params=dec_params, lr=args.lr_dec, weight_decay=1e-2),
        dict(params=head_params, lr=args.lr_head, weight_decay=1e-3),
    ])
    warmup = max(10, int(0.05 * args.steps))

    def lr_lambda(st):
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, args.steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    lovasz_fn = LovaszLoss(mode="multiclass", ignore_index=-1)

    u_order = rng.permutation(len(u_scenes))
    u_ptr = 0
    grad_checked = False
    refresh_set = set(args.refresh_steps)
    eval_history = []

    print(
        f"[START_SINGLE_STAGE] F{args.fold} k{args.shot} {args.layer} steps={args.steps}x{args.grad_accum} "
        f"refresh={sorted(refresh_set)} beta_omit={args.beta_omit} sel_w={args.sel_weight} "
        f"bg={args.bg_ratio_init}->{args.bg_ratio_refresh} mp={args.use_mp} absP={args.abs_prob_weight} "
        f"online_fill={args.online_fill_after}@{args.online_fill_tau} preload={time.time()-t0:.1f}s",
        flush=True,
    )

    sup_inst_bank = build_support_instance_bank(sup_scenes, num_novel, grid_size=0.02, max_pts=args.cp_max_pts) if args.copy_paste > 0 else {}

    def _prep_u_sample(sc_u_id, p_sp_sc, w_sp_sc, role_sp_sc, neg_sp_sc, vsp_arr, inv_path, sub_seed):
        sub_rng = np.random.default_rng(sub_seed)
        c_u, col_u, nrm_u, _, _ = load_raw_scene("train", sc_u_id)
        inv = np.load(inv_path)["inverse_idx"]
        p_enc = np.where((p_sp_sc > 0) & (role_sp_sc == 2), p_sp_sc.astype(np.int32) + 100, p_sp_sc.astype(np.int32))
        if args.neg_learn > 0.0:
            # Encode negative bitmask into negative label values: -(bitmask + 10) for ignored points with mask > 0
            p_enc = np.where((p_sp_sc < 0) & (neg_sp_sc > 0), -(neg_sp_sc.astype(np.int32) + 10), p_enc)
        lbl_u = p_enc[vsp_arr][inv]
        wt_u = w_sp_sc[vsp_arr][inv].astype(np.float32)
        cu_v, colu_v, noru_v, lblu_v, wu_v = voxelize_crop_with_weights(
            c_u, col_u, nrm_u, lbl_u, wt_u, point_max=65536, rng=sub_rng, center_on_fg=False,
        )
        if args.copy_paste > 0 and sup_inst_bank and sub_rng.random() < args.cp_prob:
            cu_v, colu_v, noru_v, lblu_v, wu_v = paste_support_instances(
                cu_v, colu_v, noru_v, lblu_v, wu_v, sup_inst_bank, n_paste=args.copy_paste, rng=sub_rng,
            )
        aug_st = apply_strong_3d_aug(cu_v, colu_v, noru_v, rng=sub_rng)
        aug_w = apply_weak_3d_aug(cu_v, colu_v, noru_v, rng=sub_rng) if (args.online_fill_after > 0 or args.elr_weight > 0.0) else None
        kidx = aug_st["keep_idx"]
        return aug_st, aug_w, kidx, lblu_v[kidx], wu_v[kidx]

    u_pool = ThreadPoolExecutor(max_workers=2)
    u_prefetch_q = deque()
    u_seed_ctr = seed * 100000

    def _submit_next_u():
        nonlocal u_ptr, u_order, u_seed_ctr
        if u_ptr >= len(u_order):
            u_order = rng.permutation(len(u_scenes))
            u_ptr = 0
        sc_u_id = u_scenes[int(u_order[u_ptr])]
        u_ptr += 1
        u_seed_ctr += 1
        p_sp_sc, w_sp_sc, role_sp_sc = sp_bank[sc_u_id]
        neg_sp_sc = neg_bank[sc_u_id]
        inv_path = os.path.join(args.cache_dir, "train", f"{sc_u_id}.npz")
        u_prefetch_q.append(
            u_pool.submit(_prep_u_sample, sc_u_id, p_sp_sc, w_sp_sc, role_sp_sc, neg_sp_sc, u_map[sc_u_id]["v_sp"], inv_path, u_seed_ctr)
        )

    for _ in range(4):
        _submit_next_u()

    for step in range(1, args.steps + 1):
        # Periodic in-memory EMA teacher refresh (NO restart, NO optimizer reset!)
        if step in refresh_set and args.oracle_ub != "all_sp":
            while u_prefetch_q:
                u_prefetch_q.popleft().cancel()
            prev_sp_bank = sp_bank if args.refresh_fallback else None
            sp_bank, neg_bank, P10_ema, p_fg_ema, hard_neg_ema, aud_r = refresh_ocsb_from_teacher(
                teacher, base_scans_refresh, base_ids, sp_obj, novel_ids,
                u_scenes, u_map, args.full_cache_dir, args.fold, num_novel, args.shot,
                device, beta_omit=args.beta_omit, bg_ratio=args.bg_ratio_refresh,
                use_mp=args.use_mp, abs_prob_weight=args.abs_prob_weight, fg_damp=(not args.no_fg_damp),
                bridge_mp_expand=args.bridge_mp_expand, wb_all_pos=args.wb_all_pos,
                zcau_eps=(0.0 if args.zcau_step0_only else args.zcau_eps), zcau_power=args.zcau_power, dual_csls_w=args.dual_csls_w,
                k_recip=args.k_recip, paddle_lam=args.paddle_lam,
                vlm_pack=(vlm_pack if args.vlm_mode in ("mm_ocsb", "mm_nobridge") else None), vlm_alpha_txt=args.vlm_alpha_txt, mm_no_bridge=(args.vlm_mode == "mm_nobridge"),
                edge_map=(edge_map if args.spatial_adj else None), tau=0.15, neg_quantile=0.999,
            )
            if args.refresh_fallback and prev_sp_bank is not None:
                fb_cls = []
                for c_fb in range(1, num_novel + 1):
                    cnt_new = sum(int((sp_bank[sc][0] == c_fb).sum()) for sc in u_scenes)
                    if cnt_new == 0:
                        restored = 0
                        for sc in u_scenes:
                            p_n, w_n, r_n = sp_bank[sc]
                            p_o, w_o, r_o = prev_sp_bank[sc]
                            m_fb = (p_o == c_fb) & (p_n < 0)
                            if m_fb.any():
                                p_n[m_fb] = p_o[m_fb]
                                w_n[m_fb] = w_o[m_fb]
                                r_n[m_fb] = r_o[m_fb]
                                restored += int(m_fb.sum())
                        if restored > 0:
                            fb_cls.append((c_fb, restored))
                if fb_cls:
                    print(f"  [REFRESH_FALLBACK step {step}] restored empty classes: {fb_cls}", flush=True)
            if args.oracle_ub == "clean_covered":
                for sc in u_scenes:
                    p_c, w_c, r_c = sp_bank[sc]
                    gt_sc = u_map[sc]["sp_gt"].astype(np.int8)
                    cov = (p_c >= 0) & (gt_sc >= 0)
                    sp_bank[sc] = (
                        np.where(cov, gt_sc, np.int8(-1)),
                        np.where(cov, np.float32(1.0), np.float32(0.0)),
                        np.where(cov & (gt_sc > 0), np.int8(1), np.where(cov, np.int8(0), np.int8(-1))),
                    )
            for _ in range(4):
                _submit_next_u()
            refresh_audits.append(dict(step=step, **aud_r))
            print(
                f"  [EMA_REFRESH step {step}] "
                f"AUC={aud_r['auroc']:.3f} All={aud_r['all_prec']:.1f}/{aud_r['all_rec']:.1f} F1={aud_r['all_f1']:.1f} "
                f"C={aud_r['c_prec']:.1f}/{aud_r['c_rec']:.1f} Bg={aud_r['bg_prec']:.1f}({aud_r['bg_pass']:.1f}%) "
                f"({aud_r['refresh_sec']:.1f}s)",
                flush=True,
            )

        model.train()
        opt.zero_grad(set_to_none=True)
        tot_loss_val = 0.0
        sel_loss_val = 0.0
        ramp = min(1.0, float(step) / 100.0)
        eff_u_scale = args.u_weight * ramp

        for _ in range(args.grad_accum):
            # 1. Clean Support S branch (L_sup + clean L_select)
            sc_s = sup_scenes[int(rng.integers(0, len(sup_scenes)))]
            cs_v, cols_v, nors_v, lbls_v = base_voxelize_and_crop(
                sc_s["coord"], sc_s["color"], sc_s["normal"], sc_s["lbl"],
                point_max=65536, rng=rng, center_on_fg=True,
            )
            aug_s = apply_strong_3d_aug(cs_v, cols_v, nors_v, rng=rng)
            y_s = torch.from_numpy(lbls_v[aug_s["keep_idx"]]).long().to(device)
            w_s = torch.ones_like(y_s, dtype=torch.float32)

            z_s = model.extract_feat(to_batch(aug_s, device))
            lg_s = model.head(z_s)
            loss_s = weighted_balanced_ce(lg_s, y_s, w_s, num_novel)
            if args.lovasz_w > 0 and (y_s > 0).any():
                loss_s = loss_s + args.lovasz_w * lovasz_fn(lg_s, y_s)
            if args.sel_weight > 0 and (y_s > 0).any():
                l_sel_s = selective_feature_loss(z_s, y_s, None, p_fg_ema, P10_ema, hard_neg_ema, tau_con=args.tau_con)
                loss_s = loss_s + (0.5 * args.sel_weight) * l_sel_s
                sel_loss_val += float(l_sel_s.item()) / (2.0 * float(args.grad_accum))
            (loss_s / float(args.grad_accum)).backward()
            tot_loss_val += float(loss_s.item()) / float(args.grad_accum)
            del z_s, lg_s, loss_s

            # 2. Unlabeled U branch (L_omit + unlabeled L_select, async prefetched)
            if eff_u_scale > 0.0:
                aug_st, aug_w, kidx_u, lblu_k, wu_k = u_prefetch_q.popleft().result()
                _submit_next_u()
                y_u_raw = torch.from_numpy(lblu_k).long().to(device)
                is_role1 = (y_u_raw > 0) & (y_u_raw < 100)
                neg_mask_u = torch.where(y_u_raw <= -10, -(y_u_raw + 10), torch.zeros_like(y_u_raw))
                y_u = torch.where(y_u_raw >= 100, y_u_raw - 100, torch.where(y_u_raw < 0, torch.full_like(y_u_raw, -1), y_u_raw))
                w_u = torch.from_numpy(wu_k).float().to(device)

                if args.online_fill_after > 0 and step > args.online_fill_after and aug_w is not None:
                    teacher.eval()
                    with torch.no_grad():
                        pw = F.softmax(teacher(to_batch(aug_w, device)), dim=-1)
                        conf_w, pred_w = pw.max(dim=-1)
                    kidx_t = torch.from_numpy(kidx_u).long().to(device)
                    conf_w_k = conf_w[kidx_t].detach()
                    pred_w_k = pred_w[kidx_t].detach()
                    fill_m = (y_u < 0) & (conf_w_k >= args.online_fill_tau)
                    if fill_m.any():
                        y_u = torch.where(fill_m, pred_w_k, y_u)
                        w_u = torch.where(fill_m, conf_w_k, w_u)
                    del pw, conf_w, pred_w, kidx_t, conf_w_k, pred_w_k, fill_m

                has_pos = ((y_u >= 0) & (w_u > 0)).any()
                has_nl = (args.neg_learn > 0.0) and (neg_mask_u > 0).any()
                if has_pos or has_nl:
                    z_u = model.extract_feat(to_batch(aug_st, device))
                    lg_u = model.head(z_u)
                    loss_u = lg_u.sum() * 0.0
                    if has_pos:
                        if args.u_balanced_ce:
                            u_ce = fg_class_balanced_weighted_ce(lg_u, y_u, w_u, num_novel)
                        elif args.decoupled_u_ce:
                            u_ce = fg_bg_decoupled_weighted_ce(lg_u, y_u, w_u, gce_q=args.u_gce)
                        else:
                            u_ce = weighted_pointwise_ce(lg_u, y_u, w_u)
                        if args.u_lovasz_w > 0.0 and ((y_u > 0) & (w_u > 0)).any():
                            y_u_lov = torch.where((y_u >= 0) & (w_u > 0), y_u, torch.full_like(y_u, -1))
                            u_ce = u_ce + args.u_lovasz_w * lovasz_fn(lg_u, y_u_lov)
                        loss_u = loss_u + eff_u_scale * u_ce
                        if args.elr_weight > 0.0 and step > args.ema_warmup and aug_w is not None:
                            teacher.eval()
                            with torch.no_grad():
                                kidx_t = torch.from_numpy(kidx_u).long().to(device)
                                t_ema = F.softmax(teacher(to_batch(aug_w, device)), dim=-1)[kidx_t].detach()
                            m_elr = (y_u >= 0) & (w_u > 0)
                            p_s_elr = F.softmax(lg_u[m_elr], dim=-1).clamp(1e-4, 1.0 - 1e-4)
                            elr_dot = (p_s_elr * t_ema[m_elr]).sum(dim=-1)
                            elr_loss = torch.log((1.0 - elr_dot).clamp_min(0.10)).mean() + 2.302585
                            loss_u = loss_u + (args.elr_weight * eff_u_scale) * elr_loss
                            del kidx_t, t_ema, m_elr, p_s_elr, elr_dot, elr_loss
                    if has_nl:
                        nl_idx = neg_mask_u > 0
                        bits = (neg_mask_u[nl_idx].unsqueeze(1) & (1 << torch.arange(num_novel, device=device)).unsqueeze(0)) > 0
                        p_nl = F.softmax(lg_u[nl_idx], dim=-1)[:, 1:]
                        nl_loss = -(torch.log((1.0 - p_nl).clamp_min(1e-6)) * bits.float()).sum() / bits.float().sum().clamp_min(1.0)
                        loss_u = loss_u + (args.neg_learn * eff_u_scale) * nl_loss
                    if args.sel_weight > 0 and (is_role1 & (w_u > 0)).any():
                        w_sel_u = torch.where(is_role1, w_u, torch.zeros_like(w_u))
                        l_sel_u = selective_feature_loss(z_u, y_u, w_sel_u, p_fg_ema, P10_ema, hard_neg_ema, tau_con=args.tau_con)
                        loss_u = loss_u + (0.5 * args.sel_weight * ramp) * l_sel_u
                        sel_loss_val += float(l_sel_u.item()) / (2.0 * float(args.grad_accum))
                    (loss_u / float(args.grad_accum)).backward()
                    tot_loss_val += float(loss_u.item()) / float(args.grad_accum)
                    del z_u, lg_u, loss_u

        # 3. Optional Clean 40% D_base Base-as-BG Replay + Auxiliary Base Head (STRICTLY base_ids only, ZERO novel labels!)
        if args.base_replay > 0.0 and len(all_base_scans) > 0:
            sc_b = all_base_scans[int(rng.integers(0, len(all_base_scans)))]
            cb, colb, nrmb, raw_b, _ = load_raw_scene("train", sc_b)
            yb = np.full(raw_b.shape[0], -1, dtype=np.int32)
            for orig_id, b_idx in base_id_lut.items():
                yb[raw_b == orig_id] = b_idx
            cb_v, colb_v, norb_v, yb_v = base_voxelize_and_crop(
                cb, colb, nrmb, yb, point_max=65536, rng=rng, center_on_fg=False,
            )
            aug_b = apply_strong_3d_aug(cb_v, colb_v, norb_v, rng=rng)
            yb_t = torch.from_numpy(yb_v[aug_b["keep_idx"]]).long().to(device)
            mb = yb_t >= 0
            if mb.any():
                z_b = model.extract_feat(to_batch(aug_b, device))
                lg_b_nov = model.head(z_b[mb])
                if args.focal_base_replay:
                    p_bg = F.softmax(lg_b_nov, dim=-1)[:, 0].clamp_min(1e-6)
                    loss_bg0 = (((1.0 - p_bg) ** 2) * (-torch.log(p_bg))).mean()
                    loss_baux = F.cross_entropy(base_aux_head(z_b[mb]), yb_t[mb])
                    loss_rep = args.base_replay * loss_bg0 + 0.25 * loss_baux
                else:
                    loss_bg0 = F.cross_entropy(lg_b_nov, torch.zeros_like(yb_t[mb]))
                    loss_baux = F.cross_entropy(base_aux_head(z_b[mb]), yb_t[mb])
                    loss_rep = args.base_replay * (loss_bg0 + 0.5 * loss_baux)
                loss_rep.backward()
                tot_loss_val += float(loss_rep.item())
                del z_b, lg_b_nov, loss_bg0, loss_baux, loss_rep

        if args.orth_head > 0.0 and num_novel > 1:
            w_nv = F.normalize(model.head.weight[1:], dim=-1)
            eye_n = torch.eye(num_novel, device=device, dtype=w_nv.dtype)
            loss_orth = ((w_nv @ w_nv.T - eye_n).pow(2).sum()) / float(num_novel)
            (args.orth_head * loss_orth).backward()
            del w_nv, eye_n, loss_orth

        if not grad_checked:
            enc_gn = sum(float(p.grad.abs().sum().item()) for p in enc_params if p.grad is not None)
            dec_gn = sum(float(p.grad.abs().sum().item()) for p in dec_params if p.grad is not None)
            assert enc_gn > 0 and dec_gn > 0, f"DEAD BACKBONE GRADIENT! enc={enc_gn}, dec={dec_gn}"
            print(f"[GRAD_OK] Step 1 verified full-backbone gradients: enc_sum={enc_gn:.2f}, dec_sum={dec_gn:.2f}", flush=True)
            grad_checked = True

        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        # Update EMA teacher
        with torch.no_grad():
            if step <= args.ema_warmup:
                teacher.load_state_dict(model.state_dict())
            else:
                m = args.ema_decay
                for tp, sp in zip(teacher.parameters(), model.parameters()):
                    tp.mul_(m).add_(sp, alpha=1.0 - m)
                for tb, sb in zip(teacher.buffers(), model.buffers()):
                    tb.copy_(sb)

        if step % 100 == 0:
            print(
                f"  [step {step:4d}/{args.steps}] loss={tot_loss_val:.3f} sel={sel_loss_val:.3f} "
                f"lr_enc={opt.param_groups[0]['lr']:.2e} ({time.time()-t0:.0f}s)",
                flush=True,
            )

        if args.eval_every > 0 and step % args.eval_every == 0 and step < args.steps:
            res_mid = evaluate_full_res(teacher, val_cache, novel_names, device)
            eval_history.append(dict(step=step, **res_mid))
            print(f"  [MID-EVAL step {step}] EMA mIoU={res_mid['mIoU']:.2f}% P={res_mid['prec']:.1f}% R={res_mid['rec']:.1f}%", flush=True)

    u_pool.shutdown(wait=False)
    res_teacher = evaluate_full_res(teacher, val_cache, novel_names, device)
    res_student = evaluate_full_res(model, val_cache, novel_names, device)
    print(
        f"[FINAL_SINGLE_STAGE] F{args.fold} k{args.shot} {args.layer} | "
        f"EMA mIoU={res_teacher['mIoU']:.2f}% (P={res_teacher['prec']:.1f}% R={res_teacher['rec']:.1f}%) | "
        f"Student mIoU={res_student['mIoU']:.2f}% (P={res_student['prec']:.1f}% R={res_student['rec']:.1f}%) ({time.time()-t0:.1f}s)",
        flush=True,
    )

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(
            dict(
                args=vars(args),
                result=res_teacher,
                student_result=res_student,
                refresh_audits=refresh_audits,
                eval_history=eval_history,
            ),
            f,
            indent=2,
        )
    if args.save_ckpt:
        os.makedirs(os.path.dirname(args.save_ckpt), exist_ok=True)
        torch.save(
            dict(backbone=teacher.backbone.state_dict(), head=teacher.head.state_dict(), layer=args.layer, num_novel=num_novel),
            args.save_ckpt,
        )
    print(f"[SAVED] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
