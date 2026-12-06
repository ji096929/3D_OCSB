"""Unified Full-Backbone PTv3 Trainer for S3DIS (6-way 1/5-shot, grid_size=0.04, 40:60 4-way disjoint).

Supports all 8 Table rows under identical backbone & budget (1,000 steps, effective bs=2):
  - Standard dec0 baselines (7 rows):
      s_only, fixmatch_3d, freematch_3d, attmpti_3d, gfsvl_3d, scope_adapted, oracle
  - Ours Option B (dec0_dec2, 0 engineering constants):
      ocsb_v3 (Single-stage 1,000-step + Step-350 EMA refresh + 5-shot instance multi-prototype +
               noDZ bridge verification + class-median-capped 1:1 BG + raw post-bridge P_bar +
               FG/BG decoupled weighted CE + L_omit + L_select)
"""

import os
import sys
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
    to_batch,
    weighted_pointwise_ce,
    weighted_balanced_ce,
    evaluate_full_res,
    init_head_from_support,
)
from ws_ss_fs3d.ocsb_v1.ocsb_core import (
    project_voxels,
    pool_superpoints_eq1,
    compute_support_prototypes_eq2,
    build_support_negative_controls_eq8,
)
from ws_ss_fs3d.ocsb_v2.export_mp_ablation import run_ocsb_nodz_atg, expand_sub_banks_from_bridges, apply_paddle_20_cap_export
from ws_ss_fs3d.ocsb_v2.train_ocsb_single_stage import (
    fg_bg_decoupled_weighted_ce,
    export_sp_labels_with_roles,
    build_hard_neg_bank,
    selective_feature_loss,
)
from ws_ss_fs3d.s3dis.extract_s3dis_cache import sc_to_fname, load_s3dis_raw


def voxelize_crop_with_weights_s3dis(
    coord, color, normal, label, weight,
    grid_size: float = 0.04, point_max: int = 65536, rng=None, center_on_fg: bool = False,
):
    if rng is None:
        rng = np.random.default_rng()
    vc = np.floor((coord - coord.min(axis=0)) / grid_size).astype(np.int64)
    dims = vc.max(axis=0) + 2
    keys = vc[:, 0] * (dims[1] * dims[2]) + vc[:, 1] * dims[2] + vc[:, 2]
    _, first_idx = np.unique(keys, return_index=True)
    c, col, nrm, lbl, wt = coord[first_idx], color[first_idx], normal[first_idx], label[first_idx], weight[first_idx]
    if c.shape[0] > point_max:
        fg_idx = np.nonzero(lbl > 0)[0]
        if center_on_fg and fg_idx.size > 0:
            center = c[fg_idx[rng.integers(0, fg_idx.size)]]
        else:
            center = c[rng.integers(0, c.shape[0])]
        d2 = np.sum((c - center) ** 2, axis=1)
        keep = np.argpartition(d2, point_max)[:point_max]
        c, col, nrm, lbl, wt = c[keep], col[keep], nrm[keep], lbl[keep], wt[keep]
    return c, col, nrm, lbl, wt


def prepare_s3dis_support(s3dis_root: str, split_obj: dict, novel_ids: list):
    by_sc = {}
    for it in split_obj["support"]:
        by_sc.setdefault(it["scene_id"], []).append(it)
    out = []
    for sc, items in by_sc.items():
        coord, color, normal, raw_seg, raw_inst = load_s3dis_raw(s3dis_root, sc)
        full_gt = map_raw_to_novel_labels(raw_seg, novel_ids)
        sup_lbl = np.full(raw_seg.shape[0], -1, dtype=np.int32)
        sup_lbl[full_gt == 0] = 0
        for it in items:
            cid, iid, n_idx = it["orig_class_id"], it["instance_id"], it["novel_idx"]
            m = ((raw_seg == cid) & (raw_inst == iid)) if iid >= 0 else (raw_seg == cid)
            sup_lbl[m] = n_idx
        out.append(dict(scene_id=sc, coord=coord, color=color, normal=normal, lbl=sup_lbl))
    return out


def preload_s3dis_val(s3dis_root: str, val_scenes: list, novel_ids: list, grid_size: float = 0.04):
    cs1 = CenterShift(apply_z=True)
    gs = GridSample(
        grid_size=grid_size, hash_type="fnv", mode="train",
        keys=("coord", "color", "normal"), return_grid_coord=True, return_inverse=True,
    )
    cs2 = CenterShift(apply_z=False)
    nc = NormalizeColor()
    out = []
    for sc in val_scenes:
        coord, color, normal, raw_seg, _ = load_s3dis_raw(s3dis_root, sc)
        full_gt = map_raw_to_novel_labels(raw_seg, novel_ids)
        data = nc(cs2(gs(cs1(dict(coord=coord.copy(), color=color.copy(), normal=normal.copy())))))
        feat = np.concatenate([data["color"], data["normal"]], axis=1).astype(np.float32)
        out.append((
            data["coord"].astype(np.float32),
            data["grid_coord"].astype(np.int32),
            feat,
            data["inverse"].astype(np.int32),
            full_gt.astype(np.int8),
        ))
    return out


@torch.no_grad()
def build_s3dis_step0_ocsb(
    s3dis_root: str, cache_dir: str, prep_pt: str, sp_obj: dict, novel_ids: list, u_scenes: list, k_shot: int, device, fg_damp: bool = True, bridge_mp_expand: bool = False, wb_all_pos: bool = False, zcau_eps: float = 0.0, zcau_power: float = 0.5, edge_map: dict = None, bg_ratio: float = 1.0, k_recip: int = 0, paddle_lam: float = 0.0,
):
    ck = torch.load(prep_pt, map_location="cpu", weights_only=False)
    P_base = ck["P_base10"].to(device).detach()
    sp_cache = ck["sp_cache"]
    u_map = ck["u_light_map"]
    num_novel = len(novel_ids)

    by_sc = {}
    for it in sp_obj["support"]:
        by_sc.setdefault(it["scene_id"], []).append(it)
    z_sl, y_sl, r_sl, vsp_sl, nsp_sl = [], [], [], [], []
    cls_inst = {c: [] for c in range(1, num_novel + 1)}
    for sc in sorted(by_sc.keys()):
        npz = np.load(os.path.join(cache_dir, f"{sc_to_fname(sc)}.npz"))
        f0 = npz["voxel_dec0"].astype(np.float32)
        f2 = npz["voxel_dec2"].astype(np.float32)
        f0 /= np.maximum(np.linalg.norm(f0, axis=1, keepdims=True), 1e-6)
        f2 /= np.maximum(np.linalg.norm(f2, axis=1, keepdims=True), 1e-6)
        h = np.concatenate([f0, f2], axis=1)
        h /= np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-6)
        zv = torch.from_numpy(h).to(device)
        inv = npz["inverse_idx"]
        fidx = np.zeros(h.shape[0], dtype=np.int32)
        fidx[inv] = np.arange(inv.shape[0], dtype=np.int32)
        v_sp = npz["sp_ids"][fidx].astype(np.int64)
        n_sp = int(npz["sp_sizes"].shape[0])
        _, _, _, raw_seg, raw_inst = load_s3dis_raw(s3dis_root, sc)
        v_raw, v_inst = raw_seg[fidx], raw_inst[fidx]
        v_gt = map_raw_to_novel_labels(v_raw, novel_ids)
        sup_lbl = np.full(zv.shape[0], -1, dtype=np.int32)
        sup_lbl[v_gt == 0] = 0
        for s_it in by_sc[sc]:
            cid, iid, n_idx = s_it["orig_class_id"], s_it["instance_id"], s_it["novel_idx"]
            m = ((v_raw == cid) & (v_inst == iid)) if iid >= 0 else (v_raw == cid)
            sup_lbl[m] = n_idx
            if m.any():
                cls_inst[n_idx].append(F.normalize(zv[torch.from_numpy(np.nonzero(m)[0]).to(device)].mean(dim=0), dim=-1))
        z_sl.append(zv)
        y_sl.append(torch.from_numpy(sup_lbl).to(device))
        r_sl.append(torch.from_numpy(v_raw.astype(np.int32)).to(device))
        vsp_sl.append(torch.from_numpy(v_sp).to(device))
        nsp_sl.append(n_sp)

    p_fg = compute_support_prototypes_eq2(z_sl, y_sl, num_novel + 1, device)[1:].detach()
    neg_0 = build_support_negative_controls_eq8(z_sl, y_sl, r_sl, vsp_sl, nsp_sl, num_novel)
    sub_banks = [
        torch.stack(cls_inst[c], dim=0) if (k_shot > 1 and len(cls_inst[c]) > 1) else p_fg[c - 1].unsqueeze(0)
        for c in range(1, num_novel + 1)
    ]

    z_l, v_l, u_l, offs = [], [], [], [0]
    for sc in u_scenes:
        zs, vs = sp_cache[sc]
        z_l.append(zs)
        v_l.append(vs)
        it = u_map[sc]
        u_l.append(it)
        offs.append(offs[-1] + int(it["n_sp"]))
    z_u0 = torch.cat(z_l, dim=0).to(device)
    val_u0 = torch.cat(v_l, dim=0).to(device)
    sp_vox0 = np.concatenate([np.bincount(it["v_sp"], minlength=int(it["n_sp"])) for it in u_l], axis=0)

    out0 = run_ocsb_nodz_atg(z_u0, val_u0, p_fg, sub_banks, P_base, neg_0, tau=0.15, kappa=1.0, neg_quantile=0.999, top_k_neg=32, top_k_bridge=16, wb_all_pos=wb_all_pos, zcau_eps=zcau_eps, zcau_power=zcau_power, k_recip=k_recip)
    if bridge_mp_expand and k_shot == 1:
        sub_exp = expand_sub_banks_from_bridges(z_u0, out0, p_fg, k_clusters=3, min_cluster_sz=3)
        out0 = run_ocsb_nodz_atg(z_u0, val_u0, p_fg, sub_exp, P_base, neg_0, tau=0.15, kappa=1.0, neg_quantile=0.999, top_k_neg=32, top_k_bridge=16, wb_all_pos=wb_all_pos, zcau_eps=zcau_eps, zcau_power=zcau_power, k_recip=k_recip)
    if paddle_lam > 0.0:
        p_sp0, w_sp0, role_sp0 = apply_paddle_20_cap_export(
            out0, z_u0, val_u0, P_base, offs, sp_vox0, num_novel, lam_mdl=paddle_lam, tau=0.15, fg_damp=fg_damp,
        )
    else:
        p_sp0, w_sp0, role_sp0 = export_sp_labels_with_roles(
            out0, val_u0, num_novel, sp_vox0, beta_omit=0.5, bg_ratio=bg_ratio, use_mp_tiered=True, abs_prob_weight=True, fg_damp=fg_damp,
        )
    sp_bank = {sc: (p_sp0[offs[i]:offs[i + 1]].copy(), w_sp0[offs[i]:offs[i + 1]].copy(), role_sp0[offs[i]:offs[i + 1]].copy()) for i, sc in enumerate(u_scenes)}
    if edge_map:
        z_sp_map0 = {sc: z_l[i].numpy() for i, sc in enumerate(u_scenes)}
        sp_bank = apply_spatial_adj_completion(sp_bank, z_sp_map0, edge_map, num_novel)
    hard_neg = build_hard_neg_bank(p_fg, neg_0, top_k=32)
    return sp_bank, u_map, P_base, p_fg, hard_neg


@torch.no_grad()
def refresh_s3dis_ocsb(
    teacher: FullBackbonePTv3, s3dis_root: str, cache_dir: str, base_rooms: list, base_ids: list,
    sp_obj: dict, novel_ids: list, u_scenes: list, u_map: dict, k_shot: int, device, grid_size: float = 0.04, fg_damp: bool = True, bridge_mp_expand: bool = False, wb_all_pos: bool = False, zcau_eps: float = 0.0, zcau_power: float = 0.5, edge_map: dict = None, bg_ratio: float = 1.0, k_recip: int = 0, paddle_lam: float = 0.0,
):
    teacher.eval()
    num_novel = len(novel_ids)
    cs1 = CenterShift(apply_z=True)
    gs = GridSample(
        grid_size=grid_size, hash_type="fnv", mode="train",
        keys=("coord", "color", "normal"), return_grid_coord=True, return_inverse=True,
    )
    cs2 = CenterShift(apply_z=False)
    nc = NormalizeColor()

    def extract_sc(sc):
        coord, color, normal, raw_seg, raw_inst = load_s3dis_raw(s3dis_root, sc)
        data = nc(cs2(gs(cs1(dict(coord=coord.copy(), color=color.copy(), normal=normal.copy())))))
        inv = data["inverse"].astype(np.int32)
        fidx = np.zeros(data["coord"].shape[0], dtype=np.int32)
        fidx[inv] = np.arange(inv.shape[0], dtype=np.int32)
        feat = np.concatenate([data["color"], data["normal"]], axis=1).astype(np.float32)
        batch = dict(
            coord=torch.from_numpy(data["coord"].astype(np.float32)).to(device),
            grid_coord=torch.from_numpy(data["grid_coord"].astype(np.int64)).to(device),
            feat=torch.from_numpy(feat).to(device),
            offset=torch.tensor([data["coord"].shape[0]], dtype=torch.long, device=device),
        )
        return teacher.extract_feat(batch), fidx, raw_seg, raw_inst

    # 1. Base prototypes
    b_sums = {b: torch.zeros((teacher.feat_dim,), device=device) for b in base_ids}
    b_cnts = {b: 0 for b in base_ids}
    for sc in base_rooms:
        z_vox, fidx, raw_seg, _ = extract_sc(sc)
        v_raw = raw_seg[fidx]
        for b in base_ids:
            idx_b = np.nonzero(v_raw == b)[0]
            if idx_b.size > 0:
                if idx_b.size > 300:
                    idx_b = idx_b[np.linspace(0, idx_b.size - 1, num=300).astype(int)]
                b_sums[b] += z_vox[torch.from_numpy(idx_b).to(device)].sum(dim=0)
                b_cnts[b] += idx_b.size
    P_base = torch.stack([F.normalize(b_sums[b] / max(b_cnts[b], 1), dim=-1) for b in base_ids], dim=0)

    # 2. Support prototypes & neg controls
    by_sc = {}
    for it in sp_obj["support"]:
        by_sc.setdefault(it["scene_id"], []).append(it)
    z_sl, y_sl, r_sl, vsp_sl, nsp_sl = [], [], [], [], []
    cls_inst = {c: [] for c in range(1, num_novel + 1)}
    for sc in sorted(by_sc.keys()):
        z_vox, fidx, raw_seg, raw_inst = extract_sc(sc)
        npz = np.load(os.path.join(cache_dir, f"{sc_to_fname(sc)}.npz"))
        v_sp = npz["sp_ids"][fidx].astype(np.int64)
        n_sp = int(npz["sp_sizes"].shape[0])
        v_raw, v_inst = raw_seg[fidx], raw_inst[fidx]
        v_gt = map_raw_to_novel_labels(v_raw, novel_ids)
        sup_lbl = np.full(z_vox.shape[0], -1, dtype=np.int32)
        sup_lbl[v_gt == 0] = 0
        for s_it in by_sc[sc]:
            cid, iid, n_idx = s_it["orig_class_id"], s_it["instance_id"], s_it["novel_idx"]
            m = ((v_raw == cid) & (v_inst == iid)) if iid >= 0 else (v_raw == cid)
            sup_lbl[m] = n_idx
            if m.any():
                cls_inst[n_idx].append(F.normalize(z_vox[torch.from_numpy(np.nonzero(m)[0]).to(device)].mean(dim=0), dim=-1))
        z_sl.append(z_vox)
        y_sl.append(torch.from_numpy(sup_lbl).to(device))
        r_sl.append(torch.from_numpy(v_raw.astype(np.int32)).to(device))
        vsp_sl.append(torch.from_numpy(v_sp).to(device))
        nsp_sl.append(n_sp)

    p_fg = compute_support_prototypes_eq2(z_sl, y_sl, num_novel + 1, device)[1:].detach()
    neg_ctrl = build_support_negative_controls_eq8(z_sl, y_sl, r_sl, vsp_sl, nsp_sl, num_novel)
    sub_banks = [
        torch.stack(cls_inst[c], dim=0) if (k_shot > 1 and len(cls_inst[c]) > 1) else p_fg[c - 1].unsqueeze(0)
        for c in range(1, num_novel + 1)
    ]

    # 3. Unlabeled superpoints
    z_l, v_l, u_l, offs = [], [], [], [0]
    for sc in u_scenes:
        z_vox, fidx, _, _ = extract_sc(sc)
        npz = np.load(os.path.join(cache_dir, f"{sc_to_fname(sc)}.npz"))
        v_sp = npz["sp_ids"][fidx].astype(np.int64)
        n_sp = int(u_map[sc]["n_sp"])
        zs, vs, _ = pool_superpoints_eq1(z_vox, torch.from_numpy(v_sp).to(device), n_sp)
        z_l.append(zs.cpu())
        v_l.append(vs.cpu())
        u_l.append(u_map[sc])
        offs.append(offs[-1] + n_sp)
    z_u = torch.cat(z_l, dim=0).to(device)
    val_u = torch.cat(v_l, dim=0).to(device)
    sp_vox = np.concatenate([np.bincount(it["v_sp"], minlength=int(it["n_sp"])) for it in u_l], axis=0)

    out = run_ocsb_nodz_atg(z_u, val_u, p_fg, sub_banks, P_base, neg_ctrl, tau=0.15, kappa=1.0, neg_quantile=0.999, top_k_neg=32, top_k_bridge=16, wb_all_pos=wb_all_pos, zcau_eps=zcau_eps, zcau_power=zcau_power, k_recip=k_recip)
    if bridge_mp_expand and k_shot == 1:
        sub_exp = expand_sub_banks_from_bridges(z_u, out, p_fg, k_clusters=3, min_cluster_sz=3)
        out = run_ocsb_nodz_atg(z_u, val_u, p_fg, sub_exp, P_base, neg_ctrl, tau=0.15, kappa=1.0, neg_quantile=0.999, top_k_neg=32, top_k_bridge=16, wb_all_pos=wb_all_pos, zcau_eps=zcau_eps, zcau_power=zcau_power, k_recip=k_recip)
    if paddle_lam > 0.0:
        p_sp, w_sp, role_sp = apply_paddle_20_cap_export(
            out, z_u, val_u, P_base, offs, sp_vox, num_novel, lam_mdl=paddle_lam, tau=0.15, fg_damp=fg_damp,
        )
    else:
        p_sp, w_sp, role_sp = export_sp_labels_with_roles(
            out, val_u, num_novel, sp_vox, beta_omit=0.5, bg_ratio=bg_ratio, use_mp_tiered=True, abs_prob_weight=True, fg_damp=fg_damp,
        )
    sp_bank = {sc: (p_sp[offs[i]:offs[i + 1]].copy(), w_sp[offs[i]:offs[i + 1]].copy(), role_sp[offs[i]:offs[i + 1]].copy()) for i, sc in enumerate(u_scenes)}
    if edge_map:
        z_sp_map_r = {sc: z_l[i].numpy() for i, sc in enumerate(u_scenes)}
        sp_bank = apply_spatial_adj_completion(sp_bank, z_sp_map_r, edge_map, num_novel)
    hard_neg = build_hard_neg_bank(p_fg, neg_ctrl, top_k=32)
    return sp_bank, P_base.detach(), p_fg.detach(), hard_neg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=[
        "s_only", "fixmatch_3d", "freematch_3d", "attmpti_3d", "gfsvl_3d", "scope_adapted", "oracle", "ocsb_v3",
    ])
    ap.add_argument("--fold", type=int, required=True, choices=[0, 1])
    ap.add_argument("--shot", type=int, required=True, choices=[1, 5])
    ap.add_argument("--split-id", type=int, required=True)
    ap.add_argument("--s3dis-root", default="/nas_data/jh_ws_ss/data/s3dis")
    ap.add_argument("--splits-dir", default="/6TB/jh/ws_local/code/3D_OCSB_v2/ws_ss_fs3d/splits_s1")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--prep-cache", default="")
    ap.add_argument("--pseudo-bank", default="")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--grid-size", type=float, default=0.04)
    ap.add_argument("--no-fg-damp", action="store_true")
    ap.add_argument("--bridge-mp-expand", action="store_true")
    ap.add_argument("--wb-all-pos", action="store_true")
    ap.add_argument("--zcau-eps", type=float, default=0.0)
    ap.add_argument("--zcau-power", type=float, default=0.5)
    ap.add_argument("--zcau-step0-only", action="store_true")
    ap.add_argument("--refresh-steps", type=int, nargs="*", default=[350])
    ap.add_argument("--copy-paste", type=int, default=0)
    ap.add_argument("--cp-prob", type=float, default=1.0)
    ap.add_argument("--cp-max-pts", type=int, default=4096)
    ap.add_argument("--spatial-adj", action="store_true")
    ap.add_argument("--oracle-ub", default="none", choices=["none", "clean_covered", "all_sp"])
    ap.add_argument("--base-replay", type=float, default=0.0)
    ap.add_argument("--focal-base-replay", action="store_true")
    ap.add_argument("--bg-ratio", type=float, default=1.0)
    ap.add_argument("--u-weight", type=float, default=0.5)
    ap.add_argument("--k-recip", type=int, default=0)
    ap.add_argument("--paddle-lam", type=float, default=0.0)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    layer = "dec0_dec2" if args.method == "ocsb_v3" else "dec0"
    cfg = json.load(open(os.path.join(args.splits_dir, f"s3dis_s1_f{args.fold}_k{args.shot}.json"), "r", encoding="utf-8"))
    novel_ids = cfg["novel_ids"]
    novel_names = cfg["novel_names"]
    base_ids = cfg["base_ids"]
    num_novel = len(novel_ids)
    sp_obj = cfg["splits"][args.split_id]
    u_scenes = sp_obj["unlabeled_all_scans"]
    d_base_rooms = cfg["d_base_rooms"]
    val_scenes = cfg["query_val_scenes"]
    device = torch.device("cuda:0")

    seed = 1000 + args.split_id
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    sup_scenes = prepare_s3dis_support(args.s3dis_root, sp_obj, novel_ids)
    sup_inst_bank = build_support_instance_bank(sup_scenes, num_novel, grid_size=args.grid_size, max_pts=args.cp_max_pts) if args.copy_paste > 0 else {}
    edge_map = {}
    if args.spatial_adj and args.method == "ocsb_v3":
        for sc in u_scenes:
            ez = np.load(os.path.join(args.cache_dir, f"{sc_to_fname(sc)}.npz"))
            edge_map[sc] = dict(
                edge_src=ez["edge_src"].astype(np.int32),
                edge_dst=ez["edge_dst"].astype(np.int32),
                edge_contact=ez["edge_contact"].astype(np.int32),
                edge_normal_cos=ez["edge_normal_cos"].astype(np.float32),
            )
    val_cache = preload_s3dis_val(args.s3dis_root, val_scenes, novel_ids, grid_size=args.grid_size)

    seg_model = build_ptv3_model(args.ckpt, num_classes=6, device=device)
    model = FullBackbonePTv3(seg_model.backbone, num_novel, layer=layer).to(device)
    init_head_from_support(model, sup_scenes, num_novel, device, rng)

    is_online = args.method in ("fixmatch_3d", "freematch_3d")
    use_ema = is_online or (args.method == "ocsb_v3")
    teacher = None
    if use_ema:
        t_seg = build_ptv3_model(args.ckpt, num_classes=6, device=device)
        teacher = FullBackbonePTv3(t_seg.backbone, num_novel, layer=layer).to(device)
        teacher.load_state_dict(model.state_dict())
        for p in teacher.parameters():
            p.requires_grad = False
        teacher.eval()

    enc_params, dec_params, head_params = [], [], list(model.head.parameters())
    base_aux_head = None
    base_id_lut = {int(b): idx for idx, b in enumerate(base_ids)}
    if args.base_replay > 0.0:
        base_aux_head = torch.nn.Linear(model.feat_dim, len(base_ids)).to(device)
        head_params.extend(list(base_aux_head.parameters()))
    for name, p in model.backbone.named_parameters():
        p.requires_grad = True
        (dec_params if name.startswith("dec.") else enc_params).append(p)
    opt = torch.optim.AdamW([
        dict(params=enc_params, lr=1e-4, weight_decay=1e-2),
        dict(params=dec_params, lr=3e-4, weight_decay=1e-2),
        dict(params=head_params, lr=3e-3, weight_decay=1e-3),
    ])
    warmup = max(10, int(0.05 * args.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: float(st + 1) / float(warmup) if st < warmup else 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * (st - warmup) / max(1, args.steps - warmup))),
    )
    lovasz_fn = LovaszLoss(mode="multiclass", ignore_index=-1)

    bank_npz = None
    sp_bank = u_map = P_base_ema = p_fg_ema = hard_neg_ema = None
    if args.method in ("attmpti_3d", "gfsvl_3d", "scope_adapted"):
        bank_npz = np.load(args.pseudo_bank)
    elif args.method == "ocsb_v3":
        sp_bank, u_map, P_base_ema, p_fg_ema, hard_neg_ema = build_s3dis_step0_ocsb(
            args.s3dis_root, args.cache_dir, args.prep_cache, sp_obj, novel_ids, u_scenes, args.shot, device,
            fg_damp=(not args.no_fg_damp), bridge_mp_expand=args.bridge_mp_expand, wb_all_pos=args.wb_all_pos,
            zcau_eps=args.zcau_eps, zcau_power=args.zcau_power, edge_map=(edge_map if args.spatial_adj else None), bg_ratio=args.bg_ratio,
            k_recip=args.k_recip, paddle_lam=args.paddle_lam,
        )
        if args.oracle_ub != "none":
            for sc in u_scenes:
                p_c, w_c, r_c = sp_bank[sc]
                it = u_map[sc]
                v_sp, v_gt, n_sp = it["v_sp"], it["v_gt"], int(it["n_sp"])
                gt_sc = np.full(n_sp, -1, dtype=np.int8)
                for s_id in range(n_sp):
                    mv = (v_sp == s_id) & (v_gt >= 0)
                    if mv.any():
                        gt_sc[s_id] = np.int8(np.bincount(v_gt[mv]).argmax())
                cov = ((p_c >= 0) & (gt_sc >= 0)) if args.oracle_ub == "clean_covered" else (gt_sc >= 0)
                sp_bank[sc] = (
                    np.where(cov, gt_sc, np.int8(-1)),
                    np.where(cov, np.float32(1.0), np.float32(0.0)),
                    np.where(cov & (gt_sc > 0), np.int8(1), np.where(cov, np.int8(0), np.int8(-1))),
                )

    fm_tau = 0.85
    fm_p = np.full(num_novel + 1, 1.0 / (num_novel + 1), dtype=np.float64)
    u_order = rng.permutation(len(u_scenes))
    u_ptr = 0

    refresh_set = set(args.refresh_steps)
    for step in range(1, args.steps + 1):
        if args.method == "ocsb_v3" and step in refresh_set and args.oracle_ub != "all_sp":
            sp_bank, P_base_ema, p_fg_ema, hard_neg_ema = refresh_s3dis_ocsb(
                teacher, args.s3dis_root, args.cache_dir, d_base_rooms, base_ids,
                sp_obj, novel_ids, u_scenes, u_map, args.shot, device, grid_size=args.grid_size,
                fg_damp=(not args.no_fg_damp), bridge_mp_expand=args.bridge_mp_expand, wb_all_pos=args.wb_all_pos,
                zcau_eps=(0.0 if args.zcau_step0_only else args.zcau_eps), zcau_power=args.zcau_power, edge_map=(edge_map if args.spatial_adj else None), bg_ratio=args.bg_ratio,
                k_recip=args.k_recip, paddle_lam=args.paddle_lam,
            )
            if args.oracle_ub == "clean_covered":
                for sc in u_scenes:
                    p_c, w_c, r_c = sp_bank[sc]
                    it = u_map[sc]
                    v_sp, v_gt, n_sp = it["v_sp"], it["v_gt"], int(it["n_sp"])
                    gt_sc = np.full(n_sp, -1, dtype=np.int8)
                    for s_id in range(n_sp):
                        mv = (v_sp == s_id) & (v_gt >= 0)
                        if mv.any():
                            gt_sc[s_id] = np.int8(np.bincount(v_gt[mv]).argmax())
                    cov = (p_c >= 0) & (gt_sc >= 0)
                    sp_bank[sc] = (
                        np.where(cov, gt_sc, np.int8(-1)),
                        np.where(cov, np.float32(1.0), np.float32(0.0)),
                        np.where(cov & (gt_sc > 0), np.int8(1), np.where(cov, np.int8(0), np.int8(-1))),
                    )

        model.train()
        opt.zero_grad(set_to_none=True)
        ramp = min(1.0, float(step) / 100.0)
        if is_online:
            eff_u = 0.0 if step <= 200 else 0.5 * min(1.0, float(step - 200) / 100.0)
        elif args.method == "s_only":
            eff_u = 0.0
        elif args.method == "oracle":
            eff_u = 1.0
        else:
            eff_u = args.u_weight * ramp

        for _ in range(args.grad_accum):
            # 1. Support S
            sc_s = sup_scenes[int(rng.integers(0, len(sup_scenes)))]
            cs_v, cols_v, nors_v, lbls_v = base_voxelize_and_crop(
                sc_s["coord"], sc_s["color"], sc_s["normal"], sc_s["lbl"],
                grid_size=args.grid_size, point_max=65536, rng=rng, center_on_fg=True,
            )
            aug_s = apply_strong_3d_aug(cs_v, cols_v, nors_v, grid_size=args.grid_size, rng=rng)
            y_s = torch.from_numpy(lbls_v[aug_s["keep_idx"]]).long().to(device)
            w_s = torch.ones_like(y_s, dtype=torch.float32)
            z_s = model.extract_feat(to_batch(aug_s, device))
            lg_s = model.head(z_s)
            loss_s = weighted_balanced_ce(lg_s, y_s, w_s, num_novel)
            if (y_s > 0).any():
                loss_s = loss_s + 0.5 * lovasz_fn(lg_s, y_s)
                if args.method == "ocsb_v3":
                    loss_s = loss_s + 0.05 * selective_feature_loss(z_s, y_s, None, p_fg_ema, P_base_ema, hard_neg_ema, tau_con=0.15)
            (loss_s / float(args.grad_accum)).backward()
            del z_s, lg_s, loss_s

            # 2. Unlabeled U
            if eff_u > 0.0:
                if u_ptr >= len(u_order):
                    u_order = rng.permutation(len(u_scenes))
                    u_ptr = 0
                sc_u = u_scenes[int(u_order[u_ptr])]
                u_ptr += 1
                c_u, col_u, nrm_u, raw_seg_u, _ = load_s3dis_raw(args.s3dis_root, sc_u)

                if args.method == "oracle":
                    gt_u = map_raw_to_novel_labels(raw_seg_u, novel_ids)
                    cu_v, colu_v, noru_v, lblu_v = base_voxelize_and_crop(
                        c_u, col_u, nrm_u, gt_u, grid_size=args.grid_size, point_max=65536, rng=rng, center_on_fg=False,
                    )
                    aug_st = apply_strong_3d_aug(cu_v, colu_v, noru_v, grid_size=args.grid_size, rng=rng)
                    y_u = torch.from_numpy(lblu_v[aug_st["keep_idx"]]).long().to(device)
                    lg_u = model(to_batch(aug_st, device))
                    loss_u = eff_u * (weighted_balanced_ce(lg_u, y_u, torch.ones_like(y_u, dtype=torch.float32), num_novel) + (0.5 * lovasz_fn(lg_u, y_u) if (y_u > 0).any() else 0.0))
                    (loss_u / float(args.grad_accum)).backward()
                    del lg_u, loss_u
                elif is_online:
                    cu_v, colu_v, noru_v, _ = base_voxelize_and_crop(
                        c_u, col_u, nrm_u, np.zeros(c_u.shape[0], dtype=np.int32), grid_size=args.grid_size, point_max=65536, rng=rng, center_on_fg=False,
                    )
                    aug_w = apply_weak_3d_aug(cu_v, colu_v, noru_v, grid_size=args.grid_size, rng=rng)
                    aug_st = apply_strong_3d_aug(cu_v, colu_v, noru_v, grid_size=args.grid_size, rng=rng)
                    with torch.no_grad():
                        probs_w = F.softmax(teacher(to_batch(aug_w, device)), dim=-1)
                        conf_w, pred_w = probs_w.max(dim=-1)
                        if args.method == "fixmatch_3d":
                            th = torch.where(pred_w == 0, torch.full_like(conf_w, 0.90), torch.full_like(conf_w, 0.85))
                            mask_w = conf_w >= th
                        else:
                            fm_tau = 0.99 * fm_tau + 0.01 * float(conf_w.mean().item())
                            fm_p = 0.99 * fm_p + 0.01 * probs_w.mean(dim=0).cpu().numpy()
                            p_rel = fm_p / max(float(fm_p.max()), 1e-6)
                            th_c = torch.from_numpy(np.clip(fm_tau * p_rel, 0.55, 0.95).astype(np.float32)).to(device)
                            th_c[0] = max(float(th_c[0].item()), 0.85)
                            mask_w = conf_w >= th_c[pred_w]
                    kidx = torch.from_numpy(aug_st["keep_idx"]).long().to(device)
                    y_u = torch.where(mask_w[kidx], pred_w[kidx], torch.full_like(pred_w[kidx], -1))
                    w_u = torch.where(mask_w[kidx], conf_w[kidx], torch.zeros_like(conf_w[kidx]))
                    if (y_u >= 0).any():
                        lg_u = model(to_batch(aug_st, device))
                        loss_u = eff_u * weighted_pointwise_ce(lg_u, y_u, w_u)
                        (loss_u / float(args.grad_accum)).backward()
                        del lg_u, loss_u
                elif args.method == "ocsb_v3":
                    inv = np.load(os.path.join(args.cache_dir, f"{sc_to_fname(sc_u)}.npz"))["inverse_idx"]
                    vsp = u_map[sc_u]["v_sp"]
                    p_sp_sc, w_sp_sc, role_sp_sc = sp_bank[sc_u]
                    p_enc = np.where((p_sp_sc > 0) & (role_sp_sc == 2), p_sp_sc.astype(np.int32) + 100, p_sp_sc.astype(np.int32))
                    lbl_u = p_enc[vsp][inv]
                    wt_u = w_sp_sc[vsp][inv].astype(np.float32)
                    cu_v, colu_v, noru_v, lblu_v, wu_v = voxelize_crop_with_weights_s3dis(
                        c_u, col_u, nrm_u, lbl_u, wt_u, grid_size=args.grid_size, point_max=65536, rng=rng, center_on_fg=False,
                    )
                    if args.copy_paste > 0 and sup_inst_bank and rng.random() < args.cp_prob:
                        cu_v, colu_v, noru_v, lblu_v, wu_v = paste_support_instances(
                            cu_v, colu_v, noru_v, lblu_v, wu_v, sup_inst_bank, n_paste=args.copy_paste, rng=rng,
                        )
                    aug_st = apply_strong_3d_aug(cu_v, colu_v, noru_v, grid_size=args.grid_size, rng=rng)
                    kidx = aug_st["keep_idx"]
                    y_raw = torch.from_numpy(lblu_v[kidx]).long().to(device)
                    is_role1 = (y_raw > 0) & (y_raw < 100)
                    y_u = torch.where(y_raw >= 100, y_raw - 100, y_raw)
                    w_u = torch.from_numpy(wu_v[kidx]).float().to(device)
                    if ((y_u >= 0) & (w_u > 0)).any():
                        z_u = model.extract_feat(to_batch(aug_st, device))
                        lg_u = model.head(z_u)
                        loss_u = eff_u * fg_bg_decoupled_weighted_ce(lg_u, y_u, w_u)
                        if (is_role1 & (w_u > 0)).any():
                            w_sel = torch.where(is_role1, w_u, torch.zeros_like(w_u))
                            loss_u = loss_u + (0.05 * ramp) * selective_feature_loss(z_u, y_u, w_sel, p_fg_ema, P_base_ema, hard_neg_ema, tau_con=0.15)
                        (loss_u / float(args.grad_accum)).backward()
                        del z_u, lg_u, loss_u
                else:
                    inv = np.load(os.path.join(args.cache_dir, f"{sc_to_fname(sc_u)}.npz"))["inverse_idx"]
                    lbl_u = bank_npz[f"{sc_u}__p"].astype(np.int32)[inv]
                    wt_u = (bank_npz[f"{sc_u}__w"].astype(np.float32) / 255.0)[inv]
                    cu_v, colu_v, noru_v, lblu_v, wu_v = voxelize_crop_with_weights_s3dis(
                        c_u, col_u, nrm_u, lbl_u, wt_u, grid_size=args.grid_size, point_max=65536, rng=rng, center_on_fg=False,
                    )
                    if args.copy_paste > 0 and sup_inst_bank and rng.random() < args.cp_prob:
                        cu_v, colu_v, noru_v, lblu_v, wu_v = paste_support_instances(
                            cu_v, colu_v, noru_v, lblu_v, wu_v, sup_inst_bank, n_paste=args.copy_paste, rng=rng,
                        )
                    aug_st = apply_strong_3d_aug(cu_v, colu_v, noru_v, grid_size=args.grid_size, rng=rng)
                    kidx = aug_st["keep_idx"]
                    y_u = torch.from_numpy(lblu_v[kidx]).long().to(device)
                    w_u = torch.from_numpy(wu_v[kidx]).float().to(device)
                    if ((y_u >= 0) & (w_u > 0)).any():
                        lg_u = model(to_batch(aug_st, device))
                        loss_u = eff_u * weighted_pointwise_ce(lg_u, y_u, w_u)
                        (loss_u / float(args.grad_accum)).backward()
                        del lg_u, loss_u

        if args.base_replay > 0.0 and len(d_base_rooms) > 0:
            sc_b = d_base_rooms[int(rng.integers(0, len(d_base_rooms)))]
            cb, colb, nrmb, raw_b, _ = load_s3dis_raw(args.s3dis_root, sc_b)
            yb = np.full(raw_b.shape[0], -1, dtype=np.int32)
            for orig_id, b_idx in base_id_lut.items():
                yb[raw_b == orig_id] = b_idx
            cb_v, colb_v, norb_v, yb_v = base_voxelize_and_crop(
                cb, colb, nrmb, yb, grid_size=args.grid_size, point_max=65536, rng=rng, center_on_fg=False,
            )
            aug_b = apply_strong_3d_aug(cb_v, colb_v, norb_v, grid_size=args.grid_size, rng=rng)
            yb_t = torch.from_numpy(yb_v[aug_b["keep_idx"]]).long().to(device)
            mb = yb_t >= 0
            if mb.any():
                z_b = model.extract_feat(to_batch(aug_b, device))
                lg_b_nov = model.head(z_b[mb])
                if args.focal_base_replay:
                    p_bg = F.softmax(lg_b_nov, dim=-1)[:, 0].clamp_min(1e-6)
                    loss_bg0 = (((1.0 - p_bg) ** 2) * (-torch.log(p_bg))).mean()
                    loss_baux = F.cross_entropy(base_aux_head(z_b[mb]), yb_t[mb])
                    (args.base_replay * loss_bg0 + 0.25 * loss_baux).backward()
                else:
                    loss_bg0 = F.cross_entropy(lg_b_nov, torch.zeros_like(yb_t[mb]))
                    loss_baux = F.cross_entropy(base_aux_head(z_b[mb]), yb_t[mb])
                    (args.base_replay * (loss_bg0 + 0.5 * loss_baux)).backward()
                del z_b, lg_b_nov, loss_bg0, loss_baux

        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if teacher is not None:
            with torch.no_grad():
                burn = 200 if is_online else 100
                if step <= burn:
                    teacher.load_state_dict(model.state_dict())
                else:
                    for tp, sp in zip(teacher.parameters(), model.parameters()):
                        tp.mul_(0.99).add_(sp, alpha=0.01)
                    for tb, sb in zip(teacher.buffers(), model.buffers()):
                        tb.copy_(sb)

    res_final = evaluate_full_res(teacher if teacher is not None else model, val_cache, novel_names, device)
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), result=res_final), f, indent=2)
    print(f"[S3DIS_FINAL] {args.method:14s} f{args.fold} k{args.shot} sp{args.split_id} | mIoU={res_final['mIoU']:.2f}% P={res_final['prec']:.1f}% R={res_final['rec']:.1f}% ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
