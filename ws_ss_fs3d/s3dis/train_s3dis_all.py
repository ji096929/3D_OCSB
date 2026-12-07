"""Unified Full-Backbone PTv3 Trainer for S3DIS (6-way 1/5-shot, grid_size=0.04, 40:60 4-way disjoint).

Supports BOTH Pure-3D (s_only, fixmatch_3d, freematch_3d, attmpti_3d, gfsvl_3d, scope_adapted, ocsb_v3, oracle)
AND Multimodal (gfsvl, gfsvl_plus, mm_nobridge, mm_ocsb, ctb3d) under identical PTv3 backbone & budget.
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ws_ss_fs3d.core.paths import setup_sys_path
from ws_ss_fs3d.core.exp_meta import get_git_sha, get_gpu_name, MetricsLogger

setup_sys_path()
from pointcept.datasets.transform import GridSample, CenterShift, NormalizeColor
from pointcept.models.losses.lovasz import LovaszLoss
from ws_ss_fs3d.core.ptv3_extractor import build_ptv3_model
from ws_ss_fs3d.core.eval import map_raw_to_novel_labels, map_raw_to_generalized_labels, resolve_class_names
from ws_ss_fs3d.core.aug3d import base_voxelize_and_crop, apply_weak_3d_aug, apply_strong_3d_aug
from ws_ss_fs3d.core.losses import (
    weighted_pointwise_ce,
    weighted_balanced_ce,
    fg_bg_decoupled_weighted_ce,
    fg_class_balanced_weighted_ce,
    early_learning_reg_loss,
    head_orthogonality_loss,
    base_bg_supervision_loss,
    joint_base_supervision_loss,
    soft_balanced_joint_distill_loss,
    centered_semantic_align_loss,
)
from ws_ss_fs3d.data.datasets import (
    to_batch,
    voxelize_crop_with_weights,
    extract_compact_support_instances,
    mix_support_instances_into_crop,
)
from ws_ss_fs3d.engine.models import FullBackbonePTv3, init_head_from_support, init_dual_semantic_head, evaluate_full_res, evaluate_generalized_full_res
from ws_ss_fs3d.methods.prototypes import (
    pool_superpoints_eq1,
    compute_support_prototypes_eq2,
    build_support_negative_controls_eq8,
)
from ws_ss_fs3d.methods.bridging import run_ocsb_bridging, run_ocsb_v2_bridging, export_sp_pseudo_labels, audit_pseudo_bank
from ws_ss_fs3d.methods.multimodal import run_mm_ocsb_bridging, run_gfsvl_plus, load_gfsvl_standard, run_centered_ocsb_soft
from ws_ss_fs3d.methods.ctb import collect_support_sp_samples, run_ctb_bridging
from ws_ss_fs3d.s3dis.extract_s3dis_cache import sc_to_fname, load_s3dis_raw


def prepare_s3dis_support(s3dis_root: str, split_obj: dict, novel_ids: list) -> list:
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
            sup_lbl[((raw_seg == cid) & (raw_inst == iid)) if iid >= 0 else (raw_seg == cid)] = n_idx
        out.append(dict(scene_id=sc, coord=coord, color=color, normal=normal, lbl=sup_lbl))
    return out


def preload_s3dis_val(s3dis_root: str, val_scenes: list, novel_ids: list, grid_size: float = 0.04, base_ids: list = None) -> list:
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
        if base_ids is not None:
            full_gen_gt = map_raw_to_generalized_labels(raw_seg, base_ids, novel_ids).astype(np.int8)
            out.append((data["coord"].astype(np.float32), data["grid_coord"].astype(np.int32), feat, data["inverse"].astype(np.int32), full_gt.astype(np.int8), full_gen_gt))
        else:
            out.append((data["coord"].astype(np.float32), data["grid_coord"].astype(np.int32), feat, data["inverse"].astype(np.int32), full_gt.astype(np.int8)))
    return out


@torch.no_grad()
def build_s3dis_clutter_dbase(d_base_rooms: list, cache_dir: str, s3dis_root: str, vlm_pack: dict, device: torch.device) -> tuple:
    """Computes legal D_base clutter (class 12) 3D/VLM prototypes & VLM superpoints strictly from 40% D_base rooms."""
    c3_sum = torch.zeros(192, dtype=torch.float64, device=device)
    c3_cnt = 0.0
    cvl_sum = torch.zeros(512, dtype=torch.float64, device=device)
    cvl_cnt = 0.0
    clut_vlm_l = []
    for sc in d_base_rooms:
        npz = np.load(os.path.join(cache_dir, f"{sc_to_fname(sc)}.npz"))
        f0 = npz["voxel_dec0"].astype(np.float32); f2 = npz["voxel_dec2"].astype(np.float32)
        f0 /= np.maximum(np.linalg.norm(f0, axis=1, keepdims=True), 1e-6)
        f2 /= np.maximum(np.linalg.norm(f2, axis=1, keepdims=True), 1e-6)
        h = np.concatenate([f0, f2], axis=1); h /= np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-6)
        inv = npz["inverse_idx"]; fidx = np.zeros(h.shape[0], dtype=np.int32); fidx[inv] = np.arange(inv.shape[0], dtype=np.int32)
        _, _, _, raw_seg, _ = load_s3dis_raw(s3dis_root, sc)
        v_raw = raw_seg[fidx]
        m12 = v_raw == 12
        if m12.any():
            c3_sum += torch.from_numpy(h[m12]).to(device).double().sum(dim=0)
            c3_cnt += float(m12.sum())
        if vlm_pack is not None and sc in vlm_pack["sp_vlm"]:
            v_sp = npz["sp_ids"][fidx]; n_sp = int(npz["sp_sizes"].shape[0])
            zvl_sc = vlm_pack["sp_vlm"][sc].float().to(device)
            tot = np.bincount(v_sp, minlength=n_sp)
            c12 = np.bincount(v_sp[m12], minlength=n_sp)
            p12 = np.nonzero((tot >= 5) & (c12 >= 0.6 * tot))[0]
            if p12.size > 0:
                sub = zvl_sc[torch.from_numpy(p12).long().to(device)]
                sub = sub[sub.norm(dim=-1) > 0.1]
                if sub.shape[0] > 0:
                    sub_n = F.normalize(sub, dim=-1)
                    clut_vlm_l.append(sub_n.cpu())
                    cvl_sum += sub_n.double().sum(dim=0)
                    cvl_cnt += float(sub_n.shape[0])
    p3_clut = F.normalize((c3_sum / max(1.0, c3_cnt)).float(), dim=-1).unsqueeze(0)
    pvl_clut = F.normalize((cvl_sum / max(1.0, cvl_cnt)).float(), dim=-1).unsqueeze(0)
    clut_vlm = torch.cat(clut_vlm_l, dim=0) if clut_vlm_l else torch.zeros((0, 512), dtype=torch.float32)
    return p3_clut, pvl_clut, clut_vlm


@torch.no_grad()
def build_s3dis_step0_bank(
    args, s3dis_root: str, cache_dir: str, prep_pt: str, sp_obj: dict,
    base_ids: list, novel_ids: list, u_scenes: list, device: torch.device, vlm_pack: dict = None,
    d_base_rooms: list = None,
) -> tuple:
    ck = torch.load(prep_pt, map_location="cpu", weights_only=False)
    P_base = ck["P_base10"].to(device).detach()
    sp_cache, u_map = ck["sp_cache"], ck["u_light_map"]
    num_novel = len(novel_ids)

    by_sc = {}
    for it in sp_obj["support"]:
        by_sc.setdefault(it["scene_id"], []).append(it)
    sup_sc_ord = sorted(by_sc.keys())
    z_sl, y_sl, r_sl, vsp_sl, nsp_sl = [], [], [], [], []
    sup_fg_z0, sup_fg_y0 = [], []
    cls_inst = {c: [] for c in range(1, num_novel + 1)}
    for sc in sup_sc_ord:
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
        _, _, _, raw_seg, raw_inst = load_s3dis_raw(s3dis_root, sc)
        v_raw, v_inst = raw_seg[fidx], raw_inst[fidx]
        sup_lbl = np.full(zv.shape[0], -1, dtype=np.int32)
        sup_lbl[map_raw_to_novel_labels(v_raw, novel_ids) == 0] = 0
        for s_it in by_sc[sc]:
            cid, iid, n_idx = s_it["orig_class_id"], s_it["instance_id"], s_it["novel_idx"]
            m = ((v_raw == cid) & (v_inst == iid)) if iid >= 0 else (v_raw == cid)
            sup_lbl[m] = n_idx
            if m.any():
                idx_m = np.nonzero(m)[0]
                cls_inst[n_idx].append(F.normalize(zv[torch.from_numpy(idx_m).to(device)].mean(dim=0), dim=-1))
                if args.ocsb_v2:
                    sub_i = idx_m[np.linspace(0, idx_m.size - 1, min(512, idx_m.size)).astype(int)]
                    sup_fg_z0.append(zv[torch.from_numpy(sub_i).to(device)])
                    sup_fg_y0.append(torch.full((sub_i.size,), n_idx, dtype=torch.long, device=device))
        z_sl.append(zv); y_sl.append(torch.from_numpy(sup_lbl).to(device))
        r_sl.append(torch.from_numpy(v_raw.astype(np.int32)).to(device))
        vsp_sl.append(torch.from_numpy(v_sp).to(device)); nsp_sl.append(int(npz["sp_sizes"].shape[0]))

    p_fg = compute_support_prototypes_eq2(z_sl, y_sl, num_novel + 1, device)[1:].detach()
    neg_0 = build_support_negative_controls_eq8(z_sl, y_sl, r_sl, vsp_sl, nsp_sl, num_novel)
    sub_banks = [torch.stack(cls_inst[c], dim=0) if (args.shot > 1 and len(cls_inst[c]) > 1) else p_fg[c - 1].unsqueeze(0) for c in range(1, num_novel + 1)]

    z_l, v_l, gt_l, u_l, offs = [], [], [], [], [0]
    for sc in u_scenes:
        zs, vs = sp_cache[sc]
        z_l.append(zs); v_l.append(vs); u_l.append(u_map[sc]); gt_l.append(u_map[sc]["sp_gt"])
        offs.append(offs[-1] + int(u_map[sc]["n_sp"]))
    z_u0, val_u0 = torch.cat(z_l, dim=0).to(device), torch.cat(v_l, dim=0).to(device)
    sp_gt0 = np.concatenate(gt_l, axis=0)
    sp_vox0 = np.concatenate([np.bincount(it["v_sp"], minlength=int(it["n_sp"])) for it in u_l], axis=0)

    out0, sp_prob_bank, clut_ctx, trans_p3_nv = None, None, None, None
    eff_base_ids = list(base_ids)
    if args.method in ("ctb3d", "ocsb_soft", "nobridge_soft") and vlm_pack is not None:
        zvl_u0 = torch.cat([vlm_pack["sp_vlm"][sc].float() for sc in u_scenes], dim=0).to(device)
        Pvl_bg = vlm_pack["P_vl_base"][args.fold].float().to(device)
        X3_sup, Xvl_sup, y_sup, X3_neg, Xvl_neg = collect_support_sp_samples(
            sup_sc_ord, z_sl, y_sl, vsp_sl, nsp_sl, vlm_pack["sp_vlm"], len(eff_base_ids), num_novel, device,
        )
        if args.method == "ctb3d":
            zvl_db, y_db = vlm_pack["dbase_vlm_sp"][args.fold]
            if args.use_clutter_bg and args.joint_head and d_base_rooms and (12 not in eff_base_ids) and (12 not in novel_ids):
                p3_clut, pvl_clut, clut_vlm = build_s3dis_clutter_dbase(d_base_rooms, cache_dir, s3dis_root, vlm_pack, device)
                P_base = torch.cat([P_base, p3_clut], dim=0)
                Pvl_bg = torch.cat([Pvl_bg, pvl_clut], dim=0)
                zvl_db = torch.cat([zvl_db.float(), clut_vlm], dim=0)
                y_db = torch.cat([y_db.long(), torch.full((clut_vlm.shape[0],), len(eff_base_ids), dtype=torch.long)], dim=0)
                eff_base_ids = eff_base_ids + [12]
                clut_ctx = dict(pvl_clut=pvl_clut.cpu(), clut_vlm=clut_vlm, eff_base_ids=eff_base_ids)
                X3_sup, Xvl_sup, y_sup, X3_neg, Xvl_neg = collect_support_sp_samples(
                    sup_sc_ord, z_sl, y_sl, vsp_sl, nsp_sl, vlm_pack["sp_vlm"], len(eff_base_ids), num_novel, device,
                )
            P_joint0, p_sp0, w_sp0, role_sp0 = run_ctb_bridging(
                z_u0, zvl_u0, val_u0, offs, p_fg, sub_banks, P_base,
                vlm_pack["sup_glob_vl"][(args.fold, args.shot)].to(device),
                [t.to(device) for t in vlm_pack["sup_inst_vl"][(args.fold, args.shot)]],
                Pvl_bg,
                vlm_pack["T20"][eff_base_ids].to(device), vlm_pack["T20"][novel_ids].to(device),
                X3_sup, Xvl_sup, y_sup, X3_neg, Xvl_neg,
                zvl_db.float().to(device), y_db.to(device),
                alpha_txt=args.vlm_alpha_txt, temp_init=args.ctb_temp,
                use_mlp=(not args.ctb_no_mlp), use_diff=(not args.ctb_no_diff),
                shot=args.shot,
            )
        else:
            ocsb_stats0 = {}
            P_joint0, p_sp0, w_sp0, role_sp0 = run_centered_ocsb_soft(
                z_u0, zvl_u0, val_u0, p_fg, sub_banks, P_base,
                vlm_pack["sup_glob_vl"][(args.fold, args.shot)].to(device),
                [t.to(device) for t in vlm_pack["sup_inst_vl"][(args.fold, args.shot)]],
                Pvl_bg,
                vlm_pack["T20"][eff_base_ids].to(device), vlm_pack["T20"][novel_ids].to(device),
                X3_neg, Xvl_neg,
                alpha_txt=args.vlm_alpha_txt, shot=args.shot,
                no_bridge=(args.method == "nobridge_soft"),
                X3_sup=X3_sup, Xvl_sup=Xvl_sup, y_sup=y_sup,
                prob_affine=True, sharpen_gamma=args.ocsb_gamma,
                sharpen_fg_only=(not args.ocsb_sharpen_all), out_stats=ocsb_stats0,
            )
            clut_ctx = dict(gap_3d_0=ocsb_stats0.get("gap_3d"))
        if args.joint_head:
            sp_prob_bank = {sc: P_joint0[offs[i]:offs[i + 1]].copy() for i, sc in enumerate(u_scenes)}
            if clut_ctx is not None:
                clut_ctx["prev_prob_bank"] = sp_prob_bank
            P_nv_t = torch.from_numpy(P_joint0[:, len(eff_base_ids):].astype(np.float32)).to(device)
            P_nv_t = P_nv_t * (P_nv_t >= 0.45).float() * val_u0.float().unsqueeze(1)
            w_sum = P_nv_t.sum(dim=0)
            z3_n = F.normalize(z_u0.float(), dim=-1)
            cent = (P_nv_t.T @ z3_n)
            trans_p3_nv = torch.stack([
                F.normalize(0.5 * F.normalize(p_fg[c], dim=-1) + 0.5 * F.normalize(cent[c], dim=-1), dim=-1)
                if w_sum[c].item() > 5.0 else F.normalize(p_fg[c], dim=-1)
                for c in range(num_novel)
            ], dim=0).cpu()
    elif args.method == "gfsvl" and vlm_pack is not None:
        p_sp0, w_sp0, role_sp0 = load_gfsvl_standard(vlm_pack, args.fold, args.shot, u_scenes, base_ids, novel_ids, val_u0, sp_vox0, device, args.bg_ratio)
    elif args.method == "gfsvl_plus" and vlm_pack is not None:
        zvl_u0 = torch.cat([vlm_pack["sp_vlm"][sc].float() for sc in u_scenes], dim=0).to(device)
        p_sp0, w_sp0, role_sp0 = run_gfsvl_plus(
            z_u0, zvl_u0, val_u0, p_fg, sub_banks, P_base,
            vlm_pack["sup_glob_vl"][(args.fold, args.shot)].to(device),
            [t.to(device) for t in vlm_pack["sup_inst_vl"][(args.fold, args.shot)]],
            vlm_pack["P_vl_base"][args.fold].to(device),
            vlm_pack["T20"][base_ids].to(device), vlm_pack["T20"][novel_ids].to(device),
            offs, sp_vox0, alpha_txt=args.vlm_alpha_txt, bg_ratio=args.bg_ratio,
        )
    elif args.method in ("mm_ocsb", "mm_nobridge") and vlm_pack is not None:
        zvl_u0 = torch.cat([vlm_pack["sp_vlm"][sc].float() for sc in u_scenes], dim=0).to(device)
        p_sp0, w_sp0, role_sp0, out0 = run_mm_ocsb_bridging(
            z_u0, zvl_u0, val_u0, p_fg, sub_banks, P_base,
            vlm_pack["sup_glob_vl"][(args.fold, args.shot)].to(device),
            [t.to(device) for t in vlm_pack["sup_inst_vl"][(args.fold, args.shot)]],
            vlm_pack["P_vl_base"][args.fold].to(device),
            vlm_pack["T20"][base_ids].to(device), vlm_pack["T20"][novel_ids].to(device),
            neg_0, {c: v.float().to(device) for c, v in vlm_pack["sup_neg_vl"][(args.fold, args.shot)].items()},
            sp_vox0, alpha_txt=args.vlm_alpha_txt, fg_damp=(not args.no_fg_damp),
            bg_ratio=args.bg_ratio, no_bridge=(args.method == "mm_nobridge"),
        )
    elif args.ocsb_v2:
        assert args.dbase_sp_pt and os.path.isfile(args.dbase_sp_pt), f"Missing --dbase-sp-pt {args.dbase_sp_pt}"
        dbp0 = torch.load(args.dbase_sp_pt, map_location="cpu", weights_only=False)
        edges_u = []
        for sc_e in u_scenes:
            epz = np.load(os.path.join(cache_dir, f"{sc_to_fname(sc_e)}.npz"))
            if "edge_src" in epz:
                edges_u.append((epz["edge_src"].astype(np.int32), epz["edge_dst"].astype(np.int32), epz["edge_normal_cos"].astype(np.float32)))
            else:
                edges_u.append((np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32)))
        clut_ctx = dict(edges_per_scene=edges_u)
        p_sp0, w_sp0, role_sp0, out0 = run_ocsb_v2_bridging(
            z_u0, val_u0, dbp0["z_sp"].float(), dbp0["y_b"].long(),
            torch.cat(sup_fg_z0, dim=0), torch.cat(sup_fg_y0, dim=0),
            sub_banks, neg_0, len(eff_base_ids), num_novel, sp_vox0,
            edges_per_scene=edges_u, offs=offs, n_em_rounds=(0 if args.no_bridge else 2),
            fg_damp=(not args.no_fg_damp), seed=42 + args.fold * 10 + args.shot,
        )
        del dbp0
    else:
        out0 = run_ocsb_bridging(z_u0, val_u0, p_fg, sub_banks, P_base, neg_0, no_bridge=args.no_bridge)
        p_sp0, w_sp0, role_sp0 = export_sp_pseudo_labels(out0, val_u0, num_novel, sp_vox0, beta_omit=0.5, bg_ratio=args.bg_ratio, abs_prob_weight=True, fg_damp=(not args.no_fg_damp), no_bridge=args.no_bridge)

    aud0 = audit_pseudo_bank(out0, p_sp0, sp_gt0, u_l, offs, num_novel)
    sp_bank = {sc: (p_sp0[offs[i]:offs[i + 1]].copy(), w_sp0[offs[i]:offs[i + 1]].copy(), role_sp0[offs[i]:offs[i + 1]].copy()) for i, sc in enumerate(u_scenes)}
    extra_s0 = dict(
        clut_ctx=clut_ctx,
        trans_p3_nv=trans_p3_nv,
        z_u0=z_u0.cpu() if args.dual_head else None,
        val_u0=val_u0.cpu() if args.dual_head else None,
    )
    return sp_bank, sp_prob_bank, u_map, P_base.cpu(), aud0, extra_s0


@torch.no_grad()
def refresh_s3dis_bank(
    args, teacher: FullBackbonePTv3, s3dis_root: str, cache_dir: str, base_rooms: list, base_ids: list,
    sp_obj: dict, novel_ids: list, u_scenes: list, u_map: dict, device: torch.device, vlm_pack: dict = None,
    clut_ctx: dict = None,
) -> tuple:
    t_ref = time.time()
    teacher.eval()
    num_novel = len(novel_ids)
    cs1 = CenterShift(apply_z=True)
    gs = GridSample(grid_size=args.grid_size, hash_type="fnv", mode="train", keys=("coord", "color", "normal"), return_grid_coord=True, return_inverse=True)
    cs2, nc = CenterShift(apply_z=False), NormalizeColor()

    def extract_sc(sc):
        coord, color, normal, raw_seg, raw_inst = load_s3dis_raw(s3dis_root, sc)
        d = nc(cs2(gs(cs1(dict(coord=coord.copy(), color=color.copy(), normal=normal.copy())))))
        inv = d["inverse"].astype(np.int32)
        fidx = np.zeros(d["coord"].shape[0], dtype=np.int32)
        fidx[inv] = np.arange(inv.shape[0], dtype=np.int32)
        feat = np.concatenate([d["color"], d["normal"]], axis=1).astype(np.float32)
        z_vox = teacher.extract_feat(dict(
            coord=torch.from_numpy(d["coord"].astype(np.float32)).to(device),
            grid_coord=torch.from_numpy(d["grid_coord"].astype(np.int32)).to(device),
            feat=torch.from_numpy(feat).to(device),
            offset=torch.tensor([d["coord"].shape[0]], dtype=torch.long, device=device),
        ))
        return z_vox, fidx, raw_seg, raw_inst

    D = teacher.feat_dim
    base_sums = torch.zeros((len(base_ids), D), dtype=torch.float64, device=device)
    base_cnts = torch.zeros((len(base_ids),), dtype=torch.float64, device=device)
    bid_lut_r = {int(b): i for i, b in enumerate(base_ids)}
    z_db_l, y_db_l = [], []
    for sc in base_rooms:
        z_vox, fidx, raw_seg, _ = extract_sc(sc)
        v_raw = raw_seg[fidx]
        for bi, bid in enumerate(base_ids):
            idx = np.nonzero(v_raw == bid)[0]
            if idx.size > 0:
                base_sums[bi] += z_vox[torch.from_numpy(idx).to(device)].double().sum(dim=0)
                base_cnts[bi] += float(idx.size)
        if args.ocsb_v2:
            npz_b = np.load(os.path.join(cache_dir, f"{sc_to_fname(sc)}.npz"))
            v_sp_b = npz_b["sp_ids"][fidx].astype(np.int64)
            n_sp_b = int(npz_b["sp_sizes"].shape[0])
            zs_b, vs_b, _ = pool_superpoints_eq1(z_vox, torch.from_numpy(v_sp_b).to(device), n_sp_b)
            v_b = np.full(v_raw.shape[0], -1, dtype=np.int32)
            for oid, bi in bid_lut_r.items():
                v_b[v_raw == oid] = bi
            tot_b = np.bincount(v_sp_b, minlength=n_sp_b)
            vb_m = v_b >= 0
            if vb_m.any():
                cnts_b = np.zeros((n_sp_b, len(base_ids)), dtype=np.int32)
                np.add.at(cnts_b, (v_sp_b[vb_m], v_b[vb_m]), 1)
                maj_b = cnts_b.argmax(axis=1)
                keep_b = vs_b.cpu().numpy() & (tot_b >= 5) & (cnts_b.max(axis=1) >= 0.8 * tot_b)
                if keep_b.any():
                    z_db_l.append(zs_b.cpu()[keep_b])
                    y_db_l.append(torch.from_numpy(maj_b[keep_b].astype(np.int64)))
    P_base = F.normalize((base_sums / base_cnts.clamp_min(1.0).unsqueeze(1)).float(), dim=-1)

    by_sc = {}
    for it in sp_obj["support"]:
        by_sc.setdefault(it["scene_id"], []).append(it)
    sup_sc_ord = sorted(by_sc.keys())
    z_sl, y_sl, r_sl, vsp_sl, nsp_sl = [], [], [], [], []
    sup_fg_zr, sup_fg_yr = [], []
    cls_inst = {c: [] for c in range(1, num_novel + 1)}
    for sc in sup_sc_ord:
        z_vox, fidx, raw_seg, raw_inst = extract_sc(sc)
        npz = np.load(os.path.join(cache_dir, f"{sc_to_fname(sc)}.npz"))
        v_sp = npz["sp_ids"][fidx].astype(np.int64)
        v_raw, v_inst = raw_seg[fidx], raw_inst[fidx]
        sup_lbl = np.full(z_vox.shape[0], -1, dtype=np.int32)
        sup_lbl[map_raw_to_novel_labels(v_raw, novel_ids) == 0] = 0
        for s_it in by_sc[sc]:
            cid, iid, n_idx = s_it["orig_class_id"], s_it["instance_id"], s_it["novel_idx"]
            m = ((v_raw == cid) & (v_inst == iid)) if iid >= 0 else (v_raw == cid)
            sup_lbl[m] = n_idx
            if m.any():
                idx_m = np.nonzero(m)[0]
                cls_inst[n_idx].append(F.normalize(z_vox[torch.from_numpy(idx_m).to(device)].mean(dim=0), dim=-1))
                if args.ocsb_v2:
                    sub_i = idx_m[np.linspace(0, idx_m.size - 1, min(512, idx_m.size)).astype(int)]
                    sup_fg_zr.append(z_vox[torch.from_numpy(sub_i).to(device)])
                    sup_fg_yr.append(torch.full((sub_i.size,), n_idx, dtype=torch.long, device=device))
        z_sl.append(z_vox); y_sl.append(torch.from_numpy(sup_lbl).to(device)); r_sl.append(torch.from_numpy(v_raw.astype(np.int32)).to(device))
        vsp_sl.append(torch.from_numpy(v_sp).to(device)); nsp_sl.append(int(npz["sp_sizes"].shape[0]))
    p_fg = compute_support_prototypes_eq2(z_sl, y_sl, num_novel + 1, device)[1:]
    neg_ctrl = build_support_negative_controls_eq8(z_sl, y_sl, r_sl, vsp_sl, nsp_sl, num_novel)
    sub_banks = [torch.stack(cls_inst[c], dim=0) if (args.shot > 1 and len(cls_inst[c]) > 1) else p_fg[c - 1].unsqueeze(0) for c in range(1, num_novel + 1)]

    z_l, v_l, gt_l, u_l, offs = [], [], [], [], [0]
    for sc in u_scenes:
        z_vox, fidx, _, _ = extract_sc(sc)
        npz = np.load(os.path.join(cache_dir, f"{sc_to_fname(sc)}.npz"))
        n_sp = int(u_map[sc]["n_sp"])
        zs, vs, _ = pool_superpoints_eq1(z_vox, torch.from_numpy(npz["sp_ids"][fidx].astype(np.int64)).to(device), n_sp)
        z_l.append(zs.cpu()); v_l.append(vs.cpu()); u_l.append(u_map[sc]); gt_l.append(u_map[sc]["sp_gt"])
        offs.append(offs[-1] + n_sp)
    z_u, val_u = torch.cat(z_l, dim=0).to(device), torch.cat(v_l, dim=0).to(device)
    sp_gt = np.concatenate(gt_l, axis=0)
    sp_vox = np.concatenate([np.bincount(it["v_sp"], minlength=int(it["n_sp"])) for it in u_l], axis=0)

    out, sp_prob_bank = None, None
    if args.method == "ctb3d" and vlm_pack is not None:
        zvl_u = torch.cat([vlm_pack["sp_vlm"][sc].float() for sc in u_scenes], dim=0).to(device)
        zvl_db, y_db = vlm_pack["dbase_vlm_sp"][args.fold]
        Pvl_bg = vlm_pack["P_vl_base"][args.fold].float().to(device)
        if clut_ctx is not None:
            Pvl_bg = torch.cat([Pvl_bg, clut_ctx["pvl_clut"].to(device)], dim=0)
            cv = clut_ctx["clut_vlm"]
            zvl_db = torch.cat([zvl_db.float(), cv], dim=0)
            y_db = torch.cat([y_db.long(), torch.full((cv.shape[0],), len(base_ids) - 1, dtype=torch.long)], dim=0)
        X3_sup, Xvl_sup, y_sup, X3_neg, Xvl_neg = collect_support_sp_samples(
            sup_sc_ord, z_sl, y_sl, vsp_sl, nsp_sl, vlm_pack["sp_vlm"], len(base_ids), num_novel, device,
        )
        P_joint, p_sp, w_sp, role_sp = run_ctb_bridging(
            z_u, zvl_u, val_u, offs, p_fg, sub_banks, P_base,
            vlm_pack["sup_glob_vl"][(args.fold, args.shot)].to(device),
            [t.to(device) for t in vlm_pack["sup_inst_vl"][(args.fold, args.shot)]],
            Pvl_bg,
            vlm_pack["T20"][base_ids].to(device), vlm_pack["T20"][novel_ids].to(device),
            X3_sup, Xvl_sup, y_sup, X3_neg, Xvl_neg,
            zvl_db.float().to(device), y_db.to(device),
            alpha_txt=args.vlm_alpha_txt, temp_init=args.ctb_temp,
            use_mlp=(not args.ctb_no_mlp), use_diff=(not args.ctb_no_diff),
            shot=args.shot,
        )
        if args.joint_head:
            sp_prob_bank = {sc: P_joint[offs[i]:offs[i + 1]].copy() for i, sc in enumerate(u_scenes)}
    elif args.method in ("ocsb_soft", "nobridge_soft") and vlm_pack is not None:
        zvl_u = torch.cat([vlm_pack["sp_vlm"][sc].float() for sc in u_scenes], dim=0).to(device)
        Pvl_bg = vlm_pack["P_vl_base"][args.fold].float().to(device)
        X3_sup, Xvl_sup, y_sup, X3_neg, Xvl_neg = collect_support_sp_samples(
            sup_sc_ord, z_sl, y_sl, vsp_sl, nsp_sl, vlm_pack["sp_vlm"], len(base_ids), num_novel, device,
        )
        p_fg_ref, sb_ref = p_fg, list(sub_banks)
        if clut_ctx is not None and clut_ctx.get("prev_prob_bank") is not None:
            P_prev = torch.from_numpy(
                np.concatenate([clut_ctx["prev_prob_bank"][sc] for sc in u_scenes], axis=0).astype(np.float32)
            ).to(device)
            B_c = len(base_ids)
            P_nv = P_prev[:, B_c:]
            P_nv = P_nv * (P_nv >= 0.50).float() * (val_u & (zvl_u.norm(dim=-1) > 0.1)).float().unsqueeze(1)
            w_s = P_nv.sum(dim=0)
            z3_un = F.normalize(z_u.float(), dim=-1)
            cent_u = P_nv.T @ z3_un
            p_fg_l, sb_l = [], []
            for c_i in range(num_novel):
                pf_n = F.normalize(p_fg[c_i], dim=-1)
                if w_s[c_i].item() > 5.0:
                    cu_n = F.normalize(cent_u[c_i], dim=-1)
                    p_fg_l.append(F.normalize(0.5 * pf_n + 0.5 * cu_n, dim=-1))
                    sb_l.append(torch.cat([F.normalize(sub_banks[c_i], dim=-1), cu_n.unsqueeze(0)], dim=0))
                else:
                    p_fg_l.append(pf_n)
                    sb_l.append(F.normalize(sub_banks[c_i], dim=-1))
            p_fg_ref, sb_ref = torch.stack(p_fg_l, dim=0), sb_l
            del P_prev, P_nv, z3_un, cent_u
        P_joint, p_sp, w_sp, role_sp = run_centered_ocsb_soft(
            z_u, zvl_u, val_u, p_fg_ref, sb_ref, P_base,
            vlm_pack["sup_glob_vl"][(args.fold, args.shot)].to(device),
            [t.to(device) for t in vlm_pack["sup_inst_vl"][(args.fold, args.shot)]],
            Pvl_bg,
            vlm_pack["T20"][base_ids].to(device), vlm_pack["T20"][novel_ids].to(device),
            X3_neg, Xvl_neg,
            alpha_txt=args.vlm_alpha_txt, shot=args.shot,
            no_bridge=(args.method == "nobridge_soft"),
            X3_sup=X3_sup, Xvl_sup=Xvl_sup, y_sup=y_sup,
            prob_affine=True, sharpen_gamma=args.ocsb_gamma,
            sharpen_fg_only=(not args.ocsb_sharpen_all),
            target_gap_3d=(clut_ctx.get("gap_3d_0") if clut_ctx is not None else None),
        )
        if args.joint_head:
            sp_prob_bank = {sc: P_joint[offs[i]:offs[i + 1]].copy() for i, sc in enumerate(u_scenes)}
            if clut_ctx is not None:
                clut_ctx["prev_prob_bank"] = sp_prob_bank
    elif args.method in ("mm_ocsb", "mm_nobridge") and vlm_pack is not None:
        zvl_u = torch.cat([vlm_pack["sp_vlm"][sc].float() for sc in u_scenes], dim=0).to(device)
        p_sp, w_sp, role_sp, out = run_mm_ocsb_bridging(
            z_u, zvl_u, val_u, p_fg, sub_banks, P_base,
            vlm_pack["sup_glob_vl"][(args.fold, args.shot)].to(device),
            [t.to(device) for t in vlm_pack["sup_inst_vl"][(args.fold, args.shot)]],
            vlm_pack["P_vl_base"][args.fold].to(device),
            vlm_pack["T20"][base_ids].to(device), vlm_pack["T20"][novel_ids].to(device),
            neg_ctrl, {c: v.float().to(device) for c, v in vlm_pack["sup_neg_vl"][(args.fold, args.shot)].items()},
            sp_vox, alpha_txt=args.vlm_alpha_txt, fg_damp=(not args.no_fg_damp),
            bg_ratio=args.bg_ratio, no_bridge=(args.method == "mm_nobridge"),
        )
    elif args.ocsb_v2 and z_db_l and sup_fg_zr:
        edges_r = clut_ctx.get("edges_per_scene") if clut_ctx is not None else None
        p_sp, w_sp, role_sp, out = run_ocsb_v2_bridging(
            z_u, val_u, torch.cat(z_db_l, dim=0), torch.cat(y_db_l, dim=0),
            torch.cat(sup_fg_zr, dim=0), torch.cat(sup_fg_yr, dim=0),
            sub_banks, neg_ctrl, len(base_ids), num_novel, sp_vox,
            edges_per_scene=edges_r, offs=offs, n_em_rounds=(0 if args.no_bridge else 2),
            fg_damp=(not args.no_fg_damp), seed=42 + args.fold * 10 + args.shot,
        )
    else:
        out = run_ocsb_bridging(z_u, val_u, p_fg, sub_banks, P_base, neg_ctrl, no_bridge=args.no_bridge)
        p_sp, w_sp, role_sp = export_sp_pseudo_labels(out, val_u, num_novel, sp_vox, beta_omit=0.5, bg_ratio=args.bg_ratio, abs_prob_weight=True, fg_damp=(not args.no_fg_damp), no_bridge=args.no_bridge)

    aud = audit_pseudo_bank(out, p_sp, sp_gt, u_l, offs, num_novel)
    aud["refresh_sec"] = round(time.time() - t_ref, 1)
    sp_bank = {sc: (p_sp[offs[i]:offs[i + 1]].copy(), w_sp[offs[i]:offs[i + 1]].copy(), role_sp[offs[i]:offs[i + 1]].copy()) for i, sc in enumerate(u_scenes)}
    return sp_bank, sp_prob_bank, aud


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=[
        "s_only", "pifs", "pop_3d", "fixmatch_3d", "freematch_3d", "attmpti_3d", "gfsvl_3d", "scope_adapted",
        "oracle", "ocsb_v3", "gfsvl", "gfsvl_plus", "mm_nobridge", "mm_ocsb", "ctb3d", "ocsb_soft", "nobridge_soft",
    ])
    ap.add_argument("--fold", type=int, required=True, choices=[0, 1])
    ap.add_argument("--shot", type=int, required=True, choices=[1, 5])
    ap.add_argument("--split-id", type=int, required=True)
    ap.add_argument("--s3dis-root", required=True)
    ap.add_argument("--split-json", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--prep-pt", default="")
    ap.add_argument("--pseudo-dir", default="")
    ap.add_argument("--vlm-pack", default="")
    ap.add_argument("--vlm-alpha-txt", type=float, default=0.6)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--grid-size", type=float, default=0.04)
    ap.add_argument("--lr-enc", type=float, default=1e-4)
    ap.add_argument("--lr-dec", type=float, default=3e-4)
    ap.add_argument("--lr-head", type=float, default=3e-3)
    ap.add_argument("--no-fg-damp", action="store_true")
    ap.add_argument("--no-bridge", action="store_true")
    ap.add_argument("--ocsb-v2", action="store_true")
    ap.add_argument("--dbase-sp-pt", default="")
    ap.add_argument("--balanced-base", action="store_true")
    ap.add_argument("--layer", default="", choices=["", "dec0", "dec2", "dec0_dec2"])
    ap.add_argument("--refresh-steps", type=int, nargs="*", default=[350])
    ap.add_argument("--base-replay", type=float, default=0.5)
    ap.add_argument("--focal-base-replay", action="store_true")
    ap.add_argument("--bg-ratio", type=float, default=0.0)
    ap.add_argument("--u-weight", type=float, default=0.25)
    ap.add_argument("--u-balanced-ce", action="store_true")
    ap.add_argument("--u-lovasz-w", type=float, default=0.0)
    ap.add_argument("--sup-weight", type=float, default=1.0)
    ap.add_argument("--sup-weight-end", type=float, default=-1.0)
    ap.add_argument("--ema-decay", type=float, default=0.99)
    ap.add_argument("--ema-distill", type=float, default=0.0)
    ap.add_argument("--elr-weight", type=float, default=1.0)
    ap.add_argument("--risk-elr", action="store_true")
    ap.add_argument("--orth-head", type=float, default=0.2)
    ap.add_argument("--joint-head", action="store_true")
    ap.add_argument("--dual-head", action="store_true")
    ap.add_argument("--mix-sup", action="store_true")
    ap.add_argument("--use-clutter-bg", action="store_true")
    ap.add_argument("--vlm-align", type=float, default=0.0)
    ap.add_argument("--cb-u-sample", action="store_true")
    ap.add_argument("--ctb-temp", type=float, default=0.65)
    ap.add_argument("--ctb-no-mlp", action="store_true")
    ap.add_argument("--ctb-no-diff", action="store_true")
    ap.add_argument("--ocsb-gamma", type=float, default=1.5)
    ap.add_argument("--ocsb-sharpen-all", action="store_true")
    ap.add_argument("--protect-blind-bg", action="store_true")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    is_mm = args.method in ("gfsvl", "gfsvl_plus", "mm_nobridge", "mm_ocsb", "ctb3d", "ocsb_soft", "nobridge_soft")
    layer = args.layer if args.layer else ("dec0_dec2" if (args.method == "ocsb_v3" or is_mm) else "dec0")
    cfg = json.load(open(args.split_json, "r", encoding="utf-8"))
    novel_ids, novel_names, base_ids = cfg["novel_ids"], cfg["novel_names"], cfg["base_ids"]
    num_novel = len(novel_ids)
    sp_obj = cfg["splits"][args.split_id]
    u_scenes, d_base_rooms, val_scenes = sp_obj["unlabeled_all_scans"], cfg["d_base_rooms"], cfg["query_val_scenes"]
    device = torch.device("cuda:0")

    seed = 1000 + args.split_id + 100 * args.fold + 10 * args.shot
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)

    vlm_pack = torch.load(args.vlm_pack, map_location="cpu", weights_only=False) if (args.vlm_pack and (is_mm or args.vlm_align > 0.0)) else None
    bank_npz, sp_bank, sp_prob_bank, u_map, P_base_cpu, aud0, extra_s0 = None, None, None, None, None, None, {}
    if args.method in ("attmpti_3d", "gfsvl_3d", "scope_adapted"):
        p_a = os.path.join(args.pseudo_dir, f"f{args.fold}_k{args.shot}", f"sp{args.split_id}", f"{args.method}.npz")
        p_b = os.path.join(args.pseudo_dir, f"s3dis_f{args.fold}_k{args.shot}_sp{args.split_id}_{args.method}.npz")
        bank_npz = np.load(p_a if os.path.isfile(p_a) else p_b)
    elif args.method == "ocsb_v3" or is_mm:
        sp_bank, sp_prob_bank, u_map, P_base_cpu, aud0, extra_s0 = build_s3dis_step0_bank(
            args, args.s3dis_root, args.cache_dir, args.prep_pt, sp_obj, base_ids, novel_ids, u_scenes, device, vlm_pack=vlm_pack, d_base_rooms=d_base_rooms,
        )
    elif args.joint_head and args.prep_pt:
        ck_p = torch.load(args.prep_pt, map_location="cpu", weights_only=False)
        P_base_cpu = ck_p["P_base10"]
        if args.dual_head:
            sp_c = ck_p["sp_cache"]
            extra_s0["z_u0"] = torch.cat([sp_c[s][0] for s in u_scenes], dim=0).cpu()
            extra_s0["val_u0"] = torch.cat([sp_c[s][1] for s in u_scenes], dim=0).cpu()
        del ck_p

    clut_ctx = extra_s0.get("clut_ctx")
    eff_base_ids = clut_ctx["eff_base_ids"] if (clut_ctx is not None and "eff_base_ids" in clut_ctx) else list(base_ids)
    sup_cls_w = None
    bad_1s_classes = set()
    sem_scale_init = None
    if args.method in ("ctb3d", "ocsb_soft", "nobridge_soft") and vlm_pack is not None:
        pvl_fg0 = F.normalize(vlm_pack["sup_glob_vl"][(args.fold, args.shot)].float(), dim=-1)
        Pvl_bg0 = F.normalize(vlm_pack["P_vl_base"][args.fold].float(), dim=-1)
        if clut_ctx is not None and "pvl_clut" in clut_ctx:
            Pvl_bg0 = torch.cat([Pvl_bg0, F.normalize(clut_ctx["pvl_clut"].float(), dim=-1)], dim=0)
        Tn0 = F.normalize(vlm_pack["T20"][novel_ids].float(), dim=-1)
        txt_margin0 = (pvl_fg0 * Tn0).sum(dim=-1) - (Pvl_bg0 @ Tn0.T).max(dim=0).values
        sem_scale_init = torch.full((len(eff_base_ids) + num_novel,), 8.0, dtype=torch.float32)
        for c_i in range(num_novel):
            if float(txt_margin0[c_i].item()) < 0.0:
                sem_scale_init[len(eff_base_ids) + c_i] = 4.0
    blind_novel_mask = None
    if args.protect_blind_bg and args.method in ("ocsb_soft", "nobridge_soft") and vlm_pack is not None and sp_bank is not None:
        Tb0 = F.normalize(vlm_pack["T20"][eff_base_ids].float(), dim=-1)
        tm_sup = (pvl_fg0 * Tn0).sum(dim=-1) - (pvl_fg0 @ Tb0.T).max(dim=1).values
        all_p = np.concatenate([sp_bank[sc][0] for sc in u_scenes])
        val_p = all_p[all_p >= 0]
        u_cov = np.array([(val_p == (c + 1)).mean() if val_p.size > 0 else 0.0 for c in range(num_novel)])
        bm = [(float(tm_sup[c].item()) < 0.0 and float(u_cov[c]) < 0.003) for c in range(num_novel)]
        if any(bm):
            blind_novel_mask = torch.tensor(bm, dtype=torch.bool, device=device)
            print(f"  [BLIND_BG_PROTECT] protected={[novel_names[i] for i, b in enumerate(bm) if b]}", flush=True)

    base_names = resolve_class_names(base_ids, "s3dis")
    sup_scenes = prepare_s3dis_support(args.s3dis_root, sp_obj, novel_ids)
    val_cache = preload_s3dis_val(args.s3dis_root, val_scenes, novel_ids, grid_size=args.grid_size, base_ids=base_ids if args.joint_head else None)

    mu_vlm_dev, zvl_u0_pw = None, None
    if (args.vlm_align > 0.0 or args.dual_head) and vlm_pack is not None:
        u_vl_stack = torch.cat([vlm_pack["sp_vlm"][sc].float() for sc in u_scenes], dim=0)
        m_nz_all = u_vl_stack.norm(dim=-1) > 0.1
        mu_vlm_dev = F.normalize(u_vl_stack[m_nz_all], dim=-1).mean(dim=0, keepdim=True).to(device)
        if args.dual_head and extra_s0.get("z_u0") is not None:
            zvl_u0_pw = u_vl_stack
        else:
            del u_vl_stack
        del m_nz_all

    num_base_head = len(eff_base_ids) if args.joint_head else 0
    vlm_dim_head = 512 if ((args.vlm_align > 0.0 or args.dual_head) and vlm_pack is not None) else 0
    seg_m0 = build_ptv3_model(args.ckpt, num_classes=6, device=device)
    p_base_init = P_base_cpu if args.joint_head else None
    if args.joint_head and layer == "dec0" and hasattr(seg_m0, "seg_head") and seg_m0.seg_head.weight.shape == (num_base_head, 64):
        p_base_init = F.normalize(seg_m0.seg_head.weight.detach().float(), dim=-1)
    model = FullBackbonePTv3(
        seg_m0.backbone,
        num_novel, layer=layer, num_base=num_base_head, vlm_dim=vlm_dim_head, dual_head=(args.dual_head and args.joint_head),
    ).to(device)
    init_head_from_support(model, sup_scenes, num_novel, device, rng, p_base=p_base_init)
    if args.joint_head and extra_s0.get("trans_p3_nv") is not None:
        with torch.no_grad():
            model.head.weight[num_base_head:num_base_head + num_novel].copy_(extra_s0["trans_p3_nv"].to(device))
    if model.dual_head and extra_s0.get("z_u0") is not None and zvl_u0_pw is not None and mu_vlm_dev is not None:
        T_joint_init = torch.cat([vlm_pack["T20"][eff_base_ids], vlm_pack["T20"][novel_ids]], dim=0)
        pw_cos = init_dual_semantic_head(model, extra_s0["z_u0"], zvl_u0_pw, extra_s0["val_u0"], T_joint_init, mu_vlm_dev, device, sem_scale_init=sem_scale_init)
        print(f"  [DUAL_HEAD_INIT] Pre-warmed vlm_proj unsupervisedly on U (B={num_base_head}): cos={pw_cos:.3f}", flush=True)
    extra_s0.pop("z_u0", None); extra_s0.pop("val_u0", None); del zvl_u0_pw
    torch.cuda.empty_cache()

    is_online = args.method in ("fixmatch_3d", "freematch_3d")
    use_teacher = is_online or args.method == "ocsb_v3" or is_mm
    teacher = None
    ref_teacher = None
    if use_teacher:
        teacher = FullBackbonePTv3(
            build_ptv3_model(args.ckpt, num_classes=6, device=device).backbone,
            num_novel, layer=layer, num_base=num_base_head, vlm_dim=vlm_dim_head, dual_head=(args.dual_head and args.joint_head),
        ).to(device)
        teacher.load_state_dict(model.state_dict())
        for p in teacher.parameters():
            p.requires_grad = False
        teacher.eval()
    if args.method == "pifs" and args.joint_head:
        ref_teacher = FullBackbonePTv3(
            build_ptv3_model(args.ckpt, num_classes=6, device=device).backbone,
            num_novel, layer=layer, num_base=num_base_head,
        ).to(device)
        ref_teacher.load_state_dict(model.state_dict())
        for p in ref_teacher.parameters():
            p.requires_grad = False
        ref_teacher.eval()

    enc_params, dec_params, head_params = [], [], model.head_parameters()
    base_aux_head = torch.nn.Linear(model.feat_dim, len(eff_base_ids)).to(device) if ((args.method == "ocsb_v3" or is_mm) and args.base_replay > 0.0 and not args.joint_head) else None
    if base_aux_head is not None:
        head_params.extend(list(base_aux_head.parameters()))
    base_id_lut = {int(b): idx for idx, b in enumerate(eff_base_ids)}
    for name, p in model.backbone.named_parameters():
        p.requires_grad = True
        (dec_params if name.startswith("dec.") else enc_params).append(p)
    opt = torch.optim.AdamW([
        dict(params=enc_params, lr=args.lr_enc, weight_decay=1e-2),
        dict(params=dec_params, lr=args.lr_dec, weight_decay=1e-2),
        dict(params=head_params, lr=args.lr_head, weight_decay=1e-3),
    ])
    warmup = max(10, int(0.05 * args.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: (st + 1) / warmup if st < warmup else 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * (st - warmup) / max(1, args.steps - warmup))))
    lovasz_fn = LovaszLoss(mode="multiclass", ignore_index=-1)

    metrics_logger = MetricsLogger(args.out_json)
    print(
        f"[RUN_HEADER] git={get_git_sha()} gpu=\"{get_gpu_name(device)}\" ds=s3dis mode={args.method} "
        f"F{args.fold} k{args.shot} sp{args.split_id} layer={layer} joint={args.joint_head} align={args.vlm_align} "
        f"steps={args.steps}x{args.grad_accum} lr={args.lr_enc:.0e}/{args.lr_dec:.0e} u={args.u_weight} bg={args.bg_ratio} "
        f"refresh={args.refresh_steps} | D_base={len(d_base_rooms)} S={len(sup_scenes)} U={len(u_scenes)} Q={len(val_scenes)}",
        flush=True,
    )
    if aud0 is not None:
        print(f"[INIT_STEP0 F{args.fold} k{args.shot} {args.method}] All={aud0['all_prec']:.1f}/{aud0['all_rec']:.1f} F1={aud0['all_f1']:.1f} Bg={aud0['bg_prec']:.1f}({aud0['bg_pass']:.1f}%) ({time.time()-t0:.1f}s)", flush=True)

    def _build_cls_pools(bank: dict) -> list:
        pools = [[] for _ in range(num_novel)]
        for sc_id in u_scenes:
            p_s = bank[sc_id][0]
            for c in range(num_novel):
                if int((p_s == (c + 1)).sum()) >= 2:
                    pools[c].append(sc_id)
        return [pl if pl else list(u_scenes) for pl in pools]

    cls_scene_pools = _build_cls_pools(sp_bank) if (args.cb_u_sample and sp_bank is not None) else None
    sup_inst_pool = extract_compact_support_instances(sup_scenes, num_novel, grid_size=args.grid_size, skip_classes=bad_1s_classes) if args.mix_sup else None
    if sup_inst_pool is not None:
        n_mix_c = sum(1 for v in sup_inst_pool.values() if v)
        n_mix_i = sum(len(v) for v in sup_inst_pool.values())
        print(f"  [CTB_MIX] Extracted {n_mix_i} compact support instances across {n_mix_c}/{num_novel} classes", flush=True)
    fm_tau, fm_p = 0.85, np.full(num_novel + 1, 1.0 / (num_novel + 1), dtype=np.float64)
    u_order, u_ptr, u_ctr = rng.permutation(len(u_scenes)), 0, 0
    refresh_set = set(args.refresh_steps) if args.method in ("ocsb_v3", "mm_ocsb", "mm_nobridge", "ctb3d", "ocsb_soft", "nobridge_soft") else set()
    eval_history, refresh_audits = [], ([dict(step=0, **aud0)] if aud0 is not None else [])
    if args.joint_head:
        res0, gen0 = evaluate_generalized_full_res(teacher if teacher is not None else model, val_cache, base_names, novel_names, device)
        eval_history.append(dict(step=0, **res0, gen=gen0))
        print(
            f"  [INIT-EVAL step 0] mIoU-B={gen0['mIoU_B']:.2f}% mIoU-N={gen0['mIoU_N']:.2f}% "
            f"mIoU-A={gen0['mIoU_A']:.2f}% HM={gen0['HM']:.2f}% | marg_N={res0['mIoU']:.2f}%",
            flush=True,
        )
    t_tr = time.time()
    acc_tot = acc_sup = acc_u = acc_bg = acc_elr = acc_orth = 0.0
    acc_cnt = 0

    for step in range(1, args.steps + 1):
        if step in refresh_set:
            sp_bank, new_pb, aud_r = refresh_s3dis_bank(
                args, teacher, args.s3dis_root, args.cache_dir, d_base_rooms, eff_base_ids,
                sp_obj, novel_ids, u_scenes, u_map, device, vlm_pack=vlm_pack,
                clut_ctx=clut_ctx,
            )
            if new_pb is not None:
                sp_prob_bank = new_pb
            if args.cb_u_sample and sp_bank is not None:
                cls_scene_pools = _build_cls_pools(sp_bank)
            refresh_audits.append(dict(step=step, **aud_r))
            print(f"  [EMA_REFRESH step {step}] All={aud_r['all_prec']:.1f}/{aud_r['all_rec']:.1f} F1={aud_r['all_f1']:.1f} Bg={aud_r['bg_prec']:.1f}({aud_r['bg_pass']:.1f}%) ({aud_r['refresh_sec']:.1f}s)", flush=True)

        model.train()
        opt.zero_grad(set_to_none=True)
        ramp = min(1.0, float(step) / 100.0)
        eff_u = (0.0 if step <= 200 else 0.5 * min(1.0, (step - 200) / 100.0)) if is_online else (0.0 if args.method in ("s_only", "pifs", "pop_3d") else (1.0 if args.method == "oracle" else args.u_weight * ramp))
        if args.sup_weight_end >= 0.0:
            prog_s = float(step - 1) / float(max(1, args.steps - 1))
            eff_sup_w = args.sup_weight_end + 0.5 * (args.sup_weight - args.sup_weight_end) * (1.0 + np.cos(np.pi * prog_s))
        else:
            eff_sup_w = args.sup_weight
        tot_v = sup_v = u_v = bg_v = elr_v = orth_v = 0.0

        for _ in range(args.grad_accum):
            sc_s = sup_scenes[int(rng.integers(0, len(sup_scenes)))]
            cs_v, cols_v, nors_v, lbls_v = base_voxelize_and_crop(sc_s["coord"], sc_s["color"], sc_s["normal"], sc_s["lbl"], grid_size=args.grid_size, point_max=65536, rng=rng, center_on_fg=True)
            aug_s = apply_strong_3d_aug(cs_v, cols_v, nors_v, grid_size=args.grid_size, rng=rng)
            y_s = torch.from_numpy(lbls_v[aug_s["keep_idx"]]).long().to(device)
            b_s = to_batch(aug_s, device)
            lg_s_j, _ = model.forward_joint(b_s)
            lg_s = model.marginalize_to_novel(lg_s_j)
            loss_s = eff_sup_w * (weighted_balanced_ce(lg_s, y_s, torch.ones_like(y_s, dtype=torch.float32), num_novel, cls_weights=sup_cls_w) + (0.5 * lovasz_fn(lg_s, y_s) if (y_s > 0).any() else 0.0))
            if args.method == "pifs" and ref_teacher is not None and (y_s == 0).any():
                with torch.no_grad():
                    ref_j, _ = ref_teacher.forward_joint(b_s)
                    p_ref_b = F.softmax(ref_j[y_s == 0, :num_base_head], dim=-1)
                loss_s = loss_s + 1.0 * F.kl_div(F.log_softmax(lg_s_j[y_s == 0, :num_base_head], dim=-1), p_ref_b, reduction="batchmean")
            (loss_s / float(args.grad_accum)).backward()
            sv = float(loss_s.item()) / float(args.grad_accum)
            sup_v += sv; tot_v += sv
            del lg_s_j, lg_s, loss_s

            if eff_u > 0.0:
                if cls_scene_pools is not None and (u_ctr % 2 == 1):
                    pl = cls_scene_pools[int(rng.integers(0, num_novel))]
                    sc_u = pl[int(rng.integers(0, len(pl)))]
                else:
                    if u_ptr >= len(u_order):
                        u_order, u_ptr = rng.permutation(len(u_scenes)), 0
                    sc_u = u_scenes[int(u_order[u_ptr])]; u_ptr += 1
                u_ctr += 1
                c_u, col_u, nrm_u, raw_seg_u, _ = load_s3dis_raw(args.s3dis_root, sc_u)
                if args.method == "oracle":
                    use_or_al = (args.vlm_align > 0.0 and model.vlm_proj is not None and vlm_pack is not None)
                    if use_or_al:
                        sp_full_o = np.load(os.path.join(args.cache_dir, f"{sc_to_fname(sc_u)}.npz"))["sp_ids"].astype(np.int32)
                        cu_v, colu_v, noru_v, lblu_v, _, spu_v = voxelize_crop_with_weights(c_u, col_u, nrm_u, map_raw_to_novel_labels(raw_seg_u, novel_ids), grid_size=args.grid_size, point_max=65536, rng=rng, center_on_fg=False, extra_ids=sp_full_o)
                    else:
                        cu_v, colu_v, noru_v, lblu_v = base_voxelize_and_crop(c_u, col_u, nrm_u, map_raw_to_novel_labels(raw_seg_u, novel_ids), grid_size=args.grid_size, point_max=65536, rng=rng, center_on_fg=False)
                        spu_v = None
                    aug_st = apply_strong_3d_aug(cu_v, colu_v, noru_v, grid_size=args.grid_size, rng=rng)
                    kidx = aug_st["keep_idx"]
                    y_u = torch.from_numpy(lblu_v[kidx]).long().to(device)
                    lg_u_j, _, z_sem_u = model.forward_joint_with_sem(to_batch(aug_st, device))
                    lg_u = model.marginalize_to_novel(lg_u_j)
                    loss_u = eff_u * (weighted_balanced_ce(lg_u, y_u, torch.ones_like(y_u, dtype=torch.float32), num_novel) + (0.5 * lovasz_fn(lg_u, y_u) if (y_u > 0).any() else 0.0))
                    if use_or_al and z_sem_u is not None and spu_v is not None:
                        zvl_sc = vlm_pack["sp_vlm"][sc_u]
                        sp_t = torch.from_numpy(spu_v[kidx]).long()
                        m_in = (sp_t >= 0) & (sp_t < zvl_sc.shape[0])
                        if m_in.any():
                            zvl_k = zvl_sc[sp_t[m_in]].float().to(device)
                            m_nz = zvl_k.norm(dim=-1) > 0.1
                            if m_nz.any():
                                zv_t = F.normalize(F.normalize(zvl_k[m_nz], dim=-1) - mu_vlm_dev, dim=-1) if mu_vlm_dev is not None else F.normalize(zvl_k[m_nz], dim=-1)
                                loss_u = loss_u + (args.vlm_align * ramp) * centered_semantic_align_loss(z_sem_u[m_in.to(device)][m_nz], zv_t)
                    (loss_u / float(args.grad_accum)).backward()
                    uv = float(loss_u.item()) / float(args.grad_accum); u_v += uv; tot_v += uv; del lg_u_j, lg_u, loss_u
                elif is_online:
                    cu_v, colu_v, noru_v, _ = base_voxelize_and_crop(c_u, col_u, nrm_u, np.zeros(c_u.shape[0], dtype=np.int32), grid_size=args.grid_size, point_max=65536, rng=rng, center_on_fg=False)
                    aug_w = apply_weak_3d_aug(cu_v, colu_v, noru_v, grid_size=args.grid_size, rng=rng)
                    aug_st = apply_strong_3d_aug(cu_v, colu_v, noru_v, grid_size=args.grid_size, rng=rng)
                    with torch.no_grad():
                        probs_w = F.softmax(teacher(to_batch(aug_w, device)), dim=-1)
                        conf_w, pred_w = probs_w.max(dim=-1)
                        if args.method == "fixmatch_3d":
                            mask_w = conf_w >= torch.where(pred_w == 0, torch.full_like(conf_w, 0.90), torch.full_like(conf_w, 0.85))
                        else:
                            fm_tau = 0.99 * fm_tau + 0.01 * float(conf_w.mean().item())
                            fm_p = 0.99 * fm_p + 0.01 * probs_w.mean(dim=0).cpu().numpy()
                            th_c = torch.from_numpy(np.clip(fm_tau * (fm_p / max(float(fm_p.max()), 1e-6)), 0.55, 0.95).astype(np.float32)).to(device)
                            th_c[0] = max(float(th_c[0].item()), 0.85)
                            mask_w = conf_w >= th_c[pred_w]
                    kidx = torch.from_numpy(aug_st["keep_idx"]).long().to(device)
                    y_u = torch.where(mask_w[kidx], pred_w[kidx], torch.full_like(pred_w[kidx], -1))
                    w_u = torch.where(mask_w[kidx], conf_w[kidx], torch.zeros_like(conf_w[kidx]))
                    if (y_u >= 0).any():
                        loss_u = eff_u * weighted_pointwise_ce(model(to_batch(aug_st, device)), y_u, w_u)
                        (loss_u / float(args.grad_accum)).backward()
                        uv = float(loss_u.item()) / float(args.grad_accum); u_v += uv; tot_v += uv
                elif args.method == "ocsb_v3" or is_mm:
                    npz = np.load(os.path.join(args.cache_dir, f"{sc_to_fname(sc_u)}.npz"))
                    sp_full = npz["sp_ids"].astype(np.int32)
                    p_sp_sc, w_sp_sc, _ = sp_bank[sc_u]
                    need_sp = (sp_prob_bank is not None) or (args.vlm_align > 0.0 and vlm_pack is not None)
                    if need_sp:
                        cu_v, colu_v, noru_v, lblu_v, wu_v, spu_v = voxelize_crop_with_weights(
                            c_u, col_u, nrm_u, p_sp_sc.astype(np.int32)[sp_full], w_sp_sc[sp_full].astype(np.float32),
                            grid_size=args.grid_size, point_max=65536, rng=rng, center_on_fg=False, extra_ids=sp_full,
                        )
                    else:
                        cu_v, colu_v, noru_v, lblu_v, wu_v = voxelize_crop_with_weights(
                            c_u, col_u, nrm_u, p_sp_sc.astype(np.int32)[sp_full], w_sp_sc[sp_full].astype(np.float32),
                            grid_size=args.grid_size, point_max=65536, rng=rng, center_on_fg=False,
                        )
                        spu_v = None
                    if sup_inst_pool is not None and rng.random() < 0.5:
                        cu_v, colu_v, noru_v, lblu_v, wu_v, spu_v = mix_support_instances_into_crop(
                            cu_v, colu_v, noru_v, lblu_v, wu_v, spu_v, sup_inst_pool, rng, n_paste=2,
                        )
                    aug_st = apply_strong_3d_aug(cu_v, colu_v, noru_v, grid_size=args.grid_size, rng=rng)
                    aug_w = apply_weak_3d_aug(cu_v, colu_v, noru_v, grid_size=args.grid_size, rng=rng) if (args.elr_weight > 0.0 or args.ema_distill > 0.0) else None
                    kidx = aug_st["keep_idx"]
                    y_u = torch.from_numpy(lblu_v[kidx]).long().to(device)
                    w_u = torch.from_numpy(wu_v[kidx]).float().to(device)
                    spu_k = spu_v[kidx] if spu_v is not None else None
                    m_valid = (y_u >= 0) & (w_u > 0)
                    if m_valid.any():
                        lg_u_joint, feat_u, z_sem_u = model.forward_joint_with_sem(to_batch(aug_st, device))
                        lg_u = model.marginalize_to_novel(lg_u_joint)
                        if sp_prob_bank is not None and spu_k is not None:
                            P_sc = sp_prob_bank[sc_u]
                            sp_t = torch.from_numpy(spu_k).long()
                            m_sp = (sp_t >= 0) & (sp_t < P_sc.shape[0]) & (w_u.cpu() > 0)
                            m_mix = (sp_t <= -2) & (w_u.cpu() > 0)
                            m_use = m_sp | m_mix
                            if m_use.any():
                                m_use_dev = m_use.to(device)
                                q_full = torch.zeros((sp_t.shape[0], num_base_head + num_novel), dtype=torch.float32)
                                if m_sp.any():
                                    q_full[m_sp] = torch.from_numpy(P_sc[sp_t[m_sp].numpy()].astype(np.float32))
                                if m_mix.any():
                                    cls_mix = (-sp_t[m_mix] - 2).clamp(0, num_novel - 1)
                                    q_full[m_mix, num_base_head + cls_mix] = 1.0
                                q_u = q_full[m_use].to(device)
                                if args.ema_distill > 0.0 and step > 250 and aug_w is not None and teacher is not None:
                                    gamma_e = args.ema_distill * min(1.0, float(step - 250) / 500.0)
                                    teacher.eval()
                                    with torch.no_grad():
                                        lg_tw, _ = teacher.forward_joint(to_batch(aug_w, device))
                                        p_ema_j = F.softmax(lg_tw, dim=-1)[torch.from_numpy(kidx).long().to(device)]
                                    q_u = (1.0 - gamma_e) * q_u + gamma_e * p_ema_j[m_use_dev]
                                    del lg_tw, p_ema_j
                                u_loss = soft_balanced_joint_distill_loss(
                                    lg_u_joint[m_use_dev], q_u, num_base_head, num_novel,
                                    blind_novel_mask=blind_novel_mask,
                                )
                                if args.u_lovasz_w > 0.0:
                                    p_mq = torch.cat([q_u[:, :num_base_head].sum(dim=-1, keepdim=True), q_u[:, num_base_head:]], dim=-1)
                                    top2_q = torch.topk(p_mq, k=2, dim=-1)
                                    margin_q = top2_q.values[:, 0] - top2_q.values[:, 1]
                                    pred_q = top2_q.indices[:, 0]
                                    y_lov = torch.full((lg_u.shape[0],), -1, dtype=torch.long, device=device)
                                    y_lov[m_use_dev] = torch.where(margin_q >= 0.05, pred_q, torch.full_like(pred_q, -1))
                                    if (y_lov > 0).any():
                                        lg_lov = lg_u
                                        if blind_novel_mask is not None and blind_novel_mask.any():
                                            lg_lov = lg_u.clone()
                                            lg_lov[:, 1:][:, blind_novel_mask] = -1e4
                                        u_loss = u_loss + args.u_lovasz_w * lovasz_fn(lg_lov, y_lov)
                            else:
                                u_loss = lg_u.sum() * 0.0
                        else:
                            if args.u_balanced_ce:
                                u_loss = fg_class_balanced_weighted_ce(lg_u, y_u, w_u, num_novel)
                            else:
                                u_loss = fg_bg_decoupled_weighted_ce(lg_u, y_u, w_u)
                            if args.u_lovasz_w > 0.0 and ((y_u > 0) & (w_u > 0)).any():
                                u_loss = u_loss + args.u_lovasz_w * lovasz_fn(lg_u, torch.where(m_valid, y_u, torch.full_like(y_u, -1)))
                        loss_u = eff_u * u_loss
                        uv = float(loss_u.item()) / float(args.grad_accum); u_v += uv; tot_v += uv

                        if args.vlm_align > 0.0 and z_sem_u is not None and spu_k is not None:
                            zvl_sc = vlm_pack["sp_vlm"][sc_u]
                            sp_t = torch.from_numpy(spu_k).long()
                            m_in = (sp_t >= 0) & (sp_t < zvl_sc.shape[0])
                            if m_in.any():
                                zvl_k = zvl_sc[sp_t[m_in]].float().to(device)
                                m_nz = zvl_k.norm(dim=-1) > 0.1
                                if m_nz.any():
                                    z3_p = z_sem_u[m_in.to(device)][m_nz]
                                    zv_raw = F.normalize(zvl_k[m_nz], dim=-1)
                                    zv_t = F.normalize(zv_raw - mu_vlm_dev, dim=-1) if mu_vlm_dev is not None else zv_raw
                                    loss_al = (args.vlm_align * ramp) * centered_semantic_align_loss(z3_p, zv_t, model.sem_text)
                                    av = float(loss_al.item()) / float(args.grad_accum); elr_v += av; tot_v += av
                                    loss_u = loss_u + loss_al

                        if args.elr_weight > 0.0 and step > 100 and aug_w is not None:
                            teacher.eval()
                            with torch.no_grad():
                                t_ema = F.softmax(teacher(to_batch(aug_w, device)), dim=-1)[torch.from_numpy(kidx).long().to(device)].detach()
                            risk_w = (1.0 - w_u[m_valid].clamp(0.0, 1.0)) if args.risk_elr else None
                            loss_elr = (args.elr_weight * eff_u) * early_learning_reg_loss(lg_u[m_valid], t_ema[m_valid], weight=risk_w)
                            ev = float(loss_elr.item()) / float(args.grad_accum); elr_v += ev; tot_v += ev
                            loss_u = loss_u + loss_elr
                        (loss_u / float(args.grad_accum)).backward()
                        del lg_u_joint, feat_u, lg_u, loss_u
                else:
                    inv = np.load(os.path.join(args.cache_dir, f"{sc_to_fname(sc_u)}.npz"))["inverse_idx"]
                    cu_v, colu_v, noru_v, lblu_v, wu_v = voxelize_crop_with_weights(c_u, col_u, nrm_u, bank_npz[f"{sc_u}__p"].astype(np.int32)[inv], (bank_npz[f"{sc_u}__w"].astype(np.float32) / 255.0)[inv], grid_size=args.grid_size, point_max=65536, rng=rng, center_on_fg=False)
                    aug_st = apply_strong_3d_aug(cu_v, colu_v, noru_v, grid_size=args.grid_size, rng=rng)
                    kidx = aug_st["keep_idx"]
                    y_u, w_u = torch.from_numpy(lblu_v[kidx]).long().to(device), torch.from_numpy(wu_v[kidx]).float().to(device)
                    if ((y_u >= 0) & (w_u > 0)).any():
                        loss_u = eff_u * weighted_pointwise_ce(model(to_batch(aug_st, device)), y_u, w_u)
                        (loss_u / float(args.grad_accum)).backward()
                        uv = float(loss_u.item()) / float(args.grad_accum); u_v += uv; tot_v += uv

        if (args.method == "ocsb_v3" or is_mm or args.joint_head) and args.base_replay > 0.0 and d_base_rooms:
            sc_b = d_base_rooms[int(rng.integers(0, len(d_base_rooms)))]
            cb, colb, nrmb, raw_b, _ = load_s3dis_raw(args.s3dis_root, sc_b)
            yb = np.full(raw_b.shape[0], -1, dtype=np.int32)
            for orig_id, b_idx in base_id_lut.items():
                yb[raw_b == orig_id] = b_idx
            use_b_al = (args.vlm_align > 0.0 and model.vlm_proj is not None and vlm_pack is not None and sc_b in vlm_pack["sp_vlm"])
            if use_b_al:
                sp_b_full = np.load(os.path.join(args.cache_dir, f"{sc_to_fname(sc_b)}.npz"))["sp_ids"].astype(np.int32)
                cb_v, colb_v, norb_v, yb_v, _, spb_v = voxelize_crop_with_weights(cb, colb, nrmb, yb, grid_size=args.grid_size, point_max=65536, rng=rng, center_on_fg=False, extra_ids=sp_b_full)
            else:
                cb_v, colb_v, norb_v, yb_v = base_voxelize_and_crop(cb, colb, nrmb, yb, grid_size=args.grid_size, point_max=65536, rng=rng, center_on_fg=False)
                spb_v = None
            aug_b = apply_strong_3d_aug(cb_v, colb_v, norb_v, grid_size=args.grid_size, rng=rng)
            kidx_b = aug_b["keep_idx"]
            yb_t = torch.from_numpy(yb_v[kidx_b]).long().to(device)
            mb = yb_t >= 0
            if mb.any():
                if args.joint_head:
                    b_b = to_batch(aug_b, device)
                    lg_b, z_b, z_sem_b = model.forward_joint_with_sem(b_b)
                    loss_rep = joint_base_supervision_loss(lg_b[mb], yb_t[mb], num_base_head, args.base_replay, focal=args.focal_base_replay, balanced_base=args.balanced_base)
                    if args.method == "pifs" and ref_teacher is not None:
                        with torch.no_grad():
                            ref_b, _ = ref_teacher.forward_joint(b_b)
                            p_rb = F.softmax(ref_b[mb, :num_base_head], dim=-1)
                        loss_rep = loss_rep + 1.0 * F.kl_div(F.log_softmax(lg_b[mb, :num_base_head], dim=-1), p_rb, reduction="batchmean")
                else:
                    z_b = model.extract_feat(to_batch(aug_b, device))
                    z_sem_b = None
                    loss_rep = base_bg_supervision_loss(model.head(z_b[mb]), base_aux_head(z_b[mb]), yb_t[mb], args.base_replay, focal=args.focal_base_replay)
                if use_b_al and spb_v is not None:
                    zvl_sc_b = vlm_pack["sp_vlm"][sc_b]
                    sp_bt = torch.from_numpy(spb_v[kidx_b]).long()
                    m_in_b = (sp_bt >= 0) & (sp_bt < zvl_sc_b.shape[0])
                    if m_in_b.any():
                        zvl_kb = zvl_sc_b[sp_bt[m_in_b]].float().to(device)
                        m_nzb = zvl_kb.norm(dim=-1) > 0.1
                        if m_nzb.any():
                            z3_pb = z_sem_b[m_in_b.to(device)][m_nzb] if z_sem_b is not None else F.normalize(model.vlm_proj(z_b[m_in_b.to(device)][m_nzb]), dim=-1)
                            zv_rb = F.normalize(zvl_kb[m_nzb], dim=-1)
                            zv_tb = F.normalize(zv_rb - mu_vlm_dev, dim=-1) if mu_vlm_dev is not None else zv_rb
                            loss_rep = loss_rep + (0.5 * args.vlm_align * ramp) * centered_semantic_align_loss(z3_pb, zv_tb, model.sem_text)
                loss_rep.backward()
                bv = float(loss_rep.item()); bg_v += bv; tot_v += bv
                del z_b, loss_rep

        if args.method == "pop_3d" and args.joint_head:
            w_all = F.normalize(model.head.weight, dim=-1)
            w_b, w_n = w_all[:num_base_head].detach(), w_all[num_base_head:]
            eye_n = torch.eye(num_novel, device=device, dtype=w_n.dtype)
            loss_pop = 0.5 * ((w_n @ w_b.T).pow(2).mean() + ((w_n @ w_n.T - eye_n).pow(2).sum() / float(max(num_novel, 1))))
            loss_pop.backward()
            ov = float(loss_pop.item()); orth_v += ov; tot_v += ov

        if (args.method == "ocsb_v3" or is_mm) and args.orth_head > 0.0 and num_novel > 1:
            w_slice = model.head.weight[num_base_head - 1:] if args.joint_head else model.head.weight
            loss_o = args.orth_head * head_orthogonality_loss(w_slice)
            loss_o.backward()
            ov = float(loss_o.item()); orth_v += ov; tot_v += ov

        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step(); sched.step()
        if teacher is not None:
            with torch.no_grad():
                burn = 200 if is_online else 100
                if step <= burn:
                    teacher.load_state_dict(model.state_dict())
                else:
                    for tp, sp in zip(teacher.parameters(), model.parameters()):
                        tp.mul_(args.ema_decay).add_(sp, alpha=1.0 - args.ema_decay)
                    for tb, sb in zip(teacher.buffers(), model.buffers()):
                        tb.copy_(sb)

        acc_tot += tot_v; acc_sup += sup_v; acc_u += u_v; acc_bg += bg_v; acc_elr += elr_v; acc_orth += orth_v; acc_cnt += 1
        if args.log_every > 0 and (step % args.log_every == 0 or step == args.steps):
            dt = time.time() - t_tr; sps = dt / float(step); eta = sps * (args.steps - step)
            vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            m_tot = acc_tot / acc_cnt; m_sup = acc_sup / acc_cnt; m_u = acc_u / acc_cnt
            m_bg = acc_bg / acc_cnt; m_elr = acc_elr / acc_cnt; m_orth = acc_orth / acc_cnt
            lr_now = opt.param_groups[0]["lr"]
            print(
                f"  [step {step:4d}/{args.steps}] loss={m_tot:.3f} (sup={m_sup:.2f} u={m_u:.2f} bg={m_bg:.2f} elr={m_elr:.2f} orth={m_orth:.3f}) "
                f"lr={lr_now:.2e} {sps:.2f}s/st ETA={eta/60:.1f}m vram={vram:.1f}G",
                flush=True,
            )
            metrics_logger.log(dict(
                step=step, elapsed_sec=round(time.time() - t0, 1), lr=lr_now,
                loss=round(m_tot, 4), loss_sup=round(m_sup, 4), loss_u=round(m_u, 4),
                loss_bg=round(m_bg, 4), loss_elr=round(m_elr, 4), loss_orth=round(m_orth, 4),
                vram_gb=round(vram, 2),
            ))
            acc_tot = acc_sup = acc_u = acc_bg = acc_elr = acc_orth = 0.0; acc_cnt = 0

        if args.eval_every > 0 and step % args.eval_every == 0 and step < args.steps:
            if args.joint_head:
                res_mid, gen_mid = evaluate_generalized_full_res(teacher if teacher is not None else model, val_cache, base_names, novel_names, device)
                eval_history.append(dict(step=step, **res_mid, gen=gen_mid))
                metrics_logger.log(dict(
                    step=step, elapsed_sec=round(time.time() - t0, 1),
                    val_mIoU=round(res_mid["mIoU"], 2), val_prec=round(res_mid["prec"], 2), val_rec=round(res_mid["rec"], 2),
                    val_miou_b=round(gen_mid["mIoU_B"], 2), val_miou_n=round(gen_mid["mIoU_N"], 2), val_miou_a=round(gen_mid["mIoU_A"], 2), val_hm=round(gen_mid["HM"], 2),
                ))
                print(
                    f"  [MID-EVAL step {step}] mIoU-B={gen_mid['mIoU_B']:.2f}% mIoU-N={gen_mid['mIoU_N']:.2f}% mIoU-A={gen_mid['mIoU_A']:.2f}% HM={gen_mid['HM']:.2f}% "
                    f"| marg={res_mid['mIoU']:.2f}% (P={res_mid['prec']:.1f}% R={res_mid['rec']:.1f}%)",
                    flush=True,
                )
            else:
                res_mid = evaluate_full_res(teacher if teacher is not None else model, val_cache, novel_names, device)
                eval_history.append(dict(step=step, **res_mid))
                metrics_logger.log(dict(step=step, elapsed_sec=round(time.time() - t0, 1), val_mIoU=round(res_mid["mIoU"], 2), val_prec=round(res_mid["prec"], 2), val_rec=round(res_mid["rec"], 2)))
                print(f"  [MID-EVAL step {step}] mIoU={res_mid['mIoU']:.2f}% P={res_mid['prec']:.1f}% R={res_mid['rec']:.1f}%", flush=True)

    gen_final = gen_stu = None
    if args.joint_head:
        res_final, gen_final = evaluate_generalized_full_res(teacher if teacher is not None else model, val_cache, base_names, novel_names, device)
        if teacher is not None:
            res_stu, gen_stu = evaluate_generalized_full_res(model, val_cache, base_names, novel_names, device)
        else:
            res_stu = None
        metrics_logger.log(dict(
            step=args.steps, elapsed_sec=round(time.time() - t0, 1),
            val_mIoU=round(res_final["mIoU"], 2), val_prec=round(res_final["prec"], 2), val_rec=round(res_final["rec"], 2),
            val_miou_b=round(gen_final["mIoU_B"], 2), val_miou_n=round(gen_final["mIoU_N"], 2), val_miou_a=round(gen_final["mIoU_A"], 2), val_hm=round(gen_final["HM"], 2),
        ))
    else:
        res_final = evaluate_full_res(teacher if teacher is not None else model, val_cache, novel_names, device)
        res_stu = evaluate_full_res(model, val_cache, novel_names, device) if teacher is not None else None
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    payload = dict(args=vars(args), result=res_final, student_result=res_stu, eval_history=eval_history, refresh_audits=refresh_audits)
    if gen_final is not None:
        payload["gen_result"] = gen_final
        payload["student_gen_result"] = gen_stu
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    if gen_final is not None:
        print(
            f"[S3DIS_FINAL] {args.method:14s} f{args.fold} k{args.shot} sp{args.split_id} | GEN B={gen_final['mIoU_B']:.2f}% N={gen_final['mIoU_N']:.2f}% A={gen_final['mIoU_A']:.2f}% HM={gen_final['HM']:.2f}% "
            f"| mIoU={res_final['mIoU']:.2f}% P={res_final['prec']:.1f}% R={res_final['rec']:.1f}% ({time.time()-t0:.1f}s)",
            flush=True,
        )
    else:
        print(f"[S3DIS_FINAL] {args.method:14s} f{args.fold} k{args.shot} sp{args.split_id} | mIoU={res_final['mIoU']:.2f}% P={res_final['prec']:.1f}% R={res_final['rec']:.1f}% ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
