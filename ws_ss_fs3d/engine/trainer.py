"""Streamlined Single-Stage End-to-End Full-Backbone PTv3 Trainer for WS-SS-FS3D.

Supports both Pure-3D (3D-OCSB) and Multimodal (--vlm-mode gfsvl / gfsvl_plus / mm_nobridge / mm_ocsb)
under a single clean ~400-line training loop with periodic in-memory EMA teacher refresh,
clean 40% D_base background supervision, ELR, and novel classifier head orthogonality.
"""

import os
import sys
import copy
import glob
import json
import time
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ws_ss_fs3d.core.paths import setup_sys_path, get_scannet_raw_root
from ws_ss_fs3d.core.exp_meta import get_git_sha, get_gpu_name, MetricsLogger

setup_sys_path()
from pointcept.datasets.transform import GridSample, CenterShift, NormalizeColor
from pointcept.models.losses.lovasz import LovaszLoss
from ws_ss_fs3d.core.ptv3_extractor import build_ptv3_model
from ws_ss_fs3d.core.eval import map_raw_to_novel_labels, resolve_class_names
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
    load_raw_scene,
    load_adapt_scene,
    to_batch,
    voxelize_crop_with_weights,
    prepare_support_scenes,
    preload_val_scenes,
    extract_compact_support_instances,
    mix_support_instances_into_crop,
    mix_novel_instances_into_dbase_crop,
)
from ws_ss_fs3d.engine.models import FullBackbonePTv3, init_head_from_support, init_dual_semantic_head, evaluate_full_res, evaluate_generalized_full_res
from ws_ss_fs3d.methods.prototypes import (
    project_voxels,
    pool_superpoints_eq1,
    compute_support_prototypes_eq2,
    build_support_negative_controls_eq8,
    build_clean_support_multiprotos,
)
from ws_ss_fs3d.methods.bridging import run_ocsb_bridging, run_ocsb_v2_bridging, build_trizone_prob_bank, build_sp_3d_context, export_sp_pseudo_labels, audit_pseudo_bank
from ws_ss_fs3d.methods.multimodal import run_mm_ocsb_bridging, run_gfsvl_plus, load_gfsvl_standard, run_centered_ocsb_soft
from ws_ss_fs3d.methods.ctb import load_dbase_vlm_superpoints, collect_support_sp_samples, run_ctb_bridging


def _load_scene_for_teacher(sc: str) -> tuple:
    cs1 = CenterShift(apply_z=True)
    gs = GridSample(
        grid_size=0.02, hash_type="fnv", mode="train",
        keys=("coord", "color", "normal"), return_grid_coord=True, return_inverse=True,
    )
    cs2 = CenterShift(apply_z=False)
    nc = NormalizeColor()
    coord, color, normal, raw_seg, raw_inst = load_raw_scene("train", sc)
    d = nc(cs2(gs(cs1(dict(coord=coord.copy(), color=color.copy(), normal=normal.copy())))))
    inv = d["inverse"].astype(np.int32)
    first_idx = np.zeros(d["coord"].shape[0], dtype=np.int32)
    first_idx[inv] = np.arange(inv.shape[0], dtype=np.int32)
    feat = np.concatenate([d["color"], d["normal"]], axis=1).astype(np.float32)
    return sc, d["coord"].astype(np.float32), d["grid_coord"].astype(np.int32), feat, first_idx, raw_seg, raw_inst


@torch.no_grad()
def refresh_pseudo_bank_from_teacher(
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
    args,
    vlm_pack: dict = None,
    ctb_ctx: dict = None,
) -> tuple:
    """Re-extracts 3D superpoint features from the adapted EMA teacher and refreshes pseudo-labels in memory."""
    t_ref = time.time()
    teacher.eval()
    D = teacher.feat_dim

    def extract_feat(coord, grid_coord, feat):
        return teacher.extract_feat(dict(
            coord=torch.from_numpy(coord).to(device),
            grid_coord=torch.from_numpy(grid_coord).to(device),
            feat=torch.from_numpy(feat).to(device),
            offset=torch.tensor([coord.shape[0]], dtype=torch.long, device=device),
        ))

    # 1. Adapted 10 base prototypes (+ pure-base superpoints for 3D-OCSB v2) strictly from 40% D_base
    base_sums = torch.zeros((len(base_ids), D), dtype=torch.float64, device=device)
    base_cnts = torch.zeros((len(base_ids),), dtype=torch.float64, device=device)
    bid_lut_r = {int(b): i for i, b in enumerate(base_ids)}
    z_db_l, c_db_l, g_db_l, y_db_l = [], [], [], []
    sp_geo_all = ctb_ctx.get("sp_geo_all") if ctb_ctx is not None else None
    use_geo_r = bool(args.ocsb_v2 and args.ocsb_alpha_geo > 0.0 and sp_geo_all is not None)
    use_ctx_r = bool(args.ocsb_v2 and args.ocsb_alpha_ctx > 0.0 and args.edge_dir and os.path.isdir(args.edge_dir))
    rng = np.random.default_rng(42)
    with ThreadPoolExecutor(max_workers=2) as ex:
        for sc_b, c, gc, ft, fidx, raw_seg, _ in ex.map(_load_scene_for_teacher, base_scans):
            z_vox = extract_feat(c, gc, ft)
            v_raw = raw_seg[fidx]
            for bi, bid in enumerate(base_ids):
                idx = np.nonzero(v_raw == bid)[0]
                if idx.size > 0:
                    if idx.size > 400:
                        idx = rng.choice(idx, 400, replace=False)
                    base_sums[bi] += z_vox[torch.from_numpy(idx).to(device)].double().sum(dim=0)
                    base_cnts[bi] += float(idx.size)
            if args.ocsb_v2:
                sp_ids_b = np.load(os.path.join(full_cache_fold, "train", f"{sc_b}.npz"))["sp_ids"]
                v_sp_b = sp_ids_b[fidx].astype(np.int64)
                n_sp_b = int(sp_ids_b.max()) + 1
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
                        zs_b_cpu = zs_b.cpu()
                        z_db_l.append(zs_b_cpu[keep_b])
                        y_db_l.append(torch.from_numpy(maj_b[keep_b].astype(np.int64)))
                        if use_ctx_r:
                            ep_b = os.path.join(args.edge_dir, f"{sc_b}.npz")
                            if os.path.isfile(ep_b):
                                edz_b = np.load(ep_b)
                                cs_b = build_sp_3d_context(zs_b_cpu, edz_b["edge_src"], edz_b["edge_dst"], edz_b["edge_contact"] if "edge_contact" in edz_b else None)
                            else:
                                cs_b = zs_b_cpu
                            c_db_l.append(cs_b[keep_b])
                        if use_geo_r:
                            g_db_l.append(sp_geo_all[sc_b][:n_sp_b][keep_b].float())
    P10 = F.normalize((base_sums / base_cnts.clamp_min(1.0).unsqueeze(1)).float(), dim=-1)

    # 2. Adapted Support S prototypes & clean negative controls N_c
    by_sc = {}
    for it in sp_obj["support"]:
        by_sc.setdefault(it["scene_id"], []).append(it)
    z_sup_l, y_sup_l, r_sup_l, vsp_sup_l, nsp_sup_l = [], [], [], [], []
    sup_fg_zr, sup_fg_cr, sup_fg_gr, sup_fg_yr = [], [], [], []
    cls_inst = {c: [] for c in range(1, num_novel + 1)}
    cls_inst_c = {c: [] for c in range(1, num_novel + 1)}
    cls_inst_g = {c: [] for c in range(1, num_novel + 1)}
    sup_sc_r_list = sorted(by_sc.keys())
    sup_sp_pack_r = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        for sc, c, gc, ft, fidx, raw_seg, raw_inst in ex.map(_load_scene_for_teacher, sup_sc_r_list):
            z_vox = extract_feat(c, gc, ft)
            sp_ids_full = np.load(os.path.join(full_cache_fold, "train", f"{sc}.npz"))["sp_ids"]
            v_sp = sp_ids_full[fidx].astype(np.int64)
            n_sp_s = int(sp_ids_full.max()) + 1
            v_raw, v_inst = raw_seg[fidx], raw_inst[fidx]
            v_gt = map_raw_to_novel_labels(raw_seg, novel_ids)[fidx]
            sup_lbl = np.full(z_vox.shape[0], -1, dtype=np.int32)
            sup_lbl[v_gt == 0] = 0
            zsp_s_cpu = csp_s_cpu = vsp_ok_s = g_s_cpu = None
            if use_ctx_r or use_geo_r:
                zsp_s, vsp_ok_s, _ = pool_superpoints_eq1(z_vox, torch.from_numpy(v_sp).to(device), n_sp_s)
                zsp_s_cpu = zsp_s.cpu()
                vsp_ok_s = vsp_ok_s.cpu().numpy()
                if use_ctx_r:
                    ep_s = os.path.join(args.edge_dir, f"{sc}.npz")
                    if os.path.isfile(ep_s):
                        edz_s = np.load(ep_s)
                        csp_s_cpu = build_sp_3d_context(zsp_s_cpu, edz_s["edge_src"], edz_s["edge_dst"], edz_s["edge_contact"] if "edge_contact" in edz_s else None)
                    else:
                        csp_s_cpu = zsp_s_cpu
                if use_geo_r:
                    g_s_cpu = sp_geo_all[sc][:n_sp_s].float()
            for s_it in by_sc[sc]:
                cid, iid, n_idx = s_it["orig_class_id"], s_it["instance_id"], s_it["novel_idx"]
                m = ((v_raw == cid) & (v_inst == iid)) if iid >= 0 else (v_raw == cid)
                sup_lbl[m] = n_idx
                if m.any():
                    idx_m = np.nonzero(m)[0]
                    cls_inst[n_idx].append(F.normalize(z_vox[torch.from_numpy(idx_m).to(device)].mean(dim=0), dim=-1))
                    if use_ctx_r:
                        cls_inst_c[n_idx].append(F.normalize(csp_s_cpu[v_sp[idx_m]].mean(dim=0), dim=-1))
                    if use_geo_r:
                        cls_inst_g[n_idx].append(g_s_cpu[v_sp[idx_m]].mean(dim=0))
                    if args.ocsb_v2:
                        sub_i = idx_m[np.linspace(0, idx_m.size - 1, min(512, idx_m.size)).astype(int)]
                        sup_fg_zr.append(z_vox[torch.from_numpy(sub_i).to(device)])
                        sup_fg_yr.append(torch.full((sub_i.size,), n_idx, dtype=torch.long, device=device))
                        if use_ctx_r:
                            sup_fg_cr.append(csp_s_cpu[v_sp[sub_i]])
                        if use_geo_r:
                            sup_fg_gr.append(g_s_cpu[v_sp[sub_i]])
            z_sup_l.append(z_vox)
            y_sup_l.append(torch.from_numpy(sup_lbl).to(device))
            r_sup_l.append(torch.from_numpy(v_raw.astype(np.int32)).to(device))
            vsp_sup_l.append(torch.from_numpy(v_sp).to(device))
            nsp_sup_l.append(n_sp_s)
            sup_sp_pack_r.append((sc, zsp_s_cpu, csp_s_cpu, g_s_cpu, vsp_ok_s, sup_lbl, v_sp))
    p_fg = compute_support_prototypes_eq2(z_sup_l, y_sup_l, num_novel + 1, device)[1:]
    neg_ctrl = build_support_negative_controls_eq8(z_sup_l, y_sup_l, r_sup_l, vsp_sup_l, nsp_sup_l, num_novel)
    sub_banks = [
        torch.stack(cls_inst[c], dim=0) if (k_shot > 1 and len(cls_inst[c]) > 1) else p_fg[c - 1].unsqueeze(0)
        for c in range(1, num_novel + 1)
    ]
    sb_ctx_r = sb_geo_r = neg_ctx_r = neg_geo_r = None
    if use_ctx_r or use_geo_r:
        sub_banks_gc = [torch.stack(cls_inst[c], dim=0) if cls_inst[c] else p_fg[c - 1].unsqueeze(0) for c in range(1, num_novel + 1)]
        if use_ctx_r:
            sb_ctx_r = [torch.stack(cls_inst_c[c], dim=0) if cls_inst_c[c] else torch.zeros_like(sub_banks_gc[c - 1].cpu()) for c in range(1, num_novel + 1)]
        if use_geo_r:
            sb_geo_r = [torch.stack(cls_inst_g[c], dim=0) if cls_inst_g[c] else torch.zeros((sub_banks_gc[c - 1].shape[0], 12)) for c in range(1, num_novel + 1)]
        neg_z_gc, neg_ctx_r, neg_geo_r = {}, ({} if use_ctx_r else None), ({} if use_geo_r else None)
        for c in range(1, num_novel + 1):
            zl_c, cl_c, gl_c = [], [], []
            for sc, zsp_sc, csp_sc, g_sc, vsp_ok, sl_np, vsp_np in sup_sp_pack_r:
                if any(s["novel_idx"] == c for s in by_sc[sc]):
                    bg_sps = np.unique(vsp_np[sl_np == 0])
                    bg_sps = bg_sps[vsp_ok[bg_sps]]
                    if bg_sps.size > 0:
                        zl_c.append(zsp_sc[bg_sps])
                        if use_ctx_r:
                            cl_c.append(csp_sc[bg_sps])
                        if use_geo_r:
                            gl_c.append(g_sc[bg_sps])
            neg_z_gc[c] = torch.cat(zl_c, dim=0).to(device) if zl_c else torch.zeros((0, D), device=device)
            if use_ctx_r:
                neg_ctx_r[c] = torch.cat(cl_c, dim=0) if cl_c else torch.zeros((0, D))
            if use_geo_r:
                neg_geo_r[c] = torch.cat(gl_c, dim=0) if gl_c else torch.zeros((0, 12))
        sub_banks = sub_banks_gc
        neg_ctrl = neg_z_gc

    # 3. Adapted Unlabeled U superpoint features
    z_u_l, c_u_l, g_u_l, v_u_l, gt_u_l, u_list, offsets = [], [], [], [], [], [], [0]
    with ThreadPoolExecutor(max_workers=2) as ex:
        for st_c in range(0, len(u_scans), 32):
            for sc, c, gc, ft, fidx, _, _ in ex.map(_load_scene_for_teacher, u_scans[st_c:st_c + 32]):
                it = u_map[sc]
                n_sp = int(it["n_sp"])
                z_vox = extract_feat(c, gc, ft)
                sp_ids_full = np.load(os.path.join(full_cache_fold, "train", f"{sc}.npz"))["sp_ids"]
                z_sp, val_sp, _ = pool_superpoints_eq1(z_vox, torch.from_numpy(sp_ids_full[fidx].astype(np.int64)).to(device), n_sp)
                z_sp_cpu = z_sp.cpu()
                z_u_l.append(z_sp_cpu)
                if use_ctx_r:
                    ep_u = os.path.join(args.edge_dir, f"{sc}.npz")
                    if os.path.isfile(ep_u):
                        edz_u = np.load(ep_u)
                        c_u_l.append(build_sp_3d_context(z_sp_cpu, edz_u["edge_src"], edz_u["edge_dst"], edz_u["edge_contact"] if "edge_contact" in edz_u else None))
                    else:
                        c_u_l.append(z_sp_cpu)
                if use_geo_r:
                    g_u_l.append(sp_geo_all[sc][:n_sp].float())
                v_u_l.append(val_sp.cpu())
                gt_u_l.append(it["sp_gt"])
                u_list.append(it)
                offsets.append(offsets[-1] + n_sp)

    z_u = torch.cat(z_u_l, dim=0).to(device)
    val_u = torch.cat(v_u_l, dim=0).to(device)
    sp_gt_all = np.concatenate(gt_u_l, axis=0)
    sp_vox = np.concatenate([np.bincount(it["v_sp"], minlength=int(it["n_sp"])) for it in u_list], axis=0)

    sp_prob_bank = None
    out = None
    if vlm_pack is not None and args.vlm_mode == "ctb3d":
        zvl_u = torch.cat([vlm_pack["sp_vlm"][sc].float() for sc in u_scans], dim=0).to(device)
        sup_sc_ord = sorted(by_sc.keys())
        X3_sup, Xvl_sup, y_sup, X3_neg, Xvl_neg = collect_support_sp_samples(
            sup_sc_ord, z_sup_l, y_sup_l, vsp_sup_l, nsp_sup_l,
            vlm_pack["sp_vlm"], len(base_ids), num_novel, device,
        )
        P_joint, p_sp, w_sp, role_sp = run_ctb_bridging(
            z_u, zvl_u, val_u, offsets, p_fg, sub_banks, P10,
            vlm_pack["sup_glob_vl"][(fold, k_shot)].to(device),
            [t.to(device) for t in vlm_pack["sup_inst_vl"][(fold, k_shot)]],
            vlm_pack["P_vl_base"][fold].to(device),
            vlm_pack["T20"][base_ids].to(device),
            vlm_pack["T20"][novel_ids].to(device),
            X3_sup, Xvl_sup, y_sup, X3_neg, Xvl_neg,
            ctb_ctx["zvl_db"].to(device), ctb_ctx["y_db"].to(device),
            alpha_txt=args.vlm_alpha_txt, temp_init=args.ctb_temp,
            use_mlp=(not args.ctb_no_mlp), use_diff=(not args.ctb_no_diff),
            shot=k_shot,
        )
        if args.joint_head and not args.ctb_hard_labels:
            sp_prob_bank = {sc: P_joint[offsets[i]:offsets[i + 1]].copy() for i, sc in enumerate(u_scans)}
        del zvl_u, X3_sup, Xvl_sup, y_sup, X3_neg, Xvl_neg, P_joint
    elif vlm_pack is not None and args.vlm_mode in ("ocsb_soft", "nobridge_soft"):
        zvl_u = torch.cat([vlm_pack["sp_vlm"][sc].float() for sc in u_scans], dim=0).to(device)
        sup_sc_ord = sorted(by_sc.keys())
        X3_sup, Xvl_sup, y_sup, X3_neg, Xvl_neg = collect_support_sp_samples(
            sup_sc_ord, z_sup_l, y_sup_l, vsp_sup_l, nsp_sup_l,
            vlm_pack["sp_vlm"], len(base_ids), num_novel, device,
        )
        p_fg_ref, sb_ref = p_fg, list(sub_banks)
        if ctb_ctx is not None and ctb_ctx.get("prev_prob_bank") is not None:
            P_prev = torch.from_numpy(
                np.concatenate([ctb_ctx["prev_prob_bank"][sc] for sc in u_scans], axis=0).astype(np.float32)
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
            z_u, zvl_u, val_u, p_fg_ref, sb_ref, P10,
            vlm_pack["sup_glob_vl"][(fold, k_shot)].to(device),
            [t.to(device) for t in vlm_pack["sup_inst_vl"][(fold, k_shot)]],
            vlm_pack["P_vl_base"][fold].to(device),
            vlm_pack["T20"][base_ids].to(device),
            vlm_pack["T20"][novel_ids].to(device),
            X3_neg, Xvl_neg,
            alpha_txt=args.vlm_alpha_txt, shot=k_shot,
            no_bridge=(args.vlm_mode == "nobridge_soft"),
            X3_sup=X3_sup, Xvl_sup=Xvl_sup, y_sup=y_sup,
            prob_affine=True, sharpen_gamma=args.ocsb_gamma,
            sharpen_fg_only=(not args.ocsb_sharpen_all),
            target_gap_3d=(ctb_ctx.get("gap_3d_0") if ctb_ctx is not None else None),
        )
        if args.joint_head and not args.ctb_hard_labels:
            sp_prob_bank = {sc: P_joint[offsets[i]:offsets[i + 1]].copy() for i, sc in enumerate(u_scans)}
            if ctb_ctx is not None:
                ctb_ctx["prev_prob_bank"] = sp_prob_bank
        del zvl_u, X3_sup, Xvl_sup, y_sup, X3_neg, Xvl_neg, P_joint
    elif vlm_pack is not None and args.vlm_mode in ("mm_ocsb", "mm_nobridge"):
        zvl_u = torch.cat([vlm_pack["sp_vlm"][sc].float() for sc in u_scans], dim=0).to(device)
        p_sp, w_sp, role_sp, out = run_mm_ocsb_bridging(
            z_u, zvl_u, val_u, p_fg, sub_banks, P10,
            vlm_pack["sup_glob_vl"][(fold, k_shot)].to(device),
            [t.to(device) for t in vlm_pack["sup_inst_vl"][(fold, k_shot)]],
            vlm_pack["P_vl_base"][fold].to(device),
            vlm_pack["T20"][base_ids].to(device),
            vlm_pack["T20"][novel_ids].to(device),
            neg_ctrl,
            {c: v.float().to(device) for c, v in vlm_pack["sup_neg_vl"][(fold, k_shot)].items()},
            sp_vox,
            alpha_txt=args.vlm_alpha_txt, bg_ratio=args.bg_ratio_refresh,
            fg_damp=(not args.no_fg_damp), no_bridge=(args.vlm_mode == "mm_nobridge"),
        )
        del zvl_u
    elif args.ocsb_v2 and z_db_l and sup_fg_zr:
        edges_r = ctb_ctx.get("edges_per_scene") if ctb_ctx is not None else None
        p_sp, w_sp, role_sp, out = run_ocsb_v2_bridging(
            z_u, val_u, torch.cat(z_db_l, dim=0), torch.cat(y_db_l, dim=0),
            torch.cat(sup_fg_zr, dim=0), torch.cat(sup_fg_yr, dim=0),
            sub_banks, neg_ctrl, len(base_ids), num_novel, sp_vox,
            edges_per_scene=edges_r, offs=offsets, n_em_rounds=(0 if args.no_bridge else 2),
            fg_damp=(not args.no_fg_damp), seed=42 + fold * 10 + k_shot,
            g_u=(torch.cat(g_u_l, dim=0) if use_geo_r and g_u_l else None),
            g_db=(torch.cat(g_db_l, dim=0) if use_geo_r and g_db_l else None),
            g_sfg=(torch.cat(sup_fg_gr, dim=0) if use_geo_r and sup_fg_gr else None),
            sb_geo=sb_geo_r, neg_geo=neg_geo_r, alpha_geo=args.ocsb_alpha_geo,
            c_u=(torch.cat(c_u_l, dim=0) if use_ctx_r and c_u_l else None),
            c_db=(torch.cat(c_db_l, dim=0) if use_ctx_r and c_db_l else None),
            c_sfg=(torch.cat(sup_fg_cr, dim=0) if use_ctx_r and sup_fg_cr else None),
            sb_ctx=sb_ctx_r, neg_ctx=neg_ctx_r, alpha_ctx=args.ocsb_alpha_ctx,
            bias_l2=args.ocsb_bias_l2, full_comp_csr=args.ocsb_full_csr, w_pow=args.ocsb_w_pow, cf_gate=args.ocsb_cf_gate,
        )
        if ctb_ctx is not None and "cf_rel" in out:
            ctb_ctx["cf_rel"] = out["cf_rel"]
        if args.ocsb_trizone:
            Q_cur = out["Q_joint"].cpu()
            if ctb_ctx is not None and "Q_joint_0" in ctb_ctx and ctb_ctx["Q_joint_0"].shape == Q_cur.shape:
                Q_stab = 0.5 * ctb_ctx["Q_joint_0"] + 0.5 * Q_cur
                rho_ref, bh_ref = ctb_ctx["rho_u_0"], ctb_ctx["base_hi_0"]
            else:
                Q_stab = Q_cur
                rho_ref, bh_ref = out["rho_u"].cpu(), float(out["base_hi"])
            p_sp, w_sp, role_sp, sp_prob_bank = build_trizone_prob_bank(
                Q_stab, rho_ref, bh_ref, val_u, len(base_ids), num_novel, u_scans, offsets,
                c0_hat=out["c0_hat"], z2_conf=args.trizone_z2_conf,
            )
        elif args.temporal_refresh and ctb_ctx is not None and "P_bar_0" in ctb_ctx:
            P_cur = out["P_bar"].detach().float().cpu()
            if ctb_ctx["P_bar_0"].shape == P_cur.shape:
                P_stab = 0.5 * ctb_ctx["P_bar_0"] + 0.5 * P_cur
                cb_np = P_stab.argmax(dim=1).numpy()
                c0_np = out["c0_hat"].detach().cpu().numpy()
                pb_np = P_stab.numpy()
                val_np = val_u.detach().cpu().numpy().astype(bool)
                p_sp = np.full(cb_np.shape[0], -1, dtype=np.int8)
                w_sp = np.zeros(cb_np.shape[0], dtype=np.float32)
                role_sp = np.full(cb_np.shape[0], -1, dtype=np.int8)
                keep_fg = val_np & (cb_np > 0)
                if keep_fg.any():
                    p_sp[keep_fg] = cb_np[keep_fg].astype(np.int8)
                    pw_st = np.clip(pb_np[keep_fg, cb_np[keep_fg]], 0.0, 1.0)
                    w_sp[keep_fg] = (np.power(pw_st, float(args.ocsb_w_pow)) if args.ocsb_w_pow != 1.0 else pw_st).astype(np.float32)
                    role_sp[keep_fg] = np.where(c0_np[keep_fg] == cb_np[keep_fg], np.int8(1), np.int8(2))
                    if args.ocsb_cf_gate and "cf_rel" in out:
                        for c_r in range(1, num_novel + 1):
                            w_sp[p_sp == c_r] *= float(np.clip(0.4 + 0.8 * out["cf_rel"][c_r - 1], 0.4, 1.0))
                if not args.no_fg_damp:
                    cls_vols = [int(sp_vox[p_sp == c].sum()) for c in range(1, num_novel + 1)]
                    pos_vols = [v for v in cls_vols if v > 0]
                    med_v = float(np.median(pos_vols)) if pos_vols else 0.0
                    if med_v > 0:
                        for c, v in enumerate(cls_vols, start=1):
                            if v > med_v:
                                w_sp[p_sp == c] *= float(np.sqrt(med_v / float(v)))
    else:
        out = run_ocsb_bridging(z_u, val_u, p_fg, sub_banks, P10, neg_ctrl, no_bridge=args.no_bridge)
        p_sp, w_sp, role_sp = export_sp_pseudo_labels(
            out, val_u, num_novel, sp_vox,
            beta_omit=args.beta_omit, bg_ratio=args.bg_ratio_refresh,
            abs_prob_weight=args.abs_prob_weight, fg_damp=(not args.no_fg_damp),
            no_bridge=args.no_bridge,
        )

    aud = audit_pseudo_bank(out, p_sp, sp_gt_all, u_list, offsets, num_novel)
    aud["refresh_sec"] = round(time.time() - t_ref, 1)
    sp_bank = {sc: (p_sp[offsets[i]:offsets[i + 1]].copy(), w_sp[offsets[i]:offsets[i + 1]].copy(), role_sp[offsets[i]:offsets[i + 1]].copy()) for i, sc in enumerate(u_scans)}
    del z_u, val_u, out
    torch.cuda.empty_cache()
    return sp_bank, sp_prob_bank, aud


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Unified Single-Stage Full-Backbone PTv3 Trainer (Pure-3D & Multimodal)")
    ap.add_argument("--fold", type=int, required=True, choices=[0, 1])
    ap.add_argument("--shot", type=int, required=True, choices=[1, 5])
    ap.add_argument("--split-id", type=int, default=0)
    ap.add_argument("--layer", default="dec0_dec2", choices=["dec0", "dec2", "dec0_dec2"])
    ap.add_argument("--split-json", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--full-cache-dir", required=True)
    ap.add_argument("--prep-cache", required=True)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr-enc", type=float, default=1e-4)
    ap.add_argument("--lr-dec", type=float, default=3e-4)
    ap.add_argument("--lr-head", type=float, default=3e-3)
    ap.add_argument("--u-weight", type=float, default=0.25)
    ap.add_argument("--u-weight-after-refresh", type=float, default=-1.0, help="If >=0, switches u_weight to this value after the first EMA teacher refresh.")
    ap.add_argument("--lovasz-w", type=float, default=0.5)
    ap.add_argument("--u-balanced-ce", action="store_true")
    ap.add_argument("--u-lovasz-w", type=float, default=0.0)
    ap.add_argument("--decoupled-u-ce", action="store_true")
    ap.add_argument("--beta-omit", type=float, default=0.5)
    ap.add_argument("--abs-prob-weight", action="store_true")
    ap.add_argument("--no-fg-damp", action="store_true")
    ap.add_argument("--no-bridge", action="store_true", help="Leave-one-out ablation: disable OASB+CSR bridging and use direct initial (B+N) prototype predictions.")
    ap.add_argument("--ocsb-v2", action="store_true", help="Enable Pure-3D 3D-OCSB v2 (Within-Class Base-Debiased Metric + Counterfactual Bridge EM + 1-Way 3D Edges).")
    ap.add_argument("--sp-geo-pt", default="", help="Pre-extracted class-agnostic 12d pure-3D superpoint geometry cache .pt for Context-Geo-OCSB.")
    ap.add_argument("--ocsb-alpha-geo", type=float, default=0.0, help="Fusion weight for 12d pure-3D physical superpoint geometry inside 3D-OCSB.")
    ap.add_argument("--ocsb-alpha-ctx", type=float, default=0.0, help="Fusion weight for 1-hop 3D physical neighborhood context inside 3D-OCSB.")
    ap.add_argument("--ocsb-bias-l2", type=float, default=0.0, help="L2 regularization on discriminator bias inside 3D-OCSB to prevent rare 1-shot bias inflation.")
    ap.add_argument("--ocsb-full-csr", action="store_true", help="Include other N-1 novel Support classes alongside D_base & neg_sup in CSR counterfactual risk.")
    ap.add_argument("--ocsb-w-pow", type=float, default=1.0, help="Confidence sharpening exponent on P_bar for OCSB export weights (w = P_bar ** w_pow).")
    ap.add_argument("--ocsb-proto-init", action="store_true", help="Initialize novel classifier prototypes by bridging Support with Step-0 verified OCSB U bridges.")
    ap.add_argument("--ocsb-sp-consist", type=float, default=0.0, help="3D superpoint-internal feature coherence weight on verified OCSB foreground bridges in U.")
    ap.add_argument("--ocsb-cf-gate", action="store_true", help="Modulate bridge export weight, proto-init blend, and cb-u-sample probability by unsupervised per-class counterfactual clean ratio P(cf_risk < 0 | c).")
    ap.add_argument("--ocsb-trizone", action="store_true", help="Enable Omission-Aware Tri-Zone (B+N) soft-posterior distillation + Temporal Posterior Stabilization on U.")
    ap.add_argument("--temporal-refresh", action="store_true", help="Stabilize Step-350 OCSB v2 refresh via 0.5*P_bar_0 + 0.5*P_bar_350 (novel-only export).")
    ap.add_argument("--dbase-mix-sup", action="store_true", help="Paste clean height-aligned Support S novel instances into 40% D_base crops for omission-free (B+N) supervision.")
    ap.add_argument("--dbase-mix-prob", type=float, default=0.75, help="Probability of pasting Support novel instances into each D_base crop.")
    ap.add_argument("--dbase-mix-n", type=int, default=1, help="Number of Support novel instances pasted per mixed D_base crop.")
    ap.add_argument("--dbase-mix-weight", type=float, default=0.5, help="Class-balanced (B+N) CE weight on pasted Support novel instances in D_base crops.")
    ap.add_argument("--base-kd", type=float, default=0.0, help="Stage-1 frozen teacher base feature + inter-base KL retention weight on clean D_base points.")
    ap.add_argument("--trizone-z2-conf", type=float, default=0.90, help="Posterior threshold for Base-Manifold-Certified Zone II superpoints on U.")
    ap.add_argument("--base-lovasz", type=float, default=0.0, help="Optional Lovasz IoU loss weight on legal 40% D_base supervision.")
    ap.add_argument("--dbase-sp-pt", default="", help="Pre-extracted legal 40% D_base superpoint bank .pt for Step-0 3D-OCSB v2.")
    ap.add_argument("--edge-dir", default="", help="Directory of 3D superpoint adjacency edge .npz files for 1-way 3D omission recovery.")
    ap.add_argument("--balanced-base", action="store_true", help="Use 50/50 pointwise + per-class balanced base CE inside joint_base_supervision_loss.")
    ap.add_argument("--bg-ratio-init", type=float, default=0.0)
    ap.add_argument("--bg-ratio-refresh", type=float, default=0.0)
    ap.add_argument("--base-replay", type=float, default=0.5)
    ap.add_argument("--focal-base-replay", action="store_true")
    ap.add_argument("--elr-weight", type=float, default=1.0)
    ap.add_argument("--risk-elr", action="store_true", help="Weight anti-memorization by OCSB uncertainty (1 - w_i) inside L_omit.")
    ap.add_argument("--orth-head", type=float, default=0.2)
    ap.add_argument("--ema-decay", type=float, default=0.99)
    ap.add_argument("--ema-warmup", type=int, default=100)
    ap.add_argument("--refresh-steps", type=int, nargs="*", default=[350])
    ap.add_argument("--dbase-sample", type=int, default=120)
    ap.add_argument("--vlm-pack", default="")
    ap.add_argument("--vlm-mode", default="none", choices=["none", "gfsvl", "gfsvl_plus", "mm_nobridge", "mm_ocsb", "ctb3d", "ocsb_soft", "nobridge_soft"])
    ap.add_argument("--vlm-alpha-txt", type=float, default=0.6)
    ap.add_argument("--joint-head", action="store_true", help="Use unified (B + N)-class semantic head instead of collapsed (N + 1) head.")
    ap.add_argument("--dual-head", action="store_true", help="Enable pure-3D dual-space hallucinated semantic mirror head at train & test time.")
    ap.add_argument("--mix-sup", action="store_true", help="Contextual Support-to-Unlabeled compact object mixing (CTB-Mix).")
    ap.add_argument("--vlm-align", type=float, default=0.0, help="Training-only cross-modal feature alignment weight to frozen 3D-VLM.")
    ap.add_argument("--sup-weight", type=float, default=1.0, help="Support S branch loss multiplier.")
    ap.add_argument("--sup-weight-end", type=float, default=-1.0, help="If >=0, cosine-anneals sup_weight -> sup_weight_end.")
    ap.add_argument("--ema-distill", type=float, default=0.0, help="Progressive online voxel EMA posterior blending weight (0->ema_distill after step 250).")
    ap.add_argument("--cb-u-sample", action="store_true", help="50/50 natural + rare-novel class-balanced U scene sampling.")
    ap.add_argument("--ctb-temp", type=float, default=0.65, help="Initial target calibration temperature for CTB.")
    ap.add_argument("--ctb-no-mlp", action="store_true", help="Ablation: linear-only CTB without residual MLP.")
    ap.add_argument("--ctb-no-diff", action="store_true", help="Ablation: disable intra-scene manifold diffusion in CTB.")
    ap.add_argument("--ctb-hard-labels", action="store_true", help="Ablation: train student with hard CTB pseudo-labels instead of soft posteriors.")
    ap.add_argument("--ocsb-gamma", type=float, default=1.5, help="Monotonic marginalized power sharpening exponent for OCSB soft targets.")
    ap.add_argument("--ocsb-sharpen-all", action="store_true", help="Sharpen both FG and BG superpoints (default sharpens predicted FG only).")
    ap.add_argument("--protect-blind-bg", action="store_true", help="Exclude VLM-blind starved classes from U background repulsion.")
    ap.add_argument("--oracle-mode", default="none", choices=["none", "oracle_full", "oracle_add_c", "oracle_prune_fp"])
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--save-ckpt", default="")
    return ap


def main():
    args = build_argparser().parse_args()
    t0 = time.time()
    cfg = json.load(open(args.split_json, "r", encoding="utf-8"))
    sp_obj = cfg["splits"][args.split_id]
    base_ids, novel_ids, novel_names = cfg["base_ids"], cfg["novel_ids"], cfg["novel_names"]
    num_novel = len(novel_ids)
    u_scenes, val_scenes = sp_obj["unlabeled_all_scans"], cfg["query_val_scenes"]
    d_base_rooms = set(cfg["d_base_rooms"])

    seed = 42 + 100 * args.fold + 10 * args.shot + args.split_id
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda:0")

    # Zero-leakage assertion: D_base physical rooms must never overlap D_adapt (S U U)
    scannet_train_dir = os.path.join(get_scannet_raw_root(), "train")
    all_base_scans = sorted([
        os.path.basename(p) for p in glob.glob(os.path.join(scannet_train_dir, "scene*"))
        if os.path.isdir(p) and os.path.basename(p).split("_")[0] in d_base_rooms
    ])
    adapt_set = set(u_scenes) | set(it["scene_id"] for it in sp_obj["support"])
    assert len(set(all_base_scans) & adapt_set) == 0, "PROTOCOL VIOLATION: D_base overlaps D_adapt!"
    if args.dbase_sample > 0 and len(all_base_scans) > args.dbase_sample:
        base_scans_refresh = [all_base_scans[i] for i in np.linspace(0, len(all_base_scans) - 1, num=args.dbase_sample).astype(int)]
    else:
        base_scans_refresh = all_base_scans

    # 1. Step-0 frozen pseudo-label initialization
    ck_prep = torch.load(args.prep_cache, map_location="cpu", weights_only=False)
    u_map, sp_cache = ck_prep["u_light_map"], ck_prep["sp_cache"]
    P10_0 = ck_prep["P_base10"].to(device).detach()

    def _load_or_extract_adapt(sc_list: list) -> dict:
        cached_sc, online_sc = [], []
        for sc_k in sc_list:
            npzp = os.path.join(args.full_cache_dir, "train", f"{sc_k}.npz")
            has_v = os.path.isfile(npzp) and ("voxel_dec0" in np.load(npzp).files)
            (cached_sc if has_v else online_sc).append(sc_k)
        out_m = {}
        if cached_sc:
            with ThreadPoolExecutor(max_workers=4) as ex:
                out_m.update(dict(ex.map(load_adapt_scene, [(sc_k, args.full_cache_dir, novel_ids, args.layer) for sc_k in cached_sc])))
        if online_sc:
            s0_ext = FullBackbonePTv3(
                build_ptv3_model(args.ckpt, num_classes=10, device=device).backbone,
                num_novel, layer=args.layer, num_base=0,
            ).to(device).eval()
            with torch.no_grad():
                for sc_k, c, gc, ft, fidx, raw_seg, raw_inst in map(_load_scene_for_teacher, online_sc):
                    z_v = s0_ext.extract_feat(dict(
                        coord=torch.from_numpy(c).to(device),
                        grid_coord=torch.from_numpy(gc).to(device),
                        feat=torch.from_numpy(ft).to(device),
                        offset=torch.tensor([c.shape[0]], dtype=torch.long, device=device),
                    )).cpu().numpy().astype(np.float16)
                    sp_full = np.load(os.path.join(args.full_cache_dir, "train", f"{sc_k}.npz"))["sp_ids"]
                    n_sp = int(sp_full.max()) + 1
                    v_sp = sp_full[fidx].astype(np.int32)
                    full_gt = map_raw_to_novel_labels(raw_seg, novel_ids)
                    v_raw, v_inst, v_gt = raw_seg[fidx].astype(np.int16), raw_inst[fidx].astype(np.int32), full_gt[fidx].astype(np.int16)
                    sp_gt = np.full(n_sp, -1, dtype=np.int16)
                    valid_gt = v_gt >= 0
                    if valid_gt.any():
                        cnts = np.zeros((n_sp, len(novel_ids) + 1), dtype=np.int32)
                        np.add.at(cnts, (v_sp[valid_gt], v_gt[valid_gt]), 1)
                        has = cnts.sum(axis=1) > 0
                        sp_gt[has] = cnts[has].argmax(axis=1).astype(np.int16)
                    out_m[sc_k] = dict(scene_id=sc_k, n_vox=z_v.shape[0], n_sp=n_sp, h_vox=z_v, v_sp=v_sp, v_raw=v_raw, v_inst=v_inst, v_gt=v_gt, sp_gt=sp_gt)
            del s0_ext
            torch.cuda.empty_cache()
        return out_m

    missing_u = [sc for sc in u_scenes if sc not in sp_cache or sc not in u_map]
    if missing_u:
        miss_mem = _load_or_extract_adapt(missing_u)
        for sc in missing_u:
            it_m = miss_mem[sc]
            zs, vs, _ = pool_superpoints_eq1(project_voxels(torch.from_numpy(it_m["h_vox"].astype(np.float32)).to(device)), torch.from_numpy(it_m["v_sp"]).to(device), int(it_m["n_sp"]))
            sp_cache[sc] = (zs.cpu(), vs.cpu())
            u_map[sc] = dict(v_sp=it_m["v_sp"], n_sp=int(it_m["n_sp"]), sp_gt=it_m["sp_gt"], v_gt=it_m["v_gt"])

    sup_sc_set = sorted(set(it["scene_id"] for it in sp_obj["support"]))
    sup_mem0 = _load_or_extract_adapt(sup_sc_set)
    by_sc0 = {}
    for it_s in sp_obj["support"]:
        by_sc0.setdefault(it_s["scene_id"], []).append(it_s)
    z_sl, y_sl, r_sl, inst_sl, vsp_sl, nsp_sl = [], [], [], [], [], []
    sup_fg_z0, sup_fg_y0 = [], []
    for sc in sup_sc_set:
        it_sc = sup_mem0[sc]
        zv = project_voxels(torch.from_numpy(it_sc["h_vox"].astype(np.float32)).to(device))
        v_raw, v_inst, v_sp = it_sc["v_raw"], it_sc["v_inst"], it_sc["v_sp"]
        sup_lbl = np.full(zv.shape[0], -1, dtype=np.int32)
        sup_lbl[map_raw_to_novel_labels(v_raw, novel_ids) == 0] = 0
        for s_it in by_sc0[sc]:
            cid, iid, n_idx = s_it["orig_class_id"], s_it["instance_id"], s_it["novel_idx"]
            m_s = ((v_raw == cid) & (v_inst == iid)) if iid >= 0 else (v_raw == cid)
            sup_lbl[m_s] = n_idx
            if args.ocsb_v2 and m_s.any():
                idx_m = np.nonzero(m_s)[0]
                sub_i = idx_m[np.linspace(0, idx_m.size - 1, min(512, idx_m.size)).astype(int)]
                sup_fg_z0.append(zv[torch.from_numpy(sub_i).to(device)])
                sup_fg_y0.append(torch.full((sub_i.size,), n_idx, dtype=torch.long, device=device))
        z_sl.append(zv)
        y_sl.append(torch.from_numpy(sup_lbl).to(device))
        r_sl.append(torch.from_numpy(v_raw.astype(np.int32)).to(device))
        inst_sl.append(v_inst)
        vsp_sl.append(torch.from_numpy(v_sp.astype(np.int64)).to(device))
        nsp_sl.append(int(it_sc["n_sp"]))
    p_fg0, sub_banks0 = build_clean_support_multiprotos(sp_obj["support"], sup_mem0, num_novel, args.shot, device)
    neg_0 = build_support_negative_controls_eq8(z_sl, y_sl, r_sl, vsp_sl, nsp_sl, num_novel)
    del sup_mem0

    z_l, v_l, gt_l, u_l, offs = [], [], [], [], [0]
    for sc in u_scenes:
        zs, vs = sp_cache[sc]
        it = u_map[sc]
        z_l.append(zs); v_l.append(vs); u_l.append(it); gt_l.append(it["sp_gt"])
        offs.append(offs[-1] + int(it["n_sp"]))
    z_u0 = torch.cat(z_l, dim=0).to(device)
    val_u0 = torch.cat(v_l, dim=0).to(device)
    sp_gt0 = np.concatenate(gt_l, axis=0)
    sp_vox0 = np.concatenate([np.bincount(it["v_sp"], minlength=int(it["n_sp"])) for it in u_l], axis=0)

    vlm_pack = torch.load(args.vlm_pack, map_location="cpu", weights_only=False) if (args.vlm_pack and (args.vlm_mode != "none" or args.vlm_align > 0.0)) else None
    out0 = None
    sp_prob_bank = None
    ctb_ctx = None
    sup_cls_w = None
    bad_1s_classes = set()
    sem_scale_init = None
    if args.vlm_mode in ("ctb3d", "ocsb_soft", "nobridge_soft") and vlm_pack is not None:
        zvl_u0 = torch.cat([vlm_pack["sp_vlm"][sc].float() for sc in u_scenes], dim=0).to(device)
        X3_sup0, Xvl_sup0, y_sup0, X3_neg0, Xvl_neg0 = collect_support_sp_samples(
            sup_sc_set, z_sl, y_sl, vsp_sl, nsp_sl, vlm_pack["sp_vlm"], len(base_ids), num_novel, device,
        )
        pvl_fg0 = F.normalize(vlm_pack["sup_glob_vl"][(args.fold, args.shot)].float().to(device), dim=-1)
        Pvl_bg0 = F.normalize(vlm_pack["P_vl_base"][args.fold].float().to(device), dim=-1)
        Tn0 = F.normalize(vlm_pack["T20"][novel_ids].float().to(device), dim=-1)
        txt_margin0 = (pvl_fg0 * Tn0).sum(dim=-1) - (Pvl_bg0 @ Tn0.T).max(dim=0).values
        if args.vlm_mode == "ctb3d":
            zvl_db_cpu, y_db_cpu = load_dbase_vlm_superpoints(
                d_base_rooms, base_ids, args.full_cache_dir, vlm_pack, scannet_train_dir, max_scans=160,
            )
            ctb_ctx = dict(zvl_db=zvl_db_cpu, y_db=y_db_cpu)
            P_joint0, p_sp0, w_sp0, role_sp0 = run_ctb_bridging(
                z_u0, zvl_u0, val_u0, offs, p_fg0, sub_banks0, P10_0,
                vlm_pack["sup_glob_vl"][(args.fold, args.shot)].to(device),
                [t.to(device) for t in vlm_pack["sup_inst_vl"][(args.fold, args.shot)]],
                vlm_pack["P_vl_base"][args.fold].to(device),
                vlm_pack["T20"][base_ids].to(device), vlm_pack["T20"][novel_ids].to(device),
                X3_sup0, Xvl_sup0, y_sup0, X3_neg0, Xvl_neg0,
                zvl_db_cpu.to(device), y_db_cpu.to(device),
                alpha_txt=args.vlm_alpha_txt, temp_init=args.ctb_temp,
                use_mlp=(not args.ctb_no_mlp), use_diff=(not args.ctb_no_diff),
                shot=args.shot,
            )
        else:
            ocsb_stats0 = {}
            P_joint0, p_sp0, w_sp0, role_sp0 = run_centered_ocsb_soft(
                z_u0, zvl_u0, val_u0, p_fg0, sub_banks0, P10_0,
                vlm_pack["sup_glob_vl"][(args.fold, args.shot)].to(device),
                [t.to(device) for t in vlm_pack["sup_inst_vl"][(args.fold, args.shot)]],
                vlm_pack["P_vl_base"][args.fold].to(device),
                vlm_pack["T20"][base_ids].to(device), vlm_pack["T20"][novel_ids].to(device),
                X3_neg0, Xvl_neg0,
                alpha_txt=args.vlm_alpha_txt, shot=args.shot,
                no_bridge=(args.vlm_mode == "nobridge_soft"),
                X3_sup=X3_sup0, Xvl_sup=Xvl_sup0, y_sup=y_sup0,
                prob_affine=True, sharpen_gamma=args.ocsb_gamma,
                sharpen_fg_only=(not args.ocsb_sharpen_all), out_stats=ocsb_stats0,
            )
            ctb_ctx = dict(gap_3d_0=ocsb_stats0.get("gap_3d"))
        # Only damp a 1-shot support class if its visual prototype has negative text margin and low coverage
        if args.shot == 1:
            sup_w_list = []
            for c_i in range(num_novel):
                if float(txt_margin0[c_i].item()) < -0.05:
                    sup_w_list.append(0.35)
                    bad_1s_classes.add(c_i + 1)
                else:
                    sup_w_list.append(1.0)
            sup_cls_w = torch.tensor(sup_w_list, dtype=torch.float32, device=device)
        # Reliability-calibrated DualHead sem_scale init: 8.0 for reliable classes, 4.0 for VLM-negative-margin classes
        sem_scale_init = torch.full((len(base_ids) + num_novel,), 8.0, dtype=torch.float32)
        for c_i in range(num_novel):
            if float(txt_margin0[c_i].item()) < 0.0 and (c_i + 1) not in bad_1s_classes:
                sem_scale_init[len(base_ids) + c_i] = 4.0
        if args.joint_head and not args.ctb_hard_labels:
            sp_prob_bank = {sc: P_joint0[offs[i]:offs[i + 1]].copy() for i, sc in enumerate(u_scenes)}
            if ctb_ctx is not None:
                ctb_ctx["prev_prob_bank"] = sp_prob_bank
        blind_novel_mask = None
        if args.protect_blind_bg and args.vlm_mode in ("ocsb_soft", "nobridge_soft"):
            Tb0 = F.normalize(vlm_pack["T20"][base_ids].float().to(device), dim=-1)
            tm_sup = (pvl_fg0 * Tn0).sum(dim=-1) - (pvl_fg0 @ Tb0.T).max(dim=1).values
            val_p = p_sp0[p_sp0 >= 0]
            u_cov = np.array([(val_p == (c + 1)).mean() if val_p.size > 0 else 0.0 for c in range(num_novel)])
            bm = [(float(tm_sup[c].item()) < 0.0 and float(u_cov[c]) < 0.003) for c in range(num_novel)]
            if any(bm):
                blind_novel_mask = torch.tensor(bm, dtype=torch.bool, device=device)
                print(f"  [BLIND_BG_PROTECT] protected={[novel_names[i] for i, b in enumerate(bm) if b]}", flush=True)
        # Compute transductive P_ctb-weighted 3D novel centroids over U for clean DualHead 3D init
        trans_p3_nv = None
        if args.joint_head:
            with torch.no_grad():
                P_nv_t = torch.from_numpy(P_joint0[:, len(base_ids):].astype(np.float32)).to(device)
                P_nv_t = P_nv_t * (P_nv_t >= 0.45).float() * val_u0.float().unsqueeze(1)
                w_sum = P_nv_t.sum(dim=0)
                z3_n = F.normalize(z_u0.float(), dim=-1)
                cent = (P_nv_t.T @ z3_n)
                trans_p3_nv = torch.stack([
                    F.normalize(0.5 * F.normalize(p_fg0[c], dim=-1) + 0.5 * F.normalize(cent[c], dim=-1), dim=-1)
                    if w_sum[c].item() > 5.0 else F.normalize(p_fg0[c], dim=-1)
                    for c in range(num_novel)
                ], dim=0).cpu()
        del zvl_u0, X3_sup0, Xvl_sup0, y_sup0, X3_neg0, Xvl_neg0, P_joint0
    elif args.vlm_mode == "gfsvl" and vlm_pack is not None:
        p_sp0, w_sp0, role_sp0 = load_gfsvl_standard(vlm_pack, args.fold, args.shot, u_scenes, base_ids, novel_ids, val_u0, sp_vox0, device, args.bg_ratio_init)
    elif args.vlm_mode == "gfsvl_plus" and vlm_pack is not None:
        zvl_u0 = torch.cat([vlm_pack["sp_vlm"][sc].float() for sc in u_scenes], dim=0).to(device)
        p_sp0, w_sp0, role_sp0 = run_gfsvl_plus(
            z_u0, zvl_u0, val_u0, p_fg0, sub_banks0, P10_0,
            vlm_pack["sup_glob_vl"][(args.fold, args.shot)].to(device),
            [t.to(device) for t in vlm_pack["sup_inst_vl"][(args.fold, args.shot)]],
            vlm_pack["P_vl_base"][args.fold].to(device),
            vlm_pack["T20"][base_ids].to(device), vlm_pack["T20"][novel_ids].to(device),
            offs, sp_vox0, alpha_txt=args.vlm_alpha_txt, bg_ratio=args.bg_ratio_init,
        )
        del zvl_u0
    elif args.vlm_mode in ("mm_ocsb", "mm_nobridge") and vlm_pack is not None:
        zvl_u0 = torch.cat([vlm_pack["sp_vlm"][sc].float() for sc in u_scenes], dim=0).to(device)
        p_sp0, w_sp0, role_sp0, out0 = run_mm_ocsb_bridging(
            z_u0, zvl_u0, val_u0, p_fg0, sub_banks0, P10_0,
            vlm_pack["sup_glob_vl"][(args.fold, args.shot)].to(device),
            [t.to(device) for t in vlm_pack["sup_inst_vl"][(args.fold, args.shot)]],
            vlm_pack["P_vl_base"][args.fold].to(device),
            vlm_pack["T20"][base_ids].to(device), vlm_pack["T20"][novel_ids].to(device),
            neg_0, {c: v.float().to(device) for c, v in vlm_pack["sup_neg_vl"][(args.fold, args.shot)].items()},
            sp_vox0, alpha_txt=args.vlm_alpha_txt, fg_damp=(not args.no_fg_damp),
            bg_ratio=args.bg_ratio_init, no_bridge=(args.vlm_mode == "mm_nobridge"),
        )
        del zvl_u0
    elif args.ocsb_v2:
        assert args.dbase_sp_pt and os.path.isfile(args.dbase_sp_pt), f"Missing --dbase-sp-pt {args.dbase_sp_pt}"
        dbp0 = torch.load(args.dbase_sp_pt, map_location="cpu", weights_only=False)
        sp_geo_all = torch.load(args.sp_geo_pt, map_location="cpu", weights_only=False) if (args.ocsb_alpha_geo > 0.0 and args.sp_geo_pt and os.path.isfile(args.sp_geo_pt)) else None
        use_geo0 = bool(args.ocsb_alpha_geo > 0.0 and sp_geo_all is not None and "g_sp" in dbp0)
        use_ctx0 = bool(args.ocsb_alpha_ctx > 0.0 and args.edge_dir and os.path.isdir(args.edge_dir) and "c_sp" in dbp0)
        edges_u = None
        c_u0_l, g_u0_l = [], []
        if args.edge_dir and os.path.isdir(args.edge_dir):
            edges_u = []
            for sc_e in u_scenes:
                ep = os.path.join(args.edge_dir, f"{sc_e}.npz")
                if os.path.isfile(ep):
                    edz = np.load(ep)
                    e_s, e_d, e_nc = edz["edge_src"].astype(np.int32), edz["edge_dst"].astype(np.int32), edz["edge_normal_cos"].astype(np.float32)
                    edges_u.append((e_s, e_d, e_nc))
                    if use_ctx0:
                        c_u0_l.append(build_sp_3d_context(sp_cache[sc_e][0], e_s, e_d, edz["edge_contact"] if "edge_contact" in edz else None))
                else:
                    edges_u.append((np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32)))
                    if use_ctx0:
                        c_u0_l.append(sp_cache[sc_e][0])
                if use_geo0:
                    g_u0_l.append(sp_geo_all[sc_e][:int(u_map[sc_e]["n_sp"])].float())
        elif use_geo0:
            for sc_e in u_scenes:
                g_u0_l.append(sp_geo_all[sc_e][:int(u_map[sc_e]["n_sp"])].float())

        sup_fg_c0, sup_fg_g0, sb_ctx0, sb_geo0, neg_ctx0, neg_geo0 = None, None, None, None, None, None
        sub_banks_call, neg_call = sub_banks0, neg_0
        if use_ctx0 or use_geo0:
            sup_fg_c0_l, sup_fg_g0_l = [], []
            cls_iz0 = {c: [] for c in range(1, num_novel + 1)}
            cls_ic0 = {c: [] for c in range(1, num_novel + 1)}
            cls_ig0 = {c: [] for c in range(1, num_novel + 1)}
            sup_pack0 = []
            for sc_i, sc in enumerate(sup_sc_set):
                zv = z_sl[sc_i]; sl_np = y_sl[sc_i].cpu().numpy(); vsp_np = vsp_sl[sc_i].cpu().numpy(); n_sp_s = nsp_sl[sc_i]
                zsp_s, vsp_ok_s, _ = pool_superpoints_eq1(zv, vsp_sl[sc_i], n_sp_s)
                zsp_s_cpu = zsp_s.cpu(); vsp_ok_np = vsp_ok_s.cpu().numpy()
                csp_s_cpu = None
                if use_ctx0:
                    ep_s = os.path.join(args.edge_dir, f"{sc}.npz")
                    if os.path.isfile(ep_s):
                        edz_s = np.load(ep_s)
                        csp_s_cpu = build_sp_3d_context(zsp_s_cpu, edz_s["edge_src"], edz_s["edge_dst"], edz_s["edge_contact"] if "edge_contact" in edz_s else None)
                    else:
                        csp_s_cpu = zsp_s_cpu
                g_s_cpu = sp_geo_all[sc][:n_sp_s].float() if use_geo0 else None
                vr_np, vi_np = r_sl[sc_i].cpu().numpy(), inst_sl[sc_i]
                for s_it in by_sc0[sc]:
                    cid, iid, n_idx = s_it["orig_class_id"], s_it["instance_id"], s_it["novel_idx"]
                    m_s = ((vr_np == cid) & (vi_np == iid)) if iid >= 0 else (vr_np == cid)
                    if m_s.any():
                        idx_m = np.nonzero(m_s)[0]
                        sub_i = idx_m[np.linspace(0, idx_m.size - 1, min(512, idx_m.size)).astype(int)]
                        if use_ctx0:
                            sup_fg_c0_l.append(csp_s_cpu[vsp_np[sub_i]])
                            cls_ic0[n_idx].append(F.normalize(csp_s_cpu[vsp_np[idx_m]].mean(dim=0), dim=-1))
                        if use_geo0:
                            sup_fg_g0_l.append(g_s_cpu[vsp_np[sub_i]])
                            cls_ig0[n_idx].append(g_s_cpu[vsp_np[idx_m]].mean(dim=0))
                        cls_iz0[n_idx].append(F.normalize(zv[torch.from_numpy(idx_m).to(device)].mean(dim=0), dim=-1))
                sup_pack0.append((sc, zsp_s_cpu, csp_s_cpu, g_s_cpu, vsp_ok_np, sl_np, vsp_np))
            sup_fg_c0 = torch.cat(sup_fg_c0_l, dim=0) if (use_ctx0 and sup_fg_c0_l) else None
            sup_fg_g0 = torch.cat(sup_fg_g0_l, dim=0) if (use_geo0 and sup_fg_g0_l) else None
            sub_banks_call = [torch.stack(cls_iz0[c], dim=0) if cls_iz0[c] else p_fg0[c - 1].unsqueeze(0) for c in range(1, num_novel + 1)]
            if use_ctx0:
                sb_ctx0 = [torch.stack(cls_ic0[c], dim=0) if cls_ic0[c] else torch.zeros_like(sub_banks_call[c - 1].cpu()) for c in range(1, num_novel + 1)]
            if use_geo0:
                sb_geo0 = [torch.stack(cls_ig0[c], dim=0) if cls_ig0[c] else torch.zeros((sub_banks_call[c - 1].shape[0], 12)) for c in range(1, num_novel + 1)]
            neg_call, neg_ctx0, neg_geo0 = {}, ({} if use_ctx0 else None), ({} if use_geo0 else None)
            D_z0 = z_u0.shape[1]
            for c in range(1, num_novel + 1):
                zl_c, cl_c, gl_c = [], [], []
                for sc, zsp_sc, csp_sc, g_sc, vsp_ok_np, sl_np, vsp_np in sup_pack0:
                    if any(s["novel_idx"] == c for s in by_sc0[sc]):
                        bg_sps = np.unique(vsp_np[sl_np == 0])
                        bg_sps = bg_sps[vsp_ok_np[bg_sps]]
                        if bg_sps.size > 0:
                            zl_c.append(zsp_sc[bg_sps])
                            if use_ctx0:
                                cl_c.append(csp_sc[bg_sps])
                            if use_geo0:
                                gl_c.append(g_sc[bg_sps])
                neg_call[c] = torch.cat(zl_c, dim=0).to(device) if zl_c else torch.zeros((0, D_z0), device=device)
                if use_ctx0:
                    neg_ctx0[c] = torch.cat(cl_c, dim=0) if cl_c else torch.zeros((0, D_z0))
                if use_geo0:
                    neg_geo0[c] = torch.cat(gl_c, dim=0) if gl_c else torch.zeros((0, 12))

        ctb_ctx = dict(edges_per_scene=edges_u, sp_geo_all=sp_geo_all)
        p_sp0, w_sp0, role_sp0, out0 = run_ocsb_v2_bridging(
            z_u0, val_u0, dbp0["z_sp"].float(), dbp0["y_b"].long(),
            torch.cat(sup_fg_z0, dim=0), torch.cat(sup_fg_y0, dim=0),
            sub_banks_call, neg_call, len(base_ids), num_novel, sp_vox0,
            edges_per_scene=edges_u, offs=offs, n_em_rounds=(0 if args.no_bridge else 2),
            fg_damp=(not args.no_fg_damp), seed=42 + args.fold * 10 + args.shot,
            g_u=(torch.cat(g_u0_l, dim=0) if use_geo0 else None),
            g_db=(dbp0["g_sp"].float() if use_geo0 else None),
            g_sfg=sup_fg_g0, sb_geo=sb_geo0, neg_geo=neg_geo0, alpha_geo=args.ocsb_alpha_geo,
            c_u=(torch.cat(c_u0_l, dim=0) if use_ctx0 else None),
            c_db=(dbp0["c_sp"].float() if use_ctx0 else None),
            c_sfg=sup_fg_c0, sb_ctx=sb_ctx0, neg_ctx=neg_ctx0, alpha_ctx=args.ocsb_alpha_ctx,
            bias_l2=args.ocsb_bias_l2, full_comp_csr=args.ocsb_full_csr, w_pow=args.ocsb_w_pow, cf_gate=args.ocsb_cf_gate,
        )
        ctb_ctx["P_bar_0"] = out0["P_bar"].detach().float().cpu()
        ctb_ctx["cf_rel"] = out0.get("cf_rel")
        if args.joint_head and args.ocsb_proto_init:
            with torch.no_grad():
                z3_n0 = F.normalize(z_u0.float(), dim=-1)
                p_sp0_t = torch.from_numpy(p_sp0.astype(np.int64)).to(device)
                w_sp0_t = torch.from_numpy(w_sp0.astype(np.float32)).to(device)
                cf_rel0 = out0.get("cf_rel")
                tp_list = []
                for c_i in range(num_novel):
                    mc = (p_sp0_t == (c_i + 1)) & (w_sp0_t > 0)
                    wsum = float(w_sp0_t[mc].sum().item()) if mc.any() else 0.0
                    beta_c = (0.5 * float(cf_rel0[c_i])) if (args.ocsb_cf_gate and cf_rel0 is not None) else 0.5
                    if wsum >= 5.0 and beta_c > 0.05:
                        cent_c = F.normalize((z3_n0[mc] * w_sp0_t[mc].unsqueeze(1)).sum(dim=0), dim=-1)
                        tp_list.append(F.normalize((1.0 - beta_c) * F.normalize(p_fg0[c_i], dim=-1) + beta_c * cent_c, dim=-1))
                    else:
                        tp_list.append(F.normalize(p_fg0[c_i], dim=-1))
                trans_p3_nv = torch.stack(tp_list, dim=0).cpu()
        if args.ocsb_trizone:
            ctb_ctx["Q_joint_0"] = out0["Q_joint"].detach().float().cpu()
            ctb_ctx["rho_u_0"] = out0["rho_u"].detach().float().cpu()
            ctb_ctx["base_hi_0"] = float(out0["base_hi"])
            p_sp0, w_sp0, role_sp0, sp_prob_bank = build_trizone_prob_bank(
                out0["Q_joint"], out0["rho_u"], out0["base_hi"], val_u0,
                len(base_ids), num_novel, u_scenes, offs,
                c0_hat=out0["c0_hat"], z2_conf=args.trizone_z2_conf,
            )
        del dbp0
    else:
        out0 = run_ocsb_bridging(z_u0, val_u0, p_fg0, sub_banks0, P10_0, neg_0, no_bridge=args.no_bridge)
        p_sp0, w_sp0, role_sp0 = export_sp_pseudo_labels(
            out0, val_u0, num_novel, sp_vox0,
            beta_omit=args.beta_omit, bg_ratio=args.bg_ratio_init,
            abs_prob_weight=args.abs_prob_weight, fg_damp=(not args.no_fg_damp),
            no_bridge=args.no_bridge,
        )

    if args.oracle_mode != "none":
        # Strictly for upper-bound diagnostic ceilings (never enabled in real methods)
        val_np = val_u0.detach().cpu().numpy()
        p_or = np.full(sp_gt0.shape[0], -1, dtype=np.int8)
        w_or = np.zeros(sp_gt0.shape[0], dtype=np.float32)
        r_or = np.full(sp_gt0.shape[0], -1, dtype=np.int8)
        if args.oracle_mode == "oracle_full":
            m_fg = val_np & (sp_gt0 > 0)
            m_bg = val_np & (sp_gt0 == 0)
            p_or[m_fg] = sp_gt0[m_fg].astype(np.int8); w_or[m_fg] = 1.0; r_or[m_fg] = 1
            p_or[m_bg] = 0; w_or[m_bg] = 1.0; r_or[m_bg] = 0
        elif args.oracle_mode == "oracle_add_c":
            # Keep s0 FPs unchanged; recover 100% of missed GT novel superpoints
            p_or = p_sp0.copy(); w_or = w_sp0.copy(); r_or = role_sp0.copy()
            missed = val_np & (sp_gt0 > 0) & (p_or != sp_gt0)
            p_or[missed] = sp_gt0[missed].astype(np.int8); w_or[missed] = 1.0; r_or[missed] = 2
        elif args.oracle_mode == "oracle_prune_fp":
            # Keep s0 TPs and BG unchanged; drop 100% of s0 foreground FPs to ignore (-1)
            p_or = p_sp0.copy(); w_or = w_sp0.copy(); r_or = role_sp0.copy()
            fp_m = (p_or > 0) & (p_or != sp_gt0)
            p_or[fp_m] = -1; w_or[fp_m] = 0.0; r_or[fp_m] = -1
        p_sp0, w_sp0, role_sp0 = p_or, w_or, r_or
        args.refresh_steps = []

    aud0 = audit_pseudo_bank(out0, p_sp0, sp_gt0, u_l, offs, num_novel)
    sp_bank = {sc: (p_sp0[offs[i]:offs[i + 1]].copy(), w_sp0[offs[i]:offs[i + 1]].copy(), role_sp0[offs[i]:offs[i + 1]].copy()) for i, sc in enumerate(u_scenes)}
    z_u0_cpu = z_u0.cpu() if (args.dual_head and vlm_pack is not None) else None
    val_u0_cpu = val_u0.cpu() if (args.dual_head and vlm_pack is not None) else None
    del ck_prep, z_u0, val_u0, out0, neg_0
    torch.cuda.empty_cache()

    run_mode_tag = args.oracle_mode if args.oracle_mode != "none" else (("ocsb_v3_noem" if args.no_bridge else "ocsb_v3") if (args.vlm_mode == "none" and args.ocsb_v2 and args.ocsb_trizone) else (("ocsb_v2_noem" if args.no_bridge else "ocsb_v2") if (args.vlm_mode == "none" and args.ocsb_v2) else ("nobridge" if (args.vlm_mode == "none" and args.no_bridge) else args.vlm_mode)))
    refresh_audits = [dict(step=0, **aud0)]
    metrics_logger = MetricsLogger(args.out_json)
    print(
        f"[RUN_HEADER] git={get_git_sha()} gpu=\"{get_gpu_name(device)}\" mode={run_mode_tag} "
        f"F{args.fold} k{args.shot} sp{args.split_id} layer={args.layer} steps={args.steps}x{args.grad_accum} "
        f"u={args.u_weight}(bal={args.u_balanced_ce},lov={args.u_lovasz_w}) bg={args.bg_ratio_init}->{args.bg_ratio_refresh} "
        f"base={args.base_replay}(focal={args.focal_base_replay}) elr={args.elr_weight} orth={args.orth_head} "
        f"refresh={args.refresh_steps} | scenes: D_base={len(all_base_scans)} S={len(sup_sc_set)} U={len(u_scenes)} Q={len(val_scenes)}",
        flush=True,
    )
    print(f"[INIT_STEP0 F{args.fold} k{args.shot} {run_mode_tag}] All={aud0['all_prec']:.1f}/{aud0['all_rec']:.1f} F1={aud0['all_f1']:.1f} Bg={aud0['bg_prec']:.1f}({aud0['bg_pass']:.1f}%) ({time.time()-t0:.1f}s)", flush=True)

    # 2. Build student & EMA teacher PTv3 models
    base_names = resolve_class_names(base_ids, "scannet20")
    sup_scenes = prepare_support_scenes(sp_obj, novel_ids)
    val_cache = preload_val_scenes(val_scenes, novel_ids, base_ids=base_ids if args.joint_head else None)

    # Precompute unsupervised VLM cone mean mu_vlm over U to remove CLIP anisotropy during cross-modal alignment
    mu_vlm_dev = None
    if (args.vlm_align > 0.0 or args.dual_head) and vlm_pack is not None:
        u_vl_stack = torch.cat([vlm_pack["sp_vlm"][sc].float() for sc in u_scenes], dim=0)
        m_nz_all = u_vl_stack.norm(dim=-1) > 0.1
        mu_vlm_dev = F.normalize(u_vl_stack[m_nz_all], dim=-1).mean(dim=0, keepdim=True).to(device)
        if args.dual_head and z_u0_cpu is not None:
            zvl_u0_pw = u_vl_stack
        else:
            zvl_u0_pw = None
            del u_vl_stack
        del m_nz_all
    else:
        zvl_u0_pw = None

    num_base_head = len(base_ids) if args.joint_head else 0
    vlm_dim_head = 512 if ((args.vlm_align > 0.0 or args.dual_head) and vlm_pack is not None) else 0
    model = FullBackbonePTv3(
        build_ptv3_model(args.ckpt, num_classes=10, device=device).backbone,
        num_novel, layer=args.layer, num_base=num_base_head, vlm_dim=vlm_dim_head, dual_head=(args.dual_head and args.joint_head),
    ).to(device)
    init_head_from_support(model, sup_scenes, num_novel, device, rng, p_base=P10_0 if args.joint_head else None)
    if args.joint_head and 'trans_p3_nv' in locals() and trans_p3_nv is not None:
        with torch.no_grad():
            model.head.weight[num_base_head:num_base_head + num_novel].copy_(trans_p3_nv.to(device))
    if model.dual_head and z_u0_cpu is not None and zvl_u0_pw is not None and mu_vlm_dev is not None:
        T_joint_init = torch.cat([vlm_pack["T20"][base_ids], vlm_pack["T20"][novel_ids]], dim=0)
        pw_cos = init_dual_semantic_head(model, z_u0_cpu, zvl_u0_pw, val_u0_cpu, T_joint_init, mu_vlm_dev, device, sem_scale_init=sem_scale_init)
        print(f"  [DUAL_HEAD_INIT] Pre-warmed vlm_proj unsupervisedly on U: cos={pw_cos:.3f}", flush=True)
    del z_u0_cpu, val_u0_cpu, zvl_u0_pw
    torch.cuda.empty_cache()
    teacher = FullBackbonePTv3(
        build_ptv3_model(args.ckpt, num_classes=10, device=device).backbone,
        num_novel, layer=args.layer, num_base=num_base_head, vlm_dim=vlm_dim_head, dual_head=(args.dual_head and args.joint_head),
    ).to(device)
    teacher.load_state_dict(model.state_dict())
    for p in teacher.parameters():
        p.requires_grad = False
    teacher.eval()
    ref_base_teacher = None
    if args.joint_head and args.base_kd > 0.0:
        ref_base_teacher = FullBackbonePTv3(
            build_ptv3_model(args.ckpt, num_classes=10, device=device).backbone,
            num_novel, layer=args.layer, num_base=num_base_head, vlm_dim=vlm_dim_head, dual_head=(args.dual_head and args.joint_head),
        ).to(device)
        ref_base_teacher.load_state_dict(model.state_dict())
        for p in ref_base_teacher.parameters():
            p.requires_grad = False
        ref_base_teacher.eval()

    enc_params, dec_params, head_params = [], [], model.head_parameters()
    base_aux_head = torch.nn.Linear(model.feat_dim, len(base_ids)).to(device) if (args.base_replay > 0.0 and not args.joint_head) else None
    if base_aux_head is not None:
        head_params.extend(list(base_aux_head.parameters()))
    base_id_lut = {int(b): idx for idx, b in enumerate(base_ids)}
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

    # 3. Asynchronous U scene prefetching & single-stage training loop
    def _build_cls_pools(bank: dict) -> list:
        pools = [[] for _ in range(num_novel)]
        for sc_id in u_scenes:
            p_s = bank[sc_id][0]
            for c in range(num_novel):
                if int((p_s == (c + 1)).sum()) >= 3:
                    pools[c].append(sc_id)
        return [pl if pl else list(u_scenes) for pl in pools]

    cls_scene_pools = _build_cls_pools(sp_bank) if args.cb_u_sample else None
    sup_inst_pool = extract_compact_support_instances(sup_scenes, num_novel, grid_size=0.02, skip_classes=bad_1s_classes) if args.mix_sup else None
    dbase_inst_pool = extract_compact_support_instances(sup_scenes, num_novel, grid_size=0.02, min_vox=25, max_vox=10000, include_height=True) if args.dbase_mix_sup else None
    if dbase_inst_pool is not None:
        n_db_c = sum(1 for v in dbase_inst_pool.values() if v)
        n_db_i = sum(len(v) for v in dbase_inst_pool.values())
        print(f"  [DBASE_MIX] Extracted {n_db_i} height-aligned Support instances across {n_db_c}/{num_novel} classes", flush=True)
    if sup_inst_pool is not None:
        n_mix_c = sum(1 for v in sup_inst_pool.values() if v)
        n_mix_i = sum(len(v) for v in sup_inst_pool.values())
        print(f"  [CTB_MIX] Extracted {n_mix_i} compact support instances across {n_mix_c}/{num_novel} classes (skip={sorted(bad_1s_classes)})", flush=True)
    u_order, u_ptr, u_seed_ctr = rng.permutation(len(u_scenes)), 0, seed * 100000
    u_pool, u_prefetch_q = ThreadPoolExecutor(max_workers=2), deque()
    need_sp_ids = (sp_prob_bank is not None) or (args.vlm_align > 0.0 and vlm_pack is not None) or (args.ocsb_sp_consist > 0.0)

    def _prep_u(sc_id, p_sp_sc, w_sp_sc, vsp_arr, inv_path, sub_seed):
        sub_rng = np.random.default_rng(sub_seed)
        c_u, col_u, nrm_u, _, _ = load_raw_scene("train", sc_id)
        inv = np.load(inv_path)["inverse_idx"]
        sp_full = vsp_arr[inv]
        if need_sp_ids:
            cu_v, colu_v, noru_v, lblu_v, wu_v, spu_v = voxelize_crop_with_weights(
                c_u, col_u, nrm_u, p_sp_sc.astype(np.int32)[sp_full], w_sp_sc[sp_full].astype(np.float32),
                point_max=65536, rng=sub_rng, center_on_fg=False, extra_ids=sp_full.astype(np.int32),
            )
        else:
            cu_v, colu_v, noru_v, lblu_v, wu_v = voxelize_crop_with_weights(
                c_u, col_u, nrm_u, p_sp_sc.astype(np.int32)[sp_full], w_sp_sc[sp_full].astype(np.float32),
                point_max=65536, rng=sub_rng, center_on_fg=False,
            )
            spu_v = None
        if sup_inst_pool is not None and sub_rng.random() < 0.5:
            cu_v, colu_v, noru_v, lblu_v, wu_v, spu_v = mix_support_instances_into_crop(
                cu_v, colu_v, noru_v, lblu_v, wu_v, spu_v, sup_inst_pool, sub_rng, n_paste=2,
            )
        aug_st = apply_strong_3d_aug(cu_v, colu_v, noru_v, rng=sub_rng)
        aug_w = apply_weak_3d_aug(cu_v, colu_v, noru_v, rng=sub_rng) if (args.elr_weight > 0.0 or args.ema_distill > 0.0) else None
        kidx = aug_st["keep_idx"]
        sp_k = spu_v[kidx] if spu_v is not None else None
        return sc_id, aug_st, aug_w, kidx, lblu_v[kidx], wu_v[kidx], sp_k

    def _submit_next_u():
        nonlocal u_ptr, u_order, u_seed_ctr
        if cls_scene_pools is not None and (u_seed_ctr % 2 == 1):
            cfr = ctb_ctx.get("cf_rel") if (args.ocsb_cf_gate and ctb_ctx is not None) else None
            if cfr is not None and len(cfr) == num_novel and sum(v * v for v in cfr) > 1e-6:
                probs_c = np.array([max(float(v), 0.0) ** 2 for v in cfr], dtype=np.float64)
                probs_c /= probs_c.sum()
                c_pick = int(rng.choice(num_novel, p=probs_c))
            else:
                c_pick = int(rng.integers(0, num_novel))
            pl = cls_scene_pools[c_pick]
            sc_id = pl[int(rng.integers(0, len(pl)))]
        else:
            if u_ptr >= len(u_order):
                u_order, u_ptr = rng.permutation(len(u_scenes)), 0
            sc_id = u_scenes[int(u_order[u_ptr])]
            u_ptr += 1
        u_seed_ctr += 1
        p_s, w_s, _ = sp_bank[sc_id]
        u_prefetch_q.append(u_pool.submit(_prep_u, sc_id, p_s, w_s, u_map[sc_id]["v_sp"], os.path.join(args.cache_dir, "train", f"{sc_id}.npz"), u_seed_ctr))

    for _ in range(4):
        _submit_next_u()

    refresh_set, eval_history, grad_checked = set(args.refresh_steps), [], False
    if args.joint_head:
        res0, gen0 = evaluate_generalized_full_res(teacher, val_cache, base_names, novel_names, device)
        eval_history.append(dict(step=0, **res0, gen=gen0))
        print(
            f"  [INIT-EVAL step 0] mIoU-B={gen0['mIoU_B']:.2f}% mIoU-N={gen0['mIoU_N']:.2f}% "
            f"mIoU-A={gen0['mIoU_A']:.2f}% HM={gen0['HM']:.2f}% | marg_N={res0['mIoU']:.2f}%",
            flush=True,
        )
    t_train_start = time.time()
    acc_tot = acc_sup = acc_u = acc_bg = acc_elr = acc_orth = 0.0
    acc_cnt = 0
    for step in range(1, args.steps + 1):
        if step in refresh_set:
            while u_prefetch_q:
                u_prefetch_q.popleft().cancel()
            sp_bank, new_prob_bank, aud_r = refresh_pseudo_bank_from_teacher(
                teacher, base_scans_refresh, base_ids, sp_obj, novel_ids, u_scenes, u_map,
                args.full_cache_dir, args.fold, num_novel, args.shot, device, args,
                vlm_pack=vlm_pack, ctb_ctx=ctb_ctx,
            )
            if new_prob_bank is not None:
                sp_prob_bank = new_prob_bank
            if args.cb_u_sample:
                cls_scene_pools = _build_cls_pools(sp_bank)
            refresh_audits.append(dict(step=step, **aud_r))
            print(f"  [EMA_REFRESH step {step}] All={aud_r['all_prec']:.1f}/{aud_r['all_rec']:.1f} F1={aud_r['all_f1']:.1f} Bg={aud_r['bg_prec']:.1f}({aud_r['bg_pass']:.1f}%) ({aud_r['refresh_sec']:.1f}s)", flush=True)
            for _ in range(4):
                _submit_next_u()

        model.train()
        opt.zero_grad(set_to_none=True)
        first_ref = min(args.refresh_steps) if args.refresh_steps else 10**9
        cur_u_w = args.u_weight_after_refresh if (args.u_weight_after_refresh >= 0.0 and step >= first_ref) else args.u_weight
        eff_u_scale = cur_u_w * min(1.0, float(step) / 100.0)
        if args.sup_weight_end >= 0.0:
            prog_s = float(step - 1) / float(max(1, args.steps - 1))
            eff_sup_w = args.sup_weight_end + 0.5 * (args.sup_weight - args.sup_weight_end) * (1.0 + np.cos(np.pi * prog_s))
        else:
            eff_sup_w = args.sup_weight
        tot_loss_val = sup_loss_val = u_loss_val = bg_loss_val = elr_loss_val = orth_loss_val = 0.0

        for _ in range(args.grad_accum):
            # Support S branch
            sc_s = sup_scenes[int(rng.integers(0, len(sup_scenes)))]
            cs_v, cols_v, nors_v, lbls_v = base_voxelize_and_crop(sc_s["coord"], sc_s["color"], sc_s["normal"], sc_s["lbl"], point_max=65536, rng=rng, center_on_fg=True)
            aug_s = apply_strong_3d_aug(cs_v, cols_v, nors_v, rng=rng)
            y_s = torch.from_numpy(lbls_v[aug_s["keep_idx"]]).long().to(device)
            lg_s = model(to_batch(aug_s, device))
            loss_s = weighted_balanced_ce(lg_s, y_s, torch.ones_like(y_s, dtype=torch.float32), num_novel, cls_weights=sup_cls_w)
            if args.lovasz_w > 0 and (y_s > 0).any():
                loss_s = loss_s + args.lovasz_w * lovasz_fn(lg_s, y_s)
            loss_s = eff_sup_w * loss_s
            (loss_s / float(args.grad_accum)).backward()
            sv = float(loss_s.item()) / float(args.grad_accum)
            sup_loss_val += sv; tot_loss_val += sv
            del lg_s, loss_s

            # Unlabeled U branch
            if eff_u_scale > 0.0:
                sc_u_id, aug_st, aug_w, kidx_u, lblu_k, wu_k, spu_k = u_prefetch_q.popleft().result()
                _submit_next_u()
                y_u = torch.from_numpy(lblu_k).long().to(device)
                w_u = torch.from_numpy(wu_k).float().to(device)
                m_valid = (y_u >= 0) & (w_u > 0)
                if m_valid.any():
                    lg_u_joint, feat_u, z_sem_u = model.forward_joint_with_sem(to_batch(aug_st, device))
                    lg_u = model.marginalize_to_novel(lg_u_joint)
                    if sp_prob_bank is not None and spu_k is not None:
                        P_sc = sp_prob_bank[sc_u_id]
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
                            if args.ema_distill > 0.0 and step > 250 and aug_w is not None:
                                gamma_e = args.ema_distill * min(1.0, float(step - 250) / 500.0)
                                teacher.eval()
                                with torch.no_grad():
                                    lg_tw, _ = teacher.forward_joint(to_batch(aug_w, device))
                                    p_ema_j = F.softmax(lg_tw, dim=-1)[torch.from_numpy(kidx_u).long().to(device)]
                                q_u = (1.0 - gamma_e) * q_u + gamma_e * p_ema_j[m_use_dev]
                                del lg_tw, p_ema_j
                            u_loss = soft_balanced_joint_distill_loss(
                                lg_u_joint[m_use_dev], q_u, num_base_head, num_novel,
                                blind_novel_mask=locals().get("blind_novel_mask"),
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
                                    bm_loc = locals().get("blind_novel_mask")
                                    if bm_loc is not None and bm_loc.any():
                                        lg_lov = lg_u.clone()
                                        lg_lov[:, 1:][:, bm_loc] = -1e4
                                    u_loss = u_loss + args.u_lovasz_w * lovasz_fn(lg_lov, y_lov)
                        else:
                            u_loss = lg_u.sum() * 0.0
                    else:
                        if args.u_balanced_ce:
                            u_loss = fg_class_balanced_weighted_ce(lg_u, y_u, w_u, num_novel)
                        elif args.decoupled_u_ce:
                            u_loss = fg_bg_decoupled_weighted_ce(lg_u, y_u, w_u)
                        else:
                            u_loss = weighted_pointwise_ce(lg_u, y_u, w_u)
                        if args.u_lovasz_w > 0.0 and ((y_u > 0) & (w_u > 0)).any():
                            u_loss = u_loss + args.u_lovasz_w * lovasz_fn(lg_u, torch.where(m_valid, y_u, torch.full_like(y_u, -1)))
                    loss_u = eff_u_scale * u_loss
                    uv = float(loss_u.item()) / float(args.grad_accum)
                    u_loss_val += uv; tot_loss_val += uv

                    if args.ocsb_sp_consist > 0.0 and spu_k is not None and m_valid.any():
                        sp_t = torch.from_numpy(spu_k).long().to(device)
                        m_sc = m_valid & (y_u > 0) & (sp_t >= 0)
                        if int(m_sc.sum().item()) >= 16:
                            sp_sel = sp_t[m_sc]
                            uniq_sp, inv_sp, cnt_sp = torch.unique(sp_sel, return_inverse=True, return_counts=True)
                            f_sel = F.normalize(feat_u[m_sc], dim=-1)
                            sp_sum = torch.zeros((uniq_sp.shape[0], f_sel.shape[1]), device=device, dtype=f_sel.dtype)
                            sp_sum.index_add_(0, inv_sp, f_sel.detach())
                            sp_mean = F.normalize(sp_sum / cnt_sp.float().clamp_min(1.0).unsqueeze(1), dim=-1)
                            multi = cnt_sp[inv_sp] >= 4
                            if multi.any():
                                w_sc = w_u[m_sc][multi]
                                loss_spc = (args.ocsb_sp_consist * eff_u_scale) * (((1.0 - (f_sel[multi] * sp_mean[inv_sp[multi]]).sum(dim=-1)) * w_sc).sum() / w_sc.sum().clamp_min(1e-6))
                                sv_c = float(loss_spc.item()) / float(args.grad_accum)
                                u_loss_val += sv_c; tot_loss_val += sv_c
                                loss_u = loss_u + loss_spc

                    # Centered direction + class-axis semantic logit KL alignment (uses dec0+dec2+dec3 via z_sem_u)
                    if args.vlm_align > 0.0 and z_sem_u is not None and spu_k is not None:
                        zvl_sc = vlm_pack["sp_vlm"][sc_u_id]
                        sp_t = torch.from_numpy(spu_k).long()
                        m_in = (sp_t >= 0) & (sp_t < zvl_sc.shape[0])
                        if m_in.any():
                            zvl_k = zvl_sc[sp_t[m_in]].float().to(device)
                            m_nz = zvl_k.norm(dim=-1) > 0.1
                            if m_nz.any():
                                z3_p = z_sem_u[m_in.to(device)][m_nz]
                                zv_raw = F.normalize(zvl_k[m_nz], dim=-1)
                                zv_t = F.normalize(zv_raw - mu_vlm_dev, dim=-1) if mu_vlm_dev is not None else zv_raw
                                loss_al = (args.vlm_align * min(1.0, float(step) / 100.0)) * centered_semantic_align_loss(z3_p, zv_t, model.sem_text)
                                av = float(loss_al.item()) / float(args.grad_accum)
                                elr_loss_val += av; tot_loss_val += av
                                loss_u = loss_u + loss_al

                    if args.elr_weight > 0.0 and step > args.ema_warmup and aug_w is not None:
                        teacher.eval()
                        with torch.no_grad():
                            t_ema = F.softmax(teacher(to_batch(aug_w, device)), dim=-1)[torch.from_numpy(kidx_u).long().to(device)].detach()
                        risk_w = (1.0 - w_u[m_valid].clamp(0.0, 1.0)) if args.risk_elr else None
                        loss_elr = (args.elr_weight * eff_u_scale) * early_learning_reg_loss(lg_u[m_valid], t_ema[m_valid], weight=risk_w)
                        ev = float(loss_elr.item()) / float(args.grad_accum)
                        elr_loss_val += ev; tot_loss_val += ev
                        loss_u = loss_u + loss_elr
                    (loss_u / float(args.grad_accum)).backward()
                    del lg_u_joint, feat_u, lg_u, loss_u

        # Clean 40% D_base base-class supervision (+ centered VLM alignment when enabled)
        if args.base_replay > 0.0 and all_base_scans:
            sc_b = all_base_scans[int(rng.integers(0, len(all_base_scans)))]
            cb, colb, nrmb, raw_b, _ = load_raw_scene("train", sc_b)
            yb = np.full(raw_b.shape[0], -1, dtype=np.int32)
            for orig_id, b_idx in base_id_lut.items():
                yb[raw_b == orig_id] = b_idx
            use_b_al = (args.vlm_align > 0.0 and model.vlm_proj is not None and vlm_pack is not None and sc_b in vlm_pack["sp_vlm"])
            if use_b_al:
                sp_b_full = np.load(os.path.join(args.full_cache_dir, "train", f"{sc_b}.npz"))["sp_ids"].astype(np.int32)
                cb_v, colb_v, norb_v, yb_v, _, spb_v = voxelize_crop_with_weights(cb, colb, nrmb, yb, point_max=65536, rng=rng, center_on_fg=False, extra_ids=sp_b_full)
            else:
                cb_v, colb_v, norb_v, yb_v = base_voxelize_and_crop(cb, colb, nrmb, yb, point_max=65536, rng=rng, center_on_fg=False)
                spb_v = None
                if dbase_inst_pool is not None and args.joint_head and (rng.random() < args.dbase_mix_prob):
                    cb_v, colb_v, norb_v, yb_v = mix_novel_instances_into_dbase_crop(
                        cb_v, colb_v, norb_v, yb_v, dbase_inst_pool, num_base_head, rng, n_paste=args.dbase_mix_n,
                    )
            aug_b = apply_strong_3d_aug(cb_v, colb_v, norb_v, rng=rng)
            kidx_b = aug_b["keep_idx"]
            yb_t = torch.from_numpy(yb_v[kidx_b]).long().to(device)
            mb_base = (yb_t >= 0) & (yb_t < num_base_head) if args.joint_head else (yb_t >= 0)
            mb_mix = (yb_t >= num_base_head) if args.joint_head else torch.zeros_like(mb_base)
            mb = mb_base
            if mb_base.any() or mb_mix.any():
                if args.joint_head:
                    b_b = to_batch(aug_b, device)
                    lg_b, z_b, z_sem_b = model.forward_joint_with_sem(b_b)
                    loss_rep = lg_b.sum() * 0.0
                    if mb_base.any():
                        loss_rep = loss_rep + joint_base_supervision_loss(lg_b[mb_base], yb_t[mb_base], num_base_head, args.base_replay, focal=args.focal_base_replay, balanced_base=args.balanced_base)
                        if args.base_lovasz > 0.0:
                            loss_rep = loss_rep + args.base_lovasz * lovasz_fn(lg_b[mb_base, :num_base_head], yb_t[mb_base])
                        if ref_base_teacher is not None and args.base_kd > 0.0:
                            with torch.no_grad():
                                ref_lg, ref_zb = ref_base_teacher.forward_joint(to_batch(aug_b, device))
                            z_cos_l = (1.0 - (F.normalize(z_b[mb_base], dim=-1) * F.normalize(ref_zb[mb_base], dim=-1)).sum(dim=-1)).mean()
                            p_ref_b = F.softmax(ref_lg[mb_base, :num_base_head], dim=-1)
                            kl_b = F.kl_div(F.log_softmax(lg_b[mb_base, :num_base_head], dim=-1), p_ref_b, reduction="batchmean")
                            loss_rep = loss_rep + args.base_kd * (z_cos_l + 0.5 * kl_b)
                    if mb_mix.any() and args.dbase_mix_weight > 0.0:
                        mix_cls_l = []
                        for cid_m in torch.unique(yb_t[mb_mix]):
                            mcm = yb_t == cid_m
                            mix_cls_l.append(F.cross_entropy(lg_b[mcm], yb_t[mcm]))
                        if mix_cls_l:
                            loss_rep = loss_rep + args.dbase_mix_weight * torch.stack(mix_cls_l).mean()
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
                            loss_rep = loss_rep + (0.5 * args.vlm_align * min(1.0, float(step) / 100.0)) * centered_semantic_align_loss(z3_pb, zv_tb, model.sem_text)
                loss_rep.backward()
                bv = float(loss_rep.item())
                bg_loss_val += bv; tot_loss_val += bv
                del z_b, loss_rep

        if args.orth_head > 0.0 and num_novel > 1:
            w_slice = model.head.weight[num_base_head - 1:] if args.joint_head else model.head.weight
            loss_orth = args.orth_head * head_orthogonality_loss(w_slice)
            loss_orth.backward()
            ov = float(loss_orth.item())
            orth_loss_val += ov; tot_loss_val += ov

        if not grad_checked:
            assert sum(float(p.grad.abs().sum().item()) for p in enc_params if p.grad is not None) > 0
            assert sum(float(p.grad.abs().sum().item()) for p in dec_params if p.grad is not None) > 0
            grad_checked = True

        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        with torch.no_grad():
            if step <= args.ema_warmup:
                teacher.load_state_dict(model.state_dict())
            else:
                for tp, sp in zip(teacher.parameters(), model.parameters()):
                    tp.mul_(args.ema_decay).add_(sp, alpha=1.0 - args.ema_decay)
                for tb, sb in zip(teacher.buffers(), model.buffers()):
                    tb.copy_(sb)

        acc_tot += tot_loss_val; acc_sup += sup_loss_val; acc_u += u_loss_val
        acc_bg += bg_loss_val; acc_elr += elr_loss_val; acc_orth += orth_loss_val
        acc_cnt += 1

        if args.log_every > 0 and (step % args.log_every == 0 or step == args.steps):
            dt = time.time() - t_train_start
            sps = dt / float(step)
            eta = sps * (args.steps - step)
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if torch.cuda.is_available() else 0.0
            m_tot = acc_tot / acc_cnt; m_sup = acc_sup / acc_cnt; m_u = acc_u / acc_cnt
            m_bg = acc_bg / acc_cnt; m_elr = acc_elr / acc_cnt; m_orth = acc_orth / acc_cnt
            lr_now = opt.param_groups[0]["lr"]
            print(
                f"  [step {step:4d}/{args.steps}] loss={m_tot:.3f} (sup={m_sup:.2f} u={m_u:.2f} bg={m_bg:.2f} elr={m_elr:.2f} orth={m_orth:.3f}) "
                f"lr={lr_now:.2e} {sps:.2f}s/st ETA={eta/60:.1f}m vram={vram_gb:.1f}G",
                flush=True,
            )
            metrics_logger.log(dict(
                step=step, elapsed_sec=round(time.time() - t0, 1), lr=lr_now,
                loss=round(m_tot, 4), loss_sup=round(m_sup, 4), loss_u=round(m_u, 4),
                loss_bg=round(m_bg, 4), loss_elr=round(m_elr, 4), loss_orth=round(m_orth, 4),
                vram_gb=round(vram_gb, 2),
            ))
            acc_tot = acc_sup = acc_u = acc_bg = acc_elr = acc_orth = 0.0
            acc_cnt = 0

        if args.eval_every > 0 and step % args.eval_every == 0 and step < args.steps:
            if args.joint_head:
                res_mid, gen_mid = evaluate_generalized_full_res(teacher, val_cache, base_names, novel_names, device)
                eval_history.append(dict(step=step, **res_mid, gen=gen_mid))
                metrics_logger.log(dict(
                    step=step, val_miou=round(res_mid["mIoU"], 2), val_prec=round(res_mid["prec"], 1), val_rec=round(res_mid["rec"], 1),
                    val_miou_b=round(gen_mid["mIoU_B"], 2), val_miou_n=round(gen_mid["mIoU_N"], 2), val_miou_a=round(gen_mid["mIoU_A"], 2), val_hm=round(gen_mid["HM"], 2),
                ))
                print(
                    f"  [MID-EVAL step {step}] mIoU-B={gen_mid['mIoU_B']:.2f}% mIoU-N={gen_mid['mIoU_N']:.2f}% mIoU-A={gen_mid['mIoU_A']:.2f}% HM={gen_mid['HM']:.2f}% "
                    f"| marg={res_mid['mIoU']:.2f}% (P={res_mid['prec']:.1f}% R={res_mid['rec']:.1f}%)",
                    flush=True,
                )
            else:
                res_mid = evaluate_full_res(teacher, val_cache, novel_names, device)
                eval_history.append(dict(step=step, **res_mid))
                metrics_logger.log(dict(step=step, val_miou=round(res_mid["mIoU"], 2), val_prec=round(res_mid["prec"], 1), val_rec=round(res_mid["rec"], 1)))
                print(f"  [MID-EVAL step {step}] EMA mIoU={res_mid['mIoU']:.2f}% P={res_mid['prec']:.1f}% R={res_mid['rec']:.1f}%", flush=True)

    u_pool.shutdown(wait=False)
    gen_teacher = gen_student = None
    if args.joint_head:
        res_teacher, gen_teacher = evaluate_generalized_full_res(teacher, val_cache, base_names, novel_names, device)
        res_student, gen_student = evaluate_generalized_full_res(model, val_cache, base_names, novel_names, device)
        metrics_logger.log(dict(
            step=args.steps, val_miou=round(res_teacher["mIoU"], 2), val_prec=round(res_teacher["prec"], 1), val_rec=round(res_teacher["rec"], 1),
            val_miou_b=round(gen_teacher["mIoU_B"], 2), val_miou_n=round(gen_teacher["mIoU_N"], 2), val_miou_a=round(gen_teacher["mIoU_A"], 2), val_hm=round(gen_teacher["HM"], 2),
        ))
    else:
        res_teacher = evaluate_full_res(teacher, val_cache, novel_names, device)
        res_student = evaluate_full_res(model, val_cache, novel_names, device)
        metrics_logger.log(dict(step=args.steps, val_miou=round(res_teacher["mIoU"], 2), val_prec=round(res_teacher["prec"], 1), val_rec=round(res_teacher["rec"], 1)))
    worst3 = sorted(res_teacher["per_class_iou"].items(), key=lambda kv: kv[1])[:3]
    worst_str = " ".join(f"{k}={v:.1f}" for k, v in worst3)
    if gen_teacher is not None:
        print(
            f"[FINAL] F{args.fold} k{args.shot} {run_mode_tag} | GEN B={gen_teacher['mIoU_B']:.2f}% N={gen_teacher['mIoU_N']:.2f}% A={gen_teacher['mIoU_A']:.2f}% HM={gen_teacher['HM']:.2f}% "
            f"| EMA={res_teacher['mIoU']:.2f}% (P={res_teacher['prec']:.1f}% R={res_teacher['rec']:.1f}%) | Stu={res_student['mIoU']:.2f}% (HM={gen_student['HM']:.2f}%) | worst3: {worst_str} ({time.time()-t0:.1f}s)",
            flush=True,
        )
    else:
        print(f"[FINAL] F{args.fold} k{args.shot} {run_mode_tag} | EMA={res_teacher['mIoU']:.2f}% (P={res_teacher['prec']:.1f}% R={res_teacher['rec']:.1f}%) | Stu={res_student['mIoU']:.2f}% | worst3: {worst_str} ({time.time()-t0:.1f}s)", flush=True)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    save_args = vars(args)
    if args.oracle_mode != "none":
        save_args["vlm_mode"] = args.oracle_mode
    payload = dict(args=save_args, result=res_teacher, student_result=res_student, refresh_audits=refresh_audits, eval_history=eval_history)
    if gen_teacher is not None:
        payload["gen_result"] = gen_teacher
        payload["student_gen_result"] = gen_student
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    if args.save_ckpt:
        os.makedirs(os.path.dirname(args.save_ckpt), exist_ok=True)
        torch.save(dict(backbone=teacher.backbone.state_dict(), head=teacher.head.state_dict(), layer=args.layer, num_novel=num_novel), args.save_ckpt)


if __name__ == "__main__":
    main()
