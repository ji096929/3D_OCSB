"""Unified Full-Backbone PTv3 Trainer for S3DIS (6-way 1/5-shot, grid_size=0.04, 40:60 4-way disjoint).

Supports all 8 Table rows under identical backbone & budget (1,000 steps, effective bs=2):
  - Standard dec0 baselines (7 rows):
      s_only, fixmatch_3d, freematch_3d, attmpti_3d, gfsvl_3d, scope_adapted, oracle
  - Ours (dec0_dec2):
      ocsb_v3 (Single-stage 1,000-step + Step-350 EMA refresh + 3D-OCSB counterfactual bridging +
               clean 40% D_base Focal BG supervision + ELR + novel head orthogonality)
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

setup_sys_path()
from pointcept.datasets.transform import GridSample, CenterShift, NormalizeColor
from pointcept.models.losses.lovasz import LovaszLoss
from ws_ss_fs3d.core.ptv3_extractor import build_ptv3_model
from ws_ss_fs3d.core.eval import map_raw_to_novel_labels
from ws_ss_fs3d.core.aug3d import base_voxelize_and_crop, apply_weak_3d_aug, apply_strong_3d_aug
from ws_ss_fs3d.core.losses import (
    weighted_pointwise_ce,
    weighted_balanced_ce,
    fg_bg_decoupled_weighted_ce,
    early_learning_reg_loss,
    head_orthogonality_loss,
    base_bg_supervision_loss,
)
from ws_ss_fs3d.data.datasets import to_batch, voxelize_crop_with_weights
from ws_ss_fs3d.engine.models import FullBackbonePTv3, init_head_from_support, evaluate_full_res
from ws_ss_fs3d.methods.prototypes import (
    pool_superpoints_eq1,
    compute_support_prototypes_eq2,
    build_support_negative_controls_eq8,
)
from ws_ss_fs3d.methods.bridging import run_ocsb_bridging, export_sp_pseudo_labels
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


def preload_s3dis_val(s3dis_root: str, val_scenes: list, novel_ids: list, grid_size: float = 0.04) -> list:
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
        out.append((data["coord"].astype(np.float32), data["grid_coord"].astype(np.int32), feat, data["inverse"].astype(np.int32), full_gt.astype(np.int8)))
    return out


@torch.no_grad()
def build_s3dis_step0_ocsb(
    s3dis_root: str, cache_dir: str, prep_pt: str, sp_obj: dict, novel_ids: list,
    u_scenes: list, k_shot: int, device, fg_damp: bool = True, bg_ratio: float = 0.0,
) -> tuple:
    ck = torch.load(prep_pt, map_location="cpu", weights_only=False)
    P_base = ck["P_base10"].to(device).detach()
    sp_cache, u_map = ck["sp_cache"], ck["u_light_map"]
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
        _, _, _, raw_seg, raw_inst = load_s3dis_raw(s3dis_root, sc)
        v_raw, v_inst = raw_seg[fidx], raw_inst[fidx]
        sup_lbl = np.full(zv.shape[0], -1, dtype=np.int32)
        sup_lbl[map_raw_to_novel_labels(v_raw, novel_ids) == 0] = 0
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
        nsp_sl.append(int(npz["sp_sizes"].shape[0]))

    p_fg = compute_support_prototypes_eq2(z_sl, y_sl, num_novel + 1, device)[1:].detach()
    neg_0 = build_support_negative_controls_eq8(z_sl, y_sl, r_sl, vsp_sl, nsp_sl, num_novel)
    sub_banks = [torch.stack(cls_inst[c], dim=0) if (k_shot > 1 and len(cls_inst[c]) > 1) else p_fg[c - 1].unsqueeze(0) for c in range(1, num_novel + 1)]

    z_l, v_l, u_l, offs = [], [], [], [0]
    for sc in u_scenes:
        zs, vs = sp_cache[sc]
        z_l.append(zs); v_l.append(vs); u_l.append(u_map[sc])
        offs.append(offs[-1] + int(u_map[sc]["n_sp"]))
    z_u0, val_u0 = torch.cat(z_l, dim=0).to(device), torch.cat(v_l, dim=0).to(device)
    sp_vox0 = np.concatenate([np.bincount(it["v_sp"], minlength=int(it["n_sp"])) for it in u_l], axis=0)

    out0 = run_ocsb_bridging(z_u0, val_u0, p_fg, sub_banks, P_base, neg_0)
    p_sp0, w_sp0, role_sp0 = export_sp_pseudo_labels(out0, val_u0, num_novel, sp_vox0, beta_omit=0.5, bg_ratio=bg_ratio, abs_prob_weight=True, fg_damp=fg_damp)
    sp_bank = {sc: (p_sp0[offs[i]:offs[i + 1]].copy(), w_sp0[offs[i]:offs[i + 1]].copy(), role_sp0[offs[i]:offs[i + 1]].copy()) for i, sc in enumerate(u_scenes)}
    return sp_bank, u_map


@torch.no_grad()
def refresh_s3dis_ocsb(
    teacher: FullBackbonePTv3, s3dis_root: str, cache_dir: str, base_rooms: list, base_ids: list,
    sp_obj: dict, novel_ids: list, u_scenes: list, u_map: dict, k_shot: int, device,
    grid_size: float = 0.04, fg_damp: bool = True, bg_ratio: float = 0.0,
) -> dict:
    teacher.eval()
    num_novel = len(novel_ids)
    cs1 = CenterShift(apply_z=True)
    gs = GridSample(grid_size=grid_size, hash_type="fnv", mode="train", keys=("coord", "color", "normal"), return_grid_coord=True, return_inverse=True)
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
    for sc in base_rooms:
        z_vox, fidx, raw_seg, _ = extract_sc(sc)
        v_raw = raw_seg[fidx]
        for bi, bid in enumerate(base_ids):
            idx = np.nonzero(v_raw == bid)[0]
            if idx.size > 0:
                base_sums[bi] += z_vox[torch.from_numpy(idx).to(device)].double().sum(dim=0)
                base_cnts[bi] += float(idx.size)
    P_base = F.normalize((base_sums / base_cnts.clamp_min(1.0).unsqueeze(1)).float(), dim=-1)

    by_sc = {}
    for it in sp_obj["support"]:
        by_sc.setdefault(it["scene_id"], []).append(it)
    z_sl, y_sl, r_sl, vsp_sl, nsp_sl = [], [], [], [], []
    cls_inst = {c: [] for c in range(1, num_novel + 1)}
    for sc in sorted(by_sc.keys()):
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
                cls_inst[n_idx].append(F.normalize(z_vox[torch.from_numpy(np.nonzero(m)[0]).to(device)].mean(dim=0), dim=-1))
        z_sl.append(z_vox); y_sl.append(torch.from_numpy(sup_lbl).to(device)); r_sl.append(torch.from_numpy(v_raw.astype(np.int32)).to(device))
        vsp_sl.append(torch.from_numpy(v_sp).to(device)); nsp_sl.append(int(npz["sp_sizes"].shape[0]))
    p_fg = compute_support_prototypes_eq2(z_sl, y_sl, num_novel + 1, device)[1:]
    neg_ctrl = build_support_negative_controls_eq8(z_sl, y_sl, r_sl, vsp_sl, nsp_sl, num_novel)
    sub_banks = [torch.stack(cls_inst[c], dim=0) if (k_shot > 1 and len(cls_inst[c]) > 1) else p_fg[c - 1].unsqueeze(0) for c in range(1, num_novel + 1)]

    z_l, v_l, u_l, offs = [], [], [], [0]
    for sc in u_scenes:
        z_vox, fidx, _, _ = extract_sc(sc)
        npz = np.load(os.path.join(cache_dir, f"{sc_to_fname(sc)}.npz"))
        n_sp = int(u_map[sc]["n_sp"])
        zs, vs, _ = pool_superpoints_eq1(z_vox, torch.from_numpy(npz["sp_ids"][fidx].astype(np.int64)).to(device), n_sp)
        z_l.append(zs.cpu()); v_l.append(vs.cpu()); u_l.append(u_map[sc])
        offs.append(offs[-1] + n_sp)
    z_u, val_u = torch.cat(z_l, dim=0).to(device), torch.cat(v_l, dim=0).to(device)
    sp_vox = np.concatenate([np.bincount(it["v_sp"], minlength=int(it["n_sp"])) for it in u_l], axis=0)

    out = run_ocsb_bridging(z_u, val_u, p_fg, sub_banks, P_base, neg_ctrl)
    p_sp, w_sp, role_sp = export_sp_pseudo_labels(out, val_u, num_novel, sp_vox, beta_omit=0.5, bg_ratio=bg_ratio, abs_prob_weight=True, fg_damp=fg_damp)
    return {sc: (p_sp[offs[i]:offs[i + 1]].copy(), w_sp[offs[i]:offs[i + 1]].copy(), role_sp[offs[i]:offs[i + 1]].copy()) for i, sc in enumerate(u_scenes)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["s_only", "fixmatch_3d", "freematch_3d", "attmpti_3d", "gfsvl_3d", "scope_adapted", "oracle", "ocsb_v3"])
    ap.add_argument("--fold", type=int, required=True, choices=[0, 1])
    ap.add_argument("--shot", type=int, required=True, choices=[1, 5])
    ap.add_argument("--split-id", type=int, required=True)
    ap.add_argument("--s3dis-root", required=True)
    ap.add_argument("--split-json", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--prep-pt", default="")
    ap.add_argument("--pseudo-dir", default="")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--grid-size", type=float, default=0.04)
    ap.add_argument("--no-fg-damp", action="store_true")
    ap.add_argument("--refresh-steps", type=int, nargs="*", default=[350])
    ap.add_argument("--base-replay", type=float, default=0.5)
    ap.add_argument("--focal-base-replay", action="store_true")
    ap.add_argument("--bg-ratio", type=float, default=0.0)
    ap.add_argument("--u-weight", type=float, default=0.25)
    ap.add_argument("--elr-weight", type=float, default=1.0)
    ap.add_argument("--orth-head", type=float, default=0.2)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    layer = "dec0_dec2" if args.method == "ocsb_v3" else "dec0"
    cfg = json.load(open(args.split_json, "r", encoding="utf-8"))
    novel_ids, novel_names, base_ids = cfg["novel_ids"], cfg["novel_names"], cfg["base_ids"]
    num_novel = len(novel_ids)
    sp_obj = cfg["splits"][args.split_id]
    u_scenes, d_base_rooms, val_scenes = sp_obj["unlabeled_all_scans"], cfg["d_base_rooms"], cfg["query_val_scenes"]
    device = torch.device("cuda:0")

    seed = 1000 + args.split_id
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)

    sup_scenes = prepare_s3dis_support(args.s3dis_root, sp_obj, novel_ids)
    val_cache = preload_s3dis_val(args.s3dis_root, val_scenes, novel_ids, grid_size=args.grid_size)

    model = FullBackbonePTv3(build_ptv3_model(args.ckpt, num_classes=6, device=device).backbone, num_novel, layer=layer).to(device)
    init_head_from_support(model, sup_scenes, num_novel, device, rng)

    is_online = args.method in ("fixmatch_3d", "freematch_3d")
    teacher = None
    if is_online or args.method == "ocsb_v3":
        teacher = FullBackbonePTv3(build_ptv3_model(args.ckpt, num_classes=6, device=device).backbone, num_novel, layer=layer).to(device)
        teacher.load_state_dict(model.state_dict())
        for p in teacher.parameters():
            p.requires_grad = False
        teacher.eval()

    enc_params, dec_params, head_params = [], [], list(model.head.parameters())
    base_aux_head = torch.nn.Linear(model.feat_dim, len(base_ids)).to(device) if (args.method == "ocsb_v3" and args.base_replay > 0.0) else None
    if base_aux_head is not None:
        head_params.extend(list(base_aux_head.parameters()))
    base_id_lut = {int(b): idx for idx, b in enumerate(base_ids)}
    for name, p in model.backbone.named_parameters():
        p.requires_grad = True
        (dec_params if name.startswith("dec.") else enc_params).append(p)
    opt = torch.optim.AdamW([
        dict(params=enc_params, lr=1e-4, weight_decay=1e-2),
        dict(params=dec_params, lr=3e-4, weight_decay=1e-2),
        dict(params=head_params, lr=3e-3, weight_decay=1e-3),
    ])
    warmup = max(10, int(0.05 * args.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: (st + 1) / warmup if st < warmup else 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * (st - warmup) / max(1, args.steps - warmup))))
    lovasz_fn = LovaszLoss(mode="multiclass", ignore_index=-1)

    bank_npz, sp_bank, u_map = None, None, None
    if args.method in ("attmpti_3d", "gfsvl_3d", "scope_adapted"):
        bank_npz = np.load(os.path.join(args.pseudo_dir, f"s3dis_f{args.fold}_k{args.shot}_sp{args.split_id}_{args.method}.npz"))
    elif args.method == "ocsb_v3":
        sp_bank, u_map = build_s3dis_step0_ocsb(args.s3dis_root, args.cache_dir, args.prep_pt, sp_obj, novel_ids, u_scenes, args.shot, device, fg_damp=(not args.no_fg_damp), bg_ratio=args.bg_ratio)

    fm_tau, fm_p = 0.85, np.full(num_novel + 1, 1.0 / (num_novel + 1), dtype=np.float64)
    u_order, u_ptr, refresh_set = rng.permutation(len(u_scenes)), 0, set(args.refresh_steps)

    for step in range(1, args.steps + 1):
        if args.method == "ocsb_v3" and step in refresh_set:
            sp_bank = refresh_s3dis_ocsb(teacher, args.s3dis_root, args.cache_dir, d_base_rooms, base_ids, sp_obj, novel_ids, u_scenes, u_map, args.shot, device, grid_size=args.grid_size, fg_damp=(not args.no_fg_damp), bg_ratio=args.bg_ratio)

        model.train()
        opt.zero_grad(set_to_none=True)
        ramp = min(1.0, float(step) / 100.0)
        eff_u = (0.0 if step <= 200 else 0.5 * min(1.0, (step - 200) / 100.0)) if is_online else (0.0 if args.method == "s_only" else (1.0 if args.method == "oracle" else args.u_weight * ramp))

        for _ in range(args.grad_accum):
            sc_s = sup_scenes[int(rng.integers(0, len(sup_scenes)))]
            cs_v, cols_v, nors_v, lbls_v = base_voxelize_and_crop(sc_s["coord"], sc_s["color"], sc_s["normal"], sc_s["lbl"], grid_size=args.grid_size, point_max=65536, rng=rng, center_on_fg=True)
            aug_s = apply_strong_3d_aug(cs_v, cols_v, nors_v, grid_size=args.grid_size, rng=rng)
            y_s = torch.from_numpy(lbls_v[aug_s["keep_idx"]]).long().to(device)
            lg_s = model(to_batch(aug_s, device))
            loss_s = weighted_balanced_ce(lg_s, y_s, torch.ones_like(y_s, dtype=torch.float32), num_novel) + (0.5 * lovasz_fn(lg_s, y_s) if (y_s > 0).any() else 0.0)
            (loss_s / float(args.grad_accum)).backward()
            del lg_s, loss_s

            if eff_u > 0.0:
                if u_ptr >= len(u_order):
                    u_order, u_ptr = rng.permutation(len(u_scenes)), 0
                sc_u = u_scenes[int(u_order[u_ptr])]; u_ptr += 1
                c_u, col_u, nrm_u, raw_seg_u, _ = load_s3dis_raw(args.s3dis_root, sc_u)
                if args.method == "oracle":
                    cu_v, colu_v, noru_v, lblu_v = base_voxelize_and_crop(c_u, col_u, nrm_u, map_raw_to_novel_labels(raw_seg_u, novel_ids), grid_size=args.grid_size, point_max=65536, rng=rng, center_on_fg=False)
                    aug_st = apply_strong_3d_aug(cu_v, colu_v, noru_v, grid_size=args.grid_size, rng=rng)
                    y_u = torch.from_numpy(lblu_v[aug_st["keep_idx"]]).long().to(device)
                    lg_u = model(to_batch(aug_st, device))
                    loss_u = eff_u * (weighted_balanced_ce(lg_u, y_u, torch.ones_like(y_u, dtype=torch.float32), num_novel) + (0.5 * lovasz_fn(lg_u, y_u) if (y_u > 0).any() else 0.0))
                    (loss_u / float(args.grad_accum)).backward(); del lg_u, loss_u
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
                        ((eff_u * weighted_pointwise_ce(model(to_batch(aug_st, device)), y_u, w_u)) / float(args.grad_accum)).backward()
                elif args.method == "ocsb_v3":
                    inv = np.load(os.path.join(args.cache_dir, f"{sc_to_fname(sc_u)}.npz"))["inverse_idx"]
                    vsp = u_map[sc_u]["v_sp"]
                    p_sp_sc, w_sp_sc, _ = sp_bank[sc_u]
                    cu_v, colu_v, noru_v, lblu_v, wu_v = voxelize_crop_with_weights(c_u, col_u, nrm_u, p_sp_sc.astype(np.int32)[vsp][inv], w_sp_sc[vsp][inv].astype(np.float32), grid_size=args.grid_size, point_max=65536, rng=rng, center_on_fg=False)
                    aug_st = apply_strong_3d_aug(cu_v, colu_v, noru_v, grid_size=args.grid_size, rng=rng)
                    aug_w = apply_weak_3d_aug(cu_v, colu_v, noru_v, grid_size=args.grid_size, rng=rng) if args.elr_weight > 0.0 else None
                    kidx = aug_st["keep_idx"]
                    y_u = torch.from_numpy(lblu_v[kidx]).long().to(device)
                    w_u = torch.from_numpy(wu_v[kidx]).float().to(device)
                    m_valid = (y_u >= 0) & (w_u > 0)
                    if m_valid.any():
                        lg_u = model(to_batch(aug_st, device))
                        loss_u = eff_u * fg_bg_decoupled_weighted_ce(lg_u, y_u, w_u)
                        if args.elr_weight > 0.0 and step > 100 and aug_w is not None:
                            teacher.eval()
                            with torch.no_grad():
                                t_ema = F.softmax(teacher(to_batch(aug_w, device)), dim=-1)[torch.from_numpy(kidx).long().to(device)].detach()
                            loss_u = loss_u + (args.elr_weight * eff_u) * early_learning_reg_loss(lg_u[m_valid], t_ema[m_valid])
                        (loss_u / float(args.grad_accum)).backward(); del lg_u, loss_u
                else:
                    inv = np.load(os.path.join(args.cache_dir, f"{sc_to_fname(sc_u)}.npz"))["inverse_idx"]
                    cu_v, colu_v, noru_v, lblu_v, wu_v = voxelize_crop_with_weights(c_u, col_u, nrm_u, bank_npz[f"{sc_u}__p"].astype(np.int32)[inv], (bank_npz[f"{sc_u}__w"].astype(np.float32) / 255.0)[inv], grid_size=args.grid_size, point_max=65536, rng=rng, center_on_fg=False)
                    aug_st = apply_strong_3d_aug(cu_v, colu_v, noru_v, grid_size=args.grid_size, rng=rng)
                    kidx = aug_st["keep_idx"]
                    y_u, w_u = torch.from_numpy(lblu_v[kidx]).long().to(device), torch.from_numpy(wu_v[kidx]).float().to(device)
                    if ((y_u >= 0) & (w_u > 0)).any():
                        ((eff_u * weighted_pointwise_ce(model(to_batch(aug_st, device)), y_u, w_u)) / float(args.grad_accum)).backward()

        if args.method == "ocsb_v3" and args.base_replay > 0.0 and d_base_rooms:
            cb, colb, nrmb, raw_b, _ = load_s3dis_raw(args.s3dis_root, d_base_rooms[int(rng.integers(0, len(d_base_rooms)))])
            yb = np.full(raw_b.shape[0], -1, dtype=np.int32)
            for orig_id, b_idx in base_id_lut.items():
                yb[raw_b == orig_id] = b_idx
            cb_v, colb_v, norb_v, yb_v = base_voxelize_and_crop(cb, colb, nrmb, yb, grid_size=args.grid_size, point_max=65536, rng=rng, center_on_fg=False)
            aug_b = apply_strong_3d_aug(cb_v, colb_v, norb_v, grid_size=args.grid_size, rng=rng)
            yb_t = torch.from_numpy(yb_v[aug_b["keep_idx"]]).long().to(device)
            mb = yb_t >= 0
            if mb.any():
                z_b = model.extract_feat(to_batch(aug_b, device))
                base_bg_supervision_loss(model.head(z_b[mb]), base_aux_head(z_b[mb]), yb_t[mb], args.base_replay, focal=args.focal_base_replay).backward()
                del z_b

        if args.method == "ocsb_v3" and args.orth_head > 0.0 and num_novel > 1:
            (args.orth_head * head_orthogonality_loss(model.head.weight)).backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step(); sched.step()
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
