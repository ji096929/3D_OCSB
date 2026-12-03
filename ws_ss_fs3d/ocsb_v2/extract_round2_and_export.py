"""Round-2 Progressive Iterative Bridging: Extract Adapted Features & Export Round-2 v2 Banks.

Loads a Round-1 fine-tuned FullBackbonePTv3 checkpoint (--r1-ckpt), runs a single GPU inference
pass over D_base (40% base rooms -> adapted P_base10), Support S (adapted p_fg & clean N_c),
and Unlabeled U (adapted superpoint features z_sp), runs 3D-OCSB v2 bridging, and projects
superpoint pseudo-labels back to the exact cached voxel layout (u_light_map[sc]["v_sp"]) for
100% order-invariant alignment with train_full_ptv3_s1.py.
"""

import os
import sys
import glob
import json
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F

_BASE = os.environ.get("WS_BASE_DIR", "/6TB/jh/ws_local")
sys.path.insert(0, os.path.join(_BASE, "code/3D_OCSB_v2"))
sys.path.insert(0, os.path.join(_BASE, "code/GFS-VL"))
sys.path.insert(0, os.path.join(_BASE, "code/GFS-VL/pointcept/models/PLA"))

from pointcept.datasets.transform import GridSample, CenterShift, NormalizeColor
from ws_ss_fs3d.core.ptv3_extractor import build_ptv3_model
from ws_ss_fs3d.core.eval import map_raw_to_novel_labels
from ws_ss_fs3d.baselines.train_full_ptv3_s1 import FullBackbonePTv3, load_raw_scene
from ws_ss_fs3d.baselines.mine_u_pseudo_s1 import save_bank
from ws_ss_fs3d.ocsb_v1.ocsb_core import (
    pool_superpoints_eq1,
    compute_support_prototypes_eq2,
    build_support_negative_controls_eq8,
)
from ws_ss_fs3d.ocsb_v2.ocsb_v2_core import run_ocsb_v2, export_v2_sp_labels
from ws_ss_fs3d.ocsb_v2.export_v2_banks import audit_bank


@torch.no_grad()
def forward_scene_voxel_feat(model: FullBackbonePTv3, sc: str, device: torch.device):
    """Run deterministic GridSample + adapted FullBackbonePTv3.extract_feat on one ScanNet scene."""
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
    batch = dict(
        coord=torch.from_numpy(d["coord"].astype(np.float32)).to(device),
        grid_coord=torch.from_numpy(d["grid_coord"].astype(np.int32)).to(device),
        feat=torch.from_numpy(feat).to(device),
        offset=torch.tensor([d["coord"].shape[0]], dtype=torch.long, device=device),
    )
    z_vox = model.extract_feat(batch)  # [M, D] L2-normalized!
    n_vox = z_vox.shape[0]
    first_idx = np.zeros(n_vox, dtype=np.int32)
    first_idx[inv] = np.arange(n_full, dtype=np.int32)
    return z_vox, first_idx, raw_seg, raw_inst, n_full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, choices=[0, 1])
    ap.add_argument("--layer", required=True, choices=["dec0", "dec0_dec2"])
    ap.add_argument("--shot", type=int, required=True, choices=[1, 5])
    ap.add_argument("--split-id", type=int, default=0)
    ap.add_argument("--base-ckpt", required=True, help="Stage-1 PTv3 base ckpt (for model init)")
    ap.add_argument("--r1-ckpt", required=True, help="Round-1 fine-tuned FullBackbonePTv3 ckpt (.pth)")
    ap.add_argument("--cache-dir", required=True, help="Local cache dir containing train/{sc}.npz with sp_ids")
    ap.add_argument("--split-json", required=True)
    ap.add_argument("--prep-cache", required=True, help="Precomputed prep_f{fold}_{layer}.pt for v_sp alignment")
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--out-audit", required=True)
    ap.add_argument("--tau", type=float, default=0.15)
    ap.add_argument("--neg-quantile", type=float, default=0.999)
    ap.add_argument("--tau-bg", type=float, default=0.75)
    ap.add_argument("--bg-top-frac", type=float, default=0.0, help="If >0, keep top fraction of candidate bg superpoints")
    ap.add_argument("--r2-pt", default="", help="Optional path to cache/load extracted R2 superpoint tensors")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda:0")
    torch.manual_seed(42)
    np.random.seed(42)

    cfg = json.load(open(args.split_json, "r", encoding="utf-8"))
    novel_ids = cfg["novel_ids"]
    base_ids = cfg["base_ids"]
    num_novel = len(novel_ids)
    sp_obj = cfg["splits"][args.split_id]
    u_scans = sp_obj["unlabeled_all_scans"]
    d_base_rooms = set(cfg["d_base_rooms"])

    # Load precomputed u_light_map (gives exact n_sp and cached v_sp_old for lossless export alignment!)
    ck_prep = torch.load(args.prep_cache, map_location="cpu", weights_only=False)
    u_map = ck_prep["u_light_map"]
    del ck_prep

    # Fast path: reuse cached R2 superpoint tensors if already extracted!
    if args.r2_pt and os.path.exists(args.r2_pt):
        r2_ck = torch.load(args.r2_pt, map_location="cpu", weights_only=False)
        z_u = r2_ck["z_u"].to(device)
        val_u = r2_ck["val_u"].to(device)
        p_fg_r2 = r2_ck["p_fg_r2"].to(device)
        P10_r2 = r2_ck["P10_r2"].to(device)
        neg_r2 = {c: v.to(device) for c, v in r2_ck["neg_r2"].items()}
        u_list, gt_u_l, offsets = [], [], [0]
        for sc in u_scans:
            it = u_map[sc]
            u_list.append(it)
            gt_u_l.append(it["sp_gt"])
            offsets.append(offsets[-1] + int(it["n_sp"]))
        sp_gt_all = np.concatenate(gt_u_l, axis=0)
        print(f"[R2_CACHE_HIT] Loaded {args.r2_pt} ({time.time()-t0:.1f}s)", flush=True)
    else:
        # Build FullBackbonePTv3 and load Round-1 adapted backbone weights
        seg_model = build_ptv3_model(args.base_ckpt, num_classes=10, device=device)
        model = FullBackbonePTv3(seg_model.backbone, num_novel, layer=args.layer).to(device)
        r1_ck = torch.load(args.r1_ckpt, map_location="cpu", weights_only=False)
        model.backbone.load_state_dict(r1_ck["backbone"], strict=True)
        model.head.load_state_dict(r1_ck["head"], strict=True)
        model.eval()
        print(f"[R2_INIT] Loaded Round-1 backbone from {args.r1_ckpt} ({time.time()-t0:.1f}s)", flush=True)

        # 1. Extract adapted D_base prototypes (strictly from 40% D_base rooms!)
        scannet_train_dir = os.path.join(_BASE, "data/scannet200_gfs/train")
        base_scans = sorted([
            os.path.basename(p) for p in glob.glob(os.path.join(scannet_train_dir, "scene*"))
            if os.path.isdir(p) and os.path.basename(p).split("_")[0] in d_base_rooms
        ])
        adapt_set = set(u_scans) | set(it["scene_id"] for it in sp_obj["support"])
        assert len(set(base_scans) & adapt_set) == 0, "PROTOCOL VIOLATION: D_base overlaps D_adapt!"

        D = model.feat_dim
        base_sums = torch.zeros((len(base_ids), D), dtype=torch.float64, device=device)
        base_cnts = torch.zeros((len(base_ids),), dtype=torch.float64, device=device)
        rng = np.random.default_rng(42)
        with torch.no_grad():
            for sc in base_scans:
                z_vox, first_idx, raw_seg, _, _ = forward_scene_voxel_feat(model, sc, device)
                v_raw = raw_seg[first_idx]
                for bi, bid in enumerate(base_ids):
                    idx = np.nonzero(v_raw == bid)[0]
                    if idx.size > 0:
                        if idx.size > 400:
                            idx = rng.choice(idx, 400, replace=False)
                        z_sub = z_vox[torch.from_numpy(idx).to(device)]
                        base_sums[bi] += z_sub.double().sum(dim=0)
                        base_cnts[bi] += float(idx.size)
        P10_r2 = F.normalize((base_sums / base_cnts.clamp_min(1.0).unsqueeze(1)).float(), dim=-1)
        print(f"[R2_DBASE] Extracted adapted P10 from {len(base_scans)} D_base scans ({time.time()-t0:.1f}s)", flush=True)

        # 2. Extract adapted Support S prototypes & clean negative controls N_c
        by_sc = {}
        for it in sp_obj["support"]:
            by_sc.setdefault(it["scene_id"], []).append(it)
        z_sup_l, y_sup_l, r_sup_l, vsp_sup_l, nsp_sup_l = [], [], [], [], []
        with torch.no_grad():
            for sc, items in by_sc.items():
                z_vox, first_idx, raw_seg, raw_inst, n_full = forward_scene_voxel_feat(model, sc, device)
                sp_ids_full = np.load(os.path.join(args.cache_dir, "train", f"{sc}.npz"))["sp_ids"]
                v_sp = sp_ids_full[first_idx].astype(np.int64)
                n_sp = int(sp_ids_full.max()) + 1
                v_raw = raw_seg[first_idx]
                v_inst = raw_inst[first_idx]
                v_gt = map_raw_to_novel_labels(raw_seg, novel_ids)[first_idx]
                sup_lbl = np.full(z_vox.shape[0], -1, dtype=np.int32)
                sup_lbl[v_gt == 0] = 0
                for s_it in items:
                    cid, iid, n_idx = s_it["orig_class_id"], s_it["instance_id"], s_it["novel_idx"]
                    m = ((v_raw == cid) & (v_inst == iid)) if iid >= 0 else (v_raw == cid)
                    sup_lbl[m] = n_idx
                z_sup_l.append(z_vox)
                y_sup_l.append(torch.from_numpy(sup_lbl).to(device))
                r_sup_l.append(torch.from_numpy(v_raw.astype(np.int32)).to(device))
                vsp_sup_l.append(torch.from_numpy(v_sp).to(device))
                nsp_sup_l.append(n_sp)
            p_fg_r2 = compute_support_prototypes_eq2(z_sup_l, y_sup_l, num_novel + 1, device)[1:]
            neg_r2 = build_support_negative_controls_eq8(z_sup_l, y_sup_l, r_sup_l, vsp_sup_l, nsp_sup_l, num_novel)
        print(f"[R2_SUP] Extracted adapted support protos & N_c from {len(by_sc)} scenes ({time.time()-t0:.1f}s)", flush=True)

        # 3. Extract adapted Unlabeled U superpoint features (pooled strictly by invariant ScanNet superpoint IDs!)
        z_u_l, v_u_l, gt_u_l, u_list, offsets = [], [], [], [], [0]
        with torch.no_grad():
            for idx_sc, sc in enumerate(u_scans, 1):
                it = u_map[sc]
                n_sp = int(it["n_sp"])
                z_vox, first_idx, _, _, n_full = forward_scene_voxel_feat(model, sc, device)
                sp_ids_full = np.load(os.path.join(args.cache_dir, "train", f"{sc}.npz"))["sp_ids"]
                assert int(sp_ids_full.max()) + 1 <= n_sp, f"sp mismatch on {sc}"
                v_sp_t = torch.from_numpy(sp_ids_full[first_idx].astype(np.int64)).to(device)
                z_sp, val_sp, _ = pool_superpoints_eq1(z_vox, v_sp_t, n_sp)
                z_u_l.append(z_sp.cpu())
                v_u_l.append(val_sp.cpu())
                gt_u_l.append(it["sp_gt"])
                u_list.append(it)
                offsets.append(offsets[-1] + n_sp)
                if idx_sc % 200 == 0:
                    print(f"  [R2_U] {idx_sc}/{len(u_scans)} ({time.time()-t0:.1f}s)", flush=True)

        z_u = torch.cat(z_u_l, dim=0).to(device)
        val_u = torch.cat(v_u_l, dim=0).to(device)
        sp_gt_all = np.concatenate(gt_u_l, axis=0)

        if args.r2_pt:
            os.makedirs(os.path.dirname(args.r2_pt), exist_ok=True)
            torch.save(dict(
                z_u=z_u.cpu(), val_u=val_u.cpu(), p_fg_r2=p_fg_r2.cpu(),
                P10_r2=P10_r2.cpu(), neg_r2={c: v.cpu() for c, v in neg_r2.items()},
            ), args.r2_pt)

    # 4. Run 3D-OCSB v2 bridging on adapted Round-1 features & export scale-aligned bank
    out = run_ocsb_v2(
        z_u, val_u, p_fg_r2, P10_r2, neg_r2,
        tau=args.tau, kappa=1.0, neg_quantile=args.neg_quantile, top_k_neg=32, top_k_bridge=16,
    )
    p_sp, w_sp = export_v2_sp_labels(out, val_u, num_novel, tau_bg=args.tau_bg, bg_top_frac=args.bg_top_frac)
    aud = audit_bank(out, p_sp, sp_gt_all, u_list, offsets, args.fold, num_novel)

    os.makedirs(os.path.dirname(args.out_npz), exist_ok=True)
    preds_vox = {}
    for i, sc in enumerate(u_scans):
        off, ed = offsets[i], offsets[i + 1]
        # Map superpoint predictions back to exact cached voxel layout v_sp_old!
        vsp_old = u_list[i]["v_sp"]
        preds_vox[sc] = (p_sp[off:ed][vsp_old], w_sp[off:ed][vsp_old])
    save_bank(args.out_npz, preds_vox)

    os.makedirs(os.path.dirname(args.out_audit), exist_ok=True)
    with open(args.out_audit, "w", encoding="utf-8") as f:
        json.dump(dict(fold=args.fold, layer=args.layer, shot=args.shot, audit=aud, bank=args.out_npz), f, indent=2)
    print(
        f"[R2_EXPORT {args.layer:9s} F{args.fold} k{args.shot}] "
        f"AUC={aud['auroc']:.3f} All={aud['all_prec']:.1f}/{aud['all_rec']:.1f} F1={aud['all_f1']:.1f} "
        f"C={aud['c_prec']:.1f}/{aud['c_rec']:.1f} Bg={aud['bg_prec']:.1f}({aud['bg_pass']:.1f}%) "
        f"act={aud['active_nv']}/10 ({time.time()-t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
