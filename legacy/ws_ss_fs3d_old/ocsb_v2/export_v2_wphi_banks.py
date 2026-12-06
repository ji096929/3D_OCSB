"""Evaluate & Export 3D-OCSB v2 with Trained Layer-Balanced W_phi (40% D_base meta-trained).

Applies the trained BalancedResidualProjection (wphi_v2_{dec0,dec0_dec2}.pth) to raw voxel features
before Eq (1) superpoint pooling, extracts projected P_base10 from 40% D_base and projected S/U
features, runs 3D-OCSB v2 bridging, logs offline audit metrics, and exports scale-aligned .npz banks.
"""

import os
import sys
import glob
import json
import time
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F

_BASE = os.environ.get("WS_BASE_DIR", "/6TB/jh/ws_local")
sys.path.insert(0, os.path.join(_BASE, "code/3D_OCSB_v2"))

from ws_ss_fs3d.baselines.mine_u_pseudo_s1 import save_bank
from ws_ss_fs3d.ocsb_v1.ocsb_core import (
    pool_superpoints_eq1,
    compute_support_prototypes_eq2,
    build_support_negative_controls_eq8,
)
from ws_ss_fs3d.ocsb_v2.ablate_zero_train import load_base_scene_feats, load_adapt_scene
from ws_ss_fs3d.ocsb_v2.train_wphi_v2 import BalancedResidualProjection
from ws_ss_fs3d.ocsb_v2.ocsb_v2_core import run_ocsb_v2, export_v2_sp_labels
from ws_ss_fs3d.ocsb_v2.export_v2_banks import audit_bank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, choices=[0, 1])
    ap.add_argument("--layer", required=True, choices=["dec0", "dec0_dec2"])
    ap.add_argument("--wphi-ckpt", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--splits-dir", default="/6TB/jh/ws_local/code/3D_OCSB_v2/ws_ss_fs3d/splits_s1")
    ap.add_argument("--out-dir", default="/nas_data/jh_ws_ss/data/ws_ss_pseudo_ocsb_v2_wphi")
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 5])
    ap.add_argument("--split-id", type=int, default=0)
    ap.add_argument("--tau", type=float, default=0.15)
    ap.add_argument("--tau-bg", type=float, default=0.75)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda:0")
    dim = 192 if args.layer == "dec0_dec2" else 64
    proj = BalancedResidualProjection(dim).to(device)
    proj.load_state_dict(torch.load(args.wphi_ckpt, map_location=device, weights_only=False))
    proj.eval()

    cfgs = {}
    all_adapt = set()
    for k in args.shots:
        jp = os.path.join(args.splits_dir, f"scannet20_s1_f{args.fold}_k{k}.json")
        c = json.load(open(jp, "r", encoding="utf-8"))
        cfgs[k] = c
        sp = c["splits"][args.split_id]
        for sc in sp["unlabeled_all_scans"]: all_adapt.add(sc)
        for it in sp["support"]: all_adapt.add(it["scene_id"])

    cfg0 = cfgs[args.shots[0]]
    novel_ids = cfg0["novel_ids"]
    base_ids = cfg0["base_ids"]
    num_novel = len(novel_ids)

    # 1. Projected P_base10 strictly from 40% D_base
    room_set = set(cfg0["d_base_rooms"])
    all_npz = sorted(glob.glob(os.path.join(args.cache_dir, "train", "*.npz")))
    base_scans = [os.path.basename(p)[:-4] for p in all_npz if os.path.basename(p).split("_")[0] in room_set]
    assert len(set(base_scans) & all_adapt) == 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        b_res = list(ex.map(load_base_scene_feats, [(sc, args.cache_dir, base_ids, args.layer) for sc in base_scans]))
    p_base10 = []
    with torch.no_grad():
        for bid in base_ids:
            arr = np.concatenate([r[bid] for r in b_res if bid in r], axis=0)
            if arr.shape[0] > 20000:
                arr = arr[np.random.default_rng(100 + bid).choice(arr.shape[0], 20000, replace=False)]
            z_t = proj(torch.from_numpy(arr.astype(np.float32)).to(device))
            p_base10.append(F.normalize(z_t.mean(dim=0), dim=-1))
    P10 = torch.stack(p_base10, dim=0)

    # 2. Load D_adapt once and pool projected superpoints
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        mem_map = dict(ex.map(load_adapt_scene, [(sc, args.cache_dir, novel_ids, args.layer) for sc in sorted(all_adapt)]))
    sp_cache = {}
    with torch.no_grad():
        for sc, it in mem_map.items():
            z_v = proj(torch.from_numpy(it["h_vox"].astype(np.float32)).to(device))
            z_sp, val, _ = pool_superpoints_eq1(z_v, torch.from_numpy(it["v_sp"].astype(np.int64)).to(device), it["n_sp"])
            sp_cache[sc] = (z_sp.cpu(), val.cpu())

    os.makedirs(args.out_dir, exist_ok=True)
    summary = []
    for k in args.shots:
        sp = cfgs[k]["splits"][args.split_id]
        by_sc = {}
        for it in sp["support"]: by_sc.setdefault(it["scene_id"], []).append(it)
        z_sl, y_sl, r_sl, vsp_sl, nsp_sl = [], [], [], [], []
        with torch.no_grad():
            for sc, items in by_sc.items():
                it_sc = mem_map[sc]
                v_raw, v_inst, v_gt = it_sc["v_raw"], it_sc["v_inst"], it_sc["v_gt"]
                sup_lbl = np.full(it_sc["n_vox"], -1, dtype=np.int32)
                sup_lbl[v_gt == 0] = 0
                for s_it in items:
                    cid, iid, n_idx = s_it["orig_class_id"], s_it["instance_id"], s_it["novel_idx"]
                    m = ((v_raw == cid) & (v_inst == iid)) if iid >= 0 else (v_raw == cid)
                    sup_lbl[m] = n_idx
                z_sl.append(proj(torch.from_numpy(it_sc["h_vox"].astype(np.float32)).to(device)))
                y_sl.append(torch.from_numpy(sup_lbl).to(device))
                r_sl.append(torch.from_numpy(v_raw.astype(np.int32)).to(device))
                vsp_sl.append(torch.from_numpy(it_sc["v_sp"].astype(np.int64)).to(device))
                nsp_sl.append(it_sc["n_sp"])
            p_fg = compute_support_prototypes_eq2(z_sl, y_sl, num_novel + 1, device)[1:]
            neg_ctrl = build_support_negative_controls_eq8(z_sl, y_sl, r_sl, vsp_sl, nsp_sl, num_novel)

        u_scans = sp["unlabeled_all_scans"]
        z_ul, v_ul, gt_ul, u_list, offs = [], [], [], [], [0]
        for sc in u_scans:
            zs, vs = sp_cache[sc]; z_ul.append(zs); v_ul.append(vs)
            it = mem_map[sc]; u_list.append(it); gt_ul.append(it["sp_gt"]); offs.append(offs[-1] + it["n_sp"])
        z_u = torch.cat(z_ul, dim=0).to(device)
        val_u = torch.cat(v_ul, dim=0).to(device)
        sp_gt = np.concatenate(gt_ul, axis=0)

        out = run_ocsb_v2(z_u, val_u, p_fg, P10, neg_ctrl, tau=args.tau, neg_quantile=0.999, top_k_neg=32, top_k_bridge=16)
        sp_vox_sizes = np.concatenate([np.bincount(it["v_sp"], minlength=int(it["n_sp"])) for it in u_list], axis=0)
        p_sp, w_sp = export_v2_sp_labels(out, val_u, num_novel, sp_vox_sizes=sp_vox_sizes)
        aud = audit_bank(out, p_sp, sp_gt, u_list, offs, args.fold, num_novel)

        out_npz = os.path.join(args.out_dir, f"f{args.fold}_{args.layer}_k{k}_sp{args.split_id}_ocsb_v2_wphi.npz")
        preds_vox = {sc: (p_sp[offs[i]:offs[i+1]][u_list[i]["v_sp"]], w_sp[offs[i]:offs[i+1]][u_list[i]["v_sp"]]) for i, sc in enumerate(u_scans)}
        save_bank(out_npz, preds_vox)
        summary.append(dict(fold=args.fold, layer=args.layer, k=k, audit=aud, bank=out_npz))
        print(
            f"[WPHI_V2_EXPORT {args.layer:9s} F{args.fold} k{k}] "
            f"AUC={aud['auroc']:.3f} All={aud['all_prec']:.1f}/{aud['all_rec']:.1f} F1={aud['all_f1']:.1f} "
            f"C={aud['c_prec']:.1f}/{aud['c_rec']:.1f} Bg={aud['bg_prec']:.1f}({aud['bg_pass']:.1f}%) act={aud['active_nv']}/10",
            flush=True,
        )
        del z_u, val_u; torch.cuda.empty_cache()

    sum_p = os.path.join(args.out_dir, f"summary_f{args.fold}_{args.layer}.json")
    with open(sum_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[DONE] {sum_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
