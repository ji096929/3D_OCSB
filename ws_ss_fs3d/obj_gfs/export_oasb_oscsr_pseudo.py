"""Export Step-0 Region-Level OASB + Open-Set Absorbing CSR pseudo-label banks (.npz).

Strictly pure-3D, zero leakage, zero fold/shot branching, untouched M1 regions.
Uses the exact 2 Step-0 core hyperparameters (`delta_ood=1.0`, `tau_pi=0.45`).
"""

import argparse
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ws_ss_fs3d.core.paths import setup_sys_path, get_scannet_raw_root
setup_sys_path()
from ws_ss_fs3d.obj_gfs.oasb_oscsr import run_oasb_oscsr_probs, decode_probs_to_pseudo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-json", required=True)
    ap.add_argument("--split-id", type=int, default=0)
    ap.add_argument("--prep-cache", required=True)
    ap.add_argument("--dbase-sp-pt", required=True)
    ap.add_argument("--region-cache", required=True)
    ap.add_argument("--extra-cache", default="")
    ap.add_argument("--full-sp-dir", required=True)
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--delta-ood", type=float, default=1.0)
    ap.add_argument("--tau-pi", type=float, default=0.45)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = json.load(open(args.split_json, "r", encoding="utf-8"))
    novel_ids = cfg["novel_ids"]
    nov_lut = {int(n): i + 1 for i, n in enumerate(novel_ids)}
    sp_obj = cfg["splits"][args.split_id]
    u_scenes = sp_obj["unlabeled_all_scans"]

    ck = torch.load(args.prep_cache, map_location="cpu", weights_only=False)
    dbp = torch.load(args.dbase_sp_pt, map_location="cpu", weights_only=False)
    rc = torch.load(args.region_cache, map_location="cpu", weights_only=False)
    sp_cache = dict(ck["sp_cache"])
    u_map = dict(ck["u_light_map"])
    reg_scenes = dict(rc["scenes"])
    if args.extra_cache and os.path.isfile(args.extra_cache):
        ex = torch.load(args.extra_cache, map_location="cpu", weights_only=False)
        for k, v in ex["sp_cache"].items():
            sp_cache.setdefault(k, v)
        for k, v in ex["u_light_map"].items():
            u_map.setdefault(k, v)
        for k, v in ex["reg_scenes"].items():
            reg_scenes.setdefault(k, v)

    A = rc["A"].to(dev)
    z_db = F.normalize(F.normalize(dbp["z_sp"].float(), dim=-1).to(dev) @ A, dim=-1)
    y_db = dbp["y_b"].long().to(dev)
    base_pools = [z_db[y_db == b] for b in range(10)]

    cz_sp, cz_ob = {c: [] for c in range(1, 11)}, {c: [] for c in range(1, 11)}
    by_sc = {}
    for it in sp_obj["support"]:
        by_sc.setdefault(it["scene_id"], []).append(it)
    for sc, items in by_sc.items():
        zs_raw_t, vs_t = sp_cache[sc]
        sp_full = np.load(os.path.join(args.full_sp_dir, "train", f"{sc}.npz"))["sp_ids"].astype(np.int32)
        raw_seg = np.load(os.path.join(get_scannet_raw_root(), "train", sc, "segment20.npy")).astype(np.int32)
        raw_inst = np.load(os.path.join(get_scannet_raw_root(), "train", sc, "instance.npy")).astype(np.int32)
        nsp = zs_raw_t.shape[0]
        zs_wh = F.normalize(F.normalize(zs_raw_t.float(), dim=-1).to(dev) @ A, dim=-1).cpu().numpy()
        tot = np.bincount(sp_full, minlength=nsp)
        for it in items:
            oid, iid = int(it["orig_class_id"]), int(it["instance_id"])
            ni = nov_lut[oid]
            m = (raw_seg == oid) & (raw_inst == iid)
            if not m.any():
                continue
            bc = np.bincount(sp_full[m], minlength=nsp)
            sel = (vs_t.numpy() > 0) & (bc >= 5) & (bc >= 0.4 * np.maximum(tot, 1))
            if not sel.any():
                sel = (vs_t.numpy() > 0) & (bc > 0)
            if sel.any():
                cz_sp[ni].append(torch.from_numpy(zs_wh[sel].astype(np.float32)))
            step_s = max(1, int(m.sum()) // 5000)
            z_o = zs_wh[sp_full[m][::step_s]].mean(axis=0)
            z_o = z_o / max(np.linalg.norm(z_o), 1e-6)
            cz_ob[ni].append(torch.from_numpy(z_o.astype(np.float32)))
    sup_sp_pools = [torch.cat(cz_sp[c], 0).to(dev) for c in range(1, 11)]
    sup_ob_pools = [torch.stack(cz_ob[c], 0).to(dev) for c in range(1, 11)]
    sup_mixed = [
        torch.cat(
            [sup_sp_pools[i], sup_ob_pools[i].repeat(max(1, sup_sp_pools[i].shape[0] // sup_ob_pools[i].shape[0]), 1)],
            0,
        )
        for i in range(10)
    ]

    rg_z_l, rg_val_l, rg_vox_l, rg_sc_l, rg_offs = [], [], [], [], [0]
    u_ridx_list, u_vgt_list = [], []
    for si, sc in enumerate(u_scenes):
        rs, it = reg_scenes[sc], u_map[sc]
        r_sp = rs["r_sp"].astype(np.int32)
        z_r = rs["z_r"].astype(np.float32)
        r_vox = rs["r_vox"].astype(np.int64)
        n_r = z_r.shape[0]
        rg_z_l.append(torch.from_numpy(z_r))
        rg_val_l.append(r_vox > 0)
        rg_vox_l.append(r_vox)
        rg_sc_l.append(np.full(n_r, si, dtype=np.int32))
        rg_offs.append(rg_offs[-1] + n_r)
        u_ridx_list.append(r_sp[it["v_sp"]].astype(np.int32))
        u_vgt_list.append(it["v_gt"])

    Z_u = F.normalize(torch.cat(rg_z_l, 0).to(dev), dim=-1)
    val_np = np.concatenate(rg_val_l)
    vox_sizes = np.concatenate(rg_vox_l)
    val_t = torch.from_numpy(val_np).to(dev)
    vox_t = torch.from_numpy(vox_sizes).to(dev)
    sc_u = torch.from_numpy(np.concatenate(rg_sc_l)).to(dev)

    Fn, mass_gate = run_oasb_oscsr_probs(
        Z_u, val_t, vox_t, sc_u, base_pools, sup_mixed,
        delta_ood=args.delta_ood, tau_pi=args.tau_pi, post_prior=True,
        k_knn=20, gamma=3.0, alpha_em=0.75, alpha_final=0.80, seed=args.seed,
    )
    save_dict, diag = decode_probs_to_pseudo(
        Fn, mass_gate, val_np, vox_sizes, u_scenes, rg_offs, u_ridx_list, u_vgt_list,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out_npz)), exist_ok=True)
    np.savez(args.out_npz, **save_dict)
    print(
        f"[EXPORT OASB+OSCSR split={args.split_id}] delta_ood={args.delta_ood} tau_pi={args.tau_pi} "
        f"P={diag['prec']:.1f}% R={diag['rec']:.1f}% mIoU_U={diag['miou_u']:.2f}% -> {args.out_npz} ({time.time()-t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
