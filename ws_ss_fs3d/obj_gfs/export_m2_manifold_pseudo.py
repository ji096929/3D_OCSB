"""Exports Split-0 full U pseudo-label .npz banks for Module 1 + Module 2:
  - Module 1: Zero-instance SemGeom_Ext_t65 pure-3D semantic-boundary regions (cached)
  - Module 2: Warm-Manifold 20-Way Symmetric Cross-Scene Mutual k-NN Region Propagation
    * Arm 1 (m2_mut20_l2bg):  l2-norm base aggregation (4/4 balanced gain)
    * Arm 2 (m2_mut20_sumbg): sum base aggregation (strictest base suppression, highest 5s)

ZERO instance.npy, ZERO 2D, ZERO ELR/EMA/Focal, ZERO extra trainable parameters.
"""

import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = "/6TB/jh/s3dis_local"
REPO = f"{ROOT}/code/3D_ObjGFS"
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from ws_ss_fs3d.core.paths import setup_sys_path, get_scannet_raw_root
setup_sys_path()
from ws_ss_fs3d.obj_gfs.manifold_prop import run_warm_manifold_mut20


def main():
    fold = int(sys.argv[1])
    shot = int(sys.argv[2])
    out_dir = sys.argv[3]
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda:0")
    t0 = time.time()

    cfg = json.load(open(f"{REPO}/ws_ss_fs3d/splits_s1/scannet20_s1_f{fold}_k{shot}.json"))
    sp_obj = cfg["splits"][0]
    u_scenes = sp_obj["unlabeled_all_scans"]
    nov_lut = {int(n): i + 1 for i, n in enumerate(cfg["novel_ids"])}

    ck = torch.load(f"{ROOT}/exp/scannet_prep/prep_f{fold}_dec0_dec2.pt", map_location="cpu", weights_only=False)
    dbp = torch.load(f"{ROOT}/exp/scannet_prep/dbase_sp_geoct_f{fold}.pt", map_location="cpu", weights_only=False)
    rc = torch.load(f"{ROOT}/exp/obj_gfs_stage1_probe/semgeom_t65_regions_f{fold}.pt", map_location="cpu", weights_only=False)
    sp_cache, u_map = ck["sp_cache"], ck["u_light_map"]
    A = rc["A"].to(dev)
    reg_scenes = rc["scenes"]
    full_sp_dir = f"{ROOT}/data/scannet_full_sp/f{fold}/train"

    z_db_raw = F.normalize(dbp["z_sp"].float(), dim=-1).to(dev)
    y_db = dbp["y_b"].long().to(dev)
    z_db = F.normalize(z_db_raw @ A, dim=-1)
    base_pools = [z_db[y_db == b] for b in range(10)]

    # Support superpoints + object centroids (strictly from support S)
    cz_sp, cz_ob = {c: [] for c in range(1, 11)}, {c: [] for c in range(1, 11)}
    by_sc = {}
    for it in sp_obj["support"]:
        by_sc.setdefault(it["scene_id"], []).append(it)
    for sc, items in by_sc.items():
        zs_raw_t, vs_t = sp_cache[sc]
        sp_full = np.load(os.path.join(full_sp_dir, f"{sc}.npz"))["sp_ids"].astype(np.int32)
        raw_seg = np.load(os.path.join(get_scannet_raw_root(), "train", sc, "segment20.npy")).astype(np.int32)
        raw_inst = np.load(os.path.join(get_scannet_raw_root(), "train", sc, "instance.npy")).astype(np.int32)
        nsp = zs_raw_t.shape[0]
        zs_wh = F.normalize(F.normalize(zs_raw_t.float(), dim=-1).to(dev) @ A, dim=-1).cpu().numpy()
        tot = np.bincount(sp_full, minlength=nsp)
        for it in items:
            oid, iid = int(it["orig_class_id"]), int(it["instance_id"])
            ni = nov_lut[oid]
            m = (raw_seg == oid) & (raw_inst == iid)
            if not m.any(): continue
            bc = np.bincount(sp_full[m], minlength=nsp)
            sel = (vs_t.numpy() > 0) & (bc >= 5) & (bc >= 0.4 * np.maximum(tot, 1))
            if not sel.any(): sel = (vs_t.numpy() > 0) & (bc > 0)
            if sel.any(): cz_sp[ni].append(torch.from_numpy(zs_wh[sel].astype(np.float32)))
            step_s = max(1, int(m.sum()) // 5000)
            z_o = zs_wh[sp_full[m][::step_s]].mean(axis=0)
            z_o = z_o / max(np.linalg.norm(z_o), 1e-6)
            cz_ob[ni].append(torch.from_numpy(z_o.astype(np.float32)))
    sup_sp_pools = [torch.cat(cz_sp[c], 0).to(dev) for c in range(1, 11)]
    sup_ob_pools = [torch.stack(cz_ob[c], 0).to(dev) for c in range(1, 11)]
    sup_mixed = [
        torch.cat([sup_sp_pools[i], sup_ob_pools[i].repeat(max(1, sup_sp_pools[i].shape[0] // sup_ob_pools[i].shape[0]), 1)], 0)
        for i in range(10)
    ]

    # Assemble cached SemGeom_t65 regions over all U scenes
    rg_z_l, rg_val_l, rg_vox_l, rg_sc_l, rg_offs = [], [], [], [], [0]
    u_ridx_list, u_vgt_list = [], []
    for si, sc in enumerate(u_scenes):
        rs = reg_scenes[sc]
        it = u_map[sc]
        r_sp = rs["r_sp"]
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
    sc_u = torch.from_numpy(np.concatenate(rg_sc_l)).to(dev)

    # Module 2: Warm-Manifold 2-Round EM + 20-Way Symmetric Cross-Scene Mutual k-NN Diffusion
    Fn, mass_gate, _, _ = run_warm_manifold_mut20(
        Z_u, val_t, sc_u, base_pools, sup_mixed,
        k_knn=20, gamma=3.0, alpha_em=0.75, alpha_final=0.80, seed=42,
    )
    with torch.no_grad():
        bg_l2 = Fn[:, :10].pow(2).sum(dim=1, keepdim=True).sqrt()
        bg_sum = Fn[:, :10].sum(dim=1, keepdim=True)
        cb_l2 = torch.cat([bg_l2, Fn[:, 10:]], dim=1).argmax(1).cpu().numpy()
        cb_sum = torch.cat([bg_sum, Fn[:, 10:]], dim=1).argmax(1).cpu().numpy()
        # Soft per-region confidence weighted by mutual-graph connectivity gate
        nov_conf = (Fn[:, 10:] * mass_gate.unsqueeze(1)).cpu().numpy()  # [N, 10]

    def save_bank(tag: str, cb: np.ndarray):
        p_u = np.where(val_np & (cb > 0), cb, -1).astype(np.int8)
        w_u = np.zeros(p_u.shape[0], dtype=np.float32)
        fg = p_u > 0
        if fg.any():
            w_u[fg] = np.clip(nov_conf[fg, p_u[fg] - 1], 0.0, 1.0).astype(np.float32)
        # Parameter-free volume damping sqrt(med / v_c) (identical to Module 1 exporter)
        cls_v = [int(vox_sizes[p_u == c].sum()) for c in range(1, 11)]
        pos_v = [v for v in cls_v if v > 0]
        med_v = float(np.median(pos_v)) if pos_v else 0.0
        if med_v > 0:
            for c, v in enumerate(cls_v, start=1):
                if v > med_v:
                    w_u[p_u == c] *= float(np.sqrt(med_v / float(v)))

        save_dict = {}
        tp = fp = gn = 0
        ptp, pfp, pfn = np.zeros(10, np.int64), np.zeros(10, np.int64), np.zeros(10, np.int64)
        for i, sc in enumerate(u_scenes):
            st, ed = rg_offs[i], rg_offs[i + 1]
            ridx = u_ridx_list[i]
            vgt = u_vgt_list[i]
            vp = p_u[st:ed][ridx].astype(np.int8)
            vw = np.clip(w_u[st:ed][ridx], 0.0, 1.0).astype(np.float16)
            save_dict[f"{sc}__p"] = vp
            save_dict[f"{sc}__w"] = vw
            kn = vgt >= 0
            gn += int((vgt > 0).sum())
            tp += int(((vp > 0) & (vp == vgt)).sum())
            fp += int(((vp > 0) & kn & (vp != vgt)).sum())
            for c in range(1, 11):
                ptp[c - 1] += int(((vp == c) & (vgt == c)).sum())
                pfp[c - 1] += int(((vp == c) & kn & (vgt != c)).sum())
                pfn[c - 1] += int(((vp != c) & (vgt == c)).sum())
        pr = 100.0 * tp / max(tp + fp, 1)
        rc = 100.0 * tp / max(gn, 1)
        f1 = 2 * pr * rc / max(pr + rc, 1e-6)
        miou = float(np.mean([100.0 * ptp[c] / max(ptp[c] + pfp[c] + pfn[c], 1) for c in range(10)]))
        mean_w = float(w_u[fg].mean()) if fg.any() else 0.0
        out_p = os.path.join(out_dir, f"{tag}_f{fold}_k{shot}.npz")
        np.savez(out_p, **save_dict)
        print(f"[EXPORT F{fold}_{shot}s {tag:14s}] P={pr:5.1f}% R={rc:5.1f}% F1={f1:5.1f} mIoU_U={miou:5.2f}% meanW={mean_w:.3f} -> {out_p} ({time.time()-t0:.1f}s)", flush=True)

    save_bank("m2_mut20_l2bg", cb_l2)
    save_bank("m2_mut20_sumbg", cb_sum)


if __name__ == "__main__":
    main()
