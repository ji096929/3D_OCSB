"""Exports Split-0 full U pseudo-label .npz banks for clean 1-to-1 PTv3 fine-tuning check:
  - Arm A (finesp_em.npz): Fine superpoint whitened 2-round DiscEM (zero 0.72/0.40 edges, zero 12d geo, zero CSR)
  - Arm B (semgeom_t65_em.npz): Exact same whitened 2-round DiscEM on ZERO-instance SemGeom_Ext_t65 pure-3D regions

Strictly ZERO instance.npy in training the boundary cutter (uses ONLY 40% D_base segment20.npy!).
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
from ws_ss_fs3d.data.datasets import load_raw_scene
from ws_ss_fs3d.methods.bridging import (
    compute_dbase_within_metric, _fit_anchored_bn_discriminator,
)
from ws_ss_fs3d.obj_gfs.edge_cutter import (
    extract_sp_geom_stats, build_edge_features, train_boundary_cutter,
    predict_edge_probs, group_superpoints_avg_linkage,
)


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
    sp_cache, u_map = ck["sp_cache"], ck["u_light_map"]
    full_sp_dir = f"{ROOT}/data/scannet_full_sp/f{fold}/train"
    edge_dir = f"{ROOT}/data/scannet_edges"

    z_db_raw = F.normalize(dbp["z_sp"].float(), dim=-1).to(dev)
    y_db = dbp["y_b"].long().to(dev)
    A = compute_dbase_within_metric(z_db_raw, y_db, 10)
    z_db = F.normalize(z_db_raw @ A, dim=-1)
    base_pools = [z_db[y_db == b] for b in range(10)]

    # Train 100% ZERO-instance SemGeom_Ext pure-3D boundary cutter strictly from cached 40% D_base semantic edges
    db_sem = torch.load(f"{ROOT}/exp/obj_gfs_stage1_probe/db_sem_edge_cache_f{fold}_n120.pt", map_location="cpu", weights_only=False)
    X_ex_g = np.vstack([db_sem["xg_bb"], db_sem["xg_b_nb"]])
    y_ex = np.concatenate([db_sem["y_bb"], db_sem["y_b_nb"]])
    cutter = train_boundary_cutter(X_ex_g, y_ex, dev, steps=350, seed=42)

    # Load support superpoints & whole-instance centroids (strictly from support S)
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

    # Build BOTH FineSP bank and SemGeom_Ext_t65 region bank over ALL U scenes
    sp_z_l, sp_val_l, sp_vox_l, sp_offs = [], [], [], [0]
    rg_z_l, rg_val_l, rg_vox_l, rg_offs = [], [], [], [0]
    r_of_sp_map = {}
    u_vsp_list, u_vgt_list = [], []

    for sc in u_scenes:
        zs_raw_t, vs_t = sp_cache[sc]
        it = u_map[sc]
        v_sp = it["v_sp"]
        v_gt = it["v_gt"]
        nsp = int(it["n_sp"])
        u_vsp_list.append(v_sp)
        u_vgt_list.append(v_gt)

        zs_wh = F.normalize(F.normalize(zs_raw_t.float(), dim=-1).to(dev) @ A, dim=-1).cpu().numpy()
        sp_v = np.bincount(v_sp, minlength=nsp).astype(np.int64)
        val_sp = (vs_t.numpy() > 0) & (sp_v > 0)
        sp_z_l.append(torch.from_numpy(zs_wh.astype(np.float32)))
        sp_val_l.append(val_sp)
        sp_vox_l.append(sp_v)
        sp_offs.append(sp_offs[-1] + nsp)

        # SemGeom_Ext_t65 pure-3D semantic-region grouping (ZERO instance.npy!)
        ep = os.path.join(edge_dir, f"{sc}.npz")
        if os.path.isfile(ep):
            coord, color, normal, _, _ = load_raw_scene("train", sc)
            sp_full = np.load(os.path.join(full_sp_dir, f"{sc}.npz"))["sp_ids"].astype(np.int32)
            ed = np.load(ep)
            es, edst = ed["edge_src"].astype(np.int32), ed["edge_dst"].astype(np.int32)
            enc = ed["edge_normal_cos"].astype(np.float32)
            ect = ed["edge_contact"].astype(np.float32) if "edge_contact" in ed else np.ones(es.size, np.float32)
            stats = extract_sp_geom_stats(coord, color, normal, sp_full, nsp)
            Xg, _ = build_edge_features(stats, es, edst, enc, ect)
            ps = predict_edge_probs(cutter, Xg, dev)
            r_sp = group_superpoints_avg_linkage(nsp, es, edst, ps, ect, tau_merge=0.65, veto_min_p=0.20)
            w_cnt = stats["cnt"]
        else:
            r_sp = np.arange(nsp, dtype=np.int32)
            w_cnt = sp_v.astype(np.float32)
        n_r = int(r_sp.max()) + 1
        r_of_sp_map[sc] = r_sp
        z_sum = np.zeros((n_r, zs_wh.shape[1]), dtype=np.float32)
        np.add.at(z_sum, r_sp, zs_wh * np.maximum(w_cnt, 1.0)[:, None])
        z_r = z_sum / np.maximum(np.linalg.norm(z_sum, axis=1, keepdims=True), 1e-6)
        r_vox = np.bincount(r_sp[v_sp], minlength=n_r).astype(np.int64)
        val_r = r_vox > 0
        rg_z_l.append(torch.from_numpy(z_r.astype(np.float32)))
        rg_val_l.append(val_r)
        rg_vox_l.append(r_vox)
        rg_offs.append(rg_offs[-1] + n_r)

    def run_disc_em_and_save(tag, Z_u, val_np, vox_sizes, offs, sup_pools, is_reg):
        Z_dev = Z_u.to(dev)
        val_t = torch.from_numpy(val_np).to(dev)
        torch.manual_seed(42)
        W_cur, b_cur = _fit_anchored_bn_discriminator(base_pools, sup_pools, None, None, 10, 10, dev, br_frac=0.0, steps=180, bias_l2=0.20)
        for _ in range(2):
            with torch.no_grad():
                lg = 12.0 * (Z_dev @ W_cur.T) + b_cur
                qm = F.softmax(torch.cat([torch.logsumexp(lg[:, :10], 1, keepdim=True), lg[:, 10:]], 1), dim=1)
                cm = qm.argmax(1)
                bp, bw = [], []
                for c in range(1, 11):
                    ii = torch.nonzero(val_t & (cm == c) & (qm[:, c] >= 0.50), as_tuple=False).squeeze(-1)
                    if ii.numel() > 2048:
                        ii = ii[torch.argsort(qm[ii, c])[torch.linspace(0, ii.numel() - 1, 2048, device=dev).long()]]
                    bp.append(Z_dev[ii]); bw.append(qm[ii, c])
            W_cur, b_cur = _fit_anchored_bn_discriminator(base_pools, sup_pools, bp, bw, 10, 10, dev, br_frac=0.5, steps=120, w_init=W_cur, b_init=b_cur, bias_l2=0.20)
        with torch.no_grad():
            lgf = 12.0 * (Z_dev @ W_cur.T) + b_cur
            P_bar = F.softmax(torch.cat([torch.logsumexp(lgf[:, :10], 1, keepdim=True), lgf[:, 10:]], 1), dim=1)
            cb = P_bar.argmax(1).cpu().numpy()
            pb = P_bar.cpu().numpy()

        p_u = np.where(val_np & (cb > 0), cb, -1).astype(np.int8)
        w_u = np.zeros(p_u.shape[0], dtype=np.float32)
        fg = p_u > 0
        if fg.any():
            w_u[fg] = np.clip(pb[fg, p_u[fg]], 0.0, 1.0).astype(np.float32)
        # Parameter-free volume damping sqrt(med / v_c)
        cls_v = [int(vox_sizes[p_u == c].sum()) for c in range(1, 11)]
        pos_v = [v for v in cls_v if v > 0]
        med_v = float(np.median(pos_v)) if pos_v else 0.0
        if med_v > 0:
            for c, v in enumerate(cls_v, start=1):
                if v > med_v:
                    w_u[p_u == c] *= float(np.sqrt(med_v / float(v)))

        # Map back to exact voxel arrays & audit offline voxel mIoU / P / R / F1
        save_dict = {}
        tp = fp = gn = 0
        ptp, pfp, pfn = np.zeros(10, np.int64), np.zeros(10, np.int64), np.zeros(10, np.int64)
        for i, sc in enumerate(u_scenes):
            st, ed = offs[i], offs[i + 1]
            vsp = u_vsp_list[i]
            vgt = u_vgt_list[i]
            idx_u = r_of_sp_map[sc][vsp] if is_reg else vsp
            vp = p_u[st:ed][idx_u].astype(np.int8)
            vw = np.clip(w_u[st:ed][idx_u], 0.0, 1.0).astype(np.float16)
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
        out_p = os.path.join(out_dir, f"{tag}_f{fold}_k{shot}.npz")
        np.savez(out_p, **save_dict)
        print(f"[EXPORT F{fold}_{shot}s {tag:14s}] units/sc={p_u.shape[0]/len(u_scenes):5.0f} | P={pr:5.1f}% R={rc:5.1f}% F1={f1:5.1f} mIoU_U={miou:5.2f}% -> {out_p} ({time.time()-t0:.1f}s)", flush=True)

    run_disc_em_and_save("finesp_em", torch.cat(sp_z_l, 0), np.concatenate(sp_val_l), np.concatenate(sp_vox_l), sp_offs, sup_sp_pools, False)
    run_disc_em_and_save("semgeom_t65_em", torch.cat(rg_z_l, 0), np.concatenate(rg_val_l), np.concatenate(rg_vox_l), rg_offs, sup_mixed, True)


if __name__ == "__main__":
    main()
