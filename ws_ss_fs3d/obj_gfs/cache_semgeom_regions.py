"""Caches ZERO-instance SemGeom_Ext_t65 pure-3D regions for all U scenes of a fold.

Depends ONLY on fold (uses 40% D_base semantic edges & within-class whitening A;
NEVER reads instance.npy and NEVER touches novel labels). Reusable across all
Module 2 / Module 3 probes, shots, and splits.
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

from ws_ss_fs3d.core.paths import setup_sys_path
setup_sys_path()
from ws_ss_fs3d.data.datasets import load_raw_scene
from ws_ss_fs3d.methods.bridging import compute_dbase_within_metric
from ws_ss_fs3d.obj_gfs.edge_cutter import (
    extract_sp_geom_stats, build_edge_features, train_boundary_cutter,
    predict_edge_probs, group_superpoints_avg_linkage,
)


def main():
    fold = int(sys.argv[1])
    tau_merge = float(sys.argv[2]) if len(sys.argv) > 2 else 0.65
    veto_min = float(sys.argv[3]) if len(sys.argv) > 3 else 0.20
    out_p = f"{ROOT}/exp/obj_gfs_stage1_probe/semgeom_t{int(round(tau_merge*100))}_regions_f{fold}.pt"
    if os.path.isfile(out_p):
        print(f"[CACHE EXISTS] {out_p}", flush=True)
        return

    t0 = time.time()
    dev = torch.device("cuda:0")
    ck = torch.load(f"{ROOT}/exp/scannet_prep/prep_f{fold}_dec0_dec2.pt", map_location="cpu", weights_only=False)
    dbp = torch.load(f"{ROOT}/exp/scannet_prep/dbase_sp_geoct_f{fold}.pt", map_location="cpu", weights_only=False)
    sp_cache, u_map = ck["sp_cache"], ck["u_light_map"]
    full_sp_dir = f"{ROOT}/data/scannet_full_sp/f{fold}/train"
    edge_dir = f"{ROOT}/data/scannet_edges"

    z_db_raw = F.normalize(dbp["z_sp"].float(), dim=-1).to(dev)
    y_db = dbp["y_b"].long().to(dev)
    A = compute_dbase_within_metric(z_db_raw, y_db, 10)

    db_sem = torch.load(f"{ROOT}/exp/obj_gfs_stage1_probe/db_sem_edge_cache_f{fold}_n120.pt", map_location="cpu", weights_only=False)
    X_ex_g = np.vstack([db_sem["xg_bb"], db_sem["xg_b_nb"]])
    y_ex = np.concatenate([db_sem["y_bb"], db_sem["y_b_nb"]])
    cutter = train_boundary_cutter(X_ex_g, y_ex, dev, steps=350, seed=42)

    all_u_scenes = sorted(list(u_map.keys()))
    scenes_out = {}
    tot_r = 0
    for sc in all_u_scenes:
        zs_raw_t, vs_t = sp_cache[sc]
        it = u_map[sc]
        v_sp = it["v_sp"]
        nsp = int(it["n_sp"])
        zs_wh = F.normalize(F.normalize(zs_raw_t.float(), dim=-1).to(dev) @ A, dim=-1).cpu().numpy()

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
            r_sp = group_superpoints_avg_linkage(nsp, es, edst, ps, ect, tau_merge=tau_merge, veto_min_p=veto_min)
            w_cnt = stats["cnt"]
        else:
            r_sp = np.arange(nsp, dtype=np.int32)
            w_cnt = np.bincount(v_sp, minlength=nsp).astype(np.float32)

        n_r = int(r_sp.max()) + 1
        tot_r += n_r
        z_sum = np.zeros((n_r, zs_wh.shape[1]), dtype=np.float32)
        np.add.at(z_sum, r_sp, zs_wh * np.maximum(w_cnt, 1.0)[:, None])
        z_r = z_sum / np.maximum(np.linalg.norm(z_sum, axis=1, keepdims=True), 1e-6)
        r_vox = np.bincount(r_sp[v_sp], minlength=n_r).astype(np.int32)
        scenes_out[sc] = dict(
            r_sp=r_sp.astype(np.int32),
            z_r=z_r.astype(np.float16),
            r_vox=r_vox,
        )

    torch.save(dict(A=A.cpu(), tau_merge=tau_merge, veto_min=veto_min, scenes=scenes_out), out_p)
    print(f"[CACHE F{fold} DONE] scenes={len(scenes_out)} mean_reg={tot_r/len(scenes_out):.1f} -> {out_p} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
