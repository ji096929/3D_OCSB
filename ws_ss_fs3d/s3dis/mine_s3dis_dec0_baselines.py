"""Fast GPU dec0 offline pseudo-label miner for S3DIS (attMPTI-3D, GFS-VL 3D, SCOPE-adapted).
Uses exact same algorithms & hyperparameters as ScanNet-20 dec0 5-split baselines.
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import torch

_BASE = os.environ.get("WS_BASE_DIR", "/6TB/jh/ws_local")
sys.path.insert(0, os.path.join(_BASE, "code/3D_OCSB_v2"))

from ws_ss_fs3d.core.eval import map_raw_to_novel_labels
from ws_ss_fs3d.baselines.mine_u_pseudo_s1 import (
    train_balanced_head,
    mine_attmpti_3d,
    mine_scope_adapted,
    audit_voxel_bank,
    save_bank,
)
from ws_ss_fs3d.baselines.mine_dec0_fast import _norm_f32, build_support_from_mem, mine_gfsvl_3d_mem
from ws_ss_fs3d.s3dis.extract_s3dis_cache import sc_to_fname, load_s3dis_raw


def preload_s3dis_adapt_cache(cache_dir: str, s3dis_root: str, scene_ids: list, novel_ids: list):
    mem = {}
    for sc in scene_ids:
        npz = np.load(os.path.join(cache_dir, f"{sc_to_fname(sc)}.npz"))
        v_feat = _norm_f32(npz["voxel_dec0"])
        sp_feat = _norm_f32(npz["sp_dec0"])
        inv = npz["inverse_idx"]
        sp_ids_full = npz["sp_ids"]
        n_vox = v_feat.shape[0]
        first_idx = np.zeros(n_vox, dtype=np.int32)
        first_idx[inv] = np.arange(inv.shape[0], dtype=np.int32)
        v_sp_ids = sp_ids_full[first_idx]
        _, _, _, raw_seg, raw_inst = load_s3dis_raw(s3dis_root, sc)
        full_gt = map_raw_to_novel_labels(raw_seg, novel_ids)
        mem[sc] = dict(
            scene_id=sc,
            n_vox=n_vox,
            v_dec0=npz["voxel_dec0"],
            v_feat=v_feat,
            sp_feat=sp_feat,
            sp_sizes=npz["sp_sizes"],
            edge_src=npz["edge_src"],
            edge_dst=npz["edge_dst"],
            inv=inv,
            v_sp_ids=v_sp_ids,
            raw_seg=raw_seg.astype(np.int16),
            raw_inst=raw_inst.astype(np.int32),
            full_gt=full_gt.astype(np.int8),
            v_gt=full_gt[first_idx],
        )
    return mem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, choices=[0, 1])
    ap.add_argument("--s3dis-root", default="/nas_data/jh_ws_ss/data/s3dis")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-root", default="/nas_data/jh_ws_ss/data/ws_ss_s3dis_pseudo_dec0")
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 5])
    ap.add_argument("--splits", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()

    split_dir = os.path.join(_BASE, "code/3D_OCSB_v2/ws_ss_fs3d/splits_s1")
    device = torch.device("cuda:0")
    cfgs = {k: json.load(open(os.path.join(split_dir, f"s3dis_s1_f{args.fold}_k{k}.json"))) for k in args.shots}
    novel_ids = cfgs[args.shots[0]]["novel_ids"]
    num_novel = len(novel_ids)

    all_adapt = set()
    for cfg in cfgs.values():
        for sp_id in args.splits:
            sp_obj = cfg["splits"][sp_id]
            all_adapt.update(sp_obj["unlabeled_all_scans"])
            for it in sp_obj["support"]:
                all_adapt.add(it["scene_id"])
    all_adapt = sorted(all_adapt)
    t0 = time.time()
    mem = preload_s3dis_adapt_cache(args.cache_dir, args.s3dis_root, all_adapt, novel_ids)
    print(f"[S3DIS_MINE f{args.fold}] preloaded {len(all_adapt)} rooms ({time.time()-t0:.1f}s)", flush=True)

    for k in args.shots:
        cfg = cfgs[k]
        out_dir = os.path.join(args.out_root, f"f{args.fold}_k{k}")
        os.makedirs(out_dir, exist_ok=True)
        for sp_id in args.splits:
            sp_obj = cfg["splits"][sp_id]
            u_scenes = sp_obj["unlabeled_all_scans"]
            s_x, s_y = build_support_from_mem(mem, sp_obj, device)
            u_items = [
                dict(
                    scene_id=sc, n_vox=mem[sc]["n_vox"], sp_feat=mem[sc]["sp_feat"],
                    sp_sizes=mem[sc]["sp_sizes"], edge_src=mem[sc]["edge_src"],
                    edge_dst=mem[sc]["edge_dst"], v_sp_ids=mem[sc]["v_sp_ids"], v_gt=mem[sc]["v_gt"],
                )
                for sc in u_scenes
            ]
            s_protos = np.zeros((num_novel + 1, s_x.shape[1]), dtype=np.float32)
            for c in range(num_novel + 1):
                m = s_y == c
                if m.any():
                    p = s_x[m].mean(axis=0)
                    s_protos[c] = p / max(np.linalg.norm(p), 1e-6)
            head_s = train_balanced_head(s_x, s_y, num_novel, device, seed=42 + sp_id)
            banks = dict(
                attmpti_3d=mine_attmpti_3d(s_x, s_y, u_items, num_novel, device),
                gfsvl_3d=mine_gfsvl_3d_mem(s_x, s_y, mem, u_items, num_novel, device),
                scope_adapted=mine_scope_adapted(head_s, s_protos, u_items, num_novel, device),
            )
            sp_dir = os.path.join(out_dir, f"sp{sp_id}")
            os.makedirs(sp_dir, exist_ok=True)
            for mname, preds in banks.items():
                a = audit_voxel_bank(u_items, preds)
                save_bank(os.path.join(sp_dir, f"{mname}.npz"), preds)
                print(
                    f"  [S3DIS f{args.fold}_k{k} sp{sp_id}] {mname:14s}: Prec={a['prec']:5.2f}% Rec={a['rec']:5.2f}% "
                    f"BgPrec={a['bg_prec']:5.2f}% ActCls={a['active_cls']}/{num_novel}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
