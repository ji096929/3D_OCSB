"""Extract S3DIS PTv3 (grid_size=0.04, num_classes=6) dec0/dec2 + geometric superpoint cache
and precomputed Step-0 .pt cache (P_base6, sp_cache, u_light_map) for both folds.
"""

import os
import sys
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
from ws_ss_fs3d.core.ptv3_extractor import build_ptv3_model, PTv3FeatureHooks
from ws_ss_fs3d.core.superpoints import build_geometric_superpoints, build_spatial_adjacency
from ws_ss_fs3d.core.eval import map_raw_to_novel_labels
from ws_ss_fs3d.methods.prototypes import pool_superpoints_eq1


def sc_to_fname(scene_id: str) -> str:
    return scene_id.replace("/", "__")


def load_s3dis_raw(s3dis_root: str, scene_id: str):
    d = os.path.join(s3dis_root, scene_id)
    coord = np.load(os.path.join(d, "coord.npy")).astype(np.float32)
    color = np.load(os.path.join(d, "color.npy")).astype(np.float32)
    normal = np.load(os.path.join(d, "normal.npy")).astype(np.float32)
    seg = np.load(os.path.join(d, "segment.npy")).reshape(-1).astype(np.int32)
    inst = np.load(os.path.join(d, "instance.npy")).reshape(-1).astype(np.int32)
    return coord, color, normal, seg, inst


@torch.no_grad()
def extract_one_s3dis(model, hooks, s3dis_root: str, scene_id: str, grid_size: float, device: torch.device):
    coord, color, normal, seg, inst = load_s3dis_raw(s3dis_root, scene_id)
    n_full = coord.shape[0]
    cs1 = CenterShift(apply_z=True)
    gs = GridSample(
        grid_size=grid_size, hash_type="fnv", mode="train",
        keys=("coord", "color", "normal"), return_grid_coord=True, return_inverse=True,
    )
    cs2 = CenterShift(apply_z=False)
    nc = NormalizeColor()

    data = dict(coord=coord.copy(), color=color.copy(), normal=normal.copy())
    data = nc(cs2(gs(cs1(data))))
    inverse_idx = data["inverse"].astype(np.int32)
    feat = np.concatenate([data["color"], data["normal"]], axis=1).astype(np.float32)
    batch = dict(
        coord=torch.from_numpy(data["coord"]).float().to(device),
        grid_coord=torch.from_numpy(data["grid_coord"]).long().to(device),
        feat=torch.from_numpy(feat).float().to(device),
        offset=torch.tensor([data["coord"].shape[0]], dtype=torch.long, device=device),
    )
    _ = model.backbone(batch)
    dec0_v, dec2_v = hooks.get_dec0_dec2()
    dec0_np = dec0_v.float().cpu().numpy().astype(np.float16)
    dec2_np = dec2_v.float().cpu().numpy().astype(np.float16)

    sp_ids = build_geometric_superpoints(coord, normal, voxel_size=0.08, normal_cos_thresh=0.85)
    adj = build_spatial_adjacency(coord, normal, sp_ids, radius=0.05, sub_voxel=0.03)
    num_sp = adj["num_sp"]

    sp_dec0 = np.zeros((num_sp, dec0_np.shape[1]), dtype=np.float32)
    sp_dec2 = np.zeros((num_sp, dec2_np.shape[1]), dtype=np.float32)
    chunk = 500000
    for st in range(0, n_full, chunk):
        ed = min(st + chunk, n_full)
        inv_c = inverse_idx[st:ed]
        sp_c = sp_ids[st:ed]
        np.add.at(sp_dec0, sp_c, dec0_np[inv_c].astype(np.float32))
        np.add.at(sp_dec2, sp_c, dec2_np[inv_c].astype(np.float32))
    denom = np.maximum(adj["sp_sizes"][:, None].astype(np.float32), 1.0)
    sp_dec0 = (sp_dec0 / denom).astype(np.float16)
    sp_dec2 = (sp_dec2 / denom).astype(np.float16)

    return dict(
        voxel_dec0=dec0_np,
        voxel_dec2=dec2_np,
        inverse_idx=inverse_idx,
        sp_ids=sp_ids,
        sp_dec0=sp_dec0,
        sp_dec2=sp_dec2,
        sp_sizes=adj["sp_sizes"],
        sp_normals=adj["sp_normals"].astype(np.float16),
        sp_centroids=adj["sp_centroids"].astype(np.float32),
        edge_src=adj["edge_src"],
        edge_dst=adj["edge_dst"],
        edge_contact=adj["edge_contact"],
        edge_normal_cos=adj["edge_normal_cos"].astype(np.float16),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, choices=[0, 1])
    ap.add_argument("--s3dis-root", default="/nas_data/jh_ws_ss/data/s3dis")
    ap.add_argument("--splits-dir", default="/6TB/jh/ws_local/code/3D_OCSB_v2/ws_ss_fs3d/splits_s1")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--prep-out", required=True)
    ap.add_argument("--grid-size", type=float, default=0.04)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda:0")
    cfg = json.load(open(os.path.join(args.splits_dir, f"s3dis_s1_f{args.fold}_k1.json"), "r", encoding="utf-8"))
    base_ids = cfg["base_ids"]
    novel_ids = cfg["novel_ids"]
    d_base_rooms = cfg["d_base_rooms"]
    val_rooms = cfg["query_val_scenes"]
    adapt_rooms = set()
    for sp_obj in cfg["splits"]:
        adapt_rooms.update(sp_obj["unlabeled_all_scans"])
        for it in sp_obj["support"]:
            adapt_rooms.add(it["scene_id"])
    adapt_rooms = sorted(adapt_rooms)
    all_rooms = sorted(set(d_base_rooms) | set(adapt_rooms) | set(val_rooms))

    os.makedirs(args.cache_dir, exist_ok=True)
    model = build_ptv3_model(args.ckpt, num_classes=6, device=device)
    hooks = PTv3FeatureHooks(model.backbone)

    for idx, sc in enumerate(all_rooms, 1):
        out_p = os.path.join(args.cache_dir, f"{sc_to_fname(sc)}.npz")
        if not os.path.exists(out_p):
            res = extract_one_s3dis(model, hooks, args.s3dis_root, sc, args.grid_size, device)
            np.savez(out_p, **res)
        if idx % 50 == 0 or idx == len(all_rooms):
            print(f"[S3DIS_CACHE f{args.fold}] {idx}/{len(all_rooms)} ({time.time()-t0:.1f}s)", flush=True)
    hooks.close()

    # Build Step-0 prep_s3dis_f{fold}_dec0_dec2.pt (P_base6 + sp_cache + u_light_map for all adapt rooms)
    rng = np.random.default_rng(42)
    base_feats = {b: [] for b in base_ids}
    for sc in d_base_rooms:
        npz = np.load(os.path.join(args.cache_dir, f"{sc_to_fname(sc)}.npz"))
        f0 = npz["voxel_dec0"].astype(np.float32)
        f2 = npz["voxel_dec2"].astype(np.float32)
        f0 = f0 / np.maximum(np.linalg.norm(f0, axis=1, keepdims=True), 1e-6)
        f2 = f2 / np.maximum(np.linalg.norm(f2, axis=1, keepdims=True), 1e-6)
        h = np.concatenate([f0, f2], axis=1)
        h = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-6)
        inv = npz["inverse_idx"]
        fidx = np.zeros(h.shape[0], dtype=np.int32)
        fidx[inv] = np.arange(inv.shape[0], dtype=np.int32)
        _, _, _, raw_seg, _ = load_s3dis_raw(args.s3dis_root, sc)
        v_raw = raw_seg[fidx]
        for b in base_ids:
            idx_b = np.nonzero(v_raw == b)[0]
            if idx_b.size > 0:
                if idx_b.size > 300:
                    idx_b = rng.choice(idx_b, size=300, replace=False)
                base_feats[b].append(h[idx_b])

    P_base = []
    for b in base_ids:
        arr = np.concatenate(base_feats[b], axis=0)
        p = arr.mean(axis=0)
        p = p / max(np.linalg.norm(p), 1e-6)
        P_base.append(torch.from_numpy(p.astype(np.float32)))
    P_base_t = torch.stack(P_base, dim=0)

    sp_cache = {}
    u_light_map = {}
    for sc in adapt_rooms:
        npz = np.load(os.path.join(args.cache_dir, f"{sc_to_fname(sc)}.npz"))
        f0 = npz["voxel_dec0"].astype(np.float32)
        f2 = npz["voxel_dec2"].astype(np.float32)
        f0 = f0 / np.maximum(np.linalg.norm(f0, axis=1, keepdims=True), 1e-6)
        f2 = f2 / np.maximum(np.linalg.norm(f2, axis=1, keepdims=True), 1e-6)
        h = np.concatenate([f0, f2], axis=1)
        h = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-6)
        inv = npz["inverse_idx"]
        sp_ids_full = npz["sp_ids"]
        n_sp = int(npz["sp_sizes"].shape[0])
        fidx = np.zeros(h.shape[0], dtype=np.int32)
        fidx[inv] = np.arange(inv.shape[0], dtype=np.int32)
        v_sp = sp_ids_full[fidx].astype(np.int32)
        _, _, _, raw_seg, _ = load_s3dis_raw(args.s3dis_root, sc)
        v_gt = map_raw_to_novel_labels(raw_seg, novel_ids)[fidx].astype(np.int16)
        sp_gt = np.full(n_sp, -1, dtype=np.int16)
        vg = v_gt >= 0
        if vg.any():
            cnts = np.zeros((n_sp, len(novel_ids) + 1), dtype=np.int32)
            np.add.at(cnts, (v_sp[vg], v_gt[vg]), 1)
            has = cnts.sum(axis=1) > 0
            sp_gt[has] = cnts[has].argmax(axis=1).astype(np.int16)
        z_t = torch.from_numpy(h).to(device)
        zs, vs, _ = pool_superpoints_eq1(z_t, torch.from_numpy(v_sp.astype(np.int64)).to(device), n_sp)
        sp_cache[sc] = (zs.cpu(), vs.cpu())
        u_light_map[sc] = dict(v_sp=v_sp, n_sp=n_sp, sp_gt=sp_gt, v_gt=v_gt)

    os.makedirs(os.path.dirname(args.prep_out), exist_ok=True)
    torch.save(dict(P_base10=P_base_t, sp_cache=sp_cache, u_light_map=u_light_map), args.prep_out)
    print(f"[S3DIS_PREP_OK f{args.fold}] P_base={tuple(P_base_t.shape)} adapt={len(adapt_rooms)} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
