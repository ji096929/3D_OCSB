"""ScanNet200 (12 Base / 45 Novel) official GFS-VL benchmark:
1. Extract frozen Stage-1 PTv3 (scannet200/ptv3_bk) dec0+dec2 features & geometric superpoints on all 1,201 train scenes.
2. Build Module-1 pure-3D semantic-boundary regions (strictly trained on labeled 12 Base classes, ZERO instance.npy).
3. Run bit-exact zero-training cross-dataset probe on BOTH 5-shot and 1-shot (sc200_regis_{5,1}_10.txt),
   explicitly checking:
     - P0_raw_sp_dec0    : Raw superpoint dec0 prototype (ZERO M1, ZERO dec2, ZERO whitening)
     - P2_sp_wh192       : Raw superpoint + dec0+dec2 + Base whitening A (ZERO M1 region merging!)
     - P3_m1_proto       : M1 region merging + whitening A + prototype (checks (-1,-1) tabletop over-merging risk!)
     - PX_lam1_sp_gmm    : Unified Proximal OAB + Direct Tail-GMM directly on SUPERPOINTS (no M1 merging)
     - PX_lam1_m1_oab    : Unified Proximal OAB on M1 regions (no SR)
     - PX_lam1_m1_gmm    : Unified Proximal OAB + Direct Tail-GMM on M1 regions (full unified method!)
   Strictly masks same physical room (sceneXXXX_00/_01/_02 -> sceneXXXX) in cross-scene graph S_unlab.
"""

import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from ws_ss_fs3d.core.paths import setup_sys_path

setup_sys_path()

from pointcept.datasets.preprocessing.scannet.meta_data.scannet200_constants import (  # noqa: E402
    CLASS_LABELS_200,
    CLASS_LABELS_BASE,
    CLASS_LABELS_BASE_NOVEL,
)
from pointcept.datasets.transform import CenterShift, GridSample, NormalizeColor  # noqa: E402
from ws_ss_fs3d.core.ptv3_extractor import PTv3FeatureHooks, build_ptv3_model  # noqa: E402
from ws_ss_fs3d.core.superpoints import build_geometric_superpoints, build_spatial_adjacency  # noqa: E402
from ws_ss_fs3d.core.graph_utils import compute_dbase_within_metric  # noqa: E402
from ws_ss_fs3d.core.edge_cutter import (  # noqa: E402
    build_edge_features,
    extract_sp_geom_stats,
    group_superpoints_avg_linkage,
    predict_edge_probs,
    train_boundary_cutter,
)


BASE_NAMES = list(CLASS_LABELS_BASE)
NOVEL_NAMES = [x for x in CLASS_LABELS_BASE_NOVEL if x not in CLASS_LABELS_BASE]
NUM_BASE = len(BASE_NAMES)    # 12
NUM_NOVEL = len(NOVEL_NAMES)  # 45
BASE_NAME_TO_IDX = {n: i for i, n in enumerate(BASE_NAMES)}
NOVEL_NAME_TO_IDX = {n: i for i, n in enumerate(NOVEL_NAMES)}

BASE_LUT_200 = np.full(len(CLASS_LABELS_200), -1, dtype=np.int32)
NOVEL_LUT_200 = np.full(len(CLASS_LABELS_200), -1, dtype=np.int32)
ORIG200_TO_NOVEL_IDX = {}
for _i, _name in enumerate(CLASS_LABELS_200):
    if _name in BASE_NAME_TO_IDX:
        BASE_LUT_200[_i] = BASE_NAME_TO_IDX[_name]
    elif _name in NOVEL_NAME_TO_IDX:
        NOVEL_LUT_200[_i] = NOVEL_NAME_TO_IDX[_name]
        ORIG200_TO_NOVEL_IDX[_i] = NOVEL_NAME_TO_IDX[_name]


def map_raw_sc200(seg_1d: np.ndarray, lut: np.ndarray) -> np.ndarray:
    out = np.full(seg_1d.shape, -1, dtype=np.int32)
    m = (seg_1d >= 0) & (seg_1d < lut.shape[0])
    out[m] = lut[seg_1d[m]]
    return out


def scene_to_room(scene_name: str) -> str:
    return scene_name.split("_")[0]


def _norm_sp_192(sp_d0: np.ndarray, sp_d2: np.ndarray) -> np.ndarray:
    d0 = sp_d0.astype(np.float32)
    d2 = sp_d2.astype(np.float32)
    d0 = d0 / np.maximum(np.linalg.norm(d0, axis=1, keepdims=True), 1e-6)
    d2 = d2 / np.maximum(np.linalg.norm(d2, axis=1, keepdims=True), 1e-6)
    z = np.concatenate([d0, d2], axis=1)
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-6)


@torch.no_grad()
def extract_sc200_train_cache(
    data_root: str,
    ckpt_path: str,
    cache_dir: str,
    device: torch.device,
    grid_size: float = 0.02,
    sp_voxel: float = 0.08,
    sp_normal_cos: float = 0.85,
):
    os.makedirs(cache_dir, exist_ok=True)
    split_root = os.path.join(data_root, "train")
    scenes = sorted([d for d in os.listdir(split_root) if os.path.isdir(os.path.join(split_root, d))])
    todo = [s for s in scenes if not os.path.isfile(os.path.join(cache_dir, f"{s}.npz"))]
    print(f"[EXTRACT_SC200] total={len(scenes)} cached={len(scenes)-len(todo)} todo={len(todo)}", flush=True)
    if not todo:
        return scenes

    seg_model = build_ptv3_model(ckpt_path, num_classes=NUM_BASE, device=device)
    backbone = seg_model.backbone
    backbone.eval()
    hooks = PTv3FeatureHooks(backbone)

    cs_z = CenterShift(apply_z=True)
    gs = GridSample(
        grid_size=grid_size, hash_type="fnv", mode="train",
        keys=("coord", "color", "normal"),
        return_grid_coord=True, return_inverse=True,
    )
    cs_no = CenterShift(apply_z=False)
    nc = NormalizeColor()

    t0 = time.time()
    for idx, sc in enumerate(todo, 1):
        d = os.path.join(split_root, sc)
        coord = np.load(os.path.join(d, "coord.npy")).astype(np.float32)
        color = np.load(os.path.join(d, "color.npy")).astype(np.float32)
        normal = np.load(os.path.join(d, "normal.npy")).astype(np.float32)

        dd = cs_z(dict(coord=coord.copy(), color=color.copy(), normal=normal.copy()))
        dd = gs(dd)
        inv = dd["inverse"].astype(np.int32)
        v_coord_raw = dd["coord"].astype(np.float32)
        v_color_raw = dd["color"].astype(np.float32)
        v_normal_raw = dd["normal"].astype(np.float32)

        dd_in = nc(cs_no(dict(coord=v_coord_raw.copy(), grid_coord=dd["grid_coord"], color=v_color_raw.copy(), normal=v_normal_raw.copy())))
        feat = np.concatenate([dd_in["color"], dd_in["normal"]], axis=1).astype(np.float32)

        batch = dict(
            coord=torch.from_numpy(dd_in["coord"]).to(device),
            grid_coord=torch.from_numpy(dd_in["grid_coord"]).to(device),
            feat=torch.from_numpy(feat).to(device),
            offset=torch.tensor([dd_in["coord"].shape[0]], dtype=torch.long, device=device),
        )
        _ = backbone(batch)
        d0, d2 = hooks.get_dec0_dec2()
        d0, d2 = d0.float(), d2.float()

        v_sp = build_geometric_superpoints(v_coord_raw, v_normal_raw, voxel_size=sp_voxel, normal_cos_thresh=sp_normal_cos)
        n_sp = int(v_sp.max()) + 1
        sp_sizes = np.bincount(v_sp, minlength=n_sp).astype(np.int32)

        v_sp_t = torch.from_numpy(v_sp).long().to(device)
        sp_cnt_t = torch.from_numpy(np.maximum(sp_sizes, 1)).float().to(device).unsqueeze(1)
        sp_d0 = torch.zeros((n_sp, d0.shape[1]), device=device, dtype=torch.float32)
        sp_d0.index_add_(0, v_sp_t, d0)
        sp_d0 = (sp_d0 / sp_cnt_t).cpu().numpy().astype(np.float16)

        sp_d2 = torch.zeros((n_sp, d2.shape[1]), device=device, dtype=torch.float32)
        sp_d2.index_add_(0, v_sp_t, d2)
        sp_d2 = (sp_d2 / sp_cnt_t).cpu().numpy().astype(np.float16)

        adj = build_spatial_adjacency(v_coord_raw, v_normal_raw, v_sp, radius=0.05, sub_voxel=0.03)
        es, ed = adj["edge_src"], adj["edge_dst"]
        ect, enc = adj["edge_contact"], adj["edge_normal_cos"]
        stats = extract_sp_geom_stats(v_coord_raw, v_color_raw, v_normal_raw, v_sp, n_sp)

        np.savez(
            os.path.join(cache_dir, f"{sc}.npz"),
            v_sp=v_sp.astype(np.int32),
            inverse_idx=inv,
            sp_sizes=sp_sizes,
            sp_dec0=sp_d0,
            sp_dec2=sp_d2,
            edge_src=es.astype(np.int32),
            edge_dst=ed.astype(np.int32),
            edge_contact=ect.astype(np.float32),
            edge_normal_cos=enc.astype(np.float32),
            st_cnt=stats["cnt"].astype(np.float32),
            st_cen=stats["cen"].astype(np.float32),
            st_std=stats["std"].astype(np.float32),
            st_rgb=stats["rgb"].astype(np.float32),
            st_nrm=stats["nrm"].astype(np.float32),
            st_nrm_len=stats["nrm_len"].astype(np.float32),
        )
        if idx % 200 == 0 or idx == len(todo):
            dt = time.time() - t0
            print(f"  [EXTRACT {idx:4d}/{len(todo)}] {sc} M={v_sp.shape[0]} S={n_sp} ({dt:.1f}s, {dt/idx:.2f}s/sc)", flush=True)

    hooks.close()
    del seg_model, backbone
    torch.cuda.empty_cache()
    return scenes


def build_sc200_m1_pack(
    data_root: str,
    scenes: list,
    cache_dir: str,
    pack_path: str,
    device: torch.device,
    tau_merge: float = 0.65,
    veto_min_p: float = 0.20,
) -> dict:
    if os.path.isfile(pack_path):
        print(f"[M1_SC200] Loading cached {pack_path}", flush=True)
        return torch.load(pack_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    split_root = os.path.join(data_root, "train")
    z_db_l, y_db_l = [], []
    xg_bb_l, y_bb_l, xg_bnb_l, y_bnb_l = [], [], [], []
    per_sc_meta = {}

    for sc in scenes:
        npz = np.load(os.path.join(cache_dir, f"{sc}.npz"))
        raw_seg = np.load(os.path.join(split_root, sc, "segment200.npy")).reshape(-1).astype(np.int32)
        v_sp = npz["v_sp"].astype(np.int32)
        inv = npz["inverse_idx"].astype(np.int32)
        sp_sizes = npz["sp_sizes"].astype(np.int32)
        n_sp = int(sp_sizes.shape[0])
        zs_raw = _norm_sp_192(npz["sp_dec0"], npz["sp_dec2"])

        sp_full = v_sp[inv]
        full_sizes = np.bincount(sp_full, minlength=n_sp).astype(np.int32)
        base_full = map_raw_sc200(raw_seg, BASE_LUT_200)
        sp_b_cnt = np.zeros((n_sp, NUM_BASE), dtype=np.int32)
        mb = base_full >= 0
        if mb.any():
            np.add.at(sp_b_cnt, (sp_full[mb], base_full[mb]), 1)
        best_b = sp_b_cnt.argmax(axis=1)
        best_c = sp_b_cnt[np.arange(n_sp), best_b]
        pure_b = (sp_sizes >= 4) & (best_c >= 0.6 * np.maximum(full_sizes, 1))
        sp_base = np.full(n_sp, -1, dtype=np.int32)
        sp_base[pure_b] = best_b[pure_b]
        if pure_b.any():
            z_db_l.append(zs_raw[pure_b])
            y_db_l.append(sp_base[pure_b])

        es = npz["edge_src"].astype(np.int32)
        ed = npz["edge_dst"].astype(np.int32)
        enc = npz["edge_normal_cos"].astype(np.float32)
        ect = npz["edge_contact"].astype(np.float32)
        stats = dict(
            cnt=npz["st_cnt"], cen=npz["st_cen"], std=npz["st_std"],
            rgb=npz["st_rgb"], nrm=npz["st_nrm"], nrm_len=npz["st_nrm_len"],
        )
        if es.size > 0:
            Xg, _ = build_edge_features(stats, es, ed, enc, ect)
            lu, lv = sp_base[es], sp_base[ed]
            both_b = (lu >= 0) & (lv >= 0)
            one_b = (lu >= 0) ^ (lv >= 0)
            if both_b.any():
                xg_bb_l.append(Xg[both_b])
                y_bb_l.append((lu[both_b] == lv[both_b]).astype(np.float32))
            if one_b.any():
                xg_bnb_l.append(Xg[one_b])
                y_bnb_l.append(np.zeros(int(one_b.sum()), dtype=np.float32))
        else:
            Xg = None
        per_sc_meta[sc] = (zs_raw, sp_base, sp_sizes, v_sp, es, ed, ect, Xg, stats["cnt"])

    z_db_np = np.concatenate(z_db_l, axis=0).astype(np.float32)
    y_db_np = np.concatenate(y_db_l, axis=0).astype(np.int64)
    z_db_t = F.normalize(torch.from_numpy(z_db_np).to(device), dim=-1)
    y_db_t = torch.from_numpy(y_db_np).to(device)
    A = compute_dbase_within_metric(z_db_t, y_db_t, NUM_BASE)

    X_tr = np.vstack(xg_bb_l + xg_bnb_l)
    y_tr = np.concatenate(y_bb_l + y_bnb_l)
    if X_tr.shape[0] > 300000:
        rng_e = np.random.default_rng(42)
        sel = rng_e.choice(X_tr.shape[0], size=300000, replace=False)
        X_tr, y_tr = X_tr[sel], y_tr[sel]
    cutter = train_boundary_cutter(X_tr, y_tr, device, steps=400, seed=42)
    print(f"[M1_SC200] Base_sp={z_db_np.shape[0]} edges={X_tr.shape[0]} cutter trained ({time.time()-t0:.1f}s)", flush=True)

    scenes_out = {}
    tot_sp = tot_reg = 0
    for sc in scenes:
        zs_raw, sp_base, sp_sizes, v_sp, es, ed, ect, Xg, w_cnt = per_sc_meta[sc]
        n_sp = int(sp_sizes.shape[0])
        zs_wh = F.normalize(torch.from_numpy(zs_raw).to(device) @ A, dim=-1).cpu().numpy()

        if es.size > 0 and Xg is not None:
            ps = predict_edge_probs(cutter, Xg, device)
            lu, lv = sp_base[es], sp_base[ed]
            forbid = ((lu >= 0) ^ (lv >= 0)) | ((lu >= 0) & (lv >= 0) & (lu != lv))
            ps[forbid] = 0.0
            r_sp = group_superpoints_avg_linkage(n_sp, es, ed, ps, ect, tau_merge=tau_merge, veto_min_p=veto_min_p)
        else:
            r_sp = np.arange(n_sp, dtype=np.int32)

        n_r = int(r_sp.max()) + 1
        tot_sp += n_sp
        tot_reg += n_r
        z_sum = np.zeros((n_r, 192), dtype=np.float32)
        w_eff = np.maximum(w_cnt, 1.0)[:, None]
        np.add.at(z_sum, r_sp, zs_wh * w_eff)
        z_r = z_sum / np.maximum(np.linalg.norm(z_sum, axis=1, keepdims=True), 1e-6)
        r_vox = np.bincount(r_sp[v_sp], minlength=n_r).astype(np.int32)

        r_is_base = np.full(n_r, -1, dtype=np.int16)
        b_sp_idx = np.nonzero(sp_base >= 0)[0]
        if b_sp_idx.size > 0:
            r_is_base[r_sp[b_sp_idx]] = sp_base[b_sp_idx].astype(np.int16)

        scenes_out[sc] = dict(
            r_sp=r_sp.astype(np.int32),
            z_r=z_r.astype(np.float16),
            r_vox=r_vox,
            r_base=r_is_base,
            sp_base=sp_base.astype(np.int16),
            zs_raw=zs_raw.astype(np.float16),
            sp_sizes=sp_sizes,
            v_sp=v_sp,
        )

    pack = dict(A=A.cpu(), z_db_raw=torch.from_numpy(z_db_np), y_db=torch.from_numpy(y_db_np), scenes=scenes_out)
    os.makedirs(os.path.dirname(pack_path), exist_ok=True)
    torch.save(pack, pack_path)
    print(f"[M1_SC200] Saved {pack_path} | scenes={len(scenes)} mean_sp={tot_sp/len(scenes):.1f} -> mean_reg={tot_reg/len(scenes):.1f} ({time.time()-t0:.1f}s)", flush=True)
    return pack


def load_sc200_regis(data_root: str, k_shot: int, seed: int) -> dict:
    reg_file = os.path.join(data_root, f"sc200_regis_{k_shot}_{seed}.txt")
    cls2scans = defaultdict(list)
    with open(reg_file, "r", encoding="utf-8") as f:
        for line in f.read().splitlines():
            if not line.strip():
                continue
            cid_s, rel_scan = line.split("\t")
            orig_id = int(cid_s)
            sc_name = os.path.basename(rel_scan.strip())
            n_idx = ORIG200_TO_NOVEL_IDX[orig_id]
            cls2scans[n_idx].append((orig_id, sc_name))
    assert len(cls2scans) == NUM_NOVEL, f"Expected {NUM_NOVEL}, got {len(cls2scans)}"
    return cls2scans

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/data/jinhan/data/scannet200_gfs")
    ap.add_argument("--ckpt", default="/data/jinhan/weights/scannet200_ptv3_bk/model_best.pth")
    ap.add_argument("--cache-dir", default="/data/jinhan/sc200_cache")
    ap.add_argument("--pack-path", default="/data/jinhan/sc200_packs/sc200_semgeom_t65.pt")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    scenes = extract_sc200_train_cache(args.data_root, args.ckpt, args.cache_dir, device)
    build_sc200_m1_pack(args.data_root, scenes, args.cache_dir, args.pack_path, device)


if __name__ == "__main__":
    main()
