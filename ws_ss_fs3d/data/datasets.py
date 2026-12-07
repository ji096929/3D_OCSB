"""Unified scene loading, voxel cropping, and support/val preparation for ScanNet-20."""

import os
import numpy as np
import torch

from ws_ss_fs3d.core.paths import get_scannet_raw_root, setup_sys_path
from ws_ss_fs3d.core.eval import map_raw_to_novel_labels, map_raw_to_generalized_labels

setup_sys_path()
from pointcept.datasets.transform import GridSample, CenterShift, NormalizeColor


def load_scannet_labels(split_dir: str, scene_id: str) -> tuple:
    p = os.path.join(get_scannet_raw_root(), split_dir, scene_id)
    seg = np.load(os.path.join(p, "segment20.npy")).reshape(-1)
    inst = np.load(os.path.join(p, "instance.npy")).reshape(-1)
    return seg, inst


def load_raw_scene(split_dir: str, scene_id: str) -> tuple:
    p = os.path.join(get_scannet_raw_root(), split_dir, scene_id)
    coord = np.load(os.path.join(p, "coord.npy")).astype(np.float32)
    color = np.load(os.path.join(p, "color.npy")).astype(np.float32)
    normal = np.load(os.path.join(p, "normal.npy")).astype(np.float32)
    seg, inst = load_scannet_labels(split_dir, scene_id)
    return coord, color, normal, seg, inst


def extract_raw_voxel_feat(npz, layer: str) -> np.ndarray:
    """Returns unnormalized voxel features for dec0 (64d), dec2 (128d), or dec0_dec2 (192d)."""
    if layer == "dec0":
        return npz["voxel_dec0"].astype(np.float16)
    if layer == "dec2":
        return npz["voxel_dec2"].astype(np.float16)
    if layer == "dec0_dec2":
        return np.concatenate([npz["voxel_dec0"].astype(np.float16), npz["voxel_dec2"].astype(np.float16)], axis=1)
    raise ValueError(f"Unsupported layer: {layer}")


def load_adapt_scene(args_tuple: tuple) -> tuple:
    """Loads pre-extracted voxel features + superpoint IDs + ground-truth audit labels for a ScanNet train scene."""
    sc, cache_dir, novel_ids, layer = args_tuple
    npz = np.load(os.path.join(cache_dir, "train", f"{sc}.npz"))
    h_vox = extract_raw_voxel_feat(npz, layer)
    inv = npz["inverse_idx"]
    sp_ids_full = npz["sp_ids"]
    n_vox = h_vox.shape[0]
    n_sp = int(npz["sp_sizes"].shape[0])
    first_idx = np.zeros(n_vox, dtype=np.int32)
    first_idx[inv] = np.arange(inv.shape[0], dtype=np.int32)
    v_sp = sp_ids_full[first_idx].astype(np.int32)

    raw_seg, raw_inst = load_scannet_labels("train", sc)
    full_gt = map_raw_to_novel_labels(raw_seg, novel_ids)
    v_raw = raw_seg[first_idx].astype(np.int16)
    v_inst = raw_inst[first_idx].astype(np.int32)
    v_gt = full_gt[first_idx].astype(np.int16)

    sp_gt = np.full(n_sp, -1, dtype=np.int16)
    valid_gt = v_gt >= 0
    if valid_gt.any():
        cnts = np.zeros((n_sp, len(novel_ids) + 1), dtype=np.int32)
        np.add.at(cnts, (v_sp[valid_gt], v_gt[valid_gt]), 1)
        has = cnts.sum(axis=1) > 0
        sp_gt[has] = cnts[has].argmax(axis=1).astype(np.int16)

    return sc, dict(
        scene_id=sc, n_vox=n_vox, n_sp=n_sp, h_vox=h_vox, v_sp=v_sp,
        v_raw=v_raw, v_inst=v_inst, v_gt=v_gt, sp_gt=sp_gt,
    )


def to_batch(aug_dict: dict, device: torch.device) -> dict:
    c = torch.from_numpy(aug_dict["coord"]).to(device)
    return dict(
        coord=c,
        grid_coord=torch.from_numpy(aug_dict["grid_coord"]).to(device),
        feat=torch.from_numpy(aug_dict["feat"]).to(device),
        offset=torch.tensor([c.shape[0]], dtype=torch.long, device=device),
    )


def voxelize_crop_with_weights(
    coord: np.ndarray,
    color: np.ndarray,
    normal: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray = None,
    grid_size: float = 0.02,
    point_max: int = 65536,
    rng: np.random.Generator = None,
    center_on_fg: bool = False,
    extra_ids: np.ndarray = None,
) -> tuple:
    """Canonical voxelization + SphereCrop tracking labels, per-point weights, and optional extra IDs (e.g. sp_ids)."""
    if rng is None:
        rng = np.random.default_rng()
    coord = coord.astype(np.float32)
    coord = coord - coord.mean(axis=0, keepdims=True)
    vc = np.floor((coord - coord.min(axis=0)) / grid_size).astype(np.int64)
    dims = vc.max(axis=0) + 2
    keys = vc[:, 0] * (dims[1] * dims[2]) + vc[:, 1] * dims[2] + vc[:, 2]
    _, uniq_idx = np.unique(keys, return_index=True)

    c_v = coord[uniq_idx]
    col_v = color[uniq_idx].astype(np.float32)
    nor_v = normal[uniq_idx].astype(np.float32)
    lbl_v = labels[uniq_idx].copy()
    w_v = weights[uniq_idx].copy() if weights is not None else np.ones(c_v.shape[0], dtype=np.float32)
    ext_v = extra_ids[uniq_idx].copy() if extra_ids is not None else None

    if c_v.shape[0] > point_max:
        if center_on_fg and (lbl_v > 0).any():
            fg_idx = np.nonzero(lbl_v > 0)[0]
            anchor = c_v[fg_idx[int(rng.integers(0, fg_idx.size))]]
        else:
            anchor = c_v[int(rng.integers(0, c_v.shape[0]))]
        dist2 = ((c_v - anchor) ** 2).sum(axis=1)
        keep = np.argpartition(dist2, point_max)[:point_max]
        c_v, col_v, nor_v, lbl_v, w_v = c_v[keep], col_v[keep], nor_v[keep], lbl_v[keep], w_v[keep]
        if ext_v is not None:
            ext_v = ext_v[keep]
    if extra_ids is not None:
        return c_v, col_v, nor_v, lbl_v, w_v, ext_v
    return c_v, col_v, nor_v, lbl_v, w_v


def prepare_support_scenes(split_obj: dict, novel_ids: list) -> list:
    by_scene = {}
    for it in split_obj["support"]:
        by_scene.setdefault(it["scene_id"], []).append(it)
    out = []
    for sc, items in by_scene.items():
        coord, color, normal, raw_seg, raw_inst = load_raw_scene("train", sc)
        full_gt = map_raw_to_novel_labels(raw_seg, novel_ids)
        sup_lbl = np.full(raw_seg.shape[0], -1, dtype=np.int32)
        sup_lbl[full_gt == 0] = 0
        for it in items:
            cid, iid, n_idx = it["orig_class_id"], it["instance_id"], it["novel_idx"]
            m = ((raw_seg == cid) & (raw_inst == iid)) if iid >= 0 else (raw_seg == cid)
            sup_lbl[m] = n_idx
        out.append(dict(scene_id=sc, coord=coord, color=color, normal=normal, lbl=sup_lbl))
    return out


def preload_val_scenes(val_scenes: list, novel_ids: list, grid_size: float = 0.02, base_ids: list = None) -> list:
    """Pre-voxelizes official validation scenes into CPU RAM for fast exact full-resolution evaluation."""
    cs1 = CenterShift(apply_z=True)
    gs = GridSample(
        grid_size=grid_size, hash_type="fnv", mode="train",
        keys=("coord", "color", "normal"), return_grid_coord=True, return_inverse=True,
    )
    cs2 = CenterShift(apply_z=False)
    nc = NormalizeColor()
    out = []
    for sc in val_scenes:
        coord, color, normal, raw_seg, _ = load_raw_scene("val", sc)
        d = nc(cs2(gs(cs1(dict(coord=coord.copy(), color=color.copy(), normal=normal.copy())))))
        feat = np.concatenate([d["color"], d["normal"]], axis=1).astype(np.float32)
        full_gt = map_raw_to_novel_labels(raw_seg, novel_ids).astype(np.int8)
        if base_ids is not None:
            full_gen_gt = map_raw_to_generalized_labels(raw_seg, base_ids, novel_ids).astype(np.int8)
            out.append((d["coord"].astype(np.float32), d["grid_coord"].astype(np.int32), feat, d["inverse"].astype(np.int32), full_gt, full_gen_gt))
        else:
            out.append((d["coord"].astype(np.float32), d["grid_coord"].astype(np.int32), feat, d["inverse"].astype(np.int32), full_gt))
    return out


def extract_compact_support_instances(
    sup_scenes: list,
    num_novel: int,
    grid_size: float = 0.02,
    min_vox: int = 25,
    max_vox: int = 6000,
    skip_classes: set = None,
    include_height: bool = False,
) -> dict:
    """Extracts compact clean Support S novel object instances for contextual mixing into U or D_base crops."""
    inst_by_cls = {c: [] for c in range(1, num_novel + 1)}
    skip_set = skip_classes or set()
    for sc in sup_scenes:
        coord, color, normal, lbl = sc["coord"], sc["color"], sc["normal"], sc["lbl"]
        z_floor_sc = float(np.percentile(coord[:, 2], 2)) if coord.shape[0] > 0 else 0.0
        for c in range(1, num_novel + 1):
            if c in skip_set:
                continue
            m = lbl == c
            if int(m.sum()) < min_vox:
                continue
            c_pts = coord[m].astype(np.float32)
            col_pts = color[m].astype(np.float32)
            nrm_pts = normal[m].astype(np.float32)
            vc = np.floor((c_pts - c_pts.min(axis=0)) / grid_size).astype(np.int64)
            dims = vc.max(axis=0) + 2
            keys = vc[:, 0] * (dims[1] * dims[2]) + vc[:, 1] * dims[2] + vc[:, 2]
            _, uidx = np.unique(keys, return_index=True)
            if uidx.size < min_vox or uidx.size > max_vox:
                continue
            cv = c_pts[uidx]
            rel = cv.copy()
            rel[:, 0] -= float(cv[:, 0].mean())
            rel[:, 1] -= float(cv[:, 1].mean())
            z_inst_min = float(cv[:, 2].min())
            rel[:, 2] -= z_inst_min
            if include_height:
                h_orig = float(np.clip(z_inst_min - z_floor_sc, 0.0, 1.8))
                inst_by_cls[c].append((rel, col_pts[uidx], nrm_pts[uidx], h_orig))
            else:
                inst_by_cls[c].append((rel, col_pts[uidx], nrm_pts[uidx]))
    return inst_by_cls


def mix_novel_instances_into_dbase_crop(
    cb_v: np.ndarray,
    colb_v: np.ndarray,
    norb_v: np.ndarray,
    yb_v: np.ndarray,
    inst_by_cls: dict,
    num_base: int,
    rng: np.random.Generator,
    n_paste: int = 2,
) -> tuple:
    """3D Omission-Free Base-Novel Scene Composition: pastes height-aligned clean Support novel
    instances into a legal 40% D_base room crop with exact unified (B+N) labels (0..B-1 base, B..B+N-1 novel)."""
    avail = [c for c, lst in inst_by_cls.items() if len(lst) > 0]
    if not avail or cb_v.shape[0] < 64:
        return cb_v, colb_v, norb_v, yb_v
    k = min(n_paste, len(avail))
    chosen = rng.choice(avail, size=k, replace=False)
    z_floor = float(np.percentile(cb_v[:, 2], 2))
    x_lo, x_hi = float(np.percentile(cb_v[:, 0], 10)), float(np.percentile(cb_v[:, 0], 90))
    y_lo, y_hi = float(np.percentile(cb_v[:, 1], 10)), float(np.percentile(cb_v[:, 1], 90))
    interior = np.nonzero((cb_v[:, 0] >= x_lo) & (cb_v[:, 0] <= x_hi) & (cb_v[:, 1] >= y_lo) & (cb_v[:, 1] <= y_hi))[0]
    if interior.size == 0:
        interior = np.arange(cb_v.shape[0])

    c_l, col_l, nrm_l, lbl_l = [cb_v], [colb_v], [norb_v], [yb_v]
    for c in chosen:
        lst = inst_by_cls[int(c)]
        item = lst[int(rng.integers(0, len(lst)))]
        rel, col_i, nrm_i = item[0], item[1], item[2]
        h_orig = float(item[3]) if len(item) >= 4 else 0.0
        ang = float(rng.uniform(0.0, 2.0 * np.pi))
        ca, sa = float(np.cos(ang)), float(np.sin(ang))
        sc_f = float(rng.uniform(0.90, 1.10))
        x_r = (rel[:, 0] * ca - rel[:, 1] * sa) * sc_f
        y_r = (rel[:, 0] * sa + rel[:, 1] * ca) * sc_f
        z_r = rel[:, 2] * sc_f
        anchor = cb_v[int(interior[int(rng.integers(0, interior.size))])]
        c_new = np.stack([x_r + anchor[0], y_r + anchor[1], z_r + z_floor + h_orig], axis=1).astype(np.float32)
        nx_r = nrm_i[:, 0] * ca - nrm_i[:, 1] * sa
        ny_r = nrm_i[:, 0] * sa + nrm_i[:, 1] * ca
        nrm_new = np.stack([nx_r, ny_r, nrm_i[:, 2]], axis=1).astype(np.float32)
        n_pts = c_new.shape[0]
        c_l.append(c_new)
        col_l.append(col_i.astype(np.float32))
        nrm_l.append(nrm_new)
        lbl_l.append(np.full(n_pts, num_base + int(c) - 1, dtype=yb_v.dtype))

    return (
        np.concatenate(c_l, axis=0),
        np.concatenate(col_l, axis=0),
        np.concatenate(nrm_l, axis=0),
        np.concatenate(lbl_l, axis=0),
    )


def mix_support_instances_into_crop(
    cu_v: np.ndarray,
    colu_v: np.ndarray,
    noru_v: np.ndarray,
    lblu_v: np.ndarray,
    wu_v: np.ndarray,
    spu_v: np.ndarray,
    inst_by_cls: dict,
    rng: np.random.Generator,
    n_paste: int = 2,
) -> tuple:
    """Mixes compact rotated Support S novel instances into an unlabeled U crop (encoded via sp_id = -(c+1))."""
    avail = [c for c, lst in inst_by_cls.items() if len(lst) > 0]
    if not avail or cu_v.shape[0] < 64:
        return cu_v, colu_v, noru_v, lblu_v, wu_v, spu_v
    k = min(n_paste, len(avail))
    chosen = rng.choice(avail, size=k, replace=False)
    z_min, z_max = float(cu_v[:, 2].min()), float(cu_v[:, 2].max())
    z_cap = z_min + 0.65 * max(0.2, z_max - z_min)
    cand = np.nonzero(cu_v[:, 2] <= z_cap)[0]
    if cand.size == 0:
        cand = np.arange(cu_v.shape[0])

    c_l, col_l, nrm_l, lbl_l, w_l, sp_l = [cu_v], [colu_v], [noru_v], [lblu_v], [wu_v], ([spu_v] if spu_v is not None else None)
    for c in chosen:
        lst = inst_by_cls[int(c)]
        rel, col_i, nrm_i = lst[int(rng.integers(0, len(lst)))]
        ang = float(rng.uniform(0.0, 2.0 * np.pi))
        ca, sa = float(np.cos(ang)), float(np.sin(ang))
        sc_f = float(rng.uniform(0.90, 1.10))
        x_r = (rel[:, 0] * ca - rel[:, 1] * sa) * sc_f
        y_r = (rel[:, 0] * sa + rel[:, 1] * ca) * sc_f
        z_r = rel[:, 2] * sc_f
        anchor = cu_v[int(cand[int(rng.integers(0, cand.size))])]
        c_new = np.stack([x_r + anchor[0], y_r + anchor[1], z_r + anchor[2]], axis=1).astype(np.float32)
        nx_r = nrm_i[:, 0] * ca - nrm_i[:, 1] * sa
        ny_r = nrm_i[:, 0] * sa + nrm_i[:, 1] * ca
        nrm_new = np.stack([nx_r, ny_r, nrm_i[:, 2]], axis=1).astype(np.float32)
        n_pts = c_new.shape[0]
        c_l.append(c_new)
        col_l.append(col_i.astype(np.float32))
        nrm_l.append(nrm_new)
        lbl_l.append(np.full(n_pts, int(c), dtype=lblu_v.dtype))
        w_l.append(np.ones(n_pts, dtype=wu_v.dtype))
        if sp_l is not None:
            sp_l.append(np.full(n_pts, -(int(c) + 1), dtype=spu_v.dtype))

    return (
        np.concatenate(c_l, axis=0),
        np.concatenate(col_l, axis=0),
        np.concatenate(nrm_l, axis=0),
        np.concatenate(lbl_l, axis=0),
        np.concatenate(w_l, axis=0),
        np.concatenate(sp_l, axis=0) if sp_l is not None else None,
    )
