"""True 3D point-cloud Weak & Strong augmentations with exact point-index alignment for FixMatch-3D / FreeMatch-3D."""

import numpy as np


def _rotate_z(coord: np.ndarray, normal: np.ndarray, angle_rad: float):
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return coord @ rot.T, normal @ rot.T


def _normalize_color(color: np.ndarray) -> np.ndarray:
    c = color.astype(np.float32)
    if c.max() > 1.5:
        c = c / 127.5 - 1.0
    return c


def _compute_grid_coord(coord: np.ndarray, grid_size: float = 0.02) -> np.ndarray:
    c_min = coord.min(axis=0, keepdims=True)
    return np.floor((coord - c_min) / grid_size).astype(np.int64)


def base_voxelize_and_crop(
    coord: np.ndarray,
    color: np.ndarray,
    normal: np.ndarray,
    labels: np.ndarray = None,
    grid_size: float = 0.02,
    point_max: int = 65536,
    rng: np.random.Generator = None,
    center_on_fg: bool = False,
):
    """Voxelizes once at grid_size and crops to point_max so weak/strong views share canonical point IDs 0..M-1."""
    if rng is None:
        rng = np.random.default_rng()
    # Center shift
    coord = coord.astype(np.float32)
    coord = coord - coord.mean(axis=0, keepdims=True)
    vc = np.floor((coord - coord.min(axis=0)) / grid_size).astype(np.int64)
    dims = vc.max(axis=0) + 2
    keys = vc[:, 0] * (dims[1] * dims[2]) + vc[:, 1] * dims[2] + vc[:, 2]
    _, uniq_idx = np.unique(keys, return_index=True)

    c_v = coord[uniq_idx]
    col_v = color[uniq_idx].astype(np.float32)
    nor_v = normal[uniq_idx].astype(np.float32)
    lbl_v = labels[uniq_idx].copy() if labels is not None else None

    # SphereCrop if > point_max
    if c_v.shape[0] > point_max:
        if center_on_fg and lbl_v is not None and (lbl_v > 0).any():
            fg_idx = np.nonzero(lbl_v > 0)[0]
            anchor = c_v[fg_idx[int(rng.integers(0, fg_idx.size))]]
        else:
            anchor = c_v[int(rng.integers(0, c_v.shape[0]))]
        dist2 = ((c_v - anchor) ** 2).sum(axis=1)
        keep = np.argpartition(dist2, point_max)[:point_max]
        c_v, col_v, nor_v = c_v[keep], col_v[keep], nor_v[keep]
        if lbl_v is not None:
            lbl_v = lbl_v[keep]

    return c_v, col_v, nor_v, lbl_v


def apply_weak_3d_aug(coord: np.ndarray, color: np.ndarray, normal: np.ndarray, grid_size: float = 0.02, rng=None):
    """Weak 3D aug: mild Z-rot (+/-15 deg), mild scale (0.95-1.05), random flip. Preserves 1:1 point order."""
    if rng is None:
        rng = np.random.default_rng()
    c, n = coord.copy(), normal.copy()
    ang = float(rng.uniform(-np.pi / 12.0, np.pi / 12.0))
    c, n = _rotate_z(c, n, ang)
    scale = float(rng.uniform(0.95, 1.05))
    c = c * scale
    if rng.random() < 0.5:
        c[:, 0] = -c[:, 0]
        n[:, 0] = -n[:, 0]
    if rng.random() < 0.5:
        c[:, 1] = -c[:, 1]
        n[:, 1] = -n[:, 1]
    feat = np.concatenate([_normalize_color(color), n], axis=1).astype(np.float32)
    return dict(coord=c, grid_coord=_compute_grid_coord(c, grid_size), feat=feat)


def apply_strong_3d_aug(coord: np.ndarray, color: np.ndarray, normal: np.ndarray, grid_size: float = 0.02, drop_ratio: float = 0.15, rng=None):
    """Strong 3D aug: full Z-rot (+/-180 deg), jitter, ColorJitter, color drop, 15% point dropout.

    Returns dict + `keep_idx` mapping each strong-view point back to its exact weak-view index!
    """
    if rng is None:
        rng = np.random.default_rng()
    c, n = coord.copy(), normal.copy()
    col = color.astype(np.float32).copy()

    # Full Z rotation + scale + flip + coord jitter
    ang = float(rng.uniform(-np.pi, np.pi))
    c, n = _rotate_z(c, n, ang)
    c = c * float(rng.uniform(0.85, 1.15))
    if rng.random() < 0.5:
        c[:, 0] = -c[:, 0]; n[:, 0] = -n[:, 0]
    if rng.random() < 0.5:
        c[:, 1] = -c[:, 1]; n[:, 1] = -n[:, 1]
    c = c + np.clip(rng.normal(0.0, 0.01, size=c.shape).astype(np.float32), -0.025, 0.025)

    # Color jitter + random color drop
    col_norm = _normalize_color(col)
    if rng.random() < 0.2:
        col_norm = np.zeros_like(col_norm)
    else:
        col_norm = np.clip(col_norm + rng.normal(0.0, 0.08, size=col_norm.shape).astype(np.float32), -1.0, 1.0)

    # Random point dropout (returns exact keep_idx for weak->strong pseudo-label alignment!)
    m = c.shape[0]
    n_keep = min(m, max(1024, int(m * (1.0 - drop_ratio))))
    keep_idx = np.sort(rng.choice(m, size=n_keep, replace=False)).astype(np.int64)

    c_k = c[keep_idx]
    feat_k = np.concatenate([col_norm[keep_idx], n[keep_idx]], axis=1).astype(np.float32)
    return dict(coord=c_k, grid_coord=_compute_grid_coord(c_k, grid_size), feat=feat_k, keep_idx=keep_idx)


def build_support_instance_bank(sup_scenes: list, num_novel: int, grid_size: float = 0.02, max_pts: int = 4096) -> dict:
    """Extracts voxelized, XY-centered, floor-relative clean novel instances from Support S."""
    bank = {}
    for sc in sup_scenes:
        coord = sc["coord"].astype(np.float32)
        color = sc["color"].astype(np.float32)
        normal = sc["normal"].astype(np.float32)
        lbl = sc["lbl"]
        z_floor = float(np.percentile(coord[:, 2], 5))
        for c in range(1, num_novel + 1):
            m = lbl == c
            if int(m.sum()) < 20:
                continue
            ci, coli, nori = coord[m], color[m], normal[m]
            vc = np.floor((ci - ci.min(axis=0)) / grid_size).astype(np.int64)
            dims = vc.max(axis=0) + 2
            keys = vc[:, 0] * (dims[1] * dims[2]) + vc[:, 1] * dims[2] + vc[:, 2]
            _, uidx = np.unique(keys, return_index=True)
            ci, coli, nori = ci[uidx], coli[uidx], nori[uidx]
            if ci.shape[0] > max_pts:
                sel = np.linspace(0, ci.shape[0] - 1, max_pts).astype(np.int64)
                ci, coli, nori = ci[sel], coli[sel], nori[sel]
            ci_rel = ci.copy()
            ci_rel[:, :2] -= ci_rel[:, :2].mean(axis=0, keepdims=True)
            ci_rel[:, 2] -= z_floor
            bank.setdefault(c, []).append(dict(coord=ci_rel, color=coli, normal=nori, cls=c))
    return bank


def paste_support_instances(
    cu_v: np.ndarray,
    colu_v: np.ndarray,
    noru_v: np.ndarray,
    lblu_v: np.ndarray,
    wu_v: np.ndarray,
    inst_bank: dict,
    n_paste: int = 2,
    rng: np.random.Generator = None,
):
    """Pastes n_paste clean support novel instances (distinct classes) into a voxelized unlabeled scene."""
    if n_paste <= 0 or not inst_bank or cu_v.shape[0] == 0:
        return cu_v, colu_v, noru_v, lblu_v, wu_v
    if rng is None:
        rng = np.random.default_rng()
    avail = list(inst_bank.keys())
    k = min(n_paste, len(avail))
    chosen_cls = rng.choice(avail, size=k, replace=False)
    z_floor_u = float(np.percentile(cu_v[:, 2], 5))
    xy_mean = cu_v[:, :2].mean(axis=0)

    cs, cols, nors, lbls, wts = [cu_v], [colu_v], [noru_v], [lblu_v], [wu_v]
    for c in chosen_cls:
        pool = inst_bank[int(c)]
        inst = pool[int(rng.integers(0, len(pool)))]
        cp, np_i = _rotate_z(inst["coord"].copy(), inst["normal"].copy(), float(rng.uniform(-np.pi, np.pi)))
        anchor_xy = 0.8 * cu_v[int(rng.integers(0, cu_v.shape[0])), :2] + 0.2 * xy_mean
        cp[:, 0] += anchor_xy[0]
        cp[:, 1] += anchor_xy[1]
        cp[:, 2] += z_floor_u
        cs.append(cp)
        cols.append(inst["color"])
        nors.append(np_i)
        lbls.append(np.full(cp.shape[0], int(c), dtype=lblu_v.dtype))
        wts.append(np.ones(cp.shape[0], dtype=wu_v.dtype))
    return (
        np.concatenate(cs, axis=0),
        np.concatenate(cols, axis=0),
        np.concatenate(nors, axis=0),
        np.concatenate(lbls, axis=0),
        np.concatenate(wts, axis=0),
    )
