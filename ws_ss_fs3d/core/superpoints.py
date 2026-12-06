"""3D superpoint loading and spatial adjacency graph construction.

- ScanNet-20: loads official Felzenszwalb .segs.json (verified 100% 1:1 vertex match with coord.npy).
- ScanNet++: builds deterministic fast geometric superpoints via 0.08m voxel + normal-guided
  connected components (runs in ~1-2s per 2.7M-pt room).
- Spatial adjacency E_spatial: pairs of distinct superpoints with boundary points within radius r=0.05m,
  weighted by contact point count and mean normal cosine affinity.
"""

import os
import glob
import json
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def load_scannet_superpoints(scene_id: str, expected_n: int = None) -> np.ndarray:
    """Returns contiguous int32 superpoint IDs [0..S-1] of shape (N,)."""
    segs = glob.glob(f"/data01/jh/data/scannet_raw/scans/{scene_id}/*segs.json")
    assert segs, f"Missing .segs.json for {scene_id}"
    raw_ids = np.asarray(json.load(open(segs[0], "r"))["segIndices"], dtype=np.int32)
    if expected_n is not None:
        assert raw_ids.shape[0] == expected_n, f"{scene_id}: segs={raw_ids.shape[0]} != {expected_n}"
    _, inv = np.unique(raw_ids, return_inverse=True)
    return inv.astype(np.int32)


def build_geometric_superpoints(
    coord: np.ndarray,
    normal: np.ndarray,
    voxel_size: float = 0.08,
    normal_cos_thresh: float = 0.85,
) -> np.ndarray:
    """Deterministic geometric superpoints for ScanNet++ (handles 2.7M-pt rooms in ~1-2s).

    1. Voxelize at `voxel_size` (0.08m), compute per-voxel mean normal.
    2. Connect 6-neighbor voxels whose mean normal cosine >= normal_cos_thresh.
    3. Connected components -> map back to all N full-res points.
    """
    v_coord = np.floor((coord - coord.min(axis=0)) / voxel_size).astype(np.int32)
    # Hash 3D integer voxel coords into 64-bit keys
    dims = v_coord.max(axis=0).astype(np.int64) + 2
    keys = (
        v_coord[:, 0].astype(np.int64) * (dims[1] * dims[2])
        + v_coord[:, 1].astype(np.int64) * dims[2]
        + v_coord[:, 2].astype(np.int64)
    )
    u_keys, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    nv = u_keys.shape[0]

    # Mean normal per voxel
    vn = np.zeros((nv, 3), dtype=np.float32)
    np.add.at(vn, inv, normal.astype(np.float32))
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-6)

    # Decode unique voxel integer coords
    vx = u_keys // (dims[1] * dims[2])
    rem = u_keys % (dims[1] * dims[2])
    vy = rem // dims[2]
    vz = rem % dims[2]

    # Build 6-neighbor adjacency via sorted key search
    rows, cols = [], []
    strides = [dims[1] * dims[2], dims[2], 1]
    for step in strides:
        nb_keys = u_keys + step
        pos = np.searchsorted(u_keys, nb_keys)
        valid = (pos < nv) & (u_keys[np.minimum(pos, nv - 1)] == nb_keys)
        i_idx = np.nonzero(valid)[0]
        j_idx = pos[valid]
        if i_idx.size > 0:
            cos = (vn[i_idx] * vn[j_idx]).sum(axis=1)
            keep = cos >= normal_cos_thresh
            if keep.any():
                rows.append(i_idx[keep])
                cols.append(j_idx[keep])

    if rows:
        r = np.concatenate(rows)
        c = np.concatenate(cols)
        adj = coo_matrix((np.ones(r.size, dtype=np.int8), (r, c)), shape=(nv, nv))
        _, comp = connected_components(adj, directed=False)
    else:
        comp = np.arange(nv, dtype=np.int32)

    return comp[inv].astype(np.int32)


def build_spatial_adjacency(
    coord: np.ndarray,
    normal: np.ndarray,
    sp_ids: np.ndarray,
    radius: float = 0.05,
    sub_voxel: float = 0.03,
) -> dict:
    """Builds 3D physical superpoint adjacency graph E_spatial.

    Returns dict with:
        num_sp: int
        sp_sizes: int32 (S,)
        sp_normals: float32 (S, 3)
        sp_centroids: float32 (S, 3)
        edge_src: int32 (E,)
        edge_dst: int32 (E,)
        edge_contact: int32 (E,)
        edge_normal_cos: float32 (E,)
    """
    num_sp = int(sp_ids.max()) + 1
    sp_sizes = np.bincount(sp_ids, minlength=num_sp).astype(np.int32)

    sp_centroids = np.zeros((num_sp, 3), dtype=np.float32)
    np.add.at(sp_centroids, sp_ids, coord.astype(np.float32))
    sp_centroids /= np.maximum(sp_sizes[:, None], 1)

    sp_normals = np.zeros((num_sp, 3), dtype=np.float32)
    np.add.at(sp_normals, sp_ids, normal.astype(np.float32))
    sp_normals /= np.maximum(np.linalg.norm(sp_normals, axis=1, keepdims=True), 1e-6)

    # Light voxel downsample for fast boundary-contact kNN even on 2.7M-pt ScanNet++ rooms
    vc = np.floor((coord - coord.min(axis=0)) / sub_voxel).astype(np.int64)
    dims = vc.max(axis=0) + 2
    keys = vc[:, 0] * (dims[1] * dims[2]) + vc[:, 1] * dims[2] + vc[:, 2]
    _, uniq_idx = np.unique(keys, return_index=True)

    sub_coord = coord[uniq_idx].astype(np.float32)
    sub_sp = sp_ids[uniq_idx]

    tree = cKDTree(sub_coord)
    pairs = tree.query_pairs(r=radius, output_type="ndarray")
    if pairs.shape[0] == 0:
        return dict(
            num_sp=num_sp, sp_sizes=sp_sizes, sp_normals=sp_normals, sp_centroids=sp_centroids,
            edge_src=np.zeros(0, dtype=np.int32), edge_dst=np.zeros(0, dtype=np.int32),
            edge_contact=np.zeros(0, dtype=np.int32), edge_normal_cos=np.zeros(0, dtype=np.float32),
        )

    sa = sub_sp[pairs[:, 0]]
    sb = sub_sp[pairs[:, 1]]
    diff = sa != sb
    sa, sb = sa[diff], sb[diff]
    if sa.size == 0:
        return dict(
            num_sp=num_sp, sp_sizes=sp_sizes, sp_normals=sp_normals, sp_centroids=sp_centroids,
            edge_src=np.zeros(0, dtype=np.int32), edge_dst=np.zeros(0, dtype=np.int32),
            edge_contact=np.zeros(0, dtype=np.int32), edge_normal_cos=np.zeros(0, dtype=np.float32),
        )

    u = np.minimum(sa, sb).astype(np.int64)
    v = np.maximum(sa, sb).astype(np.int64)
    edge_keys = u * num_sp + v
    uniq_ek, counts = np.unique(edge_keys, return_counts=True)
    eu = (uniq_ek // num_sp).astype(np.int32)
    ev = (uniq_ek % num_sp).astype(np.int32)
    # Symmetric directed edges
    src = np.concatenate([eu, ev])
    dst = np.concatenate([ev, eu])
    cnt = np.concatenate([counts, counts]).astype(np.int32)
    ncos = (sp_normals[src] * sp_normals[dst]).sum(axis=1).astype(np.float32)

    return dict(
        num_sp=num_sp,
        sp_sizes=sp_sizes,
        sp_normals=sp_normals,
        sp_centroids=sp_centroids,
        edge_src=src,
        edge_dst=dst,
        edge_contact=cnt,
        edge_normal_cos=ncos,
    )


def apply_spatial_adj_completion(
    sp_bank: dict,
    z_sp_map: dict,
    edge_map: dict,
    num_novel: int,
    min_score: float = 0.35,
    min_fsim: float = 0.55,
) -> dict:
    """2-hop intra-scene 3D superpoint physical adjacency completion on ignored (-1) superpoints only.

    Seeds strictly from bridge-verified (role == 1) foreground superpoints; never overwrites
    existing foreground or background labels; marks newly completed superpoints as role == 2.
    """
    out = {}
    for sc, (p_sp, w_sp, role_sp) in sp_bank.items():
        p_new = p_sp.copy()
        w_new = w_sp.copy()
        r_new = role_sp.copy()
        ed = edge_map.get(sc, None)
        zf = z_sp_map.get(sc, None)
        if ed is None or zf is None or ed["edge_src"].size == 0:
            out[sc] = (p_new, w_new, r_new)
            continue
        n_sp = p_new.shape[0]
        src, dst = ed["edge_src"], ed["edge_dst"]
        valid_e = (src < n_sp) & (dst < n_sp)
        if not valid_e.any():
            out[sc] = (p_new, w_new, r_new)
            continue
        src, dst = src[valid_e], dst[valid_e]
        ncos = np.clip(ed["edge_normal_cos"][valid_e], 0.0, 1.0)
        cnt_w = np.minimum(ed["edge_contact"][valid_e].astype(np.float32) / 10.0, 1.0)
        f_sim = np.clip((zf[src] * zf[dst]).sum(axis=1), 0.0, 1.0)
        edge_w = np.where(f_sim >= min_fsim, f_sim * (0.4 + 0.6 * ncos) * (0.5 + 0.5 * cnt_w), 0.0).astype(np.float32)
        if not (edge_w > 0).any():
            out[sc] = (p_new, w_new, r_new)
            continue

        cur = np.zeros((n_sp, num_novel), dtype=np.float32)
        for c in range(1, num_novel + 1):
            m = (p_new == c) & (r_new == 1)
            if m.any():
                cur[m, c - 1] = w_new[m]
        if not (cur > 0).any():
            out[sc] = (p_new, w_new, r_new)
            continue
        for hop in range(2):
            decay = 0.85 if hop == 0 else 0.60
            prop = np.zeros_like(cur)
            np.maximum.at(prop, dst, cur[src] * (edge_w[:, None] * decay))
            cur = np.maximum(cur, prop)
        best_v = cur.max(axis=1)
        best_c = cur.argmax(axis=1) + 1
        fill = (p_new < 0) & (best_v >= min_score)
        if fill.any():
            p_new[fill] = best_c[fill].astype(np.int8)
            w_new[fill] = best_v[fill].astype(np.float32)
            r_new[fill] = 2
        out[sc] = (p_new, w_new, r_new)
    return out
