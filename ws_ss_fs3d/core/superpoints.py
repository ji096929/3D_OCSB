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
from collections import deque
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


def build_bounded_superpoints(
    coord: np.ndarray,
    color: np.ndarray,
    normal: np.ndarray,
    base_label: np.ndarray,
    voxel_size: float = 0.08,
    normal_cos_thresh: float = 0.906,
    rgb_dist_thresh: float = 0.28,
    max_cells: int = 80,
    max_radius: float = 0.50,
    dust_vox: int = 8,
    min_vox_absorb: int = 32,
) -> tuple:
    """Zero-leakage, known-Base-respecting, seed-anchored 26-neighbor bounded superpoints.

    Replaces unbounded pairwise normal chaining (which caused giant room-spanning sp[0] blobs
    and ~51% Base GT contamination inside unlabeled regions) without external .segs.json files:
      1. Strictly separates known training Base voxels (base_label >= 0) from unlabeled (-1) voxels
         and across distinct Base classes (ZERO novel or clutter GT is ever used).
      2. Grows 26-neighbor 8cm cells anchored strictly to each component's seed normal (<25 deg),
         seed RGB distance (<=0.28 on [0,1]), cell count (<=max_cells), and radius (<=max_radius).
      3. Two-tier same-label tiny-fragment absorption: dust (<dust_vox) merges into best adjacent
         same-label neighbor; small splinters (dust_vox <= vox < min_vox_absorb) merge only if
         compatible in normal (>=0.70) and color (<=0.35), preserving distinct small objects.

    Returns:
        sp_ids: int32 (N,) contiguous IDs in [0..n_sp-1]
        n_sp: int
    """
    lbl = np.where(base_label >= 0, base_label + 1, 0).astype(np.int64)
    col = color.astype(np.float32)
    if col.size > 0 and col.max() > 1.5:
        col = col / 255.0

    v_coord = np.floor((coord - coord.min(axis=0)) / voxel_size).astype(np.int64)
    dims = v_coord.max(axis=0) + 3
    s_x = int(dims[1] * dims[2])
    s_y = int(dims[2])
    s_lbl = int(dims[0] * s_x)
    # +1 coordinate padding guarantees -1 neighbor steps never wrap across axis or label boundaries
    keys = lbl * s_lbl + (v_coord[:, 0] + 1) * s_x + (v_coord[:, 1] + 1) * s_y + (v_coord[:, 2] + 1)

    u_keys, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    nv = int(u_keys.shape[0])
    cnt_f = np.maximum(counts.astype(np.float32), 1.0)[:, None]

    vc = np.zeros((nv, 3), dtype=np.float32)
    np.add.at(vc, inv, coord.astype(np.float32))
    vc /= cnt_f

    vrgb = np.zeros((nv, 3), dtype=np.float32)
    np.add.at(vrgb, inv, col)
    vrgb /= cnt_f

    vn = np.zeros((nv, 3), dtype=np.float32)
    np.add.at(vn, inv, normal.astype(np.float32))
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-6)

    pos_steps = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                st = dx * s_x + dy * s_y + dz
                if st > 0:
                    pos_steps.append(st)

    adj = [[] for _ in range(nv)]
    raw_adj = [[] for _ in range(nv)]
    rgb2_pre = (rgb_dist_thresh * 1.25) ** 2
    for step in pos_steps:
        nb_keys = u_keys + step
        pos = np.searchsorted(u_keys, nb_keys)
        valid = (pos < nv) & (u_keys[np.minimum(pos, nv - 1)] == nb_keys)
        ii = np.nonzero(valid)[0]
        jj = pos[valid]
        if ii.size > 0:
            c_n = (vn[ii] * vn[jj]).sum(axis=1)
            d_rgb2 = ((vrgb[ii] - vrgb[jj]) ** 2).sum(axis=1)
            keep = (c_n >= normal_cos_thresh) & (d_rgb2 <= rgb2_pre)
            for a, b in zip(ii[keep].tolist(), jj[keep].tolist()):
                adj[a].append(b)
                adj[b].append(a)
            for a, b in zip(ii.tolist(), jj.tolist()):
                raw_adj[a].append(b)
                raw_adj[b].append(a)

    comp = np.full(nv, -1, dtype=np.int32)
    order = np.argsort(-counts, kind="stable").tolist()
    r2_max = max_radius * max_radius
    rgb2_max = rgb_dist_thresh * rgb_dist_thresh
    cid = 0
    for seed in order:
        if comp[seed] != -1:
            continue
        comp[seed] = cid
        sn0, sn1, sn2 = float(vn[seed, 0]), float(vn[seed, 1]), float(vn[seed, 2])
        sr0, sr1, sr2 = float(vrgb[seed, 0]), float(vrgb[seed, 1]), float(vrgb[seed, 2])
        sc0, sc1, sc2 = float(vc[seed, 0]), float(vc[seed, 1]), float(vc[seed, 2])
        q = deque([seed])
        sz = 1
        while q and sz < max_cells:
            u = q.popleft()
            for v in adj[u]:
                if comp[v] != -1:
                    continue
                if (vn[v, 0] * sn0 + vn[v, 1] * sn1 + vn[v, 2] * sn2) < normal_cos_thresh:
                    continue
                dr = vrgb[v, 0] - sr0
                dg = vrgb[v, 1] - sr1
                db = vrgb[v, 2] - sr2
                if (dr * dr + dg * dg + db * db) > rgb2_max:
                    continue
                dx = vc[v, 0] - sc0
                dy = vc[v, 1] - sc1
                dz = vc[v, 2] - sc2
                if (dx * dx + dy * dy + dz * dz) > r2_max:
                    continue
                comp[v] = cid
                sz += 1
                if sz >= max_cells:
                    break
                q.append(v)
        cid += 1

    if min_vox_absorb > 0 and cid > 1:
        comp_vox = np.bincount(comp, weights=counts, minlength=cid)
        comp_cells = np.bincount(comp, minlength=cid)
        comp_rgb = np.zeros((cid, 3), dtype=np.float32)
        np.add.at(comp_rgb, comp, vrgb * cnt_f)
        comp_rgb /= np.maximum(comp_vox[:, None], 1.0)
        comp_n = np.zeros((cid, 3), dtype=np.float32)
        np.add.at(comp_n, comp, vn * cnt_f)
        comp_n /= np.maximum(np.linalg.norm(comp_n, axis=1, keepdims=True), 1e-6)

        c_members = [[] for _ in range(cid)]
        for i_cell, c_id in enumerate(comp.tolist()):
            c_members[c_id].append(i_cell)

        max_c_abs = int(max_cells * 1.5)
        for c_id in np.argsort(comp_vox).tolist():
            cv = comp_vox[c_id]
            if cv <= 0 or cv >= min_vox_absorb:
                continue
            is_dust = cv < dust_vox
            nbrs = set()
            for u in c_members[c_id]:
                for v in raw_adj[u]:
                    nc = int(comp[v])
                    if nc != c_id and comp_cells[nc] < max_c_abs:
                        nbrs.add(nc)
            if not nbrs:
                continue
            best_nc, best_sc = -1, -1e9
            rn, rrgb = comp_n[c_id], comp_rgb[c_id]
            for nc in nbrs:
                dn = float(np.dot(rn, comp_n[nc]))
                drgb = float(np.linalg.norm(rrgb - comp_rgb[nc]))
                if (not is_dust) and (dn < 0.70 or drgb > 0.35):
                    continue
                sc_val = dn - 1.5 * drgb
                if sc_val > best_sc:
                    best_sc, best_nc = sc_val, nc
            if best_nc >= 0:
                for u in c_members[c_id]:
                    comp[u] = best_nc
                    c_members[best_nc].append(u)
                comp_vox[best_nc] += comp_vox[c_id]
                comp_cells[best_nc] += comp_cells[c_id]
                comp_vox[c_id] = 0
                c_members[c_id] = []

        _, comp = np.unique(comp, return_inverse=True)
        comp = comp.astype(np.int32)
        cid = int(comp.max()) + 1

    return comp[inv].astype(np.int32), cid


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
