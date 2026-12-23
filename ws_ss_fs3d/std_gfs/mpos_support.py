"""Exact point-level (m_pos) support prototype extraction strictly aligned with Stage-1 whitening A.

Fixes the 1-shot & tiny-object support contamination bug in extract_pure_unweighted_pools:
when small/flat novel instances (shoe, keyboard, doorframe, whiteboard, mouse, paper) lack
>=40%-pure 8cm superpoints, the old fallback `sp_pos > 0` pulled entire Base floor/table/wall
superpoints into the novel prototype, causing R0 overflow (45%–68% unlabeled activation at
0.0–0.1% precision).

Here, we forward ONLY the unique K-shot support scans through the EXACT same deterministic
frozen Stage-1 PTv3 backbone (enable_flash=False, drop_path=0, shuffle_orders=False), extract
2cm voxel dec0(64d) + dec2(128d), and average strictly over target-class m_pos voxels before
applying the exact same `_norm_sp_192` and whitening matrix `A`.
"""

import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from pointcept.datasets.transform import CenterShift, GridSample, NormalizeColor

from ws_ss_fs3d.core.ptv3_extractor import PTv3FeatureHooks, build_ptv3_model
from ws_ss_fs3d.core.superpoints import build_geometric_superpoints
from ws_ss_fs3d.std_gfs.scannet200_probe import load_sc200_regis, scene_to_room
from ws_ss_fs3d.std_gfs.scannetpp_probe import _norm_sp_192, chunk_to_room, load_regis_support


@torch.no_grad()
def extract_exact_mpos_support_pools(
    st: dict,
    ckpt_path: str,
    k_shot: int,
    regis_seed: int,
    device: torch.device,
    grid_size: float = 0.02,
    sp_voxel: float = 0.08,
    sp_normal_cos: float = 0.85,
    min_sp_pos: int = 5,
    whiten: bool = True,
) -> dict:
    """Extracts pure target-only support feature pools and physical room IDs aligned with Stage-1 whitening A.

    Returns dict with:
      - 'inst_pools': list[Tensor (K_i, 192)] whitened (if whiten=True) & L2-normalized instance means
      - 'sp_crop_pools': list[Tensor (M_i, 192)] whitened (if whiten=True) & L2-normalized cropped SPs
      - 'sp_crop_rooms': list[ndarray (M_i,)] physical room IDs matching st['rg']['sc'] (for vsup masking)
      - 'per_class_stats': list[dict] (n_shots, mpos_pts, n_crop_sp, inst_fallback_shots)
    """
    t0 = time.time()
    ds = st["dataset"]
    num_base = st["num_base"]
    num_novel = st["num_novel"]
    A = st["A"].float().to(device) if whiten else None
    cls2scans = (
        load_regis_support(st["data_root"], k_shot, regis_seed)
        if ds == "scpp"
        else load_sc200_regis(st["data_root"], k_shot, regis_seed)
    )
    room_fn = chunk_to_room if ds == "scpp" else scene_to_room
    room_to_id = {}
    for ci, sc in enumerate(st["scenes"]):
        rm = room_fn(sc)
        if rm not in room_to_id:
            s0 = st["rg"]["offs"][ci]
            room_to_id[rm] = int(st["rg"]["sc"][s0].item())

    # Collect unique support scans so each scan is forwarded only ONCE
    scan_to_targets = {}
    for ni in range(num_novel):
        for oid, scn in cls2scans[ni]:
            scan_to_targets.setdefault(scn, []).append((ni, int(oid)))
    unique_scans = sorted(scan_to_targets.keys())

    seg_model = build_ptv3_model(ckpt_path, num_classes=num_base, device=device)
    backbone = seg_model.backbone
    backbone.eval()
    hooks = PTv3FeatureHooks(backbone)

    cs_z = CenterShift(apply_z=True)
    gs = GridSample(
        grid_size=grid_size,
        hash_type="fnv",
        mode="train",
        keys=("coord", "color", "normal"),
        return_grid_coord=True,
        return_inverse=True,
    )
    cs_no = CenterShift(apply_z=False)
    nc = NormalizeColor()

    inst_vecs = [[] for _ in range(num_novel)]
    crop_vecs = [[] for _ in range(num_novel)]
    crop_rooms = [[] for _ in range(num_novel)]
    cls_pts = [0] * num_novel
    cls_fb = [0] * num_novel

    rng_state = np.random.get_state()
    np.random.seed(0)
    try:
        for scn in unique_scans:
            d = os.path.join(st["split_root"], scn)
            coord = np.load(os.path.join(d, "coord.npy")).astype(np.float32)
            color = np.load(os.path.join(d, "color.npy")).astype(np.float32)
            normal = np.load(os.path.join(d, "normal.npy")).astype(np.float32)
            raw_seg = (
                np.load(os.path.join(d, "segment.npy"))[:, 0].astype(np.int32)
                if ds == "scpp"
                else np.load(os.path.join(d, "segment200.npy")).reshape(-1).astype(np.int32)
            )

            dd = cs_z(dict(coord=coord.copy(), color=color.copy(), normal=normal.copy()))
            dd = gs(dd)
            inv = dd["inverse"].astype(np.int32)
            v_coord_raw = dd["coord"].astype(np.float32)
            v_color_raw = dd["color"].astype(np.float32)
            v_normal_raw = dd["normal"].astype(np.float32)
            n_vox = int(v_coord_raw.shape[0])

            dd_in = nc(
                cs_no(
                    dict(
                        coord=v_coord_raw.copy(),
                        grid_coord=dd["grid_coord"],
                        color=v_color_raw.copy(),
                        normal=v_normal_raw.copy(),
                    )
                )
            )
            feat = np.concatenate([dd_in["color"], dd_in["normal"]], axis=1).astype(np.float32)
            batch = dict(
                coord=torch.from_numpy(dd_in["coord"]).to(device),
                grid_coord=torch.from_numpy(dd_in["grid_coord"]).to(device),
                feat=torch.from_numpy(feat).to(device),
                offset=torch.tensor([n_vox], dtype=torch.long, device=device),
            )
            _ = backbone(batch)
            d0, d2 = hooks.get_dec0_dec2()
            d0 = d0.float()  # (M, 64)
            d2 = d2.float()  # (M, 128)

            v_sp = build_geometric_superpoints(
                v_coord_raw, v_normal_raw, voxel_size=sp_voxel, normal_cos_thresh=sp_normal_cos
            )
            n_sp = int(v_sp.max()) + 1
            v_sp_t = torch.from_numpy(v_sp).long().to(device)
            rm_id = room_to_id.get(room_fn(scn), -1)

            for ni, oid in scan_to_targets[scn]:
                m_pos = raw_seg == oid
                n_pos_pts = int(m_pos.sum())
                if n_pos_pts == 0:
                    continue
                cls_pts[ni] += n_pos_pts

                # Exact point-weighted voxel mask for target class ONLY (zero Base/clutter points!)
                vox_pos = np.bincount(inv[m_pos], minlength=n_vox).astype(np.float32)
                w_vox = torch.from_numpy(vox_pos).to(device)
                pos_v = w_vox > 0.0
                w_sum = w_vox[pos_v].sum().clamp_min(1.0)

                # Instance mean (1 pure vector per support scan)
                mu_d0 = (d0[pos_v] * w_vox[pos_v].unsqueeze(1)).sum(dim=0, keepdim=True) / w_sum
                mu_d2 = (d2[pos_v] * w_vox[pos_v].unsqueeze(1)).sum(dim=0, keepdim=True) / w_sum
                z_inst_raw = torch.from_numpy(_norm_sp_192(mu_d0.cpu().numpy(), mu_d2.cpu().numpy())).to(device)
                z_inst_wh = F.normalize(z_inst_raw @ A, dim=-1) if whiten else F.normalize(z_inst_raw, dim=-1)
                inst_vecs[ni].append(z_inst_wh)

                # Pure target-only cropped superpoints (strip all non-target points from every SP)
                sp_pos_pts = torch.zeros(n_sp, device=device, dtype=torch.float32)
                sp_pos_pts.index_add_(0, v_sp_t[pos_v], w_vox[pos_v])
                keep_sp = torch.nonzero(sp_pos_pts >= float(min_sp_pos), as_tuple=False).squeeze(-1)
                if keep_sp.numel() > 0:
                    sp_d0 = torch.zeros((n_sp, d0.shape[1]), device=device, dtype=torch.float32)
                    sp_d2 = torch.zeros((n_sp, d2.shape[1]), device=device, dtype=torch.float32)
                    sp_d0.index_add_(0, v_sp_t[pos_v], d0[pos_v] * w_vox[pos_v].unsqueeze(1))
                    sp_d2.index_add_(0, v_sp_t[pos_v], d2[pos_v] * w_vox[pos_v].unsqueeze(1))
                    denom = sp_pos_pts[keep_sp].clamp_min(1.0).unsqueeze(1)
                    cd0 = (sp_d0[keep_sp] / denom).cpu().numpy()
                    cd2 = (sp_d2[keep_sp] / denom).cpu().numpy()
                    z_cr_raw = torch.from_numpy(_norm_sp_192(cd0, cd2)).to(device)
                    z_cr_wh = F.normalize(z_cr_raw @ A, dim=-1) if whiten else F.normalize(z_cr_raw, dim=-1)
                    crop_vecs[ni].append(z_cr_wh)
                    crop_rooms[ni].append(np.full((int(keep_sp.numel()),), rm_id, dtype=np.int64))
                else:
                    # Exact m_pos instance mean fallback (still 100% pure target points)
                    cls_fb[ni] += 1
                    crop_vecs[ni].append(z_inst_wh)
                    crop_rooms[ni].append(np.full((1,), rm_id, dtype=np.int64))
    finally:
        np.random.set_state(rng_state)
        hooks.close()
        del seg_model, backbone
        torch.cuda.empty_cache()

    inst_pools = [torch.cat(v, dim=0) for v in inst_vecs]
    sp_crop_pools = [torch.cat(v, dim=0) for v in crop_vecs]
    sp_crop_rooms = [np.concatenate(v, axis=0).astype(np.int64) for v in crop_rooms]
    stats = [
        dict(
            n_shots=int(inst_pools[ni].shape[0]),
            n_crop_sp=int(sp_crop_pools[ni].shape[0]),
            mpos_pts=int(cls_pts[ni]),
            inst_fallback_shots=int(cls_fb[ni]),
        )
        for ni in range(num_novel)
    ]
    print(
        f"[MPOS_SUP {ds.upper()} {k_shot}s r{regis_seed}] forwarded {len(unique_scans)} unique support scans "
        f"in {time.time()-t0:.1f}s (total crop_sp={sum(s['n_crop_sp'] for s in stats)}, "
        f"inst_fb={sum(s['inst_fallback_shots'] for s in stats)})",
        flush=True,
    )
    return dict(
        inst_pools=inst_pools,
        sp_crop_pools=sp_crop_pools,
        sp_crop_rooms=sp_crop_rooms,
        per_class_stats=stats,
    )
