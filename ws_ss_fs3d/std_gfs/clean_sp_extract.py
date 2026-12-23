"""Unified single-pass Clean-SP feature extractor (PTv3 dec0+dec2 + RegionPLC 512d + all-K CLIP, NO M1 merger).

Builds zero-leakage, known-Base-respecting bounded geometric superpoints (build_bounded_superpoints) directly
on cached 2cm voxels (1-to-1 index-aligned with cache_dir/{sc}.npz['inverse_idx'] for exact Stage-2 .pt export),
and extracts in ONE shared disk-read pass per dataset:
  1. Frozen Stage-1 PTv3 dec0(64d) + dec2(128d) -> L2-normalized 192d superpoint features + Base whitening A_3d
  2. Frozen RegionPLC (sparseunet32_636.pth) 512d superpoint features + native all-K CLIP cosine lg_clip
  3. Pure target-point (m_pos) 1-shot support pools for BOTH 3D (192d) and VLM (512d) on the EXACT SAME clean v_sp
  4. Full-res GT contingency matrix sp_gt (for offline evaluation ONLY) + SP hygiene diagnostics (max_sp%, Base_in_u%)

Saves cleanly to isolated /data/jinhan/clean_sp_packs/clean_sp_{ds}_1s_r{seed}.pt without touching legacy M1 packs.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from ws_ss_fs3d.core.paths import setup_sys_path

setup_sys_path()

from ws_ss_fs3d.core.graph_utils import compute_dbase_within_metric  # noqa: E402
from ws_ss_fs3d.core.ptv3_extractor import PTv3FeatureHooks, build_ptv3_model  # noqa: E402
from ws_ss_fs3d.core.superpoints import build_bounded_superpoints  # noqa: E402
from ws_ss_fs3d.std_gfs.regionplc_extract import (  # noqa: E402
    _load_dataset_meta,
    build_clip_lseg_embeddings,
    build_regionplc_model,
    regionplc_forward_scene,
)


def _norm_sp_192_torch(sp_d0: torch.Tensor, sp_d2: torch.Tensor) -> torch.Tensor:
    d0 = F.normalize(sp_d0.float(), dim=-1, eps=1e-6)
    d2 = F.normalize(sp_d2.float(), dim=-1, eps=1e-6)
    return F.normalize(torch.cat([d0, d2], dim=-1), dim=-1, eps=1e-6)


def _map_raw(seg_1d: np.ndarray, lut: np.ndarray) -> np.ndarray:
    out = np.full(seg_1d.shape, -1, dtype=np.int32)
    m = (seg_1d >= 0) & (seg_1d < lut.shape[0])
    out[m] = lut[seg_1d[m]]
    return out


def _prepare_scene_cpu(
    sc: str,
    ds: str,
    split_root: str,
    cache_dir: str,
    base_lut: np.ndarray,
    novel_lut: np.ndarray,
    nb: int,
    nn_: int,
    sp_kwargs: dict,
):
    """CPU worker: reads scene once, aligns to cached inverse_idx, builds bounded SPs & PTv3 voxel inputs."""
    d = os.path.join(split_root, sc)
    coord = np.load(os.path.join(d, "coord.npy")).astype(np.float32)
    color = np.load(os.path.join(d, "color.npy")).astype(np.float32)
    normal = np.load(os.path.join(d, "normal.npy")).astype(np.float32)
    raw_seg = (
        np.load(os.path.join(d, "segment.npy"))[:, 0].astype(np.int32)
        if ds == "scpp"
        else np.load(os.path.join(d, "segment200.npy")).reshape(-1).astype(np.int32)
    )
    inv = np.load(os.path.join(cache_dir, f"{sc}.npz"))["inverse_idx"].astype(np.int32)
    n_vox = int(inv.max()) + 1

    b_gt = _map_raw(raw_seg, base_lut)
    n_gt = _map_raw(raw_seg, novel_lut)

    # Representative point per cached 2cm voxel (exact 1-to-1 M_vox index parity with cache_dir inverse_idx)
    first_pt = np.empty(n_vox, dtype=np.int32)
    first_pt[inv] = np.arange(inv.shape[0], dtype=np.int32)
    v_coord_raw = coord[first_pt]
    v_color_raw = color[first_pt]
    v_normal_raw = normal[first_pt]

    # Known training Base label per 2cm voxel (strictly >=50% Base vote; ZERO novel/clutter GT used)
    v_cnt = np.bincount(inv, minlength=n_vox)
    v_b_cnt = np.zeros((n_vox, nb), dtype=np.int32)
    mb = b_gt >= 0
    if mb.any():
        np.add.at(v_b_cnt, (inv[mb], b_gt[mb]), 1)
    vb_best = v_b_cnt.argmax(axis=1)
    vb_max = v_b_cnt[np.arange(n_vox), vb_best]
    v_b = np.where(vb_max >= 0.5 * np.maximum(v_cnt, 1), vb_best, -1).astype(np.int32)

    # Zero-leakage bounded geometric superpoints (NO M1 merger)
    v_sp, n_sp = build_bounded_superpoints(v_coord_raw, v_color_raw, v_normal_raw, v_b, **sp_kwargs)
    sp_sizes = np.bincount(v_sp, minlength=n_sp).astype(np.int32)
    sp_base = np.full(n_sp, -1, dtype=np.int16)
    sp_base[v_sp] = v_b.astype(np.int16)

    # Exact PTv3 input transform: CenterShift(apply_z=True) -> grid_coord(0.02) -> CenterShift(False) -> NormalizeColor
    c_min, c_max = coord.min(axis=0), coord.max(axis=0)
    shift1 = np.array([(c_min[0] + c_max[0]) * 0.5, (c_min[1] + c_max[1]) * 0.5, c_min[2]], dtype=np.float32)
    c_csz_min = c_min - shift1
    v_coord_csz = v_coord_raw - shift1
    grid_coord = np.floor((v_coord_csz - c_csz_min) / 0.02).astype(np.int64)
    grid_coord = np.maximum(grid_coord, 0)
    vc_min, vc_max = v_coord_csz.min(axis=0), v_coord_csz.max(axis=0)
    v_coord_in = v_coord_csz - (vc_min + vc_max) * 0.5
    v_col_in = (v_color_raw / 127.5 - 1.0) if (v_color_raw.size > 0 and v_color_raw.max() > 1.5) else (v_color_raw * 2.0 - 1.0)
    ptv3_feat = np.concatenate([v_col_in, v_normal_raw], axis=1).astype(np.float32)

    # Full-res GT contingency table per clean superpoint (strictly for offline evaluation)
    C = nb + nn_
    gt_cls = np.full(raw_seg.shape[0], C, dtype=np.int32)
    mn = n_gt >= 0
    gt_cls[mb] = b_gt[mb]
    gt_cls[mn] = nb + n_gt[mn]
    sp_full = v_sp[inv]
    gt_mat = np.bincount(sp_full * (C + 1) + gt_cls, minlength=n_sp * (C + 1)).reshape(n_sp, C + 1).astype(np.int32)

    return dict(
        sc=sc,
        coord=coord,
        color=color,
        raw_seg=raw_seg,
        b_gt=b_gt,
        n_gt=n_gt,
        inv=inv,
        n_vox=n_vox,
        v_sp=v_sp,
        n_sp=n_sp,
        sp_sizes=sp_sizes,
        sp_base=sp_base,
        sp_full=sp_full,
        gt_mat=gt_mat,
        v_coord_in=v_coord_in,
        grid_coord=grid_coord,
        ptv3_feat=ptv3_feat,
    )


def extract_clean_sp(args, device: torch.device):
    t0 = time.time()
    ds = args.dataset
    gfs_root = Path(args.gfs_root)
    meta = _load_dataset_meta(ds, gfs_root)
    base_names, novel_names = meta["base_names"], meta["novel_names"]
    base_lut, novel_lut = meta["base_lut"], meta["novel_lut"]
    map_raw_fn = meta["map_raw"]
    room_fn = meta["room_fn"]
    nb, nn_ = len(base_names), len(novel_names)
    K = nb + nn_
    class_names = base_names + novel_names

    if ds == "sc200":
        data_root = args.data_root or "/data/jinhan/data/scannet200_gfs"
        split_root = os.path.join(data_root, "train")
        cache_dir = args.cache_dir or "/data/jinhan/sc200_cache"
        ptv3_ckpt = args.ptv3_ckpt or "/data/jinhan/weights/scannet200_ptv3_bk/model_best.pth"
    else:
        data_root = args.data_root or "/data/jinhan/data/ScanNetpp"
        split_root = os.path.join(data_root, "train_grid1mm_chunk6x6_stride3x3")
        cache_dir = args.cache_dir or "/data/jinhan/exp/20261213_gfs_std_scpp/cache"
        ptv3_ckpt = args.ptv3_ckpt or "/data/jinhan/weights/scannetpp_ptv3_bk/model_best.pth"

    # Match exact training scene list from cache_dir
    scenes = sorted([f[:-4] for f in os.listdir(cache_dir) if f.endswith(".npz")])
    if args.max_scenes > 0:
        scenes = scenes[: args.max_scenes]
    room_to_id = {}
    for sc in scenes:
        rm = room_fn(sc)
        if rm not in room_to_id:
            room_to_id[rm] = len(room_to_id)

    cls2scans = meta["load_regis"](data_root, k_shot=1, seed=args.regis_seed)
    scan_to_targets = {}
    sup_rooms = set()
    for ni in range(nn_):
        for oid, scn in cls2scans[ni]:
            scan_to_targets.setdefault(scn, []).append((ni, int(oid)))
            if scn in set(scenes):
                sup_rooms.add(room_to_id[room_fn(scn)])

    # Start & pre-warm ALL CPU workers BEFORE any CUDA initialization (clean fork, zero CUDA context!)
    n_workers = max(int(args.workers), 1)
    prefetch = max(n_workers * 2, 2)
    ex = ProcessPoolExecutor(max_workers=n_workers)
    list(ex.map(time.sleep, [0.02] * n_workers))
    try:
        # Reuse exact T_clip_norm + official point-level benchmark stats from Step-1 cache when present
        vlm_dir = Path(args.vlm_dir)
        old_vlm_pt = vlm_dir / f"regionplc_{ds}_1s_r{args.regis_seed}.pt"
        summary_json = vlm_dir / f"extract_summary_{ds}_1s_r{args.regis_seed}.json"
        point_bench = {}
        T_clip = None
        if summary_json.is_file():
            point_bench = json.loads(summary_json.read_text(encoding="utf-8")).get("point_bench", {})
        if old_vlm_pt.is_file():
            old_p = torch.load(str(old_vlm_pt), map_location="cpu", weights_only=False)
            if "T_clip_norm" in old_p and list(old_p.get("class_names", [])) == class_names:
                T_clip = old_p["T_clip_norm"].float().to(device)
                if not point_bench and "point_bench" in old_p:
                    point_bench = old_p["point_bench"]
            del old_p
        if T_clip is None:
            bpe_gz = str(Path(args.vit_pt).resolve().parent / "clip" / "bpe_simple_vocab_16e6.txt.gz")
            T_clip = build_clip_lseg_embeddings(class_names, args.vit_pt, bpe_gz, device)

        # Build BOTH frozen Stage-1 PTv3 and frozen RegionPLC on GPU
        ptv3_model = build_ptv3_model(ptv3_ckpt, num_classes=nb, device=device)
        ptv3_backbone = ptv3_model.backbone
        ptv3_backbone.eval()
        hooks = PTv3FeatureHooks(ptv3_backbone)

        cfg_vlm, vlm_model = build_regionplc_model(gfs_root, Path(args.vlm_ckpt), class_names, T_clip, device)
        T_clip_norm = F.normalize(vlm_model.task_head.cls_head.weight.detach().float(), dim=-1)  # (K, 512)

        sp_kwargs = dict(
            voxel_size=args.sp_voxel,
            normal_cos_thresh=args.sp_normal_cos,
            rgb_dist_thresh=args.sp_rgb_dist,
            max_cells=args.sp_max_cells,
            max_radius=args.sp_max_radius,
            dust_vox=args.sp_dust_vox,
            min_vox_absorb=args.sp_min_absorb,
        )
        print(
            f"[CLEAN_SP_INIT {ds.upper()} 1s r{args.regis_seed}] scenes={len(scenes)} rooms={len(room_to_id)} "
            f"workers={n_workers} sp_cfg={sp_kwargs}",
            flush=True,
        )

        z3d_list, vvlm_list, lgclip_list = [], [], []
        sp_sc_list, sp_vox_list, sp_base_list, sp_gt_list = [], [], [], []
        sp_offs = [0]
        v_sp_per_scene = {}

        sup_mask_list, sup_cls_list = [], []
        sup_3d_crop = [[] for _ in range(nn_)]
        sup_vlm_crop = [[] for _ in range(nn_)]
        sup_crop_rooms = [[] for _ in range(nn_)]
        sup_pts_per_cls = np.zeros(nn_, dtype=np.int64)
        min_sp_pos = 5

        max_sp_shares = []
        tot_u_pts = tot_b_in_u = tot_n_pts = tot_n_trap = 0

        def _submit(sc_name):
            return ex.submit(
                _prepare_scene_cpu,
                sc_name, ds, split_root, cache_dir, base_lut, novel_lut, nb, nn_, sp_kwargs,
            )

        t_loop = time.time()
        futs = {}
        next_sub = 0
        while next_sub < min(prefetch, len(scenes)):
            futs[next_sub] = _submit(scenes[next_sub])
            next_sub += 1

        for idx in range(len(scenes)):
            item = futs.pop(idx).result()
            if next_sub < len(scenes):
                futs[next_sub] = _submit(scenes[next_sub])
                next_sub += 1

            sc = item["sc"]
            n_vox = item["n_vox"]
            n_sp = item["n_sp"]
            v_sp = item["v_sp"]
            sp_sizes = item["sp_sizes"]
            sp_base = item["sp_base"]
            sp_full = item["sp_full"]
            rm_id = room_to_id[room_fn(sc)]

            # SP hygiene counters
            max_sp_shares.append(100.0 * float(sp_sizes.max()) / max(float(n_vox), 1.0))
            m_u_pt = sp_base[sp_full] < 0
            tot_u_pts += int(m_u_pt.sum())
            tot_b_in_u += int((m_u_pt & (item["b_gt"] >= 0)).sum())
            m_n_pt = item["n_gt"] >= 0
            tot_n_pts += int(m_n_pt.sum())
            tot_n_trap += int(((~m_u_pt) & m_n_pt).sum())

            # 1) Frozen PTv3 forward -> clean-SP 192d raw features
            v_sp_t = torch.from_numpy(v_sp).long().to(device)
            sp_cnt_t = torch.from_numpy(np.maximum(sp_sizes, 1)).float().to(device).unsqueeze(1)
            with torch.no_grad():
                batch = dict(
                    coord=torch.from_numpy(item["v_coord_in"]).to(device),
                    grid_coord=torch.from_numpy(item["grid_coord"]).to(device),
                    feat=torch.from_numpy(item["ptv3_feat"]).to(device),
                    offset=torch.tensor([n_vox], dtype=torch.long, device=device),
                )
                _ = ptv3_backbone(batch)
                d0, d2 = hooks.get_dec0_dec2()
                d0, d2 = d0.float(), d2.float()

                sp_d0 = torch.zeros((n_sp, d0.shape[1]), device=device, dtype=torch.float32)
                sp_d2 = torch.zeros((n_sp, d2.shape[1]), device=device, dtype=torch.float32)
                sp_d0.index_add_(0, v_sp_t, d0)
                sp_d2.index_add_(0, v_sp_t, d2)
                z3d_sp = _norm_sp_192_torch(sp_d0 / sp_cnt_t, sp_d2 / sp_cnt_t)  # (n_sp, 192)

                # 2) Frozen RegionPLC forward -> clean-SP 512d raw + native all-K lg_clip
                all_feats, _ = regionplc_forward_scene(vlm_model, cfg_vlm, item["coord"], item["color"], device)
                sp_full_t = torch.from_numpy(sp_full).long().to(device)
                sp_pt_cnt = torch.zeros((n_sp,), device=device, dtype=torch.float32)
                sp_pt_cnt.index_add_(0, sp_full_t, torch.ones((sp_full_t.shape[0],), device=device, dtype=torch.float32))
                v_sp_sum = torch.zeros((n_sp, 512), device=device, dtype=torch.float32)
                v_sp_sum.index_add_(0, sp_full_t, all_feats)
                v_sp_raw = v_sp_sum / sp_pt_cnt.clamp_min(1.0).unsqueeze(1)
                lg_sp = F.normalize(v_sp_raw, dim=-1) @ T_clip_norm.T  # (n_sp, K)

                # 3) Pure target-only 1-shot support extraction on the EXACT SAME clean v_sp
                sc_sup_mask = np.zeros(n_sp, dtype=bool)
                sc_sup_cls = np.full(n_sp, -1, dtype=np.int32)
                if sc in scan_to_targets:
                    raw_seg = item["raw_seg"]
                    inv_np = item["inv"]
                    sp_tot_pts = np.bincount(sp_full, minlength=n_sp).astype(np.float32)
                    for ni, oid in scan_to_targets[sc]:
                        m_pos_np = raw_seg == oid
                        n_pos = int(m_pos_np.sum())
                        if n_pos == 0:
                            continue
                        sup_pts_per_cls[ni] += n_pos

                        # Support mask for excluding support-target SPs from unlabeled PL eval/export
                        sp_pos_np = np.bincount(sp_full[m_pos_np], minlength=n_sp).astype(np.float32)
                        m_pure = (sp_base < 0) & (sp_pos_np >= 0.40 * np.maximum(sp_tot_pts, 1.0)) & (sp_pos_np > 0)
                        if not m_pure.any():
                            m_pure = (sp_base < 0) & (sp_pos_np > 0)
                        sc_sup_mask[m_pure] = True
                        sc_sup_cls[m_pure] = ni

                        # Exact point-weighted 3D + VLM cropped-SP features on the EXACT SAME keep_sp!
                        vox_pos = np.bincount(inv_np[m_pos_np], minlength=n_vox).astype(np.float32)
                        w_vox = torch.from_numpy(vox_pos).to(device)
                        pos_v = w_vox > 0.0
                        w_sum = w_vox[pos_v].sum().clamp_min(1.0)

                        m_pos_t = torch.from_numpy(m_pos_np).to(device)
                        f_pos_vlm = all_feats[m_pos_t]

                        sp_pos_t = torch.from_numpy(sp_pos_np).to(device)
                        keep_sp = torch.nonzero(sp_pos_t >= float(min_sp_pos), as_tuple=False).squeeze(-1)
                        if keep_sp.numel() > 0:
                            # 3D cropped SPs
                            c_d0 = torch.zeros((n_sp, d0.shape[1]), device=device, dtype=torch.float32)
                            c_d2 = torch.zeros((n_sp, d2.shape[1]), device=device, dtype=torch.float32)
                            c_d0.index_add_(0, v_sp_t[pos_v], d0[pos_v] * w_vox[pos_v].unsqueeze(1))
                            c_d2.index_add_(0, v_sp_t[pos_v], d2[pos_v] * w_vox[pos_v].unsqueeze(1))
                            den_c = sp_pos_t[keep_sp].clamp_min(1.0).unsqueeze(1)
                            z3_c = _norm_sp_192_torch(c_d0[keep_sp] / den_c, c_d2[keep_sp] / den_c).cpu()

                            # VLM cropped SPs (1-to-1 same keep_sp!)
                            c_vlm = torch.zeros((n_sp, 512), device=device, dtype=torch.float32)
                            c_vlm.index_add_(0, sp_full_t[m_pos_t], f_pos_vlm)
                            vv_c = (c_vlm[keep_sp] / den_c).cpu()

                            sup_3d_crop[ni].append(z3_c)
                            sup_vlm_crop[ni].append(vv_c)
                            sup_crop_rooms[ni].append(np.full((int(keep_sp.numel()),), rm_id, dtype=np.int64))
                        else:
                            # Exact m_pos instance mean fallback (still 100% pure target points & 1-to-1)
                            mu_d0 = (d0[pos_v] * w_vox[pos_v].unsqueeze(1)).sum(dim=0, keepdim=True) / w_sum
                            mu_d2 = (d2[pos_v] * w_vox[pos_v].unsqueeze(1)).sum(dim=0, keepdim=True) / w_sum
                            z3_i = _norm_sp_192_torch(mu_d0, mu_d2).cpu()
                            vv_i = f_pos_vlm.mean(dim=0, keepdim=True).cpu()
                            sup_3d_crop[ni].append(z3_i)
                            sup_vlm_crop[ni].append(vv_i)
                            sup_crop_rooms[ni].append(np.full((1,), rm_id, dtype=np.int64))

            z3d_list.append(z3d_sp.half().cpu())
            vvlm_list.append(v_sp_raw.half().cpu())
            lgclip_list.append(lg_sp.half().cpu())
            sp_sc_list.append(np.full(n_sp, rm_id, dtype=np.int32))
            sp_vox_list.append(sp_sizes)
            sp_base_list.append(sp_base)
            sp_gt_list.append(item["gt_mat"])
            sup_mask_list.append(sc_sup_mask)
            sup_cls_list.append(sc_sup_cls)
            sp_offs.append(sp_offs[-1] + n_sp)
            v_sp_per_scene[sc] = v_sp.astype(np.uint16) if n_sp < 65535 else v_sp.astype(np.int32)

            if (idx + 1) % 200 == 0 or (idx + 1) == len(scenes):
                el = time.time() - t_loop
                print(
                    f"  [CLEAN_SP {ds.upper()}] {idx+1}/{len(scenes)} ({el:.1f}s, {(idx+1)/max(el,1e-6):.1f} sc/s) "
                    f"sp_tot={sp_offs[-1]} max_sp={max(max_sp_shares):.2f}% Base_in_u={100.0*tot_b_in_u/max(tot_u_pts,1):.3f}%",
                    flush=True,
                )
    finally:
        ex.shutdown(wait=True)

    hooks.close()
    del ptv3_model, ptv3_backbone, vlm_model
    torch.cuda.empty_cache()

    z_3d_raw = torch.cat(z3d_list, dim=0)
    v_vlm_raw = torch.cat(vvlm_list, dim=0)
    lg_clip = torch.cat(lgclip_list, dim=0)
    sp_sc = np.concatenate(sp_sc_list, axis=0).astype(np.int64)
    sp_vox = np.concatenate(sp_vox_list, axis=0).astype(np.int32)
    sp_base = np.concatenate(sp_base_list, axis=0).astype(np.int16)
    sp_gt = np.concatenate(sp_gt_list, axis=0).astype(np.int32)
    sup_mask = np.concatenate(sup_mask_list, axis=0).astype(bool)
    sup_cls = np.concatenate(sup_cls_list, axis=0).astype(np.int32)

    # Compute Base within-class covariance whitening A_3d on pure Base superpoints (sp_base >= 0)
    b_idx = np.nonzero(sp_base >= 0)[0]
    z_db = z_3d_raw[b_idx].float().to(device)
    y_db = torch.from_numpy(sp_base[b_idx].astype(np.int64)).to(device)
    A_3d = compute_dbase_within_metric(z_db, y_db, nb).cpu()
    del z_db, y_db
    torch.cuda.empty_cache()

    sup_3d_out = [torch.cat(v, dim=0) if v else torch.zeros((0, 192)) for v in sup_3d_crop]
    sup_vlm_out = [torch.cat(v, dim=0) if v else torch.zeros((0, 512)) for v in sup_vlm_crop]
    sup_rm_out = [np.concatenate(v, axis=0).astype(np.int64) if v else np.zeros((0,), dtype=np.int64) for v in sup_crop_rooms]

    # Immediate apple-to-apple Stage-2 (b_gt < 0) hygiene & REF_sp_VLM_raw_K verification!
    unlab_np = (sp_base < 0) & (~sup_mask)
    r_raw = lg_clip.float().argmax(dim=1).numpy()
    p_rraw = np.where(unlab_np & (r_raw >= nb), r_raw - nb, -1).astype(np.int32)
    C = nb + nn_
    nov_gt_tot = sp_gt[unlab_np, nb:C].sum(axis=0).astype(np.float64)
    tp = np.zeros(nn_, dtype=np.float64)
    fp_in = np.zeros(nn_, dtype=np.float64)
    fp_bg = np.zeros(nn_, dtype=np.float64)
    for c in range(nn_):
        mc = unlab_np & (p_rraw == c)
        if mc.any():
            sub = sp_gt[mc].astype(np.float64)
            tp[c] = sub[:, nb + c].sum()
            fp_in[c] = sub[:, nb:C].sum() - tp[c]
            fp_bg[c] = sub[:, C].sum()
    iou_excl = np.where((nov_gt_tot + fp_in) > 0, tp / np.maximum(nov_gt_tot + fp_in, 1.0), 0.0) * 100.0
    iou_all = np.where((nov_gt_tot + fp_in + fp_bg) > 0, tp / np.maximum(nov_gt_tot + fp_in + fp_bg, 1.0), 0.0) * 100.0
    rec_c = np.where(nov_gt_tot > 0, tp / np.maximum(nov_gt_tot, 1.0), 0.0) * 100.0
    tp_s, fpi_s, fpb_s = float(tp.sum()), float(fp_in.sum()), float(fp_bg.sum())
    ref_sp_raw = dict(
        pl_miou=round(float(iou_excl.mean()), 2),
        pl_miou_all=round(float(iou_all.mean()), 2),
        p_all=round(100.0 * tp_s / max(tp_s + fpi_s + fpb_s, 1.0), 2),
        p_in=round(100.0 * tp_s / max(tp_s + fpi_s, 1.0), 2),
        rec=round(float(rec_c.mean()), 2),
        fp_bg_m=round(fpb_s / 1e6, 2),
        act_pct=round(100.0 * float(sp_gt[unlab_np & (p_rraw >= 0), nb:].sum()) / max(float(sp_gt[unlab_np, nb:].sum()), 1.0), 2),
        dead=int((tp <= 0).sum()),
    )

    sp_stats = dict(
        n_scenes=len(scenes),
        n_sp_tot=int(sp_offs[-1]),
        n_unlab_tot=int((sp_base < 0).sum()),
        n_base_tot=int((sp_base >= 0).sum()),
        max_sp_share_max=round(float(max(max_sp_shares)), 3),
        max_sp_share_mean=round(float(np.mean(max_sp_shares)), 3),
        base_in_unlab_pct=round(100.0 * float(tot_b_in_u) / max(float(tot_u_pts), 1.0), 4),
        nov_trapped_pct=round(100.0 * float(tot_n_trap) / max(float(tot_n_pts), 1.0), 4),
        sp_kwargs=sp_kwargs,
    )

    print(f"\n[HYGIENE {ds.upper()}] {sp_stats}", flush=True)
    print(f"[REF_sp_VLM_raw_K {ds.upper()}] {ref_sp_raw}", flush=True)
    if point_bench:
        print(f"[REF_pt_VLM_raw_K {ds.upper()}] {point_bench.get('VLM_raw_K')}", flush=True)
        print(f"[REF_pt_GFSVL_PS_AI {ds.upper()}] {point_bench.get('GFSVL_PS_AI')}", flush=True)

    if args.out_pt:
        os.makedirs(os.path.dirname(args.out_pt), exist_ok=True)
        payload = dict(
            dataset=ds,
            regis_seed=args.regis_seed,
            scenes=scenes,
            class_names=class_names,
            nb=nb,
            nn=nn_,
            room_to_id=room_to_id,
            sp_stats=sp_stats,
            v_sp_per_scene=v_sp_per_scene,
            sp_offs=sp_offs,
            sp_sc=sp_sc,
            sp_vox=sp_vox,
            sp_base=sp_base,
            sp_gt=sp_gt,
            z_3d_raw=z_3d_raw,
            A_3d=A_3d,
            v_vlm_raw=v_vlm_raw,
            lg_clip=lg_clip,
            T_clip_norm=T_clip_norm.cpu(),
            sup_3d_crop_raw=sup_3d_out,
            sup_vlm_crop_raw=sup_vlm_out,
            sup_crop_rooms=sup_rm_out,
            sup_mask=sup_mask,
            sup_cls=sup_cls,
            sup_pts_per_cls=sup_pts_per_cls,
            sup_rooms=sup_rooms,
            point_bench=point_bench,
            ref_sp_vlm_raw_k=ref_sp_raw,
        )
        torch.save(payload, args.out_pt)
        sz_mb = os.path.getsize(args.out_pt) / 1048576.0
        print(f"[SAVED] {args.out_pt} ({sz_mb:.1f} MB, total={time.time()-t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["sc200", "scpp"])
    ap.add_argument("--regis-seed", type=int, default=10)
    ap.add_argument("--gfs-root", default="/data/jinhan/code/GFS-VL")
    ap.add_argument("--vlm-ckpt", default="/data/jinhan/code/GFS-VL/pretrain_weights/sparseunet32_636.pth")
    ap.add_argument("--vlm-dir", default="/data/jinhan/vlm_cache")
    ap.add_argument("--vit-pt", default="/data/jinhan/vlm_cache/ViT-B-32.pt")
    ap.add_argument("--data-root", default="")
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--ptv3-ckpt", default="")
    ap.add_argument("--out-pt", default="")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-scenes", type=int, default=0)
    ap.add_argument("--sp-voxel", type=float, default=0.08)
    ap.add_argument("--sp-normal-cos", type=float, default=0.906)
    ap.add_argument("--sp-rgb-dist", type=float, default=0.28)
    ap.add_argument("--sp-max-cells", type=int, default=80)
    ap.add_argument("--sp-max-radius", type=float, default=0.50)
    ap.add_argument("--sp-dust-vox", type=int, default=8)
    ap.add_argument("--sp-min-absorb", type=int, default=32)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    extract_clean_sp(args, device)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
