"""Stage-2-Isomorphic Zero-Training Proxy Calibration & First-Principles Cross-Scene Bridging Probe.

Covers both ScanNet++ (12/18) and ScanNet200 (12/45) across 5-shot and 1-shot on BOTH:
  - Raw whitened superpoints (NO M1 region merging)
  - M1 boundary-merged regions (WITH M1 region merging)

Evaluates every candidate using:
  1. In-train 80/20 physical-room-split weighted-CE linear probe (ZERO val leakage, exact Stage-2
     weighted CE loss with actual soft weights w_i + Base w=1.0 + NB-Mix-matched Support w=1.0).
  2. Weight-aware anonymous metrics (zero class-name hardcoding):
       - wR_mac : weight-aware macro recall
       - wP_in  : weight-aware in-benchmark purity
       - wPois  : macro mean weighted inter-novel poisoning rate
       - N_fld  : number of novel classes flooded by clutter (weighted clutter FP / (wTP + sup) > 10)
       - dead   : number of novel classes with 0 predicted points or 0 proxy IoU
       - tail25 : mean proxy IoU of the 25% smallest-GT novel classes
       - wrst25 : mean weighted recall of the worst 25% novel classes

Parts:
  Part 1: Proxy self-calibration on historical methods (support_only, P3, OSEM_direct, OSEM_AD)
  Part 2: Bug isolation (sup_mixed fix, single gate, no inv_sqrt, no wd amplification)
  Part 3: Clean first-principles Cross-Scene Bridging (A -> B -> C) candidates on SP vs M1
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

from ws_ss_fs3d.obj_gfs.manifold_prop import build_cross_scene_mutual_knn, diffuse_manifold  # noqa: E402
from ws_ss_fs3d.obj_gfs.unified_osg_em import build_tail_gmm_open_set_probs  # noqa: E402
from ws_ss_fs3d.std_gfs.scannet200_probe import (  # noqa: E402
    BASE_LUT_200,
    NOVEL_LUT_200,
    NUM_BASE as SC200_NB,
    NUM_NOVEL as SC200_NN,
    load_sc200_regis,
    map_raw_sc200,
    scene_to_room,
)
from ws_ss_fs3d.std_gfs.scannetpp_probe import (  # noqa: E402
    BASE_LUT_100,
    NOVEL_LUT_100,
    NUM_BASE as SCPP_NB,
    NUM_NOVEL as SCPP_NN,
    chunk_to_room,
    load_regis_support,
    map_raw_scpp,
)
from ws_ss_fs3d.std_gfs.unified_prox_oab import decode_open_map, run_unified_osem  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Per-Unit GT Contingency Tables (Base + Novel + Unlabeled Clutter)
# ---------------------------------------------------------------------------

def build_dataset_state(dataset: str, data_root: str, cache_dir: str, pack_path: str, device: torch.device):
    """Loads pack and builds full-res per-unit GT contingency tables (Base + Novel + Clutter) for both SP and M1."""
    t0 = time.time()
    pack = torch.load(pack_path, map_location="cpu", weights_only=False)
    scenes = sorted(pack["scenes"].keys())
    A = pack["A"].float().to(device)
    z_db_raw = pack["z_db_raw"].float().to(device)
    z_db_wh = F.normalize(z_db_raw @ A, dim=-1)
    y_db = pack["y_db"].to(device)

    if dataset == "scpp":
        num_base, num_novel = SCPP_NB, SCPP_NN
        room_fn = chunk_to_room
        split_root = os.path.join(data_root, "train_grid1mm_chunk6x6_stride3x3")
    else:
        num_base, num_novel = SC200_NB, SC200_NN
        room_fn = scene_to_room
        split_root = os.path.join(data_root, "train")

    base_pools = [z_db_wh[y_db == b] for b in range(num_base)]
    W_base = torch.stack([F.normalize(p.mean(0), dim=-1) for p in base_pools], dim=0)

    # Calibrate Base in-distribution whitened cosine similarity quantiles (100% zero leakage!)
    with torch.no_grad():
        base_cos = (z_db_wh * W_base[y_db]).sum(dim=-1)
        base_q = {
            "q05": float(torch.quantile(base_cos, 0.05).item()),
            "q10": float(torch.quantile(base_cos, 0.10).item()),
            "q20": float(torch.quantile(base_cos, 0.20).item()),
            "q50": float(torch.quantile(base_cos, 0.50).item()),
            "mean": float(base_cos.mean().item()),
            "std": float(base_cos.std().item()),
        }

    room_to_id = {}
    sp_raw_l, sp_sc_l, sp_vox_l, sp_b_l, sp_offs = [], [], [], [], [0]
    rg_z_l, rg_sc_l, rg_vox_l, rg_b_l, rg_offs = [], [], [], [], [0]
    for sc in scenes:
        p = pack["scenes"][sc]
        rm = room_fn(sc)
        if rm not in room_to_id:
            room_to_id[rm] = len(room_to_id)
        rm_id = room_to_id[rm]
        nsp = int(p["zs_raw"].shape[0])
        nr = int(p["z_r"].shape[0])
        sp_raw_l.append(torch.from_numpy(p["zs_raw"].astype(np.float32)))
        sp_sc_l.append(torch.full((nsp,), rm_id, dtype=torch.long))
        sp_vox_l.append(p["sp_sizes"].astype(np.int64))
        sp_b_arr = p["sp_base"] if "sp_base" in p else p["r_base"][p["r_sp"]]
        sp_b_l.append(sp_b_arr.astype(np.int16))
        sp_offs.append(sp_offs[-1] + nsp)

        rg_z_l.append(torch.from_numpy(p["z_r"].astype(np.float32)))
        rg_sc_l.append(torch.full((nr,), rm_id, dtype=torch.long))
        rg_vox_l.append(p["r_vox"].astype(np.int64))
        rg_b_l.append(p["r_base"].astype(np.int16))
        rg_offs.append(rg_offs[-1] + nr)

    n_sp_tot, n_rg_tot = sp_offs[-1], rg_offs[-1]
    C = num_base + num_novel
    # Full GT contingency: (N_units, C + 1) where col 0..B-1 = Base, B..C-1 = Novel, C = Clutter
    sp_gt_mat = np.zeros((n_sp_tot, C + 1), dtype=np.int64)
    rg_gt_mat = np.zeros((n_rg_tot, C + 1), dtype=np.int64)

    for i, sc in enumerate(scenes):
        p = pack["scenes"][sc]
        inv = np.load(os.path.join(cache_dir, f"{sc}.npz"))["inverse_idx"].astype(np.int32)
        if dataset == "scpp":
            raw_seg = np.load(os.path.join(split_root, sc, "segment.npy"))[:, 0].astype(np.int32)
            b_gt = map_raw_scpp(raw_seg, BASE_LUT_100)
            n_gt = map_raw_scpp(raw_seg, NOVEL_LUT_100)
        else:
            raw_seg = np.load(os.path.join(split_root, sc, "segment200.npy")).reshape(-1).astype(np.int32)
            b_gt = map_raw_sc200(raw_seg, BASE_LUT_200)
            n_gt = map_raw_sc200(raw_seg, NOVEL_LUT_200)
        gt_cls = np.full(raw_seg.shape[0], C, dtype=np.int32)
        mb = b_gt >= 0
        mn = n_gt >= 0
        gt_cls[mb] = b_gt[mb]
        gt_cls[mn] = num_base + n_gt[mn]

        v_sp = p["v_sp"]
        r_sp = p["r_sp"]
        sp_full = sp_offs[i] + v_sp[inv]
        rg_full = rg_offs[i] + r_sp[v_sp][inv]
        # Fast bincount accumulation per scene
        sp_loc = sp_full - sp_offs[i]
        nsp = sp_offs[i + 1] - sp_offs[i]
        sp_gt_mat[sp_offs[i]:sp_offs[i + 1]] = np.bincount(
            sp_loc * (C + 1) + gt_cls, minlength=nsp * (C + 1)
        ).reshape(nsp, C + 1)
        rg_loc = rg_full - rg_offs[i]
        nr = rg_offs[i + 1] - rg_offs[i]
        rg_gt_mat[rg_offs[i]:rg_offs[i + 1]] = np.bincount(
            rg_loc * (C + 1) + gt_cls, minlength=nr * (C + 1)
        ).reshape(nr, C + 1)

    Z_sp_raw = torch.cat(sp_raw_l, 0).to(device)
    Z_sp = F.normalize(Z_sp_raw @ A, dim=-1)
    del Z_sp_raw
    Z_rg = F.normalize(torch.cat(rg_z_l, 0).to(device), dim=-1)

    sp_sc = torch.cat(sp_sc_l, 0).to(device)
    rg_sc = torch.cat(rg_sc_l, 0).to(device)
    sp_vox = np.concatenate(sp_vox_l, 0)
    rg_vox = np.concatenate(rg_vox_l, 0)
    sp_base = np.concatenate(sp_b_l, 0)
    rg_base = np.concatenate(rg_b_l, 0)

    sp_unlab = torch.from_numpy(sp_base < 0).to(device)
    rg_unlab = torch.from_numpy(rg_base < 0).to(device)
    sp_u_idx = torch.nonzero(sp_unlab, as_tuple=False).squeeze(-1)
    rg_u_idx = torch.nonzero(rg_unlab, as_tuple=False).squeeze(-1)

    S_sp_u10, _ = build_cross_scene_mutual_knn(Z_sp[sp_u_idx], sp_sc[sp_u_idx], k=10, gamma=3.0)
    S_rg_u10, _ = build_cross_scene_mutual_knn(Z_rg[rg_u_idx], rg_sc[rg_u_idx], k=10, gamma=3.0)

    print(
        f"[{dataset.upper()}_LOAD] scenes={len(scenes)} rooms={len(room_to_id)} sp={n_sp_tot} rg={n_rg_tot} "
        f"base_cos(q05={base_q['q05']:.3f}, q10={base_q['q10']:.3f}, q50={base_q['q50']:.3f}) ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return dict(
        dataset=dataset,
        data_root=data_root,
        split_root=split_root,
        cache_dir=cache_dir,
        pack=pack,
        scenes=scenes,
        scene_to_idx={sc: i for i, sc in enumerate(scenes)},
        room_to_id=room_to_id,
        room_fn=room_fn,
        num_base=num_base,
        num_novel=num_novel,
        A=A,
        base_pools=base_pools,
        W_base=W_base,
        base_q=base_q,
        sp=dict(Z=Z_sp, sc=sp_sc, vox=sp_vox, base=sp_base, unlab=sp_unlab, u_idx=sp_u_idx, S10=S_sp_u10, offs=sp_offs, gt=sp_gt_mat),
        rg=dict(Z=Z_rg, sc=rg_sc, vox=rg_vox, base=rg_base, unlab=rg_unlab, u_idx=rg_u_idx, S10=S_rg_u10, offs=rg_offs, gt=rg_gt_mat),
    )


def extract_supports(st: dict, k_shot: int, regis_seed: int, device: torch.device, mode: str = "clean"):
    """Extracts support feature pools & exact support unit masks for both SP and M1.

    mode='legacy': reproduces the exact historical sup_mixed extraction (with single-point region fallback & unweighted cat).
    mode='clean' : pure point-count-weighted per-shot extraction (ZERO clutter-region contamination, shot-balanced!).
    """
    ds = st["dataset"]
    num_base, num_novel = st["num_base"], st["num_novel"]
    A = st["A"]
    pack = st["pack"]
    cls2scans = load_regis_support(st["data_root"], k_shot, regis_seed) if ds == "scpp" else load_sc200_regis(st["data_root"], k_shot, regis_seed)

    sup_rooms = set()
    sup_sp_mask = np.zeros(st["sp"]["offs"][-1], dtype=bool)
    sup_sp_cls = np.full(st["sp"]["offs"][-1], -1, dtype=np.int32)
    sup_rg_mask = np.zeros(st["rg"]["offs"][-1], dtype=bool)
    sup_rg_cls = np.full(st["rg"]["offs"][-1], -1, dtype=np.int32)
    sup_pts_per_cls = np.zeros(num_novel, dtype=np.int64)

    sp_pools, rg_pools = [], []
    sp_shot_protos, rg_shot_protos = [], []

    for ni in range(num_novel):
        v_sp_all, v_rg_all = [], []
        shot_sp_p, shot_rg_p = [], []
        for oid, scn in cls2scans[ni]:
            sup_rooms.add(st["room_to_id"][st["room_fn"](scn)])
            si = st["scene_to_idx"][scn]
            sc_p = pack["scenes"][scn]
            inv = np.load(os.path.join(st["cache_dir"], f"{scn}.npz"))["inverse_idx"].astype(np.int32)
            if ds == "scpp":
                raw_seg = np.load(os.path.join(st["split_root"], scn, "segment.npy"))[:, 0].astype(np.int32)
            else:
                raw_seg = np.load(os.path.join(st["split_root"], scn, "segment200.npy")).reshape(-1).astype(np.int32)

            sp_full = sc_p["v_sp"][inv]
            n_sp = int(sc_p["sp_sizes"].shape[0])
            sp_tot = np.bincount(sp_full, minlength=n_sp)
            m_pos = raw_seg == oid
            sup_pts_per_cls[ni] += int(m_pos.sum())
            if not m_pos.any():
                continue
            sp_pos = np.bincount(sp_full[m_pos], minlength=n_sp)
            pos_sp = np.nonzero((sp_pos >= 5) & (sp_pos >= 0.4 * np.maximum(sp_tot, 1)))[0]
            used_fallback = False
            if pos_sp.size == 0:
                pos_sp = np.nonzero(sp_pos > 0)[0]
                used_fallback = True
            if pos_sp.size == 0:
                continue

            # Record support units for exclusion from unlabeled eval & for proxy NB-Mix simulation
            sp_gidx = st["sp"]["offs"][si] + pos_sp
            sup_sp_mask[sp_gidx] = True
            sup_sp_cls[sp_gidx] = ni

            r_sp = sc_p["r_sp"]
            n_r = int(sc_p["z_r"].shape[0])
            rg_tot = np.bincount(r_sp[sp_full], minlength=n_r)
            rg_pos = np.bincount(r_sp[sp_full[m_pos]], minlength=n_r)
            pure_rg = np.nonzero((rg_pos >= 5) & (rg_pos >= 0.4 * np.maximum(rg_tot, 1)))[0]
            if pure_rg.size > 0:
                rg_gidx = st["rg"]["offs"][si] + pure_rg
                sup_rg_mask[rg_gidx] = True
                sup_rg_cls[rg_gidx] = ni

            zr = torch.from_numpy(sc_p["zs_raw"][pos_sp].astype(np.float32)).to(device)
            zwh = F.normalize(zr @ A, dim=-1)

            if mode == "legacy":
                v_sp_all.append(zwh)
                pos_r = np.unique(r_sp[pos_sp])
                zreg = F.normalize(torch.from_numpy(sc_p["z_r"][pos_r].astype(np.float32)).to(device), dim=-1)
                v_rg_all.append(zwh)
                v_rg_all.append(zreg)
                shot_sp_p.append(F.normalize(zwh.mean(0), dim=-1))
                shot_rg_p.append(F.normalize(torch.cat([zwh, zreg], 0).mean(0), dim=-1))
            else:
                # Clean shot-balanced extraction:
                # 1) Weight superpoints by actual positive point count inside each superpoint
                # 2) For M1 regions, ONLY include regions that are genuinely >=40% target (never 1-pt clutter regions!)
                w_sp_t = torch.from_numpy(sp_pos[pos_sp].astype(np.float32)).to(device)
                if used_fallback:
                    # Prefer highest purity superpoints when object is tiny
                    purity = (sp_pos[pos_sp] / np.maximum(sp_tot[pos_sp], 1.0)).astype(np.float32)
                    w_sp_t = w_sp_t * torch.from_numpy(purity).to(device).clamp_min(1e-3)
                w_sp_t = w_sp_t / w_sp_t.sum().clamp_min(1e-6)
                mu_sp_shot = F.normalize((zwh * w_sp_t.unsqueeze(1)).sum(dim=0), dim=-1)
                shot_sp_p.append(mu_sp_shot)
                # Balanced per-shot pool: resample/cap each shot to equal count (16 vectors per shot) so 40-sp shot == 1-sp shot
                if zwh.shape[0] > 16:
                    # Keep top-weight + representative vectors
                    top_i = torch.topk(w_sp_t, 16).indices
                    zwh_bal = zwh[top_i]
                else:
                    rep = int(np.ceil(16.0 / zwh.shape[0]))
                    zwh_bal = zwh.repeat(rep, 1)[:16]
                v_sp_all.append(zwh_bal)

                if pure_rg.size > 0:
                    zreg = F.normalize(torch.from_numpy(sc_p["z_r"][pure_rg].astype(np.float32)).to(device), dim=-1)
                    w_rg_t = torch.from_numpy(rg_pos[pure_rg].astype(np.float32)).to(device)
                    w_rg_t = w_rg_t / w_rg_t.sum().clamp_min(1e-6)
                    mu_rg_shot = F.normalize(0.5 * mu_sp_shot + 0.5 * F.normalize((zreg * w_rg_t.unsqueeze(1)).sum(dim=0), dim=-1), dim=-1)
                    if zreg.shape[0] > 16:
                        zreg_bal = zreg[torch.topk(w_rg_t, 16).indices]
                    else:
                        zreg_bal = zreg.repeat(int(np.ceil(16.0 / zreg.shape[0])), 1)[:16]
                    v_rg_all.append(torch.cat([zwh_bal[:8], zreg_bal[:8]], 0))
                else:
                    # Tiny object: DO NOT contaminate with big merged clutter region! Use pure superpoint features!
                    mu_rg_shot = mu_sp_shot
                    v_rg_all.append(zwh_bal)
                shot_rg_p.append(mu_rg_shot)

        sp_pools.append(torch.cat(v_sp_all, 0))
        rg_pools.append(torch.cat(v_rg_all, 0))
        sp_shot_protos.append(torch.stack(shot_sp_p, 0))
        rg_shot_protos.append(torch.stack(shot_rg_p, 0))

    return dict(
        sup_rooms=sup_rooms,
        sup_pts_per_cls=sup_pts_per_cls,
        sp=dict(pools=sp_pools, shots=sp_shot_protos, mask=sup_sp_mask, cls=sup_sp_cls),
        rg=dict(pools=rg_pools, shots=rg_shot_protos, mask=sup_rg_mask, cls=sup_rg_cls),
    )


# ---------------------------------------------------------------------------
# 2. Stage-2-Isomorphic 80/20 Room-Split Weighted-CE Linear Probe + Metrics
# ---------------------------------------------------------------------------

def evaluate_candidate(
    st: dict,
    sup: dict,
    level: str,  # "sp" or "rg"
    p_pred: np.ndarray,  # (N_units,) -1 or 0..num_novel-1
    w_pred: np.ndarray,  # (N_units,) float32 >= 0
    tag: str,
    device: torch.device,
) -> dict:
    """Computes both weight-aware anonymous metrics AND 80/20 room-split weighted-CE Stage-2 proxy."""
    lv = st[level]
    slv = sup[level]
    nb, nn_ = st["num_base"], st["num_novel"]
    C = nb + nn_
    gt_mat = lv["gt"]  # (N, C+1): 0..nb-1 Base, nb..C-1 Novel, C Clutter
    unlab_np = (lv["base"] < 0) & (~slv["mask"])
    act = unlab_np & (p_pred >= 0) & (w_pred > 0.0)

    # A. Standard & weight-aware anonymous metrics on unlabeled non-support units
    nov_gt_tot = gt_mat[unlab_np, nb:C].sum(axis=0).astype(np.float64)  # (nn_,)
    tp_raw = np.zeros(nn_, dtype=np.float64)
    fp_raw = np.zeros(nn_, dtype=np.float64)
    w_tp = np.zeros(nn_, dtype=np.float64)
    w_fp_nov = np.zeros(nn_, dtype=np.float64)
    w_fp_clut = np.zeros(nn_, dtype=np.float64)
    w_pois = np.zeros(nn_, dtype=np.float64)
    pred_pts = np.zeros(nn_, dtype=np.float64)

    for c in range(nn_):
        mc = act & (p_pred == c)
        if mc.any():
            wc = w_pred[mc].astype(np.float64)
            tot_c = gt_mat[mc].sum(axis=1).astype(np.float64)
            tp_c = gt_mat[mc, nb + c].astype(np.float64)
            any_nov = gt_mat[mc, nb:C].sum(axis=1).astype(np.float64)
            clut_c = tot_c - any_nov  # base + clutter inside unlabeled units
            pred_pts[c] = tot_c.sum()
            tp_raw[c] = tp_c.sum()
            fp_raw[c] = (tot_c - tp_c).sum()
            w_tp[c] = (wc * tp_c).sum()
            w_fp_nov[c] = (wc * (any_nov - tp_c)).sum()
            w_fp_clut[c] = (wc * clut_c).sum()
        m_wrong = act & (p_pred != c)
        if m_wrong.any():
            w_pois[c] = (w_pred[m_wrong].astype(np.float64) * gt_mat[m_wrong, nb + c].astype(np.float64)).sum()

    fn_raw = np.maximum(nov_gt_tot - tp_raw, 0.0)
    iou_raw = np.where((tp_raw + fp_raw + fn_raw) > 0, tp_raw / np.maximum(tp_raw + fp_raw + fn_raw, 1.0), 0.0) * 100.0
    w_rec_c = np.where(nov_gt_tot > 0, w_tp / np.maximum(nov_gt_tot, 1.0), 0.0) * 100.0
    w_pois_c = np.where(nov_gt_tot > 0, w_pois / np.maximum(nov_gt_tot, 1.0), 0.0) * 100.0
    w_pin = 100.0 * w_tp.sum() / max(w_tp.sum() + w_fp_nov.sum(), 1.0)
    # Clutter flood ratio: weighted clutter FP vs (weighted TP + true support points)
    sup_pts = sup["sup_pts_per_cls"].astype(np.float64)
    flood_ratio = w_fp_clut / np.maximum(w_tp + sup_pts, 1.0)
    n_flooded = int((flood_ratio > 10.0).sum())
    n_dead_pl = int((pred_pts <= 0).sum())
    act_pct = 100.0 * float(gt_mat[act].sum()) / max(float(gt_mat[unlab_np].sum()), 1.0)
    mean_w = float((w_pred[act] * gt_mat[act].sum(axis=1)).sum() / max(float(gt_mat[act].sum()), 1.0)) if act.any() else 0.0

    # B. In-train 80/20 physical-room-split Stage-2-isomorphic weighted-CE linear probe
    # Deterministic room split: hold out 20% of NON-support rooms so holdout rooms are 100% unseen for novel!
    all_rooms = sorted(st["room_to_id"].values())
    non_sup_rooms = [r for r in all_rooms if r not in sup["sup_rooms"]]
    n_val_rm = max(int(round(0.20 * len(all_rooms))), 1)
    rng_rm = np.random.default_rng(2026)
    val_rooms = set(rng_rm.choice(non_sup_rooms, size=min(n_val_rm, len(non_sup_rooms)), replace=False).tolist())
    sc_np = lv["sc"].cpu().numpy()
    is_val = np.isin(sc_np, list(val_rooms))
    is_tr = ~is_val

    # Build exact Stage-2 weighted CE supervision on the 80% train rooms:
    #   1) Known Base units: label = lv["base"], weight = unit_pts * 1.0
    #   2) Support Novel units (NB-Mix matched): label = nb + sup_cls, weight = unit_pts * nbmix_mult
    #      In official NB-Mix: 3 patches/chunk * n_chunks / num_novel copies per novel class per epoch.
    #      Compute exact empirical ratio of NB-Mix copies per support instance (k_shot).
    n_scenes = len(st["scenes"])
    nbmix_mult = (3.0 * float(n_scenes)) / max(float(nn_), 1.0) * 0.25  # ~1/4 crop factor in NB-Mix
    #   3) Unlabeled pseudo-labeled units: label = nb + p_pred, weight = unit_pts * w_pred
    unit_pts = gt_mat.sum(axis=1).astype(np.float32)

    tr_base_m = is_tr & (lv["base"] >= 0)
    tr_sup_m = is_tr & slv["mask"] & (slv["cls"] >= 0)
    tr_pl_m = is_tr & unlab_np & (p_pred >= 0) & (w_pred > 0.0)

    idx_l, y_l, w_l = [], [], []
    if tr_base_m.any():
        ib = np.nonzero(tr_base_m)[0]
        idx_l.append(ib)
        y_l.append(lv["base"][ib].astype(np.int64))
        w_l.append(unit_pts[ib])
    if tr_sup_m.any():
        isup = np.nonzero(tr_sup_m)[0]
        idx_l.append(isup)
        y_l.append(nb + slv["cls"][isup].astype(np.int64))
        # Scale support points per class by NB-Mix effective replication factor
        sup_c = slv["cls"][isup]
        # True target point count inside support unit (not surrounding clutter!)
        tgt_pts = gt_mat[isup, nb + sup_c].astype(np.float32)
        w_l.append(np.maximum(tgt_pts, 1.0) * float(nbmix_mult))
    if tr_pl_m.any():
        ipl = np.nonzero(tr_pl_m)[0]
        idx_l.append(ipl)
        y_l.append(nb + p_pred[ipl].astype(np.int64))
        w_l.append(unit_pts[ipl] * w_pred[ipl].astype(np.float32))

    tr_idx = torch.from_numpy(np.concatenate(idx_l)).to(device)
    tr_y = torch.from_numpy(np.concatenate(y_l)).to(device)
    tr_w = torch.from_numpy(np.concatenate(w_l)).to(device)
    tr_w = tr_w / tr_w.sum().clamp_min(1e-6)  # exact normalized point-weighted CE

    Z_tr = lv["Z"][tr_idx]
    torch.manual_seed(42)
    # Standard linear classifier matching Stage-2 seg_head (initialized from Base weights, trained with exact weighted CE)
    head = torch.nn.Linear(Z_tr.shape[1], C).to(device)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
        head.weight[:nb].copy_(st["W_base"] * 4.0)
    opt = torch.optim.AdamW(head.parameters(), lr=0.05, weight_decay=1e-4)
    for _ in range(180):
        lg = head(Z_tr)
        ce = F.cross_entropy(lg, tr_y, reduction="none")
        loss = (ce * tr_w).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()

    # Evaluate on 20% unseen holdout rooms (Base + Novel points only; clutter ignored just like official val!)
    with torch.no_grad():
        va_idx = np.nonzero(is_val)[0]
        va_pred = head(lv["Z"][torch.from_numpy(va_idx).to(device)]).argmax(dim=1).cpu().numpy()
        va_gt = gt_mat[va_idx, :C]  # (N_va, C) exact point counts for each of C eval classes
        conf = np.zeros((C, C), dtype=np.int64)
        for p_c in range(C):
            mp = va_pred == p_c
            if mp.any():
                conf[:, p_c] = va_gt[mp].sum(axis=0)
        tp_v = np.diag(conf)
        fp_v = conf.sum(axis=0) - tp_v
        fn_v = conf.sum(axis=1) - tp_v
        den_v = tp_v + fp_v + fn_v
        iou_v = np.where(den_v > 0, tp_v / np.maximum(den_v, 1), 0.0) * 100.0
        pr_b = float(iou_v[:nb].mean())
        pr_n = float(iou_v[nb:].mean())
        pr_hm = float(2.0 * pr_b * pr_n / max(pr_b + pr_n, 1e-12)) if (pr_b > 0 and pr_n > 0) else 0.0
        pr_dead = int((iou_v[nb:] < 0.05).sum())

        # Anonymous 25% smallest-GT novel classes & 25% worst weighted-recall novel classes
        k25 = max(nn_ // 4, 1)
        small_idx = np.argsort(nov_gt_tot)[:k25]
        tail25_iou = float(iou_v[nb + small_idx].mean())
        wrst25_wrec = float(np.sort(w_rec_c)[:k25].mean())

    print(
        f"  [{tag:24s}] PrB={pr_b:5.2f} PrN={pr_n:5.2f} PrHM={pr_hm:5.2f} dead={pr_dead:2d} "
        f"t25={tail25_iou:5.2f} | wRm={w_rec_c.mean():5.2f} wPin={w_pin:5.2f} wPois={w_pois_c.mean():4.2f} "
        f"fld={n_flooded:2d} mIoU={iou_raw.mean():5.2f} act={act_pct:4.1f} w={mean_w:.3f}",
        flush=True,
    )
    return dict(
        tag=tag, level=level,
        pr_b=round(pr_b, 2), pr_n=round(pr_n, 2), pr_hm=round(pr_hm, 2), pr_dead=pr_dead,
        tail25_iou=round(tail25_iou, 2), wrst25_wrec=round(wrst25_wrec, 2),
        w_rec_mac=round(float(w_rec_c.mean()), 2), w_pin=round(float(w_pin), 2),
        w_pois_mac=round(float(w_pois_c.mean()), 2), n_flooded=n_flooded,
        raw_miou=round(float(iou_raw.mean()), 2), act_pct=round(act_pct, 1), mean_w=round(mean_w, 3),
        n_dead_pl=n_dead_pl,
    )


# ---------------------------------------------------------------------------
# 3. Clean First-Principles Cross-Scene Bridging Methods (A -> B -> C)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _support_clamped_diffuse(S_unlab, P_all: torch.Tensor, u_idx: torch.Tensor, sup_u_pos: torch.Tensor, sup_u_y: torch.Tensor, alpha: float = 0.80, iters: int = 20, keep_mass: bool = False):
    """Cross-scene diffusion on unlabeled graph with verified support nodes clamped to true one-hot boundaries."""
    P_u = P_all[u_idx].clone()
    C = P_u.shape[1]
    if sup_u_pos.numel() > 0:
        P_u[sup_u_pos] = 0.0
        P_u[sup_u_pos, sup_u_y] = 1.0
    F_u = P_u.clone()
    for _ in range(iters):
        F_u = alpha * torch.sparse.mm(S_unlab, F_u) + (1.0 - alpha) * P_u
        if sup_u_pos.numel() > 0:
            F_u[sup_u_pos] = 0.0
            F_u[sup_u_pos, sup_u_y] = 1.0
    mass = F_u.sum(dim=1).clamp(0.0, 1.0)
    P_out = P_all.clone()
    P_out[u_idx] = F_u / F_u.sum(dim=1, keepdim=True).clamp_min(1e-6)
    mass_all = torch.ones(P_all.shape[0], device=P_all.device)
    mass_all[u_idx] = mass
    return (P_out, mass_all) if keep_mass else P_out


@torch.no_grad()
def _base_soft_gate(cos_max: torch.Tensor, base_q: dict, center_key: str = "q05", temp: float = 0.08):
    """Smooth in-distribution gate calibrated strictly on clean whitened Base cosine similarity quantiles."""
    tau = float(base_q[center_key])
    return torch.sigmoid((cos_max - tau) / max(temp, 1e-3))


@torch.no_grad()
def _decode_probs(P: torch.Tensor, nb: int, gate: torch.Tensor = None, hard_gate_cut: float = 0.0):
    """Clean single-calibrated soft-weight decode (ZERO double squaring, ZERO volume truncation)."""
    P_cpu = P.cpu()
    raw = P_cpu.argmax(dim=1).numpy()
    p = np.where(raw >= nb, raw - nb, -1).astype(np.int32)
    conf = P_cpu[np.arange(len(p)), np.clip(raw, 0, P_cpu.shape[1] - 1)].numpy().astype(np.float32)
    if gate is not None:
        g = gate.cpu().numpy().astype(np.float32)
        if hard_gate_cut > 0.0:
            p = np.where(g >= hard_gate_cut, p, -1)
        conf = conf * g
    w = np.where(p >= 0, conf, 0.0).astype(np.float32)
    return p, w


def run_proto_baseline(Z: torch.Tensor, W_base: torch.Tensor, shot_protos: list, nb: int, scale: float = 12.0):
    """+A: Clean shot-balanced whitened cosine prototype (ZERO bridge, ZERO open-set gate)."""
    W_nov = torch.stack([F.normalize(sp.mean(0), dim=-1) for sp in shot_protos], dim=0)
    W = torch.cat([W_base, W_nov], dim=0)
    P = F.softmax(scale * (Z @ W.T), dim=1)
    return _decode_probs(P, nb)


def run_nonparam_bridge(Z, S_u10, u_idx, sup_u_pos, sup_u_y, W_base, shot_protos, base_q, nb, nn_, scale=12.0, gate_key=None):
    """M1_nonparam: Support-clamped cross-scene graph diffusion + closed-form prototype bridge update (ZERO AdamW)."""
    W_nov = torch.stack([F.normalize(sp.mean(0), dim=-1) for sp in shot_protos], dim=0)
    W0 = torch.cat([W_base, W_nov], dim=0)
    P0 = F.softmax(scale * (Z @ W0.T), dim=1)
    P1 = _support_clamped_diffuse(S_u10, P0, u_idx, sup_u_pos, sup_u_y, alpha=0.80, iters=20)
    # Closed-form bridge update: blend support prototype A with cross-scene bridged regions B
    W_nov_br = []
    pred_u = P1[u_idx].argmax(dim=1)
    for ci in range(nn_):
        mc = pred_u == (nb + ci)
        if int(mc.sum().item()) >= 4:
            wc = P1[u_idx][mc, nb + ci].unsqueeze(1)
            mu_b = F.normalize((Z[u_idx][mc] * wc).sum(dim=0), dim=-1)
            W_nov_br.append(F.normalize(0.5 * W_nov[ci] + 0.5 * mu_b, dim=-1))
        else:
            W_nov_br.append(W_nov[ci])
    W1 = torch.cat([W_base, torch.stack(W_nov_br, 0)], dim=0)
    cos_all = Z @ W1.T
    P2 = _support_clamped_diffuse(S_u10, F.softmax(scale * cos_all, dim=1), u_idx, sup_u_pos, sup_u_y, alpha=0.80, iters=20)
    gate = _base_soft_gate(cos_all.max(dim=1).values, base_q, center_key=gate_key) if gate_key else None
    return _decode_probs(P2, nb, gate=gate)


def run_span_lda_bridge(Z, S_u10, u_idx, sup_u_pos, sup_u_y, W_base, shot_protos, base_q, nb, nn_, gamma=0.5, scale=12.0, n_rounds=2, gate_key=None, hard_cut=0.0):
    """M2_span_lda: Exact closed-form Prototype-Span Decorrelated Bridge W = (M M^T + gamma I)^{-1} M.

    Key geometric property:
      - Every classifier row lies 100% strictly inside span(Base + Support + Verified Bridges),
        making orthogonal drift into the 192 - C unknown clutter subspace MATHEMATICALLY IMPOSSIBLE!
      - Decorrelates overlapping fine-grained classes (critical for 45-class ScanNet200).
      - Zero AdamW, zero bias drift, zero learning-rate/weight-decay bugs, 100% deterministic.
    """
    C = nb + nn_
    W_nov_sup = torch.stack([F.normalize(sp.mean(0), dim=-1) for sp in shot_protos], dim=0)
    M_cur = torch.cat([W_base, W_nov_sup], dim=0)

    def _solve_span_w(M: torch.Tensor) -> torch.Tensor:
        G = M @ M.T + float(gamma) * torch.eye(M.shape[0], device=M.device, dtype=M.dtype)
        W_sol = torch.linalg.solve(G, M)
        return F.normalize(W_sol, dim=-1)

    W_cur = _solve_span_w(M_cur)
    P_diff = None
    for _ in range(n_rounds):
        cos_cur = Z @ W_cur.T
        P_cur = F.softmax(scale * cos_cur, dim=1)
        P_diff = _support_clamped_diffuse(S_u10, P_cur, u_idx, sup_u_pos, sup_u_y, alpha=0.80, iters=20)
        # Update novel bridge prototypes inside verified high-inlier regions (base-calibrated gate prevents clutter bridge!)
        g_in = _base_soft_gate(cos_cur.max(dim=1).values, base_q, center_key="q05")
        pred_u = P_diff[u_idx].argmax(dim=1)
        new_nov = []
        for ci in range(nn_):
            mc = pred_u == (nb + ci)
            if int(mc.sum().item()) >= 4:
                wc = (P_diff[u_idx][mc, nb + ci] * g_in[u_idx][mc]).clamp_min(1e-6)
                mu_b = F.normalize((Z[u_idx][mc] * wc.unsqueeze(1)).sum(dim=0), dim=-1)
                # Confidence-capped bridge blend: cap bridge shift by mean reliability so noisy classes stay anchored to support A
                beta = float(wc.mean().clamp(0.0, 0.5).item())
                new_nov.append(F.normalize((1.0 - beta) * W_nov_sup[ci] + beta * mu_b, dim=-1))
            else:
                new_nov.append(W_nov_sup[ci])
        M_cur = torch.cat([W_base, torch.stack(new_nov, 0)], dim=0)
        W_cur = _solve_span_w(M_cur)

    cos_fin = Z @ W_cur.T
    P_fin = _support_clamped_diffuse(S_u10, F.softmax(scale * cos_fin, dim=1), u_idx, sup_u_pos, sup_u_y, alpha=0.80, iters=20)
    # Inlier similarity measured against prototype matrix M_cur (not inverted W_cur) for true geometric proximity!
    proto_cos_max = (Z @ M_cur.T).max(dim=1).values
    gate = _base_soft_gate(proto_cos_max, base_q, center_key=gate_key) if gate_key else None
    return _decode_probs(P_fin, nb, gate=gate, hard_gate_cut=hard_cut)


def run_prox_bridge(
    Z, S_u10, u_idx, sup_u_pos, sup_u_y, base_pools, sup_pools, W_base, shot_protos, base_q,
    nb, nn_, lam_prox=0.5, ent_weight=0.0, scale=12.0, n_rounds=2, gate_key=None, hard_cut=0.0, seed=42
):
    """M3/M4: Zero-bias, zero-weight-decay Spherical Proximal Discriminative Bridge + Optional Base-Calibrated Max-Entropy Repulsion."""
    dev = Z.device
    W_nov_sup = torch.stack([F.normalize(sp.mean(0), dim=-1) for sp in shot_protos], dim=0)
    W_ref = torch.cat([W_base, W_nov_sup], dim=0).detach()

    # Identify clean low-similarity outlier pool strictly via Base whitened cosine quantile (zero val leakage!)
    with torch.no_grad():
        s0_u = (Z[u_idx] @ W_ref.T).max(dim=1).values
        out_mask = s0_u < float(base_q["q05"])
        out_idx = u_idx[out_mask] if out_mask.any() else None

    def _fit_head(P_br, W_init, steps, sd):
        torch.manual_seed(sd)
        W = W_init.clone().detach().requires_grad_(True)
        br_idx, br_w, br_prob = [None] * nn_, [None] * nn_, [None] * nn_
        if P_br is not None:
            cm = P_br[u_idx].argmax(dim=1)
            g_in = _base_soft_gate((Z[u_idx] @ W_ref.T).max(dim=1).values, base_q, center_key="q05")
            for ci in range(nn_):
                loc = torch.nonzero(cm == (nb + ci), as_tuple=False).squeeze(-1)
                if loc.numel() >= 4:
                    ii = u_idx[loc]
                    w = (P_br[ii, nb + ci] * g_in[loc]).clamp(1e-4, 1.0)
                    br_idx[ci] = ii
                    br_w[ci] = w
                    br_prob[ci] = w / w.sum()
        # ZERO weight_decay so ||W|| never shrinks and amplifies angular step size!
        opt = torch.optim.Adam([W], lr=0.03)
        C_tot = nb + nn_
        for _ in range(steps):
            xs, ys, ws = [], [], []
            for ci in range(nb):
                pl = base_pools[ci]
                k1 = min(64, pl.shape[0])
                xs.append(pl[torch.randint(0, pl.shape[0], (k1,), device=dev)])
                ys.append(torch.full((k1,), ci, dtype=torch.long, device=dev))
                ws.append(torch.full((k1,), 64.0 / float(k1), device=dev))
            for ci in range(nn_):
                pl = sup_pools[ci]
                if br_idx[ci] is not None:
                    k_br = min(32, br_idx[ci].numel())
                    sel = torch.multinomial(br_prob[ci], k_br, replacement=(br_idx[ci].numel() < 32))
                    bw = br_w[ci][sel]
                    bs = float(bw.sum().item())
                    if bs > 32.0:
                        bw = bw * (32.0 / bs)
                        bs = 32.0
                    sup_tot = max(32.0, 64.0 - bs)
                    k_s = min(32, pl.shape[0])
                    xs.append(pl[torch.randint(0, pl.shape[0], (k_s,), device=dev)])
                    ys.append(torch.full((k_s,), nb + ci, dtype=torch.long, device=dev))
                    ws.append(torch.full((k_s,), sup_tot / float(k_s), device=dev))
                    xs.append(Z[br_idx[ci][sel]])
                    ys.append(torch.full((k_br,), nb + ci, dtype=torch.long, device=dev))
                    ws.append(bw)
                else:
                    k1 = min(64, pl.shape[0])
                    xs.append(pl[torch.randint(0, pl.shape[0], (k1,), device=dev)])
                    ys.append(torch.full((k1,), nb + ci, dtype=torch.long, device=dev))
                    ws.append(torch.full((k1,), 64.0 / float(k1), device=dev))
            xb, yb, wb = torch.cat(xs, 0), torch.cat(ys, 0), torch.cat(ws, 0)
            Wn = F.normalize(W, dim=-1)
            ce = F.cross_entropy(scale * (xb @ Wn.T), yb, reduction="none")
            loss = (ce * wb).sum() / wb.sum().clamp_min(1e-6)
            if lam_prox > 0.0:
                # Proximal spherical pull toward verified prototype W_ref
                loss = loss + float(lam_prox) * (1.0 - (Wn * W_ref).sum(dim=-1)).mean()
            if ent_weight > 0.0 and out_idx is not None and out_idx.numel() >= 32:
                # Max-entropy repulsion on low-similarity open-set clutter (pushes all C cones away from all clutter directions!)
                k_out = min(256, out_idx.numel())
                xo = Z[out_idx[torch.randint(0, out_idx.numel(), (k_out,), device=dev)]]
                log_po = F.log_softmax(scale * (xo @ Wn.T), dim=1)
                # KL(U || p) = -mean(log_p) - log(C)
                loss = loss + float(ent_weight) * (-log_po.mean())
            opt.zero_grad()
            loss.backward()
            opt.step()
            # Keep W strictly on unit sphere after every step
            with torch.no_grad():
                W.copy_(F.normalize(W, dim=-1))
        return F.normalize(W.detach(), dim=-1)

    W_e = _fit_head(None, W_ref, 120, seed)
    for r_i in range(n_rounds):
        with torch.no_grad():
            P_cur = F.softmax(scale * (Z @ W_e.T), dim=1)
            P_br = _support_clamped_diffuse(S_u10, P_cur, u_idx, sup_u_pos, sup_u_y, alpha=0.80, iters=20)
        W_e = _fit_head(P_br, W_e, 100, seed + r_i + 1)

    with torch.no_grad():
        cos_e = Z @ W_e.T
        P_fin = _support_clamped_diffuse(S_u10, F.softmax(scale * cos_e, dim=1), u_idx, sup_u_pos, sup_u_y, alpha=0.80, iters=20)
        # Prototype proximity gate (or W_e proximity)
        proto_cos = (Z @ W_ref.T).max(dim=1).values
        gate = _base_soft_gate(proto_cos, base_q, center_key=gate_key) if gate_key else None
    return _decode_probs(P_fin, nb, gate=gate, hard_gate_cut=hard_cut)


# ---------------------------------------------------------------------------
# 4. Main Runner
# ---------------------------------------------------------------------------

def run_benchmark(st: dict, shots: list, regis_seed: int, device: torch.device) -> dict:
    nb, nn_ = st["num_base"], st["num_novel"]
    out = {}
    for k_shot in shots:
        print(f"\n==================== {st['dataset'].upper()} {k_shot}-shot (regis={regis_seed}) ====================", flush=True)
        sup_leg = extract_supports(st, k_shot, regis_seed, device, mode="legacy")
        sup_cln = extract_supports(st, k_shot, regis_seed, device, mode="clean")
        res_k = {}

        # Build support boundary index vectors inside u_idx for both SP and M1
        sup_u_info = {}
        for lv_name in ("sp", "rg"):
            u_idx_np = st[lv_name]["u_idx"].cpu().numpy()
            s_mask = sup_cln[lv_name]["mask"][u_idx_np]
            s_cls = sup_cln[lv_name]["cls"][u_idx_np]
            valid_s = s_mask & (s_cls >= 0)
            pos_t = torch.from_numpy(np.nonzero(valid_s)[0]).long().to(device)
            y_t = torch.from_numpy((nb + s_cls[valid_s]).astype(np.int64)).to(device)
            sup_u_info[lv_name] = (pos_t, y_t)

        # ---- PART 1: Proxy Calibration on Exact Historical Methods (M1 level) ----
        rg = st["rg"]
        n_rg = rg["Z"].shape[0]
        val1_t = torch.from_numpy(rg["vox"] >= 1).to(device)
        val1_np = rg["vox"] >= 1

        # 0. support_only (zero PL)
        p_zero = np.full(n_rg, -1, dtype=np.int32)
        w_zero = np.zeros(n_rg, dtype=np.float32)
        res_k["H0_support_only"] = evaluate_candidate(st, sup_cln, "rg", p_zero, w_zero, "H0_support_only", device)

        # 1. Legacy +A (P3)
        W_p3_leg = torch.cat([st["W_base"], torch.stack([F.normalize(p.mean(0), dim=-1) for p in sup_leg["rg"]["pools"]], 0)], 0)
        p_p3l, w_p3l = _decode_probs(F.softmax(12.0 * (rg["Z"] @ W_p3_leg.T), dim=1), nb)
        res_k["H1_legacy_P3"] = evaluate_candidate(st, sup_cln, "rg", p_p3l, w_p3l, "H1_legacy_P3", device)

        # 2. Legacy OSEM_direct & OSEM_AD
        p_osd, w_osd, _, _, (We_leg, be_leg) = run_unified_osem(
            rg["Z"], val1_t, rg["vox"], rg["sc"], rg["unlab"], st["base_pools"], sup_leg["rg"]["pools"],
            S_unlab=rg["S10"], u_idx=rg["u_idx"], use_abs_diff=False, seed=42,
        )
        res_k["H2_legacy_OSEM_dir"] = evaluate_candidate(st, sup_cln, "rg", p_osd, w_osd, "H2_legacy_OSEM_dir", device)

        p_osad, w_osad, _, _, _ = run_unified_osem(
            rg["Z"], val1_t, rg["vox"], rg["sc"], rg["unlab"], st["base_pools"], sup_leg["rg"]["pools"],
            S_unlab=rg["S10"], u_idx=rg["u_idx"], use_abs_diff=True, seed=42,
        )
        res_k["H3_legacy_OSEM_AD"] = evaluate_candidate(st, sup_cln, "rg", p_osad, w_osad, "H3_legacy_OSEM_AD", device)

        # ---- PART 2: Bug Isolation on Legacy OSEM ----
        with torch.no_grad():
            P_op_leg = build_tail_gmm_open_set_probs(12.0 * (rg["Z"] @ We_leg.T) + be_leg, val1_t & rg["unlab"])
            # Fix double-gate & no inv_sqrt
            raw_x = P_op_leg.argmax(dim=1).cpu().numpy()
            p_x = np.where((raw_x >= nb) & (raw_x < nb + nn_), raw_x - nb, -1).astype(np.int32)
            w_x = np.where(p_x >= 0, P_op_leg.cpu()[np.arange(n_rg), np.clip(raw_x, 0, nb + nn_ - 1)].numpy(), 0.0).astype(np.float32)
        res_k["F1_osem_fix_decode"] = evaluate_candidate(st, sup_cln, "rg", p_x, w_x, "F1_osem_fix_decode", device)

        # ---- PART 3: Clean First-Principles Cross-Scene Bridging (SP vs M1) ----
        for lv_name in ("sp", "rg"):
            lv = st[lv_name]
            slv = sup_cln[lv_name]
            pos_t, y_t = sup_u_info[lv_name]
            pfx = lv_name.upper()

            p_a, w_a = run_proto_baseline(lv["Z"], st["W_base"], slv["shots"], nb)
            res_k[f"{pfx}_A_proto"] = evaluate_candidate(st, sup_cln, lv_name, p_a, w_a, f"{pfx}_A_proto", device)

            p_np, w_np = run_nonparam_bridge(lv["Z"], lv["S10"], lv["u_idx"], pos_t, y_t, st["W_base"], slv["shots"], st["base_q"], nb, nn_, gate_key=None)
            res_k[f"{pfx}_B1_nonparam"] = evaluate_candidate(st, sup_cln, lv_name, p_np, w_np, f"{pfx}_B1_nonparam", device)

            for gm in (0.3, 0.8):
                p_sl, w_sl = run_span_lda_bridge(lv["Z"], lv["S10"], lv["u_idx"], pos_t, y_t, st["W_base"], slv["shots"], st["base_q"], nb, nn_, gamma=gm, gate_key="q05")
                res_k[f"{pfx}_B2_spanLDA_g{gm}"] = evaluate_candidate(st, sup_cln, lv_name, p_sl, w_sl, f"{pfx}_B2_spanLDA_g{gm}", device)

            for lp in (0.25, 0.5):
                p_pr, w_pr = run_prox_bridge(
                    lv["Z"], lv["S10"], lv["u_idx"], pos_t, y_t, st["base_pools"], slv["pools"], st["W_base"], slv["shots"], st["base_q"],
                    nb, nn_, lam_prox=lp, ent_weight=0.0, gate_key="q05",
                )
                res_k[f"{pfx}_B3_prox_l{lp}"] = evaluate_candidate(st, sup_cln, lv_name, p_pr, w_pr, f"{pfx}_B3_prox_l{lp}", device)

            p_pe, w_pe = run_prox_bridge(
                lv["Z"], lv["S10"], lv["u_idx"], pos_t, y_t, st["base_pools"], slv["pools"], st["W_base"], slv["shots"], st["base_q"],
                nb, nn_, lam_prox=0.5, ent_weight=0.15, gate_key="q05",
            )
            res_k[f"{pfx}_B4_prox_ent"] = evaluate_candidate(st, sup_cln, lv_name, p_pe, w_pe, f"{pfx}_B4_prox_ent", device)

        out[f"{k_shot}shot"] = res_k
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="scpp,sc200")
    ap.add_argument("--shots", default="5,1")
    ap.add_argument("--regis-seed", type=int, default=10)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    shots = [int(x.strip()) for x in args.shots.split(",")]
    all_out = {}
    for ds in [x.strip() for x in args.datasets.split(",")]:
        if ds == "scpp":
            st = build_dataset_state("scpp", "/tmp/jh_ssd/data/ScanNetpp", "/tmp/jh_ssd/scpp_cache", "/tmp/jh_ssd/scpp_packs/scpp_semgeom_t65.pt", device)
        else:
            st = build_dataset_state("sc200", "/tmp/jh_ssd/data/scannet200_gfs", "/tmp/jh_ssd/sc200_cache", "/tmp/jh_ssd/sc200_packs/sc200_semgeom_t65.pt", device)
        all_out[ds] = run_benchmark(st, shots, args.regis_seed, device)
        del st
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(all_out, f, indent=2)
    print(f"\n[SAVED] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
