"""Priority 1 (.pt export + voxel mass diag) & Priority 2 (3 offline 5-min probes) on clean stripped W2 base.

Modes:
  1. --mode export_p1:
       Exports clean stripped W2_Phi_c0.5 pseudo-label .pt files (192d dec0+dec2 with std1.0 & std1.28,
       and pure 128d dec2 with std1.0), saves learned whitening A & prototypes W for Priority-2 Item 4,
       and prints Priority-3 2cm voxel support-vs-PL per-class mass distribution.
  2. --mode p2_offline:
       Runs all 3 Priority-2 5-minute offline probes across all 4 regimes (SCPP 5s/1s, SC200 5s/1s)
       strictly on top of the clean stripped W2_Phi_c0.5_std1.0_br8 base:
         - Base: CLEAN_W2_192d (dec0+dec2) & CLEAN_W2_128d (pure dec2)
         - Probe 1: Multi-prototype growth (support primary + 1..2 complementary bridge sub-prototypes)
         - Probe 2: One-step closed-form discriminant decorrelation + single diffusion (zero Adam, zero 2-round)
         - Probe 3: Pure point-level virtual support nodes grafted into cross-scene mutual-kNN graph S10
"""

import argparse
import json
import math
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from ws_ss_fs3d.core.paths import setup_sys_path

setup_sys_path()

from pointcept.datasets.transform import CenterShift, GridSample, NormalizeColor  # noqa: E402
from ws_ss_fs3d.core.ptv3_extractor import PTv3FeatureHooks, build_ptv3_model  # noqa: E402
from ws_ss_fs3d.core.superpoints import build_geometric_superpoints  # noqa: E402
from ws_ss_fs3d.methods.bridging import compute_dbase_within_metric  # noqa: E402
from ws_ss_fs3d.std_gfs.scannet200_probe import load_sc200_regis  # noqa: E402
from ws_ss_fs3d.std_gfs.scannetpp_probe import (  # noqa: E402
    _norm_sp_192,
    build_cross_scene_mutual_knn,
    chunk_to_room,
    load_regis_support,
)
from ws_ss_fs3d.std_gfs.scannet200_probe import scene_to_room  # noqa: E402
from ws_ss_fs3d.std_gfs.strip_magic_probe import (  # noqa: E402
    _pack_labeled_tensors,
    build_peeled_open_probs,
    run_peeled_bridge,
)
from ws_ss_fs3d.std_gfs.unified_bg_refactor_probe import _compute_full_diagnostics  # noqa: E402
from ws_ss_fs3d.std_gfs.unified_bridge_clean import support_clamped_open_diffuse  # noqa: E402
from ws_ss_fs3d.std_gfs.unified_bridge_probe import build_dataset_state, evaluate_candidate  # noqa: E402
from ws_ss_fs3d.std_gfs.unified_bridge_sweep import decode_single_clean, extract_pure_unweighted_pools  # noqa: E402


@torch.no_grad()
def extract_raw_mpos_d0_d2_with_rooms(
    st: dict, ckpt_path: str, k_shot: int, regis_seed: int, device: torch.device,
    grid_size: float = 0.02, sp_voxel: float = 0.08, sp_normal_cos: float = 0.85, min_sp_pos: int = 5,
):
    """Forwards unique support scans once; returns raw (d0, d2, room_id, vox_count) per novel class."""
    t0 = time.time()
    ds = st["dataset"]
    num_base, num_novel = st["num_base"], st["num_novel"]
    cls2scans = (
        load_regis_support(st["data_root"], k_shot, regis_seed)
        if ds == "scpp"
        else load_sc200_regis(st["data_root"], k_shot, regis_seed)
    )
    room_fn = chunk_to_room if ds == "scpp" else scene_to_room
    # Build room_name -> room_id matching st["rg"]["sc"]
    room_to_id = {}
    for ci, sc in enumerate(st["scenes"]):
        rm = room_fn(sc)
        if rm not in room_to_id:
            s0 = st["rg"]["offs"][ci]
            room_to_id[rm] = int(st["rg"]["sc"][s0].item())

    scan_to_targets = defaultdict(list)
    for ni in range(num_novel):
        for oid, scn in cls2scans[ni]:
            scan_to_targets[scn].append((ni, int(oid)))
    unique_scans = sorted(scan_to_targets.keys())

    seg_model = build_ptv3_model(ckpt_path, num_classes=num_base, device=device)
    backbone = seg_model.backbone
    backbone.eval()
    hooks = PTv3FeatureHooks(backbone)

    cs_z = CenterShift(apply_z=True)
    gs = GridSample(
        grid_size=grid_size, hash_type="fnv", mode="train",
        keys=("coord", "color", "normal"), return_grid_coord=True, return_inverse=True,
    )
    cs_no = CenterShift(apply_z=False)
    nc = NormalizeColor()

    raw_d0_l = [[] for _ in range(num_novel)]
    raw_d2_l = [[] for _ in range(num_novel)]
    room_id_l = [[] for _ in range(num_novel)]
    cls_sup_vox = [0 for _ in range(num_novel)]
    cls_sup_inst_vox = [[] for _ in range(num_novel)]

    rng_state = np.random.get_state()
    np.random.seed(0)
    try:
        for scn in unique_scans:
            sdir = os.path.join(st["split_root"], scn)
            coord = np.load(os.path.join(sdir, "coord.npy")).astype(np.float32)
            color = np.load(os.path.join(sdir, "color.npy")).astype(np.float32)
            normal = np.load(os.path.join(sdir, "normal.npy")).astype(np.float32)
            raw_seg = (
                np.load(os.path.join(sdir, "segment.npy"))[:, 0].astype(np.int32)
                if ds == "scpp"
                else np.load(os.path.join(sdir, "segment200.npy")).reshape(-1).astype(np.int32)
            )
            dd = cs_z(dict(coord=coord.copy(), color=color.copy(), normal=normal.copy()))
            dd = gs(dd)
            inv = dd["inverse"].astype(np.int32)
            v_coord_raw = dd["coord"].astype(np.float32)
            v_color_raw = dd["color"].astype(np.float32)
            v_normal_raw = dd["normal"].astype(np.float32)
            n_vox = int(v_coord_raw.shape[0])
            dd_in = nc(cs_no(dict(
                coord=v_coord_raw.copy(), grid_coord=dd["grid_coord"],
                color=v_color_raw.copy(), normal=v_normal_raw.copy(),
            )))
            feat = np.concatenate([dd_in["color"], dd_in["normal"]], axis=1).astype(np.float32)
            batch = dict(
                coord=torch.from_numpy(dd_in["coord"]).to(device),
                grid_coord=torch.from_numpy(dd_in["grid_coord"]).to(device),
                feat=torch.from_numpy(feat).to(device),
                offset=torch.tensor([n_vox], dtype=torch.long, device=device),
            )
            _ = backbone(batch)
            d0, d2 = hooks.get_dec0_dec2()
            d0, d2 = d0.float(), d2.float()
            v_sp = build_geometric_superpoints(v_coord_raw, v_normal_raw, voxel_size=sp_voxel, normal_cos_thresh=sp_normal_cos)
            n_sp = int(v_sp.max()) + 1
            v_sp_t = torch.from_numpy(v_sp).long().to(device)
            rm_id = room_to_id.get(room_fn(scn), -1)

            for ni, oid in scan_to_targets[scn]:
                m_pos = raw_seg == oid
                if not m_pos.any():
                    continue
                vox_pos = np.bincount(inv[m_pos], minlength=n_vox).astype(np.float32)
                w_vox = torch.from_numpy(vox_pos).to(device)
                pos_v = w_vox > 0.0
                n_pos_vox = int(pos_v.sum().item())
                cls_sup_vox[ni] += n_pos_vox
                cls_sup_inst_vox[ni].append(n_pos_vox)

                w_sum = w_vox[pos_v].sum().clamp_min(1.0)
                mu_d0 = ((d0[pos_v] * w_vox[pos_v].unsqueeze(1)).sum(dim=0, keepdim=True) / w_sum).cpu().numpy()
                mu_d2 = ((d2[pos_v] * w_vox[pos_v].unsqueeze(1)).sum(dim=0, keepdim=True) / w_sum).cpu().numpy()

                sp_pos_pts = torch.zeros(n_sp, device=device, dtype=torch.float32)
                sp_pos_pts.index_add_(0, v_sp_t[pos_v], w_vox[pos_v])
                keep_sp = torch.nonzero(sp_pos_pts >= float(min_sp_pos), as_tuple=False).squeeze(-1)
                if keep_sp.numel() > 0:
                    sp_d0 = torch.zeros((n_sp, d0.shape[1]), device=device, dtype=torch.float32)
                    sp_d2 = torch.zeros((n_sp, d2.shape[1]), device=device, dtype=torch.float32)
                    sp_d0.index_add_(0, v_sp_t[pos_v], d0[pos_v] * w_vox[pos_v].unsqueeze(1))
                    sp_d2.index_add_(0, v_sp_t[pos_v], d2[pos_v] * w_vox[pos_v].unsqueeze(1))
                    denom = sp_pos_pts[keep_sp].clamp_min(1.0).unsqueeze(1)
                    raw_d0_l[ni].append((sp_d0[keep_sp] / denom).cpu().numpy())
                    raw_d2_l[ni].append((sp_d2[keep_sp] / denom).cpu().numpy())
                    room_id_l[ni].append(np.full((int(keep_sp.numel()),), rm_id, dtype=np.int64))
                else:
                    raw_d0_l[ni].append(mu_d0)
                    raw_d2_l[ni].append(mu_d2)
                    room_id_l[ni].append(np.full((1,), rm_id, dtype=np.int64))
    finally:
        np.random.set_state(rng_state)
        hooks.close()
        del seg_model, backbone
        torch.cuda.empty_cache()

    out_d0 = [np.concatenate(v, axis=0).astype(np.float32) for v in raw_d0_l]
    out_d2 = [np.concatenate(v, axis=0).astype(np.float32) for v in raw_d2_l]
    out_rm = [np.concatenate(v, axis=0).astype(np.int64) for v in room_id_l]
    print(f"[RAW_MPOS {ds.upper()} {k_shot}s] forwarded {len(unique_scans)} scans in {time.time()-t0:.1f}s", flush=True)
    return out_d0, out_d2, out_rm, cls_sup_vox, cls_sup_inst_vox


def _slice_norm_np(arr: np.ndarray, mode: str) -> np.ndarray:
    if mode == "dec2":
        x = arr[:, 64:].astype(np.float32)
    else:
        x = arr.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


@torch.no_grad()
def build_feature_space(st: dict, raw_d0: list, raw_d2: list, mode: str, device: torch.device):
    """Returns (Z, S10, base_pools, W_base, sup_pools, A) for mode in {'192d', 'dec2'}."""
    pack = st["pack"]
    nb, nn_ = st["num_base"], st["num_novel"]
    lv = st["rg"]
    if mode == "192d":
        A = pack["A"].float().to(device)
        sup_pools = []
        for ni in range(nn_):
            z_raw = torch.from_numpy(_norm_sp_192(raw_d0[ni], raw_d2[ni])).to(device)
            sup_pools.append(F.normalize(z_raw @ A, dim=-1))
        return lv["Z"], lv["S10"], st["base_pools"], st["W_base"], sup_pools, A

    assert mode == "dec2"
    z_db_raw = _slice_norm_np(pack["z_db_raw"].numpy(), "dec2")
    z_db_t = torch.from_numpy(z_db_raw).to(device)
    y_db_t = pack["y_db"].to(device)
    A = compute_dbase_within_metric(z_db_t, y_db_t, nb)
    z_db_wh = F.normalize(z_db_t @ A, dim=-1)
    base_pools = [z_db_wh[y_db_t == b] for b in range(nb)]
    W_base = torch.stack([F.normalize(p.mean(0), dim=-1) for p in base_pools], dim=0)

    dim = z_db_raw.shape[1]
    z_list = []
    for sc in st["scenes"]:
        sc_p = pack["scenes"][sc]
        zs = _slice_norm_np(sc_p["zs_raw"], "dec2")
        zs_wh = F.normalize(torch.from_numpy(zs).to(device) @ A, dim=-1).cpu().numpy()
        r_sp = sc_p["r_sp"]
        n_r = int(sc_p["z_r"].shape[0])
        w_eff = np.maximum(sc_p["sp_sizes"].astype(np.float32), 1.0)[:, None]
        z_sum = np.zeros((n_r, dim), dtype=np.float32)
        np.add.at(z_sum, r_sp, zs_wh * w_eff)
        z_r = z_sum / np.maximum(np.linalg.norm(z_sum, axis=1, keepdims=True), 1e-6)
        z_list.append(torch.from_numpy(z_r))
    Z = torch.cat(z_list, dim=0).to(device)
    S10, _ = build_cross_scene_mutual_knn(Z[lv["u_idx"]], lv["sc"][lv["u_idx"]], k=10, gamma=3.0)

    sup_pools = []
    for ni in range(nn_):
        zr = raw_d2[ni] / np.maximum(np.linalg.norm(raw_d2[ni], axis=1, keepdims=True), 1e-6)
        sup_pools.append(F.normalize(torch.from_numpy(zr).to(device) @ A, dim=-1))
    return Z, S10, base_pools, W_base, sup_pools, A


# ---------------------------------------------------------------------------
# Priority 2 Probe 1: Multi-prototype growth (support primary + 1..2 bridge sub-prototypes)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _build_multiprot_open_probs(
    Z: torch.Tensor,
    W_base: torch.Tensor,
    nov_proto_list: list,
    unlab_t: torch.Tensor,
    sup_mask_t: torch.Tensor,
    shift_c: float = 0.5,
    scale: float = 12.0,
) -> torch.Tensor:
    """Computes (N, K+1) open probs with max-over-subprototypes logits and 1-line Phi(-(z+c))."""
    nb = W_base.shape[0]
    nn_ = len(nov_proto_list)
    K = nb + nn_
    lg_list = [scale * (Z @ W_base.T)]
    for ci in range(nn_):
        Wc = nov_proto_list[ci]  # (M_c, d)
        lg_c = scale * (Z @ Wc.T).max(dim=1, keepdim=True).values
        lg_list.append(lg_c)
    lg = torch.cat(lg_list, dim=1)  # (N, K)

    P_c = F.softmax(lg, dim=1)
    pred = lg.argmax(dim=1)
    arange_n = torch.arange(lg.shape[0], device=lg.device)
    peak_lg = lg[arange_n, pred]
    peak_p = P_c[arange_n, pred].clamp_min(1e-4)

    stat_unlab = unlab_t & (~sup_mask_t)
    u_pk = peak_lg[stat_unlab]
    u_wp = peak_p[stat_unlab]
    g_mu = (u_wp * u_pk).sum() / u_wp.sum().clamp_min(1e-6)
    g_sig = ((u_wp * (u_pk - g_mu).pow(2)).sum() / u_wp.sum().clamp_min(1e-6)).clamp_min(1e-4).sqrt()

    mu = torch.full((K,), float(g_mu.item()), device=lg.device, dtype=lg.dtype)
    sig = torch.full((K,), float(g_sig.item()), device=lg.device, dtype=lg.dtype)
    for c in range(K):
        mc = (pred == c) & (~sup_mask_t)
        if int(mc.sum().item()) >= 2:
            wc = peak_p[mc]
            lc = peak_lg[mc]
            m_c = (wc * lc).sum() / wc.sum().clamp_min(1e-6)
            s_c = ((wc * (lc - m_c).pow(2)).sum() / wc.sum().clamp_min(1e-6)).clamp_min(1e-4).sqrt()
            mu[c] = m_c
            sig[c] = s_c

    z = (peak_lg - mu[pred]) / sig[pred]
    p_unk = (0.5 * torch.erfc((z + float(shift_c)) / math.sqrt(2.0))).unsqueeze(1)
    return torch.cat([P_c * (1.0 - p_unk), p_unk], dim=1)


def run_multiprot_probe(
    Z, S10, u_idx, unlab_t, base_mask, base_y, sup_mask_t, sup_u_pos, sup_u_y,
    Z_lab, y_lab, cls_counts, W_ref, nb, nn_,
    *, m_sub: int = 1, max_cos_primary: float = 0.80, max_cos_base: float = 0.80,
    min_sub_mass: float = 4.0, shift_c: float = 0.5, unk_thresh_mode: str = "std_1.0",
    br_m0: float = 8.0, lam_prox: float = 1.2, lam_unk: float = 0.35, scale: float = 12.0,
):
    """Runs clean W2 Round-1 update -> grows 1..2 guarded complementary sub-prototypes -> Round-2 update."""
    dev = Z.device
    K = nb + nn_
    u_cand = unlab_t & (~sup_mask_t)
    Z_u = Z[u_cand]

    # Round 1: exact same clean W2 single-prototype pass to obtain clean bridged regions Q1 and W1
    P_r0 = build_peeled_open_probs(Z, W_ref, unlab_t, sup_mask_t, reject_mode="phi", shift_c=shift_c, eb_m0=0.0, scale=scale)
    Q1 = support_clamped_open_diffuse(S10, P_r0, u_idx, sup_u_pos, sup_u_y, alpha=0.80, iters=20)
    W_cur = _peeled_single_round_update(
        Z, Z_u, u_cand, Q1, base_mask, base_y, Z_lab, y_lab, cls_counts, W_ref, W_ref, nb, nn_,
        unk_thresh_mode=unk_thresh_mode, br_m0=br_m0, lam_prox=lam_prox, lam_unk=lam_unk, scale=scale,
    )

    # Round 2 propagation from W1
    P1 = build_peeled_open_probs(Z, W_cur, unlab_t, sup_mask_t, reject_mode="phi", shift_c=shift_c, eb_m0=0.0, scale=scale)
    Q2 = support_clamped_open_diffuse(S10, P1, u_idx, sup_u_pos, sup_u_y, alpha=0.80, iters=20)
    W2 = _peeled_single_round_update(
        Z, Z_u, u_cand, Q2, base_mask, base_y, Z_lab, y_lab, cls_counts, W_ref, W_cur, nb, nn_,
        unk_thresh_mode=unk_thresh_mode, br_m0=br_m0, lam_prox=lam_prox, lam_unk=lam_unk, scale=scale,
    )

    # Grow 1..m_sub complementary bridge sub-prototypes per novel class from high-quality Q2 bridge regions
    with torch.no_grad():
        Q2_u = Q2[u_cand]
        cm_u = Q2_u.argmax(dim=1)
        W_base = W2[:nb]
        nov_protos = []
        n_grown_tot = 0
        for ci in range(nn_):
            w_prim = W2[nb + ci : nb + ci + 1]  # (1, d)
            w_sup = W_ref[nb + ci : nb + ci + 1]
            # Anchor primary prototype + candidate diverse bridge regions
            mc = (cm_u == (nb + ci)) & (Q2_u[:, nb + ci] >= 0.35)
            subs = [w_prim]
            if mc.any() and m_sub > 0:
                zc = Z_u[mc]
                wc = Q2_u[mc, nb + ci].pow(2.0)
                # Filter to complementary regions (distinct from support primary)
                cos_p = (zc @ w_sup.T).squeeze(-1)
                keep = cos_p < float(max_cos_primary)
                if max_cos_base < 1.0:
                    cos_b = (zc @ W_base.T).max(dim=1).values
                    keep = keep & (cos_b < float(max_cos_base))
                if keep.any() and float(wc[keep].sum().item()) >= float(min_sub_mass):
                    zk = zc[keep]
                    wk = wc[keep]
                    # Greedy weighted farthest-first + 5-step weighted spherical k-means for m_sub centroids
                    k_act = min(m_sub, int(zk.shape[0]))
                    seeds = []
                    min_sim_to_existing = (zk @ w_sup.T).squeeze(-1).clone()
                    for _ in range(k_act):
                        # Pick diverse but reasonably high-weight candidate (weight * (1 - sim))
                        score = wk * (1.0 - min_sim_to_existing).clamp_min(0.0)
                        idx = int(torch.argmax(score).item())
                        v = F.normalize(zk[idx : idx + 1], dim=-1)
                        seeds.append(v)
                        min_sim_to_existing = torch.maximum(min_sim_to_existing, (zk @ v.T).squeeze(-1))
                    C_sub = torch.cat(seeds, dim=0)  # (k_act, d)
                    for _ in range(5):
                        assign = (zk @ C_sub.T).argmax(dim=1)
                        C_new = []
                        for si in range(k_act):
                            ms = assign == si
                            if ms.any() and float(wk[ms].sum().item()) >= float(min_sub_mass):
                                u = F.normalize((zk[ms] * wk[ms].unsqueeze(1)).sum(dim=0, keepdim=True), dim=-1)
                                if max_cos_base >= 1.0 or float((u @ W_base.T).max().item()) < float(max_cos_base):
                                    C_new.append(u)
                        if not C_new:
                            C_sub = None
                            break
                        C_sub = torch.cat(C_new, dim=0)
                        k_act = C_sub.shape[0]
                    if C_sub is not None and C_sub.shape[0] > 0:
                        subs.append(C_sub)
                        n_grown_tot += int(C_sub.shape[0])
            nov_protos.append(torch.cat(subs, dim=0))

        # Joint fine-tune all prototypes (W_base + stacked nov_protos) for 60 deterministic steps on Q2?
        # First evaluate directly, and also support optional joint refinement via a flag.
        P_fin = _build_multiprot_open_probs(Z, W_base, nov_protos, unlab_t, sup_mask_t, shift_c=shift_c, scale=scale)
    return P_r0, P_fin, dict(n_grown_sub=n_grown_tot, avg_sub=round(n_grown_tot / max(nn_, 1), 2))


def _peeled_single_round_update(
    Z, Z_u, u_cand, Q, base_mask, base_y, Z_lab, y_lab, cls_counts, W_ref, W_init, nb, nn_,
    *, unk_thresh_mode="std_1.0", br_m0=8.0, lam_prox=1.2, lam_unk=0.35, scale=12.0, update_steps=100,
):
    dev = Z.device
    K = nb + nn_
    with torch.no_grad():
        b_cos = (Z[base_mask] * W_init[base_y]).sum(dim=-1)
        mu_b = float(b_cos.mean().item())
        sig_b = float(b_cos.std(unbiased=False).item())
        k_s = float(unk_thresh_mode.replace("std_", "")) if unk_thresh_mode.startswith("std_") else 1.0
        s_unk_val = float(scale * (mu_b - k_s * sig_b))

        Q_u = Q[u_cand]
        cm_u = Q_u.argmax(dim=1)
        rho_k = torch.zeros(K, dtype=torch.float32, device=dev)
        br_xs, br_ys, br_ws = [], [], []
        for ci in range(nn_):
            mc = cm_u == (nb + ci)
            if mc.any():
                w = Q_u[mc, nb + ci].clamp(1e-4, 1.0).pow(2.0)
                S_c = float(w.sum().item())
                rho_c = 0.5 if br_m0 <= 0.0 else (0.5 * S_c / (S_c + float(br_m0)))
                rho_k[nb + ci] = rho_c
                br_xs.append(Z_u[mc])
                br_ys.append(torch.full((int(mc.sum().item()),), nb + ci, dtype=torch.long, device=dev))
                br_ws.append((rho_c / float(K)) * (w / max(S_c, 1e-6)))
        u_unk_mask = cm_u == K
        if u_unk_mask.any():
            Z_unk = Z_u[u_unk_mask]
            w_unk = Q_u[u_unk_mask, K].clamp(1e-4, 1.0).pow(2.0)
            w_unk = w_unk / w_unk.sum().clamp_min(1e-6)
        else:
            Z_unk, w_unk = None, None
        w_lab = (1.0 - rho_k[y_lab]) / (float(K) * cls_counts[y_lab])
        if br_xs:
            Z_br, y_br, w_br = torch.cat(br_xs, 0), torch.cat(br_ys, 0), torch.cat(br_ws, 0)
        else:
            Z_br, y_br, w_br = None, None, None

    W = W_init.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([W], lr=0.03)
    for _ in range(update_steps):
        Wn = F.normalize(W, dim=-1)
        loss = (F.cross_entropy(scale * (Z_lab @ Wn.T), y_lab, reduction="none") * w_lab).sum()
        if Z_br is not None:
            loss = loss + (F.cross_entropy(scale * (Z_br @ Wn.T), y_br, reduction="none") * w_br).sum()
        if lam_prox > 0.0:
            loss = loss + float(lam_prox) * (1.0 - (Wn * W_ref).sum(dim=-1)).mean()
        if lam_unk > 0.0 and Z_unk is not None:
            lse_u = torch.logsumexp(scale * (Z_unk @ Wn.T), dim=1)
            loss = loss + float(lam_unk) * (F.softplus(lse_u - s_unk_val) * w_unk).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            W.copy_(F.normalize(W, dim=-1))
    return F.normalize(W.detach(), dim=-1)


# ---------------------------------------------------------------------------
# Priority 2 Probe 2: One-step closed-form discriminant decorrelation + single diffusion
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_closed_form_probe(
    Z, S10, u_idx, unlab_t, sup_mask_t, sup_u_pos, sup_u_y,
    base_pools, sup_pools, W_ref, nb, nn_,
    *, lam_u: float = 1.0, lam_r: float = 0.5, use_bridge_mean: bool = False,
    shift_c: float = 0.5, scale: float = 12.0,
):
    """Zero-Adam, single-diffusion closed-form discriminant prototypes:
    W_cf = norm( (Sigma_known_class + lam_u * Sigma_unk + lam_r * I)^(-1) M^T )^T.
    """
    dev = Z.device
    K, d = W_ref.shape
    u_cand = unlab_t & (~sup_mask_t)
    Z_u = Z[u_cand]

    # Single initial open prob + single graph propagation from W_ref
    P_r0 = build_peeled_open_probs(Z, W_ref, unlab_t, sup_mask_t, reject_mode="phi", shift_c=shift_c, eb_m0=0.0, scale=scale)
    Q = support_clamped_open_diffuse(S10, P_r0, u_idx, sup_u_pos, sup_u_y, alpha=0.80, iters=20)
    Q_u = Q[u_cand]
    cm_u = Q_u.argmax(dim=1)

    # Build class-balanced known covariance (class-equal second moment of Base + Support)
    M = W_ref.clone()  # (K, d)
    Sig_k = torch.zeros((d, d), device=dev, dtype=torch.float32)
    for b in range(nb):
        pl = base_pools[b].float()
        Sig_k += (pl.T @ pl) / float(max(pl.shape[0], 1) * K)
    for c in range(nn_):
        pl = sup_pools[c].float()
        Sig_k += (pl.T @ pl) / float(max(pl.shape[0], 1) * K)
        if use_bridge_mean:
            mc = cm_u == (nb + c)
            if mc.any():
                w = Q_u[mc, nb + c].pow(2.0)
                S_c = float(w.sum().item())
                rho_c = 0.5 * S_c / (S_c + 8.0)
                br_mu = F.normalize((Z_u[mc] * w.unsqueeze(1)).sum(0), dim=-1)
                M[nb + c] = F.normalize((1.0 - rho_c) * W_ref[nb + c] + rho_c * br_mu, dim=-1)

    # Unknown pool weighted second moment (pushes prototypes orthogonal to dominant clutter directions)
    u_unk = cm_u == K
    if u_unk.any() and lam_u > 0.0:
        wu = Q_u[u_unk, K].pow(2.0)
        wu = wu / wu.sum().clamp_min(1e-6)
        zu = Z_u[u_unk].float()
        Sig_u = (zu * wu.unsqueeze(1)).T @ zu
    else:
        Sig_u = torch.zeros((d, d), device=dev, dtype=torch.float32)

    A_mat = Sig_k + float(lam_u) * Sig_u + float(lam_r) * torch.eye(d, device=dev, dtype=torch.float32)
    W_cf = torch.linalg.solve(A_mat, M.float().T).T
    W_cf = F.normalize(W_cf, dim=-1)

    # Decode directly (or re-diffuse once? Keep strictly single-diffusion as proposed: use W_cf directly, and also test +1 diff)
    P_fin = build_peeled_open_probs(Z, W_cf, unlab_t, sup_mask_t, reject_mode="phi", shift_c=shift_c, eb_m0=0.0, scale=scale)
    return P_r0, P_fin, dict(lam_u=lam_u, lam_r=lam_r, bridge_mean=use_bridge_mean)


# ---------------------------------------------------------------------------
# Priority 2 Probe 3: Pure point-level virtual support nodes grafted into S10
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_virtual_support_graph(
    Z: torch.Tensor,
    lv: dict,
    sup_pools: list,
    sup_rooms: list,
    nb: int,
    k: int = 10,
    gamma: float = 3.0,
):
    """Appends pure mpos_sp_crop support vectors as virtual boundary nodes into cross-scene mutual-kNN graph.

    Same physical room edges between virtual support nodes and unlabeled regions are strictly masked out!
    """
    dev = Z.device
    u_idx = lv["u_idx"]
    Z_u_orig = Z[u_idx]
    sc_u_orig = lv["sc"][u_idx]
    n_u_orig = int(u_idx.shape[0])

    vs_z, vs_sc, vs_y = [], [], []
    for ci, (pl, rms) in enumerate(zip(sup_pools, sup_rooms)):
        n_c = int(pl.shape[0])
        if n_c == 0:
            continue
        vs_z.append(pl.float().to(dev))
        vs_sc.append(torch.from_numpy(rms).long().to(dev))
        vs_y.append(torch.full((n_c,), nb + ci, dtype=torch.long, device=dev))
    Z_vs = torch.cat(vs_z, dim=0)
    sc_vs = torch.cat(vs_sc, dim=0)
    y_vs = torch.cat(vs_y, dim=0)
    n_vs = int(Z_vs.shape[0])

    Z_aug = torch.cat([Z_u_orig, Z_vs], dim=0)
    sc_aug = torch.cat([sc_u_orig, sc_vs], dim=0)
    S_aug, _ = build_cross_scene_mutual_knn(Z_aug, sc_aug, k=k, gamma=gamma)
    pos_vs = torch.arange(n_u_orig, n_u_orig + n_vs, dtype=torch.long, device=dev)
    return S_aug, Z_vs, pos_vs, y_vs, n_u_orig


@torch.no_grad()
def virtual_support_open_diffuse(
    S_aug,
    P_open: torch.Tensor,
    u_idx: torch.Tensor,
    pos_vs: torch.Tensor,
    y_vs: torch.Tensor,
    n_u_orig: int,
    old_pos: torch.Tensor = None,
    old_y: torch.Tensor = None,
    alpha: float = 0.80,
    iters: int = 20,
) -> torch.Tensor:
    """(K+1)-dim diffusion on augmented graph with virtual pure support nodes clamped to exact one-hot."""
    C1 = P_open.shape[1]
    dev = P_open.device
    P_u = torch.zeros((n_u_orig + pos_vs.numel(), C1), device=dev, dtype=P_open.dtype)
    P_u[:n_u_orig] = P_open[u_idx]
    if old_pos is not None and old_pos.numel() > 0:
        P_u[old_pos] = 0.0
        P_u[old_pos, old_y] = 1.0
    P_u[pos_vs] = 0.0
    P_u[pos_vs, y_vs] = 1.0

    F_u = P_u.clone()
    for _ in range(iters):
        F_u = alpha * torch.sparse.mm(S_aug, F_u) + (1.0 - alpha) * P_u
        if old_pos is not None and old_pos.numel() > 0:
            F_u[old_pos] = 0.0
            F_u[old_pos, old_y] = 1.0
        F_u[pos_vs] = 0.0
        F_u[pos_vs, y_vs] = 1.0
    P_out = P_open.clone()
    F_orig = F_u[:n_u_orig]
    P_out[u_idx] = F_orig / F_orig.sum(dim=1, keepdim=True).clamp_min(1e-6)
    return P_out


def run_peeled_with_virtual_graph(
    Z, S_aug, u_idx, unlab_t, base_mask, base_y, sup_mask_t, pos_vs, y_vs, n_u_orig,
    Z_lab, y_lab, cls_counts, W_ref, nb, nn_,
    *, old_pos=None, old_y=None, shift_c=0.5, unk_thresh_mode="std_1.0", br_m0=8.0,
    lam_prox=1.2, lam_unk=0.35, scale=12.0, n_rounds=2,
):
    u_cand = unlab_t & (~sup_mask_t)
    Z_u = Z[u_cand]
    W_cur = W_ref.detach().clone()
    P_r0 = None
    for r_i in range(n_rounds):
        P_op = build_peeled_open_probs(Z, W_cur, unlab_t, sup_mask_t, reject_mode="phi", shift_c=shift_c, eb_m0=0.0, scale=scale)
        if r_i == 0:
            P_r0 = P_op.clone()
        Q = virtual_support_open_diffuse(
            S_aug, P_op, u_idx, pos_vs, y_vs, n_u_orig, old_pos=old_pos, old_y=old_y, alpha=0.80, iters=20,
        )
        W_cur = _peeled_single_round_update(
            Z, Z_u, u_cand, Q, base_mask, base_y, Z_lab, y_lab, cls_counts, W_ref, W_cur, nb, nn_,
            unk_thresh_mode=unk_thresh_mode, br_m0=br_m0, lam_prox=lam_prox, lam_unk=lam_unk, scale=scale,
        )
    P_fin = build_peeled_open_probs(Z, W_cur, unlab_t, sup_mask_t, reject_mode="phi", shift_c=shift_c, eb_m0=0.0, scale=scale)
    return P_r0, P_fin, W_cur


# ---------------------------------------------------------------------------
# Mode 1: Export Priority-1 .pt files + Priority-3 2cm voxel support-vs-PL distribution
# ---------------------------------------------------------------------------

def save_compact_pt(st, sup, p_raw, w_raw, out_pt):
    nb = st["num_base"]
    lv = st["rg"]
    valid_unlab = (lv["base"] < 0) & (~sup["rg"]["mask"])
    p_out = np.where(valid_unlab, p_raw, -1).astype(np.int32)
    w_out = np.where(valid_unlab & (p_out >= 0), w_raw, 0.0).astype(np.float32)

    pack = st["pack"]
    offs = lv["offs"]
    pt_dict = {}
    per_cls_pl_vox = np.zeros(st["num_novel"], dtype=np.float64)
    per_cls_pl_w = np.zeros(st["num_novel"], dtype=np.float64)
    for ci, sc in enumerate(st["scenes"]):
        sc_p = pack["scenes"][sc]
        s0, s1 = offs[ci], offs[ci + 1]
        v_unit = sc_p["r_sp"][sc_p["v_sp"]]
        pv = p_out[s0:s1][v_unit]
        wv = w_out[s0:s1][v_unit]
        vp = np.where((pv >= 0) & (wv > 0.0), nb + pv, -1).astype(np.int8)
        vw = np.where(vp >= nb, wv, 0.0).astype(np.float16)
        pt_dict[sc] = (vp, vw)
        m = vp >= nb
        if m.any():
            cls_v = vp[m].astype(np.int64) - nb
            np.add.at(per_cls_pl_vox, cls_v, 1.0)
            np.add.at(per_cls_pl_w, cls_v, vw[m].astype(np.float64))

    os.makedirs(os.path.dirname(out_pt), exist_ok=True)
    torch.save(pt_dict, out_pt)
    print(f"[EXPORT_PT] {out_pt} ({os.path.getsize(out_pt)/1048576.0:.1f} MB)", flush=True)
    return p_out, w_out, per_cls_pl_vox, per_cls_pl_w


def run_export_p1(st, ckpt_path, k_shot, regis_seed, out_dir, device, virtual_graph: bool = False):
    ds = st["dataset"]
    nb, nn_ = st["num_base"], st["num_novel"]
    lv = st["rg"]
    base_mask = torch.from_numpy(lv["base"] >= 0).to(device)
    base_y = torch.from_numpy(lv["base"][lv["base"] >= 0].astype(np.int64)).to(device)
    sup = extract_pure_unweighted_pools(st, k_shot, regis_seed, device)
    sup_mask_t = torch.from_numpy(sup["rg"]["mask"]).to(device)
    u_idx_np = lv["u_idx"].cpu().numpy()
    s_mask, s_cls = sup["rg"]["mask"][u_idx_np], sup["rg"]["cls"][u_idx_np]
    valid_s = s_mask & (s_cls >= 0)
    sup_u_pos = torch.from_numpy(np.nonzero(valid_s)[0]).long().to(device)
    sup_u_y = torch.from_numpy((nb + s_cls[valid_s]).astype(np.int64)).to(device)

    raw_d0, raw_d2, sup_rooms, cls_sup_vox, cls_sup_inst_vox = extract_raw_mpos_d0_d2_with_rooms(
        st, ckpt_path, k_shot, regis_seed, device,
    )

    summary = {}
    cfgs_192 = [("w2_vsup_std10_192d", "std_1.0")] if virtual_graph else [("w2_std10_192d", "std_1.0"), ("w2_std128_192d", "std_1.28")]
    cfgs_128 = [("w2_vsup_std10_dec2_128d", "std_1.0")] if virtual_graph else [("w2_std10_dec2_128d", "std_1.0")]
    for feat_mode, configs in (("192d", cfgs_192), ("dec2", cfgs_128)):
        Z, S10, base_pools, W_base, sup_pools, A = build_feature_space(st, raw_d0, raw_d2, feat_mode, device)
        W_nov_sup = torch.stack([F.normalize(p.mean(0), dim=-1) for p in sup_pools], dim=0)
        W_ref = torch.cat([W_base, W_nov_sup], dim=0).detach()
        Z_lab, y_lab, cls_counts = _pack_labeled_tensors(base_pools, sup_pools, device)
        S_aug = pos_vs = y_vs = n_u_orig = None
        if virtual_graph:
            S_aug, _, pos_vs, y_vs, n_u_orig = build_virtual_support_graph(Z, lv, sup_pools, sup_rooms, nb, k=10, gamma=3.0)

        for tag, ut_mode in configs:
            if virtual_graph:
                P_r0, P_fin, W_cur = run_peeled_with_virtual_graph(
                    Z, S_aug, lv["u_idx"], lv["unlab"], base_mask, base_y, sup_mask_t, pos_vs, y_vs, n_u_orig,
                    Z_lab, y_lab, cls_counts, W_ref, nb, nn_,
                    old_pos=None, old_y=None, shift_c=0.5, unk_thresh_mode=ut_mode, br_m0=8.0, lam_prox=1.2, lam_unk=0.35,
                )
            else:
                P_r0, P_fin, diag = run_peeled_bridge(
                    Z, S10, lv["u_idx"], lv["unlab"], base_mask, base_y, sup_mask_t, sup_u_pos, sup_u_y,
                    Z_lab, y_lab, cls_counts, W_ref, nb, nn_,
                    reject_mode="phi", shift_c=0.5, eb_m0=0.0, unk_thresh_mode=ut_mode,
                    pool_mode="hard", br_m0=8.0, weight_pow=2.0, lam_prox=1.2, lam_unk=0.35,
                )
                u_cand = lv["unlab"] & (~sup_mask_t)
                Z_u = Z[u_cand]
                W_cur = W_ref.clone()
                for _ in range(2):
                    Po = build_peeled_open_probs(Z, W_cur, lv["unlab"], sup_mask_t, reject_mode="phi", shift_c=0.5, eb_m0=0.0)
                    Qo = support_clamped_open_diffuse(S10, Po, lv["u_idx"], sup_u_pos, sup_u_y, alpha=0.80, iters=20)
                    W_cur = _peeled_single_round_update(
                        Z, Z_u, u_cand, Qo, base_mask, base_y, Z_lab, y_lab, cls_counts, W_ref, W_cur, nb, nn_,
                        unk_thresh_mode=ut_mode, br_m0=8.0, lam_prox=1.2, lam_unk=0.35,
                    )
            p_raw, w_raw = decode_single_clean(P_fin, nb, nn_)
            out_pt = os.path.join(out_dir, f"{ds}_{k_shot}s_{tag}.pt")
            p_out, w_out, pl_vox, pl_w = save_compact_pt(st, sup, p_raw, w_raw, out_pt)
            ev = evaluate_candidate(st, sup, "rg", p_out, w_out, f"EXPORT_{tag}", device)
            meta_pt = os.path.join(out_dir, f"{ds}_{k_shot}s_{tag}.meta.pt")
            torch.save(dict(feat_mode=feat_mode, A=A.cpu(), W_ref=W_ref.cpu(), W_fin=W_cur.cpu(), nb=nb, nn=nn_), meta_pt)
            summary[tag] = dict(ev=ev, pt=out_pt, meta=meta_pt)

            # Print Priority-3 2cm voxel support-vs-PL distribution on primary config
            if tag in ("w2_std10_192d", "w2_vsup_std10_192d"):
                n_scenes = len(st["scenes"])
                # Official NB-Mix pastes 3 random novel classes per training chunk (1 random instance each)
                exp_pastes_per_cls = 3.0 * n_scenes / float(nn_)
                print(f"\n=== PRIORITY-3 2CM VOXEL MASS DIST ({ds.upper()} {k_shot}s, n_chunks={n_scenes}, exp_pastes/cls/ep={exp_pastes_per_cls:.1f}) ===", flush=True)
                sup_ep = []
                for ci in range(nn_):
                    mean_inst = float(np.mean(cls_sup_inst_vox[ci])) if cls_sup_inst_vox[ci] else 0.0
                    s_ep = exp_pastes_per_cls * mean_inst
                    sup_ep.append(s_ep)
                    ratio = pl_w[ci] / max(s_ep, 1.0)
                    print(
                        f"  cls={ci:2d} | sup_mean_vox={mean_inst:7.1f} sup_ep={s_ep:9.1f} | "
                        f"pl_vox={pl_vox[ci]:9.0f} pl_w={pl_w[ci]:9.1f} | pl_w/sup_ep={ratio:6.2f}x",
                        flush=True,
                    )
                sup_arr = np.array(sup_ep)
                print(
                    f"  [SKEW SUMMARY] sup_ep min/med/max = {sup_arr.min():.0f} / {np.median(sup_arr):.0f} / {sup_arr.max():.0f} "
                    f"(max/min={sup_arr.max()/max(sup_arr.min(),1):.1f}x) | "
                    f"pl_w min/med/max = {pl_w.min():.0f} / {np.median(pl_w):.0f} / {pl_w.max():.0f} "
                    f"(tot_pl_w={pl_w.sum():.0f}, tot_sup_ep={sup_arr.sum():.0f}, pl/sup={pl_w.sum()/max(sup_arr.sum(),1):.2f}x)",
                    flush=True,
                )
    return summary


# ---------------------------------------------------------------------------
# Mode 2: Priority 2 All 3 Five-Minute Offline Probes across all 4 regimes
# ---------------------------------------------------------------------------

def run_p2_offline_shot(st, ckpt_path, k_shot, regis_seed, device):
    t0 = time.time()
    nb, nn_ = st["num_base"], st["num_novel"]
    lv = st["rg"]
    base_mask = torch.from_numpy(lv["base"] >= 0).to(device)
    base_y = torch.from_numpy(lv["base"][lv["base"] >= 0].astype(np.int64)).to(device)
    print(f"\n==================== P2_OFFLINE {st['dataset'].upper()} {k_shot}-shot (regis={regis_seed}) ====================", flush=True)
    sup = extract_pure_unweighted_pools(st, k_shot, regis_seed, device)
    sup_mask_t = torch.from_numpy(sup["rg"]["mask"]).to(device)
    u_idx_np = lv["u_idx"].cpu().numpy()
    s_mask, s_cls = sup["rg"]["mask"][u_idx_np], sup["rg"]["cls"][u_idx_np]
    valid_s = s_mask & (s_cls >= 0)
    sup_u_pos = torch.from_numpy(np.nonzero(valid_s)[0]).long().to(device)
    sup_u_y = torch.from_numpy((nb + s_cls[valid_s]).astype(np.int64)).to(device)

    raw_d0, raw_d2, sup_rooms, _, _ = extract_raw_mpos_d0_d2_with_rooms(st, ckpt_path, k_shot, regis_seed, device)
    results = {}

    # Build 192d clean space
    Z192, S192, bp192, Wb192, sp192, _ = build_feature_space(st, raw_d0, raw_d2, "192d", device)
    W_ref_192 = torch.cat([Wb192, torch.stack([F.normalize(p.mean(0), dim=-1) for p in sp192], 0)], 0).detach()
    Zl192, yl192, cnt192 = _pack_labeled_tensors(bp192, sp192, device)

    # 0A) Clean stripped W2 base (192d)
    P0, Pf, d0 = run_peeled_bridge(
        Z192, S192, lv["u_idx"], lv["unlab"], base_mask, base_y, sup_mask_t, sup_u_pos, sup_u_y,
        Zl192, yl192, cnt192, W_ref_192, nb, nn_,
        reject_mode="phi", shift_c=0.5, eb_m0=0.0, unk_thresh_mode="std_1.0",
        pool_mode="hard", br_m0=8.0, weight_pow=2.0, lam_prox=1.2, lam_unk=0.35,
    )
    results["BASE_W2_192d"] = _compute_full_diagnostics(st, sup, P0, Pf, "BASE_W2_192d", device, extra=d0)

    # 0B) Clean stripped W2 base (pure 128d dec2)
    Z128, S128, bp128, Wb128, sp128, _ = build_feature_space(st, raw_d0, raw_d2, "dec2", device)
    W_ref_128 = torch.cat([Wb128, torch.stack([F.normalize(p.mean(0), dim=-1) for p in sp128], 0)], 0).detach()
    Zl128, yl128, cnt128 = _pack_labeled_tensors(bp128, sp128, device)
    P0, Pf, d0 = run_peeled_bridge(
        Z128, S128, lv["u_idx"], lv["unlab"], base_mask, base_y, sup_mask_t, sup_u_pos, sup_u_y,
        Zl128, yl128, cnt128, W_ref_128, nb, nn_,
        reject_mode="phi", shift_c=0.5, eb_m0=0.0, unk_thresh_mode="std_1.0",
        pool_mode="hard", br_m0=8.0, weight_pow=2.0, lam_prox=1.2, lam_unk=0.35,
    )
    results["BASE_W2_dec2_128d"] = _compute_full_diagnostics(st, sup, P0, Pf, "BASE_W2_dec2_128d", device, extra=d0)

    # Probe 1: Multi-prototype growth (192d)
    for tag, kw in (
        ("P1_MP1_guard0.80", dict(m_sub=1, max_cos_primary=0.80, max_cos_base=0.80, min_sub_mass=4.0)),
        ("P1_MP1_guard0.75", dict(m_sub=1, max_cos_primary=0.80, max_cos_base=0.75, min_sub_mass=4.0)),
        ("P1_MP1_noguard", dict(m_sub=1, max_cos_primary=0.80, max_cos_base=1.10, min_sub_mass=4.0)),
        ("P1_MP2_guard0.80", dict(m_sub=2, max_cos_primary=0.80, max_cos_base=0.80, min_sub_mass=4.0)),
        ("P1_MP2_guard0.75", dict(m_sub=2, max_cos_primary=0.80, max_cos_base=0.75, min_sub_mass=4.0)),
    ):
        P0, Pf, ex = run_multiprot_probe(
            Z192, S192, lv["u_idx"], lv["unlab"], base_mask, base_y, sup_mask_t, sup_u_pos, sup_u_y,
            Zl192, yl192, cnt192, W_ref_192, nb, nn_, **kw,
        )
        results[tag] = _compute_full_diagnostics(st, sup, P0, Pf, tag, device, extra=ex)

    # Probe 2: One-step closed-form discriminant + single diffusion (zero Adam, zero 2-round)
    for use_bm, bpfx in ((False, "CF"), (True, "CFbr")):
        for lam_u in (0.5, 1.0, 2.0, 5.0):
            for lam_r in (0.1, 0.5):
                tag = f"P2_{bpfx}_lu{lam_u}_lr{lam_r}"
                P0, Pf, ex = run_closed_form_probe(
                    Z192, S192, lv["u_idx"], lv["unlab"], sup_mask_t, sup_u_pos, sup_u_y,
                    bp192, sp192, W_ref_192, nb, nn_, lam_u=lam_u, lam_r=lam_r, use_bridge_mean=use_bm,
                )
                results[tag] = _compute_full_diagnostics(st, sup, P0, Pf, tag, device, extra=ex)

    # Probe 3: Pure point-level virtual support boundary nodes grafted into S10
    S_aug, _, pos_vs, y_vs, n_u_orig = build_virtual_support_graph(Z192, lv, sp192, sup_rooms, nb, k=10, gamma=3.0)
    # 3a) Virtual pure support nodes ONLY (replace old 40% heuristic boundary completely)
    P0, Pf, _ = run_peeled_with_virtual_graph(
        Z192, S_aug, lv["u_idx"], lv["unlab"], base_mask, base_y, sup_mask_t, pos_vs, y_vs, n_u_orig,
        Zl192, yl192, cnt192, W_ref_192, nb, nn_, old_pos=None, old_y=None,
    )
    results["P3_virt_sup_only"] = _compute_full_diagnostics(st, sup, P0, Pf, "P3_virt_sup_only", device, extra=dict(n_vs=int(pos_vs.numel())))
    # 3b) Virtual pure support nodes + existing >=40%-pure region boundaries combined
    P0, Pf, _ = run_peeled_with_virtual_graph(
        Z192, S_aug, lv["u_idx"], lv["unlab"], base_mask, base_y, sup_mask_t, pos_vs, y_vs, n_u_orig,
        Zl192, yl192, cnt192, W_ref_192, nb, nn_, old_pos=sup_u_pos, old_y=sup_u_y,
    )
    results["P3_virt_plus_old"] = _compute_full_diagnostics(st, sup, P0, Pf, "P3_virt_plus_old", device, extra=dict(n_vs=int(pos_vs.numel())))

    print(f"[P2_OFFLINE_DONE {st['dataset'].upper()} {k_shot}s] {len(results)} configs in {time.time()-t0:.1f}s", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["export_p1", "p2_offline"])
    ap.add_argument("--dataset", required=True, choices=["scpp", "sc200"])
    ap.add_argument("--shots", default="5,1")
    ap.add_argument("--regis-seed", type=int, default=10)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out-dir", default="/data/jinhan/pl_w2_clean")
    ap.add_argument("--virtual-graph", action="store_true", help="Use Probe-3 pure virtual support nodes in S10 graph during export_p1")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    if args.dataset == "scpp":
        dr, cd, pp, ck = (
            "/data/jinhan/data/ScanNetpp",
            "/data/jinhan/exp/20261213_gfs_std_scpp/cache",
            "/data/jinhan/exp/20261213_gfs_std_scpp/packs/scpp_semgeom_t65.pt",
            "/data/jinhan/weights/scannetpp_ptv3_bk/model_best.pth",
        )
    else:
        dr, cd, pp, ck = (
            "/data/jinhan/data/scannet200_gfs",
            "/data/jinhan/sc200_cache",
            "/data/jinhan/sc200_packs/sc200_semgeom_t65.pt",
            "/data/jinhan/weights/scannet200_ptv3_bk/model_best.pth",
        )

    st = build_dataset_state(args.dataset, dr, cd, pp, device)
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    all_out = dict(mode=args.mode, dataset=args.dataset, regis_seed=args.regis_seed, shots={})
    for k_shot in [int(x.strip()) for x in args.shots.split(",")]:
        if args.mode == "export_p1":
            all_out["shots"][f"{k_shot}s"] = run_export_p1(st, ck, k_shot, args.regis_seed, args.out_dir, device, virtual_graph=args.virtual_graph)
        else:
            all_out["shots"][f"{k_shot}s"] = run_p2_offline_shot(st, ck, k_shot, args.regis_seed, device)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(all_out, f, indent=2)
    print(f"\n[ALL_DONE] Saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
