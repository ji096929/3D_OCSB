"""Pure-3D Generalized Semi-Supervised Few-Shot Segmentation on S3DIS (Zero-Tuning Transfer of 1b9034d).

Strictly mirrors the ScanNet-20 1b9034d protocol (pure 3D, zero 2D/VLM, zero instance.npy in U,
zero ELR/EMA/Focal, identical 1,000-step unfrozen PTv3 fine-tuning engine with grid_size=0.04):
  - Module 1: Pure-3D semantic-boundary superpoint grouping (trained solely on 40% D_base)
  - Module 2 (OAB): 2-round posterior-weighted Chow-majority EM bridging on cross-scene mutual kNN S
  - Module 3 (SR): Held-out D_base NLL temp scaling + Tail-GMM open-set absorbing diffusion + Exact Bayes prior
  - Online Co-Evolution: Zero-stoppage Online Region-Memory Bank with 100%-complete hybrid graph

Supports --probe-only (zero-training Step-0 diagnostics across all ablation arms) and full FT modes:
  s_only | m1_nobridge | oab_only | sr_only | static_oab_sr | full_online_mem
"""

import argparse
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ws_ss_fs3d.core.paths import setup_sys_path
from ws_ss_fs3d.core.exp_meta import MetricsLogger

setup_sys_path()
from pointcept.models.losses.lovasz import LovaszLoss
from ws_ss_fs3d.core.ptv3_extractor import build_ptv3_model
from ws_ss_fs3d.core.eval import map_raw_to_novel_labels, resolve_class_names
from ws_ss_fs3d.core.aug3d import base_voxelize_and_crop, apply_weak_3d_aug, apply_strong_3d_aug
from ws_ss_fs3d.core.losses import weighted_pointwise_ce, weighted_balanced_ce, joint_base_supervision_loss
from ws_ss_fs3d.data.datasets import to_batch, voxelize_crop_with_weights
from ws_ss_fs3d.engine.models import FullBackbonePTv3, evaluate_generalized_full_res
from ws_ss_fs3d.methods.bridging import compute_dbase_within_metric
from ws_ss_fs3d.obj_gfs.edge_cutter import (
    extract_sp_geom_stats,
    build_edge_features,
    train_boundary_cutter,
    predict_edge_probs,
    group_superpoints_avg_linkage,
)
from ws_ss_fs3d.obj_gfs.manifold_prop import build_cross_scene_mutual_knn, diffuse_manifold
from ws_ss_fs3d.obj_gfs.unified_osg_em import (
    calibrate_temp_on_dbase,
    build_tail_gmm_open_set_probs,
    apply_exact_bayes_novel_prior,
    fit_soft_map_head,
    run_unified_osg_em_probs,
    decode_pure_argmax21_pseudo,
    OnlineRegionMemoryBank,
)
from ws_ss_fs3d.s3dis.extract_s3dis_cache import sc_to_fname, load_s3dis_raw
from ws_ss_fs3d.s3dis.train_s3dis_all import prepare_s3dis_support, preload_s3dis_val


def _norm_sp_dec0_dec2(npz) -> np.ndarray:
    f0 = npz["sp_dec0"].astype(np.float32)
    f2 = npz["sp_dec2"].astype(np.float32)
    f0 = f0 / np.maximum(np.linalg.norm(f0, axis=1, keepdims=True), 1e-6)
    f2 = f2 / np.maximum(np.linalg.norm(f2, axis=1, keepdims=True), 1e-6)
    h = np.concatenate([f0, f2], axis=1)
    return h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-6)


def _norm_vox_dec0_dec2(npz) -> np.ndarray:
    f0 = npz["voxel_dec0"].astype(np.float32)
    f2 = npz["voxel_dec2"].astype(np.float32)
    f0 = f0 / np.maximum(np.linalg.norm(f0, axis=1, keepdims=True), 1e-6)
    f2 = f2 / np.maximum(np.linalg.norm(f2, axis=1, keepdims=True), 1e-6)
    h = np.concatenate([f0, f2], axis=1)
    return h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-6)


def build_or_load_s3dis_fold_pack(
    fold: int,
    cfg: dict,
    s3dis_root: str,
    cache_dir: str,
    out_cache_path: str,
    device: torch.device,
    tau_merge: float = 0.65,
    veto_min_p: float = 0.20,
) -> dict:
    """Builds legal 40% D_base whitening A, P_base, zero-instance semantic-boundary regions for all adapt rooms."""
    if os.path.isfile(out_cache_path):
        return torch.load(out_cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    base_ids = [int(x) for x in cfg["base_ids"]]
    novel_ids = [int(x) for x in cfg["novel_ids"]]
    base_lut = {b: i for i, b in enumerate(base_ids)}
    d_base_rooms = list(cfg["d_base_rooms"])
    adapt_rooms = sorted({
        sc for sp in cfg["splits"]
        for sc in (list(sp["unlabeled_all_scans"]) + [it["scene_id"] for it in sp["support"]])
    })

    # 1. Collect legal 40% D_base superpoint features + semantic boundary training edges (ZERO instance.npy!)
    z_db_l, y_db_l = [], []
    p_base_sum = np.zeros((len(base_ids), 192), dtype=np.float64)
    p_base_cnt = np.zeros((len(base_ids),), dtype=np.float64)
    xg_bb_l, y_bb_l, xg_bnb_l, y_bnb_l = [], [], [], []

    for sc in d_base_rooms:
        npz = np.load(os.path.join(cache_dir, f"{sc_to_fname(sc)}.npz"))
        coord, color, normal, raw_seg, _ = load_s3dis_raw(s3dis_root, sc)
        sp_ids = npz["sp_ids"].astype(np.int32)
        sp_sizes = npz["sp_sizes"].astype(np.int32)
        n_sp = int(sp_sizes.shape[0])
        zs_raw = _norm_sp_dec0_dec2(npz)

        # Voxel-level P_base init (for joint PTv3 cosine head)
        hv = _norm_vox_dec0_dec2(npz)
        inv = npz["inverse_idx"].astype(np.int32)
        fidx = np.zeros(hv.shape[0], dtype=np.int32)
        fidx[inv] = np.arange(inv.shape[0], dtype=np.int32)
        v_raw = raw_seg[fidx]
        for b_orig, bi in base_lut.items():
            mb = v_raw == b_orig
            if mb.any():
                p_base_sum[bi] += hv[mb].sum(axis=0, dtype=np.float64)
                p_base_cnt[bi] += float(mb.sum())

        # Majority base-only label per superpoint (-1 for any non-base point; novel labels never inspected)
        sp_base = np.full(n_sp, -1, dtype=np.int32)
        sp_b_cnt = np.zeros((n_sp, len(base_ids)), dtype=np.int32)
        for b_orig, bi in base_lut.items():
            m = raw_seg == b_orig
            if m.any():
                sp_b_cnt[:, bi] = np.bincount(sp_ids[m], minlength=n_sp)
        best_b = sp_b_cnt.argmax(axis=1)
        best_c = sp_b_cnt[np.arange(n_sp), best_b]
        pure_b = (sp_sizes >= 5) & (best_c >= 0.6 * np.maximum(sp_sizes, 1))
        sp_base[pure_b] = best_b[pure_b]
        if pure_b.any():
            z_db_l.append(zs_raw[pure_b])
            y_db_l.append(sp_base[pure_b])

        es = npz["edge_src"].astype(np.int32)
        ed = npz["edge_dst"].astype(np.int32)
        enc = npz["edge_normal_cos"].astype(np.float32)
        ect = npz["edge_contact"].astype(np.float32)
        if es.size > 0:
            stats = extract_sp_geom_stats(coord, color, normal, sp_ids, n_sp)
            Xg, _ = build_edge_features(stats, es, ed, enc, ect)
            lu, lv = sp_base[es], sp_base[ed]
            both_b = (lu >= 0) & (lv >= 0)
            one_b = ((lu >= 0) ^ (lv >= 0))
            if both_b.any():
                xg_bb_l.append(Xg[both_b])
                y_bb_l.append((lu[both_b] == lv[both_b]).astype(np.float32))
            if one_b.any():
                xg_bnb_l.append(Xg[one_b])
                y_bnb_l.append(np.zeros(int(one_b.sum()), dtype=np.float32))

    P_base = torch.from_numpy((p_base_sum / np.maximum(p_base_cnt[:, None], 1.0)).astype(np.float32))
    P_base = F.normalize(P_base, dim=-1)
    z_db_np = np.concatenate(z_db_l, axis=0).astype(np.float32)
    y_db_np = np.concatenate(y_db_l, axis=0).astype(np.int64)
    z_db_t = F.normalize(torch.from_numpy(z_db_np).to(device), dim=-1)
    y_db_t = torch.from_numpy(y_db_np).to(device)
    A = compute_dbase_within_metric(z_db_t, y_db_t, len(base_ids))

    X_tr = np.vstack(xg_bb_l + xg_bnb_l)
    y_tr = np.concatenate(y_bb_l + y_bnb_l)
    cutter = train_boundary_cutter(X_tr, y_tr, device, steps=350, seed=42)

    # 2. Group superpoints into pure-3D regions for all adapt rooms
    scenes_out = {}
    tot_sp = tot_reg = 0
    for sc in adapt_rooms:
        npz = np.load(os.path.join(cache_dir, f"{sc_to_fname(sc)}.npz"))
        coord, color, normal, raw_seg, _ = load_s3dis_raw(s3dis_root, sc)
        sp_ids = npz["sp_ids"].astype(np.int32)
        sp_sizes = npz["sp_sizes"].astype(np.int32)
        n_sp = int(sp_sizes.shape[0])
        zs_raw = _norm_sp_dec0_dec2(npz)
        zs_wh = F.normalize(torch.from_numpy(zs_raw).to(device) @ A, dim=-1).cpu().numpy()

        inv = npz["inverse_idx"].astype(np.int32)
        n_vox = int(npz["voxel_dec0"].shape[0])
        fidx = np.zeros(n_vox, dtype=np.int32)
        fidx[inv] = np.arange(inv.shape[0], dtype=np.int32)
        v_sp = sp_ids[fidx].astype(np.int32)
        v_gt = map_raw_to_novel_labels(raw_seg[fidx], novel_ids).astype(np.int8)

        es = npz["edge_src"].astype(np.int32)
        ed = npz["edge_dst"].astype(np.int32)
        enc = npz["edge_normal_cos"].astype(np.float32)
        ect = npz["edge_contact"].astype(np.float32)
        if es.size > 0:
            stats = extract_sp_geom_stats(coord, color, normal, sp_ids, n_sp)
            Xg, _ = build_edge_features(stats, es, ed, enc, ect)
            ps = predict_edge_probs(cutter, Xg, device)
            r_sp = group_superpoints_avg_linkage(n_sp, es, ed, ps, ect, tau_merge=tau_merge, veto_min_p=veto_min_p)
            w_cnt = stats["cnt"]
        else:
            r_sp = np.arange(n_sp, dtype=np.int32)
            w_cnt = np.maximum(sp_sizes.astype(np.float32), 1.0)

        n_r = int(r_sp.max()) + 1
        tot_sp += n_sp
        tot_reg += n_r
        z_sum = np.zeros((n_r, 192), dtype=np.float32)
        h0_sum = np.zeros((n_r, 192), dtype=np.float32)
        w_eff = np.maximum(w_cnt, 1.0)[:, None]
        np.add.at(z_sum, r_sp, zs_wh * w_eff)
        np.add.at(h0_sum, r_sp, zs_raw * w_eff)
        z_r = z_sum / np.maximum(np.linalg.norm(z_sum, axis=1, keepdims=True), 1e-6)
        h0_r = h0_sum / np.maximum(np.linalg.norm(h0_sum, axis=1, keepdims=True), 1e-6)
        r_vox = np.bincount(r_sp[v_sp], minlength=n_r).astype(np.int32)
        scenes_out[sc] = dict(
            r_sp=r_sp.astype(np.int32),
            z_r=z_r.astype(np.float16),
            h0_r=h0_r.astype(np.float16),
            r_vox=r_vox,
            zs_raw=zs_raw.astype(np.float16),
            sp_sizes=sp_sizes,
            v_sp=v_sp,
            v_gt=v_gt,
        )

    pack = dict(
        P_base=P_base.cpu(),
        A=A.cpu(),
        z_db_raw=torch.from_numpy(z_db_np),
        y_db=torch.from_numpy(y_db_np),
        scenes=scenes_out,
    )
    os.makedirs(os.path.dirname(out_cache_path), exist_ok=True)
    torch.save(pack, out_cache_path)
    print(
        f"[S3DIS_PACK F{fold}] D_base_sp={z_db_np.shape[0]} adapt={len(scenes_out)} "
        f"mean_sp={tot_sp/len(scenes_out):.1f} -> mean_reg={tot_reg/len(scenes_out):.1f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return pack


def build_s3dis_bank_tensors(pack: dict, sp_obj: dict, novel_ids: list, s3dis_root: str, cache_dir: str, device: torch.device):
    num_base = int(pack["P_base"].shape[0])
    num_novel = len(novel_ids)
    nov_lut = {int(n): i + 1 for i, n in enumerate(novel_ids)}
    A = pack["A"].to(device)
    z_db = F.normalize(F.normalize(pack["z_db_raw"].float(), dim=-1).to(device) @ A, dim=-1)
    y_db = pack["y_db"].long().to(device)
    base_pools = [z_db[y_db == b] for b in range(num_base)]

    cz_sp = {c: [] for c in range(1, num_novel + 1)}
    cz_ob = {c: [] for c in range(1, num_novel + 1)}
    by_sc = {}
    for it in sp_obj["support"]:
        by_sc.setdefault(it["scene_id"], []).append(it)
    for sc, items in by_sc.items():
        sc_p = pack["scenes"][sc]
        zs_raw = torch.from_numpy(sc_p["zs_raw"].astype(np.float32))
        sp_sizes = sc_p["sp_sizes"]
        nsp = zs_raw.shape[0]
        zs_wh = F.normalize(zs_raw.to(device) @ A, dim=-1).cpu().numpy()
        npz = np.load(os.path.join(cache_dir, f"{sc_to_fname(sc)}.npz"))
        sp_full = npz["sp_ids"].astype(np.int32)
        _, _, _, raw_seg, raw_inst = load_s3dis_raw(s3dis_root, sc)
        tot = np.bincount(sp_full, minlength=nsp)
        for it in items:
            oid, iid = int(it["orig_class_id"]), int(it["instance_id"])
            ni = nov_lut[oid]
            m = ((raw_seg == oid) & (raw_inst == iid)) if iid >= 0 else (raw_seg == oid)
            if not m.any():
                continue
            bc = np.bincount(sp_full[m], minlength=nsp)
            sel = (sp_sizes > 0) & (bc >= 5) & (bc >= 0.4 * np.maximum(tot, 1))
            if not sel.any():
                sel = (sp_sizes > 0) & (bc > 0)
            if sel.any():
                cz_sp[ni].append(torch.from_numpy(zs_wh[sel].astype(np.float32)))
            step_s = max(1, int(m.sum()) // 5000)
            z_o = zs_wh[sp_full[m][::step_s]].mean(axis=0)
            cz_ob[ni].append(torch.from_numpy((z_o / max(np.linalg.norm(z_o), 1e-6)).astype(np.float32)))

    sup_sp = [torch.cat(cz_sp[c], 0).to(device) for c in range(1, num_novel + 1)]
    sup_ob = [torch.stack(cz_ob[c], 0).to(device) for c in range(1, num_novel + 1)]
    sup_mixed = [
        torch.cat([sup_sp[i], sup_ob[i].repeat(max(1, sup_sp[i].shape[0] // sup_ob[i].shape[0]), 1)], 0)
        for i in range(num_novel)
    ]

    u_scenes = list(sp_obj["unlabeled_all_scans"])
    rg_z_l, rg_h0_l, rg_val_l, rg_vox_l, rg_sc_l, rg_offs = [], [], [], [], [], [0]
    u_ridx_list, u_vgt_list, r_sp_list, n_reg_list = [], [], [], []
    for si, sc in enumerate(u_scenes):
        sc_p = pack["scenes"][sc]
        r_sp = sc_p["r_sp"].astype(np.int32)
        z_r = sc_p["z_r"].astype(np.float32)
        h0_r = sc_p["h0_r"].astype(np.float32)
        r_vox = sc_p["r_vox"].astype(np.int64)
        n_r = z_r.shape[0]
        rg_z_l.append(torch.from_numpy(z_r))
        rg_h0_l.append(torch.from_numpy(h0_r))
        rg_val_l.append(r_vox > 0)
        rg_vox_l.append(r_vox)
        rg_sc_l.append(np.full(n_r, si, dtype=np.int32))
        rg_offs.append(rg_offs[-1] + n_r)
        r_sp_list.append(r_sp)
        n_reg_list.append(n_r)
        u_ridx_list.append(r_sp[sc_p["v_sp"]].astype(np.int32))
        u_vgt_list.append(sc_p["v_gt"])

    Z_u = F.normalize(torch.cat(rg_z_l, 0).to(device), dim=-1)
    H_0_raw = torch.cat(rg_h0_l, 0)
    val_np = np.concatenate(rg_val_l)
    vox_sizes = np.concatenate(rg_vox_l)
    sc_u_np = np.concatenate(rg_sc_l)
    return dict(
        num_base=num_base, num_novel=num_novel, z_db=z_db, y_db=y_db,
        base_pools=base_pools, sup_mixed=sup_mixed, u_scenes=u_scenes,
        Z_u=Z_u, H_0_raw=H_0_raw, val_np=val_np, vox_sizes=vox_sizes,
        sc_u_np=sc_u_np, rg_offs=rg_offs, r_sp_list=r_sp_list, n_reg_list=n_reg_list,
        u_ridx_list=u_ridx_list, u_vgt_list=u_vgt_list,
        reg_sp_map={sc: r_sp_list[i] for i, sc in enumerate(u_scenes)},
    )


def compute_step0_for_mode(mode: str, td: dict, device: torch.device, seed: int = 42):
    nb, nn = td["num_base"], td["num_novel"]
    Z_u = td["Z_u"]
    val_t = torch.from_numpy(td["val_np"]).to(device)
    vox_t = torch.from_numpy(td["vox_sizes"]).to(device)
    sc_u = torch.from_numpy(td["sc_u_np"]).to(device)

    if mode == "m1_nobridge":
        W_c, b_c = fit_soft_map_head(td["base_pools"], td["sup_mixed"], Z_u, None, val_t, device, temp=12.0, steps=180, seed=seed)
        with torch.no_grad():
            P_k = F.softmax(12.0 * (Z_u @ W_c.T) + b_c, dim=1)
            Fn = torch.cat([P_k, torch.zeros((Z_u.shape[0], 1), device=device)], dim=1).cpu()
            mg = torch.ones(Z_u.shape[0], dtype=torch.float32)
        return Fn, mg, 12.0

    if mode == "oab_only":
        S, _ = build_cross_scene_mutual_knn(Z_u, sc_u, k=20, gamma=3.0)
        W_c, b_c = fit_soft_map_head(td["base_pools"], td["sup_mixed"], Z_u, None, val_t, device, temp=12.0, steps=180, seed=seed)
        for r_i in range(2):
            with torch.no_grad():
                lg = 12.0 * (Z_u @ W_c.T) + b_c
                if r_i == 0:
                    qm = F.softmax(torch.cat([torch.logsumexp(lg[:, :nb], dim=1, keepdim=True), lg[:, nb:]], dim=1), dim=1)
                else:
                    Fk = diffuse_manifold(S, F.softmax(lg, dim=1), alpha=0.80, iters=20)
                    Fnk = Fk / Fk.sum(dim=1, keepdim=True).clamp(min=1e-6)
                    qm = torch.cat([Fnk[:, :nb].sum(dim=1, keepdim=True), Fnk[:, nb:]], dim=1)
            W_c, b_c = fit_soft_map_head(td["base_pools"], td["sup_mixed"], Z_u, qm, val_t, device, temp=12.0, steps=120, w_init=W_c, b_init=b_c, seed=seed + r_i + 1)
        with torch.no_grad():
            Fk = diffuse_manifold(S, F.softmax(12.0 * (Z_u @ W_c.T) + b_c, dim=1), alpha=0.80, iters=20)
            fm = Fk.sum(dim=1, keepdim=True)
            Qk = Fk / fm.clamp(min=1e-6)
            Fn = torch.cat([Qk, torch.zeros((Z_u.shape[0], 1), device=device)], dim=1).cpu()
            mg = torch.ones(Z_u.shape[0], dtype=torch.float32)
        return Fn, mg, 12.0

    if mode == "sr_only":
        Fn, mg, T_cal = run_unified_osg_em_probs(
            Z_u, val_t, vox_t, sc_u, td["base_pools"], td["sup_mixed"],
            z_db=td["z_db"], y_db=td["y_db"], temp_mode="nll",
            n_em_rounds=0, k_knn=20, gamma=3.0, alpha=0.80, seed=seed,
        )
        return Fn, mg, T_cal

    # static_oab_sr / full_online_mem: exact 1b9034d Step 0
    Fn, mg, T_cal = run_unified_osg_em_probs(
        Z_u, val_t, vox_t, sc_u, td["base_pools"], td["sup_mixed"],
        z_db=td["z_db"], y_db=td["y_db"], temp_mode="nll",
        n_em_rounds=2, k_knn=20, gamma=3.0, alpha=0.80, seed=seed,
    )
    return Fn, mg, T_cal


def _build_cls_u_pools(pseudo_dict: dict, u_scenes: list, num_novel: int):
    pools = {c: [] for c in range(1, num_novel + 1)}
    for sc in u_scenes:
        pk = f"{sc}__p"
        if pk not in pseudo_dict:
            continue
        vp = np.asarray(pseudo_dict[pk], dtype=np.int32)
        if (vp > 0).any():
            bc = np.bincount(vp[vp > 0], minlength=num_novel + 1)
            for c in range(1, num_novel + 1):
                if bc[c] >= 50:
                    pools[c].append(sc)
    return {c: v for c, v in pools.items() if v}


@torch.no_grad()
def init_s3dis_head(model, sup_scenes, num_novel, grid_size, device, rng, p_base, pseudo_dict=None, pack=None, u_scenes=None):
    model.eval()
    sums = torch.zeros((num_novel + 1, model.feat_dim), device=device)
    cnts = torch.zeros(num_novel + 1, device=device)
    for sc in sup_scenes:
        c_v, col_v, nor_v, lbl_v = base_voxelize_and_crop(
            sc["coord"], sc["color"], sc["normal"], sc["lbl"],
            grid_size=grid_size, point_max=65536, rng=rng, center_on_fg=True,
        )
        aug = apply_weak_3d_aug(c_v, col_v, nor_v, grid_size=grid_size, rng=rng)
        f = model.extract_feat(to_batch(aug, device))
        y = torch.from_numpy(lbl_v).long().to(device)
        for c in range(1, num_novel + 1):
            m = y == c
            if m.any():
                sums[c] += f[m].sum(dim=0)
                cnts[c] += m.sum()
    W = model.head.weight.data
    nb = model.num_base
    if p_base is not None:
        W[:nb] = F.normalize(p_base.to(device), dim=-1)
    for c in range(1, num_novel + 1):
        if cnts[c] > 0:
            W[nb + c - 1] = F.normalize(sums[c], dim=-1)
    model.head.bias.data.zero_()

    # Optional bridged prototype init (same as ScanNet-20 --ocsb-proto-init)
    if pseudo_dict is not None and pack is not None and u_scenes is not None:
        br_sum = torch.zeros((num_novel, model.feat_dim), dtype=torch.float64)
        br_w = torch.zeros((num_novel,), dtype=torch.float64)
        for sc in u_scenes:
            pk, wk = f"{sc}__p", f"{sc}__w"
            if pk not in pseudo_dict:
                continue
            vp = np.asarray(pseudo_dict[pk], dtype=np.int32)
            vw = np.asarray(pseudo_dict[wk], dtype=np.float32)
            m = (vp > 0) & (vw > 0.0)
            if not m.any():
                continue
            sc_p = pack["scenes"][sc]
            zs_raw = sc_p["zs_raw"].astype(np.float32)
            v_sp = sc_p["v_sp"]
            for c in range(1, num_novel + 1):
                mc = m & (vp == c)
                if not mc.any():
                    continue
                sp_w = np.bincount(v_sp[mc], weights=vw[mc], minlength=zs_raw.shape[0])
                nz = sp_w > 0
                if nz.any():
                    br_sum[c - 1] += torch.from_numpy((zs_raw[nz] * sp_w[nz, None]).sum(axis=0))
                    br_w[c - 1] += float(sp_w[nz].sum())
        n_b = 0
        for c in range(num_novel):
            if br_w[c] >= 5.0 and br_sum[c].norm().item() > 1e-6:
                p_s = F.normalize(W[nb + c].float(), dim=-1)
                p_u = F.normalize(br_sum[c].float().to(device), dim=-1)
                W[nb + c] = F.normalize(0.5 * p_s + 0.5 * p_u, dim=-1).to(W.dtype)
                n_b += 1
        print(f"[S3DIS_PROTO_INIT] Blended Step-0 bridged centroids into {n_b}/{num_novel} novel head rows", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, choices=[0, 1])
    ap.add_argument("--shot", type=int, required=True, choices=[1, 5])
    ap.add_argument("--split-id", type=int, default=0)
    ap.add_argument("--mode", default="full_online_mem", choices=["s_only", "m1_nobridge", "oab_only", "sr_only", "static_oab_sr", "full_online_mem"])
    ap.add_argument("--split-json", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--s3dis-root", default="/data01/jh/data/s3dis")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--pack-cache", required=True)
    ap.add_argument("--grid-size", type=float, default=0.04)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr-enc", type=float, default=1e-4)
    ap.add_argument("--lr-dec", type=float, default=3e-4)
    ap.add_argument("--lr-head", type=float, default=3e-3)
    ap.add_argument("--u-weight", type=float, default=0.70)
    ap.add_argument("--sup-weight-end", type=float, default=0.30)
    ap.add_argument("--base-replay", type=float, default=0.50)
    ap.add_argument("--reg-consist", type=float, default=0.25)
    ap.add_argument("--online-mem-pool", default="avg", choices=["avg", "log"])
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--probe-only", action="store_true")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda:0")
    cfg = json.load(open(args.split_json, "r", encoding="utf-8"))
    base_ids, novel_ids = [int(x) for x in cfg["base_ids"]], [int(x) for x in cfg["novel_ids"]]
    base_names = resolve_class_names(base_ids, "s3dis")
    novel_names = resolve_class_names(novel_ids, "s3dis")
    num_base, num_novel = len(base_ids), len(novel_ids)
    sp_obj = cfg["splits"][args.split_id]
    u_scenes = list(sp_obj["unlabeled_all_scans"])
    d_base_rooms = list(cfg["d_base_rooms"])
    val_scenes = list(cfg["query_val_scenes"])

    pack = build_or_load_s3dis_fold_pack(
        args.fold, cfg, args.s3dis_root, args.cache_dir, args.pack_cache, device,
    )
    td = build_s3dis_bank_tensors(pack, sp_obj, novel_ids, args.s3dis_root, args.cache_dir, device)

    if args.probe_only:
        for m in ["m1_nobridge", "oab_only", "sr_only", "full_online_mem"]:
            Fn, mg, T_c = compute_step0_for_mode(m, td, device, seed=42)
            _, d = decode_pure_argmax21_pseudo(
                Fn, mg, td["val_np"], td["vox_sizes"], td["u_scenes"],
                td["rg_offs"], td["u_ridx_list"], td["u_vgt_list"],
                num_base=num_base, num_novel=num_novel,
            )
            print(f"[S3DIS_PROBE F{args.fold} {args.shot}s S{args.split_id}] {m:16s}: T={T_c:4.1f} P={d['prec']:5.2f}% R={d['rec']:5.2f}% mIoU_U={d['miou_u']:5.2f}%", flush=True)
        return

    assert args.out_json, "--out-json required when not --probe-only"
    seed = 1000 + args.split_id
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # Step 0 pseudo-label bank + optional OnlineRegionMemoryBank
    pseudo_dict, online_mem_bank, reg_refresh_logs = {}, None, []
    reg_sp_map = td["reg_sp_map"]
    if args.mode != "s_only":
        Fn_0, mass_0, T_cal = compute_step0_for_mode(args.mode, td, device, seed=42)
        if args.mode == "full_online_mem":
            bank_d = dict(
                u_scenes=td["u_scenes"], rg_offs=td["rg_offs"], val_np=td["val_np"],
                vox_sizes=td["vox_sizes"], sc_u_np=td["sc_u_np"], r_sp_list=td["r_sp_list"],
                n_reg_list=td["n_reg_list"], u_ridx_list=td["u_ridx_list"], u_vgt_list=td["u_vgt_list"],
                Fn_0=Fn_0, mass_0=mass_0, H_0_raw=td["H_0_raw"], refresh_ood="gmm",
                reg_sp_map=reg_sp_map, num_base=num_base, num_novel=num_novel,
            )
            online_mem_bank = OnlineRegionMemoryBank(bank_d, feat_dim=192, pool_mode=args.online_mem_pool)
            pseudo_dict, init_diag = online_mem_bank.decode_current()
        else:
            pseudo_dict, init_diag = decode_pure_argmax21_pseudo(
                Fn_0, mass_0, td["val_np"], td["vox_sizes"], td["u_scenes"],
                td["rg_offs"], td["u_ridx_list"], td["u_vgt_list"],
                num_base=num_base, num_novel=num_novel,
            )
        init_diag.update(step=0, epoch=0, T_cal=round(T_cal, 2))
        reg_refresh_logs.append(init_diag)
        print(
            f"[S3DIS_INIT F{args.fold} {args.shot}s S{args.split_id} {args.mode}] "
            f"T={T_cal:.1f} P={init_diag['prec']:.1f}% R={init_diag['rec']:.1f}% mIoU_U={init_diag['miou_u']:.2f}%",
            flush=True,
        )
    del td
    torch.cuda.empty_cache()

    sup_scenes = prepare_s3dis_support(args.s3dis_root, sp_obj, novel_ids)
    val_cache = preload_s3dis_val(args.s3dis_root, val_scenes, novel_ids, grid_size=args.grid_size, base_ids=base_ids)
    # Preload raw U & D_base rooms into RAM (~95 + 82 rooms, super fast on 256 GB server!)
    u_raw_cache = {}
    for sc in u_scenes:
        coord, color, normal, _, _ = load_s3dis_raw(args.s3dis_root, sc)
        npz = np.load(os.path.join(args.cache_dir, f"{sc_to_fname(sc)}.npz"))
        u_raw_cache[sc] = (coord, color, normal, npz["inverse_idx"].astype(np.int32), npz["sp_ids"].astype(np.int32))
    base_lut = {b: i for i, b in enumerate(base_ids)}
    b_raw_cache = []
    for sc in d_base_rooms:
        coord, color, normal, raw_seg, _ = load_s3dis_raw(args.s3dis_root, sc)
        yb = np.full(raw_seg.shape[0], -1, dtype=np.int32)
        for bo, bi in base_lut.items():
            yb[raw_seg == bo] = bi
        b_raw_cache.append((coord, color, normal, yb))

    seg_model = build_ptv3_model(args.ckpt, num_classes=num_base, device=device)
    model = FullBackbonePTv3(seg_model.backbone, num_novel, layer="dec0_dec2", num_base=num_base).to(device)
    use_proto_init = args.mode in ("oab_only", "sr_only", "static_oab_sr", "full_online_mem")
    init_s3dis_head(
        model, sup_scenes, num_novel, args.grid_size, device, rng, pack["P_base"],
        pseudo_dict=(pseudo_dict if use_proto_init else None), pack=pack, u_scenes=u_scenes,
    )

    enc_params, dec_params = [], []
    for name, p in model.backbone.named_parameters():
        p.requires_grad = True
        (dec_params if name.startswith("dec.") else enc_params).append(p)
    opt = torch.optim.AdamW([
        dict(params=enc_params, lr=args.lr_enc, weight_decay=1e-2),
        dict(params=dec_params, lr=args.lr_dec, weight_decay=1e-2),
        dict(params=list(model.head.parameters()), lr=args.lr_head, weight_decay=1e-3),
    ])
    warmup = max(10, int(0.05 * args.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: float(st + 1) / float(warmup) if st < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * float(st - warmup) / float(max(1, args.steps - warmup)))),
    )
    lovasz_fn = LovaszLoss(mode="multiclass", ignore_index=-1)
    metrics_logger = MetricsLogger(args.out_json)

    eval_history = []
    res0, gen0 = evaluate_generalized_full_res(model, val_cache, base_names, novel_names, device)
    eval_history.append(dict(step=0, **res0, gen=gen0))
    print(f"  [INIT-EVAL step 0] B={gen0['mIoU_B']:.2f}% N={gen0['mIoU_N']:.2f}% A={gen0['mIoU_A']:.2f}% HM={gen0['HM']:.2f}%", flush=True)

    u_order = rng.permutation(len(u_scenes))
    u_ptr = 0
    cls_u_pools = _build_cls_u_pools(pseudo_dict, u_scenes, num_novel) if pseudo_dict else {}
    grad_checked = False
    eff_reg_consist = args.reg_consist if args.mode != "s_only" else 0.0

    for step in range(1, args.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        tot_loss_val = 0.0
        eff_u_scale = 0.0 if args.mode == "s_only" else args.u_weight * min(1.0, float(step) / 100.0)
        prog_s = float(step - 1) / float(max(1, args.steps - 1))
        eff_sup_w = args.sup_weight_end + (1.0 - args.sup_weight_end) * 0.5 * (1.0 + float(np.cos(np.pi * prog_s)))

        for _ in range(args.grad_accum):
            sc_s = sup_scenes[int(rng.integers(0, len(sup_scenes)))]
            cs_v, cols_v, nors_v, lbls_v = base_voxelize_and_crop(
                sc_s["coord"], sc_s["color"], sc_s["normal"], sc_s["lbl"],
                grid_size=args.grid_size, point_max=65536, rng=rng, center_on_fg=True,
            )
            aug_s = apply_strong_3d_aug(cs_v, cols_v, nors_v, grid_size=args.grid_size, rng=rng)
            y_s = torch.from_numpy(lbls_v[aug_s["keep_idx"]]).long().to(device)
            w_s = torch.ones_like(y_s, dtype=torch.float32)
            lg_s_j, _ = model.forward_joint(to_batch(aug_s, device))
            lg_s = model.marginalize_to_novel(lg_s_j)
            loss_s = weighted_balanced_ce(lg_s, y_s, w_s, num_novel)
            if (y_s > 0).any():
                loss_s = loss_s + 0.5 * lovasz_fn(lg_s, y_s)
            ((eff_sup_w * loss_s) / float(args.grad_accum)).backward()
            tot_loss_val += float(eff_sup_w * loss_s.item()) / float(args.grad_accum)
            del lg_s_j, lg_s, loss_s

            if eff_u_scale > 0.0:
                if cls_u_pools and rng.random() < 0.5:
                    avail = list(cls_u_pools.keys())
                    sc_list = cls_u_pools[avail[int(rng.integers(0, len(avail)))]]
                    sc_u_id = sc_list[int(rng.integers(0, len(sc_list)))]
                else:
                    if u_ptr >= len(u_order):
                        u_order = rng.permutation(len(u_scenes))
                        u_ptr = 0
                    sc_u_id = u_scenes[int(u_order[u_ptr])]
                    u_ptr += 1

                c_u, col_u, nrm_u, inv_u, sp_full_u = u_raw_cache[sc_u_id]
                vp = pseudo_dict[f"{sc_u_id}__p"].astype(np.int32)
                vw = pseudo_dict[f"{sc_u_id}__w"].astype(np.float32)
                cu_v, colu_v, noru_v, lblu_v, wu_v, spu_v = voxelize_crop_with_weights(
                    c_u, col_u, nrm_u, vp[inv_u], vw[inv_u],
                    grid_size=args.grid_size, point_max=65536, rng=rng, center_on_fg=False, extra_ids=sp_full_u,
                )
                aug_st = apply_strong_3d_aug(cu_v, colu_v, noru_v, grid_size=args.grid_size, rng=rng)
                kidx = aug_st["keep_idx"]
                y_u = torch.from_numpy(lblu_v[kidx]).long().to(device)
                w_u = torch.from_numpy(wu_v[kidx]).float().to(device)
                has_u_sup = bool(((y_u >= 0) & (w_u > 0)).any())
                has_col = bool(np.abs(aug_st["feat"][:, :3]).max() > 1e-4)
                if has_u_sup:
                    lg_u_j, feat_u = model.forward_joint(to_batch(aug_st, device))
                    if online_mem_bank is not None:
                        online_mem_bank.observe_scene(sc_u_id, feat_u, spu_v[kidx], has_color=has_col)
                    lg_u = model.marginalize_to_novel(lg_u_j)
                    loss_u = weighted_pointwise_ce(lg_u, y_u, w_u)
                    if eff_reg_consist > 0.0 and sc_u_id in reg_sp_map:
                        r_lut = reg_sp_map[sc_u_id]
                        reg_t = torch.from_numpy(r_lut[np.minimum(spu_v[kidx], r_lut.shape[0] - 1)]).long().to(device)
                        m_rc = (y_u > 0) & (w_u > 0) & (reg_t >= 0)
                        if int(m_rc.sum().item()) >= 16:
                            r_sel = reg_t[m_rc]
                            uniq_r, inv_r, cnt_r = torch.unique(r_sel, return_inverse=True, return_counts=True)
                            f_sel = F.normalize(feat_u[m_rc], dim=-1)
                            r_sum = torch.zeros((uniq_r.shape[0], f_sel.shape[1]), device=device, dtype=f_sel.dtype)
                            r_sum.index_add_(0, inv_r, f_sel.detach())
                            r_mean = F.normalize(r_sum / cnt_r.float().clamp_min(1.0).unsqueeze(1), dim=-1)
                            multi_r = cnt_r[inv_r] >= 4
                            if multi_r.any():
                                w_rc = w_u[m_rc][multi_r]
                                loss_rc = (((1.0 - (f_sel[multi_r] * r_mean[inv_r[multi_r]]).sum(dim=-1)) * w_rc).sum() / w_rc.sum().clamp_min(1e-6))
                                loss_u = loss_u + eff_reg_consist * loss_rc
                    ((eff_u_scale * loss_u) / float(args.grad_accum)).backward()
                    tot_loss_val += float(eff_u_scale * loss_u.item()) / float(args.grad_accum)
                    del lg_u_j, feat_u, lg_u, loss_u
                elif online_mem_bank is not None:
                    if has_col:
                        with torch.no_grad():
                            feat_ng = model.extract_feat(to_batch(aug_st, device))
                        online_mem_bank.observe_scene(sc_u_id, feat_ng, spu_v[kidx], has_color=True)
                        del feat_ng
                    else:
                        online_mem_bank.observe_scene(sc_u_id, None, None, has_color=False)

        if args.base_replay > 0.0 and b_raw_cache:
            cb, colb, nrmb, yb = b_raw_cache[int(rng.integers(0, len(b_raw_cache)))]
            cb_v, colb_v, norb_v, yb_v = base_voxelize_and_crop(
                cb, colb, nrmb, yb, grid_size=args.grid_size, point_max=65536, rng=rng, center_on_fg=False,
            )
            aug_b = apply_strong_3d_aug(cb_v, colb_v, norb_v, grid_size=args.grid_size, rng=rng)
            yb_t = torch.from_numpy(yb_v[aug_b["keep_idx"]]).long().to(device)
            mb = yb_t >= 0
            if mb.any():
                lg_b, _ = model.forward_joint(to_batch(aug_b, device))
                loss_rep = joint_base_supervision_loss(lg_b[mb], yb_t[mb], num_base, args.base_replay, focal=False)
                loss_rep.backward()
                tot_loss_val += float(loss_rep.item())
                del lg_b, loss_rep

        if not grad_checked:
            enc_gn = sum(float(p.grad.abs().sum().item()) for p in enc_params if p.grad is not None)
            dec_gn = sum(float(p.grad.abs().sum().item()) for p in dec_params if p.grad is not None)
            assert enc_gn > 0 and dec_gn > 0, f"DEAD BACKBONE GRADIENT! enc={enc_gn}, dec={dec_gn}"
            print(f"[GRAD_OK] Step 1 verified full-backbone gradients: enc_sum={enc_gn:.2f}, dec_sum={dec_gn:.2f}", flush=True)
            grad_checked = True

        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if online_mem_bank is not None and online_mem_bank.ready_to_evolve():
            pseudo_dict, r_diag = online_mem_bank.evolve(model, device, step_tag=step)
            reg_refresh_logs.append(r_diag)
            cls_u_pools = _build_cls_u_pools(pseudo_dict, u_scenes, num_novel)

        if step % 100 == 0 or step == args.steps:
            print(f"  [step {step:4d}/{args.steps}] loss={tot_loss_val:.3f} lr={opt.param_groups[0]['lr']:.2e} ({time.time()-t0:.0f}s)", flush=True)
        if args.eval_every > 0 and step % args.eval_every == 0 and step < args.steps:
            res_m, gen_m = evaluate_generalized_full_res(model, val_cache, base_names, novel_names, device)
            eval_history.append(dict(step=step, **res_m, gen=gen_m))
            print(f"  [MID-EVAL step {step}] B={gen_m['mIoU_B']:.2f}% N={gen_m['mIoU_N']:.2f}% A={gen_m['mIoU_A']:.2f}% HM={gen_m['HM']:.2f}%", flush=True)

    res_f, gen_f = evaluate_generalized_full_res(model, val_cache, base_names, novel_names, device)
    print(
        f"[FINAL] S3DIS F{args.fold} {args.shot}s S{args.split_id} mode={args.mode} | "
        f"GEN B={gen_f['mIoU_B']:.2f}% N={gen_f['mIoU_N']:.2f}% A={gen_f['mIoU_A']:.2f}% HM={gen_f['HM']:.2f}% ({time.time()-t0:.1f}s)",
        flush=True,
    )
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), result=res_f, gen_result=gen_f, eval_history=eval_history, region_refresh_logs=reg_refresh_logs), f, indent=2)
    print(f"[SAVED] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
