"""Dataset state loader, support masks, soft-weight decoders, and offline diagnostic evaluator."""

import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from ws_ss_fs3d.core.graph_utils import build_cross_scene_mutual_knn
from ws_ss_fs3d.std_gfs.scannet200_probe import (
    BASE_LUT_200,
    NOVEL_LUT_200,
    NUM_BASE as SC200_NB,
    NUM_NOVEL as SC200_NN,
    load_sc200_regis,
    map_raw_sc200,
    scene_to_room,
)
from ws_ss_fs3d.std_gfs.scannetpp_probe import (
    BASE_LUT_100,
    NOVEL_LUT_100,
    NUM_BASE as SCPP_NB,
    NUM_NOVEL as SCPP_NN,
    chunk_to_room,
    load_regis_support,
    map_raw_scpp,
)


def build_dataset_state(dataset: str, data_root: str, cache_dir: str, pack_path: str, device: torch.device):
    """Loads M1 pack and builds full-res per-unit GT contingency tables (Base + Novel + Clutter) for SP and M1."""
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
        sp_loc = v_sp[inv]
        nsp = sp_offs[i + 1] - sp_offs[i]
        sp_gt_mat[sp_offs[i]:sp_offs[i + 1]] = np.bincount(
            sp_loc * (C + 1) + gt_cls, minlength=nsp * (C + 1)
        ).reshape(nsp, C + 1)
        rg_loc = r_sp[v_sp][inv]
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


def extract_pure_unweighted_pools(st: dict, k_shot: int, regis_seed: int, device: torch.device):
    """Extracts support unit masks (for masking support units out of unlabeled PL export & eval) and support point counts."""
    ds = st["dataset"]
    num_novel = st["num_novel"]
    A = st["A"]
    pack = st["pack"]
    cls2scans = (
        load_regis_support(st["data_root"], k_shot, regis_seed)
        if ds == "scpp"
        else load_sc200_regis(st["data_root"], k_shot, regis_seed)
    )

    sup_rooms = set()
    sup_sp_mask = np.zeros(st["sp"]["offs"][-1], dtype=bool)
    sup_sp_cls = np.full(st["sp"]["offs"][-1], -1, dtype=np.int32)
    sup_rg_mask = np.zeros(st["rg"]["offs"][-1], dtype=bool)
    sup_rg_cls = np.full(st["rg"]["offs"][-1], -1, dtype=np.int32)
    sup_pts_per_cls = np.zeros(num_novel, dtype=np.int64)
    sp_pools, rg_pools_pure = [], []

    for ni in range(num_novel):
        v_sp_all, v_rg_pure = [], []
        for oid, scn in cls2scans[ni]:
            sup_rooms.add(st["room_to_id"][st["room_fn"](scn)])
            si = st["scene_to_idx"][scn]
            sc_p = pack["scenes"][scn]
            inv = np.load(os.path.join(st["cache_dir"], f"{scn}.npz"))["inverse_idx"].astype(np.int32)
            raw_seg = (
                np.load(os.path.join(st["split_root"], scn, "segment.npy"))[:, 0].astype(np.int32)
                if ds == "scpp"
                else np.load(os.path.join(st["split_root"], scn, "segment200.npy")).reshape(-1).astype(np.int32)
            )
            sp_full = sc_p["v_sp"][inv]
            n_sp = int(sc_p["sp_sizes"].shape[0])
            sp_tot = np.bincount(sp_full, minlength=n_sp)
            m_pos = raw_seg == oid
            sup_pts_per_cls[ni] += int(m_pos.sum())
            if not m_pos.any():
                continue
            sp_pos = np.bincount(sp_full[m_pos], minlength=n_sp)
            pos_sp = np.nonzero((sp_pos >= 5) & (sp_pos >= 0.4 * np.maximum(sp_tot, 1)))[0]
            if pos_sp.size == 0:
                pos_sp = np.nonzero(sp_pos > 0)[0]
            if pos_sp.size == 0:
                continue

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

            zwh = F.normalize(torch.from_numpy(sc_p["zs_raw"][pos_sp].astype(np.float32)).to(device) @ A, dim=-1)
            v_sp_all.append(zwh)
            v_rg_pure.append(zwh)
            if pure_rg.size > 0:
                v_rg_pure.append(F.normalize(torch.from_numpy(sc_p["z_r"][pure_rg].astype(np.float32)).to(device), dim=-1))
        sp_pools.append(torch.cat(v_sp_all, 0))
        rg_pools_pure.append(torch.cat(v_rg_pure, 0))

    return dict(
        sup_rooms=sup_rooms,
        sup_pts_per_cls=sup_pts_per_cls,
        sp=dict(pools=sp_pools, mask=sup_sp_mask, cls=sup_sp_cls),
        rg=dict(pools_pure=rg_pools_pure, mask=sup_rg_mask, cls=sup_rg_cls),
    )


@torch.no_grad()
def decode_single_clean(P_open: torch.Tensor, nb: int, nn_: int):
    """Single-calibrated (K+1)-class argmax soft-weight decode."""
    P_cpu = P_open.cpu()
    C_tot = nb + nn_
    raw = P_cpu.argmax(dim=1).numpy()
    p = np.where((raw >= nb) & (raw < C_tot), raw - nb, -1).astype(np.int32)
    w = np.where(p >= 0, P_cpu[np.arange(len(p)), np.clip(raw, 0, C_tot - 1)].numpy(), 0.0).astype(np.float32)
    return p, w


@torch.no_grad()
def _decode_probs(P: torch.Tensor, nb: int):
    """Closed-set K-class argmax soft-weight decode (for proto baseline ablation)."""
    P_cpu = P.cpu()
    raw = P_cpu.argmax(dim=1).numpy()
    p = np.where(raw >= nb, raw - nb, -1).astype(np.int32)
    conf = P_cpu[np.arange(len(p)), np.clip(raw, 0, P_cpu.shape[1] - 1)].numpy().astype(np.float32)
    w = np.where(p >= 0, conf, 0.0).astype(np.float32)
    return p, w


def evaluate_candidate(
    st: dict,
    sup: dict,
    level: str,
    p_pred: np.ndarray,
    w_pred: np.ndarray,
    tag: str,
    device: torch.device,
) -> dict:
    """Computes offline screening metrics and an in-train 80/20 room-split weighted-CE linear probe."""
    lv = st[level]
    slv = sup[level]
    nb, nn_ = st["num_base"], st["num_novel"]
    C = nb + nn_
    gt_mat = lv["gt"]
    unlab_np = (lv["base"] < 0) & (~slv["mask"])
    act = unlab_np & (p_pred >= 0) & (w_pred > 0.0)

    nov_gt_tot = gt_mat[unlab_np, nb:C].sum(axis=0).astype(np.float64)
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
            clut_c = tot_c - any_nov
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
    sup_pts = sup["sup_pts_per_cls"].astype(np.float64)
    flood_ratio = w_fp_clut / np.maximum(w_tp + sup_pts, 1.0)
    n_flooded = int((flood_ratio > 10.0).sum())
    n_dead_pl = int((pred_pts <= 0).sum())
    act_pct = 100.0 * float(gt_mat[act].sum()) / max(float(gt_mat[unlab_np].sum()), 1.0)
    mean_w = float((w_pred[act] * gt_mat[act].sum(axis=1)).sum() / max(float(gt_mat[act].sum()), 1.0)) if act.any() else 0.0

    all_rooms = sorted(st["room_to_id"].values())
    non_sup_rooms = [r for r in all_rooms if r not in sup["sup_rooms"]]
    n_val_rm = max(int(round(0.20 * len(all_rooms))), 1)
    rng_rm = np.random.default_rng(2026)
    val_rooms = set(rng_rm.choice(non_sup_rooms, size=min(n_val_rm, len(non_sup_rooms)), replace=False).tolist())
    sc_np = lv["sc"].cpu().numpy()
    is_val = np.isin(sc_np, list(val_rooms))
    is_tr = ~is_val

    n_scenes = len(st["scenes"])
    nbmix_mult = (3.0 * float(n_scenes)) / max(float(nn_), 1.0) * 0.25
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
        sup_c = slv["cls"][isup]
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
    tr_w = tr_w / tr_w.sum().clamp_min(1e-6)

    Z_tr = lv["Z"][tr_idx]
    torch.manual_seed(42)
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

    with torch.no_grad():
        va_idx = np.nonzero(is_val)[0]
        va_pred = head(lv["Z"][torch.from_numpy(va_idx).to(device)]).argmax(dim=1).cpu().numpy()
        va_gt = gt_mat[va_idx, :C]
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
