"""Fast Bit-Exact Zero-Training Diagnostic Probe on ScanNet++ (5-shot & 1-shot).

Tests and resolves the key open questions before launching Stage-2 fine-tuning:
  1. Why OAB dropped recall (42.74% -> 38.31%) on ScanNet++ 5-shot:
       - Cause A: known-Base regions (~65-70% of nodes) inside S_graph drowning wall/ceiling-attached novel classes
       - Cause B: bridged novel classes getting ~50 total weight vs Base 64.0 in fit_soft_map_head
       - Cause C: strict Chow Q>0.5 & k=20 over-restricting rare / 1-shot classes
  2. Why mouse / paper / smoke detector collapsed to 0.0% in static_oab_sr:
       - Checks exact poisoning (how many true tiny-class points were misassigned to another novel class!)
       - Tests deleting s_cal=15.0 calibration, deleting pi_n^{+1.0} volume prior, and relaxing r_vox >= 4 -> 1
  3. Clean M1+SR (no OAB) vs OAB+SR comparison on BOTH 5-shot and 1-shot.

Uses exact region-level point-count contingency tables (100% bit-exact identical to full-res point evaluation, ~50ms/arm).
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
from ws_ss_fs3d.obj_gfs.unified_osg_em import (  # noqa: E402
    build_tail_gmm_open_set_probs,
    fit_soft_map_head,
    run_unified_osg_em_probs,
)
from ws_ss_fs3d.std_gfs.scannetpp_probe import (  # noqa: E402
    BASE_LUT_100,
    NOVEL_LUT_100,
    NOVEL_NAMES,
    NUM_BASE,
    NUM_NOVEL,
    chunk_to_room,
    load_regis_support,
    map_raw_scpp,
)


def fit_balanced_bridge_head(
    base_pools: list,
    sup_pools: list,
    Z_u: torch.Tensor,
    qm: torch.Tensor,
    val_t: torch.Tensor,
    dev: torch.device,
    temp: float = 12.0,
    steps: int = 160,
    w_init: torch.Tensor = None,
    b_init: torch.Tensor = None,
    q_min: float = 0.0,
    unlab_mask: torch.Tensor = None,
    seed: int = 42,
):
    """Balanced posterior-weighted M-step fixing two biases in fit_soft_map_head:
      1. Normalizes bridged novel weights so every novel class gets total weight 64.0 matching Base (64.0).
      2. Restricts bridge candidates strictly to unlabeled (r_base < 0) regions and allows q_min >= 0 (argmax + soft weight)
         to prevent 1-shot starvation from hardcoded Q > 0.5.
    """
    torch.manual_seed(seed)
    n_b, n_n = len(base_pools), len(sup_pools)
    C = n_b + n_n
    if w_init is None:
        mus = [F.normalize(p.mean(0), dim=-1) for p in base_pools] + [F.normalize(p.mean(0), dim=-1) for p in sup_pools]
        W = torch.stack(mus, dim=0).clone().detach().requires_grad_(True)
        b = torch.zeros(C, device=dev, requires_grad=True)
    else:
        W = w_init.clone().detach().requires_grad_(True)
        b = b_init.clone().detach().requires_grad_(True)

    br_idx, br_w, br_prob = [None] * n_n, [None] * n_n, [None] * n_n
    if qm is not None:
        cm = qm.argmax(dim=1)
        cand_base = val_t if unlab_mask is None else (val_t & unlab_mask)
        for ci in range(n_n):
            ii = torch.nonzero(cand_base & (cm == (1 + ci)) & (qm[:, 1 + ci] > q_min), as_tuple=False).squeeze(-1)
            if ii.numel() >= 4:
                w = qm[ii, 1 + ci].clamp(min=1e-4)
                br_idx[ci] = ii
                br_w[ci] = w
                br_prob[ci] = w / w.sum()

    opt = torch.optim.AdamW([W, b], lr=0.05, weight_decay=1e-2)
    for _ in range(steps):
        xs, ys, ws = [], [], []
        for ci in range(n_b):
            pl = base_pools[ci]
            k1 = min(64, pl.shape[0])
            xs.append(pl[torch.randint(0, pl.shape[0], (k1,), device=dev)])
            ys.append(torch.full((k1,), ci, dtype=torch.long, device=dev))
            ws.append(torch.full((k1,), 64.0 / float(k1), device=dev))
        for ci in range(n_n):
            pl = sup_pools[ci]
            if br_idx[ci] is not None:
                xs.append(pl[torch.randint(0, pl.shape[0], (32,), device=dev)])
                ys.append(torch.full((32,), n_b + ci, dtype=torch.long, device=dev))
                ws.append(torch.ones((32,), device=dev))
                sel = torch.multinomial(br_prob[ci], 32, replacement=True)
                xs.append(Z_u[br_idx[ci][sel]])
                ys.append(torch.full((32,), n_b + ci, dtype=torch.long, device=dev))
                bw = br_w[ci][sel]
                # Normalize bridge batch sum strictly to 32.0 so total class weight = 32 + 32 = 64.0 == Base!
                ws.append(bw * (32.0 / bw.sum().clamp_min(1e-6)))
            else:
                k1 = min(64, pl.shape[0])
                xs.append(pl[torch.randint(0, pl.shape[0], (k1,), device=dev)])
                ys.append(torch.full((k1,), n_b + ci, dtype=torch.long, device=dev))
                ws.append(torch.full((k1,), 64.0 / float(k1), device=dev))
        xb = torch.cat(xs, 0)
        yb = torch.cat(ys, 0)
        wb = torch.cat(ws, 0)
        Wn = F.normalize(W, dim=-1)
        ce = F.cross_entropy(temp * (xb @ Wn.T) + b, yb, reduction="none")
        loss = (ce * wb).sum() / wb.sum().clamp_min(1e-6) + 0.20 * (b * b).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        return F.normalize(W, dim=-1).detach(), b.detach()


def build_exact_region_gt_table(
    pack: dict,
    chunks: list,
    data_root: str,
    split_dir: str,
    cache_dir: str,
    sup_chunk_cls: dict,
    rg_offs: list,
):
    """Precomputes exact full-res unlabeled point contingency table per region for instant bit-exact evaluation."""
    n_reg = rg_offs[-1]
    reg_unk_tot = np.zeros(n_reg, dtype=np.int64)
    reg_nov_pts = np.zeros((n_reg, NUM_NOVEL), dtype=np.int64)
    chunk_root = os.path.join(data_root, split_dir)
    for i, ch in enumerate(chunks):
        st = rg_offs[i]
        sc_p = pack["scenes"][ch]
        raw_seg = np.load(os.path.join(chunk_root, ch, "segment.npy"))[:, 0].astype(np.int32)
        base_gt = map_raw_scpp(raw_seg, BASE_LUT_100)
        nov_gt = map_raw_scpp(raw_seg, NOVEL_LUT_100)
        inv = np.load(os.path.join(cache_dir, f"{ch}.npz"))["inverse_idx"].astype(np.int32)
        reg_full = st + sc_p["r_sp"][sc_p["v_sp"]][inv]

        eval_m = base_gt < 0
        for s_orig in sup_chunk_cls.get(ch, []):
            eval_m &= (raw_seg != s_orig)
        if not eval_m.any():
            continue
        r_ev = reg_full[eval_m]
        g_ev = nov_gt[eval_m]
        np.add.at(reg_unk_tot, r_ev, 1)
        mn = g_ev >= 0
        if mn.any():
            np.add.at(reg_nov_pts, (r_ev[mn], g_ev[mn]), 1)
    return reg_unk_tot, reg_nov_pts


def eval_fast_exact(
    p_reg: np.ndarray,
    w_reg: np.ndarray,
    reg_unk_tot: np.ndarray,
    reg_nov_pts: np.ndarray,
    tag: str,
) -> dict:
    """Bit-exact full-resolution evaluation on unlabeled (-1) non-support points via region contingency tables."""
    act = (p_reg >= 0) & (w_reg > 0.0)
    tot_unk = int(reg_unk_tot.sum())
    tot_act = int(reg_unk_tot[act].sum())
    gt_per_c = reg_nov_pts.sum(axis=0)  # (18,)

    tp = np.zeros(NUM_NOVEL, dtype=np.int64)
    fp = np.zeros(NUM_NOVEL, dtype=np.int64)
    fn = np.zeros(NUM_NOVEL, dtype=np.int64)
    poison_cnt = np.zeros(NUM_NOVEL, dtype=np.int64)  # true class-c pts assigned to a WRONG novel class!
    pred_cnt = np.zeros(NUM_NOVEL, dtype=np.int64)

    fp_clutter = 0
    fp_nov_conf = 0
    for c in range(NUM_NOVEL):
        pc = act & (p_reg == c)
        pred_c_tot = int(reg_unk_tot[pc].sum())
        pred_cnt[c] = pred_c_tot
        tp_c = int(reg_nov_pts[pc, c].sum())
        tp[c] = tp_c
        fp[c] = pred_c_tot - tp_c
        fn[c] = int(gt_per_c[c]) - tp_c
        # Breakdown of FP assigned to class c
        any_nov_in_pc = int(reg_nov_pts[pc].sum())
        fp_nov_conf += (any_nov_in_pc - tp_c)
        fp_clutter += (pred_c_tot - any_nov_in_pc)

    # Poisoning rate: for each true class c, how many true pts got assigned to ANOTHER novel class != c
    for c in range(NUM_NOVEL):
        wrong_nov = act & (p_reg != c)
        poison_cnt[c] = int(reg_nov_pts[wrong_nov, c].sum())

    denom = tp + fp + fn
    iou = np.where(denom > 0, tp / np.maximum(denom, 1), 0.0) * 100.0
    rec_c = np.where(gt_per_c > 0, tp / np.maximum(gt_per_c, 1), 0.0) * 100.0
    t_tp, t_fp, t_fn = int(tp.sum()), int(fp.sum()), int(fn.sum())
    prec_raw = 100.0 * t_tp / max(t_tp + t_fp, 1)
    prec_inbench = 100.0 * t_tp / max(t_tp + fp_nov_conf, 1)
    rec_mic = 100.0 * t_tp / max(t_tp + t_fn, 1)
    rec_mac = float(rec_c.mean())
    mean_w = float((w_reg[act] * reg_unk_tot[act]).sum() / max(tot_act, 1)) if tot_act > 0 else 0.0
    n_dead = int((pred_cnt == 0).sum())

    tiny_names = ("mouse", "paper", "smoke detector", "whiteboard", "window frame", "doorframe", "monitor", "office chair", "shelf", "sink")
    tiny_stats = {}
    for nm in tiny_names:
        ci = NOVEL_NAMES.index(nm)
        tiny_stats[nm] = dict(
            iou=round(float(iou[ci]), 2),
            rec=round(float(rec_c[ci]), 1),
            poison_pct=round(100.0 * float(poison_cnt[ci]) / max(int(gt_per_c[ci]), 1), 1),
            pred_k=round(float(pred_cnt[ci]) / 1000.0, 1),
        )

    print(
        f"[{tag:24s}] mIoU={iou.mean():5.2f}% | R_mac={rec_mac:5.2f}% R_mic={rec_mic:5.2f}% "
        f"| P_raw={prec_raw:5.2f}% P_in={prec_inbench:5.2f}% | act={100.0*tot_act/max(tot_unk,1):4.1f}% w={mean_w:.3f} dead={n_dead}",
        flush=True,
    )
    print(
        "    tiny: "
        + " | ".join(
            f"{k}:IoU={tiny_stats[k]['iou']:.1f}/R={tiny_stats[k]['rec']:.0f}%/pois={tiny_stats[k]['poison_pct']:.0f}%"
            for k in ("mouse", "paper", "smoke detector", "whiteboard", "window frame")
        ),
        flush=True,
    )
    return dict(
        tag=tag,
        miou_n=float(iou.mean()),
        rec_mac=rec_mac,
        rec_mic=rec_mic,
        prec_raw=prec_raw,
        prec_inbench=prec_inbench,
        fp_div_tp=float(t_fp / max(t_tp, 1)),
        act_pct=float(100.0 * tot_act / max(tot_unk, 1)),
        mean_w=mean_w,
        n_dead=n_dead,
        tiny_stats=tiny_stats,
        per_class_iou={NOVEL_NAMES[i]: round(float(iou[i]), 2) for i in range(NUM_NOVEL)},
        per_class_rec={NOVEL_NAMES[i]: round(float(rec_c[i]), 2) for i in range(NUM_NOVEL)},
    )


def decode_open_probs(
    Fn_open: torch.Tensor,
    mass_gate: torch.Tensor,
    val_np: np.ndarray,
    vox_np: np.ndarray,
    use_inv_sqrt_damp: bool = True,
):
    C_tot = NUM_BASE + NUM_NOVEL
    raw_f = Fn_open.argmax(dim=1).numpy()
    p_f = np.where(val_np & (raw_f >= NUM_BASE) & (raw_f < C_tot), raw_f - NUM_BASE, -1).astype(np.int32)
    nov_conf = (Fn_open[:, NUM_BASE:C_tot] * mass_gate.unsqueeze(1)).numpy()
    w_f = np.zeros(p_f.shape[0], dtype=np.float32)
    fg = p_f >= 0
    if fg.any():
        w_f[fg] = np.clip(nov_conf[fg, p_f[fg]], 0.0, 1.0)
    if use_inv_sqrt_damp:
        cls_v = [int(vox_np[p_f == c].sum()) for c in range(NUM_NOVEL)]
        pos_v = [v for v in cls_v if v > 0]
        med_v = float(np.median(pos_v)) if pos_v else 0.0
        if med_v > 0:
            for c, v in enumerate(cls_v):
                if v > med_v:
                    w_f[p_f == c] *= float(np.sqrt(med_v / float(v)))
    return p_f, w_f


def export_pl_dir(
    p_reg: np.ndarray,
    w_reg: np.ndarray,
    pack: dict,
    chunks: list,
    rg_offs: list,
    cache_dir: str,
    out_dir: str,
):
    os.makedirs(out_dir, exist_ok=True)
    tot_pts = 0
    for i, ch in enumerate(chunks):
        st, ed = rg_offs[i], rg_offs[i + 1]
        sc_p = pack["scenes"][ch]
        ridx = sc_p["r_sp"][sc_p["v_sp"]]
        vp = p_reg[st:ed][ridx]
        vw = w_reg[st:ed][ridx]
        inv = np.load(os.path.join(cache_dir, f"{ch}.npz"))["inverse_idx"].astype(np.int32)
        full_pl = np.where((vp >= 0) & (vw > 0.0), vp + NUM_BASE, -1).astype(np.int8)[inv]
        full_w = np.where((vp >= 0) & (vw > 0.0), vw, 0.0).astype(np.float16)[inv]
        tot_pts += int((full_pl >= NUM_BASE).sum())
        np.save(os.path.join(out_dir, f"{ch}_pl.npy"), full_pl)
        np.save(os.path.join(out_dir, f"{ch}_w.npy"), full_w)
    print(f"  [EXPORTED] {out_dir} (active_pts={tot_pts:,})", flush=True)


def run_for_shot(
    k_shot: int,
    seed: int,
    pack: dict,
    chunks: list,
    data_root: str,
    split_dir: str,
    cache_dir: str,
    device: torch.device,
    export_root: str = "",
):
    print(f"\n==================== ScanNet++ {k_shot}-shot (regis seed={seed}) ====================", flush=True)
    t0 = time.time()
    A = pack["A"].to(device)
    z_db_wh = F.normalize(pack["z_db_raw"].to(device) @ A, dim=-1)
    y_db = pack["y_db"].to(device)
    base_pools = [z_db_wh[y_db == b] for b in range(NUM_BASE)]

    cls2chunks = load_regis_support(data_root, k_shot, seed)
    sup_chunk_cls = defaultdict(list)
    for n_idx, pairs in cls2chunks.items():
        for orig_id, ch_name in pairs:
            sup_chunk_cls[ch_name].append(orig_id)

    chunk_root = os.path.join(data_root, split_dir)
    sup_mixed = []
    for n_idx in range(NUM_NOVEL):
        vecs = []
        for orig_id, ch_name in cls2chunks[n_idx]:
            sc_p = pack["scenes"][ch_name]
            npz = np.load(os.path.join(cache_dir, f"{ch_name}.npz"))
            raw_seg = np.load(os.path.join(chunk_root, ch_name, "segment.npy"))[:, 0].astype(np.int32)
            sp_full = sc_p["v_sp"][npz["inverse_idx"].astype(np.int32)]
            n_sp = int(sc_p["sp_sizes"].shape[0])
            sp_tot = np.bincount(sp_full, minlength=n_sp)
            m_pos = raw_seg == orig_id
            if not m_pos.any():
                continue
            sp_pos = np.bincount(sp_full[m_pos], minlength=n_sp)
            pos_sp = np.nonzero((sp_pos >= 5) & (sp_pos >= 0.4 * np.maximum(sp_tot, 1)))[0]
            if pos_sp.size == 0:
                pos_sp = np.nonzero(sp_pos > 0)[0]
            if pos_sp.size > 0:
                z_sp = F.normalize(torch.from_numpy(sc_p["zs_raw"][pos_sp].astype(np.float32)).to(device) @ A, dim=-1)
                vecs.append(z_sp)
                pos_r = np.unique(sc_p["r_sp"][pos_sp])
                vecs.append(F.normalize(torch.from_numpy(sc_p["z_r"][pos_r].astype(np.float32)).to(device), dim=-1))
        assert vecs, f"Empty support for {NOVEL_NAMES[n_idx]}"
        sup_mixed.append(torch.cat(vecs, dim=0))

    room_to_id = {}
    z_l, sc_l, vox_l, rb_l, rg_offs = [], [], [], [], [0]
    for ch in chunks:
        sc_p = pack["scenes"][ch]
        rm = chunk_to_room(ch)
        if rm not in room_to_id:
            room_to_id[rm] = len(room_to_id)
        nr = int(sc_p["z_r"].shape[0])
        z_l.append(torch.from_numpy(sc_p["z_r"].astype(np.float32)))
        sc_l.append(torch.full((nr,), room_to_id[rm], dtype=torch.long))
        vox_l.append(sc_p["r_vox"].astype(np.int64))
        rb_l.append(sc_p["r_base"].astype(np.int16))
        rg_offs.append(rg_offs[-1] + nr)

    Z_u = F.normalize(torch.cat(z_l, dim=0).to(device), dim=-1)
    sc_u = torch.cat(sc_l, dim=0).to(device)
    vox_np = np.concatenate(vox_l, axis=0)
    vox_t = torch.from_numpy(vox_np).to(device)
    rb_np = np.concatenate(rb_l, axis=0)
    unlab_np = rb_np < 0
    unlab_t = torch.from_numpy(unlab_np).to(device)
    val4_np = vox_np >= 4
    val4_t = torch.from_numpy(val4_np).to(device)
    val1_np = vox_np >= 1
    val1_t = torch.from_numpy(val1_np).to(device)

    reg_unk_tot, reg_nov_pts = build_exact_region_gt_table(
        pack, chunks, data_root, split_dir, cache_dir, sup_chunk_cls, rg_offs
    )
    print(f"[TABLE] n_reg={Z_u.shape[0]} unlab_reg={int(unlab_np.sum())} ({100*unlab_np.mean():.1f}%) built in {time.time()-t0:.1f}s", flush=True)

    # Prebuild graphs: (1) full graph k=20 (old), (2) unlabeled-only graph k=10 & k=20
    S_full20, _ = build_cross_scene_mutual_knn(Z_u, sc_u, k=20, gamma=3.0)
    u_idx = torch.nonzero(unlab_t, as_tuple=False).squeeze(-1)
    Z_unlab = Z_u[u_idx]
    sc_unlab = sc_u[u_idx]
    S_unlab20, _ = build_cross_scene_mutual_knn(Z_unlab, sc_unlab, k=20, gamma=3.0)
    S_unlab10, _ = build_cross_scene_mutual_knn(Z_unlab, sc_unlab, k=10, gamma=3.0)

    def _diffuse_unlab(S_ul, P_all, alpha=0.80, iters=20):
        P_out = P_all.clone()
        F_ul = diffuse_manifold(S_ul, P_all[u_idx], alpha=alpha, iters=iters)
        F_ul = F_ul / F_ul.sum(dim=1, keepdim=True).clamp_min(1e-6)
        P_out[u_idx] = F_ul
        return P_out

    res = {}

    # V0: support_proto (r_vox >= 1)
    with torch.no_grad():
        W_pr = torch.stack(
            [F.normalize(p.mean(0), dim=-1) for p in base_pools] + [F.normalize(p.mean(0), dim=-1) for p in sup_mixed],
            dim=0,
        )
        P_pr = F.softmax(12.0 * (Z_u @ W_pr.T), dim=1).cpu()
        raw_pr = P_pr.argmax(dim=1).numpy()
        p_pr = np.where(val1_np & (raw_pr >= NUM_BASE), raw_pr - NUM_BASE, -1)
        w_pr = np.where(p_pr >= 0, P_pr[np.arange(len(p_pr)), np.clip(raw_pr, 0, NUM_BASE + NUM_NOVEL - 1)].numpy(), 0.0)
    res["V0_support_proto"] = eval_fast_exact(p_pr, w_pr, reg_unk_tot, reg_nov_pts, "V0_support_proto")

    # V1: m1_nobridge (balanced cosine head, s=12.0, r_vox >= 1)
    W0, b0 = fit_balanced_bridge_head(base_pools, sup_mixed, Z_u, None, val1_t, device, temp=12.0, steps=180, seed=42)
    with torch.no_grad():
        lg0 = 12.0 * (Z_u @ W0.T) + b0
        P0 = F.softmax(lg0, dim=1).cpu()
        raw0 = P0.argmax(dim=1).numpy()
        p0 = np.where(val1_np & (raw0 >= NUM_BASE), raw0 - NUM_BASE, -1)
        w0 = np.where(p0 >= 0, P0[np.arange(len(p0)), np.clip(raw0, 0, NUM_BASE + NUM_NOVEL - 1)].numpy(), 0.0)
    res["V1_m1_nobridge"] = eval_fast_exact(p0, w0, reg_unk_tot, reg_nov_pts, "V1_m1_nobridge")

    # V2: old oab_only (exact baseline reference: full graph k=20, unnormalized br_w, Q>0.5, r_vox>=4)
    W_o, b_o = W0.clone(), b0.clone()
    for r_i in range(2):
        with torch.no_grad():
            lg = 12.0 * (Z_u @ W_o.T) + b_o
            if r_i == 0:
                qm = F.softmax(torch.cat([torch.logsumexp(lg[:, :NUM_BASE], dim=1, keepdim=True), lg[:, NUM_BASE:]], dim=1), dim=1)
            else:
                Fk = diffuse_manifold(S_full20, F.softmax(lg, dim=1), alpha=0.80, iters=20)
                Fnk = Fk / Fk.sum(dim=1, keepdim=True).clamp(min=1e-6)
                qm = torch.cat([Fnk[:, :NUM_BASE].sum(dim=1, keepdim=True), Fnk[:, NUM_BASE:]], dim=1)
        W_o, b_o = fit_soft_map_head(base_pools, sup_mixed, Z_u, qm, val4_t, device, temp=12.0, steps=120, w_init=W_o, b_init=b_o, seed=43 + r_i)
    with torch.no_grad():
        Fo = diffuse_manifold(S_full20, F.softmax(12.0 * (Z_u @ W_o.T) + b_o, dim=1), alpha=0.80, iters=20).cpu()
        Fo = Fo / Fo.sum(dim=1, keepdim=True).clamp_min(1e-6)
        raw_o = Fo.argmax(dim=1).numpy()
        po = np.where(val4_np & (raw_o >= NUM_BASE), raw_o - NUM_BASE, -1)
        wo = np.where(po >= 0, Fo[np.arange(len(po)), np.clip(raw_o, 0, NUM_BASE + NUM_NOVEL - 1)].numpy(), 0.0)
    res["V2_oab_old"] = eval_fast_exact(po, wo, reg_unk_tot, reg_nov_pts, "V2_oab_old")

    # V3: OAB on UNLABELED-ONLY graph (k=10, balanced 64.0 weight, q_min=0.0, r_vox>=1)
    def _run_oab_unlab(S_ul, alpha=0.80, q_min=0.0):
        W_e, b_e = W0.clone(), b0.clone()
        for r_i in range(2):
            with torch.no_grad():
                lg = 12.0 * (Z_u @ W_e.T) + b_e
                if r_i == 0:
                    qm = F.softmax(torch.cat([torch.logsumexp(lg[:, :NUM_BASE], dim=1, keepdim=True), lg[:, NUM_BASE:]], dim=1), dim=1)
                else:
                    Fnk = _diffuse_unlab(S_ul, F.softmax(lg, dim=1), alpha=alpha, iters=20)
                    qm = torch.cat([Fnk[:, :NUM_BASE].sum(dim=1, keepdim=True), Fnk[:, NUM_BASE:]], dim=1)
            W_e, b_e = fit_balanced_bridge_head(
                base_pools, sup_mixed, Z_u, qm, val1_t, device, temp=12.0, steps=120,
                w_init=W_e, b_init=b_e, q_min=q_min, unlab_mask=unlab_t, seed=43 + r_i,
            )
        return W_e, b_e

    W_u10, b_u10 = _run_oab_unlab(S_unlab10, alpha=0.80, q_min=0.0)
    with torch.no_grad():
        Fu10 = _diffuse_unlab(S_unlab10, F.softmax(12.0 * (Z_u @ W_u10.T) + b_u10, dim=1), alpha=0.80, iters=20).cpu()
        raw_u10 = Fu10.argmax(dim=1).numpy()
        pu10 = np.where(val1_np & (raw_u10 >= NUM_BASE), raw_u10 - NUM_BASE, -1)
        wu10 = np.where(pu10 >= 0, Fu10[np.arange(len(pu10)), np.clip(raw_u10, 0, NUM_BASE + NUM_NOVEL - 1)].numpy(), 0.0)
    res["V3_oab_unlab_k10"] = eval_fast_exact(pu10, wu10, reg_unk_tot, reg_nov_pts, "V3_oab_unlab_k10")

    W_u20, b_u20 = _run_oab_unlab(S_unlab20, alpha=0.80, q_min=0.0)
    with torch.no_grad():
        Fu20 = _diffuse_unlab(S_unlab20, F.softmax(12.0 * (Z_u @ W_u20.T) + b_u20, dim=1), alpha=0.80, iters=20).cpu()
        raw_u20 = Fu20.argmax(dim=1).numpy()
        pu20 = np.where(val1_np & (raw_u20 >= NUM_BASE), raw_u20 - NUM_BASE, -1)
        wu20 = np.where(pu20 >= 0, Fu20[np.arange(len(pu20)), np.clip(raw_u20, 0, NUM_BASE + NUM_NOVEL - 1)].numpy(), 0.0)
    res["V4_oab_unlab_k20"] = eval_fast_exact(pu20, wu20, reg_unk_tot, reg_nov_pts, "V4_oab_unlab_k20")

    # V5: M1 + Slim SR ONLY (ZERO OAB, ZERO s_cal, ZERO pi_n, r_vox>=1)
    with torch.no_grad():
        P_open_m1 = build_tail_gmm_open_set_probs(lg0, val1_t)
        mass_m1 = (1.0 - P_open_m1[:, -1]).cpu()
        p_sro, w_sro = decode_open_probs(P_open_m1.cpu(), mass_m1, val1_np, vox_np, use_inv_sqrt_damp=True)
    res["V5_m1_sr_no_oab"] = eval_fast_exact(p_sro, w_sro, reg_unk_tot, reg_nov_pts, "V5_m1_sr_no_oab")

    # V6: Old full_oab_sr (exact reference: s_cal=15, pi_n^1.0, full graph k=20, r_vox>=4)
    Fn_old, mass_old, T_old = run_unified_osg_em_probs(
        Z_u, val4_t, vox_t, sc_u, base_pools, sup_mixed,
        z_db=z_db_wh, y_db=y_db, temp_mode="nll", n_em_rounds=2, k_knn=20, gamma=3.0, alpha=0.80, seed=42,
    )
    p_old, w_old = decode_open_probs(Fn_old, mass_old, val4_np, vox_np, use_inv_sqrt_damp=True)
    res["V6_old_oab_sr"] = eval_fast_exact(p_old, w_old, reg_unk_tot, reg_nov_pts, f"V6_old_oab_sr(s={T_old:.1f})")

    # D1_oab_direct_gmm: Proposed Slimmed Full Method
    # Fixed unlabeled-graph OAB (k=10, balanced 64/64 weight, no Q>0.5) + Direct Tail-GMM SR
    # (ZERO s_cal calibration, ZERO pi_n^{+1.0} volume prior, ZERO redundant 3rd absorbing diffusion, r_vox >= 1)
    with torch.no_grad():
        lg_u10 = 12.0 * (Z_u @ W_u10.T) + b_u10
        P_open_u10 = build_tail_gmm_open_set_probs(lg_u10, val1_t & unlab_t)
        p_d1, w_d1 = decode_open_probs(P_open_u10.cpu(), (1.0 - P_open_u10[:, -1]).cpu(), val1_np, vox_np, use_inv_sqrt_damp=True)
    res["D1_oab_direct_gmm"] = eval_fast_exact(p_d1, w_d1, reg_unk_tot, reg_nov_pts, "D1_oab_direct_gmm")

    # V7a: Slim OAB(unlab k=10) + Slim SR WITH absorbing diffusion (for reference)
    with torch.no_grad():
        Fn_u10 = _diffuse_unlab(S_unlab10, P_open_u10, alpha=0.80, iters=20).cpu()
        mass_u10 = (1.0 - Fn_u10[:, -1])
        p_v7a, w_v7a = decode_open_probs(Fn_u10, mass_u10, val1_np, vox_np, use_inv_sqrt_damp=True)
    res["V7a_slim_unlab10_sr"] = eval_fast_exact(p_v7a, w_v7a, reg_unk_tot, reg_nov_pts, "V7a_slim_unlab10_sr")

    # V7b: Slim OAB(unlab k=20) + Slim SR (ZERO s_cal, ZERO pi_n, Tail-GMM absorbing diffusion on S_unlab20, r_vox>=1)
    with torch.no_grad():
        lg_u20 = 12.0 * (Z_u @ W_u20.T) + b_u20
        P_open_u20 = build_tail_gmm_open_set_probs(lg_u20, val1_t & unlab_t)
        Fn_u20 = _diffuse_unlab(S_unlab20, P_open_u20, alpha=0.80, iters=20).cpu()
        mass_u20 = (1.0 - Fn_u20[:, -1])
        p_v7b, w_v7b = decode_open_probs(Fn_u20, mass_u20, val1_np, vox_np, use_inv_sqrt_damp=True)
    res["V7b_slim_unlab20_sr"] = eval_fast_exact(p_v7b, w_v7b, reg_unk_tot, reg_nov_pts, "V7b_slim_unlab20_sr")

    # V7c: Slim OAB(unlab k=10) + Slim SR WITHOUT inv-sqrt damping (pure confidence weight, zero volume hacks at all!)
    p_v7c, w_v7c = decode_open_probs(Fn_u10, mass_u10, val1_np, vox_np, use_inv_sqrt_damp=False)
    res["V7c_slim_u10_nodamp"] = eval_fast_exact(p_v7c, w_v7c, reg_unk_tot, reg_nov_pts, "V7c_slim_u10_nodamp")

    # V8: Old graph S_full20 + Slim SR (ZERO s_cal, ZERO pi_n, r_vox>=1) to isolate graph choice vs pi_n deletion!
    with torch.no_grad():
        lg_o = 12.0 * (Z_u @ W_o.T) + b_o
        P_open_o = build_tail_gmm_open_set_probs(lg_o, val1_t)
        Fn_f20 = diffuse_manifold(S_full20, P_open_o, alpha=0.80, iters=20).cpu()
        Fn_f20 = Fn_f20 / Fn_f20.sum(dim=1, keepdim=True).clamp_min(1e-6)
        mass_f20 = (1.0 - Fn_f20[:, -1])
        p_v8, w_v8 = decode_open_probs(Fn_f20, mass_f20, val1_np, vox_np, use_inv_sqrt_damp=True)
    res["V8_full20_slim_sr"] = eval_fast_exact(p_v8, w_v8, reg_unk_tot, reg_nov_pts, "V8_full20_slim_sr")

    if export_root:
        if k_shot == 5:
            export_pl_dir(p_pr, w_pr, pack, chunks, rg_offs, cache_dir, os.path.join(export_root, "pl_5s_proto"))
            export_pl_dir(p0, w0, pack, chunks, rg_offs, cache_dir, os.path.join(export_root, "pl_5s_m1_nobridge"))
            export_pl_dir(pu10, wu10, pack, chunks, rg_offs, cache_dir, os.path.join(export_root, "pl_5s_oab_u10"))
            export_pl_dir(p_sro, w_sro, pack, chunks, rg_offs, cache_dir, os.path.join(export_root, "pl_5s_m1_sr"))
            export_pl_dir(p_d1, w_d1, pack, chunks, rg_offs, cache_dir, os.path.join(export_root, "pl_5s_d1_direct_gmm"))
        else:
            export_pl_dir(p_d1, w_d1, pack, chunks, rg_offs, cache_dir, os.path.join(export_root, f"pl_{k_shot}s_d1_direct_gmm"))

    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/6TB/jh/ws_local/data/ScanNetpp")
    ap.add_argument("--split-dir", default="train_grid1mm_chunk6x6_stride3x3")
    ap.add_argument("--cache-dir", default="/6TB/jh/ws_local/exp/20261213_gfs_std_scpp/cache")
    ap.add_argument("--pack-path", default="/6TB/jh/ws_local/exp/20261213_gfs_std_scpp/packs/scpp_semgeom_t65.pt")
    ap.add_argument("--regis-seed", type=int, default=10)
    ap.add_argument("--shots", default="5,1")
    ap.add_argument("--export-root", default="")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--gpu", type=int, default=1)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    pack = torch.load(args.pack_path, map_location="cpu", weights_only=False)
    chunks = sorted(pack["scenes"].keys())
    all_res = {}
    for s in args.shots.split(","):
        k = int(s.strip())
        all_res[f"{k}shot"] = run_for_shot(
            k, args.regis_seed, pack, chunks, args.data_root, args.split_dir, args.cache_dir, device,
            export_root=args.export_root,
        )
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)
    print(f"\n[SAVED] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
