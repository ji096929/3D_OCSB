"""Zero-Training Decomposition & Non-Parametric Prototype Propagation Probe (ScanNet++ 5-shot & 1-shot).

Cleanly decomposes the +6.13 pp Stage-2 jump of g1 (30.72% -> 36.85%) and tests
overfitting-free non-parametric alternatives to fit_soft_map_head (which killed mouse & smoke detector):

  P0_raw_sp_dec0        : Raw superpoint dec0 (64-d) mean prototype (ZERO M1, ZERO dec2, ZERO whitening A)
  P1_raw_sp_192         : Raw superpoint dec0+dec2 (192-d) mean prototype (ZERO M1, ZERO whitening A)
  P2_sp_wh192           : Raw superpoint whitened 192-d mean prototype (ZERO M1 region merging)
  P3_m1_proto           : M1 region grouping + whitening A + mean prototype (= exact g1 36.85%!)
  P4_m1_shot_max        : M1 + whitening A + per-shot max/LSE multi-prototype (preserves multi-modal novel classes)
  P5_proto_diff_u10     : P3 + non-parametric cross-scene mutual-10NN diffusion on unlabeled graph (ZERO AdamW!)
  P6_proto_diff_f10     : P3 + non-parametric cross-scene mutual-10NN diffusion on full graph (ZERO AdamW!)
  P7_proto_trans_refine : P3 + 1-step closed-form transductive prototype refinement (0.5*sup + 0.5*diffused) + diffusion
  P8_proto_diff_gmm     : P5 + direct Tail-GMM open-set rejection (no AdamW, no s_cal, no pi_n)
  P9_m1_shot_diff       : P4 (per-shot LSE) + unlabeled-10NN diffusion (ZERO AdamW!)
  P10_m1_shot_diff_gmm  : P9 + direct Tail-GMM open-set rejection (soft weight + hard C+1 compare)

Evaluates bit-exactly on full-resolution unlabeled (-1) non-support points via exact superpoint & region contingency tables.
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
from ws_ss_fs3d.std_gfs.scannetpp_diag_probe import (  # noqa: E402
    build_exact_region_gt_table,
    decode_open_probs,
    eval_fast_exact,
    export_pl_dir,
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


def build_exact_sp_gt_table(
    pack: dict,
    chunks: list,
    data_root: str,
    split_dir: str,
    cache_dir: str,
    sup_chunk_cls: dict,
    sp_offs: list,
):
    """Precomputes bit-exact unlabeled point contingency table at raw SUPERPOINT level (for ZERO-M1 baselines)."""
    n_sp_tot = sp_offs[-1]
    sp_unk_tot = np.zeros(n_sp_tot, dtype=np.int64)
    sp_nov_pts = np.zeros((n_sp_tot, NUM_NOVEL), dtype=np.int64)
    chunk_root = os.path.join(data_root, split_dir)
    for i, ch in enumerate(chunks):
        st = sp_offs[i]
        sc_p = pack["scenes"][ch]
        raw_seg = np.load(os.path.join(chunk_root, ch, "segment.npy"))[:, 0].astype(np.int32)
        base_gt = map_raw_scpp(raw_seg, BASE_LUT_100)
        nov_gt = map_raw_scpp(raw_seg, NOVEL_LUT_100)
        inv = np.load(os.path.join(cache_dir, f"{ch}.npz"))["inverse_idx"].astype(np.int32)
        sp_full = st + sc_p["v_sp"][inv]

        eval_m = base_gt < 0
        for s_orig in sup_chunk_cls.get(ch, []):
            eval_m &= (raw_seg != s_orig)
        if not eval_m.any():
            continue
        s_ev = sp_full[eval_m]
        g_ev = nov_gt[eval_m]
        np.add.at(sp_unk_tot, s_ev, 1)
        mn = g_ev >= 0
        if mn.any():
            np.add.at(sp_nov_pts, (s_ev[mn], g_ev[mn]), 1)
    return sp_unk_tot, sp_nov_pts


def export_sp_pl_dir(
    p_sp: np.ndarray,
    w_sp: np.ndarray,
    pack: dict,
    chunks: list,
    sp_offs: list,
    cache_dir: str,
    out_dir: str,
):
    os.makedirs(out_dir, exist_ok=True)
    tot_pts = 0
    for i, ch in enumerate(chunks):
        st, ed = sp_offs[i], sp_offs[i + 1]
        sc_p = pack["scenes"][ch]
        v_sp = sc_p["v_sp"]
        vp = p_sp[st:ed][v_sp]
        vw = w_sp[st:ed][v_sp]
        inv = np.load(os.path.join(cache_dir, f"{ch}.npz"))["inverse_idx"].astype(np.int32)
        full_pl = np.where((vp >= 0) & (vw > 0.0), vp + NUM_BASE, -1).astype(np.int8)[inv]
        full_w = np.where((vp >= 0) & (vw > 0.0), vw, 0.0).astype(np.float16)[inv]
        tot_pts += int((full_pl >= NUM_BASE).sum())
        np.save(os.path.join(out_dir, f"{ch}_pl.npy"), full_pl)
        np.save(os.path.join(out_dir, f"{ch}_w.npy"), full_w)
    print(f"  [EXPORTED_SP] {out_dir} (active_pts={tot_pts:,})", flush=True)


@torch.no_grad()
def proto_logits(Z: torch.Tensor, W_base: torch.Tensor, nov_protos_list: list, scale: float = 12.0, lse_beta: float = 0.0):
    """Computes (N, C) logits from Base mean prototypes + Novel single or multi-shot prototypes."""
    lg_b = scale * (Z @ W_base.T)
    if lse_beta <= 0.0:
        W_n = torch.stack([F.normalize(p.mean(0), dim=-1) for p in nov_protos_list], dim=0)
        lg_n = scale * (Z @ W_n.T)
    else:
        # Multi-shot smooth max over per-shot prototypes (exact max when beta -> inf; reduces to single proto when K=1)
        cols = []
        for p_shots in nov_protos_list:
            # p_shots: (M, D) L2-normalized per-shot prototypes
            sims = Z @ p_shots.T  # (N, M)
            if p_shots.shape[0] == 1:
                s_c = sims[:, 0]
            else:
                s_c = torch.logsumexp(lse_beta * sims, dim=1) / lse_beta - np.log(float(p_shots.shape[0])) / lse_beta
            cols.append(scale * s_c)
        lg_n = torch.stack(cols, dim=1)
    return torch.cat([lg_b, lg_n], dim=1)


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
    print(f"\n==================== PROTO PROBE ScanNet++ {k_shot}-shot (regis seed={seed}) ====================", flush=True)
    t0 = time.time()
    A = pack["A"].to(device)
    z_db_raw = pack["z_db_raw"].float().to(device)  # (N_db, 192) = [dec0_norm, dec2_norm] / sqrt(2)
    z_db_dec0 = F.normalize(z_db_raw[:, :64], dim=-1)
    z_db_192 = F.normalize(z_db_raw, dim=-1)
    z_db_wh = F.normalize(z_db_raw @ A, dim=-1)
    y_db = pack["y_db"].to(device)

    W_base_dec0 = torch.stack([F.normalize(z_db_dec0[y_db == b].mean(0), dim=-1) for b in range(NUM_BASE)], dim=0)
    W_base_192 = torch.stack([F.normalize(z_db_192[y_db == b].mean(0), dim=-1) for b in range(NUM_BASE)], dim=0)
    W_base_wh = torch.stack([F.normalize(z_db_wh[y_db == b].mean(0), dim=-1) for b in range(NUM_BASE)], dim=0)

    cls2chunks = load_regis_support(data_root, k_shot, seed)
    sup_chunk_cls = defaultdict(list)
    for n_idx, pairs in cls2chunks.items():
        for orig_id, ch_name in pairs:
            sup_chunk_cls[ch_name].append(orig_id)

    # Collect support pools in all 4 spaces (raw sp dec0, raw sp 192, sp whitened 192, M1 region whitened + per-shot protos)
    chunk_root = os.path.join(data_root, split_dir)
    sup_sp_dec0, sup_sp_192, sup_sp_wh, sup_m1_all, sup_m1_shots = [], [], [], [], []
    for n_idx in range(NUM_NOVEL):
        v_d0, v_192, v_wh, v_m1, shot_mus = [], [], [], [], []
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
                zr_raw = torch.from_numpy(sc_p["zs_raw"][pos_sp].astype(np.float32)).to(device)
                zd0 = F.normalize(zr_raw[:, :64], dim=-1)
                z192 = F.normalize(zr_raw, dim=-1)
                zwh = F.normalize(zr_raw @ A, dim=-1)
                v_d0.append(zd0)
                v_192.append(z192)
                v_wh.append(zwh)

                pos_r = np.unique(sc_p["r_sp"][pos_sp])
                z_reg = F.normalize(torch.from_numpy(sc_p["z_r"][pos_r].astype(np.float32)).to(device), dim=-1)
                v_m1.append(zwh)
                v_m1.append(z_reg)
                shot_mus.append(F.normalize(torch.cat([zwh, z_reg], dim=0).mean(0), dim=-1))
        sup_sp_dec0.append(torch.cat(v_d0, dim=0))
        sup_sp_192.append(torch.cat(v_192, dim=0))
        sup_sp_wh.append(torch.cat(v_wh, dim=0))
        sup_m1_all.append(torch.cat(v_m1, dim=0))
        sup_m1_shots.append(torch.stack(shot_mus, dim=0))

    # Build concatenated superpoint & region tensors
    room_to_id = {}
    sp_raw_l, sp_offs = [], [0]
    z_l, sc_l, vox_l, rb_l, rg_offs = [], [], [], [], [0]
    for ch in chunks:
        sc_p = pack["scenes"][ch]
        rm = chunk_to_room(ch)
        if rm not in room_to_id:
            room_to_id[rm] = len(room_to_id)
        sp_raw_l.append(torch.from_numpy(sc_p["zs_raw"].astype(np.float32)))
        sp_offs.append(sp_offs[-1] + int(sc_p["zs_raw"].shape[0]))
        nr = int(sc_p["z_r"].shape[0])
        z_l.append(torch.from_numpy(sc_p["z_r"].astype(np.float32)))
        sc_l.append(torch.full((nr,), room_to_id[rm], dtype=torch.long))
        vox_l.append(sc_p["r_vox"].astype(np.int64))
        rb_l.append(sc_p["r_base"].astype(np.int16))
        rg_offs.append(rg_offs[-1] + nr)

    Z_sp_raw = torch.cat(sp_raw_l, dim=0).to(device)
    Z_sp_dec0 = F.normalize(Z_sp_raw[:, :64], dim=-1)
    Z_sp_192 = F.normalize(Z_sp_raw, dim=-1)
    Z_sp_wh = F.normalize(Z_sp_raw @ A, dim=-1)
    del Z_sp_raw

    Z_u = F.normalize(torch.cat(z_l, dim=0).to(device), dim=-1)
    sc_u = torch.cat(sc_l, dim=0).to(device)
    vox_np = np.concatenate(vox_l, axis=0)
    rb_np = np.concatenate(rb_l, axis=0)
    unlab_t = torch.from_numpy(rb_np < 0).to(device)
    val1_np = vox_np >= 1
    val1_t = torch.from_numpy(val1_np).to(device)
    u_idx = torch.nonzero(unlab_t, as_tuple=False).squeeze(-1)

    sp_unk_tot, sp_nov_pts = build_exact_sp_gt_table(pack, chunks, data_root, split_dir, cache_dir, sup_chunk_cls, sp_offs)
    reg_unk_tot, reg_nov_pts = build_exact_region_gt_table(pack, chunks, data_root, split_dir, cache_dir, sup_chunk_cls, rg_offs)
    print(f"[SETUP] sp={sp_offs[-1]} reg={rg_offs[-1]} unlab_reg={int(u_idx.numel())} ({time.time()-t0:.1f}s)", flush=True)

    S_u10, _ = build_cross_scene_mutual_knn(Z_u[u_idx], sc_u[u_idx], k=10, gamma=3.0)
    S_u20, _ = build_cross_scene_mutual_knn(Z_u[u_idx], sc_u[u_idx], k=20, gamma=3.0)
    S_f10, _ = build_cross_scene_mutual_knn(Z_u, sc_u, k=10, gamma=3.0)

    def _diff_u(S_ul, P_all, alpha=0.80, iters=20):
        P_out = P_all.clone()
        F_ul = diffuse_manifold(S_ul, P_all[u_idx], alpha=alpha, iters=iters)
        P_out[u_idx] = F_ul / F_ul.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return P_out

    def _argmax_decode(P_cpu: torch.Tensor):
        raw = P_cpu.argmax(dim=1).numpy()
        p = np.where(raw >= NUM_BASE, raw - NUM_BASE, -1).astype(np.int32)
        w = np.where(p >= 0, P_cpu[np.arange(len(p)), np.clip(raw, 0, NUM_BASE + NUM_NOVEL - 1)].numpy(), 0.0).astype(np.float32)
        return p, w

    res = {}
    with torch.no_grad():
        # P0: Raw superpoint dec0 prototype (ZERO M1, ZERO dec2, ZERO whitening A)
        P_d0 = F.softmax(proto_logits(Z_sp_dec0, W_base_dec0, sup_sp_dec0, scale=12.0), dim=1).cpu()
        p_d0, w_d0 = _argmax_decode(P_d0)
        res["P0_raw_sp_dec0"] = eval_fast_exact(p_d0, w_d0, sp_unk_tot, sp_nov_pts, "P0_raw_sp_dec0")

        # P1: Raw superpoint dec0+dec2 192-d prototype (ZERO M1, ZERO whitening A)
        P_192 = F.softmax(proto_logits(Z_sp_192, W_base_192, sup_sp_192, scale=12.0), dim=1).cpu()
        p_192, w_192 = _argmax_decode(P_192)
        res["P1_raw_sp_192"] = eval_fast_exact(p_192, w_192, sp_unk_tot, sp_nov_pts, "P1_raw_sp_192")

        # P2: Raw superpoint + Base whitening A (ZERO M1 region merging)
        P_swh = F.softmax(proto_logits(Z_sp_wh, W_base_wh, sup_sp_wh, scale=12.0), dim=1).cpu()
        p_swh, w_swh = _argmax_decode(P_swh)
        res["P2_sp_wh192"] = eval_fast_exact(p_swh, w_swh, sp_unk_tot, sp_nov_pts, "P2_sp_wh192")

        # P3: M1 region grouping + Base whitening A + mean prototype (= exact g1 36.85%!)
        lg_p3 = proto_logits(Z_u, W_base_wh, sup_m1_all, scale=12.0)
        P_p3 = F.softmax(lg_p3, dim=1)
        p_p3, w_p3 = _argmax_decode(P_p3.cpu())
        res["P3_m1_proto"] = eval_fast_exact(p_p3, w_p3, reg_unk_tot, reg_nov_pts, "P3_m1_proto")

        # P4: M1 + whitening A + per-shot LSE multi-prototype (beta=12.0, zero AdamW)
        lg_p4 = proto_logits(Z_u, W_base_wh, sup_m1_shots, scale=12.0, lse_beta=12.0)
        P_p4 = F.softmax(lg_p4, dim=1)
        p_p4, w_p4 = _argmax_decode(P_p4.cpu())
        res["P4_m1_shot_lse"] = eval_fast_exact(p_p4, w_p4, reg_unk_tot, reg_nov_pts, "P4_m1_shot_lse")

        # P5: P3 + Non-parametric unlabeled-10NN cross-scene diffusion (ZERO AdamW, ZERO EM!)
        P_p5 = _diff_u(S_u10, P_p3, alpha=0.80, iters=20)
        p_p5, w_p5 = _argmax_decode(P_p5.cpu())
        res["P5_proto_diff_u10"] = eval_fast_exact(p_p5, w_p5, reg_unk_tot, reg_nov_pts, "P5_proto_diff_u10")

        # P5b: P3 + Non-parametric unlabeled-20NN cross-scene diffusion
        P_p5b = _diff_u(S_u20, P_p3, alpha=0.80, iters=20)
        p_p5b, w_p5b = _argmax_decode(P_p5b.cpu())
        res["P5b_proto_diff_u20"] = eval_fast_exact(p_p5b, w_p5b, reg_unk_tot, reg_nov_pts, "P5b_proto_diff_u20")

        # P6: P3 + Non-parametric full-10NN cross-scene diffusion (for comparison)
        F_f10 = diffuse_manifold(S_f10, P_p3, alpha=0.80, iters=20)
        F_f10 = F_f10 / F_f10.sum(dim=1, keepdim=True).clamp_min(1e-6)
        p_p6, w_p6 = _argmax_decode(F_f10.cpu())
        res["P6_proto_diff_f10"] = eval_fast_exact(p_p6, w_p6, reg_unk_tot, reg_nov_pts, "P6_proto_diff_f10")

        # P7: Closed-Form Transductive Prototype Refinement (ZERO AdamW, ZERO bias drift!)
        # Refine each novel prototype as 0.5 * sup_proto + 0.5 * diffused_bridge_mean (unit-norm), then 1 pass diffusion!
        W_n_sup = torch.stack([F.normalize(p.mean(0), dim=-1) for p in sup_m1_all], dim=0)
        W_n_ref = []
        pred_u = P_p5[u_idx].argmax(dim=1)
        for ci in range(NUM_NOVEL):
            m_c = pred_u == (NUM_BASE + ci)
            if int(m_c.sum().item()) >= 4:
                w_c = P_p5[u_idx][m_c, NUM_BASE + ci].unsqueeze(1)
                mu_br = F.normalize((Z_u[u_idx][m_c] * w_c).sum(dim=0), dim=-1)
                W_n_ref.append(F.normalize(0.5 * W_n_sup[ci] + 0.5 * mu_br, dim=-1))
            else:
                W_n_ref.append(W_n_sup[ci])
        W_n_ref = torch.stack(W_n_ref, dim=0)
        lg_p7 = 12.0 * (Z_u @ torch.cat([W_base_wh, W_n_ref], dim=0).T)
        P_p7 = _diff_u(S_u10, F.softmax(lg_p7, dim=1), alpha=0.80, iters=20)
        p_p7, w_p7 = _argmax_decode(P_p7.cpu())
        res["P7_proto_cf_refine"] = eval_fast_exact(p_p7, w_p7, reg_unk_tot, reg_nov_pts, "P7_proto_cf_refine")

        # P8: P7 + Tail-GMM soft open-set reliability weighting (NO hard C+1 deletion -> preserves whiteboard/shelf!)
        P_gmm7 = build_tail_gmm_open_set_probs(lg_p7, val1_t & unlab_t)
        rel_7 = (1.0 - P_gmm7[:, -1]).cpu().numpy()
        p_p8, w_p8 = p_p7.copy(), (w_p7 * rel_7).astype(np.float32)
        res["P8_cf_refine_softgmm"] = eval_fast_exact(p_p8, w_p8, reg_unk_tot, reg_nov_pts, "P8_cf_refine_softgmm")

        # P9: P7 + Tail-GMM hard C+1 MAP decode (compare hard vs soft open-set rejection on non-AdamW prototypes!)
        p_unk7 = P_gmm7[:, -1:]
        P_dec7 = torch.cat([P_p7 * (1.0 - p_unk7), p_unk7], dim=1).cpu()
        p_p9, w_p9 = decode_open_probs(P_dec7, (1.0 - p_unk7.squeeze(1)).cpu(), val1_np, vox_np, use_inv_sqrt_damp=False)
        res["P9_cf_refine_hardgmm"] = eval_fast_exact(p_p9, w_p9, reg_unk_tot, reg_nov_pts, "P9_cf_refine_hardgmm")

        # P10: P4 (per-shot LSE) + unlabeled-10NN diffusion (ZERO AdamW!)
        P_p10 = _diff_u(S_u10, P_p4, alpha=0.80, iters=20)
        p_p10, w_p10 = _argmax_decode(P_p10.cpu())
        res["P10_shot_lse_diff_u10"] = eval_fast_exact(p_p10, w_p10, reg_unk_tot, reg_nov_pts, "P10_shot_lse_diff_u10")

    if export_root:
        export_sp_pl_dir(p_d0, w_d0, pack, chunks, sp_offs, cache_dir, os.path.join(export_root, f"pl_{k_shot}s_P0_raw_sp_dec0"))
        export_pl_dir(p_p7, w_p7, pack, chunks, rg_offs, cache_dir, os.path.join(export_root, f"pl_{k_shot}s_P7_cf_refine"))
        export_pl_dir(p_p8, w_p8, pack, chunks, rg_offs, cache_dir, os.path.join(export_root, f"pl_{k_shot}s_P8_cf_softgmm"))
        export_pl_dir(p_p10, w_p10, pack, chunks, rg_offs, cache_dir, os.path.join(export_root, f"pl_{k_shot}s_P10_lse_diff"))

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
    ap.add_argument("--gpu", type=int, default=0)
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
