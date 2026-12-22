"""Zero-training offline probe verifying:
1. Genuine cross-scene bridging recovery in 3.2 (L1 +A vs L2 +A+B vs Full 33e1bb9):
   - What share of Full's true novel TP points/regions were MISSED or LOW-CONFIDENCE under direct
     support prototype matching (L1 +A)?
   - Are those bridged TP regions strictly further from support prototypes W_ref (more diverse /
     heterogeneous) than direct-hit TP regions?
   - How much clutter & base-FP did Module C intercept vs closed-set bridging L2?
2. Root-cause diagnosis of 1-shot pseudo-label overflow (ScanNet++ 1s act=52.9% & ScanNet200 1s act=43.7%):
   - Round-by-round trace (R0 before diff -> R0 after diff -> R1 after prototype update -> R2 full)
   - Top overflowing classes, their EB moments (mu_k vs global g_mu), and why GMM accepts their clutter.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from ws_ss_fs3d.core.paths import setup_sys_path

setup_sys_path()

from ws_ss_fs3d.std_gfs.scannet200_probe import BASE_NAMES as SC200_BASE, NOVEL_NAMES as SC200_NOV  # noqa: E402
from ws_ss_fs3d.std_gfs.scannetpp_probe import BASE_NAMES as SCPP_BASE, NOVEL_NAMES as SCPP_NOV  # noqa: E402
from ws_ss_fs3d.std_gfs.unified_bridge_clean import (  # noqa: E402
    build_clean_open_probs,
    run_clean_open_bridge,
    support_clamped_open_diffuse,
)
from ws_ss_fs3d.std_gfs.unified_bridge_probe import _decode_probs, build_dataset_state  # noqa: E402
from ws_ss_fs3d.std_gfs.unified_bridge_sweep import decode_single_clean, extract_pure_unweighted_pools  # noqa: E402


def _eval_bridging_evidence(st: dict, sup: dict, nov_names: list, W_ref: torch.Tensor, P_l1: torch.Tensor, p2: np.ndarray, pf: np.ndarray, wf: np.ndarray):
    nb = st["num_base"]
    nn_ = st["num_novel"]
    C = nb + nn_
    rg = st["rg"]
    Z = rg["Z"]
    unlab = rg["unlab"].cpu().numpy().astype(bool)
    sup_m = sup["rg"]["mask"].astype(bool)
    eval_m = unlab & (~sup_m)  # strictly unlabeled non-support regions
    gt_cnt = rg["gt"]          # (N_rg, C+1), exact point counts per class; col C is clutter(-1)
    tot_pts = gt_cnt.sum(axis=1).astype(np.float64)
    maj_gt = gt_cnt.argmax(axis=1)  # 0..nb-1 base, nb..C-1 novel, C clutter

    with torch.no_grad():
        cos_all = (Z @ W_ref.T).cpu().numpy()  # (N_rg, C)

    p1_np = P_l1.detach().cpu().numpy()
    if p1_np.shape[1] == C + 1:
        arg1 = p1_np.argmax(axis=1)
        act1 = (arg1 >= nb) & (arg1 < C)
        pred1 = np.where(act1, arg1, -1)
        conf1 = p1_np[:, :C].max(axis=1)
    else:
        arg1 = p1_np.argmax(axis=1)
        act1 = arg1 >= nb
        pred1 = np.where(act1, arg1, -1)
        conf1 = p1_np.max(axis=1)

    # decode_single_clean returns 0..nn_-1 (0-based novel index) or -1; shift to global nb..C-1
    p2_g = np.where(p2 >= 0, nb + p2, -1)
    pf_g = np.where(pf >= 0, nb + pf, -1)
    act2 = p2_g >= nb
    actf = (pf_g >= nb) & (wf > 0)

    e = eval_m
    gt_e = gt_cnt[e]          # (N_e, C+1)
    tot_e = tot_pts[e]
    maj_e = maj_gt[e]
    pred1_e = pred1[e]
    conf1_e = conf1[e]
    act1_e = act1[e]
    pred2_e = p2_g[e]
    act2_e = act2[e]
    predf_e = pf_g[e]
    actf_e = actf[e]
    cos_e = cos_all[e]

    # Exact point-level TP inside predicted novel regions: gt_e[i, pred[i]]
    idx_e = np.arange(gt_e.shape[0])
    tp_pts_f = np.where(actf_e, gt_e[idx_e, np.clip(predf_e, 0, C)], 0.0)
    tp_pts_1 = np.where(act1_e, gt_e[idx_e, np.clip(pred1_e, 0, C)], 0.0)
    tp_pts_2 = np.where(act2_e, gt_e[idx_e, np.clip(pred2_e, 0, C)], 0.0)

    # Region-level TP (predicted novel class matches majority GT novel class)
    rg_tp_f = actf_e & (predf_e == maj_e) & (maj_e >= nb) & (maj_e < C)
    rg_tp_1 = act1_e & (pred1_e == maj_e) & (maj_e >= nb) & (maj_e < C)
    direct_rg = rg_tp_f & rg_tp_1
    bridged_rg = rg_tp_f & (~rg_tp_1)
    l1_hc_rg = rg_tp_1 & (conf1_e >= 0.70)
    non_hc_rg = rg_tp_f & (~l1_hc_rg)

    # Point-level TP split: points correctly recovered by Full whose region was MISSED by L1 vs already HIT by L1
    full_hit_mask = actf_e & (tp_pts_f > 0)
    same_l1_hit = act1_e & (pred1_e == predf_e)
    direct_tp_pts = float(tp_pts_f[full_hit_mask & same_l1_hit].sum())
    bridged_tp_pts = float(tp_pts_f[full_hit_mask & (~same_l1_hit)].sum())
    total_tp_pts = float(tp_pts_f.sum())

    # Similarity to initial support prototype W_ref[predf] for direct vs bridged TP regions
    cos_to_wref = cos_e[idx_e, np.clip(predf_e, 0, C - 1)]

    # Clutter & Base-FP blocking: L2 vs Full (exact point counts!)
    base_pts_e = gt_e[:, :nb].sum(axis=1)
    clu_pts_e = gt_e[:, C]
    l2_act_pts = float(tot_e[act2_e].sum())
    l2_clu_pts = float(clu_pts_e[act2_e].sum())
    l2_basefp_pts = float(base_pts_e[act2_e].sum())
    f_act_pts = float(tot_e[actf_e].sum())
    f_clu_pts = float(clu_pts_e[actf_e].sum())
    f_basefp_pts = float(base_pts_e[actf_e].sum())

    per_cls = {}
    for ci in range(nn_):
        c = nb + ci
        mc = actf_e & (predf_e == c)
        if mc.any() and tp_pts_f[mc].sum() > 0:
            tp_c = float(tp_pts_f[mc].sum())
            br_c = float(tp_pts_f[mc & (~same_l1_hit)].sum())
            per_cls[nov_names[ci]] = dict(
                full_tp_kpts=round(tp_c / 1e3, 1),
                bridged_tp_pt_pct=round(100.0 * br_c / max(tp_c, 1.0), 1),
                direct_cos=round(float(cos_to_wref[rg_tp_f & (maj_e == c) & same_l1_hit].mean()), 3) if (rg_tp_f & (maj_e == c) & same_l1_hit).any() else None,
                bridged_cos=round(float(cos_to_wref[rg_tp_f & (maj_e == c) & (~same_l1_hit)].mean()), 3) if (rg_tp_f & (maj_e == c) & (~same_l1_hit)).any() else None,
            )

    return dict(
        l1_tp_kpts=round(float(tp_pts_1.sum()) / 1e3, 1),
        l2_tp_kpts=round(float(tp_pts_2.sum()) / 1e3, 1),
        full_tp_kpts=round(total_tp_pts / 1e3, 1),
        direct_tp_kpts=round(direct_tp_pts / 1e3, 1),
        bridged_tp_kpts=round(bridged_tp_pts / 1e3, 1),
        bridged_tp_pts_pct=round(100.0 * bridged_tp_pts / max(total_tp_pts, 1.0), 2),
        full_tp_rgs=int(rg_tp_f.sum()),
        bridged_tp_rgs=int(bridged_rg.sum()),
        bridged_tp_rgs_pct=round(100.0 * bridged_rg.sum() / max(rg_tp_f.sum(), 1), 2),
        non_highconf_rgs_pct=round(100.0 * non_hc_rg.sum() / max(rg_tp_f.sum(), 1), 2),
        mean_cos_direct_tp=round(float(cos_to_wref[direct_rg].mean()), 4) if direct_rg.any() else None,
        mean_cos_bridged_tp=round(float(cos_to_wref[bridged_rg].mean()), 4) if bridged_rg.any() else None,
        p25_cos_direct_vs_bridged=[
            round(float(np.percentile(cos_to_wref[direct_rg], 25)), 4) if direct_rg.any() else None,
            round(float(np.percentile(cos_to_wref[bridged_rg], 25)), 4) if bridged_rg.any() else None,
        ],
        l2_prec_all_pt_pct=round(100.0 * float(tp_pts_2.sum()) / max(l2_act_pts, 1.0), 2),
        full_prec_all_pt_pct=round(100.0 * total_tp_pts / max(f_act_pts, 1.0), 2),
        clutter_blocked_pt_pct=round(100.0 * (1.0 - f_clu_pts / max(l2_clu_pts, 1.0)), 2),
        basefp_blocked_pt_pct=round(100.0 * (1.0 - f_basefp_pts / max(l2_basefp_pts, 1.0)), 2),
        per_class_bridged=per_cls,
    )


def _trace_1s_overflow(st: dict, sup: dict, nov_names: list, device: torch.device):
    nb, nn_ = st["num_base"], st["num_novel"]
    C = nb + nn_
    rg = st["rg"]
    Z = rg["Z"]
    base_mask = torch.from_numpy(rg["base"] >= 0).to(device)
    base_y = torch.from_numpy(rg["base"][rg["base"] >= 0].astype(np.int64)).to(device)
    sup_mask_t = torch.from_numpy(sup["rg"]["mask"]).to(device)
    u_idx_np = rg["u_idx"].cpu().numpy()
    s_mask = sup["rg"]["mask"][u_idx_np]
    s_cls = sup["rg"]["cls"][u_idx_np]
    valid_s = s_mask & (s_cls >= 0)
    pos_r = torch.from_numpy(np.nonzero(valid_s)[0]).long().to(device)
    y_r = torch.from_numpy((nb + s_cls[valid_s]).astype(np.int64)).to(device)
    sp_rg = sup["rg"]["pools_pure"]
    W_ref = torch.cat([st["W_base"], torch.stack([F.normalize(p.mean(0), dim=-1) for p in sp_rg], 0)], 0)
    sup_cnts = [int(p.shape[0]) for p in sp_rg]

    eval_m = rg["unlab"].cpu().numpy().astype(bool) & (~sup["rg"]["mask"].astype(bool))
    gt_e = rg["gt"][eval_m]
    tot_e = gt_e.sum(axis=1).astype(np.float64)
    idx_e = np.arange(gt_e.shape[0])

    def _sum_p(tag, pred_all, w_all=None):
        # pred_all from decode_single_clean is 0..nn_-1 or -1; shift to global nb..C-1
        pr_g = np.where(pred_all >= 0, nb + pred_all, -1)
        pr_e = pr_g[eval_m]
        act_e = (pr_e >= nb) & (pr_e < C) if w_all is None else ((pr_e >= nb) & (pr_e < C) & (w_all[eval_m] > 0))
        tp_pts = float(gt_e[idx_e[act_e], pr_e[act_e]].sum()) if act_e.any() else 0.0
        clu_pts = float(gt_e[act_e, C].sum()) if act_e.any() else 0.0
        act_pts = float(tot_e[act_e].sum())
        cls_list = []
        for ci in range(nn_):
            c = nb + ci
            mc = act_e & (pr_e == c)
            if mc.any():
                cp = float(tot_e[mc].sum())
                ctp = float(gt_e[mc, c].sum())
                cclu = float(gt_e[mc, C].sum())
                cls_list.append((nov_names[ci], round(cp / 1e6, 2), round(100.0 * ctp / max(cp, 1.0), 1), round(100.0 * cclu / max(cp, 1.0), 1), sup_cnts[ci]))
        cls_list.sort(key=lambda x: -x[1])
        return dict(
            tag=tag,
            act_pt_pct=round(100.0 * act_pts / max(float(tot_e.sum()), 1.0), 1),
            prec_all_pt_pct=round(100.0 * tp_pts / max(act_pts, 1.0), 1),
            clu_pt_pct=round(100.0 * clu_pts / max(act_pts, 1.0), 1),
            top3=cls_list[:3],
        )

    b0 = torch.zeros(C, device=device)
    P0 = build_clean_open_probs(Z, W_ref, b0, base_mask, base_y, rg["unlab"], sup_mask_t, open_mode="eb_tmm", scale=12.0, use_bias=False)
    P0_d = support_clamped_open_diffuse(rg["S10"], P0, rg["u_idx"], pos_r, y_r, alpha=0.80, iters=20)
    p0_pred, p0_w = decode_single_clean(P0, nb, nn_)
    p0d_pred, p0d_w = decode_single_clean(P0_d, nb, nn_)

    p1_pred, p1_w, _ = run_clean_open_bridge(
        Z, rg["S10"], rg["u_idx"], rg["unlab"], base_mask, base_y, sup_mask_t, pos_r, y_r,
        st["base_pools"], sp_rg, st["W_base"], nb, nn_,
        open_mode="eb_tmm", lam_prox=1.2, lam_unk=0.35, n_rounds=1, use_final_diff=False,
    )
    p2_pred, p2_w, _ = run_clean_open_bridge(
        Z, rg["S10"], rg["u_idx"], rg["unlab"], base_mask, base_y, sup_mask_t, pos_r, y_r,
        st["base_pools"], sp_rg, st["W_base"], nb, nn_,
        open_mode="eb_tmm", lam_prox=1.2, lam_unk=0.35, n_rounds=2, use_final_diff=False,
    )
    # Also test same-space base-quantile energy_q10 (no self-centering EB moment bug!) on 1-shot!
    peq_pred, peq_w, _ = run_clean_open_bridge(
        Z, rg["S10"], rg["u_idx"], rg["unlab"], base_mask, base_y, sup_mask_t, pos_r, y_r,
        st["base_pools"], sp_rg, st["W_base"], nb, nn_,
        open_mode="eb_tmm_e10", lam_prox=1.2, lam_unk=0.35, n_rounds=2, use_final_diff=False,
    )

    # Inspect EB-TMM self-centering diagnostic at R0: pred_count & m_c vs g_mu
    with torch.no_grad():
        lg0 = 12.0 * (Z @ W_ref.T)
        Pc0 = F.softmax(lg0, dim=1)
        pr0 = lg0.argmax(dim=1)
        pk0 = lg0[torch.arange(lg0.shape[0], device=device), pr0]
        pw0 = Pc0[torch.arange(lg0.shape[0], device=device), pr0].clamp_min(1e-4)
        u_ns = rg["unlab"] & (~sup_mask_t)
        g_mu = float(((pw0[u_ns] * pk0[u_ns]).sum() / pw0[u_ns].sum().clamp_min(1e-6)).item())
        b_q10 = float(12.0 * torch.quantile((Z[base_mask] * W_ref[base_y]).sum(dim=-1), 0.10).item())
        eb_diag = []
        for ci in range(nn_):
            c = nb + ci
            mc = (pr0 == c) & (~sup_mask_t)
            nc = int(mc.sum().item())
            m_c = float(((pw0[mc] * pk0[mc]).sum() / pw0[mc].sum().clamp_min(1e-6)).item()) if nc > 0 else 0.0
            eb_diag.append((nov_names[ci], nc, round(m_c, 2), sup_cnts[ci]))
        eb_diag.sort(key=lambda x: -x[1])

    return dict(
        g_mu=round(g_mu, 2),
        base_q10_logit=round(b_q10, 2),
        r0_top5_eb_pred_counts=eb_diag[:5],
        stages=[
            _sum_p("R0_eb_tmm_nodiff", p0_pred, p0_w),
            _sum_p("R0_eb_tmm_after_diff", p0d_pred, p0d_w),
            _sum_p("R1_eb_mstep", p1_pred, p1_w),
            _sum_p("R2_full_33e1bb9", p2_pred, p2_w),
            _sum_p("R2_eb_tmm_e10_check", peq_pred, peq_w),
        ],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["scpp", "sc200"])
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--pack-path", required=True)
    ap.add_argument("--regis-seed", type=int, default=10)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    st = build_dataset_state(args.dataset, args.data_root, args.cache_dir, args.pack_path, device)
    nov_names = SCPP_NOV if args.dataset == "scpp" else SC200_NOV

    nb, nn_ = st["num_base"], st["num_novel"]
    rg = st["rg"]
    base_mask = torch.from_numpy(rg["base"] >= 0).to(device)
    base_y = torch.from_numpy(rg["base"][rg["base"] >= 0].astype(np.int64)).to(device)
    u_idx_np = rg["u_idx"].cpu().numpy()

    # 1. 5-shot bridging evidence
    sup5 = extract_pure_unweighted_pools(st, 5, args.regis_seed, device)
    sup_mask5 = torch.from_numpy(sup5["rg"]["mask"]).to(device)
    s_m5 = sup5["rg"]["mask"][u_idx_np]
    s_c5 = sup5["rg"]["cls"][u_idx_np]
    vs5 = s_m5 & (s_c5 >= 0)
    pos5 = torch.from_numpy(np.nonzero(vs5)[0]).long().to(device)
    y5 = torch.from_numpy((nb + s_c5[vs5]).astype(np.int64)).to(device)
    sp5 = sup5["rg"]["pools_pure"]
    W_ref5 = torch.cat([st["W_base"], torch.stack([F.normalize(p.mean(0), dim=-1) for p in sp5], 0)], 0)

    b0 = torch.zeros(nb + nn_, device=device)
    P_l1_closed = F.softmax(12.0 * (rg["Z"] @ W_ref5.T), dim=1)
    P_l1_open = build_clean_open_probs(rg["Z"], W_ref5, b0, base_mask, base_y, rg["unlab"], sup_mask5, open_mode="eb_tmm", scale=12.0, use_bias=False)

    p_l2, _, _ = run_clean_open_bridge(
        rg["Z"], rg["S10"], rg["u_idx"], rg["unlab"], base_mask, base_y, sup_mask5, pos5, y5,
        st["base_pools"], sp5, st["W_base"], nb, nn_,
        open_mode="none", lam_prox=1.2, lam_unk=0.0, n_rounds=2, use_final_diff=False,
    )
    p_full, w_full, _ = run_clean_open_bridge(
        rg["Z"], rg["S10"], rg["u_idx"], rg["unlab"], base_mask, base_y, sup_mask5, pos5, y5,
        st["base_pools"], sp5, st["W_base"], nb, nn_,
        open_mode="eb_tmm", lam_prox=1.2, lam_unk=0.35, n_rounds=2, use_final_diff=False,
    )

    ev_closed = _eval_bridging_evidence(st, sup5, nov_names, W_ref5, P_l1_closed, p_l2, p_full, w_full)
    ev_open = _eval_bridging_evidence(st, sup5, nov_names, W_ref5, P_l1_open, p_l2, p_full, w_full)

    # 2. 1-shot overflow trace
    sup1 = extract_pure_unweighted_pools(st, 1, args.regis_seed, device)
    trace_1s = _trace_1s_overflow(st, sup1, nov_names, device)

    out = dict(
        dataset=args.dataset,
        regis_seed=args.regis_seed,
        elapsed_sec=round(time.time() - t0, 1),
        bridging_5s_vs_L1_closed=ev_closed,
        bridging_5s_vs_L1_open=ev_open,
        overflow_1s_trace=trace_1s,
    )
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[DONE] {args.dataset} ({out['elapsed_sec']}s) -> {args.out_json}", flush=True)
    print(f"  5s vs L1_closed: Full_TP={ev_closed['full_tp_kpts']}k pts | Bridged_TP={ev_closed['bridged_tp_kpts']}k ({ev_closed['bridged_tp_pts_pct']}% pts, {ev_closed['bridged_tp_rgs_pct']}% rgs) | cos(direct={ev_closed['mean_cos_direct_tp']} vs bridged={ev_closed['mean_cos_bridged_tp']})", flush=True)
    print(f"  5s vs L1_open  : L1_open_TP={ev_open['l1_tp_kpts']}k -> Full_TP={ev_open['full_tp_kpts']}k | Bridged_TP={ev_open['bridged_tp_kpts']}k ({ev_open['bridged_tp_pts_pct']}% pts, {ev_open['bridged_tp_rgs_pct']}% rgs) | cos(direct={ev_open['mean_cos_direct_tp']} vs bridged={ev_open['mean_cos_bridged_tp']})", flush=True)
    print(f"  5s Clutter/BaseFP blocked vs L2: clutter={ev_open['clutter_blocked_pt_pct']}%, baseFP={ev_open['basefp_blocked_pt_pct']}%, prec_all L2={ev_open['l2_prec_all_pt_pct']}% -> Full={ev_open['full_prec_all_pt_pct']}%", flush=True)
    print(f"  1s EB g_mu={trace_1s['g_mu']} base_q10={trace_1s['base_q10_logit']} top5_r0={trace_1s['r0_top5_eb_pred_counts']}", flush=True)
    for stg in trace_1s["stages"]:
        print(f"  1s [{stg['tag']:20s}] act={stg['act_pt_pct']:5.1f}% prec={stg['prec_all_pt_pct']:4.1f}% clu={stg['clu_pt_pct']:4.1f}% top3={stg['top3']}", flush=True)


if __name__ == "__main__":
    main()
