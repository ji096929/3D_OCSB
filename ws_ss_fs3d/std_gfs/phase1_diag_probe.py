"""Phase-1 Deep Diagnostic & 3.2 Reduction Gate Probe (ScanNet++ & ScanNet200).

Runs on 1 GPU in ~2 minutes per dataset and delivers:
  1. M1 Region-Merging Swallowing & Purity Audit (SP vs M1): checks whether tiny novel classes
     (e.g., mouse, smoke detector, toilet paper, keyboard) are absorbed into Base regions before
     unlabeled mining even starts.
  2. Complete 3.2 Reduction Ladder on 5-shot & 1-shot using the exact Stage-2-isomorphic proxy:
       - L1_proto_rg (+A), L1_proto_sp (NO-M1 proto), L1_proto_nowh (NO-Whiten proto)
       - L2_closed_br (+A+B, no open-set C)
       - R0_1pass_eb (T=0 proto-update: pure single-pass open-set diffusion, ZERO offline optimization/losses!)
       - R0_1pass_eq10 (T=0 proto-update + single base-quantile energy_q10, ZERO GMM & ZERO proto-update!)
       - R0_1pass_nowh (T=0 proto-update + NO-Whiten)
       - R1_eb (1-round prototype update)
       - R2_lp0 (lam_prox=0), R2_lu0 (lam_unk=0 with K+1 diffusion), R2_nom1, R2_nowh, R2_full_33e1bb9
  3. Exact per-class TP / FP(base, novel, clutter) / FN(unk, base, novel) trace for target classes.
  4. Optional compact .pt export for Stage-2 validation of winning reduction candidates.
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from ws_ss_fs3d.core.paths import setup_sys_path

setup_sys_path()

from ws_ss_fs3d.std_gfs.scannet200_probe import BASE_NAMES as SC200_BASE, NOVEL_NAMES as SC200_NOV  # noqa: E402
from ws_ss_fs3d.std_gfs.scannetpp_probe import BASE_NAMES as SCPP_BASE, NOVEL_NAMES as SCPP_NOV  # noqa: E402
from ws_ss_fs3d.std_gfs.unified_bridge_clean import (  # noqa: E402
    _build_unwhitened_level_inputs,
    run_clean_open_bridge,
)
from ws_ss_fs3d.std_gfs.unified_bridge_probe import (  # noqa: E402
    _decode_probs,
    build_dataset_state,
    evaluate_candidate,
)
from ws_ss_fs3d.std_gfs.unified_bridge_sweep import extract_pure_unweighted_pools  # noqa: E402

SCPP_FOCUS = [
    "mouse", "keyboard", "smoke detector", "telephone", "bottle",
    "paper", "window frame", "windowsill", "shelf",
]
SC200_FOCUS = [
    "office chair", "toilet paper", "jacket", "keyboard", "towel",
    "recycling bin", "dresser", "clothes", "lamp", "box", "mirror", "trash can",
]


def audit_m1_swallow(st: dict, base_names: list, nov_names: list, focus_names: list) -> dict:
    """Measures how much GT of each novel class is swallowed into base>=0 units under SP vs M1."""
    nb = st["num_base"]
    C = nb + st["num_novel"]
    all_names = base_names + nov_names + ["clutter(-1)"]
    out = {}
    for cname in focus_names:
        if cname not in nov_names:
            continue
        ni = nov_names.index(cname)
        col = nb + ni
        rec = {}
        for lv_name in ("sp", "rg"):
            lv = st[lv_name]
            gt = lv["gt"]  # (N_u, C+1)
            gt_c = gt[:, col]
            tot_c = int(gt_c.sum())
            in_base_mask = lv["base"] >= 0
            swallowed = int(gt_c[in_base_mask].sum())
            # Which base classes absorbed this novel class?
            abs_by = {}
            if swallowed > 0:
                b_ids = lv["base"][in_base_mask]
                for b in range(nb):
                    v = int(gt_c[in_base_mask][b_ids == b].sum())
                    if v > 0:
                        abs_by[base_names[b]] = round(100.0 * v / max(tot_c, 1), 1)
            top_abs = sorted(abs_by.items(), key=lambda kv: -kv[1])[:3]
            # Weighted average region purity for GT points in unlabeled units
            unlab_c = gt_c[~in_base_mask]
            u_tot = gt[~in_base_mask].sum(axis=1)
            if unlab_c.sum() > 0:
                pur = float((unlab_c * (unlab_c / np.maximum(u_tot, 1))).sum() / unlab_c.sum()) * 100.0
                # Also what is the dominant other class sharing those unlabeled units?
                share_other = (gt[~in_base_mask] * (unlab_c[:, None] / np.maximum(u_tot[:, None], 1))).sum(axis=0)
                share_other[col] = 0.0
                top_mix = sorted(
                    [(all_names[j], round(100.0 * float(share_other[j]) / max(float(unlab_c.sum()), 1.0), 1))
                     for j in range(C + 1) if share_other[j] > 0],
                    key=lambda kv: -kv[1],
                )[:2]
            else:
                pur, top_mix = 0.0, []
            rec[lv_name] = dict(
                gt_pts=tot_c,
                swallowed_base_pct=round(100.0 * swallowed / max(tot_c, 1), 1),
                top_absorbers=top_abs,
                unlab_purity_pct=round(pur, 1),
                top_co_mix=top_mix,
            )
        out[cname] = rec
    return out


def analyze_per_class(
    st: dict,
    sup: dict,
    level: str,
    p_out: np.ndarray,
    w_out: np.ndarray,
    base_names: list,
    nov_names: list,
    focus_names: list,
) -> dict:
    """Exact per-class TP / FP breakdown (Base / Novel / Clutter) and FN predicted destination."""
    nb = st["num_base"]
    C = nb + st["num_novel"]
    lv = st[level]
    gt = lv["gt"]  # (N_u, C+1)
    valid_u = (lv["base"] < 0) & (~sup[level]["mask"])
    p_eff = np.where(valid_u, p_out, -1)
    w_eff = np.where(valid_u & (p_out >= 0), w_out, 0.0)
    all_names = base_names + nov_names + ["clutter(-1)"]

    res = {}
    for cname in focus_names:
        if cname not in nov_names:
            continue
        ni = nov_names.index(cname)
        col = nb + ni
        gt_u = gt[valid_u, col].astype(np.float64)
        gt_tot = float(gt_u.sum())

        # Predicted as ni
        m_pred = valid_u & (p_eff == ni) & (w_eff > 0.0)
        n_units = int(m_pred.sum())
        if n_units > 0:
            w_p = w_eff[m_pred].astype(np.float64)
            gt_m = gt[m_pred].astype(np.float64)
            w_tp = float((w_p * gt_m[:, col]).sum())
            w_fp_base = float((w_p[:, None] * gt_m[:, :nb]).sum())
            w_fp_nov = float((w_p[:, None] * gt_m[:, nb:C]).sum()) - w_tp
            w_fp_clut = float((w_p * gt_m[:, C]).sum())
            w_tot = w_tp + w_fp_base + w_fp_nov + w_fp_clut
            prec_all = 100.0 * w_tp / max(w_tot, 1e-6)
            prec_in = 100.0 * w_tp / max(w_tp + w_fp_base + w_fp_nov, 1e-6)
            w_rec = 100.0 * w_tp / max(gt_tot, 1e-6)
            raw_rec = 100.0 * float(gt_m[:, col].sum()) / max(gt_tot, 1e-6)
            mean_w = float(w_p.mean())
            # Top-2 FP source classes
            fp_src = (w_p[:, None] * gt_m).sum(axis=0)
            fp_src[col] = 0.0
            top_fp = sorted(
                [(all_names[j], round(100.0 * float(fp_src[j]) / max(w_tot, 1e-6), 1))
                 for j in range(C + 1) if fp_src[j] > 0],
                key=lambda kv: -kv[1],
            )[:2]
        else:
            w_tp = w_fp_base = w_fp_nov = w_fp_clut = 0.0
            prec_all = prec_in = w_rec = raw_rec = mean_w = 0.0
            top_fp = []

        # Where did GT of ni in unlabeled units get predicted? (-1 unk vs other novel classes)
        p_u = p_eff[valid_u]
        unk_gt = float(gt_u[p_u < 0].sum())
        other_nov = []
        for nj in range(st["num_novel"]):
            if nj == ni:
                continue
            v = float(gt_u[p_u == nj].sum())
            if v > 0:
                other_nov.append((nov_names[nj], round(100.0 * v / max(gt_tot, 1e-6), 1)))
        other_nov.sort(key=lambda kv: -kv[1])
        res[cname] = dict(
            n_units=n_units,
            mean_w=round(mean_w, 3),
            wRec=round(w_rec, 1),
            rawRec=round(raw_rec, 1),
            wPrec_all=round(prec_all, 1),
            wPrec_in=round(prec_in, 1),
            clut_fp_ratio=round(w_fp_clut / max(w_tp + 1.0, 1.0), 1),
            top_fp=top_fp,
            gt_to_unk_pct=round(100.0 * unk_gt / max(gt_tot, 1e-6), 1),
            gt_to_other_nov=other_nov[:2],
        )
    return res


def save_compact_pt(st: dict, sup: dict, level: str, p_out: np.ndarray, w_out: np.ndarray, out_pt: str):
    nb = st["num_base"]
    lv = st[level]
    valid_unlab = (lv["base"] < 0) & (~sup[level]["mask"])
    p_m = np.where(valid_unlab, p_out, -1).astype(np.int32)
    w_m = np.where(valid_unlab & (p_m >= 0), w_out, 0.0).astype(np.float32)
    os.makedirs(os.path.dirname(out_pt), exist_ok=True)
    pt_dict = {}
    pack = st["pack"]
    offs = lv["offs"]
    for ci, sc in enumerate(st["scenes"]):
        sc_p = pack["scenes"][sc]
        s0, s1 = offs[ci], offs[ci + 1]
        v_unit = sc_p["v_sp"] if level == "sp" else sc_p["r_sp"][sc_p["v_sp"]]
        pv = p_m[s0:s1][v_unit]
        wv = w_m[s0:s1][v_unit]
        vp = np.where((pv >= 0) & (wv > 0.0), nb + pv, -1).astype(np.int8)
        vw = np.where(vp >= nb, wv, 0.0).astype(np.float16)
        pt_dict[sc] = (vp, vw)
    torch.save(pt_dict, out_pt)
    print(f"[EXPORT_PT] {out_pt} ({os.path.getsize(out_pt)/1048576.0:.1f} MB)", flush=True)


def run_candidate(st, sup, k_shot, regis_seed, cfg, device):
    nb, nn_ = st["num_base"], st["num_novel"]
    level = cfg["level"]
    no_whiten = cfg.get("no_whiten", False)
    lv = st[level]
    base_mask = torch.from_numpy(lv["base"] >= 0).to(device)
    base_y = torch.from_numpy(lv["base"][lv["base"] >= 0].astype(np.int64)).to(device)
    sup_mask_t = torch.from_numpy(sup[level]["mask"]).to(device)
    u_idx_np = lv["u_idx"].cpu().numpy()
    s_mask = sup[level]["mask"][u_idx_np]
    s_cls = sup[level]["cls"][u_idx_np]
    valid_s = s_mask & (s_cls >= 0)
    pos_r = torch.from_numpy(np.nonzero(valid_s)[0]).long().to(device)
    y_r = torch.from_numpy((nb + s_cls[valid_s]).astype(np.int64)).to(device)

    if no_whiten:
        Z_use, S10_use, base_pools_use, W_base_use, sup_pools_use = _build_unwhitened_level_inputs(
            st, sup, level, k_shot, regis_seed, device
        )
    else:
        Z_use, S10_use, base_pools_use, W_base_use = lv["Z"], lv["S10"], st["base_pools"], st["W_base"]
        sup_pools_use = sup["rg"]["pools_pure"] if level == "rg" else sup["sp"]["pools"]

    mode = cfg["mode"]
    if mode == "proto":
        W_a = torch.cat([W_base_use, torch.stack([F.normalize(p.mean(0), dim=-1) for p in sup_pools_use], 0)], 0)
        p_out, w_out = _decode_probs(F.softmax(12.0 * (Z_use @ W_a.T), dim=1), nb)
    else:
        p_out, w_out, _ = run_clean_open_bridge(
            Z_use, S10_use, lv["u_idx"], lv["unlab"], base_mask, base_y, sup_mask_t, pos_r, y_r,
            base_pools_use, sup_pools_use, W_base_use, nb, nn_,
            open_mode=cfg["open_mode"],
            lam_prox=cfg.get("lam_prox", 1.0),
            lam_unk=cfg.get("lam_unk", 0.5),
            unk_mode="all",
            pos_c1=False,
            use_final_diff=cfg.get("use_final_diff", False),
            n_rounds=cfg.get("n_rounds", 2),
        )
    return p_out, w_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["scpp", "sc200"])
    ap.add_argument("--shots", default="5,1")
    ap.add_argument("--regis-seed", type=int, default=10)
    ap.add_argument("--export-dir", default="")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(f"cuda:{args.gpu}")
    if args.dataset == "scpp":
        st = build_dataset_state(
            "scpp", "/tmp/jh_ssd/data/ScanNetpp", "/tmp/jh_ssd/scpp_cache",
            "/tmp/jh_ssd/scpp_packs/scpp_semgeom_t65.pt", device,
        )
        base_names, nov_names, focus_names = SCPP_BASE, SCPP_NOV, SCPP_FOCUS
    else:
        st = build_dataset_state(
            "sc200", "/tmp/jh_ssd/data/scannet200_gfs", "/tmp/jh_ssd/sc200_cache",
            "/tmp/jh_ssd/sc200_packs/sc200_semgeom_t65.pt", device,
        )
        base_names, nov_names, focus_names = SC200_BASE, SC200_NOV, SC200_FOCUS

    m1_audit = audit_m1_swallow(st, base_names, nov_names, focus_names)
    print(f"\n=== M1 SWALLOWING & PURITY AUDIT ({args.dataset.upper()}) ===", flush=True)
    for cname, rec in m1_audit.items():
        sp_r, rg_r = rec["sp"], rec["rg"]
        print(
            f"  {cname:16s} | GT={sp_r['gt_pts']:7d} | SP->base={sp_r['swallowed_base_pct']:5.1f}% (pur={sp_r['unlab_purity_pct']:4.1f}%) "
            f"| M1->base={rg_r['swallowed_base_pct']:5.1f}% (pur={rg_r['unlab_purity_pct']:4.1f}%) abs={rg_r['top_absorbers'][:2]}",
            flush=True,
        )

    candidates = [
        ("L1_proto_rg",    dict(level="rg", mode="proto")),
        ("L1_proto_sp",    dict(level="sp", mode="proto")),
        ("L1_proto_nowh",  dict(level="rg", mode="proto", no_whiten=True)),
        ("L2_closed_br",   dict(level="rg", mode="bridge", open_mode="none", lam_prox=1.0, lam_unk=0.0, n_rounds=2)),
        ("R0_1pass_eb",    dict(level="rg", mode="bridge", open_mode="eb_tmm", lam_prox=0.0, lam_unk=0.0, n_rounds=0, use_final_diff=True)),
        ("R0_1pass_eq10",  dict(level="rg", mode="bridge", open_mode="energy_q10", lam_prox=0.0, lam_unk=0.0, n_rounds=0, use_final_diff=True)),
        ("R0_1pass_nowh",  dict(level="rg", mode="bridge", open_mode="eb_tmm", lam_prox=0.0, lam_unk=0.0, n_rounds=0, use_final_diff=True, no_whiten=True)),
        ("R1_eb",          dict(level="rg", mode="bridge", open_mode="eb_tmm", lam_prox=1.0, lam_unk=0.5, n_rounds=1)),
        ("R2_lp0",         dict(level="rg", mode="bridge", open_mode="eb_tmm", lam_prox=0.0, lam_unk=0.5, n_rounds=2)),
        ("R2_lu0",         dict(level="rg", mode="bridge", open_mode="eb_tmm", lam_prox=1.0, lam_unk=0.0, n_rounds=2)),
        ("R2_nom1",        dict(level="sp", mode="bridge", open_mode="eb_tmm", lam_prox=1.0, lam_unk=0.5, n_rounds=2)),
        ("R2_nowh",        dict(level="rg", mode="bridge", open_mode="eb_tmm", lam_prox=1.0, lam_unk=0.5, n_rounds=2, no_whiten=True)),
        ("R2_full_33e1bb9",dict(level="rg", mode="bridge", open_mode="eb_tmm", lam_prox=1.0, lam_unk=0.5, n_rounds=2)),
    ]
    trace_tags = {"L1_proto_rg", "L2_closed_br", "R0_1pass_eb", "R0_1pass_eq10", "R2_lu0", "R2_nom1", "R2_nowh", "R2_full_33e1bb9"}
    export_tags = {"R0_1pass_eb", "R0_1pass_eq10", "R2_lu0", "R2_lp0", "R1_eb"}

    shots = [int(x.strip()) for x in args.shots.split(",")]
    summary = dict(dataset=args.dataset, regis_seed=args.regis_seed, m1_audit=m1_audit, shots={})

    for k_shot in shots:
        print(f"\n==================== {args.dataset.upper()} {k_shot}-shot (regis={args.regis_seed}) ====================", flush=True)
        sup = extract_pure_unweighted_pools(st, k_shot, args.regis_seed, device)
        shot_out = {}
        for name, cfg in candidates:
            p_out, w_out = run_candidate(st, sup, k_shot, args.regis_seed, cfg, device)
            ev = evaluate_candidate(st, sup, cfg["level"], p_out, w_out, f"{args.dataset}_{k_shot}s_{name}", device)
            entry = dict(metrics=ev)
            if k_shot == 5 and name in trace_tags:
                entry["per_class"] = analyze_per_class(
                    st, sup, cfg["level"], p_out, w_out, base_names, nov_names, focus_names
                )
            shot_out[name] = entry
            if args.export_dir and k_shot == 5 and name in export_tags:
                out_pt = os.path.join(args.export_dir, f"{args.dataset}_{k_shot}s_r{args.regis_seed}_{name}.pt")
                save_compact_pt(st, sup, cfg["level"], p_out, w_out, out_pt)
        summary["shots"][f"{k_shot}s"] = shot_out

        if k_shot == 5:
            print(f"\n--- PER-CLASS TRACE ({args.dataset.upper()} 5s) ---", flush=True)
            for cname in focus_names[:6]:
                if cname not in nov_names:
                    continue
                row_s = []
                for t in ("L1_proto_rg", "L2_closed_br", "R0_1pass_eb", "R2_nom1", "R2_full_33e1bb9"):
                    pc = shot_out[t]["per_class"][cname]
                    row_s.append(f"{t.split('_')[0]}:R{pc['wRec']}/P{pc['wPrec_all']}/U{pc['gt_to_unk_pct']}%/FPc{pc['clut_fp_ratio']}x")
                print(f"  {cname:14s} | " + " | ".join(row_s), flush=True)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    summary["elapsed_sec"] = round(time.time() - t0, 1)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n[DONE] Saved {args.out_json} in {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
