"""Zero-training 4-regime offline benchmark: Legacy (33e1bb9) vs P1 (exact m_pos inst) vs P2 (exact m_pos sp_crop).

Evaluates ScanNet++ (5s & 1s) or ScanNet200 (5s & 1s) using the exact Stage-2-isomorphic proxy,
plus:
  - Rule-7 Counterexample-1 check: max cosine similarity of each novel prototype to Base prototypes W_base
    (before vs after exact m_pos extraction, especially on shoe / keyboard / whiteboard / doorframe / mouse);
  - Exact 1-shot & 5-shot activation %, all-point precision %, clutter %, top-3 predicted classes,
    and per-class offline metrics for key tiny & fine-grained classes.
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

from ws_ss_fs3d.std_gfs.mpos_support import extract_exact_mpos_support_pools  # noqa: E402
from ws_ss_fs3d.std_gfs.scannet200_probe import BASE_NAMES as SC200_BASE, NOVEL_NAMES as SC200_NOV  # noqa: E402
from ws_ss_fs3d.std_gfs.scannetpp_probe import BASE_NAMES as SCPP_BASE, NOVEL_NAMES as SCPP_NOV  # noqa: E402
from ws_ss_fs3d.std_gfs.unified_bridge_clean import run_clean_open_bridge  # noqa: E402
from ws_ss_fs3d.std_gfs.unified_bridge_probe import build_dataset_state, evaluate_candidate  # noqa: E402
from ws_ss_fs3d.std_gfs.unified_bridge_sweep import extract_pure_unweighted_pools  # noqa: E402


def _proto_base_sim_audit(pools_leg, pools_p1, pools_p2, W_base, base_names, nov_names):
    """Rule-7 Counterexample-1 check: does exact m_pos break novel prototypes free from Base floor/table/wall?"""
    rows = []
    for ci, nm in enumerate(nov_names):
        w_l = F.normalize(pools_leg[ci].mean(0), dim=-1)
        w_1 = F.normalize(pools_p1[ci].mean(0), dim=-1)
        w_2 = F.normalize(pools_p2[ci].mean(0), dim=-1)
        sl = (w_l @ W_base.T)
        s1 = (w_1 @ W_base.T)
        s2 = (w_2 @ W_base.T)
        bl = int(sl.argmax().item())
        b1 = int(s1.argmax().item())
        b2 = int(s2.argmax().item())
        rows.append(dict(
            cls=nm,
            leg_max_b=round(float(sl[bl].item()), 3), leg_b=base_names[bl],
            p1_max_b=round(float(s1[b1].item()), 3), p1_b=base_names[b1],
            p2_max_b=round(float(s2[b2].item()), 3), p2_b=base_names[b2],
            cos_leg_p2=round(float((w_l * w_2).sum().item()), 3),
        ))
    rows.sort(key=lambda r: r["cos_leg_p2"])
    return rows


def _extra_pt_stats(st: dict, sup: dict, p_out: np.ndarray, w_out: np.ndarray, nov_names: list):
    nb, nn_ = st["num_base"], st["num_novel"]
    C = nb + nn_
    rg = st["rg"]
    eval_m = rg["unlab"].cpu().numpy().astype(bool) & (~sup["rg"]["mask"].astype(bool))
    gt_e = rg["gt"][eval_m]
    tot_e = gt_e.sum(axis=1).astype(np.float64)
    idx_e = np.arange(gt_e.shape[0])
    pr_e = np.where(p_out[eval_m] >= 0, nb + p_out[eval_m], -1)
    act_e = (pr_e >= nb) & (pr_e < C) & (w_out[eval_m] > 0)
    act_pts = float(tot_e[act_e].sum())
    tp_pts = float(gt_e[idx_e[act_e], pr_e[act_e]].sum()) if act_e.any() else 0.0
    clu_pts = float(gt_e[act_e, C].sum()) if act_e.any() else 0.0
    cls_list = []
    for ci in range(nn_):
        c = nb + ci
        mc = act_e & (pr_e == c)
        if mc.any():
            cp = float(tot_e[mc].sum())
            ctp = float(gt_e[mc, c].sum())
            cls_list.append((nov_names[ci], round(cp / 1e6, 2), round(100.0 * ctp / max(cp, 1.0), 1)))
    cls_list.sort(key=lambda x: -x[1])
    return dict(
        act_pt_pct=round(100.0 * act_pts / max(float(tot_e.sum()), 1.0), 2),
        prec_all_pt_pct=round(100.0 * tp_pts / max(act_pts, 1.0), 2),
        clu_pt_pct=round(100.0 * clu_pts / max(act_pts, 1.0), 2),
        tp_kpts=round(tp_pts / 1e3, 1),
        top3_pred=cls_list[:3],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["scpp", "sc200"])
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--pack-path", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--regis-seed", type=int, default=10)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    st = build_dataset_state(args.dataset, args.data_root, args.cache_dir, args.pack_path, device)
    base_names = SCPP_BASE if args.dataset == "scpp" else SC200_BASE
    nov_names = SCPP_NOV if args.dataset == "scpp" else SC200_NOV

    nb, nn_ = st["num_base"], st["num_novel"]
    rg = st["rg"]
    base_mask = torch.from_numpy(rg["base"] >= 0).to(device)
    base_y = torch.from_numpy(rg["base"][rg["base"] >= 0].astype(np.int64)).to(device)
    u_idx_np = rg["u_idx"].cpu().numpy()

    out = dict(dataset=args.dataset, regis_seed=args.regis_seed, shots={})
    for k_shot in (5, 1):
        print(f"\n================ MPOS BENCHMARK {args.dataset.upper()} {k_shot}-shot (r{args.regis_seed}) ================", flush=True)
        sup = extract_pure_unweighted_pools(st, k_shot, args.regis_seed, device)
        sup_mask_t = torch.from_numpy(sup["rg"]["mask"]).to(device)
        s_m = sup["rg"]["mask"][u_idx_np]
        s_c = sup["rg"]["cls"][u_idx_np]
        vs = s_m & (s_c >= 0)
        pos_r = torch.from_numpy(np.nonzero(vs)[0]).long().to(device)
        y_r = torch.from_numpy((nb + s_c[vs]).astype(np.int64)).to(device)

        mpos = extract_exact_mpos_support_pools(st, args.ckpt, k_shot, args.regis_seed, device)
        pools_leg = sup["rg"]["pools_pure"]
        pools_p1 = mpos["inst_pools"]
        pools_p2 = mpos["sp_crop_pools"]

        base_sim = _proto_base_sim_audit(pools_leg, pools_p1, pools_p2, st["W_base"], base_names, nov_names)
        print("  Most-changed prototypes (lowest cos(legacy, exact_mpos_sp_crop)):", flush=True)
        for r in base_sim[:6]:
            print(
                f"    {r['cls']:18s}: cos(leg,p2)={r['cos_leg_p2']:.3f} | "
                f"maxBase leg={r['leg_max_b']:.3f}({r['leg_b']}) -> p1={r['p1_max_b']:.3f}({r['p1_b']}) / p2={r['p2_max_b']:.3f}({r['p2_b']})",
                flush=True,
            )

        res_k = dict(most_changed_protos=base_sim[:10], variants={})
        for vtag, sp_pools in [
            ("Legacy_33e1bb9", pools_leg),
            ("P1_mpos_inst", pools_p1),
            ("P2_mpos_sp_crop", pools_p2),
        ]:
            p_out, w_out, _ = run_clean_open_bridge(
                rg["Z"], rg["S10"], rg["u_idx"], rg["unlab"], base_mask, base_y, sup_mask_t, pos_r, y_r,
                st["base_pools"], sp_pools, st["W_base"], nb, nn_,
                open_mode="eb_tmm", lam_prox=1.2, lam_unk=0.35, n_rounds=2, use_final_diff=False,
            )
            ev = evaluate_candidate(st, sup, "rg", p_out, w_out, f"{args.dataset}_{k_shot}s_{vtag}", device)
            pt_st = _extra_pt_stats(st, sup, p_out, w_out, nov_names)
            res_k["variants"][vtag] = dict(proxy=ev, pt_stats=pt_st)
            print(
                f"  [{vtag:16s}] pr_hm={ev['pr_hm']:5.2f} (B={ev['pr_b']:5.2f}/N={ev['pr_n']:5.2f} dead={ev['pr_dead']:2d}) | "
                f"w_pin={ev['w_pin']:5.1f}% w_rec={ev['w_rec_mac']:5.2f}% w_pois={ev['w_pois_mac']:5.2f}% fld={ev['n_flooded']:2d} | "
                f"act={pt_st['act_pt_pct']:5.1f}% prec_all={pt_st['prec_all_pt_pct']:5.1f}% clu={pt_st['clu_pt_pct']:5.1f}% top3={pt_st['top3_pred']}",
                flush=True,
            )
        out["shots"][f"{k_shot}s"] = res_k

    out["elapsed_sec"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[SAVED] {args.out_json} ({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
