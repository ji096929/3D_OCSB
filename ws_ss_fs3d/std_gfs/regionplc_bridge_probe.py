"""Step-2 offline hard-gate probe: integrating RegionPLC into Cross-Scene Selective Bridging (SC200 1s & SCPP 1s).

Evaluates strictly against Pure3D_vsup, VLM_raw_K, and GFSVL_PS_AI on exact full-res training GT:
  - Feature spaces (graph + prototypes):
      * F_3d  : locked 192d Base-whitened dec0+dec2
      * F_vlm : mean-centered + Base-whitened 512d RegionPLC (never multiplying T_clip by A_vlm!)
      * F_mm  : 1:1 L2-normalized concat [F_3d, F_vlm] (704d)
  - Integration modes:
      * V1 : continuous all-K CLIP text-vision prior fused in every closed-set scoring step:
             lg = 12.0 * (Z @ W.T) + gamma * (12.0 * lg_clip), gamma in {0.5, 1.0}
      * V2 : init-only all-K CLIP prior at Round 0 (V2_clip: pure lg_clip; V2_fuse: W_ref + lg_clip),
             followed by 2 rounds of pure visual prototype + vsup graph refinement
  - Rejection shift_c in {0.5, 1.0, 1.5}
  - Optional export of winning candidate .pt pseudo-label file for Step-3 Stage-2 verification.
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from ws_ss_fs3d.core.paths import setup_sys_path

setup_sys_path()

from ws_ss_fs3d.core.graph_utils import compute_dbase_within_metric  # noqa: E402
from ws_ss_fs3d.std_gfs.bridge_state import (  # noqa: E402
    build_dataset_state,
    decode_single_clean,
    evaluate_candidate,
    extract_pure_unweighted_pools,
)
from ws_ss_fs3d.std_gfs.mpos_support import extract_exact_mpos_support_pools  # noqa: E402
from ws_ss_fs3d.std_gfs.unified_bridge_clean import (  # noqa: E402
    _deterministic_prototype_update,
    _pack_labeled_tensors,
    build_virtual_support_graph,
    virtual_support_open_diffuse,
)


@torch.no_grad()
def build_open_probs_from_logits(
    lg: torch.Tensor,
    unlab_t: torch.Tensor,
    sup_mask_t: torch.Tensor,
    shift_c: float = 0.5,
) -> torch.Tensor:
    """Exact same analytical left-tail open-set rejection Phi(-(z + shift_c)) given arbitrary all-K logits lg."""
    K = lg.shape[1]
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


def run_vlm_bridge(
    Z: torch.Tensor,
    S_aug,
    u_idx: torch.Tensor,
    unlab_t: torch.Tensor,
    base_mask: torch.Tensor,
    base_y: torch.Tensor,
    sup_mask_t: torch.Tensor,
    base_pools: list,
    sup_pools: list,
    W_base: torch.Tensor,
    pos_vs: torch.Tensor,
    y_vs: torch.Tensor,
    n_u_orig: int,
    nb: int,
    nn_: int,
    *,
    lg_clip: torch.Tensor = None,
    mode: str = "pure3d",
    gamma: float = 1.0,
    shift_c: float = 0.5,
    std_k: float = 1.0,
    br_m0: float = 8.0,
    lam_prox: float = 1.2,
    lam_unk: float = 0.35,
    scale: float = 12.0,
    n_rounds: int = 2,
):
    """Unified 2-round vsup open-set cross-scene bridge supporting Pure3D, V1 (continuous CLIP), and V2 (init-only)."""
    dev = Z.device
    W_nov_sup = torch.stack([F.normalize(p.mean(0), dim=-1) for p in sup_pools], dim=0)
    W_ref = torch.cat([W_base, W_nov_sup], dim=0).detach()
    Z_lab, y_lab, cls_counts = _pack_labeled_tensors(base_pools, sup_pools, dev)
    u_cand = unlab_t & (~sup_mask_t)
    Z_u = Z[u_cand]

    def _diffuse(P_in: torch.Tensor) -> torch.Tensor:
        return virtual_support_open_diffuse(S_aug, P_in, u_idx, pos_vs, y_vs, n_u_orig, alpha=0.80, iters=20)

    def _score_open(W_cur: torch.Tensor, round_idx: int) -> torch.Tensor:
        lg_vis = scale * (Z @ W_cur.T)
        if mode == "pure3d" or lg_clip is None:
            lg = lg_vis
        elif mode == "V1":
            lg = lg_vis + float(gamma) * (scale * lg_clip)
        elif mode == "V2_clip":
            lg = (float(gamma) * scale * lg_clip) if round_idx == 0 else lg_vis
        elif mode == "V2_fuse":
            lg = (lg_vis + float(gamma) * (scale * lg_clip)) if round_idx == 0 else lg_vis
        else:
            raise ValueError(f"Unknown mode: {mode}")
        return build_open_probs_from_logits(lg, unlab_t, sup_mask_t, shift_c=shift_c)

    W_cur = W_ref.clone()
    for r in range(n_rounds):
        P_op = _score_open(W_cur, r)
        Q = _diffuse(P_op)
        W_cur = _deterministic_prototype_update(
            Z, Z_u, u_cand, Q, base_mask, base_y, Z_lab, y_lab, cls_counts, W_ref, W_cur, nb, nn_,
            open_mode="phi", std_k=std_k, br_m0=br_m0, lam_prox=lam_prox, lam_unk=lam_unk, scale=scale,
        )

    P_fin = _score_open(W_cur, n_rounds)
    p_out, w_out = decode_single_clean(P_fin, nb, nn_)
    return p_out, w_out, W_cur


def eval_hard_gate_metrics(st: dict, sup: dict, p_pred: np.ndarray, w_pred: np.ndarray, tag: str, device: torch.device) -> dict:
    """Computes full Step-2 hard-gate metrics (PLmIoU excl -1, P_all, P_in, Rec, FP_bg(M), act%, dead, PrHM)."""
    lv = st["rg"]
    slv = sup["rg"]
    nb, nn_ = st["num_base"], st["num_novel"]
    C = nb + nn_
    gt_mat = lv["gt"]
    unlab_np = (lv["base"] < 0) & (~slv["mask"])
    p_clean = np.where(unlab_np, p_pred, -1).astype(np.int32)
    w_clean = np.where(unlab_np & (p_clean >= 0), w_pred, 0.0).astype(np.float32)
    act = unlab_np & (p_clean >= 0) & (w_clean > 0.0)

    nov_gt_tot = gt_mat[unlab_np, nb:C].sum(axis=0).astype(np.float64)
    tp = np.zeros(nn_, dtype=np.float64)
    fp_in = np.zeros(nn_, dtype=np.float64)
    fp_bg = np.zeros(nn_, dtype=np.float64)

    for c in range(nn_):
        mc = act & (p_clean == c)
        if mc.any():
            sub = gt_mat[mc].astype(np.float64)
            tp_c = sub[:, nb + c].sum()
            in_c = sub[:, :C].sum()
            bg_c = sub[:, C].sum()
            tp[c] = tp_c
            fp_in[c] = in_c - tp_c
            fp_bg[c] = bg_c

    iou_excl = np.where((nov_gt_tot + fp_in) > 0, tp / np.maximum(nov_gt_tot + fp_in, 1.0), 0.0) * 100.0
    iou_all = np.where((nov_gt_tot + fp_in + fp_bg) > 0, tp / np.maximum(nov_gt_tot + fp_in + fp_bg, 1.0), 0.0) * 100.0
    rec_c = np.where(nov_gt_tot > 0, tp / np.maximum(nov_gt_tot, 1.0), 0.0) * 100.0

    tp_s, fpi_s, fpb_s = float(tp.sum()), float(fp_in.sum()), float(fp_bg.sum())
    unlab_pts = float(gt_mat[unlab_np].sum())
    pred_pts = float(gt_mat[act].sum()) if act.any() else 0.0

    # Auxiliary 80/20 linear probe PrHM (on existing 3D space as fixed reference evaluator)
    ev_aux = evaluate_candidate(st, sup, "rg", p_clean, w_clean, tag, device)

    res = dict(
        tag=tag,
        pl_miou=round(float(iou_excl.mean()), 2),
        pl_miou_all=round(float(iou_all.mean()), 2),
        p_all=round(100.0 * tp_s / max(tp_s + fpi_s + fpb_s, 1.0), 2),
        p_in=round(100.0 * tp_s / max(tp_s + fpi_s, 1.0), 2),
        rec=round(float(rec_c.mean()), 2),
        fp_bg_m=round(fpb_s / 1e6, 2),
        act_pct=round(100.0 * pred_pts / max(unlab_pts, 1.0), 2),
        dead=int((tp <= 0).sum()),
        pr_hm=ev_aux["pr_hm"],
        pr_dead=ev_aux["pr_dead"],
        w_pin=ev_aux["w_pin"],
    )
    print(
        f"  [GATE {tag:30s}] PLmIoU={res['pl_miou']:5.2f} (all={res['pl_miou_all']:5.2f}) | "
        f"P_all={res['p_all']:5.2f} P_in={res['p_in']:5.2f} Rec={res['rec']:5.2f} | "
        f"FP_bg={res['fp_bg_m']:5.2f}M act={res['act_pct']:5.1f}% dead={res['dead']:2d} | PrHM={res['pr_hm']:5.2f}",
        flush=True,
    )
    return res, p_clean, w_clean


def build_feature_spaces(st: dict, vlm_pack: dict, mpos_3d: dict, device: torch.device):
    """Builds F_3d (192d), F_vlm (mean-centered + Base-whitened 512d), and F_mm (704d 1:1 concat) + vsup graphs."""
    nb, nn_ = st["num_base"], st["num_novel"]
    rg = st["rg"]
    base_mask = torch.from_numpy(rg["base"] >= 0).to(device)
    base_y = torch.from_numpy(rg["base"][rg["base"] >= 0].astype(np.int64)).to(device)

    # --- 1. F_3d (locked 192d whitened) ---
    Z_3d = rg["Z"]
    sup_3d = mpos_3d["sp_crop_pools"]
    rm_3d = mpos_3d["sp_crop_rooms"]
    S_3d, pos_3d, y_3d, nu_3d = build_virtual_support_graph(Z_3d, rg, sup_3d, rm_3d, nb, k=10, gamma=3.0)
    space_3d = dict(
        Z=Z_3d, base_pools=st["base_pools"], W_base=st["W_base"],
        sup_pools=sup_3d, S_aug=S_3d, pos_vs=pos_3d, y_vs=y_3d, n_u_orig=nu_3d,
    )

    # --- 2. F_vlm (mean-centered + Base within-class whitened 512d) ---
    v_r_norm = F.normalize(vlm_pack["v_r_raw"].float().to(device), dim=-1)
    mu_vis = v_r_norm.mean(dim=0, keepdim=True)
    v_centered = v_r_norm - mu_vis
    A_vlm = compute_dbase_within_metric(v_centered[base_mask], base_y, nb)
    Z_vlm = F.normalize(v_centered @ A_vlm, dim=-1)
    base_pools_vlm = [Z_vlm[base_mask][base_y == b] for b in range(nb)]
    W_base_vlm = torch.stack([F.normalize(p.mean(0), dim=-1) for p in base_pools_vlm], dim=0)

    sup_vlm = [
        F.normalize((F.normalize(p.float().to(device), dim=-1) - mu_vis) @ A_vlm, dim=-1)
        for p in vlm_pack["sup_crop_pools"]
    ]
    rm_vlm = vlm_pack["sup_crop_rooms"]
    S_vlm, pos_vlm, y_vlm, nu_vlm = build_virtual_support_graph(Z_vlm, rg, sup_vlm, rm_vlm, nb, k=10, gamma=3.0)
    with torch.no_grad():
        raw_cone = float((v_r_norm @ F.normalize(mu_vis, dim=-1).T).mean().item())
        svals = torch.linalg.svdvals(A_vlm)
        print(
            f"[SPACE F_vlm] raw_mean_cone={raw_cone:.4f} A_vlm_cond={(svals[0]/svals[-1].clamp_min(1e-6)).item():.2f} "
            f"base_intra={(Z_vlm[base_mask] * W_base_vlm[base_y]).sum(-1).mean().item():.4f}",
            flush=True,
        )
    space_vlm = dict(
        Z=Z_vlm, base_pools=base_pools_vlm, W_base=W_base_vlm,
        sup_pools=sup_vlm, S_aug=S_vlm, pos_vs=pos_vlm, y_vs=y_vlm, n_u_orig=nu_vlm,
    )

    # --- 3. F_mm (1:1 normalized concat of F_3d 192d + F_vlm 512d -> 704d) ---
    Z_mm = F.normalize(torch.cat([F.normalize(Z_3d, dim=-1), F.normalize(Z_vlm, dim=-1)], dim=-1), dim=-1)
    base_pools_mm = [Z_mm[base_mask][base_y == b] for b in range(nb)]
    W_base_mm = torch.stack([F.normalize(p.mean(0), dim=-1) for p in base_pools_mm], dim=0)

    # Align support cropped SPs: if exact count matches per class (usual case), concat 1-to-1; else pair with class mean
    sup_mm, rm_mm = [], []
    n_exact = 0
    for ci in range(nn_):
        p3, pv = sup_3d[ci], sup_vlm[ci]
        if p3.shape[0] == pv.shape[0]:
            n_exact += 1
            pm = F.normalize(torch.cat([F.normalize(p3, dim=-1), F.normalize(pv, dim=-1)], dim=-1), dim=-1)
            rm_c = rm_3d[ci]
        else:
            # Pair every VLM crop SP with 3D class mean + every 3D crop SP with VLM class mean
            m3 = F.normalize(p3.mean(0, keepdim=True), dim=-1).expand(pv.shape[0], -1)
            mv = F.normalize(pv.mean(0, keepdim=True), dim=-1).expand(p3.shape[0], -1)
            pm = torch.cat([
                F.normalize(torch.cat([m3, F.normalize(pv, dim=-1)], dim=-1), dim=-1),
                F.normalize(torch.cat([F.normalize(p3, dim=-1), mv], dim=-1), dim=-1),
            ], dim=0)
            rm_c = np.concatenate([rm_vlm[ci], rm_3d[ci]], axis=0)
        sup_mm.append(pm)
        rm_mm.append(rm_c)
    print(f"[SPACE F_mm] 704d built (exact 1:1 crop_sp align={n_exact}/{nn_})", flush=True)
    S_mm, pos_mm, y_mm, nu_mm = build_virtual_support_graph(Z_mm, rg, sup_mm, rm_mm, nb, k=10, gamma=3.0)
    space_mm = dict(
        Z=Z_mm, base_pools=base_pools_mm, W_base=W_base_mm,
        sup_pools=sup_mm, S_aug=S_mm, pos_vs=pos_mm, y_vs=y_mm, n_u_orig=nu_mm,
    )
    return dict(F_3d=space_3d, F_vlm=space_vlm, F_mm=space_mm)


def export_region_pl_pt(st: dict, p_clean: np.ndarray, w_clean: np.ndarray, out_pt: str):
    """Exports M1-region pseudo-labels to compact voxel-level .pt {scene: (int8 vp, float16 vw)}."""
    nb = st["num_base"]
    pack = st["pack"]
    offs = st["rg"]["offs"]
    pt_dict = {}
    for ci, sc in enumerate(st["scenes"]):
        sc_p = pack["scenes"][sc]
        s0, s1 = offs[ci], offs[ci + 1]
        v_unit = sc_p["r_sp"][sc_p["v_sp"]]
        pv = p_clean[s0:s1][v_unit]
        wv = w_clean[s0:s1][v_unit]
        vp = np.where((pv >= 0) & (wv > 0.0), nb + pv, -1).astype(np.int8)
        vw = np.where(vp >= nb, wv, 0.0).astype(np.float16)
        pt_dict[sc] = (vp, vw)
    os.makedirs(os.path.dirname(out_pt), exist_ok=True)
    torch.save(pt_dict, out_pt)
    print(f"[EXPORT_VLM_BRIDGE_PT] Saved {out_pt} ({os.path.getsize(out_pt)/1048576.0:.1f} MB)", flush=True)


def run_dataset_probe(args, ds: str, device: torch.device) -> dict:
    if ds == "sc200":
        dr = "/data/jinhan/data/scannet200_gfs"
        cd = "/data/jinhan/sc200_cache"
        pp = "/data/jinhan/sc200_packs/sc200_semgeom_t65.pt"
        ck = "/data/jinhan/weights/scannet200_ptv3_bk/model_best.pth"
    else:
        dr = "/data/jinhan/data/ScanNetpp"
        cd = "/data/jinhan/exp/20261213_gfs_std_scpp/cache"
        pp = "/data/jinhan/exp/20261213_gfs_std_scpp/packs/scpp_semgeom_t65.pt"
        ck = "/data/jinhan/weights/scannetpp_ptv3_bk/model_best.pth"

    vlm_pack_path = os.path.join(args.vlm_dir, f"regionplc_{ds}_1s_r{args.regis_seed}.pt")
    assert os.path.isfile(vlm_pack_path), f"Missing Step-1 pack: {vlm_pack_path}"
    vlm_pack = torch.load(vlm_pack_path, map_location="cpu", weights_only=False)

    st = build_dataset_state(ds, dr, cd, pp, device)
    assert st["scenes"] == vlm_pack["scenes"], "Scene order mismatch between M1 pack and RegionPLC pack!"
    nb, nn_ = st["num_base"], st["num_novel"]
    rg = st["rg"]
    base_mask = torch.from_numpy(rg["base"] >= 0).to(device)
    base_y = torch.from_numpy(rg["base"][rg["base"] >= 0].astype(np.int64)).to(device)
    sup = extract_pure_unweighted_pools(st, 1, args.regis_seed, device)
    sup_mask_t = torch.from_numpy(sup["rg"]["mask"]).to(device)
    mpos_3d = extract_exact_mpos_support_pools(st, ck, 1, args.regis_seed, device, whiten=True)

    lg_clip = vlm_pack["lg_clip"].float().to(device)  # (N_r, K) native CLIP cosine similarity
    spaces = build_feature_spaces(st, vlm_pack, mpos_3d, device)

    print(f"\n==================== STEP-2 HARD GATE: {ds.upper()} 1-shot (r{args.regis_seed}) ====================", flush=True)
    rows = {}
    # Reference point-level official benchmarks from Step 1
    rows["REF_pt_VLM_raw_K"] = vlm_pack["point_bench"]["VLM_raw_K"]
    rows["REF_pt_GFSVL_PS_AI"] = vlm_pack["point_bench"]["GFSVL_PS_AI"]
    print(f"  [REF_PT VLM_raw_K             ] {rows['REF_pt_VLM_raw_K']}", flush=True)
    print(f"  [REF_PT GFSVL_PS_AI           ] {rows['REF_pt_GFSVL_PS_AI']}", flush=True)

    # Also evaluate region-level VLM_raw_K (direct argmax on lg_clip) for apples-to-apples region granularity reference
    r_raw = lg_clip.argmax(dim=1).cpu().numpy()
    p_rraw = np.where(r_raw >= nb, r_raw - nb, -1).astype(np.int32)
    w_rraw = np.where(p_rraw >= 0, 1.0, 0.0).astype(np.float32)
    rows["REF_rg_VLM_raw_K"], _, _ = eval_hard_gate_metrics(st, sup, p_rraw, w_rraw, "REF_rg_VLM_raw_K", device)

    # Pure3D_vsup baseline (locked main)
    sp3 = spaces["F_3d"]
    p_p3d, w_p3d, _ = run_vlm_bridge(
        sp3["Z"], sp3["S_aug"], rg["u_idx"], rg["unlab"], base_mask, base_y, sup_mask_t,
        sp3["base_pools"], sp3["sup_pools"], sp3["W_base"], sp3["pos_vs"], sp3["y_vs"], sp3["n_u_orig"],
        nb, nn_, lg_clip=None, mode="pure3d", shift_c=0.5,
    )
    rows["Pure3D_vsup_c0.5"], _, _ = eval_hard_gate_metrics(st, sup, p_p3d, w_p3d, "Pure3D_vsup_c0.5", device)

    # Pure visual bridging on F_vlm and F_mm (no CLIP text prior, diagnostic)
    for sp_name in ("F_vlm", "F_mm"):
        sp = spaces[sp_name]
        p_o, w_o, _ = run_vlm_bridge(
            sp["Z"], sp["S_aug"], rg["u_idx"], rg["unlab"], base_mask, base_y, sup_mask_t,
            sp["base_pools"], sp["sup_pools"], sp["W_base"], sp["pos_vs"], sp["y_vs"], sp["n_u_orig"],
            nb, nn_, lg_clip=None, mode="pure3d", shift_c=0.5,
        )
        rows[f"{sp_name}_visOnly_c0.5"], _, _ = eval_hard_gate_metrics(st, sup, p_o, w_o, f"{sp_name}_visOnly_c0.5", device)

    # Main Step-2 grid: 3 spaces (F_3d, F_vlm, F_mm) x {V1(g=0.5), V1(g=1.0), V2_clip(g=1.0), V2_fuse(g=1.0)} x shift_c in {0.5, 1.0, 1.5}
    # Plus check V1(g=2.0) on F_mm if lg_clip dynamic range is tighter than visual cosine
    configs = []
    for sp_name in ("F_3d", "F_vlm", "F_mm"):
        for mode, gamma in [("V1", 0.5), ("V1", 1.0), ("V2_clip", 1.0), ("V2_fuse", 1.0)]:
            for sc in (0.5, 1.0, 1.5):
                configs.append((sp_name, mode, gamma, sc))
    for sc in (0.5, 1.0, 1.5):
        configs.append(("F_mm", "V1", 2.0, sc))
        configs.append(("F_vlm", "V1", 2.0, sc))

    export_target = args.export_tag.strip()
    for sp_name, mode, gamma, sc in configs:
        tag = f"{sp_name}_{mode}_g{gamma:g}_c{sc:g}"
        if export_target and tag != export_target:
            continue
        sp = spaces[sp_name]
        p_o, w_o, _ = run_vlm_bridge(
            sp["Z"], sp["S_aug"], rg["u_idx"], rg["unlab"], base_mask, base_y, sup_mask_t,
            sp["base_pools"], sp["sup_pools"], sp["W_base"], sp["pos_vs"], sp["y_vs"], sp["n_u_orig"],
            nb, nn_, lg_clip=lg_clip, mode=mode, gamma=gamma, shift_c=sc,
        )
        rows[tag], p_cl, w_cl = eval_hard_gate_metrics(st, sup, p_o, w_o, tag, device)
        if export_target and tag == export_target and args.export_pt:
            export_region_pl_pt(st, p_cl, w_cl, args.export_pt)

    del st, vlm_pack, spaces, lg_clip
    torch.cuda.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="sc200,scpp")
    ap.add_argument("--regis-seed", type=int, default=10)
    ap.add_argument("--vlm-dir", default="/data/jinhan/vlm_cache")
    ap.add_argument("--export-tag", default="", help="If set, run ONLY this config tag and export .pt to --export-pt")
    ap.add_argument("--export-pt", default="")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(f"cuda:{args.gpu}")
    out = {}
    for ds in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        out[ds] = run_dataset_probe(args, ds, device)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(dict(regis_seed=args.regis_seed, total_sec=round(time.time() - t0, 1), results=out), f, indent=2)
    print(f"\n[SAVED] {args.out_json} (total={time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
