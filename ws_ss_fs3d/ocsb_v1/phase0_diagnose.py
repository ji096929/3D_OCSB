"""Phase 0 Zero-Training Faithful 3D-OCSB Diagnostic (W_phi = I or loaded W_phi).

Runs exact Eq (1)–(15) on ScanNet-20 U=ALL (~600-686 rooms) + Q (312 official val scans):
  - Sweeps tau in {0.08, 0.10, 0.15, 0.20}
  - Compares P_0 mode: 'proto' (exact Eq 5 unified space) vs 'head' (BalancedCosineHead)
  - Measures:
      1. Per-class |B_c|, #nonzero B (Eq 13), #recovered C (Eq 12)
      2. True-vs-False bridge eta_c(B) AUROC & delta/eta quantiles
      3. Mean support anchor retention alpha_c^0(C)
      4. Precision & Recall separately for: B-only, C-recovered-only, B+C combined, and BgPrec
      5. Option B exact Eq (14)-(15) frozen query mIoU on 312 official val scans (vs direct Eq 5 baseline)
  - Optionally exports Option A voxel pseudo-label bank (.npz) for unified PTv3 fine-tuning.
"""

import os
import sys
import json
import time
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F

_BASE = os.environ.get("WS_BASE_DIR", "/data01/jh")
sys.path.insert(0, os.path.join(_BASE, "code/3D_OCSB_v2"))

from ws_ss_fs3d.core.eval import FullResCumulEvaluator, map_raw_to_novel_labels
from ws_ss_fs3d.bridging.run_bridging_eval import load_raw_labels, train_balanced_head, predict_probs
from ws_ss_fs3d.baselines.mine_u_pseudo_s1 import save_bank
from ws_ss_fs3d.ocsb_v1.ocsb_core import (
    ResidualProjection,
    extract_raw_voxel_feat,
    project_voxels,
    pool_superpoints_eq1,
    compute_support_prototypes_eq2,
    build_support_negative_controls_eq8,
    select_bridges_stratified,
    run_oasb_csr_eq5_to_13,
    build_class_memory_eq14,
    score_query_points_eq15,
    export_option_a_sp_labels,
)


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Fast exact Mann-Whitney U AUROC (labels in {0, 1})."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, scores.size + 1, dtype=np.float64)
    # Handle ties with average rank
    s_sorted = scores[order]
    diff = np.diff(s_sorted)
    if (diff == 0).any():
        i = 0
        n = s_sorted.size
        while i < n:
            j = i + 1
            while j < n and s_sorted[j] == s_sorted[i]:
                j += 1
            if j - i > 1:
                ranks[order[i:j]] = 0.5 * (i + 1 + j)
            i = j
    r_pos = ranks[labels == 1].sum()
    n1, n0 = float(pos.size), float(neg.size)
    return float((r_pos - n1 * (n1 + 1.0) / 2.0) / (n1 * n0))


def load_support_for_ocsb(split_obj: dict, cache_dir: str, novel_ids: list, layer: str):
    """Loads support scenes with voxel features, superpoint ids, sup_lbl, and raw_seg (zero leakage)."""
    by_scene = {}
    for it in split_obj["support"]:
        by_scene.setdefault(it["scene_id"], []).append(it)
    sup_scenes = []
    for sc, items in by_scene.items():
        npz = np.load(os.path.join(cache_dir, "train", f"{sc}.npz"))
        h_vox = extract_raw_voxel_feat(npz, layer)
        inv = npz["inverse_idx"]
        sp_ids_full = npz["sp_ids"]
        n_vox = h_vox.shape[0]
        n_sp = int(npz["sp_sizes"].shape[0])
        first_idx = np.zeros(n_vox, dtype=np.int32)
        first_idx[inv] = np.arange(inv.shape[0], dtype=np.int32)
        v_sp = sp_ids_full[first_idx].astype(np.int64)

        raw_seg, raw_inst = load_raw_labels("scannet20", "train", sc)
        full_gt = map_raw_to_novel_labels(raw_seg, novel_ids)
        sup_lbl = np.full(raw_seg.shape[0], -1, dtype=np.int32)
        sup_lbl[full_gt == 0] = 0
        for it in items:
            cid, iid, n_idx = it["orig_class_id"], it["instance_id"], it["novel_idx"]
            m = ((raw_seg == cid) & (raw_inst == iid)) if iid >= 0 else (raw_seg == cid)
            sup_lbl[m] = n_idx

        sup_scenes.append(dict(
            scene_id=sc,
            h_vox=h_vox,
            v_sp=v_sp,
            n_sp=n_sp,
            v_lbl=sup_lbl[first_idx].astype(np.int64),
            v_raw_seg=raw_seg[first_idx].astype(np.int64),
        ))
    return sup_scenes


def load_u_scene_eq1(args_tuple):
    sc, cache_dir, novel_ids, layer = args_tuple
    npz = np.load(os.path.join(cache_dir, "train", f"{sc}.npz"))
    h_vox = extract_raw_voxel_feat(npz, layer)
    inv = npz["inverse_idx"]
    sp_ids_full = npz["sp_ids"]
    n_vox = h_vox.shape[0]
    n_sp = int(npz["sp_sizes"].shape[0])
    first_idx = np.zeros(n_vox, dtype=np.int32)
    first_idx[inv] = np.arange(inv.shape[0], dtype=np.int32)
    v_sp = sp_ids_full[first_idx].astype(np.int32)

    # Post-hoc audit GT ONLY (never read by OASB/CSR!)
    raw_seg, _ = load_raw_labels("scannet20", "train", sc)
    full_gt = map_raw_to_novel_labels(raw_seg, novel_ids)
    v_gt = full_gt[first_idx].astype(np.int16)

    # Compute exact superpoint majority GT for bridge AUROC audit ONLY
    sp_gt = np.full(n_sp, -1, dtype=np.int16)
    valid_gt = v_gt >= 0
    if valid_gt.any():
        sp_v = v_sp[valid_gt]
        gt_v = v_gt[valid_gt]
        num_cls = len(novel_ids) + 1
        cnts = np.zeros((n_sp, num_cls), dtype=np.int32)
        np.add.at(cnts, (sp_v, gt_v), 1)
        tot = cnts.sum(axis=1)
        has = tot > 0
        sp_gt[has] = cnts[has].argmax(axis=1).astype(np.int16)

    return dict(
        scene_id=sc,
        n_vox=n_vox,
        n_sp=n_sp,
        h_vox=h_vox.astype(np.float16),
        v_sp=v_sp,
        v_gt=v_gt,
        sp_gt=sp_gt,
    )


def pool_all_u_superpoints(u_list: list, proj, device: torch.device):
    """Exact Eq (1): Per-voxel projection + L2-Norm BEFORE superpoint pooling across all U rooms."""
    z_sp_all, valid_all, sp_gt_all = [], [], []
    offsets = [0]
    with torch.no_grad():
        for it in u_list:
            h_t = torch.from_numpy(it["h_vox"].astype(np.float32)).to(device)
            z_v = project_voxels(h_t, proj)
            v_sp_t = torch.from_numpy(it["v_sp"].astype(np.int64)).to(device)
            z_sp, valid, _ = pool_superpoints_eq1(z_v, v_sp_t, it["n_sp"])
            z_sp_all.append(z_sp)
            valid_all.append(valid)
            sp_gt_all.append(it["sp_gt"])
            offsets.append(offsets[-1] + it["n_sp"])
    return (
        torch.cat(z_sp_all, dim=0),
        torch.cat(valid_all, dim=0),
        np.concatenate(sp_gt_all, axis=0),
        offsets,
    )


def preload_val_for_ocsb(val_scenes: list, cache_dir: str, novel_ids: list, layer: str, workers: int = 4):
    def _one(sc):
        npz = np.load(os.path.join(cache_dir, "val", f"{sc}.npz"))
        h_vox = extract_raw_voxel_feat(npz, layer).astype(np.float16)
        inv = npz["inverse_idx"].astype(np.int32)
        raw_seg, _ = load_raw_labels("scannet20", "val", sc)
        gt_full = map_raw_to_novel_labels(raw_seg, novel_ids).astype(np.int16)
        return dict(scene_id=sc, h_vox=h_vox, inv=inv, gt_full=gt_full)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_one, val_scenes))


def eval_option_b_val(val_cache: list, novel_names: list, proj, p_s: torch.Tensor,
                      memory: dict, tau: float, device: torch.device):
    """Exact Eq (15) full-resolution evaluation on preloaded 312 official ScanNet val scans."""
    ev_direct = FullResCumulEvaluator(novel_names)
    ev_ocsb = FullResCumulEvaluator(novel_names)
    with torch.no_grad():
        for it in val_cache:
            z_q = project_voxels(torch.from_numpy(it["h_vox"].astype(np.float32)).to(device), proj)
            lg_direct = (z_q @ p_s.T) / tau
            lg_ocsb = score_query_points_eq15(z_q, p_s, memory, tau=tau)
            pd_vox = lg_direct.argmax(dim=-1).cpu().numpy()
            po_vox = lg_ocsb.argmax(dim=-1).cpu().numpy()
            inv = it["inv"]
            gt_full = it["gt_full"]
            ev_direct.update(pd_vox[inv], gt_full)
            ev_ocsb.update(po_vox[inv], gt_full)
    return ev_direct.summary(), ev_ocsb.summary()


def audit_detailed(u_list: list, offsets: list, sp_gt_all: np.ndarray, res: dict,
                   bridges: dict, p_sp: np.ndarray, w_sp: np.ndarray, num_novel: int):
    """Detailed audit: B-only, C-recovered-only, B+C combined, BgPrec, eta_c(B) AUROC."""
    w_C_np = res["w_C"].detach().cpu().numpy()
    c_rec_val = w_C_np[:, 1:].max(axis=1)
    c_rec_cls = w_C_np[:, 1:].argmax(axis=1) + 1
    is_rec_sp = c_rec_val > 0

    b_mask_sp = np.zeros(sp_gt_all.shape[0], dtype=bool)
    b_cls_sp = np.zeros(sp_gt_all.shape[0], dtype=np.int16)
    b_nz_mask_sp = np.zeros(sp_gt_all.shape[0], dtype=bool)

    per_cls_b = {}
    per_cls_b_nz = {}
    per_cls_c_rec = {}
    all_eta = []
    all_is_false = []

    for c in range(1, num_novel + 1):
        b_idx = bridges[c].detach().cpu().numpy()
        per_cls_b[c] = int(b_idx.size)
        wb = res["w_B"][c].detach().cpu().numpy()
        per_cls_b_nz[c] = int((wb > 0).sum()) if wb.size > 0 else 0
        per_cls_c_rec[c] = int((is_rec_sp & (c_rec_cls == c)).sum())
        if b_idx.size > 0:
            b_mask_sp[b_idx] = True
            b_cls_sp[b_idx] = c
            b_nz_mask_sp[b_idx[wb > 0]] = True
            eta_c = res["eta"][c].detach().cpu().numpy()
            gt_b = sp_gt_all[b_idx]
            valid_b = gt_b >= 0
            if valid_b.any():
                all_eta.append(eta_c[valid_b])
                # Higher eta_c(B) should predict FALSE bridge (gt_b != c)
                all_is_false.append((gt_b[valid_b] != c).astype(np.int32))

    eta_auroc = float("nan")
    if all_eta:
        eta_arr = np.concatenate(all_eta)
        false_arr = np.concatenate(all_is_false)
        eta_auroc = compute_auroc(eta_arr, false_arr)

    # Voxel-level exact metrics across all U scenes
    tot_gt = 0
    tp_all = fp_all = tp_b = fp_b = tp_bnz = fp_bnz = tp_c = fp_c = 0
    bg_ok = bg_tot = tot_vox = 0
    for r_i, it in enumerate(u_list):
        off = offsets[r_i]
        ed = offsets[r_i + 1]
        v_sp = it["v_sp"]
        v_gt = it["v_gt"]
        tot_vox += v_gt.size
        tot_gt += int((v_gt > 0).sum())

        # Combined Option A exported bank
        vp = p_sp[off:ed][v_sp]
        vw = w_sp[off:ed][v_sp]
        m_nv = (vp > 0) & (vw > 0)
        m_bg = (vp == 0) & (vw > 0)
        tp_all += int(((vp == v_gt) & m_nv).sum())
        fp_all += int(((vp != v_gt) & m_nv).sum())
        bg_tot += int(m_bg.sum())
        bg_ok += int(((v_gt == 0) & m_bg).sum())

        # Raw B-only
        vb_m = b_mask_sp[off:ed][v_sp]
        vb_c = b_cls_sp[off:ed][v_sp]
        tp_b += int(((vb_c == v_gt) & vb_m).sum())
        fp_b += int(((vb_c != v_gt) & vb_m).sum())

        # Non-zero Eq 13 B-only
        vbnz_m = b_nz_mask_sp[off:ed][v_sp]
        tp_bnz += int(((vb_c == v_gt) & vbnz_m).sum())
        fp_bnz += int(((vb_c != v_gt) & vbnz_m).sum())

        # Recovered C-only (Eq 12)
        vc_m = is_rec_sp[off:ed][v_sp]
        vc_c = c_rec_cls[off:ed][v_sp]
        tp_c += int(((vc_c == v_gt) & vc_m).sum())
        fp_c += int(((vc_c != v_gt) & vc_m).sum())

    def pr(tp, fp):
        return (round(100.0 * tp / max(tp + fp, 1), 2), round(100.0 * tp / max(tot_gt, 1), 2))

    return dict(
        B_raw_pr=pr(tp_b, fp_b),
        B_nz_pr=pr(tp_bnz, fp_bnz),
        C_rec_pr=pr(tp_c, fp_c),
        All_optA_pr=pr(tp_all, fp_all),
        bg_prec=round(100.0 * bg_ok / max(bg_tot, 1), 2),
        bg_pass_pct=round(100.0 * bg_tot / max(tot_vox, 1), 2),
        nv_pts=int(tp_all + fp_all),
        c_rec_pts=int(tp_c + fp_c),
        eta_false_auroc=round(eta_auroc, 4) if not np.isnan(eta_auroc) else None,
        mean_alpha0=round(float(np.mean(list(res["alpha0_stats"].values()))), 4),
        cls_with_B=sum(1 for v in per_cls_b.values() if v > 0),
        cls_with_B_nz=sum(1 for v in per_cls_b_nz.values() if v > 0),
        cls_with_C_rec=sum(1 for v in per_cls_c_rec.values() if v > 0),
        per_cls_b=per_cls_b,
        per_cls_b_nz=per_cls_b_nz,
        per_cls_c_rec=per_cls_c_rec,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-json", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--layer", default="dec0", choices=["dec0", "dec2", "dec0_dec2"])
    ap.add_argument("--split-id", type=int, default=0)
    ap.add_argument("--wphi-ckpt", default="", help="Optional meta-trained W_phi checkpoint")
    ap.add_argument("--taus", type=float, nargs="+", default=[0.08, 0.10, 0.15, 0.20])
    ap.add_argument("--p0-modes", type=str, nargs="+", default=["proto", "head"])
    ap.add_argument("--tau-b", type=float, default=0.50)
    ap.add_argument("--tau-bg", type=float, default=0.50)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--eval-val", action="store_true", help="Evaluate Option B Eq (15) on 312 official val scans")
    ap.add_argument("--export-bank", default="", help="Optional path to export Option A voxel pseudo-label bank")
    ap.add_argument("--export-tau", type=float, default=0.10)
    ap.add_argument("--export-p0", default="proto")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = json.load(open(args.split_json, "r", encoding="utf-8"))
    novel_ids = cfg["novel_ids"]
    novel_names = cfg["novel_names"]
    val_scenes = cfg["query_val_scenes"]
    num_novel = len(novel_ids)
    num_classes = num_novel + 1
    sp_obj = cfg["splits"][args.split_id]
    u_scenes = sp_obj["unlabeled_all_scans"]

    print(f"[INIT] layer={args.layer} split={args.split_id} |U|={len(u_scenes)} wphi={'YES' if args.wphi_ckpt else 'I'}", flush=True)

    # Load support scenes
    sup_raw = load_support_for_ocsb(sp_obj, args.cache_dir, novel_ids, args.layer)
    D = sup_raw[0]["h_vox"].shape[1]

    proj = None
    if args.wphi_ckpt:
        proj = ResidualProjection(D).to(device)
        proj.load_state_dict(torch.load(args.wphi_ckpt, map_location=device))
        proj.eval()

    # Preload all U scenes once into CPU RAM
    t_load = time.time()
    tasks = [(sc, args.cache_dir, novel_ids, args.layer) for sc in u_scenes]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        u_list = list(ex.map(load_u_scene_eq1, tasks))
    print(f"[LOADED] {len(u_list)} U scenes in {time.time() - t_load:.1f}s", flush=True)

    # Eq (1) frozen superpoints (for frozen P_0) and projected superpoints (for OASB/CSR)
    z_sp_frozen, valid_sp, sp_gt_all, offsets = pool_all_u_superpoints(u_list, None, device)
    if proj is not None:
        z_sp, _, _, _ = pool_all_u_superpoints(u_list, proj, device)
    else:
        z_sp = z_sp_frozen

    # Support tensors (both frozen and projected)
    z_sup_frozen, z_sup_proj, y_sup_t, r_sup_t, vsp_sup_t, nsp_sup = [], [], [], [], [], []
    with torch.no_grad():
        for sc in sup_raw:
            h_t = torch.from_numpy(sc["h_vox"].astype(np.float32)).to(device)
            zf = project_voxels(h_t, None)
            zp = project_voxels(h_t, proj) if proj is not None else zf
            z_sup_frozen.append(zf)
            z_sup_proj.append(zp)
            y_sup_t.append(torch.from_numpy(sc["v_lbl"]).to(device))
            r_sup_t.append(torch.from_numpy(sc["v_raw_seg"]).to(device))
            vsp_sup_t.append(torch.from_numpy(sc["v_sp"]).to(device))
            nsp_sup.append(sc["n_sp"])

    p_s_frozen = compute_support_prototypes_eq2(z_sup_frozen, y_sup_t, num_classes, device)
    p_s = compute_support_prototypes_eq2(z_sup_proj, y_sup_t, num_classes, device) if proj is not None else p_s_frozen

    neg_controls = build_support_negative_controls_eq8(
        z_sup_proj, y_sup_t, r_sup_t, vsp_sup_t, nsp_sup, num_novel, min_neg_vox=5
    )
    neg_counts = {c: int(neg_controls[c].shape[0]) for c in range(1, num_novel + 1)}
    print(f"[NEG_CTRL] |N_c| min={min(neg_counts.values())} max={max(neg_counts.values())}", flush=True)

    # Optional frozen BalancedCosineHead for P_0 comparison
    q_R_head = None
    if "head" in args.p0_modes:
        s_x_np = torch.cat(z_sup_frozen, dim=0).cpu().numpy()
        s_y_np = torch.cat(y_sup_t, dim=0).cpu().numpy()
        m_valid = s_y_np >= 0
        head_s = train_balanced_head(s_x_np[m_valid], s_y_np[m_valid], num_novel, device)
        q_R_head_np = predict_probs(head_s, z_sp_frozen.cpu().numpy(), device)
        q_R_head = torch.from_numpy(q_R_head_np).to(device)

    # Preload val scenes once if --eval-val
    val_cache = None
    if args.eval_val:
        tv = time.time()
        val_cache = preload_val_for_ocsb(val_scenes, args.cache_dir, novel_ids, args.layer, workers=args.workers)
        print(f"[LOADED_VAL] {len(val_cache)} val scenes in {time.time() - tv:.1f}s", flush=True)

    records = []
    with torch.no_grad():
        for p0_mode in args.p0_modes:
            for tau in args.taus:
                if p0_mode == "proto":
                    q_R = F.softmax((z_sp_frozen @ p_s_frozen.T) / tau, dim=-1)
                else:
                    q_R = q_R_head
                c0_hat = q_R.argmax(dim=-1)

                bridges = select_bridges_stratified(c0_hat, q_R, valid_sp, num_novel, tau_b=args.tau_b, max_bridges=2048)
                res = run_oasb_csr_eq5_to_13(
                    z_sp, valid_sp, p_s, q_R, c0_hat, bridges, neg_controls,
                    tau=tau, kappa=args.kappa, chunk_size=4096, differentiable=False,
                )
                p_sp, w_sp = export_option_a_sp_labels(
                    res, c0_hat, q_R, valid_sp, bridges, num_novel, tau_bg=args.tau_bg
                )
                aud = audit_detailed(u_list, offsets, sp_gt_all, res, bridges, p_sp, w_sp, num_novel)

                val_res = None
                if args.eval_val:
                    mem = build_class_memory_eq14(z_sp, bridges, res["w_B"], res["w_C"], num_novel, top_m=64)
                    ev_dir, ev_oc = eval_option_b_val(
                        val_cache, novel_names, proj, p_s, mem, tau, device
                    )
                    val_res = dict(direct_mIoU=round(ev_dir["mIoU"], 2), ocsb_eq15_mIoU=round(ev_oc["mIoU"], 2))

                rec = dict(
                    p0_mode=p0_mode, tau=tau, tau_b=args.tau_b, tau_bg=args.tau_bg,
                    audit=aud, val_option_b=val_res,
                )
                records.append(rec)
                v_str = f" | Eq5={val_res['direct_mIoU']}% Eq15={val_res['ocsb_eq15_mIoU']}%" if val_res else ""
                print(
                    f"[P0={p0_mode:5s} tau={tau:.2f}] B_raw={aud['B_raw_pr']} B_nz={aud['B_nz_pr']} "
                    f"C_rec={aud['C_rec_pr']} All={aud['All_optA_pr']} Bg={aud['bg_prec']}%({aud['bg_pass_pct']}%) "
                    f"AUROC={aud['eta_false_auroc']} a0={aud['mean_alpha0']} cls(B/Bnz/C)={aud['cls_with_B']}/{aud['cls_with_B_nz']}/{aud['cls_with_C_rec']}{v_str}",
                    flush=True,
                )

                if args.export_bank and p0_mode == args.export_p0 and abs(tau - args.export_tau) < 1e-6:
                    preds_vox = {}
                    for r_i, it in enumerate(u_list):
                        off, ed = offsets[r_i], offsets[r_i + 1]
                        v_sp = it["v_sp"]
                        preds_vox[it["scene_id"]] = (p_sp[off:ed][v_sp], w_sp[off:ed][v_sp])
                    save_bank(args.export_bank, preds_vox)
                    print(f"[EXPORTED_BANK] {args.export_bank}", flush=True)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), neg_counts=neg_counts, records=records, elapsed_s=round(time.time() - t0, 1)), f, indent=2)
    print(f"[DONE] Saved {args.out_json} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
