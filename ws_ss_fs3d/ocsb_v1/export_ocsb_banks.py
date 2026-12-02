"""Fast Single-Pass Faithful 3D-OCSB v1 Pseudo-Label Bank Exporter (Eq 1–13).

Loads each fold's 709 D_adapt scenes ONCE from cache and exports faithful Option A voxel banks
(.npz) to /nas_data/jh_ws_ss/data/ws_ss_pseudo_ocsb_v1/ for immediate 8x3090 jh170 fine-tuning.
Also prints exact Check 2A audit stats (B_raw, B_nz, C_rec, All, BgPrec, AUROC) for every bank.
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

from ws_ss_fs3d.core.eval import map_raw_to_novel_labels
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
    export_option_a_sp_labels,
)
from ws_ss_fs3d.ocsb_v1.phase0_diagnose import audit_detailed


def load_scene_all(args_tuple):
    sc, cache_dir, novel_ids, layer = args_tuple
    npz = np.load(os.path.join(cache_dir, "train", f"{sc}.npz"))
    h_vox = extract_raw_voxel_feat(npz, layer)  # float16
    inv = npz["inverse_idx"]
    sp_ids_full = npz["sp_ids"]
    n_vox = h_vox.shape[0]
    n_sp = int(npz["sp_sizes"].shape[0])
    first_idx = np.zeros(n_vox, dtype=np.int32)
    first_idx[inv] = np.arange(inv.shape[0], dtype=np.int32)
    v_sp = sp_ids_full[first_idx].astype(np.int32)

    raw_seg, raw_inst = load_raw_labels("scannet20", "train", sc)
    full_gt = map_raw_to_novel_labels(raw_seg, novel_ids)
    v_raw = raw_seg[first_idx].astype(np.int16)
    v_inst = raw_inst[first_idx].astype(np.int32)
    v_gt = full_gt[first_idx].astype(np.int16)

    sp_gt = np.full(n_sp, -1, dtype=np.int16)
    valid_gt = v_gt >= 0
    if valid_gt.any():
        cnts = np.zeros((n_sp, len(novel_ids) + 1), dtype=np.int32)
        np.add.at(cnts, (v_sp[valid_gt], v_gt[valid_gt]), 1)
        has = cnts.sum(axis=1) > 0
        sp_gt[has] = cnts[has].argmax(axis=1).astype(np.int16)

    return sc, dict(
        scene_id=sc, n_vox=n_vox, n_sp=n_sp, h_vox=h_vox, v_sp=v_sp,
        v_raw=v_raw, v_inst=v_inst, v_gt=v_gt, sp_gt=sp_gt,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, choices=[0, 1])
    ap.add_argument("--layer", default="dec0", choices=["dec0", "dec0_dec2"])
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--splits-dir", default="/data01/jh/code/3D_OCSB_v2/ws_ss_fs3d/splits_s1")
    ap.add_argument("--wphi-ckpt", default="")
    ap.add_argument("--split-ids", type=int, nargs="+", default=[0])
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 5])
    ap.add_argument("--out-dir", default="/nas_data/jh_ws_ss/data/ws_ss_pseudo_ocsb_v1")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Collect union of all D_adapt scenes needed across requested shots & splits
    cfgs = {}
    all_scenes = set()
    for k in args.shots:
        jp = os.path.join(args.splits_dir, f"scannet20_s1_f{args.fold}_k{k}.json")
        c = json.load(open(jp, "r", encoding="utf-8"))
        cfgs[k] = c
        for sp_id in args.split_ids:
            sp = c["splits"][sp_id]
            for sc in sp["unlabeled_all_scans"]:
                all_scenes.add(sc)
            for it in sp["support"]:
                all_scenes.add(it["scene_id"])
    novel_ids = cfgs[args.shots[0]]["novel_ids"]
    num_novel = len(novel_ids)
    num_classes = num_novel + 1

    print(f"[PRELOAD] Fold-{args.fold} {args.layer}: loading {len(all_scenes)} D_adapt scenes once...", flush=True)
    tasks = [(sc, args.cache_dir, novel_ids, args.layer) for sc in sorted(all_scenes)]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        mem_map = dict(ex.map(load_scene_all, tasks))
    D = next(iter(mem_map.values()))["h_vox"].shape[1]
    print(f"[LOADED] {len(mem_map)} scenes (D={D}) in {time.time() - t0:.1f}s", flush=True)

    # Precompute Eq (1) superpoints once for W_phi=I and once for loaded W_phi (if provided)
    def build_sp_cache(proj_mod):
        sp_cache = {}
        with torch.no_grad():
            for sc, it in mem_map.items():
                h_t = torch.from_numpy(it["h_vox"].astype(np.float32)).to(device)
                z_v = project_voxels(h_t, proj_mod)
                v_sp_t = torch.from_numpy(it["v_sp"].astype(np.int64)).to(device)
                z_sp, valid, _ = pool_superpoints_eq1(z_v, v_sp_t, it["n_sp"])
                sp_cache[sc] = (z_sp.cpu(), valid.cpu())
        return sp_cache

    sp_frozen = build_sp_cache(None)
    proj_wphi = None
    sp_wphi = None
    if args.wphi_ckpt and os.path.exists(args.wphi_ckpt):
        proj_wphi = ResidualProjection(D).to(device)
        proj_wphi.load_state_dict(torch.load(args.wphi_ckpt, map_location=device))
        proj_wphi.eval()
        sp_wphi = build_sp_cache(proj_wphi)
        print(f"[WPHI_LOADED] {args.wphi_ckpt}", flush=True)

    # Variants to export:
    # 1) ocsb_raw : Pure Eq (1)-(13), W_phi=I, P0=proto, tau=0.15, tau_bg=0.0 (bg iff c0_hat==0 & c_bar_hat==0, weight=P_bar[:,0])
    # 2) ocsb_head: Eq (1)-(13), W_phi=I, P0=head, tau=0.10, tau_bg=0.0
    # 3) ocsb_wphi: Full Eq (1)-(19), meta-trained W_phi, P0=proto (frozen), tau=0.15, tau_bg=0.0
    variants = [
        ("ocsb_raw", None, "proto", 0.15, 0.50, 0.0),
        ("ocsb_head", None, "head", 0.10, 0.50, 0.0),
    ]
    if proj_wphi is not None:
        variants.append(("ocsb_wphi", proj_wphi, "proto", 0.15, 0.50, 0.0))
        variants.append(("ocsb_wphi_head", proj_wphi, "head", 0.10, 0.50, 0.0))

    summary = []
    os.makedirs(args.out_dir, exist_ok=True)

    with torch.no_grad():
        for k in args.shots:
            cfg = cfgs[k]
            for sp_id in args.split_ids:
                sp_obj = cfg["splits"][sp_id]
                u_scenes = sp_obj["unlabeled_all_scans"]
                u_list = [mem_map[sc] for sc in u_scenes]

                # Assemble support scenes
                by_sc = {}
                for it in sp_obj["support"]:
                    by_sc.setdefault(it["scene_id"], []).append(it)
                sup_items = []
                for sc, items in by_sc.items():
                    it_m = mem_map[sc]
                    v_raw, v_inst, v_gt = it_m["v_raw"], it_m["v_inst"], it_m["v_gt"]
                    sup_lbl = np.full(v_raw.shape[0], -1, dtype=np.int64)
                    sup_lbl[v_gt == 0] = 0
                    for s_it in items:
                        cid, iid, n_idx = s_it["orig_class_id"], s_it["instance_id"], s_it["novel_idx"]
                        m = ((v_raw == cid) & (v_inst == iid)) if iid >= 0 else (v_raw == cid)
                        sup_lbl[m] = n_idx
                    sup_items.append((it_m, sup_lbl))

                # Build frozen support & U superpoints
                z_sup_f, y_sup_t, r_sup_t, vsp_sup_t, nsp_sup = [], [], [], [], []
                for it_m, sup_lbl in sup_items:
                    h_t = torch.from_numpy(it_m["h_vox"].astype(np.float32)).to(device)
                    z_sup_f.append(project_voxels(h_t, None))
                    y_sup_t.append(torch.from_numpy(sup_lbl).to(device))
                    r_sup_t.append(torch.from_numpy(it_m["v_raw"].astype(np.int64)).to(device))
                    vsp_sup_t.append(torch.from_numpy(it_m["v_sp"].astype(np.int64)).to(device))
                    nsp_sup.append(it_m["n_sp"])
                p_s_frozen = compute_support_prototypes_eq2(z_sup_f, y_sup_t, num_classes, device)

                z_sp_f_all = torch.cat([sp_frozen[sc][0] for sc in u_scenes], dim=0).to(device)
                valid_all = torch.cat([sp_frozen[sc][1] for sc in u_scenes], dim=0).to(device)
                sp_gt_all = np.concatenate([mem_map[sc]["sp_gt"] for sc in u_scenes], axis=0)
                offsets = [0]
                for sc in u_scenes:
                    offsets.append(offsets[-1] + mem_map[sc]["n_sp"])

                # Train frozen BalancedCosineHead once per (k, sp_id)
                s_x_np = torch.cat(z_sup_f, dim=0).cpu().numpy()
                s_y_np = torch.cat(y_sup_t, dim=0).cpu().numpy()
                m_val = s_y_np >= 0
                with torch.enable_grad():
                    head_s = train_balanced_head(s_x_np[m_val], s_y_np[m_val], num_novel, device)
                q_R_head = torch.from_numpy(predict_probs(head_s, z_sp_f_all.cpu().numpy(), device)).to(device)

                # Optional W_phi support & U superpoints
                if proj_wphi is not None:
                    z_sup_w = [
                        project_voxels(torch.from_numpy(it_m["h_vox"].astype(np.float32)).to(device), proj_wphi)
                        for it_m, _ in sup_items
                    ]
                    p_s_w = compute_support_prototypes_eq2(z_sup_w, y_sup_t, num_classes, device)
                    z_sp_w_all = torch.cat([sp_wphi[sc][0] for sc in u_scenes], dim=0).to(device)
                    neg_w = build_support_negative_controls_eq8(z_sup_w, y_sup_t, r_sup_t, vsp_sup_t, nsp_sup, num_novel, 5)
                neg_f = build_support_negative_controls_eq8(z_sup_f, y_sup_t, r_sup_t, vsp_sup_t, nsp_sup, num_novel, 5)

                for vname, pmod, p0_mode, tau, tau_b, tau_bg in variants:
                    q_R = F.softmax((z_sp_f_all @ p_s_frozen.T) / tau, dim=-1) if p0_mode == "proto" else q_R_head
                    c0_hat = q_R.argmax(dim=-1)
                    bridges = select_bridges_stratified(c0_hat, q_R, valid_all, num_novel, tau_b=tau_b, max_bridges=2048)

                    z_use = z_sp_w_all if pmod is not None else z_sp_f_all
                    p_use = p_s_w if pmod is not None else p_s_frozen
                    n_use = neg_w if pmod is not None else neg_f

                    res = run_oasb_csr_eq5_to_13(
                        z_use, valid_all, p_use, q_R, c0_hat, bridges, n_use,
                        tau=tau, kappa=1.0, chunk_size=4096, differentiable=False,
                    )
                    p_sp, w_sp = export_option_a_sp_labels(
                        res, c0_hat, q_R, valid_all, bridges, num_novel, tau_bg=tau_bg
                    )
                    aud = audit_detailed(u_list, offsets, sp_gt_all, res, bridges, p_sp, w_sp, num_novel)

                    out_npz = os.path.join(args.out_dir, f"f{args.fold}_{args.layer}_k{k}_sp{sp_id}_{vname}.npz")
                    preds_vox = {}
                    for r_i, it in enumerate(u_list):
                        off, ed = offsets[r_i], offsets[r_i + 1]
                        v_sp = it["v_sp"]
                        preds_vox[it["scene_id"]] = (p_sp[off:ed][v_sp], w_sp[off:ed][v_sp])
                    save_bank(out_npz, preds_vox)

                    row = dict(fold=args.fold, layer=args.layer, k=k, split=sp_id, variant=vname, audit=aud, bank=out_npz)
                    summary.append(row)
                    print(
                        f"[F{args.fold} {args.layer} k{k} sp{sp_id} {vname:14s}] "
                        f"B_raw={aud['B_raw_pr']} C_rec={aud['C_rec_pr']} All={aud['All_optA_pr']} "
                        f"Bg={aud['bg_prec']}%({aud['bg_pass_pct']}%) AUROC={aud['eta_false_auroc']} "
                        f"cls={aud['cls_with_B']}/{aud['cls_with_B_nz']}/{aud['cls_with_C_rec']}",
                        flush=True,
                    )

    sum_path = os.path.join(args.out_dir, f"export_summary_f{args.fold}_{args.layer}.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[EXPORT_DONE] {sum_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
