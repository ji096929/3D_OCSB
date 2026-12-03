"""Fast 3D-OCSB v2 Pseudo-Label Bank Exporter (reuses precomputed .pt caches in ~2s).

Exports Option-A per-voxel pseudo-label banks (.npz) compatible with train_full_ptv3_s1.py
and logs exact post-hoc offline audit metrics (using full Eq 13 bridge weighting).
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import torch

_BASE = os.environ.get("WS_BASE_DIR", "/nas_data/jh_ws_ss")
sys.path.insert(0, os.path.join(_BASE, "code/3D_OCSB_v2"))

from ws_ss_fs3d.baselines.mine_u_pseudo_s1 import save_bank
from ws_ss_fs3d.ocsb_v2.ocsb_v2_core import run_ocsb_v2, export_v2_sp_labels
from ws_ss_fs3d.ocsb_v2.ablate_zero_train import compute_auroc_fast


def audit_bank(out, p_sp: np.ndarray, sp_gt_all: np.ndarray, u_list: list, offsets: list, fold: int, num_novel: int):
    eta_s, eta_l = [], []
    cls_b = cls_bnz = cls_c = 0
    for c in range(1, num_novel + 1):
        b_idx = out["bridges"][c].cpu().numpy()
        if b_idx.size > 0:
            cls_b += 1
            wb = out["w_B"][c].cpu().numpy()
            if (wb > 0).any():
                cls_bnz += 1
            gt_b = sp_gt_all[b_idx]
            kn = gt_b >= 0
            if kn.any():
                eta_s.append(out["eta"][c].cpu().numpy()[kn])
                eta_l.append((gt_b[kn] != c).astype(np.int32))
        if (out["w_C"][:, c] > 0).any():
            cls_c += 1
    auroc = compute_auroc_fast(np.concatenate(eta_s), np.concatenate(eta_l)) if eta_s else -1.0

    w_C_any = (out["w_C"][:, 1:].max(dim=1).values > 0).cpu().numpy()
    tp = fp = gt_nv = bg_ok = bg_tot = bg_gt = c_tp = c_fp = 0
    per_tp = np.zeros(num_novel + 1, dtype=np.int64)
    per_fp = np.zeros(num_novel + 1, dtype=np.int64)
    per_gt = np.zeros(num_novel + 1, dtype=np.int64)

    for idx_s, it in enumerate(u_list):
        off = offsets[idx_s]
        vsp = it["v_sp"]
        vgt = it["v_gt"]
        vp = p_sp[off:off + it["n_sp"]][vsp]
        vc = w_C_any[off:off + it["n_sp"]][vsp]
        kn = vgt >= 0
        gt_nv += int((vgt > 0).sum())
        bg_gt += int((vgt == 0).sum())
        for c in range(1, num_novel + 1):
            per_gt[c] += int((vgt == c).sum())
            per_tp[c] += int(((vp == c) & (vgt == c)).sum())
            per_fp[c] += int(((vp == c) & kn & (vgt != c)).sum())
        tp += int(((vp > 0) & (vp == vgt)).sum())
        fp += int(((vp > 0) & kn & (vp != vgt)).sum())
        bg_tot += int((vp == 0).sum())
        bg_ok += int(((vp == 0) & (vgt == 0)).sum())
        c_tp += int((vc & (vp == vgt)).sum())
        c_fp += int((vc & kn & (vp != vgt)).sum())

    allp = 100.0 * tp / max(tp + fp, 1)
    allr = 100.0 * tp / max(gt_nv, 1)
    f1 = 2.0 * allp * allr / max(allp + allr, 1e-6)
    cp = 100.0 * c_tp / max(c_tp + c_fp, 1)
    cr = 100.0 * c_tp / max(gt_nv, 1)
    bgp = 100.0 * bg_ok / max(bg_tot, 1)
    bgpct = 100.0 * bg_tot / max(bg_gt, 1)
    act = int((per_tp[1:] + per_fp[1:] > 0).sum())
    mean_a0 = float(np.mean(list(out["alpha0_stats"].values())))
    return dict(
        auroc=round(auroc, 4),
        all_prec=round(allp, 2),
        all_rec=round(allr, 2),
        all_f1=round(f1, 2),
        c_prec=round(cp, 2),
        c_rec=round(cr, 2),
        bg_prec=round(bgp, 2),
        bg_pass=round(bgpct, 2),
        mean_a0=round(mean_a0, 3),
        cls_b_bnz_c=f"{cls_b}/{cls_bnz}/{cls_c}",
        active_nv=act,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", nargs="+", default=["dec0", "dec0_dec2"])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 5])
    ap.add_argument("--split-id", type=int, default=0)
    ap.add_argument("--prep-dir", default="/nas_data/jh_ws_ss/exp/ocsb_v2_ablate")
    ap.add_argument("--splits-dir", default="/nas_data/jh_ws_ss/code/3D_OCSB_v2/ws_ss_fs3d/splits_s1")
    ap.add_argument("--out-dir", default="/nas_data/jh_ws_ss/data/ws_ss_pseudo_ocsb_v2")
    ap.add_argument("--tag", default="ocsb_v2")
    ap.add_argument("--tau", type=float, default=0.15)
    ap.add_argument("--neg-quantile", type=float, default=0.999)
    ap.add_argument("--top-k-neg", type=int, default=32)
    ap.add_argument("--top-k-bridge", type=int, default=16)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    summary = []
    t0 = time.time()

    for layer in args.layers:
        for fold in args.folds:
            pt_path = os.path.join(args.prep_dir, f"prep_f{fold}_{layer}.pt")
            ck = torch.load(pt_path, map_location="cpu", weights_only=False)
            P10 = ck["P_base10"].to(device)
            sp_cache = ck["sp_cache"]
            u_map = ck["u_light_map"]

            for k in args.shots:
                jp = os.path.join(args.splits_dir, f"scannet20_s1_f{fold}_k{k}.json")
                cfg = json.load(open(jp, "r", encoding="utf-8"))
                u_scans = cfg["splits"][args.split_id]["unlabeled_all_scans"]
                num_novel = len(cfg["novel_ids"])

                sp_pack = ck["sup_pack"][k]
                p_fg = sp_pack["p_s"][1:].to(device)
                neg_ctrl = {c: v.to(device) for c, v in sp_pack["neg_controls"].items()}

                z_list, v_list, gt_list, u_list, offsets = [], [], [], [], [0]
                for sc in u_scans:
                    zs, vs = sp_cache[sc]
                    z_list.append(zs)
                    v_list.append(vs)
                    it = u_map[sc]
                    u_list.append(it)
                    gt_list.append(it["sp_gt"])
                    offsets.append(offsets[-1] + it["n_sp"])

                z_u = torch.cat(z_list, dim=0).to(device)
                val_u = torch.cat(v_list, dim=0).to(device)
                sp_gt_all = np.concatenate(gt_list, axis=0)

                out = run_ocsb_v2(
                    z_u, val_u, p_fg, P10, neg_ctrl,
                    tau=args.tau, kappa=1.0,
                    neg_quantile=args.neg_quantile,
                    top_k_neg=args.top_k_neg,
                    top_k_bridge=args.top_k_bridge,
                )
                sp_vox_sizes = np.concatenate(
                    [np.bincount(it["v_sp"], minlength=int(it["n_sp"])) for it in u_list], axis=0
                )
                p_sp, w_sp = export_v2_sp_labels(
                    out, val_u, num_novel, sp_vox_sizes=sp_vox_sizes
                )
                aud = audit_bank(out, p_sp, sp_gt_all, u_list, offsets, fold, num_novel)
                fg_m = p_sp > 0
                bg_m = p_sp == 0
                aud["mean_w_fg"] = round(float(w_sp[fg_m].mean()), 3) if fg_m.any() else 0.0
                aud["mean_w_bg"] = round(float(w_sp[bg_m].mean()), 3) if bg_m.any() else 0.0

                out_npz = os.path.join(args.out_dir, f"f{fold}_{layer}_k{k}_sp{args.split_id}_{args.tag}.npz")
                preds_vox = {}
                for i, sc in enumerate(u_scans):
                    off, ed = offsets[i], offsets[i + 1]
                    vsp = u_list[i]["v_sp"]
                    preds_vox[sc] = (p_sp[off:ed][vsp], w_sp[off:ed][vsp])
                save_bank(out_npz, preds_vox)

                row = dict(fold=fold, layer=layer, k=k, split=args.split_id, tag=args.tag, bank=out_npz, audit=aud)
                summary.append(row)
                print(
                    f"[EXPORT {layer:9s} F{fold} k{k}] "
                    f"AUC={aud['auroc']:.3f} All={aud['all_prec']:.1f}/{aud['all_rec']:.1f} F1={aud['all_f1']:.1f} "
                    f"C={aud['c_prec']:.1f}/{aud['c_rec']:.1f} Bg={aud['bg_prec']:.1f}({aud['bg_pass']:.1f}%) "
                    f"w={aud['mean_w_fg']:.2f}/{aud['mean_w_bg']:.2f} act={aud['active_nv']}/10",
                    flush=True,
                )
                del z_u, val_u
                torch.cuda.empty_cache()

    sum_path = os.path.join(args.out_dir, f"export_summary_{args.tag}.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[DONE] Saved {len(summary)} banks + {sum_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
