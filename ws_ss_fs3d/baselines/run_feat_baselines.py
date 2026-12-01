"""Stage 3A: Feature/Graph-level Same-Backbone PTv3 Baselines (full 5-split).

Implements on identical Base-only PTv3 features, frozen splits, and full-res val evaluator:
    1. S-only             (lower-bound anchor)
    2. attMPTI-3D         (CVPR'21 adapted: multi-prototype + transductive kNN graph LP on S+U)
    3. GFS-VL (3D-PS+AI)  (CVPR'25 VLM-free adaptation: Prototype Selection + Adaptive Infilling on U)
    4. Oracle             (S + U GT upper bound)
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import torch
from scipy.sparse import csr_matrix, diags

sys.path.insert(0, os.path.join(os.environ.get("WS_BASE_DIR", "/data01/jh"), "code/3D_OCSB_v2"))
from ws_ss_fs3d.core.eval import aggregate_splits
from ws_ss_fs3d.bridging.run_bridging_eval import (
    load_support_voxels,
    load_u_rooms,
    train_balanced_head,
    eval_on_val,
)


def fast_kmeans(x: np.ndarray, k: int, iters: int = 15, seed: int = 42) -> np.ndarray:
    if x.shape[0] <= k:
        return x.copy()
    rng = np.random.default_rng(seed)
    idx = rng.choice(x.shape[0], size=k, replace=False)
    centers = x[idx].copy()
    for _ in range(iters):
        sims = x @ centers.T
        assign = sims.argmax(axis=1)
        new_c = centers.copy()
        for j in range(k):
            m = assign == j
            if m.any():
                c = x[m].mean(axis=0)
                new_c[j] = c / max(np.linalg.norm(c), 1e-6)
        centers = new_c
    return centers


def run_attmpti_3d(s_x, s_y, u_cache, num_novel: int, device, n_sub_fg: int = 5, n_sub_bg: int = 16, k_nn: int = 10, alpha: float = 0.8):
    """attMPTI-3D: Multi-Prototype Transductive Graph Label Propagation over S+U superpoints."""
    num_classes = num_novel + 1
    # 1. Build multi-prototypes from S (sub-prototypes per class)
    proto_feats, proto_lbls = [], []
    for c in range(num_classes):
        m = s_y == c
        if not m.any():
            continue
        k = n_sub_bg if c == 0 else n_sub_fg
        c_pts = s_x[m]
        if c_pts.shape[0] > 4000:
            c_pts = c_pts[np.random.default_rng(c).choice(c_pts.shape[0], 4000, replace=False)]
        centers = fast_kmeans(c_pts, min(k, c_pts.shape[0]), seed=42 + c)
        proto_feats.append(centers)
        proto_lbls.append(np.full(centers.shape[0], c, dtype=np.int32))
    p_feat = np.concatenate(proto_feats, axis=0)  # (P, D)
    p_lbl = np.concatenate(proto_lbls, axis=0)    # (P,)
    n_p = p_feat.shape[0]

    # 2. Gather U superpoint features
    u_sp_feats = [it["sp_feat"] for it in u_cache]
    offsets = [0]
    for f in u_sp_feats:
        offsets.append(offsets[-1] + f.shape[0])
    u_sp = np.concatenate(u_sp_feats, axis=0)  # (S_u, D)
    all_nodes = np.concatenate([p_feat, u_sp], axis=0)  # (N_tot, D)
    n_tot = all_nodes.shape[0]

    # 3. Build symmetric kNN cosine affinity graph on GPU
    X = torch.from_numpy(all_nodes).to(device)
    rows, cols, vals = [], [], []
    bs = 4096
    for st in range(0, n_tot, bs):
        ed = min(st + bs, n_tot)
        sim = X[st:ed] @ X.T  # (B, N_tot)
        # Mask self-loops
        ar = torch.arange(st, ed, device=device)
        sim[torch.arange(ed - st, device=device), ar] = -1e9
        topv, topi = torch.topk(sim, k=min(k_nn, n_tot - 1), dim=1)
        w = torch.exp((topv - 1.0) * 10.0)  # RBF-like cosine affinity
        r = ar.unsqueeze(1).expand_as(topi).reshape(-1).cpu().numpy()
        c = topi.reshape(-1).cpu().numpy()
        v = w.reshape(-1).cpu().numpy()
        rows.append(r); cols.append(c); vals.append(v)

    W = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_tot, n_tot), dtype=np.float32)
    W = 0.5 * (W + W.T)
    deg = np.asarray(W.sum(axis=1)).reshape(-1)
    d_inv_sqrt = np.where(deg > 1e-8, 1.0 / np.sqrt(np.maximum(deg, 1e-8)), 0.0)
    S_mat = diags(d_inv_sqrt) @ W @ diags(d_inv_sqrt)

    # 4. Power-iteration Label Propagation: F = alpha * S * F + (1 - alpha) * Y
    Y = np.zeros((n_tot, num_classes), dtype=np.float32)
    for i in range(n_p):
        Y[i, p_lbl[i]] = 1.0
    # Normalize initial Y columns so Bg doesn't dominate Novel classes
    col_sum = Y.sum(axis=0, keepdims=True)
    Y = np.where(col_sum > 0, Y / np.maximum(col_sum, 1.0), 0.0)

    F_mat = Y.copy()
    for _ in range(25):
        F_mat = alpha * (S_mat @ F_mat) + (1.0 - alpha) * Y

    u_scores = F_mat[n_p:]  # (S_u, N+1)
    u_probs = u_scores / np.maximum(u_scores.sum(axis=1, keepdims=True), 1e-8)
    u_pred_sp = u_probs.argmax(axis=1)
    u_conf_sp = u_probs.max(axis=1)

    # Expand high-confidence propagated U superpoints to voxel features
    xs, ys, ws = [], [], []
    for r_i, item in enumerate(u_cache):
        off = offsets[r_i]
        n_sp = item["sp_feat"].shape[0]
        r_pred = u_pred_sp[off:off + n_sp]
        r_conf = u_conf_sp[off:off + n_sp]
        v_sp = item["v_sp_ids"]
        v_pred = r_pred[v_sp]
        v_conf = r_conf[v_sp]
        idx_nv = np.nonzero((v_pred > 0) & (v_conf >= 0.45))[0]
        idx_bg = np.nonzero((v_pred == 0) & (v_conf >= 0.60))[0]
        if idx_bg.size > 4000:
            idx_bg = np.random.default_rng(r_i).choice(idx_bg, 4000, replace=False)
        keep = np.concatenate([idx_nv, idx_bg])
        if keep.size > 0:
            xs.append(item["v_feat"][keep])
            ys.append(v_pred[keep])
            ws.append(v_conf[keep])
    if not xs:
        return np.zeros((0, s_x.shape[1]), np.float32), np.zeros(0, np.int32), np.zeros(0, np.float32)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)


def run_gfsvl_3d_psai(s_x, s_y, u_cache, num_novel: int, device, ps_q: float = 0.15, ai_cos: float = 0.55):
    """GFS-VL (CVPR'25) VLM-free 3D adaptation: Prototype Selection (PS) + Adaptive Infilling (AI) on U."""
    num_classes = num_novel + 1
    # 1. Support prototypes (1 per novel class + multi-Bg prototypes)
    nv_protos = np.zeros((num_novel, s_x.shape[1]), dtype=np.float32)
    for c in range(1, num_novel + 1):
        m = s_y == c
        if m.any():
            p = s_x[m].mean(axis=0)
            nv_protos[c - 1] = p / max(np.linalg.norm(p), 1e-6)
    bg_pts = s_x[s_y == 0]
    if bg_pts.shape[0] > 4000:
        bg_pts = bg_pts[np.random.default_rng(0).choice(bg_pts.shape[0], 4000, replace=False)]
    bg_protos = fast_kmeans(bg_pts, min(8, bg_pts.shape[0]), seed=0)  # (8, D)

    P_nv = torch.from_numpy(nv_protos).to(device)  # (N, D)
    P_bg = torch.from_numpy(bg_protos).to(device)  # (8, D)

    # 2. Prototype Selection (PS): select high-margin novel points in U per class -> refine prototypes
    refined_sum = np.zeros_like(nv_protos)
    refined_cnt = np.zeros(num_novel, dtype=np.int64)
    room_sims = []

    for item in u_cache:
        V = torch.from_numpy(item["v_feat"]).to(device)
        s_nv = (V @ P_nv.T).cpu().numpy()                  # (M, N)
        s_bg = (V @ P_bg.T).max(dim=1).values.cpu().numpy()  # (M,)
        best_c = s_nv.argmax(axis=1)                       # 0..N-1
        best_v = s_nv.max(axis=1)
        margin = best_v - s_bg
        # PS: novel beats Bg by clear margin
        ps_mask = (margin > 0.05) & (best_v > 0.55)
        room_sims.append((s_nv, s_bg, best_c, best_v, ps_mask))
        for c in range(num_novel):
            mc = ps_mask & (best_c == c)
            if mc.any():
                # Keep top ps_q fraction per class inside room
                vals = best_v[mc]
                thr = np.quantile(vals, max(0.0, 1.0 - ps_q))
                m_top = mc & (best_v >= thr)
                refined_sum[c] += item["v_feat"][m_top].sum(axis=0)
                refined_cnt[c] += int(m_top.sum())

    # Refined prototypes (blend support + PS-selected U points)
    ref_protos = nv_protos.copy()
    for c in range(num_novel):
        if refined_cnt[c] > 0:
            u_p = refined_sum[c] / refined_cnt[c]
            u_p = u_p / max(np.linalg.norm(u_p), 1e-6)
            blend = 0.5 * nv_protos[c] + 0.5 * u_p
            ref_protos[c] = blend / max(np.linalg.norm(blend), 1e-6)
    P_ref = torch.from_numpy(ref_protos).to(device)

    # 3. Adaptive Infilling (AI): assign remaining U points using refined prototypes
    xs, ys, ws = [], [], []
    for r_i, (item, (_, s_bg, _, _, ps_mask)) in enumerate(zip(u_cache, room_sims)):
        V = torch.from_numpy(item["v_feat"]).to(device)
        s_nv2 = (V @ P_ref.T).cpu().numpy()
        best_c2 = s_nv2.argmax(axis=1) + 1  # 1..N
        best_v2 = s_nv2.max(axis=1)
        margin2 = best_v2 - s_bg

        m_nv = ps_mask | ((margin2 > 0.02) & (best_v2 >= ai_cos))
        m_bg = (~m_nv) & (margin2 < -0.05)

        idx_nv = np.nonzero(m_nv)[0]
        idx_bg = np.nonzero(m_bg)[0]
        if idx_bg.size > 4000:
            idx_bg = np.random.default_rng(r_i).choice(idx_bg, 4000, replace=False)
        keep = np.concatenate([idx_nv, idx_bg])
        if keep.size > 0:
            lbl = np.where(m_nv[keep], best_c2[keep], 0).astype(np.int32)
            w = np.where(ps_mask[keep], 1.0, np.where(m_nv[keep], 0.6, 0.8)).astype(np.float32)
            xs.append(item["v_feat"][keep])
            ys.append(lbl)
            ws.append(w)

    if not xs:
        return np.zeros((0, s_x.shape[1]), np.float32), np.zeros(0, np.int32), np.zeros(0, np.float32)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-json", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--layer", default="dec2", choices=["dec0", "dec2", "dec0_dec2"])
    ap.add_argument("--M", type=int, default=20)
    ap.add_argument("--splits", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    cfg = json.load(open(args.split_json, "r", encoding="utf-8"))
    dataset = cfg["dataset"]
    novel_ids = cfg["novel_ids"]
    novel_names = cfg["novel_names"]
    val_scenes = cfg["query_val_scenes"]
    num_novel = len(novel_ids)
    device = torch.device("cuda:0")

    methods = ["s_only", "attmpti_3d", "gfsvl_3d_psai", "oracle"]
    all_res = {m: [] for m in methods}
    t0 = time.time()

    for sp_id in args.splits:
        sp_obj = cfg["splits"][sp_id]
        u_scenes = sp_obj["unlabeled_scenes_nested"][:args.M]
        s_x, s_y = load_support_voxels(dataset, args.cache_dir, sp_obj, novel_ids, args.layer)
        u_cache = load_u_rooms(dataset, args.cache_dir, u_scenes, novel_ids, args.layer)

        # 1. S-only
        h_s = train_balanced_head(s_x, s_y, num_novel, device, seed=42 + sp_id)
        all_res["s_only"].append(eval_on_val(h_s, dataset, args.cache_dir, val_scenes, novel_ids, novel_names, args.layer, device))

        # 2. attMPTI-3D
        ux, uy, uw = run_attmpti_3d(s_x, s_y, u_cache, num_novel, device)
        h_a = train_balanced_head(s_x, s_y, num_novel, device, u_feats=ux, u_labels=uy, u_weights=uw, seed=42 + sp_id)
        all_res["attmpti_3d"].append(eval_on_val(h_a, dataset, args.cache_dir, val_scenes, novel_ids, novel_names, args.layer, device))

        # 3. GFS-VL (3D-PS+AI)
        ux, uy, uw = run_gfsvl_3d_psai(s_x, s_y, u_cache, num_novel, device)
        h_g = train_balanced_head(s_x, s_y, num_novel, device, u_feats=ux, u_labels=uy, u_weights=uw, seed=42 + sp_id)
        all_res["gfsvl_3d_psai"].append(eval_on_val(h_g, dataset, args.cache_dir, val_scenes, novel_ids, novel_names, args.layer, device))

        # 4. Oracle
        ox, oy, ow = [], [], []
        for r_i, it in enumerate(u_cache):
            vgt = it["v_gt"]
            idx_nv = np.nonzero(vgt > 0)[0]
            idx_bg = np.nonzero(vgt == 0)[0]
            if idx_bg.size > 4000:
                idx_bg = np.random.default_rng(r_i).choice(idx_bg, 4000, replace=False)
            keep = np.concatenate([idx_nv, idx_bg])
            ox.append(it["v_feat"][keep]); oy.append(vgt[keep]); ow.append(np.ones(keep.size, np.float32))
        h_o = train_balanced_head(s_x, s_y, num_novel, device, u_feats=np.concatenate(ox), u_labels=np.concatenate(oy), u_weights=np.concatenate(ow), seed=42 + sp_id)
        all_res["oracle"].append(eval_on_val(h_o, dataset, args.cache_dir, val_scenes, novel_ids, novel_names, args.layer, device))

        print(
            f"[split {sp_id}] S-only={all_res['s_only'][-1]['mIoU']:.2f} | "
            f"attMPTI-3D={all_res['attmpti_3d'][-1]['mIoU']:.2f} | "
            f"GFS-VL-3D={all_res['gfsvl_3d_psai'][-1]['mIoU']:.2f} | "
            f"Oracle={all_res['oracle'][-1]['mIoU']:.2f} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    summary = {m: aggregate_splits(all_res[m]) for m in methods}
    base_miou = summary["s_only"]["mIoU_mean"]
    print(f"\n=== FEAT BASELINES ({os.path.basename(args.split_json)}, layer={args.layer}, M={args.M}) ===")
    for m in methods:
        s = summary[m]
        print(f"  {m:16s}: {s['mIoU_mean']:5.2f} +/- {s['mIoU_std']:4.2f} ({s['mIoU_mean']-base_miou:+5.2f}pp) | Prec={s['prec_mean']:5.2f} Rec={s['rec_mean']:5.2f}")

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), summary=summary, per_split=all_res), f, indent=2)
    print(f"[SAVED] {args.out_json}")


if __name__ == "__main__":
    main()
