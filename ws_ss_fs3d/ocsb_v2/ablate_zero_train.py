"""3D-OCSB v2 Zero-Training Sequential Ablation Probe (Steps 1-3).

Strictly adheres to the 40:60 4-way scene-disjoint protocol (zero label leakage):
  - M1 (Base Multi-Proto BG P_0): Extracted ONLY from 40% D_base scans & base_ids.
  - M2 (Top-K Hard-Tail CSR Eq 8): Replaces full-set LME over 3k-17k negatives with Top-K hard negatives.
  - M3a (Support-Negative Quantile Admission): Calibrates per-class thresholds tau_c^cal = Q_{1-alpha}(m_c(N_c))
        on clean support negatives N_c and aligns all classes via excess margin m_tilde_c = m_c - tau_c^cal.
  - M3b (Local Top-K_b Bridge Aggregation): Restricts Eq (10) per omitted superpoint C to Top-K_b bridges.

All audit metrics against U ground truth are computed strictly post-hoc for offline evaluation ONLY.
"""

import os
import sys
import glob
import json
import math
import time
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F

_BASE = os.environ.get("WS_BASE_DIR", "/data01/jh")
sys.path.insert(0, os.path.join(_BASE, "code/3D_OCSB_v2"))

from ws_ss_fs3d.core.eval import map_raw_to_novel_labels
from ws_ss_fs3d.bridging.run_bridging_eval import load_raw_labels
from ws_ss_fs3d.ocsb_v1.ocsb_core import (
    extract_raw_voxel_feat,
    project_voxels,
    pool_superpoints_eq1,
    compute_support_prototypes_eq2,
    build_support_negative_controls_eq8,
    select_bridges_stratified,
    export_option_a_sp_labels,
)


def gpu_cosine_kmeans(x: torch.Tensor, k: int, n_iter: int = 20, seed: int = 42) -> torch.Tensor:
    """Fast GPU spherical k-means for L2-normalized features [N, D] -> [k, D]."""
    n, d = x.shape
    if n <= k:
        return F.normalize(x, dim=-1)
    g = torch.Generator(device=x.device)
    g.manual_seed(seed)
    # K-means++ deterministic-seeded initialization on GPU
    idx0 = torch.randint(0, n, (1,), generator=g, device=x.device).item()
    centers = [x[idx0]]
    min_dist = 1.0 - (x @ centers[0]).clamp(-1.0, 1.0)
    for _ in range(1, k):
        next_idx = int(torch.argmax(min_dist).item())
        centers.append(x[next_idx])
        dist = 1.0 - (x @ centers[-1]).clamp(-1.0, 1.0)
        min_dist = torch.minimum(min_dist, dist)
    C = torch.stack(centers, dim=0)  # [k, D]
    for _ in range(n_iter):
        assign = (x @ C.T).argmax(dim=1)
        new_C = []
        for j in range(k):
            m = assign == j
            if m.any():
                new_C.append(F.normalize(x[m].mean(dim=0), dim=-1))
            else:
                new_C.append(C[j])
        C = torch.stack(new_C, dim=0)
    return C


def load_base_scene_feats(args_tuple):
    sc, cache_dir, base_ids, layer = args_tuple
    npz = np.load(os.path.join(cache_dir, "train", f"{sc}.npz"))
    h_vox = extract_raw_voxel_feat(npz, layer)  # float16 [M, D]
    inv = npz["inverse_idx"]
    n_vox = h_vox.shape[0]
    first_idx = np.zeros(n_vox, dtype=np.int32)
    first_idx[inv] = np.arange(inv.shape[0], dtype=np.int32)
    raw_seg, _ = load_raw_labels("scannet20", "train", sc)
    v_raw = raw_seg[first_idx].astype(np.int16)

    per_b = {}
    rng = np.random.default_rng(abs(hash(sc)) % (2**31))
    for bid in base_ids:
        idx = np.nonzero(v_raw == bid)[0]
        if idx.size > 0:
            if idx.size > 200:
                idx = rng.choice(idx, 200, replace=False)
            per_b[bid] = h_vox[idx]
    return per_b


def build_base_bg_prototypes(cache_dir: str, d_base_rooms: list, base_ids: list, layer: str, device, workers: int = 4):
    """Zero-leakage extraction of 10 global and 30 local base-class prototypes ONLY from 40% D_base."""
    room_set = set(d_base_rooms)
    all_npz = sorted(glob.glob(os.path.join(cache_dir, "train", "*.npz")))
    base_scans = [os.path.basename(p)[:-4] for p in all_npz if os.path.basename(p).split("_")[0] in room_set]
    tasks = [(sc, cache_dir, base_ids, layer) for sc in base_scans]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(load_base_scene_feats, tasks))

    p_base10 = []
    p_base30 = []
    with torch.no_grad():
        for bid in base_ids:
            chunks = [r[bid] for r in results if bid in r]
            arr = np.concatenate(chunks, axis=0)
            if arr.shape[0] > 20000:
                rng = np.random.default_rng(100 + bid)
                arr = arr[rng.choice(arr.shape[0], 20000, replace=False)]
            h_t = torch.from_numpy(arr.astype(np.float32)).to(device)
            z_t = project_voxels(h_t, None)
            p_base10.append(F.normalize(z_t.mean(dim=0), dim=-1))
            p_base30.append(gpu_cosine_kmeans(z_t, k=3, n_iter=20, seed=42 + bid))
    P10 = torch.stack(p_base10, dim=0)  # [10, D]
    P30 = torch.cat(p_base30, dim=0)    # [30, D]
    print(f"[D_BASE_BG] Loaded {len(base_scans)} D_base scans -> P10={tuple(P10.shape)}, P30={tuple(P30.shape)} in {time.time()-t0:.1f}s", flush=True)
    return P10, P30, set(base_scans)


def load_adapt_scene(args_tuple):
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


def compute_auroc_fast(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUROC where labels==1 is positive (false bridge) and labels==0 is negative (true bridge)."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return -1.0
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, scores.size + 1, dtype=np.float64)
    # Handle ties via average rank
    _, inv, cnts = np.unique(scores, return_inverse=True, return_counts=True)
    if (cnts > 1).any():
        sorted_s = scores[order]
        i = 0
        while i < scores.size:
            j = i + 1
            while j < scores.size and sorted_s[j] == sorted_s[i]:
                j += 1
            if j - i > 1:
                ranks[order[i:j]] = 0.5 * (i + 1 + j)
            i = j
    r_pos = ranks[labels == 1].sum()
    return float((r_pos - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


@torch.no_grad()
def run_v2_config(
    z_sp: torch.Tensor,
    valid_sp: torch.Tensor,
    p_fg: torch.Tensor,         # [N, D] foreground novel prototypes (c = 1..N)
    p_bg_bank: torch.Tensor,    # [M_bg, D] background prototype(s) (1 for v1, 10 or 30 for M1)
    neg_controls: dict,         # c -> [Md, D]
    tau: float = 0.15,
    kappa: float = 1.0,
    top_k_neg: int = 0,         # 0 = full-set LME (v1), >0 = Top-K hard-tail LME (M2)
    neg_quantile: float = 0.0,  # 0.0 = fixed tau_b=0.50 (v1), >0 = support-negative quantile (M3a)
    tau_b: float = 0.50,
    top_k_bridge: int = 0,      # 0 = full-sum Eq (10) (v1), >0 = local Top-K_b per C (M3b)
    max_bridges: int = 2048,
    chunk_size: int = 4096,
):
    R, D = z_sp.shape
    num_novel = p_fg.shape[0]
    device = z_sp.device

    # Direct association scores s0: [R, N+1]
    s0_bg = ((z_sp @ p_bg_bank.T) / tau).max(dim=1).values  # [R]
    s0_fg = (z_sp @ p_fg.T) / tau                           # [R, N]
    s0 = torch.cat([s0_bg.unsqueeze(1), s0_fg], dim=1)      # [R, N+1]

    # Step 1: Initial predictor & bridge admission
    tau_cal_vec = None
    if neg_quantile <= 0.0:
        # Original v1: Softmax + fixed tau_b
        q_R = F.softmax(s0, dim=1)
        c0_hat = q_R.argmax(dim=1)
        bridges = select_bridges_stratified(c0_hat, q_R, valid_sp, num_novel, tau_b=tau_b, max_bridges=max_bridges)
    else:
        # M3a: Support-negative quantile calibration + cross-class excess margin alignment
        tau_cal = torch.zeros((num_novel,), dtype=z_sp.dtype, device=device)
        for c in range(1, num_novel + 1):
            z_D = neg_controls[c]
            if z_D.shape[0] > 0:
                s0_D_bg = ((z_D @ p_bg_bank.T) / tau).max(dim=1).values
                s0_D_fg = (z_D @ p_fg[c - 1]) / tau
                m_D = s0_D_fg - s0_D_bg
                tau_cal[c - 1] = torch.quantile(m_D, neg_quantile)
            else:
                tau_cal[c - 1] = 0.0
        tau_cal_vec = tau_cal
        # Calibrated excess score m_tilde_c(R) = (s_c^0(R) - s_0^0(R)) - tau_c^cal
        m_excess = (s0_fg - s0_bg.unsqueeze(1)) - tau_cal.unsqueeze(0)  # [R, N]
        max_ex, arg_ex = m_excess.max(dim=1)
        c0_hat = torch.where(max_ex >= 0.0, arg_ex + 1, torch.zeros_like(arg_ex))
        # Calibrated reliability q_R in [0, 1] using sigmoid(m_excess) on foreground & sigmoid(-max_ex) on bg
        q_fg = torch.sigmoid(m_excess)
        q_bg = torch.sigmoid(-max_ex)
        q_R = torch.cat([q_bg.unsqueeze(1), q_fg], dim=1)
        bridges = {}
        for c in range(1, num_novel + 1):
            idx = torch.nonzero(valid_sp & (c0_hat == c) & (m_excess[:, c - 1] >= 0.0), as_tuple=False).squeeze(-1)
            if idx.numel() > max_bridges:
                order = torch.argsort(m_excess[idx, c - 1])
                idx_sorted = idx[order]
                sel = torch.linspace(0, idx_sorted.numel() - 1, steps=max_bridges, device=idx.device).long()
                idx = idx_sorted[sel]
            bridges[c] = idx

    # Shift s0_fg by tau_cal when M3a is active so cross-class argmax in Eq (11)-(12) stays on the same calibrated scale!
    if tau_cal_vec is not None:
        s0_eff = torch.cat([s0_bg.unsqueeze(1), s0_fg - tau_cal_vec.unsqueeze(0)], dim=1)
    else:
        s0_eff = s0

    # Step 2: OASB + CSR (Eq 5-13) with optional M2 (Top-K neg) & M3b (Top-K_b bridge)
    s_bar_cols = [s0_eff[:, 0]]
    g_cols = [torch.zeros((R,), dtype=z_sp.dtype, device=device)]
    eta_dict = {}
    alpha0_stats = {}

    for c in range(1, num_novel + 1):
        b_idx = bridges[c]
        if b_idx.numel() == 0:
            s_bar_cols.append(s0_eff[:, c])
            g_cols.append(torch.zeros((R,), dtype=z_sp.dtype, device=device))
            eta_dict[c] = torch.zeros((0,), dtype=z_sp.dtype, device=device)
            alpha0_stats[c] = 1.0
            continue

        z_B = z_sp[b_idx]
        q_B = q_R[b_idx, c].clamp_min(1e-6)
        log_qB = torch.log(q_B)
        log_1pqB = torch.log1p(q_B)
        Mb = b_idx.numel()

        # Eq (8): Support negative control penalty eta_c(B)
        z_D = neg_controls[c]
        Md = z_D.shape[0]
        if Md > 0:
            s0_D = (z_D @ p_fg[c - 1]) / tau
            if top_k_neg <= 0:
                # Exact v1 full-set LME
                lse_acc = None
                for dst in range(0, Md, 4096):
                    ded = min(dst + 4096, Md)
                    sim_BD = (z_B @ z_D[dst:ded].T) / tau
                    s0_Dc = s0_D[dst:ded]
                    sB_D = torch.logaddexp(s0_Dc.unsqueeze(0), log_qB.unsqueeze(1) + sim_BD) - log_1pqB.unsqueeze(1)
                    delta_BD = sB_D - s0_Dc.unsqueeze(0)
                    lse_cur = torch.logsumexp(F.relu(delta_BD), dim=1)
                    lse_acc = lse_cur if lse_acc is None else torch.logaddexp(lse_acc, lse_cur)
                eta_B = lse_acc - math.log(float(Md))
            else:
                # M2: Top-K Hard-Tail LME (chunk-safe topk merge!)
                k_eff = min(top_k_neg, Md)
                top_vals = None
                for dst in range(0, Md, 4096):
                    ded = min(dst + 4096, Md)
                    sim_BD = (z_B @ z_D[dst:ded].T) / tau
                    s0_Dc = s0_D[dst:ded]
                    sB_D = torch.logaddexp(s0_Dc.unsqueeze(0), log_qB.unsqueeze(1) + sim_BD) - log_1pqB.unsqueeze(1)
                    d_pos = F.relu(sB_D - s0_Dc.unsqueeze(0))
                    kc = min(k_eff, ded - dst)
                    cur_top = torch.topk(d_pos, k=kc, dim=1).values
                    if top_vals is None:
                        top_vals = cur_top
                    else:
                        merged = torch.cat([top_vals, cur_top], dim=1)
                        top_vals = torch.topk(merged, k=k_eff, dim=1).values
                eta_B = torch.logsumexp(top_vals, dim=1) - math.log(float(k_eff))
        else:
            eta_B = torch.zeros((Mb,), dtype=z_sp.dtype, device=device)
        eta_dict[c] = eta_B

        sp_to_b = torch.full((R,), -1, dtype=torch.long, device=device)
        sp_to_b[b_idx] = torch.arange(Mb, dtype=torch.long, device=device)

        s_bar_c = torch.empty((R,), dtype=z_sp.dtype, device=device)
        g_c = torch.empty((R,), dtype=z_sp.dtype, device=device)
        a0_sum = 0.0
        a0_cnt = 0

        for st in range(0, R, chunk_size):
            ed = min(st + chunk_size, R)
            z_C = z_sp[st:ed]
            s0_C_raw = s0[st:ed, c]       # raw direct score for Eq (6)-(7) Delta_c
            s0_C_eff = s0_eff[st:ed, c]   # calibrated score for Eq (11)
            sim_BC = (z_B @ z_C.T) / tau
            sB_C = torch.logaddexp(s0_C_raw.unsqueeze(0), log_qB.unsqueeze(1) + sim_BC) - log_1pqB.unsqueeze(1)
            delta_BC = sB_C - s0_C_raw.unsqueeze(0)
            V_BC = delta_BC - eta_B.unsqueeze(1)
            V_pos = F.relu(V_BC)

            b_local = sp_to_b[st:ed]
            has_self = b_local >= 0
            if has_self.any():
                cols = torch.nonzero(has_self, as_tuple=False).squeeze(-1)
                V_pos[b_local[cols], cols] = 0.0

            if top_k_bridge > 0 and Mb > top_k_bridge:
                # M3b: Keep only top-K_b bridges per superpoint C
                tk_v, tk_i = torch.topk(V_pos, k=top_k_bridge, dim=0)
                tk_d = torch.gather(delta_BC, 0, tk_i)
                denom = kappa + tk_v.sum(dim=0, keepdim=True)
                alpha_tk = tk_v / denom
                s_bar_c[st:ed] = s0_C_eff + (alpha_tk * tk_d).sum(dim=0)
                g_c[st:ed] = (alpha_tk * tk_v).sum(dim=0)
                a0_sum += float((kappa / denom.squeeze(0)).sum().item())
            else:
                denom = kappa + V_pos.sum(dim=0, keepdim=True)
                alpha_BC = V_pos / denom
                s_bar_c[st:ed] = s0_C_eff + (alpha_BC * delta_BC).sum(dim=0)
                g_c[st:ed] = (alpha_BC * V_pos).sum(dim=0)
                a0_sum += float((kappa / denom.squeeze(0)).sum().item())
            a0_cnt += (ed - st)

        s_bar_cols.append(s_bar_c)
        g_cols.append(g_c)
        alpha0_stats[c] = a0_sum / max(a0_cnt, 1)

    s_bar = torch.stack(s_bar_cols, dim=1)
    g_mat = torch.stack(g_cols, dim=1)
    P_bar = F.softmax(s_bar, dim=1)
    c_bar_hat = s_bar.argmax(dim=1)

    # Eq (12): Recovery weight w_c(C)
    w_C = torch.zeros((R, num_novel + 1), dtype=z_sp.dtype, device=device)
    for c in range(1, num_novel + 1):
        m_rec = valid_sp & (c0_hat != c) & (c_bar_hat == c) & (g_mat[:, c] > 0)
        if m_rec.any():
            gc = g_mat[m_rec, c]
            w_C[m_rec, c] = P_bar[m_rec, c] * (gc / (1.0 + gc))

    # Eq (13): Bridge contribution weight w_c(B)
    w_B = {}
    for c in range(1, num_novel + 1):
        b_idx = bridges[c]
        if b_idx.numel() == 0:
            w_B[c] = torch.zeros((0,), dtype=z_sp.dtype, device=device)
            continue
        rec_idx = torch.nonzero(w_C[:, c] > 0, as_tuple=False).squeeze(-1)
        if rec_idx.numel() == 0:
            w_B[c] = torch.zeros((b_idx.numel(),), dtype=z_sp.dtype, device=device)
            continue
        z_B = z_sp[b_idx]
        q_B = q_R[b_idx, c].clamp_min(1e-6)
        log_qB = torch.log(q_B)
        log_1pqB = torch.log1p(q_B)
        eta_B = eta_dict[c]
        Mb = b_idx.numel()
        w_rec = w_C[rec_idx, c]
        denom_sum = w_rec.sum() + 1e-6
        num_B = torch.zeros((Mb,), dtype=z_sp.dtype, device=device)
        for st in range(0, rec_idx.numel(), chunk_size):
            ed = min(st + chunk_size, rec_idx.numel())
            sub_idx = rec_idx[st:ed]
            z_C = z_sp[sub_idx]
            s0_C_raw = s0[sub_idx, c]
            sim_BC = (z_B @ z_C.T) / tau
            sB_C = torch.logaddexp(s0_C_raw.unsqueeze(0), log_qB.unsqueeze(1) + sim_BC) - log_1pqB.unsqueeze(1)
            V_pos = F.relu((sB_C - s0_C_raw.unsqueeze(0)) - eta_B.unsqueeze(1))
            if top_k_bridge > 0 and Mb > top_k_bridge:
                tk_v, tk_i = torch.topk(V_pos, k=top_k_bridge, dim=0)
                alpha_tk = tk_v / (kappa + tk_v.sum(dim=0, keepdim=True))
                # Scatter-add back to Mb bridges
                w_sub = w_rec[st:ed].unsqueeze(0)
                num_B.scatter_add_(0, tk_i.reshape(-1), (alpha_tk * w_sub).reshape(-1))
            else:
                alpha_BC = V_pos / (kappa + V_pos.sum(dim=0, keepdim=True))
                num_B += (alpha_BC * w_rec[st:ed].unsqueeze(0)).sum(dim=1)
        w_B[c] = q_B * (num_B / denom_sum)

    return dict(
        c0_hat=c0_hat, c_bar_hat=c_bar_hat, q_R=q_R, P_bar=P_bar,
        bridges=bridges, eta=eta_dict, w_C=w_C, w_B=w_B, alpha0_stats=alpha0_stats,
    )


def evaluate_offline(out, val_u: torch.Tensor, sp_gt_all: np.ndarray, u_list: list, sp_offsets: list, novel_names: list, fold: int):
    """Post-hoc offline voxel & superpoint quality evaluation (GT NEVER seen during algorithm)."""
    num_novel = len(novel_names)
    sp_pred_np, _ = export_option_a_sp_labels(
        out, out["c0_hat"], out["q_R"], val_u, out["bridges"], num_novel, tau_bg=0.0
    )

    # 1. Bridge AUROC of eta_c(B) distinguishing false bridges (gt != c) from true bridges (gt == c)
    eta_scores, eta_labels = [], []
    cls_with_B = 0
    cls_with_C = 0
    for c in range(1, num_novel + 1):
        b_idx = out["bridges"][c].cpu().numpy()
        if b_idx.size > 0:
            cls_with_B += 1
            gt_b = sp_gt_all[b_idx]
            known = gt_b >= 0
            if known.any():
                eta_scores.append(out["eta"][c].cpu().numpy()[known])
                eta_labels.append((gt_b[known] != c).astype(np.int32))
        if (out["w_C"][:, c] > 0).any():
            cls_with_C += 1
    if eta_scores:
        auroc = compute_auroc_fast(np.concatenate(eta_scores), np.concatenate(eta_labels))
    else:
        auroc = -1.0

    # 2. Voxel-level precision / recall (overall, B, C_rec, per-class)
    tp = fp = gt_nv_tot = bg_ok = bg_tot = bg_gt_tot = 0
    c_tp = c_fp = b_tp = b_fp = 0
    per_tp = np.zeros(num_novel + 1, dtype=np.int64)
    per_fp = np.zeros(num_novel + 1, dtype=np.int64)
    per_gt = np.zeros(num_novel + 1, dtype=np.int64)

    w_C_any = (out["w_C"][:, 1:].max(dim=1).values > 0).cpu().numpy()

    for idx_s, it in enumerate(u_list):
        off = sp_offsets[idx_s]
        n_sp = it["n_sp"]
        p_sp = sp_pred_np[off:off + n_sp]
        is_c_sp = w_C_any[off:off + n_sp]
        v_sp = it["v_sp"]
        v_p = p_sp[v_sp]
        v_is_c = is_c_sp[v_sp]
        v_gt = it["v_gt"]

        valid = v_gt >= 0
        v_p = v_p[valid]; v_gt = v_gt[valid]; v_is_c = v_is_c[valid]
        gt_nv_tot += int((v_gt > 0).sum())
        bg_gt_tot += int((v_gt == 0).sum())
        m_nv = v_p > 0
        m_bg = v_p == 0
        tp += int(((v_p == v_gt) & m_nv).sum())
        fp += int(((v_p != v_gt) & m_nv).sum())
        bg_tot += int(m_bg.sum())
        bg_ok += int(((v_gt == 0) & m_bg).sum())

        m_c = m_nv & v_is_c
        m_b = m_nv & (~v_is_c)
        c_tp += int(((v_p == v_gt) & m_c).sum()); c_fp += int(((v_p != v_gt) & m_c).sum())
        b_tp += int(((v_p == v_gt) & m_b).sum()); b_fp += int(((v_p != v_gt) & m_b).sum())

        for c in range(1, num_novel + 1):
            per_gt[c] += int((v_gt == c).sum())
            mc = v_p == c
            if mc.any():
                per_tp[c] += int((v_gt[mc] == c).sum())
                per_fp[c] += int((v_gt[mc] != c).sum())

    all_prec = 100.0 * tp / max(tp + fp, 1)
    all_rec = 100.0 * tp / max(gt_nv_tot, 1)
    all_f1 = 2.0 * all_prec * all_rec / max(all_prec + all_rec, 1e-6)
    c_prec = 100.0 * c_tp / max(c_tp + c_fp, 1)
    c_rec = 100.0 * c_tp / max(gt_nv_tot, 1)
    b_prec = 100.0 * b_tp / max(b_tp + b_fp, 1)
    bg_prec = 100.0 * bg_ok / max(bg_tot, 1)
    bg_pass = 100.0 * bg_tot / max(bg_gt_tot, 1)
    mean_a0 = float(np.mean(list(out["alpha0_stats"].values())))
    active_nv = int(sum(1 for c in range(1, num_novel + 1) if (per_tp[c] + per_fp[c]) > 0))

    per_cls = {}
    for c in range(1, num_novel + 1):
        nm = novel_names[c - 1]
        p_c = 100.0 * per_tp[c] / max(per_tp[c] + per_fp[c], 1)
        r_c = 100.0 * per_tp[c] / max(per_gt[c], 1)
        per_cls[nm] = dict(prec=round(p_c, 1), rec=round(r_c, 1), pred_k=int((per_tp[c] + per_fp[c]) // 1000))

    # Key bottleneck trackers
    if fold == 0:
        key_str = "chairR=%.1f bedR=%.1f doorK=%d bookK=%d bathP=%.1f" % (
            per_cls["chair"]["rec"], per_cls["bed"]["rec"],
            per_cls["door"]["pred_k"], per_cls["bookshelf"]["pred_k"], per_cls["bathtub"]["prec"])
    else:
        rare4 = ["refrigerator", "shower curtain", "toilet", "sink"]
        r4_p = np.mean([per_cls[x]["prec"] for x in rare4])
        r4_r = np.mean([per_cls[x]["rec"] for x in rare4])
        key_str = "wallR=%.1f tabR=%.1f winR=%.1f r4P=%.1f r4R=%.1f" % (
            per_cls["wall"]["rec"], per_cls["table"]["rec"], per_cls["window"]["rec"], r4_p, r4_r)

    return dict(
        eta_auroc=round(auroc, 4),
        all_prec=round(all_prec, 2), all_rec=round(all_rec, 2), all_f1=round(all_f1, 2),
        b_prec=round(b_prec, 2), c_prec=round(c_prec, 2), c_rec=round(c_rec, 2),
        bg_prec=round(bg_prec, 2), bg_pass=round(bg_pass, 2),
        mean_a0=round(mean_a0, 3), cls_B=cls_with_B, cls_C=cls_with_C, active_nv=active_nv,
        key_str=key_str, per_cls=per_cls,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, choices=[0, 1])
    ap.add_argument("--layer", default="dec0", choices=["dec0", "dec0_dec2"])
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--splits-dir", default="/6TB/jh/ws_local/code/3D_OCSB_v2/ws_ss_fs3d/splits_s1")
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 5])
    ap.add_argument("--split-id", type=int, default=0)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--prep-cache", default="", help="Optional .pt path to cache precomputed D_base protos & sp features")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    cfgs = {}
    all_adapt = set()
    for k in args.shots:
        jp = os.path.join(args.splits_dir, f"scannet20_s1_f{args.fold}_k{k}.json")
        c = json.load(open(jp, "r", encoding="utf-8"))
        cfgs[k] = c
        sp = c["splits"][args.split_id]
        for sc in sp["unlabeled_all_scans"]: all_adapt.add(sc)
        for it in sp["support"]: all_adapt.add(it["scene_id"])

    cfg0 = cfgs[args.shots[0]]
    novel_ids = cfg0["novel_ids"]
    novel_names = cfg0["novel_names"]
    base_ids = cfg0["base_ids"]
    num_novel = len(novel_ids)

    if args.prep_cache and os.path.exists(args.prep_cache):
        ck = torch.load(args.prep_cache, map_location="cpu", weights_only=False)
        P_base10 = ck["P_base10"].to(device)
        P_base30 = ck["P_base30"].to(device)
        sp_cache = ck["sp_cache"]
        sup_pack = ck["sup_pack"]
        u_light_map = ck["u_light_map"]
        print(f"[CACHE_HIT] Loaded {args.prep_cache} in {time.time()-t0:.1f}s", flush=True)
    else:
        # 1. Zero-leakage D_base prototypes
        P_base10, P_base30, base_scans = build_base_bg_prototypes(
            args.cache_dir, cfg0["d_base_rooms"], base_ids, args.layer, device, workers=args.workers
        )
        assert len(base_scans & all_adapt) == 0, "PROTOCOL VIOLATION: D_base overlaps D_adapt!"

        # 2. Preload D_adapt scenes once
        print(f"[PRELOAD] Fold-{args.fold} {args.layer}: loading {len(all_adapt)} D_adapt scenes...", flush=True)
        tasks = [(sc, args.cache_dir, novel_ids, args.layer) for sc in sorted(all_adapt)]
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            mem_map = dict(ex.map(load_adapt_scene, tasks))
        print(f"[LOADED] {len(mem_map)} D_adapt scenes in {time.time()-t0:.1f}s", flush=True)

        sp_cache = {}
        u_light_map = {}
        with torch.no_grad():
            for sc, it in mem_map.items():
                h_t = torch.from_numpy(it["h_vox"].astype(np.float32)).to(device)
                z_v = project_voxels(h_t, None)
                v_sp_t = torch.from_numpy(it["v_sp"].astype(np.int64)).to(device)
                z_sp, valid, _ = pool_superpoints_eq1(z_v, v_sp_t, it["n_sp"])
                sp_cache[sc] = (z_sp.cpu(), valid.cpu())
                u_light_map[sc] = dict(n_sp=it["n_sp"], v_sp=it["v_sp"], v_gt=it["v_gt"], sp_gt=it["sp_gt"])

        sup_pack = {}
        for k in args.shots:
            sp = cfgs[k]["splits"][args.split_id]
            by_sc = {}
            for it in sp["support"]:
                by_sc.setdefault(it["scene_id"], []).append(it)
            z_sup_list, y_sup_list, r_sup_list, vsp_sup_list, nsp_sup_list = [], [], [], [], []
            with torch.no_grad():
                for sc, items in by_sc.items():
                    it_sc = mem_map[sc]
                    v_raw = it_sc["v_raw"]; v_inst = it_sc["v_inst"]; v_gt = it_sc["v_gt"]
                    sup_lbl = np.full(it_sc["n_vox"], -1, dtype=np.int32)
                    sup_lbl[v_gt == 0] = 0
                    for s_it in items:
                        cid, iid, n_idx = s_it["orig_class_id"], s_it["instance_id"], s_it["novel_idx"]
                        m = ((v_raw == cid) & (v_inst == iid)) if iid >= 0 else (v_raw == cid)
                        sup_lbl[m] = n_idx
                    h_t = torch.from_numpy(it_sc["h_vox"].astype(np.float32)).to(device)
                    z_sup_list.append(project_voxels(h_t, None))
                    y_sup_list.append(torch.from_numpy(sup_lbl).to(device))
                    r_sup_list.append(torch.from_numpy(v_raw.astype(np.int32)).to(device))
                    vsp_sup_list.append(torch.from_numpy(it_sc["v_sp"].astype(np.int64)).to(device))
                    nsp_sup_list.append(it_sc["n_sp"])
                p_s = compute_support_prototypes_eq2(z_sup_list, y_sup_list, num_novel + 1, device)
                neg_c = build_support_negative_controls_eq8(
                    z_sup_list, y_sup_list, r_sup_list, vsp_sup_list, nsp_sup_list, num_novel
                )
            sup_pack[k] = dict(p_s=p_s.cpu(), neg_controls={c: v.cpu() for c, v in neg_c.items()})

        if args.prep_cache:
            os.makedirs(os.path.dirname(args.prep_cache), exist_ok=True)
            torch.save(dict(
                P_base10=P_base10.cpu(), P_base30=P_base30.cpu(),
                sp_cache=sp_cache, sup_pack=sup_pack, u_light_map=u_light_map,
            ), args.prep_cache)
            print(f"[CACHE_SAVED] {args.prep_cache}", flush=True)
        del mem_map

    all_results = {}
    for k in args.shots:
        sp = cfgs[k]["splits"][args.split_id]
        p_s = sup_pack[k]["p_s"].to(device)
        p_bg1 = p_s[0:1]
        p_fg = p_s[1:]
        neg_controls = {c: v.to(device) for c, v in sup_pack[k]["neg_controls"].items()}

        u_scans = sp["unlabeled_all_scans"]
        u_list = [u_light_map[sc] for sc in u_scans]
        z_u_list, val_u_list, gt_u_list, sp_offsets = [], [], [], []
        cur = 0
        for sc in u_scans:
            z_sc, v_sc = sp_cache[sc]
            z_u_list.append(z_sc); val_u_list.append(v_sc)
            gt_u_list.append(u_light_map[sc]["sp_gt"])
            sp_offsets.append(cur); cur += u_light_map[sc]["n_sp"]
        z_u = torch.cat(z_u_list, dim=0).to(device)
        val_u = torch.cat(val_u_list, dim=0).to(device)
        sp_gt_all = np.concatenate(gt_u_list, axis=0)

        configs = [
            # (name, p_bg, top_k_neg, neg_quantile, top_k_bridge)
            ("0_v1_base",           p_bg1,     0, 0.0,   0),
            ("1_v1_topK32",         p_bg1,    32, 0.0,   0),
            ("2_bg10",              P_base10,  0, 0.0,   0),
            ("3_bg30",              P_base30,  0, 0.0,   0),
            ("4a_bg30_topK16",      P_base30, 16, 0.0,   0),
            ("4b_bg30_topK32",      P_base30, 32, 0.0,   0),
            ("4c_bg30_topK64",      P_base30, 64, 0.0,   0),
            ("5a_bg30_k32_q95",     P_base30, 32, 0.95,  0),
            ("5b_bg30_k32_q98",     P_base30, 32, 0.98,  0),
            ("5c_bg30_k32_q99",     P_base30, 32, 0.99,  0),
            ("5d_bg30_k32_q995",    P_base30, 32, 0.995, 0),
            ("5e_bg30_k32_q999",    P_base30, 32, 0.999, 0),
            ("6a_bg30_k32_q99_kb16",P_base30, 32, 0.99,  16),
            ("6b_bg30_k32_q995_kb8",P_base30, 32, 0.995,  8),
            ("6c_bg30_k32_q995_kb16",P_base30,32, 0.995, 16),
            ("6d_bg30_k32_q995_kb32",P_base30,32, 0.995, 32),
        ]

        print(f"\n=== FOLD-{args.fold} {args.layer} {k}-shot (U_sp={z_u.shape[0]}) ===", flush=True)
        shot_res = {}
        for cname, pbg, tkn, nq, tkb in configs:
            out = run_v2_config(
                z_u, val_u, p_fg, pbg, neg_controls,
                tau=0.15, kappa=1.0, top_k_neg=tkn, neg_quantile=nq, top_k_bridge=tkb,
            )
            ev = evaluate_offline(out, val_u, sp_gt_all, u_list, sp_offsets, novel_names, args.fold)
            shot_res[cname] = ev
            print(
                f"  {cname:22s} | AUC={ev['eta_auroc']:.3f} AllP={ev['all_prec']:5.1f} AllR={ev['all_rec']:5.1f} "
                f"F1={ev['all_f1']:5.1f} CP={ev['c_prec']:5.1f} CR={ev['c_rec']:4.1f} BgP={ev['bg_prec']:5.1f} "
                f"Bg%={ev['bg_pass']:4.1f} a0={ev['mean_a0']:.2f} cls={ev['active_nv']:2d}/10 | {ev['key_str']}",
                flush=True,
            )
        all_results[f"k{k}"] = shot_res
        del z_u, val_u
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(dict(fold=args.fold, layer=args.layer, split_id=args.split_id, results=all_results), f, indent=2)
    print(f"[SAVED] {args.out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
