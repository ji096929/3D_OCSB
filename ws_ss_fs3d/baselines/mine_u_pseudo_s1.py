"""Stage 2: Offline U=ALL Pseudo-Label Mining & Check 2A Quality Audit (Scheme-1).

Streams voxel features per room (low RAM even on ~685 U scans) and exports compact
voxel-level pseudo-label banks (pred int8, weight uint8) for 5 methods:
    1. point_conf     (Point-level high-confidence self-training)
    2. attmpti_3d     (CVPR'21 adapted: multi-prototype + transductive kNN graph LP)
    3. gfsvl_3d       (CVPR'25 VLM-free adaptation: Prototype Selection + Adaptive Infilling)
    4. scope_adapted  (CVPR'26 adapted without Base GT masks: Instance Prototype Bank retrieval)
    5. dual_bridge    (Ours v1: Cross-room OASB+CSR Feature-Bridge + 3D Spatial-Bridge)

Also prints full Check 2A pseudo-label Purity (Prec%) and Recall (Rec%) inside U=ALL
(ground-truth labels in U are NEVER used during mining; used ONLY for post-hoc audit).
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import torch
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from ws_ss_fs3d.core.eval import map_raw_to_novel_labels
from ws_ss_fs3d.baselines.baseline_utils import (
    load_raw_labels,
    get_layer_feat,
    load_support_voxels,
    train_balanced_head,
    predict_probs,
    fast_kmeans,
)


def load_u_superpoints_light(cache_dir: str, u_scenes: list, novel_ids: list, layer: str):
    """Loads superpoint features/graphs + voxel-to-sp mapping (NO voxel features in RAM -> <1 GB)."""
    items = []
    for sc in u_scenes:
        npz = np.load(os.path.join(cache_dir, "train", f"{sc}.npz"))
        sp_feat = get_layer_feat(npz, layer, is_sp=True)
        inv = npz["inverse_idx"]
        sp_ids_full = npz["sp_ids"]
        n_vox = int(inv.max()) + 1
        # Map each voxel to one representative full-res point's superpoint & GT
        first_idx = np.zeros(n_vox, dtype=np.int32)
        first_idx[inv] = np.arange(inv.shape[0], dtype=np.int32)
        v_sp_ids = sp_ids_full[first_idx].astype(np.int32)

        # Post-hoc Check 2A GT ONLY (never read by miners!)
        raw_seg, _ = load_raw_labels("scannet20", "train", sc)
        full_gt = map_raw_to_novel_labels(raw_seg, novel_ids)
        v_gt = full_gt[first_idx].astype(np.int16)

        items.append(dict(
            scene_id=sc,
            n_vox=n_vox,
            sp_feat=sp_feat,
            sp_sizes=npz["sp_sizes"].astype(np.int32),
            v_sp_ids=v_sp_ids,
            v_gt=v_gt,
            edge_src=npz["edge_src"].astype(np.int32),
            edge_dst=npz["edge_dst"].astype(np.int32),
            edge_contact=npz["edge_contact"].astype(np.int32),
            edge_normal_cos=npz["edge_normal_cos"].astype(np.float32),
        ))
    return items


def audit_voxel_bank(u_items: list, preds: dict):
    tp = fp = tot_gt = pred_bg_ok = pred_bg_tot = 0
    per_cls_tp = {}
    per_cls_gt = {}
    for it in u_items:
        sc = it["scene_id"]
        v_gt = it["v_gt"]
        v_p = preds[sc][0]
        m_nv = v_p > 0
        m_bg = v_p == 0
        tot_gt += int((v_gt > 0).sum())
        tp += int(((v_p == v_gt) & m_nv).sum())
        fp += int(((v_p != v_gt) & m_nv).sum())
        pred_bg_tot += int(m_bg.sum())
        pred_bg_ok += int(((v_gt == 0) & m_bg).sum())
        for c in np.unique(v_gt[v_gt > 0]):
            c = int(c)
            per_cls_gt[c] = per_cls_gt.get(c, 0) + int((v_gt == c).sum())
            per_cls_tp[c] = per_cls_tp.get(c, 0) + int(((v_p == c) & (v_gt == c)).sum())
    prec = 100.0 * tp / max(tp + fp, 1)
    rec = 100.0 * tp / max(tot_gt, 1)
    bg_prec = 100.0 * pred_bg_ok / max(pred_bg_tot, 1)
    active_cls = sum(1 for c, v in per_cls_tp.items() if v > 0)
    return dict(
        prec=round(prec, 2),
        rec=round(rec, 2),
        bg_prec=round(bg_prec, 2),
        nv_pts=int(tp + fp),
        bg_pts=int(pred_bg_tot),
        active_cls=int(active_cls),
    )


def save_bank(out_path: str, preds: dict):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = {}
    for sc, (p, w) in preds.items():
        payload[f"{sc}__p"] = p.astype(np.int8)
        payload[f"{sc}__w"] = np.clip(np.round(w * 255.0), 0, 255).astype(np.uint8)
    tmp_path = out_path + ".tmp.npz"
    np.savez(tmp_path, **payload)
    os.chmod(tmp_path, 0o644)
    os.replace(tmp_path, out_path)


def mine_point_conf(head_s, cache_dir: str, u_items: list, layer: str, device, tau_nv: float = 0.75, tau_bg: float = 0.85):
    preds = {}
    for it in u_items:
        sc = it["scene_id"]
        npz = np.load(os.path.join(cache_dir, "train", f"{sc}.npz"))
        vf = get_layer_feat(npz, layer, is_sp=False)
        vp = predict_probs(head_s, vf, device)
        v_pred = vp.argmax(axis=1)
        v_conf = vp.max(axis=1)
        out_p = np.full(vf.shape[0], -1, dtype=np.int8)
        out_w = np.zeros(vf.shape[0], dtype=np.float32)
        m_nv = (v_pred > 0) & (v_conf >= tau_nv)
        m_bg = (v_pred == 0) & (v_conf >= tau_bg)
        out_p[m_nv] = v_pred[m_nv].astype(np.int8)
        out_w[m_nv] = v_conf[m_nv]
        out_p[m_bg] = 0
        out_w[m_bg] = v_conf[m_bg]
        preds[sc] = (out_p, out_w)
    return preds


def mine_attmpti_3d(s_x, s_y, u_items: list, num_novel: int, device, n_sub_fg: int = 5, n_sub_bg: int = 16, k_nn: int = 10, alpha: float = 0.8):
    """Faithful attMPTI-3D: per-room transductive kNN graph LP over (S multi-prototypes + room superpoints)."""
    num_classes = num_novel + 1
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
    p_feat = np.concatenate(proto_feats, axis=0)
    p_lbl = np.concatenate(proto_lbls, axis=0)
    n_p = p_feat.shape[0]
    P_t = torch.from_numpy(p_feat).to(device)

    Y_p = torch.zeros((n_p, num_classes), dtype=torch.float32, device=device)
    for i in range(n_p):
        Y_p[i, p_lbl[i]] = 1.0  # Original attMPTI one-hot prototype initialization (16 bg vs 5 per novel)

    preds = {}
    for it in u_items:
        sp_f = it["sp_feat"]
        n_sp = sp_f.shape[0]
        n_tot = n_p + n_sp
        X = torch.cat([P_t, torch.from_numpy(sp_f).to(device)], dim=0)  # (n_tot, D)
        sim = X @ X.T
        sim.fill_diagonal_(-1e9)
        k_eff = min(k_nn, n_tot - 1)
        topv, topi = torch.topk(sim, k=k_eff, dim=1)
        w = torch.exp((topv - 1.0) * 10.0)
        W = torch.zeros((n_tot, n_tot), dtype=torch.float32, device=device)
        W.scatter_(1, topi, w)
        W = 0.5 * (W + W.T)
        deg = W.sum(dim=1).clamp_min(1e-8)
        d_inv_sqrt = deg.rsqrt()
        S_mat = (d_inv_sqrt[:, None] * W) * d_inv_sqrt[None, :]

        Y = torch.zeros((n_tot, num_classes), dtype=torch.float32, device=device)
        Y[:n_p] = Y_p
        F_mat = Y.clone()
        for _ in range(25):
            F_mat = alpha * (S_mat @ F_mat) + (1.0 - alpha) * Y

        u_scores = F_mat[n_p:]
        u_probs = u_scores / u_scores.sum(dim=1, keepdim=True).clamp_min(1e-8)
        rc, rp = u_probs.max(dim=1)
        rp_np = rp.cpu().numpy()
        rc_np = rc.cpu().numpy()

        v_sp = it["v_sp_ids"]
        vp = rp_np[v_sp]
        vc = rc_np[v_sp]
        out_p = np.full(it["n_vox"], -1, dtype=np.int8)
        out_w = np.zeros(it["n_vox"], dtype=np.float32)
        m_nv = (vp > 0) & (vc >= 0.65)
        m_bg = (vp == 0) & (vc >= 0.60)
        out_p[m_nv] = vp[m_nv].astype(np.int8)
        out_w[m_nv] = vc[m_nv]
        out_p[m_bg] = 0
        out_w[m_bg] = vc[m_bg]
        preds[it["scene_id"]] = (out_p, out_w)
    return preds


def mine_gfsvl_3d(s_x, s_y, cache_dir: str, u_items: list, num_novel: int, layer: str, device, ps_q: float = 0.15, ai_cos: float = 0.55):
    nv_protos = np.zeros((num_novel, s_x.shape[1]), dtype=np.float32)
    for c in range(1, num_novel + 1):
        m = s_y == c
        if m.any():
            p = s_x[m].mean(axis=0)
            nv_protos[c - 1] = p / max(np.linalg.norm(p), 1e-6)
    bg_pts = s_x[s_y == 0]
    if bg_pts.shape[0] > 4000:
        bg_pts = bg_pts[np.random.default_rng(0).choice(bg_pts.shape[0], 4000, replace=False)]
    bg_protos = fast_kmeans(bg_pts, min(16, bg_pts.shape[0]), seed=0)

    P_nv = torch.from_numpy(nv_protos).to(device)
    P_bg = torch.from_numpy(bg_protos).to(device)

    # Pass 1: Prototype Selection (PS) streaming
    refined_sum = np.zeros_like(nv_protos)
    refined_cnt = np.zeros(num_novel, dtype=np.int64)
    for it in u_items:
        sc = it["scene_id"]
        npz = np.load(os.path.join(cache_dir, "train", f"{sc}.npz"))
        vf = get_layer_feat(npz, layer, is_sp=False)
        V = torch.from_numpy(vf).to(device)
        s_nv = (V @ P_nv.T).cpu().numpy()
        s_bg = (V @ P_bg.T).max(dim=1).values.cpu().numpy()
        best_c = s_nv.argmax(axis=1)
        best_v = s_nv.max(axis=1)
        ps_mask = ((best_v - s_bg) > 0.05) & (best_v > 0.55)
        for c in range(num_novel):
            mc = ps_mask & (best_c == c)
            if mc.any():
                thr = np.quantile(best_v[mc], max(0.0, 1.0 - ps_q))
                m_top = mc & (best_v >= thr)
                refined_sum[c] += vf[m_top].sum(axis=0)
                refined_cnt[c] += int(m_top.sum())

    ref_protos = nv_protos.copy()
    for c in range(num_novel):
        if refined_cnt[c] > 0:
            u_p = refined_sum[c] / refined_cnt[c]
            u_p = u_p / max(np.linalg.norm(u_p), 1e-6)
            blend = 0.5 * nv_protos[c] + 0.5 * u_p
            ref_protos[c] = blend / max(np.linalg.norm(blend), 1e-6)
    P_ref = torch.from_numpy(ref_protos).to(device)

    # Pass 2: Adaptive Infilling (AI) streaming
    preds = {}
    for it in u_items:
        sc = it["scene_id"]
        npz = np.load(os.path.join(cache_dir, "train", f"{sc}.npz"))
        vf = get_layer_feat(npz, layer, is_sp=False)
        V = torch.from_numpy(vf).to(device)
        s_nv1 = (V @ P_nv.T).cpu().numpy()
        s_bg = (V @ P_bg.T).max(dim=1).values.cpu().numpy()
        best_c1 = s_nv1.argmax(axis=1) + 1
        best_v1 = s_nv1.max(axis=1)
        ps_mask = ((best_v1 - s_bg) > 0.05) & (best_v1 > 0.55)

        s_nv2 = (V @ P_ref.T).cpu().numpy()
        best_c2 = s_nv2.argmax(axis=1) + 1
        best_v2 = s_nv2.max(axis=1)
        margin2 = best_v2 - s_bg

        m_ai = (~ps_mask) & (margin2 > 0.02) & (best_v2 >= ai_cos)
        m_nv = ps_mask | m_ai
        m_bg = (~m_nv) & (s_bg >= 0.72) & (margin2 < -0.15)
        out_p = np.full(vf.shape[0], -1, dtype=np.int8)
        out_w = np.zeros(vf.shape[0], dtype=np.float32)
        out_p[m_ai] = best_c2[m_ai].astype(np.int8)
        out_w[m_ai] = 0.6
        out_p[ps_mask] = best_c1[ps_mask].astype(np.int8)
        out_w[ps_mask] = 1.0
        out_p[m_bg] = 0
        out_w[m_bg] = 0.8
        preds[sc] = (out_p, out_w)
    return preds


def mine_scope_adapted(head_s, s_protos, u_items: list, num_novel: int, device, k_ipb: int = 30):
    """SCOPE (CVPR'26) adapted to Scheme-1 (no Base GT masks in U):
    1. Groups confident foreground superpoints into intra-room connected components (pseudo-instances).
    2. Builds per-class Instance Prototype Bank (IPB) + Bg prototype bank from U.
    3. Retrieves matching superpoints via max-prototype IPB similarity vs Bg/competing margin.
    """
    sp_feat_all, sp_prob_all = [], []
    offsets = [0]
    for it in u_items:
        sp_f = it["sp_feat"]
        sp_p = predict_probs(head_s, sp_f, device)
        sp_feat_all.append(sp_f)
        sp_prob_all.append(sp_p)
        offsets.append(offsets[-1] + sp_f.shape[0])

    sp_feat = np.concatenate(sp_feat_all, axis=0)
    sp_prob = np.concatenate(sp_prob_all, axis=0)
    S_tot = sp_feat.shape[0]

    # Step 1: Mine intra-room pseudo-instance prototypes per class
    cand_insts = {c: [] for c in range(1, num_novel + 1)}
    bg_pool = []
    for r_i, it in enumerate(u_items):
        off = offsets[r_i]
        n_sp = it["sp_feat"].shape[0]
        rf = it["sp_feat"]
        rp = sp_prob[off:off + n_sp]
        rsz = it["sp_sizes"].astype(np.float32)
        rpred = rp.argmax(axis=1)
        rconf = rp.max(axis=1)

        m_bg = (rpred == 0) & (rconf >= 0.85)
        if m_bg.any():
            bg_pool.append(rf[m_bg])

        src, dst = it["edge_src"], it["edge_dst"]
        for c in range(1, num_novel + 1):
            mc = (rpred == c) & (rconf >= 0.65)
            idx_c = np.nonzero(mc)[0]
            if idx_c.size == 0:
                continue
            # Connected components on spatial adjacency among class-c superpoints
            if src.size > 0 and idx_c.size > 1:
                keep_e = mc[src] & mc[dst]
                if keep_e.any():
                    adj = csr_matrix((np.ones(keep_e.sum(), dtype=np.float32), (src[keep_e], dst[keep_e])), shape=(n_sp, n_sp))
                    _, comp = connected_components(adj, directed=False)
                else:
                    comp = np.arange(n_sp)
            else:
                comp = np.arange(n_sp)
            for cid in np.unique(comp[idx_c]):
                nodes = idx_c[comp[idx_c] == cid]
                w = rsz[nodes]
                pf = (rf[nodes] * w[:, None]).sum(axis=0)
                pf = pf / max(np.linalg.norm(pf), 1e-6)
                score = float(rp[nodes, c].mean())
                cand_insts[c].append((score, pf))

    # Build IPB per class (support prototype + up to k_ipb diverse mined instance prototypes)
    ipb_nv = []
    ipb_nv_cls = []
    for c in range(1, num_novel + 1):
        bank = [s_protos[c]]
        cands = sorted(cand_insts[c], key=lambda x: -x[0])
        if cands:
            feats = np.stack([x[1] for x in cands[:200]], axis=0)
            if feats.shape[0] > k_ipb:
                feats = fast_kmeans(feats, k_ipb, seed=42 + c)
            bank.append(feats)
        arr = np.vstack(bank).astype(np.float32)
        ipb_nv.append(arr)
        ipb_nv_cls.append(np.full(arr.shape[0], c, dtype=np.int32))
    P_nv = torch.from_numpy(np.concatenate(ipb_nv, axis=0)).to(device)
    P_nv_cls = np.concatenate(ipb_nv_cls, axis=0)

    if bg_pool:
        bg_all = np.concatenate(bg_pool, axis=0)
        if bg_all.shape[0] > 8000:
            bg_all = bg_all[np.random.default_rng(0).choice(bg_all.shape[0], 8000, replace=False)]
        P_bg_np = fast_kmeans(bg_all, min(32, bg_all.shape[0]), seed=0)
    else:
        P_bg_np = s_protos[0:1]
    P_bg = torch.from_numpy(P_bg_np).to(device)

    # Step 2: Retrieve superpoints across U=ALL via max-prototype IPB similarity
    cls_max_sim = np.full((S_tot, num_novel), -1.0, dtype=np.float32)
    bg_max_sim = np.full(S_tot, -1.0, dtype=np.float32)
    bs = 16384
    for st in range(0, S_tot, bs):
        ed = min(st + bs, S_tot)
        X = torch.from_numpy(sp_feat[st:ed]).to(device)
        sn = (X @ P_nv.T).cpu().numpy()
        sb = (X @ P_bg.T).max(dim=1).values.cpu().numpy()
        bg_max_sim[st:ed] = sb
        for c in range(1, num_novel + 1):
            cls_max_sim[st:ed, c - 1] = sn[:, P_nv_cls == c].max(axis=1)

    best_c = cls_max_sim.argmax(axis=1) + 1
    best_v = cls_max_sim.max(axis=1)
    part = np.partition(cls_max_sim, -2, axis=1)
    second_nv = part[:, -2]
    margin_nv = best_v - np.maximum(bg_max_sim, second_nv)

    sp_lbl = np.full(S_tot, -1, dtype=np.int8)
    sp_w = np.zeros(S_tot, dtype=np.float32)
    m_nv = (best_v >= 0.62) & (margin_nv >= 0.06) & (sp_prob[:, 0] < 0.75)
    m_bg = (~m_nv) & ((bg_max_sim - best_v) >= 0.08) & (sp_prob[:, 0] >= 0.70)
    sp_lbl[m_nv] = best_c[m_nv].astype(np.int8)
    sp_w[m_nv] = np.clip(best_v[m_nv], 0.5, 1.0)
    sp_lbl[m_bg] = 0
    sp_w[m_bg] = 0.8

    preds = {}
    for r_i, it in enumerate(u_items):
        off = offsets[r_i]
        n_sp = it["sp_feat"].shape[0]
        v_sp = it["v_sp_ids"]
        preds[it["scene_id"]] = (sp_lbl[off:off + n_sp][v_sp], sp_w[off:off + n_sp][v_sp])
    return preds


def mine_dual_bridge(head_s, s_protos, u_items: list, num_novel: int, device, tau_seed: float = 0.75, tau_bg: float = 0.85):
    """Ours v1: Cross-Room Feature-Bridge (OASB+CSR) + Intra-Room 3D Spatial-Bridge."""
    sp_feat_all, sp_prob_all = [], []
    offsets = [0]
    for it in u_items:
        sp_f = it["sp_feat"]
        sp_p = predict_probs(head_s, sp_f, device)
        sp_feat_all.append(sp_f)
        sp_prob_all.append(sp_p)
        offsets.append(offsets[-1] + sp_f.shape[0])

    sp_feat = np.concatenate(sp_feat_all, axis=0)
    sp_prob = np.concatenate(sp_prob_all, axis=0)
    S_tot = sp_feat.shape[0]

    sp_pred = sp_prob.argmax(axis=1)
    sp_nv_max = sp_prob[:, 1:].max(axis=1)
    is_seed = (sp_pred > 0) & (sp_nv_max >= tau_seed)
    seed_lbl = np.where(is_seed, sp_pred, 0)
    is_conf_bg = (sp_pred == 0) & (sp_prob[:, 0] >= tau_bg)

    # 1. Cross-room Feature-Bridge (OASB + CSR negative-control risk eta_c(B))
    feat_score = np.zeros((S_tot, num_novel), dtype=np.float32)
    sim_to_s = sp_feat @ s_protos.T
    X_sp = torch.from_numpy(sp_feat).to(device)
    for c in range(1, num_novel + 1):
        b_idx = np.nonzero(seed_lbl == c)[0]
        if b_idx.size == 0:
            continue
        if b_idx.size > 40:
            b_idx = b_idx[np.argsort(sp_prob[b_idx, c])[::-1][:40]]
        comp_cols = [j for j in range(num_novel + 1) if j != c]
        eta_b = sim_to_s[b_idx][:, comp_cols].max(axis=1)
        pos_b = sim_to_s[b_idx, c]
        margin_b = np.clip(pos_b - eta_b, -0.5, 1.0)
        w_b = sp_prob[b_idx, c] * np.exp(2.0 * margin_b)
        w_b = w_b / max(w_b.max(), 1e-6)
        B_t = torch.from_numpy(sp_feat[b_idx]).to(device)
        W_t = torch.from_numpy(w_b.astype(np.float32)).to(device)
        best_bc = np.zeros(S_tot, dtype=np.float32)
        for st in range(0, S_tot, 32768):
            ed = min(st + 32768, S_tot)
            sim_bc = X_sp[st:ed] @ B_t.T
            best_bc[st:ed] = (sim_bc * W_t[None, :]).max(dim=1).values.cpu().numpy()
        feat_score[:, c - 1] = best_bc - 0.5 * sp_prob[:, 0]
    del X_sp
    torch.cuda.empty_cache()

    feat_best_val = feat_score.max(axis=1)
    feat_best_cls = feat_score.argmax(axis=1) + 1
    part_f = np.partition(feat_score, -2, axis=1)
    feat_margin = feat_best_val - part_f[:, -2]
    is_c_feat = (~is_seed) & (~is_conf_bg) & (sp_prob[:, 0] < 0.70) & (feat_best_val >= 0.58) & (feat_margin >= 0.08)

    # 2. Intra-room 3D Spatial-Bridge (2-hop E_spatial propagation with feature+normal+contact gate)
    spat_score = np.zeros((S_tot, num_novel), dtype=np.float32)
    for r_i, it in enumerate(u_items):
        off = offsets[r_i]
        n_sp = it["sp_feat"].shape[0]
        r_seed = seed_lbl[off:off + n_sp]
        r_prob = sp_prob[off:off + n_sp]
        r_feat = it["sp_feat"]
        src, dst = it["edge_src"], it["edge_dst"]
        if src.size == 0:
            continue
        ncos = np.clip(it["edge_normal_cos"], 0.0, 1.0)
        cnt_w = np.minimum(it["edge_contact"].astype(np.float32) / 10.0, 1.0)
        f_sim = np.clip((r_feat[src] * r_feat[dst]).sum(axis=1), 0.0, 1.0)
        edge_w = np.where(f_sim >= 0.55, f_sim * (0.4 + 0.6 * ncos) * (0.5 + 0.5 * cnt_w), 0.0)

        cur = np.zeros((n_sp, num_novel), dtype=np.float32)
        for c in range(1, num_novel + 1):
            m = r_seed == c
            if m.any():
                cur[m, c - 1] = r_prob[m, c]
        for hop in range(2):
            decay = 0.85 if hop == 0 else 0.60
            prop = np.zeros_like(cur)
            np.maximum.at(prop, dst, cur[src] * (edge_w[:, None] * decay))
            cur = np.maximum(cur, prop)
        spat_score[off:off + n_sp] = cur

    spat_best_val = spat_score.max(axis=1)
    spat_best_cls = spat_score.argmax(axis=1) + 1
    is_c_spat = (~is_seed) & (~is_conf_bg) & (sp_prob[:, 0] < 0.70) & (spat_best_val >= 0.42)

    # Combine with explicit confidence weights: Seed(1.0) > Spatial(0.85) > Feature(0.75) > ConfBg(0.80)
    def build_voxel_preds(sp_p_arr, sp_w_arr):
        out = {}
        for r_i, it in enumerate(u_items):
            off = offsets[r_i]
            n_sp = it["sp_feat"].shape[0]
            v_sp = it["v_sp_ids"]
            out[it["scene_id"]] = (sp_p_arr[off:off + n_sp][v_sp], sp_w_arr[off:off + n_sp][v_sp])
        return out

    # Also build diagnostic sub-banks for feat_bridge & spat_bridge
    p_feat = np.full(S_tot, -1, dtype=np.int8); w_feat = np.zeros(S_tot, dtype=np.float32)
    p_feat[is_conf_bg] = 0; w_feat[is_conf_bg] = 0.80
    p_feat[is_c_feat] = feat_best_cls[is_c_feat].astype(np.int8); w_feat[is_c_feat] = 0.75
    p_feat[is_seed] = seed_lbl[is_seed].astype(np.int8); w_feat[is_seed] = 1.0

    p_spat = np.full(S_tot, -1, dtype=np.int8); w_spat = np.zeros(S_tot, dtype=np.float32)
    p_spat[is_conf_bg] = 0; w_spat[is_conf_bg] = 0.80
    p_spat[is_c_spat] = spat_best_cls[is_c_spat].astype(np.int8); w_spat[is_c_spat] = 0.85
    p_spat[is_seed] = seed_lbl[is_seed].astype(np.int8); w_spat[is_seed] = 1.0

    p_dual = np.full(S_tot, -1, dtype=np.int8); w_dual = np.zeros(S_tot, dtype=np.float32)
    p_dual[is_conf_bg] = 0; w_dual[is_conf_bg] = 0.80
    p_dual[is_c_feat] = feat_best_cls[is_c_feat].astype(np.int8); w_dual[is_c_feat] = 0.75
    p_dual[is_c_spat] = spat_best_cls[is_c_spat].astype(np.int8); w_dual[is_c_spat] = 0.85
    p_dual[is_seed] = seed_lbl[is_seed].astype(np.int8); w_dual[is_seed] = 1.0

    return (
        build_voxel_preds(p_feat, w_feat),
        build_voxel_preds(p_spat, w_spat),
        build_voxel_preds(p_dual, w_dual),
    )


def load_u_superpoints_from_prep(prep_cache: str, edge_dir: str, u_scenes: list, layer: str):
    """Loads U superpoint features/graphs from compact local prep_cache + edge_dir (zero voxel npz I/O)."""
    ck = torch.load(prep_cache, map_location="cpu", weights_only=False)
    sp_cache, u_map = ck["sp_cache"], ck["u_light_map"]
    items = []
    for sc in u_scenes:
        z_sp = sp_cache[sc][0].float()
        if layer == "dec0":
            sf = z_sp[:, :64]
        elif layer == "dec2":
            sf = z_sp[:, 64:]
        else:
            sf = z_sp
        sf = (sf / sf.norm(dim=-1, keepdim=True).clamp_min(1e-6)).numpy().astype(np.float32)
        it = u_map[sc]
        v_sp = it["v_sp"].astype(np.int32)
        n_sp = int(it["n_sp"])
        sp_sizes = np.bincount(v_sp, minlength=n_sp).astype(np.int32)
        ep = os.path.join(edge_dir, f"{sc}.npz") if edge_dir else ""
        if ep and os.path.isfile(ep):
            ed = np.load(ep)
            edge_src, edge_dst = ed["edge_src"].astype(np.int32), ed["edge_dst"].astype(np.int32)
            edge_contact, edge_ncos = ed["edge_contact"].astype(np.int32), ed["edge_normal_cos"].astype(np.float32)
        else:
            edge_src = edge_dst = edge_contact = np.zeros(0, dtype=np.int32)
            edge_ncos = np.zeros(0, dtype=np.float32)
        items.append(dict(
            scene_id=sc, n_vox=int(v_sp.shape[0]), sp_feat=sf, sp_sizes=sp_sizes,
            v_sp_ids=v_sp, v_gt=it["v_gt"].astype(np.int16),
            edge_src=edge_src, edge_dst=edge_dst, edge_contact=edge_contact, edge_normal_cos=edge_ncos,
        ))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-json", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--layer", default="dec0")
    ap.add_argument("--splits", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--only-baselines", action="store_true", help="Only mine attmpti_3d, gfsvl_3d, scope_adapted (skips point_conf & dual_bridge for 4x speedup)")
    ap.add_argument("--only-scope", action="store_true", help="Only mine scope_adapted & attmpti_3d (superpoint-only, compatible with --prep-cache)")
    ap.add_argument("--prep-cache", default="", help="Optional prep_f*_dec0_dec2.pt providing U superpoint features locally")
    ap.add_argument("--edge-dir", default="", help="Optional scannet_edges directory providing superpoint adjacency edges")
    args = ap.parse_args()

    cfg = json.load(open(args.split_json, "r", encoding="utf-8"))
    novel_ids = cfg["novel_ids"]
    num_novel = len(novel_ids)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    audit_all = {}
    t0 = time.time()
    for sp_id in args.splits:
        sp_obj = cfg["splits"][sp_id]
        u_scenes = sp_obj["unlabeled_all_scans"]
        print(f"\n[Mine S1] {os.path.basename(args.split_json)} split={sp_id} U_scans={len(u_scenes)}", flush=True)

        s_x, s_y = load_support_voxels("scannet20", args.cache_dir, sp_obj, novel_ids, args.layer)
        if args.prep_cache:
            u_items = load_u_superpoints_from_prep(args.prep_cache, args.edge_dir, u_scenes, args.layer)
        else:
            u_items = load_u_superpoints_light(args.cache_dir, u_scenes, novel_ids, args.layer)

        s_protos = np.zeros((num_novel + 1, s_x.shape[1]), dtype=np.float32)
        for c in range(num_novel + 1):
            m = s_y == c
            if m.any():
                p = s_x[m].mean(axis=0)
                s_protos[c] = p / max(np.linalg.norm(p), 1e-6)

        head_s = train_balanced_head(s_x, s_y, num_novel, device, seed=42 + sp_id)
        sp_dir = os.path.join(args.out_dir, f"sp{sp_id}")
        os.makedirs(sp_dir, exist_ok=True)

        banks = {}
        t_m = time.time()
        if not args.only_baselines and not args.only_scope:
            banks["point_conf"] = mine_point_conf(head_s, args.cache_dir, u_items, args.layer, device)
            print(f"    point_conf {time.time()-t_m:.1f}s", flush=True); t_m = time.time()
        banks["attmpti_3d"] = mine_attmpti_3d(s_x, s_y, u_items, num_novel, device)
        print(f"    attmpti_3d {time.time()-t_m:.1f}s", flush=True); t_m = time.time()
        if not args.only_scope:
            banks["gfsvl_3d"] = mine_gfsvl_3d(s_x, s_y, args.cache_dir, u_items, num_novel, args.layer, device)
            print(f"    gfsvl_3d {time.time()-t_m:.1f}s", flush=True); t_m = time.time()
        banks["scope_adapted"] = mine_scope_adapted(head_s, s_protos, u_items, num_novel, device)
        print(f"    scope_adapted {time.time()-t_m:.1f}s", flush=True); t_m = time.time()
        if not args.only_baselines and not args.only_scope:
            p_feat, p_spat, p_dual = mine_dual_bridge(head_s, s_protos, u_items, num_novel, device)
            print(f"    dual_bridge {time.time()-t_m:.1f}s", flush=True)
            banks["feat_bridge"] = p_feat
            banks["spat_bridge"] = p_spat
            banks["dual_bridge"] = p_dual

        sp_audit = {}
        for mname, preds in banks.items():
            a = audit_voxel_bank(u_items, preds)
            sp_audit[mname] = a
            if mname in ("point_conf", "attmpti_3d", "gfsvl_3d", "scope_adapted", "dual_bridge", "spat_bridge"):
                save_bank(os.path.join(sp_dir, f"{mname}.npz"), preds)
            print(
                f"  [Check2A sp{sp_id}] {mname:14s}: Prec={a['prec']:5.2f}% Rec={a['rec']:5.2f}% "
                f"BgPrec={a['bg_prec']:5.2f}% ActCls={a['active_cls']:2d}/10 NvPts={a['nv_pts']//1000:5d}k",
                flush=True,
            )
        audit_all[f"sp{sp_id}"] = sp_audit
        print(f"  [Done sp{sp_id} in {time.time()-t0:.1f}s]", flush=True)

    summary_path = os.path.join(args.out_dir, "check2a_audit.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(dict(split_json=args.split_json, splits=args.splits, audit=audit_all), f, indent=2)
    print(f"[SAVED] {summary_path}")


if __name__ == "__main__":
    main()
