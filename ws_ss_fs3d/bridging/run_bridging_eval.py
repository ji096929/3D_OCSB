"""Stage 2: 4-Way Bridging Feasibility Verification on Real Blind U & Full-Res Official Val.

Compares 6 methods with IDENTICAL balanced cosine classifier head and frozen 5-split JSONs:
    1. S-only          (Support S only -> lower-bound anchor)
    2. Point-Conf (ST) (S + point-level high-confidence pseudo-labels in U)
    3. Feature-Bridge  (Repaired original 3D-OCSB OASB+CSR: cross-room 2-hop feature bridge, 0 spatial edges)
    4. Spatial-Bridge  (Pure intra-room 3D superpoint spatial adjacency E_spatial, 0 cross-room bridge)
    5. Dual-Bridge     (Feature-Bridge + Spatial-Bridge combined)
    6. Oracle          (S + ground-truth labels on U -> learnable upper bound)

Outputs:
    - Check 2A: Pseudo-label Purity & Recall inside U (seed B, recovered C, combined B+C, matched-recall curve)
    - Check 2B: Downstream 100% full-resolution official val Cumul mIoU (mean +/- std across splits)
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_BASE = os.environ.get("WS_BASE_DIR", "/data01/jh")
sys.path.insert(0, os.path.join(_BASE, "code/3D_OCSB_v2"))
from ws_ss_fs3d.core.eval import FullResCumulEvaluator, map_raw_to_novel_labels, aggregate_splits


def load_raw_labels(dataset: str, split_dir: str, scene_id: str):
    if dataset == "scannet20":
        p = os.path.join(_BASE, "data/scannet200_gfs", split_dir, scene_id)
        seg = np.load(os.path.join(p, "segment20.npy")).reshape(-1)
        inst = np.load(os.path.join(p, "instance.npy")).reshape(-1)
    else:
        p = os.path.join(_BASE, "data/ScanNetpp", split_dir, scene_id)
        seg = np.load(os.path.join(p, "segment.npy"))
        if seg.ndim == 2:
            seg = seg[:, 0]
        seg = seg.reshape(-1)
        inst = np.load(os.path.join(p, "instance.npy"))
        if inst.ndim == 2:
            inst = inst[:, 0]
        inst = inst.reshape(-1)
    return seg, inst


def get_layer_feat(npz, layer: str, is_sp: bool = False) -> np.ndarray:
    pref = "sp_" if is_sp else "voxel_"
    if layer == "dec0":
        f = npz[pref + "dec0"].astype(np.float32)
        return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-6)
    elif layer == "dec2":
        f = npz[pref + "dec2"].astype(np.float32)
        return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-6)
    elif layer == "dec0_dec2":
        f0 = npz[pref + "dec0"].astype(np.float32)
        f2 = npz[pref + "dec2"].astype(np.float32)
        f0 = f0 / np.maximum(np.linalg.norm(f0, axis=1, keepdims=True), 1e-6)
        f2 = f2 / np.maximum(np.linalg.norm(f2, axis=1, keepdims=True), 1e-6)
        f = np.concatenate([f0, f2], axis=1)
        return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-6)
    raise ValueError(layer)


class BalancedCosineHead(nn.Module):
    """Balanced normalized cosine classifier (N novel + 1 Bg) preventing Bg max-pooling bias."""

    def __init__(self, dim: int, num_classes: int, scale: float = 12.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, dim) * 0.02)
        self.bias = nn.Parameter(torch.zeros(num_classes))
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = F.normalize(x, dim=-1)
        wn = F.normalize(self.weight, dim=-1)
        return self.scale * (xn @ wn.T) + self.bias


def train_balanced_head(
    s_feats: np.ndarray,
    s_labels: np.ndarray,
    num_novel: int,
    device: torch.device,
    u_feats: np.ndarray = None,
    u_labels: np.ndarray = None,
    u_weights: np.ndarray = None,
    u_loss_scale: float = 0.35,
    steps: int = 300,
    lr: float = 0.05,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    num_classes = num_novel + 1  # 0=Bg, 1..N=Novel
    dim = s_feats.shape[1]

    head = BalancedCosineHead(dim, num_classes, scale=12.0).to(device)
    # Initialize weights from L2-normalized support prototypes
    with torch.no_grad():
        for c in range(num_classes):
            m = s_labels == c
            if m.any():
                proto = s_feats[m].mean(axis=0)
                proto = proto / max(np.linalg.norm(proto), 1e-6)
                head.weight[c] = torch.from_numpy(proto).to(device)
        # Slight prior bias for Bg so whole-scene Bg isn't under-predicted
        head.bias[0] = 0.5

    # Pre-index class buckets on GPU for fast class-balanced mini-batch sampling
    s_x = torch.from_numpy(s_feats).to(device)
    s_y = torch.from_numpy(s_labels).long().to(device)
    s_buckets = [torch.nonzero(s_y == c, as_tuple=False).squeeze(1) for c in range(num_classes)]
    active_s = [c for c in range(1, num_novel + 1) if s_buckets[c].numel() > 0]

    has_u = u_feats is not None and u_feats.shape[0] > 0
    if has_u:
        u_x = torch.from_numpy(u_feats).to(device)
        u_y = torch.from_numpy(u_labels).long().to(device)
        u_w = torch.from_numpy(u_weights).float().to(device) if u_weights is not None else torch.ones_like(u_y, dtype=torch.float32)
        u_buckets = [torch.nonzero(u_y == c, as_tuple=False).squeeze(1) for c in range(num_classes)]
        active_u = [c for c in range(1, num_novel + 1) if u_buckets[c].numel() > 0]

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    per_cls = 32
    bg_n = max(128, per_cls * len(active_s))
    head.train()
    for _ in range(steps):
        xs, ys, ws = [], [], []
        # Support Bg
        if s_buckets[0].numel() > 0:
            idx = s_buckets[0][torch.randint(0, s_buckets[0].numel(), (bg_n,), device=device)]
            xs.append(s_x[idx]); ys.append(s_y[idx]); ws.append(torch.ones(bg_n, device=device))
        # Support Novel (balanced per class)
        for c in active_s:
            b = s_buckets[c]
            idx = b[torch.randint(0, b.numel(), (per_cls,), device=device)]
            xs.append(s_x[idx]); ys.append(s_y[idx]); ws.append(torch.ones(per_cls, device=device))

        if has_u:
            if u_buckets[0].numel() > 0:
                idx = u_buckets[0][torch.randint(0, u_buckets[0].numel(), (bg_n,), device=device)]
                xs.append(u_x[idx]); ys.append(u_y[idx]); ws.append(u_w[idx] * (0.5 * u_loss_scale))
            for c in active_u:
                b = u_buckets[c]
                idx = b[torch.randint(0, b.numel(), (per_cls,), device=device)]
                xs.append(u_x[idx]); ys.append(u_y[idx]); ws.append(u_w[idx] * u_loss_scale)

        bx = torch.cat(xs, dim=0)
        by = torch.cat(ys, dim=0)
        bw = torch.cat(ws, dim=0)
        logits = head(bx)
        loss = (F.cross_entropy(logits, by, reduction="none") * bw).sum() / bw.sum().clamp_min(1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    head.eval()
    return head


@torch.no_grad()
def predict_probs(head: nn.Module, feats: np.ndarray, device: torch.device, batch_size: int = 200000) -> np.ndarray:
    out = []
    for st in range(0, feats.shape[0], batch_size):
        x = torch.from_numpy(feats[st:st + batch_size]).to(device)
        p = F.softmax(head(x), dim=-1).cpu().numpy()
        out.append(p)
    return np.concatenate(out, axis=0)


_VAL_CACHE = {}


def eval_on_val(head, dataset: str, cache_dir: str, val_scenes: list, novel_ids: list, novel_names: list, layer: str, device):
    ev = FullResCumulEvaluator(novel_names)
    use_mem_cache = (dataset == "scannet20")
    cache_key = (cache_dir, layer, tuple(novel_ids))
    if use_mem_cache and cache_key not in _VAL_CACHE:
        loaded = []
        for sc in val_scenes:
            npz = np.load(os.path.join(cache_dir, "val", f"{sc}.npz"))
            v_feat = get_layer_feat(npz, layer, is_sp=False)
            inv = npz["inverse_idx"]
            raw_seg, _ = load_raw_labels(dataset, "val", sc)
            full_gt = map_raw_to_novel_labels(raw_seg, novel_ids)
            loaded.append((v_feat, inv, full_gt))
        _VAL_CACHE[cache_key] = loaded

    if use_mem_cache:
        for v_feat, inv, full_gt in _VAL_CACHE[cache_key]:
            v_probs = predict_probs(head, v_feat, device)
            full_pred = v_probs.argmax(axis=1).astype(np.int32)[inv]
            ev.update(full_pred, full_gt)
    else:
        for sc in val_scenes:
            npz = np.load(os.path.join(cache_dir, "val", f"{sc}.npz"))
            v_feat = get_layer_feat(npz, layer, is_sp=False)
            inv = npz["inverse_idx"]
            v_probs = predict_probs(head, v_feat, device)
            v_pred = v_probs.argmax(axis=1).astype(np.int32)
            full_pred = v_pred[inv]  # 100% exact full resolution!
            raw_seg, _ = load_raw_labels(dataset, "val", sc)
            full_gt = map_raw_to_novel_labels(raw_seg, novel_ids)
            ev.update(full_pred, full_gt)
    return ev.summary()


def mine_pseudo_labels_4way(
    head_s,
    u_cache: list,
    s_protos: np.ndarray,
    num_novel: int,
    device: torch.device,
    tau_seed: float = 0.75,
    tau_bg: float = 0.85,
):
    """Mines pseudo-labels on blind U via 4 cleanly separated mechanisms + evaluates U purity/recall."""
    # Gather superpoint & voxel predictions across all U rooms
    all_sp_feat, all_sp_prob, all_sp_size, all_sp_gt = [], [], [], []
    room_sp_offsets = [0]

    for item in u_cache:
        sp_f = item["sp_feat"]
        sp_p = predict_probs(head_s, sp_f, device)
        all_sp_feat.append(sp_f)
        all_sp_prob.append(sp_p)
        all_sp_size.append(item["sp_sizes"])
        all_sp_gt.append(item["sp_gt"])
        room_sp_offsets.append(room_sp_offsets[-1] + sp_f.shape[0])

    sp_feat = np.concatenate(all_sp_feat, axis=0)    # (S_tot, D)
    sp_prob = np.concatenate(all_sp_prob, axis=0)    # (S_tot, N+1)
    sp_size = np.concatenate(all_sp_size, axis=0)    # (S_tot,)
    sp_gt = np.concatenate(all_sp_gt, axis=0)        # (S_tot,) ONLY for Check 2A diagnostic, NEVER used in mining!
    S_tot = sp_feat.shape[0]

    sp_pred = sp_prob.argmax(axis=1)
    sp_nv_prob = sp_prob[:, 1:]                      # (S_tot, N)
    sp_nv_max = sp_nv_prob.max(axis=1)
    sp_nv_cls = sp_nv_prob.argmax(axis=1) + 1        # 1..N

    # --- 1. Point-Conf (ST) at superpoint/voxel level ---
    # Also compute voxel-level Point-Conf for true point-level ST
    pt_conf_x, pt_conf_y, pt_conf_w = [], [], []
    pt_tp = pt_fp = pt_tot_gt_nv = 0
    for item in u_cache:
        vp = predict_probs(head_s, item["v_feat"], device)
        v_pred = vp.argmax(axis=1)
        v_conf = vp.max(axis=1)
        # Keep confident novel & confident bg
        m_nv = (v_pred > 0) & (v_conf >= tau_seed)
        m_bg = (v_pred == 0) & (v_conf >= tau_bg)
        vgt = item["v_gt"]
        pt_tot_gt_nv += int((vgt > 0).sum())
        pt_tp += int(((v_pred == vgt) & m_nv).sum())
        pt_fp += int(((v_pred != vgt) & m_nv).sum())
        # Subsample Bg voxels to keep balanced training fast
        idx_nv = np.nonzero(m_nv)[0]
        idx_bg = np.nonzero(m_bg)[0]
        if idx_bg.size > 4000:
            idx_bg = np.random.default_rng(0).choice(idx_bg, 4000, replace=False)
        keep = np.concatenate([idx_nv, idx_bg])
        if keep.size > 0:
            pt_conf_x.append(item["v_feat"][keep])
            pt_conf_y.append(v_pred[keep])
            pt_conf_w.append(v_conf[keep])

    # --- 2. Seed B superpoints (shared starting anchors for Feature/Spatial/Dual Bridge) ---
    is_seed = (sp_pred > 0) & (sp_nv_max >= tau_seed)
    seed_lbl = np.where(is_seed, sp_pred, 0)
    is_conf_bg = (sp_pred == 0) & (sp_prob[:, 0] >= tau_bg)

    # --- 3. Feature-Bridge (Repaired Original 3D-OCSB OASB+CSR, ZERO spatial edges) ---
    # Cross-room 2-hop: B_c -> C in calibrated cosine-prob space with negative-control risk eta_c(B)
    feat_score = np.zeros((S_tot, num_novel), dtype=np.float32)
    sim_to_s = sp_feat @ s_protos.T  # (S_tot, N+1), col 0=Bg, 1..N=Novel
    for c in range(1, num_novel + 1):
        b_idx = np.nonzero(seed_lbl == c)[0]
        if b_idx.size == 0:
            continue
        # Cap top-20 cleanest bridges per class
        if b_idx.size > 20:
            top_b = np.argsort(sp_prob[b_idx, c])[::-1][:20]
            b_idx = b_idx[top_b]
        # Negative-control risk eta_c(B): max similarity of bridge B to competing support prototypes
        comp_cols = [j for j in range(num_novel + 1) if j != c]
        eta_b = sim_to_s[b_idx][:, comp_cols].max(axis=1)  # higher = riskier bridge
        pos_b = sim_to_s[b_idx, c]
        margin_b = np.clip(pos_b - eta_b, -0.5, 1.0)
        w_b = sp_prob[b_idx, c] * np.exp(2.0 * margin_b)
        w_b = w_b / max(w_b.max(), 1e-6)
        # Cross-room affinity B -> all C
        sim_bc = sp_feat @ sp_feat[b_idx].T  # (S_tot, |B|)
        # Weighted max-bridge score minus candidate's own Bg/competing support affinity
        best_bc = (sim_bc * w_b[None, :]).max(axis=1)
        # Calibrated margin over Bg probability
        feat_score[:, c - 1] = best_bc - 0.5 * sp_prob[:, 0]

    feat_best_val = feat_score.max(axis=1)
    feat_best_cls = feat_score.argmax(axis=1) + 1
    # Require clear margin over 2nd-best class and non-high-conf Bg (prevents low-purity flood)
    part_f = np.partition(feat_score, -2, axis=1)
    feat_margin = feat_best_val - part_f[:, -2]
    is_c_feat = (~is_seed) & (~is_conf_bg) & (sp_prob[:, 0] < 0.70) & (feat_best_val >= 0.58) & (feat_margin >= 0.08)
    lbl_feat_bridge = seed_lbl.copy()
    lbl_feat_bridge[is_c_feat] = feat_best_cls[is_c_feat]

    # --- 4. Spatial-Bridge (Pure Intra-Room 3D Superpoint Adjacency E_spatial, 0 cross-room) ---
    spat_score = np.zeros((S_tot, num_novel), dtype=np.float32)
    for r_i, item in enumerate(u_cache):
        off = room_sp_offsets[r_i]
        n_sp = item["sp_feat"].shape[0]
        r_seed = seed_lbl[off:off + n_sp]
        r_prob = sp_prob[off:off + n_sp]
        r_feat = item["sp_feat"]
        r_sizes = item["sp_sizes"]
        src, dst = item["edge_src"], item["edge_dst"]
        if src.size == 0:
            continue
        ncos = np.clip(item["edge_normal_cos"], 0.0, 1.0)
        cnt_w = np.minimum(item["edge_contact"].astype(np.float32) / 10.0, 1.0)
        f_sim = np.clip((r_feat[src] * r_feat[dst]).sum(axis=1), 0.0, 1.0)
        # Strict feature-affinity gate on spatial edges to block bleeding into walls/floors/tables
        edge_w = np.where(f_sim >= 0.55, f_sim * (0.4 + 0.6 * ncos) * (0.5 + 0.5 * cnt_w), 0.0)

        # 2-hop propagation from seed B inside the same room with Bg-planar suppression
        cur_scores = np.zeros((n_sp, num_novel), dtype=np.float32)
        for c in range(1, num_novel + 1):
            m = r_seed == c
            if m.any():
                cur_scores[m, c - 1] = r_prob[m, c]
        for hop in range(2):
            decay = 0.85 if hop == 0 else 0.60
            prop = np.zeros_like(cur_scores)
            src_sc = cur_scores[src] * (edge_w[:, None] * decay)
            np.maximum.at(prop, dst, src_sc)
            bg_gate = np.where((r_prob[:, 0] > 0.75) & (r_sizes > 10000), 0.0, 1.0 - 0.6 * r_prob[:, 0])
            prop *= bg_gate[:, None]
            cur_scores = np.maximum(cur_scores, prop)
        spat_score[off:off + n_sp] = cur_scores

    spat_best_val = spat_score.max(axis=1)
    spat_best_cls = spat_score.argmax(axis=1) + 1
    is_c_spat = (~is_seed) & (~is_conf_bg) & (sp_prob[:, 0] < 0.75) & (spat_best_val >= 0.42)
    lbl_spat_bridge = seed_lbl.copy()
    lbl_spat_bridge[is_c_spat] = spat_best_cls[is_c_spat]

    # --- 5. Dual-Bridge (Feature-Bridge + Spatial-Bridge) ---
    lbl_dual_bridge = seed_lbl.copy()
    # Spatial takes priority when both fire (stronger 3D intra-object locality), else Feature
    both_c = (~is_seed) & (~is_conf_bg)
    lbl_dual_bridge[both_c & is_c_feat] = feat_best_cls[both_c & is_c_feat]
    lbl_dual_bridge[both_c & is_c_spat] = spat_best_cls[both_c & is_c_spat]

    # --- Diagnostic Check 2A: Purity & Recall on U (weighted by superpoint point counts) ---
    tot_gt_nv_pts = int(sp_size[sp_gt > 0].sum())

    def sp_stats(pred_lbl, mask):
        m = mask & (pred_lbl > 0)
        tp = int(sp_size[m & (pred_lbl == sp_gt)].sum())
        fp = int(sp_size[m & (pred_lbl != sp_gt)].sum())
        prec = tp / max(tp + fp, 1) * 100.0
        rec = tp / max(tot_gt_nv_pts, 1) * 100.0
        return dict(prec=round(prec, 2), rec=round(rec, 2), tp=tp, fp=fp)

    diag = dict(
        point_conf=dict(
            prec=round(pt_tp / max(pt_tp + pt_fp, 1) * 100.0, 2),
            rec=round(pt_tp / max(pt_tot_gt_nv, 1) * 100.0, 2),
        ),
        seed_B=sp_stats(seed_lbl, is_seed),
        feat_C_only=sp_stats(lbl_feat_bridge, is_c_feat),
        feat_bridge=sp_stats(lbl_feat_bridge, is_seed | is_c_feat),
        spat_C_only=sp_stats(lbl_spat_bridge, is_c_spat),
        spat_bridge=sp_stats(lbl_spat_bridge, is_seed | is_c_spat),
        dual_bridge=sp_stats(lbl_dual_bridge, is_seed | is_c_feat | is_c_spat),
    )

    # Helper to expand superpoint pseudo-labels back to voxel features for training the unified head
    def expand_sp_to_voxels(sp_lbl_global, is_c_mask):
        xs, ys, ws = [], [], []
        for r_i, item in enumerate(u_cache):
            off = room_sp_offsets[r_i]
            n_sp = item["sp_feat"].shape[0]
            r_lbl = sp_lbl_global[off:off + n_sp]
            r_bg = is_conf_bg[off:off + n_sp]
            r_c = is_c_mask[off:off + n_sp]
            v_sp = item["v_sp_ids"]
            v_lbl = r_lbl[v_sp]
            v_is_bg = r_bg[v_sp] & (v_lbl == 0)
            v_is_c = r_c[v_sp]
            idx_nv = np.nonzero(v_lbl > 0)[0]
            idx_bg = np.nonzero(v_is_bg)[0]
            if idx_bg.size > 4000:
                idx_bg = np.random.default_rng(r_i).choice(idx_bg, 4000, replace=False)
            keep = np.concatenate([idx_nv, idx_bg])
            if keep.size > 0:
                xs.append(item["v_feat"][keep])
                ys.append(v_lbl[keep])
                # Soft weight: seed B = 1.0, recovered C = 0.7, conf Bg = 0.8
                w = np.where(v_lbl[keep] == 0, 0.8, np.where(v_is_c[keep], 0.7, 1.0)).astype(np.float32)
                ws.append(w)
        if not xs:
            return np.zeros((0, sp_feat.shape[1]), np.float32), np.zeros(0, np.int32), np.zeros(0, np.float32)
        return np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)

    # Also build Oracle (S + U GT) voxel bank
    orc_x, orc_y, orc_w = [], [], []
    for r_i, item in enumerate(u_cache):
        vgt = item["v_gt"]
        idx_nv = np.nonzero(vgt > 0)[0]
        idx_bg = np.nonzero(vgt == 0)[0]
        if idx_bg.size > 4000:
            idx_bg = np.random.default_rng(r_i).choice(idx_bg, 4000, replace=False)
        keep = np.concatenate([idx_nv, idx_bg])
        if keep.size > 0:
            orc_x.append(item["v_feat"][keep])
            orc_y.append(vgt[keep])
            orc_w.append(np.ones(keep.size, dtype=np.float32))

    banks = dict(
        point_conf=(
            np.concatenate(pt_conf_x) if pt_conf_x else np.zeros((0, sp_feat.shape[1]), np.float32),
            np.concatenate(pt_conf_y) if pt_conf_y else np.zeros(0, np.int32),
            np.concatenate(pt_conf_w) if pt_conf_w else np.zeros(0, np.float32),
        ),
        feature_bridge=expand_sp_to_voxels(lbl_feat_bridge, is_c_feat),
        spatial_bridge=expand_sp_to_voxels(lbl_spat_bridge, is_c_spat),
        dual_bridge=expand_sp_to_voxels(lbl_dual_bridge, is_c_feat | is_c_spat),
        oracle=(np.concatenate(orc_x), np.concatenate(orc_y), np.concatenate(orc_w)),
    )
    return diag, banks


def load_support_voxels(dataset: str, cache_dir: str, split_obj: dict, novel_ids: list, layer: str):
    """Collects exact labeled support voxels (only the K support instances + Bg from support scenes)."""
    by_scene = {}
    for item in split_obj["support"]:
        by_scene.setdefault(item["scene_id"], []).append(item)

    xs, ys = [], []
    for sc, items in by_scene.items():
        npz = np.load(os.path.join(cache_dir, "train", f"{sc}.npz"))
        v_feat = get_layer_feat(npz, layer, is_sp=False)
        inv = npz["inverse_idx"]
        raw_seg, raw_inst = load_raw_labels(dataset, "train", sc)
        full_gt = map_raw_to_novel_labels(raw_seg, novel_ids)

        # Build exact support mask: 1..N ONLY on specified (instance_id), 0 on Bg (non-novel)
        sup_full = np.full(raw_seg.shape[0], -1, dtype=np.int32)
        sup_full[full_gt == 0] = 0
        for it in items:
            cid = it["orig_class_id"]
            iid = it["instance_id"]
            n_idx = it["novel_idx"]
            if iid >= 0:
                m = (raw_seg == cid) & (raw_inst == iid)
            else:
                m = raw_seg == cid
            sup_full[m] = n_idx

        # Map full-res support labels to voxel representatives (majority or first-point per voxel)
        # Keep any voxel that contains >=1 support novel point as that novel class
        v_lbl = np.full(v_feat.shape[0], -1, dtype=np.int32)
        bg_m = sup_full == 0
        v_lbl[inv[bg_m]] = 0
        nv_m = sup_full > 0
        v_lbl[inv[nv_m]] = sup_full[nv_m]

        idx_nv = np.nonzero(v_lbl > 0)[0]
        idx_bg = np.nonzero(v_lbl == 0)[0]
        if idx_bg.size > 4000:
            idx_bg = np.random.default_rng(42).choice(idx_bg, 4000, replace=False)
        keep = np.concatenate([idx_nv, idx_bg])
        xs.append(v_feat[keep])
        ys.append(v_lbl[keep])

    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def load_u_rooms(dataset: str, cache_dir: str, u_scenes: list, novel_ids: list, layer: str):
    u_cache = []
    for sc in u_scenes:
        npz = np.load(os.path.join(cache_dir, "train", f"{sc}.npz"))
        v_feat = get_layer_feat(npz, layer, is_sp=False)
        sp_feat = get_layer_feat(npz, layer, is_sp=True)
        inv = npz["inverse_idx"]
        sp_ids = npz["sp_ids"]
        raw_seg, _ = load_raw_labels(dataset, "train", sc)
        full_gt = map_raw_to_novel_labels(raw_seg, novel_ids)

        # Voxel-level GT & superpoint ID (via inverse map)
        v_gt = np.zeros(v_feat.shape[0], dtype=np.int32)
        v_gt[inv] = full_gt
        v_sp = np.zeros(v_feat.shape[0], dtype=np.int32)
        v_sp[inv] = sp_ids

        # Superpoint majority GT (ONLY for Check 2A diagnostic & Oracle!)
        num_sp = sp_feat.shape[0]
        sp_gt = np.zeros(num_sp, dtype=np.int32)
        # Fast majority label per superpoint
        nv_mask = full_gt > 0
        if nv_mask.any():
            for c in range(1, len(novel_ids) + 1):
                mc = full_gt == c
                if mc.any():
                    cnt_c = np.bincount(sp_ids[mc], minlength=num_sp)
                    sp_gt[cnt_c > (npz["sp_sizes"] * 0.5)] = c

        u_cache.append(dict(
            scene_id=sc,
            v_feat=v_feat,
            sp_feat=sp_feat,
            v_gt=v_gt,
            v_sp_ids=v_sp,
            sp_gt=sp_gt,
            sp_sizes=npz["sp_sizes"],
            edge_src=npz["edge_src"],
            edge_dst=npz["edge_dst"],
            edge_contact=npz["edge_contact"],
            edge_normal_cos=npz["edge_normal_cos"].astype(np.float32),
        ))
    return u_cache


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

    methods = ["s_only", "point_conf", "feature_bridge", "spatial_bridge", "dual_bridge", "oracle"]
    all_res = {m: [] for m in methods}
    all_diags = []

    t0 = time.time()
    for sp_id in args.splits:
        sp_obj = cfg["splits"][sp_id]
        u_scenes = sp_obj["unlabeled_scenes_nested"][:args.M]
        s_x, s_y = load_support_voxels(dataset, args.cache_dir, sp_obj, novel_ids, args.layer)
        u_cache = load_u_rooms(dataset, args.cache_dir, u_scenes, novel_ids, args.layer)

        # Support prototypes for CSR negative control
        s_protos = np.zeros((num_novel + 1, s_x.shape[1]), dtype=np.float32)
        for c in range(num_novel + 1):
            m = s_y == c
            if m.any():
                p = s_x[m].mean(axis=0)
                s_protos[c] = p / max(np.linalg.norm(p), 1e-6)

        # 1. S-only
        head_s = train_balanced_head(s_x, s_y, num_novel, device, seed=42 + sp_id)
        r_s = eval_on_val(head_s, dataset, args.cache_dir, val_scenes, novel_ids, novel_names, args.layer, device)
        all_res["s_only"].append(r_s)

        # 2. Mine 4-way pseudo-labels on blind U
        diag, banks = mine_pseudo_labels_4way(head_s, u_cache, s_protos, num_novel, device)
        all_diags.append(diag)

        # 3. Train unified head on each pseudo-label bank + Oracle
        for m in ["point_conf", "feature_bridge", "spatial_bridge", "dual_bridge", "oracle"]:
            ux, uy, uw = banks[m]
            hm = train_balanced_head(s_x, s_y, num_novel, device, u_feats=ux, u_labels=uy, u_weights=uw, seed=42 + sp_id)
            rm = eval_on_val(hm, dataset, args.cache_dir, val_scenes, novel_ids, novel_names, args.layer, device)
            all_res[m].append(rm)

        print(
            f"[split {sp_id}] S-only={all_res['s_only'][-1]['mIoU']:.2f} | "
            f"PtConf={all_res['point_conf'][-1]['mIoU']:.2f} | "
            f"FeatBr={all_res['feature_bridge'][-1]['mIoU']:.2f} | "
            f"SpatBr={all_res['spatial_bridge'][-1]['mIoU']:.2f} | "
            f"DualBr={all_res['dual_bridge'][-1]['mIoU']:.2f} | "
            f"Oracle={all_res['oracle'][-1]['mIoU']:.2f} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    summary = {m: aggregate_splits(all_res[m]) for m in methods}
    # Aggregate Check 2A diagnostics
    diag_avg = {}
    for k in all_diags[0].keys():
        diag_avg[k] = dict(
            prec=round(float(np.mean([d[k]["prec"] for d in all_diags])), 2),
            rec=round(float(np.mean([d[k]["rec"] for d in all_diags])), 2),
        )

    print(f"\n=== SUMMARY ({os.path.basename(args.split_json)}, layer={args.layer}, M={args.M}) ===")
    print("Check 2A (U Pseudo-Label Purity / Recall):", json.dumps(diag_avg))
    base_miou = summary["s_only"]["mIoU_mean"]
    for m in methods:
        s = summary[m]
        delta = s["mIoU_mean"] - base_miou
        print(f"  {m:16s}: {s['mIoU_mean']:5.2f} +/- {s['mIoU_std']:4.2f} ({delta:+5.2f}pp) | Prec={s['prec_mean']:5.2f} Rec={s['rec_mean']:5.2f} FP/TP={s['fp_div_tp_mean']:.2f}")

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), summary=summary, diag_u=diag_avg, per_split=all_res), f, indent=2)
    print(f"[SAVED] {args.out_json}")


if __name__ == "__main__":
    main()
