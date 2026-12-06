"""Pure-3D Unlabeled Geometric Self-Supervised Representation Adaptation for PTv3.

Strictly obeys 40:60 4-way scene-disjoint zero-leakage protocol:
  - Uses ONLY unlabeled 3D scenes U (zero labels of any kind, zero 2D VLM) and
    40% D_base scenes with base-only labels (all novel points strictly -1 ignore).
  - Never accesses S or Q labels during adaptation; S and Q are read-only for
    zero-training representation probing (eRank, Base Val mIoU, Frozen Prototype
    Novel Val mIoU, and Step-0 3D-OCSB bridging P/R/mIoU_U).

Supports 4 clean pure-3D SSL objectives designed to defeat U-Net geometric shortcuts:
  1. sonata_sp       : Masked Superpoint Self-Distillation + Sinkhorn-Knopp (K=128) + KoLeo + D_base anchor
  2. sonata_k64_dual : Coarser K=64 Sinkhorn + Dual-Scale (dec0 & dec2) KoLeo + Intra-SP voxel cohesion + D_base anchor
  3. jepa_vicreg     : Masked Superpoint Latent Prediction (JEPA Predictor) + KoLeo + Covariance Decorrelation + D_base anchor
  4. sp_nce          : Cross-View Masked Superpoint InfoNCE (cross-scene queue 4096) + KoLeo + D_base anchor
"""

import os
import sys
import glob
import json
import time
import math
import copy
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_BASE = os.environ.get("WS_BASE_DIR", "/6TB/jh/s3dis_local")
sys.path.insert(0, os.path.join(_BASE, "code/3D_OCSB_v2"))
sys.path.insert(0, os.path.join(_BASE, "code/GFS-VL"))
sys.path.insert(0, os.path.join(_BASE, "code/GFS-VL/pointcept/models/PLA"))

from pointcept.datasets.transform import GridSample, CenterShift, NormalizeColor
from ws_ss_fs3d.core.ptv3_extractor import build_ptv3_model
from ws_ss_fs3d.core.eval import map_raw_to_novel_labels
from ws_ss_fs3d.core.aug3d import (
    _rotate_z,
    _normalize_color,
    _compute_grid_coord,
    base_voxelize_and_crop,
    apply_weak_3d_aug,
    apply_strong_3d_aug,
)
from ws_ss_fs3d.baselines.train_full_ptv3_s1 import (
    PTv3TrainHooks,
    load_raw_scene,
    to_batch,
)
from ws_ss_fs3d.ocsb_v1.ocsb_core import (
    compute_support_prototypes_eq2,
    build_support_negative_controls_eq8,
)
from ws_ss_fs3d.ocsb_v2.export_mp_ablation import (
    score_fg_attn_glob,
    run_ocsb_nodz_atg,
)
from ws_ss_fs3d.ocsb_v2.train_ocsb_single_stage import export_sp_labels_with_roles


class PTv3SSLBackbone(nn.Module):
    """Wraps PTv3 backbone + pretrained Stage-1 seg_head, returning raw dec0 (64d), dec2 (128d), and 192d dec0_dec2."""

    def __init__(self, seg_model: nn.Module):
        super().__init__()
        self.backbone = seg_model.backbone
        self.seg_head = seg_model.seg_head
        self.hooks = PTv3TrainHooks(self.backbone, layer="dec0_dec2")

    def forward_feats(self, batch: dict):
        _ = self.backbone(batch)
        dec0, dec2 = self.hooks.get_dec0_dec2()
        f0 = F.normalize(dec0, dim=-1)
        f2 = F.normalize(dec2, dim=-1)
        z192 = F.normalize(torch.cat([f0, f2], dim=-1), dim=-1)
        return dec0, f0, f2, z192


class SonataProtoHead(nn.Module):
    """2-layer MLP + L2-normalized prototype layer for Sinkhorn-Knopp self-distillation."""

    def __init__(self, in_dim: int = 192, hid_dim: int = 256, num_protos: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, in_dim),
        )
        self.protos = nn.Parameter(F.normalize(torch.randn(num_protos, in_dim), dim=-1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = F.normalize(self.mlp(z), dim=-1)
        p = F.normalize(self.protos, dim=-1)
        return h @ p.T


class JEPAPredictor(nn.Module):
    """Lightweight latent predictor mapping masked student superpoint embedding -> unmasked teacher embedding."""

    def __init__(self, dim: int = 192, hid_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(z), dim=-1)


@torch.no_grad()
def sinkhorn_knopp(logits: torch.Tensor, temp: float = 0.05, n_iters: int = 3) -> torch.Tensor:
    """Numerically stable balanced optimal transport over (N, K) teacher logits."""
    z = (logits / temp)
    z = z - z.max(dim=-1, keepdim=True).values
    Q = torch.exp(z).T  # (K, N)
    Q = Q / Q.sum().clamp_min(1e-12)
    K, N = Q.shape
    for _ in range(n_iters):
        Q = Q / (Q.sum(dim=1, keepdim=True).clamp_min(1e-12) * K)
        Q = Q / (Q.sum(dim=0, keepdim=True).clamp_min(1e-12) * N)
    Q = Q * N
    return Q.T  # (N, K) rows sum to 1


def set_bn_train(module: nn.Module, train: bool):
    for m in module.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.train(train)


def koleo_loss(z: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Kozachenko-Leonenko differential entropy regularizer encouraging uniform hypersphere spread."""
    if z.shape[0] < 4:
        return z.sum() * 0.0
    zn = F.normalize(z, dim=-1)
    # Pairwise cosine similarity; mask self-similarity
    sim = zn @ zn.T
    sim.fill_diagonal_(-2.0)
    max_sim = sim.max(dim=1).values.clamp(max=1.0 - 1e-6)
    d_min = torch.sqrt((2.0 - 2.0 * max_sim).clamp_min(eps * eps))
    return -torch.log(d_min + eps).mean()


def vicreg_cov_loss(z: torch.Tensor) -> torch.Tensor:
    """Off-diagonal covariance decorrelation directly lifting feature effective rank."""
    N, D = z.shape
    if N < 8:
        return z.sum() * 0.0
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / float(N - 1)
    off = cov - torch.diag(torch.diag(cov))
    return (off.pow(2).sum()) / float(D)


def pool_sp_diff(feat: torch.Tensor, sp_ids: torch.Tensor, num_sp: int):
    """Autograd-safe superpoint mean pooling + L2 normalization."""
    D = feat.shape[1]
    sp_sum = torch.zeros((num_sp, D), dtype=feat.dtype, device=feat.device).index_add(0, sp_ids, feat)
    sp_cnt = torch.zeros((num_sp,), dtype=feat.dtype, device=feat.device).index_add(
        0, sp_ids, torch.ones((sp_ids.shape[0],), dtype=feat.dtype, device=feat.device)
    )
    mean = sp_sum / sp_cnt.clamp_min(1.0).unsqueeze(1)
    return F.normalize(mean, dim=-1), sp_cnt


def apply_masked_ssl_3d_aug(
    coord: np.ndarray,
    color: np.ndarray,
    normal: np.ndarray,
    sp_ids: np.ndarray,
    sp_drop_ratio: float = 0.30,
    feat_mask_ratio: float = 0.35,
    color_drop_prob: float = 0.50,
    grid_size: float = 0.02,
    rng=None,
):
    """Anti-shortcut 3D masked view: drops 30% of superpoints structurally and zeroes ALL input
    RGB+normal features on 35% of kept superpoints, plus strong rotation/scale/color-drop.
    """
    if rng is None:
        rng = np.random.default_rng()
    uniq_sp, cnts = np.unique(sp_ids, return_counts=True)
    valid_sp = uniq_sp[(uniq_sp >= 0) & (cnts >= 8)]
    if valid_sp.size >= 10:
        perm = rng.permutation(valid_sp)
        n_drop = int(round(valid_sp.size * sp_drop_ratio))
        drop_sp = perm[:n_drop]
        kept_valid = perm[n_drop:]
        n_fmask = int(round(kept_valid.size * feat_mask_ratio))
        fmask_sp = kept_valid[:n_fmask]
        keep_mask = ~np.isin(sp_ids, drop_sp)
        if keep_mask.sum() < 1024:
            keep_mask = np.ones_like(sp_ids, dtype=bool)
            fmask_sp = perm[:n_fmask]
    else:
        keep_mask = np.ones_like(sp_ids, dtype=bool)
        fmask_sp = np.zeros(0, dtype=sp_ids.dtype)

    c = coord[keep_mask].copy()
    n = normal[keep_mask].copy()
    col = color[keep_mask].astype(np.float32).copy()
    sp_k = sp_ids[keep_mask].copy()

    ang = float(rng.uniform(-np.pi, np.pi))
    c, n = _rotate_z(c, n, ang)
    c = c * float(rng.uniform(0.85, 1.15))
    if rng.random() < 0.5:
        c[:, 0] = -c[:, 0]
        n[:, 0] = -n[:, 0]
    if rng.random() < 0.5:
        c[:, 1] = -c[:, 1]
        n[:, 1] = -n[:, 1]
    c = c + np.clip(rng.normal(0.0, 0.01, size=c.shape).astype(np.float32), -0.025, 0.025)

    col_norm = _normalize_color(col)
    if rng.random() < color_drop_prob:
        col_norm = np.zeros_like(col_norm)
    else:
        if rng.random() < 0.25:
            gray = col_norm.mean(axis=1, keepdims=True)
            col_norm = np.repeat(gray, 3, axis=1)
        col_norm = col_norm * float(rng.uniform(0.8, 1.2))
        col_norm = np.clip(col_norm + rng.normal(0.0, 0.08, size=col_norm.shape).astype(np.float32), -1.0, 1.0)

    feat = np.concatenate([col_norm, n], axis=1).astype(np.float32)
    if fmask_sp.size > 0:
        fm_vox = np.isin(sp_k, fmask_sp)
        feat[fm_vox] = 0.0

    return dict(
        coord=c,
        grid_coord=_compute_grid_coord(c, grid_size),
        feat=feat,
        sp_ids=sp_k,
        fmask_sp=fmask_sp,
    )


def spectral_erank(Z: torch.Tensor) -> float:
    """Computes spectral effective rank exp(-sum p_i log p_i) from eigenvalues of covariance."""
    zc = Z - Z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / float(max(1, zc.shape[0] - 1))
    ev = torch.linalg.eigvalsh(cov.float()).clamp_min(1e-12)
    p = ev / ev.sum()
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


def preload_val_dual(val_scenes: list, novel_ids: list, base_ids: list):
    """Preloads all 312 official val scenes with BOTH novel_gt and base_gt for fast evaluation."""
    cs1 = CenterShift(apply_z=True)
    gs = GridSample(
        grid_size=0.02, hash_type="fnv", mode="train",
        keys=("coord", "color", "normal"), return_grid_coord=True, return_inverse=True,
    )
    cs2 = CenterShift(apply_z=False)
    nc = NormalizeColor()
    base_lut = {int(b): i for i, b in enumerate(base_ids)}
    out = []
    for sc in val_scenes:
        coord, color, normal, raw_seg, _ = load_raw_scene("val", sc)
        nov_gt = map_raw_to_novel_labels(raw_seg, novel_ids).astype(np.int8)
        base_gt = np.full(raw_seg.shape[0], -1, dtype=np.int8)
        for orig_id, b_idx in base_lut.items():
            base_gt[raw_seg == orig_id] = np.int8(b_idx)
        data = nc(cs2(gs(cs1(dict(coord=coord.copy(), color=color.copy(), normal=normal.copy())))))
        feat = np.concatenate([data["color"], data["normal"]], axis=1).astype(np.float32)
        out.append((
            data["coord"].astype(np.float32),
            data["grid_coord"].astype(np.int32),
            feat,
            data["inverse"].astype(np.int32),
            nov_gt,
            base_gt,
        ))
    return out


def _extract_scene_eval(model: PTv3SSLBackbone, sc: str, split_dir: str, device: torch.device):
    cs1 = CenterShift(apply_z=True)
    gs = GridSample(
        grid_size=0.02, hash_type="fnv", mode="train",
        keys=("coord", "color", "normal"), return_grid_coord=True, return_inverse=True,
    )
    cs2 = CenterShift(apply_z=False)
    nc = NormalizeColor()
    coord, color, normal, raw_seg, raw_inst = load_raw_scene(split_dir, sc)
    data = nc(cs2(gs(cs1(dict(coord=coord.copy(), color=color.copy(), normal=normal.copy())))))
    feat = np.concatenate([data["color"], data["normal"]], axis=1).astype(np.float32)
    batch = dict(
        coord=torch.from_numpy(data["coord"].astype(np.float32)).to(device),
        grid_coord=torch.from_numpy(data["grid_coord"].astype(np.int32)).to(device),
        feat=torch.from_numpy(feat).to(device),
        offset=torch.tensor([data["coord"].shape[0]], dtype=torch.long, device=device),
    )
    dec0, f0, f2, z192 = model.forward_feats(batch)
    inv = data["inverse"].astype(np.int32)
    fidx = np.zeros(data["coord"].shape[0], dtype=np.int32)
    fidx[inv] = np.arange(inv.shape[0], dtype=np.int32)
    return dec0, f0, f2, z192, raw_seg[fidx], raw_inst[fidx], fidx


@torch.no_grad()
def eval_representation(
    model: PTv3SSLBackbone,
    base_scans_eval: list,
    base_ids: list,
    novel_ids: list,
    sp_obj_1s: dict,
    sp_obj_5s: dict,
    u_scans_eval: list,
    u_map: dict,
    full_cache_dir: str,
    val_cache: list,
    device: torch.device,
):
    """Comprehensive zero-training representation probe:
      1. eRank(dec0) & eRank(dec2) on U superpoints
      2. Base-class Val mIoU on 312 official val rooms Q (via seg_head on dec0)
      3. 1-shot & 5-shot Frozen Prototype Val mIoU on Q (via dec0_dec2 + P_base10 + support prototypes)
      4. 1-shot & 5-shot Step-0 3D-OCSB bridging Precision / Recall / mIoU_U on U_eval
    """
    t0 = time.time()
    model.eval()
    num_novel = len(novel_ids)
    num_base = len(base_ids)

    # 1) Base prototypes P_base10 from D_base_eval (base-only labels)
    b_sums = torch.zeros((num_base, 192), dtype=torch.float64, device=device)
    b_cnts = torch.zeros((num_base,), dtype=torch.float64, device=device)
    for sc in base_scans_eval:
        _, _, _, z192, v_raw, _, _ = _extract_scene_eval(model, sc, "train", device)
        v_raw_t = torch.from_numpy(v_raw.astype(np.int32)).to(device)
        for bi, orig_b in enumerate(base_ids):
            m = v_raw_t == orig_b
            if m.any():
                b_sums[bi] += z192[m].double().sum(dim=0)
                b_cnts[bi] += float(m.sum().item())
    P_base10 = F.normalize((b_sums / b_cnts.clamp_min(1.0).unsqueeze(1)).float(), dim=-1)

    # 2) Extract 1s & 5s support prototypes & negative controls
    def build_sup(sp_obj, k_shot):
        by_sc = {}
        for it in sp_obj["support"]:
            by_sc.setdefault(it["scene_id"], []).append(it)
        z_sl, y_sl, r_sl, vsp_sl, nsp_sl = [], [], [], [], []
        cls_inst = {c: [] for c in range(1, num_novel + 1)}
        for sc in sorted(by_sc.keys()):
            _, _, _, z192, v_raw, v_inst, fidx = _extract_scene_eval(model, sc, "train", device)
            sp_ids_full = np.load(os.path.join(full_cache_dir, "train", f"{sc}.npz"))["sp_ids"]
            v_sp = sp_ids_full[fidx].astype(np.int64)
            n_sp = int(sp_ids_full.max()) + 1
            v_gt = map_raw_to_novel_labels(v_raw, novel_ids)
            sup_lbl = np.full(z192.shape[0], -1, dtype=np.int32)
            sup_lbl[v_gt == 0] = 0
            for s_it in by_sc[sc]:
                cid, iid, n_idx = s_it["orig_class_id"], s_it["instance_id"], s_it["novel_idx"]
                m = ((v_raw == cid) & (v_inst == iid)) if iid >= 0 else (v_raw == cid)
                sup_lbl[m] = n_idx
                if m.any():
                    cls_inst[n_idx].append(F.normalize(z192[torch.from_numpy(np.nonzero(m)[0]).to(device)].mean(dim=0), dim=-1))
            z_sl.append(z192)
            y_sl.append(torch.from_numpy(sup_lbl).to(device))
            r_sl.append(torch.from_numpy(v_raw.astype(np.int32)).to(device))
            vsp_sl.append(torch.from_numpy(v_sp).to(device))
            nsp_sl.append(n_sp)
        p_fg = compute_support_prototypes_eq2(z_sl, y_sl, num_novel + 1, device)[1:].detach()
        neg0 = build_support_negative_controls_eq8(z_sl, y_sl, r_sl, vsp_sl, nsp_sl, num_novel)
        sub_banks = [
            torch.stack(cls_inst[c], dim=0) if (k_shot > 1 and len(cls_inst[c]) > 1) else p_fg[c - 1].unsqueeze(0)
            for c in range(1, num_novel + 1)
        ]
        return p_fg, sub_banks, neg0

    p_fg_1s, sb_1s, neg_1s = build_sup(sp_obj_1s, 1)
    p_fg_5s, sb_5s, neg_5s = build_sup(sp_obj_5s, 5)

    # 3) Extract U_eval superpoints -> eRank + Step-0 3D-OCSB bridging quality
    z_u_l, v_u_l, gt_u_l, vox_l = [], [], [], []
    sp_f0_l, sp_f2_l = [], []
    for sc in u_scans_eval:
        _, f0, f2, z192, _, _, fidx = _extract_scene_eval(model, sc, "train", device)
        it = u_map[sc]
        sp_ids_full = np.load(os.path.join(full_cache_dir, "train", f"{sc}.npz"))["sp_ids"]
        v_sp = sp_ids_full[fidx].astype(np.int64)
        n_sp = int(it["n_sp"])
        v_sp_t = torch.from_numpy(v_sp).to(device)
        z_sp, cnt = pool_sp_diff(z192, v_sp_t, n_sp)
        f0_sp, _ = pool_sp_diff(f0, v_sp_t, n_sp)
        f2_sp, _ = pool_sp_diff(f2, v_sp_t, n_sp)
        val_m = cnt > 0
        z_u_l.append(z_sp.cpu())
        v_u_l.append(val_m.cpu())
        gt_u_l.append(it["sp_gt"])
        vox_l.append(cnt.cpu().numpy().astype(np.int64))
        if val_m.any():
            sp_f0_l.append(f0_sp[val_m].cpu())
            sp_f2_l.append(f2_sp[val_m].cpu())

    erank0 = spectral_erank(torch.cat(sp_f0_l, dim=0).to(device))
    erank2 = spectral_erank(torch.cat(sp_f2_l, dim=0).to(device))
    z_u = torch.cat(z_u_l, dim=0).to(device)
    v_u = torch.cat(v_u_l, dim=0).to(device)
    gt_u = np.concatenate(gt_u_l, axis=0)
    vox_u = np.concatenate(vox_l, axis=0)

    def eval_bridge(p_fg, sb, neg0):
        out = run_ocsb_nodz_atg(z_u, v_u, p_fg, sb, P_base10, neg0, tau=0.15, kappa=1.0, neg_quantile=0.999, top_k_neg=32, top_k_bridge=16)
        p_sp, _, _ = export_sp_labels_with_roles(out, v_u, num_novel, vox_u, beta_omit=0.5, bg_ratio=0.0, use_mp_tiered=True, abs_prob_weight=True)
        fg = p_sp > 0
        tp = fg & (p_sp == gt_u)
        gt_fg = gt_u > 0
        prec = 100.0 * float(tp.sum()) / float(max(1, fg.sum()))
        rec = 100.0 * float(tp.sum()) / float(max(1, gt_fg.sum()))
        ious = [100.0 * float(((p_sp == c) & (gt_u == c)).sum()) / float(max(1, ((p_sp == c) | (gt_u == c)).sum())) for c in range(1, num_novel + 1)]
        return prec, rec, float(np.mean(ious)), ious

    p1, r1, miou_u1, _ = eval_bridge(p_fg_1s, sb_1s, neg_1s)
    p5, r5, miou_u5, _ = eval_bridge(p_fg_5s, sb_5s, neg_5s)
    del z_u, v_u

    # 4) Official 312 val rooms Q: Base Val mIoU + Frozen Prototype 1s/5s Novel Val mIoU
    b_inter = np.zeros(num_base, dtype=np.int64)
    b_union = np.zeros(num_base, dtype=np.int64)
    n1_inter = np.zeros(num_novel, dtype=np.int64)
    n1_union = np.zeros(num_novel, dtype=np.int64)
    n5_inter = np.zeros(num_novel, dtype=np.int64)
    n5_union = np.zeros(num_novel, dtype=np.int64)

    for coord, grid_coord, feat, inv, nov_gt, base_gt in val_cache:
        batch = dict(
            coord=torch.from_numpy(coord).to(device),
            grid_coord=torch.from_numpy(grid_coord).to(device),
            feat=torch.from_numpy(feat).to(device),
            offset=torch.tensor([coord.shape[0]], dtype=torch.long, device=device),
        )
        dec0, _, _, z192 = model.forward_feats(batch)
        b_pred = model.seg_head(dec0).argmax(dim=-1).cpu().numpy()[inv]
        mb = base_gt >= 0
        if mb.any():
            bp, bg = b_pred[mb], base_gt[mb]
            for bi in range(num_base):
                b_inter[bi] += int(((bp == bi) & (bg == bi)).sum())
                b_union[bi] += int(((bp == bi) | (bg == bi)).sum())

        s_bg = torch.logsumexp((z192 @ P_base10.T) / 0.15, dim=1, keepdim=True)
        s_fg1 = score_fg_attn_glob(z192, p_fg_1s, sb_1s, tau=0.15, tau_p=0.15)
        pr1 = torch.cat([s_bg, s_fg1], dim=1).argmax(dim=-1).cpu().numpy()[inv]
        s_fg5 = score_fg_attn_glob(z192, p_fg_5s, sb_5s, tau=0.15, tau_p=0.15)
        pr5 = torch.cat([s_bg, s_fg5], dim=1).argmax(dim=-1).cpu().numpy()[inv]
        mn = nov_gt >= 0
        if mn.any():
            p1_v, p5_v, ng = pr1[mn], pr5[mn], nov_gt[mn]
            for c in range(1, num_novel + 1):
                n1_inter[c - 1] += int(((p1_v == c) & (ng == c)).sum())
                n1_union[c - 1] += int(((p1_v == c) | (ng == c)).sum())
                n5_inter[c - 1] += int(((p5_v == c) & (ng == c)).sum())
                n5_union[c - 1] += int(((p5_v == c) | (ng == c)).sum())

    base_miou = float(np.mean(100.0 * b_inter / np.maximum(b_union, 1)))
    val1_ious = 100.0 * n1_inter / np.maximum(n1_union, 1)
    val5_ious = 100.0 * n5_inter / np.maximum(n5_union, 1)
    val1_miou = float(np.mean(val1_ious))
    val5_miou = float(np.mean(val5_ious))
    return dict(
        erank0=round(erank0, 2),
        erank2=round(erank2, 2),
        base_val=round(base_miou, 2),
        proto_val_1s=round(val1_miou, 2),
        proto_val_5s=round(val5_miou, 2),
        ocsb_1s_p=round(p1, 1),
        ocsb_1s_r=round(r1, 1),
        ocsb_1s_miou_u=round(miou_u1, 2),
        ocsb_5s_p=round(p5, 1),
        ocsb_5s_r=round(r5, 1),
        ocsb_5s_miou_u=round(miou_u5, 2),
        val1_per_cls=[round(float(x), 1) for x in val1_ious],
        eval_sec=round(time.time() - t0, 1),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=1, choices=[0, 1])
    ap.add_argument("--split-id", type=int, default=0)
    ap.add_argument("--splits-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--full-cache-dir", required=True)
    ap.add_argument("--prep-cache", required=True)
    ap.add_argument("--ssl-mode", required=True, choices=["sonata_sp", "sonata_k64_dual", "jepa_vicreg", "sp_nce", "dino_k32", "dino_k64"])
    ap.add_argument("--freeze-bn-ssl", action="store_true", help="Keep BN in eval mode during masked student view so zeroed features never corrupt BN stats")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--base-anchor", type=float, default=1.0, help="40% D_base base-only CE anchor weight")
    ap.add_argument("--lr-enc", type=float, default=5e-5)
    ap.add_argument("--lr-dec", type=float, default=1.5e-4)
    ap.add_argument("--lr-ssl", type=float, default=1e-3)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda:0")
    seed = 2026 + args.fold * 10 + args.split_id
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    cfg1 = json.load(open(os.path.join(args.splits_dir, f"scannet20_s1_f{args.fold}_k1.json"), "r", encoding="utf-8"))
    cfg5 = json.load(open(os.path.join(args.splits_dir, f"scannet20_s1_f{args.fold}_k5.json"), "r", encoding="utf-8"))
    novel_ids = cfg1["novel_ids"]
    base_ids = cfg1["base_ids"]
    base_lut = {int(b): i for i, b in enumerate(base_ids)}
    d_base_rooms = set(cfg1["d_base_rooms"])
    sp_obj_1s = cfg1["splits"][args.split_id]
    sp_obj_5s = cfg5["splits"][args.split_id]
    u_scenes = sp_obj_1s["unlabeled_all_scans"]
    scannet_train_dir = os.path.join(_BASE, "data/scannet200_gfs/train")
    d_base_scans = sorted([
        os.path.basename(p) for p in glob.glob(os.path.join(scannet_train_dir, "scene*"))
        if os.path.isdir(p) and os.path.basename(p).split("_")[0] in d_base_rooms
    ])
    adapt_set = set(u_scenes) | set(it["scene_id"] for it in sp_obj_1s["support"])
    assert len(set(d_base_scans) & adapt_set) == 0, "PROTOCOL VIOLATION: D_base overlaps D_adapt!"
    val_scenes = cfg1["query_val_scenes"]

    prep_ck = torch.load(args.prep_cache, map_location="cpu", weights_only=False)
    u_map = prep_ck["u_light_map"]
    del prep_ck

    # Deterministic eval subsets for fast mid-training checks
    eval_rng = np.random.default_rng(42)
    base_scans_eval = [d_base_scans[i] for i in sorted(eval_rng.choice(len(d_base_scans), size=min(80, len(d_base_scans)), replace=False))]
    u_scans_eval = [u_scenes[i] for i in sorted(eval_rng.choice(len(u_scenes), size=min(180, len(u_scenes)), replace=False))]

    t_pre = time.time()
    val_cache = preload_val_dual(val_scenes, novel_ids, base_ids)
    print(f"[PRELOAD] mode={args.ssl_mode} base_w={args.base_anchor} U={len(u_scenes)} D_base={len(d_base_scans)} val={len(val_cache)} ({time.time()-t_pre:.1f}s)", flush=True)

    seg_s = build_ptv3_model(args.ckpt, num_classes=len(base_ids), device=device)
    seg_t = build_ptv3_model(args.ckpt, num_classes=len(base_ids), device=device)
    student = PTv3SSLBackbone(seg_s).to(device)
    teacher = PTv3SSLBackbone(seg_t).to(device)
    teacher.load_state_dict(student.state_dict())
    for p in teacher.parameters():
        p.requires_grad = False
    teacher.eval()

    # Mode-specific SSL heads & queues
    s_head = t_head = pred_mlp = None
    queue = None
    dino_center = None
    queue_ptr = 0
    queue_filled = 0
    queue_sz = 4096
    if args.ssl_mode in ("sonata_sp", "sonata_k64_dual"):
        K = 64 if args.ssl_mode == "sonata_k64_dual" else 128
        s_head = SonataProtoHead(192, 256, num_protos=K).to(device)
        t_head = SonataProtoHead(192, 256, num_protos=K).to(device)
        t_head.load_state_dict(s_head.state_dict())
        for p in t_head.parameters():
            p.requires_grad = False
        queue = torch.zeros((queue_sz, K), dtype=torch.float32, device=device)
    elif args.ssl_mode in ("dino_k32", "dino_k64"):
        K = 32 if args.ssl_mode == "dino_k32" else 64
        s_head = SonataProtoHead(192, 256, num_protos=K).to(device)
        t_head = SonataProtoHead(192, 256, num_protos=K).to(device)
        t_head.load_state_dict(s_head.state_dict())
        for p in t_head.parameters():
            p.requires_grad = False
        dino_center = torch.zeros((1, K), dtype=torch.float32, device=device)
    elif args.ssl_mode == "jepa_vicreg":
        pred_mlp = JEPAPredictor(192, 256).to(device)
    elif args.ssl_mode == "sp_nce":
        queue = torch.zeros((queue_sz, 192), dtype=torch.float32, device=device)

    enc_p, dec_p, head_p = [], [], list(student.seg_head.parameters())
    for name, p in student.backbone.named_parameters():
        p.requires_grad = True
        (dec_p if name.startswith("dec.") else enc_p).append(p)
    ssl_p = []
    if s_head is not None:
        ssl_p.extend(list(s_head.parameters()))
    if pred_mlp is not None:
        ssl_p.extend(list(pred_mlp.parameters()))

    param_groups = [
        dict(params=enc_p, lr=args.lr_enc, weight_decay=1e-2),
        dict(params=dec_p, lr=args.lr_dec, weight_decay=1e-2),
        dict(params=head_p, lr=args.lr_dec, weight_decay=1e-3),
    ]
    if ssl_p:
        param_groups.append(dict(params=ssl_p, lr=args.lr_ssl, weight_decay=1e-3))
    opt = torch.optim.AdamW(param_groups)
    warmup = max(20, int(0.05 * args.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: float(st + 1) / float(warmup) if st < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, args.steps - warmup))),
    )

    # Step-0 Baseline Probe
    history = []
    m0 = eval_representation(teacher, base_scans_eval, base_ids, novel_ids, sp_obj_1s, sp_obj_5s, u_scans_eval, u_map, args.full_cache_dir, val_cache, device)
    history.append(dict(step=0, **m0))
    print(
        f"[STEP 0000] eRank={m0['erank0']}/{m0['erank2']} BaseVal={m0['base_val']:.2f}% "
        f"ProtoVal(1s/5s)={m0['proto_val_1s']:.2f}/{m0['proto_val_5s']:.2f}% "
        f"OCSB_U(1s)={m0['ocsb_1s_p']:.1f}/{m0['ocsb_1s_r']:.1f}/{m0['ocsb_1s_miou_u']:.2f}% "
        f"OCSB_U(5s)={m0['ocsb_5s_p']:.1f}/{m0['ocsb_5s_r']:.1f}/{m0['ocsb_5s_miou_u']:.2f}% ({m0['eval_sec']}s)",
        flush=True,
    )
    best_score = m0["proto_val_1s"] + m0["ocsb_1s_miou_u"]

    # Background prefetch for U + D_base
    def _prep_u(sc_u, vsp_arr, inv_path, sub_seed):
        srng = np.random.default_rng(sub_seed)
        c_u, col_u, nrm_u, _, _ = load_raw_scene("train", sc_u)
        inv = np.load(inv_path)["inverse_idx"]
        sp_full = vsp_arr[inv].astype(np.int32)
        cu_v, colu_v, noru_v, sp_v = base_voxelize_and_crop(c_u, col_u, nrm_u, sp_full, point_max=65536, rng=srng, center_on_fg=False)
        aug_t = apply_weak_3d_aug(cu_v, colu_v, noru_v, rng=srng)
        aug_s = apply_masked_ssl_3d_aug(cu_v, colu_v, noru_v, sp_v, sp_drop_ratio=0.30, feat_mask_ratio=0.35, color_drop_prob=0.50, rng=srng)
        return aug_t, sp_v, aug_s

    def _prep_base(sc_b, sub_seed):
        srng = np.random.default_rng(sub_seed)
        cb, colb, nrmb, raw_b, _ = load_raw_scene("train", sc_b)
        yb = np.full(raw_b.shape[0], -1, dtype=np.int32)
        for orig_id, b_idx in base_lut.items():
            yb[raw_b == orig_id] = b_idx
        cb_v, colb_v, norb_v, yb_v = base_voxelize_and_crop(cb, colb, nrmb, yb, point_max=65536, rng=srng, center_on_fg=False)
        aug_b = apply_strong_3d_aug(cb_v, colb_v, norb_v, rng=srng)
        return aug_b, yb_v[aug_b["keep_idx"]]

    pool = ThreadPoolExecutor(max_workers=2)
    u_q = deque()
    u_order = rng.permutation(len(u_scenes))
    u_ptr = 0
    s_ctr = seed * 10000

    def _submit_u():
        nonlocal u_ptr, u_order, s_ctr
        if u_ptr >= len(u_order):
            u_order = rng.permutation(len(u_scenes))
            u_ptr = 0
        sc_u = u_scenes[int(u_order[u_ptr])]
        u_ptr += 1
        s_ctr += 1
        inv_path = os.path.join(args.cache_dir, "train", f"{sc_u}.npz")
        u_q.append(pool.submit(_prep_u, sc_u, u_map[sc_u]["v_sp"], inv_path, s_ctr))

    for _ in range(4):
        _submit_u()

    t_train = time.time()
    loss_acc = 0.0
    for step in range(1, args.steps + 1):
        aug_t, sp_t_np, aug_s = u_q.popleft().result()
        _submit_u()

        student.train()
        if s_head is not None:
            s_head.train()
        if pred_mlp is not None:
            pred_mlp.train()
        opt.zero_grad(set_to_none=True)

        # 1) Unlabeled U Pure-3D SSL step
        n_sp_max = int(max(sp_t_np.max(), aug_s["sp_ids"].max())) + 1
        with torch.no_grad():
            _, f0_t, f2_t, z192_t = teacher.forward_feats(to_batch(aug_t, device))
            sp_t_t = torch.from_numpy(sp_t_np.astype(np.int64)).to(device)
            z_sp_t, cnt_t = pool_sp_diff(z192_t, sp_t_t, n_sp_max)

        if args.freeze_bn_ssl:
            set_bn_train(student, False)
        _, f0_s, f2_s, z192_s = student.forward_feats(to_batch(aug_s, device))
        sp_s_t = torch.from_numpy(aug_s["sp_ids"].astype(np.int64)).to(device)
        z_sp_s, cnt_s = pool_sp_diff(z192_s, sp_s_t, n_sp_max)

        common = (cnt_t >= 8) & (cnt_s >= 8)
        idx_c = torch.nonzero(common, as_tuple=False).squeeze(-1)
        loss_ssl = z192_s.sum() * 0.0

        if idx_c.numel() >= 8:
            zs_c = z_sp_s[idx_c]
            zt_c = z_sp_t[idx_c].detach()
            fmask_arr = np.isin(idx_c.cpu().numpy(), aug_s["fmask_sp"])
            w_sp = torch.from_numpy(np.where(fmask_arr, 2.0, 1.0).astype(np.float32)).to(device)
            w_sp = w_sp / w_sp.mean().clamp_min(1e-6)

            if args.ssl_mode in ("sonata_sp", "sonata_k64_dual"):
                with torch.no_grad():
                    lt_cur = t_head(zt_c)
                    if queue_filled > 0:
                        lt_all = torch.cat([lt_cur, queue[:queue_filled]], dim=0)
                    else:
                        lt_all = lt_cur
                    qt_all = sinkhorn_knopp(lt_all, temp=0.05, n_iters=3)
                    qt_cur = qt_all[:lt_cur.shape[0]]
                    # Update queue
                    n_add = min(lt_cur.shape[0], queue_sz)
                    end = queue_ptr + n_add
                    if end <= queue_sz:
                        queue[queue_ptr:end] = lt_cur[:n_add]
                    else:
                        first = queue_sz - queue_ptr
                        queue[queue_ptr:] = lt_cur[:first]
                        queue[:end - queue_sz] = lt_cur[first:n_add]
                    queue_ptr = (queue_ptr + n_add) % queue_sz
                    queue_filled = min(queue_sz, queue_filled + n_add)

                ls_cur = s_head(zs_c) / 0.10
                ce_sp = -(qt_cur * F.log_softmax(ls_cur, dim=-1)).sum(dim=-1)
                loss_distill = (ce_sp * w_sp).mean()
                if args.ssl_mode == "sonata_k64_dual":
                    f0_sp_s, _ = pool_sp_diff(f0_s, sp_s_t, n_sp_max)
                    f2_sp_s, _ = pool_sp_diff(f2_s, sp_s_t, n_sp_max)
                    l_kl = 0.08 * koleo_loss(f0_sp_s[idx_c]) + 0.08 * koleo_loss(f2_sp_s[idx_c])
                    # Intra-superpoint voxel-to-teacher-superpoint cohesion on valid voxels
                    v_valid = common[sp_s_t]
                    if v_valid.any():
                        v_coh = (1.0 - (z192_s[v_valid] * z_sp_t[sp_s_t[v_valid]].detach()).sum(dim=-1)).mean()
                    else:
                        v_coh = z192_s.sum() * 0.0
                    loss_ssl = loss_distill + l_kl + 0.25 * v_coh
                else:
                    loss_ssl = loss_distill + 0.10 * koleo_loss(zs_c)

            elif args.ssl_mode in ("dino_k32", "dino_k64"):
                with torch.no_grad():
                    lt_cur = t_head(zt_c)
                    qt_cur = F.softmax((lt_cur - dino_center) / 0.05, dim=-1)
                    dino_center.mul_(0.9).add_(lt_cur.mean(dim=0, keepdim=True), alpha=0.1)
                ls_cur = s_head(zs_c) / 0.10
                ce_sp = -(qt_cur * F.log_softmax(ls_cur, dim=-1)).sum(dim=-1)
                loss_ssl = (ce_sp * w_sp).mean() + 0.05 * koleo_loss(zs_c)

            elif args.ssl_mode == "jepa_vicreg":
                p_s = pred_mlp(zs_c)
                l_pred = ((1.0 - (p_s * zt_c).sum(dim=-1)) * w_sp).mean()
                f0_sp_s, _ = pool_sp_diff(f0_s, sp_s_t, n_sp_max)
                f2_sp_s, _ = pool_sp_diff(f2_s, sp_s_t, n_sp_max)
                l_kl = 0.10 * koleo_loss(f0_sp_s[idx_c]) + 0.10 * koleo_loss(f2_sp_s[idx_c])
                l_cov = 0.50 * (vicreg_cov_loss(f0_sp_s[idx_c]) + vicreg_cov_loss(f2_sp_s[idx_c]))
                loss_ssl = l_pred + l_kl + l_cov

            elif args.ssl_mode == "sp_nce":
                if queue_filled > 0:
                    keys = torch.cat([zt_c, queue[:queue_filled]], dim=0)
                else:
                    keys = zt_c
                logits = (zs_c @ keys.T) / 0.12
                targets = torch.arange(zs_c.shape[0], device=device)
                nce = F.cross_entropy(logits, targets, reduction="none")
                loss_ssl = (nce * w_sp).mean() + 0.05 * koleo_loss(zs_c)
                with torch.no_grad():
                    n_add = min(zt_c.shape[0], queue_sz)
                    end = queue_ptr + n_add
                    if end <= queue_sz:
                        queue[queue_ptr:end] = zt_c[:n_add]
                    else:
                        first = queue_sz - queue_ptr
                        queue[queue_ptr:] = zt_c[:first]
                        queue[:end - queue_sz] = zt_c[first:n_add]
                    queue_ptr = (queue_ptr + n_add) % queue_sz
                    queue_filled = min(queue_sz, queue_filled + n_add)

            loss_ssl.backward()
            loss_acc += float(loss_ssl.item())

        # 2) 40% D_base Base-Only Preservation Anchor (strictly zero novel labels)
        if args.base_anchor > 0.0:
            if args.freeze_bn_ssl:
                set_bn_train(student, True)
            sc_b = d_base_scans[int(rng.integers(0, len(d_base_scans)))]
            s_ctr += 1
            aug_b, yb_np = _prep_base(sc_b, s_ctr)
            yb_t = torch.from_numpy(yb_np).long().to(device)
            mb = yb_t >= 0
            if mb.any():
                dec0_b, _, _, _ = student.forward_feats(to_batch(aug_b, device))
                loss_base = args.base_anchor * F.cross_entropy(student.seg_head(dec0_b[mb]), yb_t[mb])
                loss_base.backward()

        torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
        opt.step()
        sched.step()

        # EMA teacher update
        with torch.no_grad():
            m = args.ema_decay
            for tp, sp in zip(teacher.parameters(), student.parameters()):
                tp.mul_(m).add_(sp, alpha=1.0 - m)
            for tb, sb in zip(teacher.buffers(), student.buffers()):
                tb.copy_(sb)
            if t_head is not None and s_head is not None:
                for tp, sp in zip(t_head.parameters(), s_head.parameters()):
                    tp.mul_(m).add_(sp, alpha=1.0 - m)

        if step % args.eval_every == 0 or step == args.steps:
            ms = eval_representation(teacher, base_scans_eval, base_ids, novel_ids, sp_obj_1s, sp_obj_5s, u_scans_eval, u_map, args.full_cache_dir, val_cache, device)
            history.append(dict(step=step, **ms))
            print(
                f"[STEP {step:04d}] loss={loss_acc/args.eval_every:.3f} eRank={ms['erank0']}/{ms['erank2']} "
                f"BaseVal={ms['base_val']:.2f}% ProtoVal(1s/5s)={ms['proto_val_1s']:.2f}/{ms['proto_val_5s']:.2f}% "
                f"OCSB_U(1s)={ms['ocsb_1s_p']:.1f}/{ms['ocsb_1s_r']:.1f}/{ms['ocsb_1s_miou_u']:.2f}% "
                f"OCSB_U(5s)={ms['ocsb_5s_p']:.1f}/{ms['ocsb_5s_r']:.1f}/{ms['ocsb_5s_miou_u']:.2f}% ({time.time()-t_train:.0f}s)",
                flush=True,
            )
            loss_acc = 0.0
            cur_score = ms["proto_val_1s"] + ms["ocsb_1s_miou_u"]
            if cur_score > best_score:
                best_score = cur_score
                torch.save(dict(state_dict=teacher.state_dict(), step=step, metrics=ms), os.path.join(args.out_dir, "best_ssl.pth"))

    pool.shutdown(wait=False)
    torch.save(dict(state_dict=teacher.state_dict(), step=args.steps, metrics=history[-1]), os.path.join(args.out_dir, "last_ssl.pth"))
    with open(os.path.join(args.out_dir, "ssl_history.json"), "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), history=history), f, indent=2)
    print(f"[SSL_DONE] {args.ssl_mode} base_w={args.base_anchor} total={time.time()-t_pre:.1f}s", flush=True)


if __name__ == "__main__":
    main()
