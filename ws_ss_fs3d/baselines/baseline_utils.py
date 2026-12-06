"""Shared lightweight utilities for offline Scheme-1 pseudo-label baseline miners."""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ws_ss_fs3d.core.eval import map_raw_to_novel_labels
from ws_ss_fs3d.data.datasets import load_scannet_labels
from ws_ss_fs3d.engine.models import BalancedCosineHead


def load_raw_labels(dataset: str, split_dir: str, scene_id: str) -> tuple:
    if dataset == "scannet20":
        return load_scannet_labels(split_dir, scene_id)
    raise ValueError(f"Unsupported dataset in baseline_utils: {dataset}")


def get_layer_feat(npz, layer: str, is_sp: bool = False) -> np.ndarray:
    pref = "sp_" if is_sp else "voxel_"
    if layer == "dec0":
        f = npz[pref + "dec0"].astype(np.float32)
        return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-6)
    if layer == "dec2":
        f = npz[pref + "dec2"].astype(np.float32)
        return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-6)
    if layer == "dec0_dec2":
        f0 = npz[pref + "dec0"].astype(np.float32)
        f2 = npz[pref + "dec2"].astype(np.float32)
        f0 /= np.maximum(np.linalg.norm(f0, axis=1, keepdims=True), 1e-6)
        f2 /= np.maximum(np.linalg.norm(f2, axis=1, keepdims=True), 1e-6)
        f = np.concatenate([f0, f2], axis=1)
        return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-6)
    raise ValueError(layer)


def fast_kmeans(x: np.ndarray, k: int, iters: int = 15, seed: int = 42) -> np.ndarray:
    if x.shape[0] <= k:
        return x.copy()
    rng = np.random.default_rng(seed)
    centers = x[rng.choice(x.shape[0], size=k, replace=False)].copy()
    for _ in range(iters):
        assign = (x @ centers.T).argmax(axis=1)
        new_c = centers.copy()
        for j in range(k):
            m = assign == j
            if m.any():
                c = x[m].mean(axis=0)
                new_c[j] = c / max(np.linalg.norm(c), 1e-6)
        centers = new_c
    return centers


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
    num_classes = num_novel + 1
    head = BalancedCosineHead(s_feats.shape[1], num_classes, scale=12.0).to(device)
    with torch.no_grad():
        for c in range(num_classes):
            m = s_labels == c
            if m.any():
                proto = s_feats[m].mean(axis=0)
                head.weight[c] = torch.from_numpy(proto / max(np.linalg.norm(proto), 1e-6)).to(device)
        head.bias[0] = 0.5

    s_x, s_y = torch.from_numpy(s_feats).to(device), torch.from_numpy(s_labels).long().to(device)
    s_buckets = [torch.nonzero(s_y == c, as_tuple=False).squeeze(1) for c in range(num_classes)]
    active_s = [c for c in range(1, num_novel + 1) if s_buckets[c].numel() > 0]
    has_u = u_feats is not None and u_feats.shape[0] > 0
    if has_u:
        u_x, u_y = torch.from_numpy(u_feats).to(device), torch.from_numpy(u_labels).long().to(device)
        u_w = torch.from_numpy(u_weights).float().to(device) if u_weights is not None else torch.ones_like(u_y, dtype=torch.float32)
        u_buckets = [torch.nonzero(u_y == c, as_tuple=False).squeeze(1) for c in range(num_classes)]
        active_u = [c for c in range(1, num_novel + 1) if u_buckets[c].numel() > 0]

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    per_cls, bg_n = 32, max(128, 32 * len(active_s))
    head.train()
    for _ in range(steps):
        xs, ys, ws = [], [], []
        if s_buckets[0].numel() > 0:
            idx = s_buckets[0][torch.randint(0, s_buckets[0].numel(), (bg_n,), device=device)]
            xs.append(s_x[idx]); ys.append(s_y[idx]); ws.append(torch.ones(bg_n, device=device))
        for c in active_s:
            idx = s_buckets[c][torch.randint(0, s_buckets[c].numel(), (per_cls,), device=device)]
            xs.append(s_x[idx]); ys.append(s_y[idx]); ws.append(torch.ones(per_cls, device=device))
        if has_u:
            if u_buckets[0].numel() > 0:
                idx = u_buckets[0][torch.randint(0, u_buckets[0].numel(), (bg_n,), device=device)]
                xs.append(u_x[idx]); ys.append(u_y[idx]); ws.append(u_w[idx] * (0.5 * u_loss_scale))
            for c in active_u:
                idx = u_buckets[c][torch.randint(0, u_buckets[c].numel(), (per_cls,), device=device)]
                xs.append(u_x[idx]); ys.append(u_y[idx]); ws.append(u_w[idx] * u_loss_scale)
        bx, by, bw = torch.cat(xs, dim=0), torch.cat(ys, dim=0), torch.cat(ws, dim=0)
        loss = (F.cross_entropy(head(bx), by, reduction="none") * bw).sum() / bw.sum().clamp_min(1.0)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    head.eval()
    return head


@torch.no_grad()
def predict_probs(head: nn.Module, feats: np.ndarray, device: torch.device, batch_size: int = 200000) -> np.ndarray:
    return np.concatenate([
        F.softmax(head(torch.from_numpy(feats[st:st + batch_size]).to(device)), dim=-1).cpu().numpy()
        for st in range(0, feats.shape[0], batch_size)
    ], axis=0)


def load_support_voxels(dataset: str, cache_dir: str, split_obj: dict, novel_ids: list, layer: str) -> tuple:
    by_scene = {}
    for item in split_obj["support"]:
        by_scene.setdefault(item["scene_id"], []).append(item)
    xs, ys = [], []
    for sc, items in by_scene.items():
        npz = np.load(os.path.join(cache_dir, "train", f"{sc}.npz"))
        v_feat, inv = get_layer_feat(npz, layer, is_sp=False), npz["inverse_idx"]
        raw_seg, raw_inst = load_raw_labels(dataset, "train", sc)
        full_gt = map_raw_to_novel_labels(raw_seg, novel_ids)
        sup_full = np.full(raw_seg.shape[0], -1, dtype=np.int32)
        sup_full[full_gt == 0] = 0
        for it in items:
            cid, iid, n_idx = it["orig_class_id"], it["instance_id"], it["novel_idx"]
            sup_full[((raw_seg == cid) & (raw_inst == iid)) if iid >= 0 else (raw_seg == cid)] = n_idx
        v_lbl = np.full(v_feat.shape[0], -1, dtype=np.int32)
        v_lbl[inv[sup_full == 0]] = 0
        v_lbl[inv[sup_full > 0]] = sup_full[sup_full > 0]
        idx_nv, idx_bg = np.nonzero(v_lbl > 0)[0], np.nonzero(v_lbl == 0)[0]
        if idx_bg.size > 4000:
            idx_bg = np.random.default_rng(42).choice(idx_bg, 4000, replace=False)
        keep = np.concatenate([idx_nv, idx_bg])
        xs.append(v_feat[keep]); ys.append(v_lbl[keep])
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)
