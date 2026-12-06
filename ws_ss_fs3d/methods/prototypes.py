"""Superpoint pooling, support prototype banks, and clean support negative-control construction."""

import numpy as np
import torch
import torch.nn.functional as F


def project_voxels(h_vox: torch.Tensor) -> torch.Tensor:
    """Normalizes per-voxel features (separately normalizing dec0 64d & dec2 128d for 192d concat)."""
    if h_vox.shape[1] == 192:
        h_vox = torch.cat([F.normalize(h_vox[:, :64], dim=-1), F.normalize(h_vox[:, 64:], dim=-1)], dim=-1)
    return F.normalize(h_vox, dim=-1)


def pool_superpoints_eq1(z_vox: torch.Tensor, v_sp_ids: torch.Tensor, num_sp: int) -> tuple:
    """Aggregates normalized voxel features within each superpoint and L2-normalizes."""
    D = z_vox.shape[1]
    sp_sum = torch.zeros((num_sp, D), dtype=z_vox.dtype, device=z_vox.device)
    sp_cnt = torch.zeros((num_sp,), dtype=z_vox.dtype, device=z_vox.device)
    sp_sum.index_add_(0, v_sp_ids, z_vox)
    sp_cnt.index_add_(0, v_sp_ids, torch.ones_like(v_sp_ids, dtype=z_vox.dtype))
    valid = sp_cnt > 0
    z_sp = F.normalize(sp_sum / sp_cnt.clamp_min(1.0).unsqueeze(-1), dim=-1)
    z_sp = torch.where(valid.unsqueeze(-1), z_sp, torch.zeros_like(z_sp))
    return z_sp, valid, sp_cnt


def compute_support_prototypes_eq2(
    z_sup_list: list,
    y_sup_list: list,
    num_classes: int,
    device: torch.device,
) -> torch.Tensor:
    """Computes global class prototypes p_c^s for c = 0..N from clean support labels."""
    D = z_sup_list[0].shape[1]
    protos = torch.zeros((num_classes, D), dtype=torch.float32, device=device)
    for c in range(num_classes):
        parts = [z[y == c] for z, y in zip(z_sup_list, y_sup_list) if (y == c).any()]
        if parts:
            protos[c] = F.normalize(torch.cat(parts, dim=0).mean(dim=0), dim=-1)
    return protos


def build_support_negative_controls_eq8(
    z_sup_list: list,
    y_sup_list: list,
    raw_seg_sup_list: list,
    v_sp_sup_list: list,
    num_sp_sup_list: list,
    num_novel: int,
    min_neg_vox: int = 5,
) -> dict:
    """Builds clean support negative-control superpoints N_c for each novel class c = 1..N.

    Strictly uses voxels satisfying (raw_seg >= 0) & (sup_lbl >= 0) & (sup_lbl != c),
    excluding both unselected novel instances (-1) and unannotated mesh regions.
    """
    neg_controls = {}
    D = z_sup_list[0].shape[1]
    device = z_sup_list[0].device
    for c in range(1, num_novel + 1):
        chunks = []
        for z_v, y_v, r_v, sp_v, n_sp in zip(
            z_sup_list, y_sup_list, raw_seg_sup_list, v_sp_sup_list, num_sp_sup_list
        ):
            m = (r_v >= 0) & (y_v >= 0) & (y_v != c)
            if not m.any():
                continue
            sp_sum = torch.zeros((n_sp, D), dtype=z_v.dtype, device=device)
            sp_cnt = torch.zeros((n_sp,), dtype=z_v.dtype, device=device)
            sp_sum.index_add_(0, sp_v[m], z_v[m])
            sp_cnt.index_add_(0, sp_v[m], torch.ones_like(sp_v[m], dtype=z_v.dtype))
            keep = sp_cnt >= min_neg_vox
            if keep.any():
                chunks.append(F.normalize(sp_sum[keep] / sp_cnt[keep].unsqueeze(-1), dim=-1))
        neg_controls[c] = torch.cat(chunks, dim=0) if chunks else torch.zeros((0, D), dtype=torch.float32, device=device)
    return neg_controls


@torch.no_grad()
def build_clean_support_multiprotos(sup_items: list, mem_map: dict, num_novel: int, k_shot: int, device) -> tuple:
    """Builds global prototype p_glob [N, D] + per-instance sub-prototype banks (for k_shot > 1)."""
    by_sc = {}
    for it in sup_items:
        by_sc.setdefault(it["scene_id"], []).append(it)
    cls_vox = {c: [] for c in range(1, num_novel + 1)}
    cls_inst = {c: [] for c in range(1, num_novel + 1)}

    for sc, items in by_sc.items():
        it_sc = mem_map[sc]
        z_v = project_voxels(torch.from_numpy(it_sc["h_vox"].astype(np.float32)).to(device))
        v_raw, v_inst = it_sc["v_raw"], it_sc["v_inst"]
        for s_it in items:
            cid, iid, c = s_it["orig_class_id"], s_it["instance_id"], s_it["novel_idx"]
            m = ((v_raw == cid) & (v_inst == iid)) if iid >= 0 else (v_raw == cid)
            idx = np.nonzero(m)[0]
            if idx.size == 0:
                continue
            z_sub = z_v[torch.from_numpy(idx).to(device)]
            cls_vox[c].append(z_sub)
            cls_inst[c].append(F.normalize(z_sub.mean(dim=0), dim=-1))

    p_glob, sub_banks = [], []
    for c in range(1, num_novel + 1):
        pg = F.normalize(torch.cat(cls_vox[c], dim=0).mean(dim=0), dim=-1)
        p_glob.append(pg)
        if k_shot > 1 and len(cls_inst[c]) > 1:
            sub_banks.append(torch.stack(cls_inst[c], dim=0))
        else:
            sub_banks.append(pg.unsqueeze(0))
    return torch.stack(p_glob, dim=0), sub_banks


@torch.no_grad()
def score_fg_local_global(
    z: torch.Tensor,
    p_glob: torch.Tensor,
    sub_banks: list,
    tau: float = 0.15,
    tau_p: float = 0.15,
) -> torch.Tensor:
    """Scores query features against each novel class using Softmax-weighted local prototype fused with global prototype."""
    cols = []
    for c in range(p_glob.shape[0]):
        P = sub_banks[c]
        if P.shape[0] == 1:
            cols.append((z @ p_glob[c]) / tau)
        else:
            pi = F.softmax((z @ P.T) / tau_p, dim=1)
            p_loc = F.normalize(pi @ P, dim=-1)
            p_mix = F.normalize(p_glob[c].unsqueeze(0) + p_loc, dim=-1)
            cols.append((z * p_mix).sum(dim=1) / tau)
    return torch.stack(cols, dim=1)
