"""Faithful 3D-OCSB Core Implementation (Eq 1–19 of 3D OCSB原始idea.md).

Implements with full mathematical fidelity and all 6 Red-Team Audit fixes:
  - Eq (1)  : Per-voxel residual learnable projection W_phi + L2-Norm BEFORE superpoint pooling.
  - Eq (2)  : Support prototypes p_c^s (c = 0..N).
  - Eq (3-4): Frozen initial predictor P_0 (never shifts during W_phi training);
              chunked GPU bridging with stratified cap (no greedy top-128 q_c truncation).
  - Eq (5-7): Support-Anchored Bridged Association s_c^0, s_c^B (logaddexp stable), Delta_c(B, C).
  - Eq (8)  : Clean support negative-control set N_c (raw_seg >= 0 & sup_lbl >= 0 & sup_lbl != c)
              and risk-sensitive penalty eta_c(B) via logsumexp.
  - Eq (9-12): V_c(B, C), differentiable C-conditioned alpha_c(B|C) with strict B=C self-exclusion
               in both numerator & denominator, s_bar_c(C), P_bar, and recovery weight w_c(C).
  - Eq (13) : Bridge contribution weight w_c(B) (kept verbatim for Eq 14-15 Option B;
              per-class max-rescaled ONLY when exporting per-voxel Option A pseudo-label banks).
  - Eq (14-15): Support-Anchored Class Memory M_c and exact query point-level scoring ell_c^q(i).
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualProjection(nn.Module):
    """Eq (1): z_i = Norm(h_i + W_phi h_i), zero-initialized so step 0 == exact pretrained features."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.proj = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return F.normalize(h + self.proj(h), dim=-1)


def extract_raw_voxel_feat(npz, layer: str) -> np.ndarray:
    """Returns raw voxel-level features BEFORE Eq (1) projection (NO slow CPU np.linalg.norm!)."""
    if layer == "dec0":
        return npz["voxel_dec0"].astype(np.float16)
    elif layer == "dec2":
        return npz["voxel_dec2"].astype(np.float16)
    elif layer == "dec0_dec2":
        f0 = npz["voxel_dec0"].astype(np.float16)
        f2 = npz["voxel_dec2"].astype(np.float16)
        return np.concatenate([f0, f2], axis=1)
    else:
        raise ValueError(f"Unsupported layer: {layer}")


def normalize_input_gpu(h_vox: torch.Tensor) -> torch.Tensor:
    """Fast GPU normalization for dec0_dec2 (64+128) or single-layer features."""
    if h_vox.shape[1] == 192:
        f0 = F.normalize(h_vox[:, :64], dim=-1)
        f2 = F.normalize(h_vox[:, 64:], dim=-1)
        return torch.cat([f0, f2], dim=-1)
    return h_vox


def project_voxels(h_vox: torch.Tensor, proj: nn.Module = None) -> torch.Tensor:
    """Eq (1) per-voxel projection + L2-Norm (with GPU-side layer normalization for dec0_dec2)."""
    h_in = normalize_input_gpu(h_vox)
    if proj is None:
        return F.normalize(h_in, dim=-1)
    return proj(h_in)


def pool_superpoints_eq1(
    z_vox: torch.Tensor,
    v_sp_ids: torch.Tensor,
    num_sp: int,
) -> tuple:
    """Eq (1): Aggregate already-normalized voxel features z_i within each superpoint R, then L2-Norm."""
    D = z_vox.shape[1]
    sp_sum = torch.zeros((num_sp, D), dtype=z_vox.dtype, device=z_vox.device)
    sp_cnt = torch.zeros((num_sp,), dtype=z_vox.dtype, device=z_vox.device)
    sp_sum.index_add_(0, v_sp_ids, z_vox)
    sp_cnt.index_add_(0, v_sp_ids, torch.ones_like(v_sp_ids, dtype=z_vox.dtype))
    valid = sp_cnt > 0
    sp_mean = sp_sum / sp_cnt.clamp_min(1.0).unsqueeze(-1)
    z_sp = F.normalize(sp_mean, dim=-1)
    z_sp = torch.where(valid.unsqueeze(-1), z_sp, torch.zeros_like(z_sp))
    return z_sp, valid, sp_cnt


def compute_support_prototypes_eq2(
    z_sup_list: list,
    y_sup_list: list,
    num_classes: int,
    device: torch.device,
) -> torch.Tensor:
    """Eq (2): Support prototypes p_c^s for c = 0..N (excluding ignore -1)."""
    D = z_sup_list[0].shape[1]
    protos = torch.zeros((num_classes, D), dtype=torch.float32, device=device)
    for c in range(num_classes):
        parts = [z[y == c] for z, y in zip(z_sup_list, y_sup_list) if (y == c).any()]
        if parts:
            all_c = torch.cat(parts, dim=0)
            protos[c] = F.normalize(all_c.mean(dim=0), dim=-1)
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
    """Section 3.3.2 & Audit Fix #6: Clean support negative-control superpoints N_c for c=1..N.

    Strictly crops each support superpoint to voxels satisfying:
        (raw_seg >= 0) & (sup_lbl >= 0) & (sup_lbl != c)
    excluding BOTH unselected novel objects (sup_lbl == -1) AND unannotated ScanNet mesh (raw_seg == -1).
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
            z_m = z_v[m]
            sp_m = sp_v[m]
            sp_sum = torch.zeros((n_sp, D), dtype=z_v.dtype, device=device)
            sp_cnt = torch.zeros((n_sp,), dtype=z_v.dtype, device=device)
            sp_sum.index_add_(0, sp_m, z_m)
            sp_cnt.index_add_(0, sp_m, torch.ones_like(sp_m, dtype=z_v.dtype))
            keep = sp_cnt >= min_neg_vox
            if keep.any():
                z_d = F.normalize(sp_sum[keep] / sp_cnt[keep].unsqueeze(-1), dim=-1)
                chunks.append(z_d)
        if chunks:
            neg_controls[c] = torch.cat(chunks, dim=0)
        else:
            neg_controls[c] = torch.zeros((0, D), dtype=torch.float32, device=device)
    return neg_controls


def select_bridges_stratified(
    c0_hat: torch.Tensor,
    q_R: torch.Tensor,
    valid_sp: torch.Tensor,
    num_novel: int,
    tau_b: float,
    max_bridges: int = 2048,
) -> dict:
    """Eq (3) + Audit Fix #4: Candidate bridges B_c with stratified cap (NO greedy top-q_c truncation)."""
    bridges = {}
    for c in range(1, num_novel + 1):
        idx = torch.nonzero(valid_sp & (c0_hat == c) & (q_R[:, c] >= tau_b), as_tuple=False).squeeze(-1)
        if idx.numel() > max_bridges:
            # Sort by q_c(B) and sample uniformly across the full range to keep BOTH high-conf and moderate B_2
            order = torch.argsort(q_R[idx, c])
            idx_sorted = idx[order]
            sel = torch.linspace(0, idx_sorted.numel() - 1, steps=max_bridges, device=idx.device).long()
            idx = idx_sorted[sel]
        bridges[c] = idx
    return bridges


def run_oasb_csr_eq5_to_13(
    z_sp: torch.Tensor,
    valid_sp: torch.Tensor,
    p_s: torch.Tensor,
    q_R: torch.Tensor,
    c0_hat: torch.Tensor,
    bridges: dict,
    neg_controls: dict,
    tau: float = 0.10,
    kappa: float = 1.0,
    chunk_size: int = 4096,
    differentiable: bool = False,
) -> dict:
    """Exact Eq (5)–(13) OASB + CSR with numerical stability and strict B=C self-exclusion.

    Works in BOTH inference/Phase-0 mode (differentiable=False, low VRAM chunked over 100k+ superpoints)
    AND Stage-II meta-training mode (differentiable=True, keeps autograd graph to W_phi!).
    """
    R, D = z_sp.shape
    num_classes = p_s.shape[0]
    num_novel = num_classes - 1
    device = z_sp.device

    # Eq (5): Direct support association s_c^0(C)
    s0 = (z_sp @ p_s.T) / tau  # [R, N+1]

    s_bar_cols = [s0[:, 0]]  # Background c=0: no foreground bridges (Section 3.3.4)
    g_cols = [torch.zeros((R,), dtype=z_sp.dtype, device=device)]
    v_max_cols = [torch.full((R,), -1e4, dtype=z_sp.dtype, device=device)]

    eta_dict = {}
    delta_bd_stats = {}
    alpha0_stats = {}
    cached_alpha_v = {}  # Only stored if small/differentiable, else recomputed for recovered C in Pass 2

    for c in range(1, num_novel + 1):
        b_idx = bridges[c]
        if b_idx.numel() == 0:
            s_bar_cols.append(s0[:, c])
            g_cols.append(torch.zeros((R,), dtype=z_sp.dtype, device=device))
            v_max_cols.append(torch.full((R,), -1e4, dtype=z_sp.dtype, device=device))
            eta_dict[c] = torch.zeros((0,), dtype=z_sp.dtype, device=device)
            delta_bd_stats[c] = None
            alpha0_stats[c] = 1.0
            continue

        z_B = z_sp[b_idx]  # [Mb, D]
        q_B = q_R[b_idx, c].detach().clamp_min(1e-6)  # [Mb], frozen initial reliability
        log_qB = torch.log(q_B)
        log_1pqB = torch.log1p(q_B)
        Mb = b_idx.numel()

        # Eq (8): Risk-sensitive negative control penalty eta_c(B)
        z_D = neg_controls[c]
        Md = z_D.shape[0]
        if Md > 0:
            s0_D = (z_D @ p_s[c]) / tau  # [Md]
            # Chunk over D if huge to avoid VRAM spikes
            if Md <= 8192 or differentiable:
                sim_BD = (z_B @ z_D.T) / tau  # [Mb, Md]
                sB_D = torch.logaddexp(s0_D.unsqueeze(0), log_qB.unsqueeze(1) + sim_BD) - log_1pqB.unsqueeze(1)
                delta_BD = sB_D - s0_D.unsqueeze(0)
                eta_B = torch.logsumexp(F.relu(delta_BD), dim=1) - math.log(float(Md))
                if not differentiable:
                    d_pos = F.relu(delta_BD)
                    delta_bd_stats[c] = dict(
                        Md=int(Md),
                        d_med=float(delta_BD.median().item()),
                        d_p95=float(torch.quantile(delta_BD.flatten(), 0.95).item()),
                        d_max=float(delta_BD.max().item()),
                        eta_med=float(eta_B.median().item()),
                        eta_p95=float(torch.quantile(eta_B, 0.95).item()),
                        eta_max=float(eta_B.max().item()),
                        frac_pos=float((d_pos > 0).float().mean().item()),
                    )
            else:
                lse_acc = None
                d_max_val = -1e9
                for dst in range(0, Md, 4096):
                    ded = min(dst + 4096, Md)
                    sim_BD = (z_B @ z_D[dst:ded].T) / tau
                    s0_Dc = s0_D[dst:ded]
                    sB_D = torch.logaddexp(s0_Dc.unsqueeze(0), log_qB.unsqueeze(1) + sim_BD) - log_1pqB.unsqueeze(1)
                    delta_BD = sB_D - s0_Dc.unsqueeze(0)
                    d_max_val = max(d_max_val, float(delta_BD.max().item()))
                    lse_cur = torch.logsumexp(F.relu(delta_BD), dim=1)
                    lse_acc = lse_cur if lse_acc is None else torch.logaddexp(lse_acc, lse_cur)
                eta_B = lse_acc - math.log(float(Md))
                delta_bd_stats[c] = dict(
                    Md=int(Md),
                    d_max=d_max_val,
                    eta_med=float(eta_B.median().item()),
                    eta_p95=float(torch.quantile(eta_B, 0.95).item()),
                    eta_max=float(eta_B.max().item()),
                )
        else:
            eta_B = torch.zeros((Mb,), dtype=z_sp.dtype, device=device)
            delta_bd_stats[c] = dict(Md=0, eta_med=0.0, eta_max=0.0)
        eta_dict[c] = eta_B

        # Map global superpoint index -> local bridge slot for exact B=C self-exclusion
        sp_to_b = torch.full((R,), -1, dtype=torch.long, device=device)
        sp_to_b[b_idx] = torch.arange(Mb, dtype=torch.long, device=device)

        if differentiable:
            # Episode size R is small (~1k-5k), run single exact differentiable pass
            s0_C = s0[:, c]  # [R]
            sim_BC = (z_B @ z_sp.T) / tau  # [Mb, R]
            sB_C = torch.logaddexp(s0_C.unsqueeze(0), log_qB.unsqueeze(1) + sim_BC) - log_1pqB.unsqueeze(1)
            delta_BC = sB_C - s0_C.unsqueeze(0)  # [Mb, R]
            V_BC = delta_BC - eta_B.unsqueeze(1)  # [Mb, R]
            # Strict B=C self-exclusion mask (non-inplace for clean autograd!)
            self_mask = torch.ones((Mb, R), dtype=torch.bool, device=device)
            self_mask[torch.arange(Mb, device=device), b_idx] = False
            V_pos = torch.where(self_mask, F.relu(V_BC), torch.zeros_like(V_BC))
            V_for_max = torch.where(self_mask, V_BC, torch.full_like(V_BC, -1e4))
            denom = kappa + V_pos.sum(dim=0, keepdim=True)  # [1, R]
            alpha_BC = V_pos / denom  # [Mb, R]
            s_bar_c = s0_C + (alpha_BC * delta_BC).sum(dim=0)
            g_c = (alpha_BC * V_pos).sum(dim=0)
            v_max_c = V_for_max.max(dim=0).values
            alpha0_stats[c] = float((kappa / denom.squeeze(0)).mean().item())
            cached_alpha_v[c] = alpha_BC
        else:
            s_bar_c = torch.empty((R,), dtype=z_sp.dtype, device=device)
            g_c = torch.empty((R,), dtype=z_sp.dtype, device=device)
            v_max_c = torch.empty((R,), dtype=z_sp.dtype, device=device)
            a0_sum = 0.0
            a0_cnt = 0
            for st in range(0, R, chunk_size):
                ed = min(st + chunk_size, R)
                z_C = z_sp[st:ed]
                s0_C = s0[st:ed, c]
                sim_BC = (z_B @ z_C.T) / tau
                sB_C = torch.logaddexp(s0_C.unsqueeze(0), log_qB.unsqueeze(1) + sim_BC) - log_1pqB.unsqueeze(1)
                delta_BC = sB_C - s0_C.unsqueeze(0)
                V_BC = delta_BC - eta_B.unsqueeze(1)
                V_pos = F.relu(V_BC)

                # Strict B=C self-exclusion in BOTH numerator & denominator
                b_local = sp_to_b[st:ed]
                has_self = b_local >= 0
                if has_self.any():
                    col_self = torch.nonzero(has_self, as_tuple=False).squeeze(-1)
                    row_self = b_local[col_self]
                    V_pos[row_self, col_self] = 0.0
                    V_BC[row_self, col_self] = -1e4

                denom = kappa + V_pos.sum(dim=0, keepdim=True)
                alpha_BC = V_pos / denom
                s_bar_c[st:ed] = s0_C + (alpha_BC * delta_BC).sum(dim=0)
                g_c[st:ed] = (alpha_BC * V_pos).sum(dim=0)
                v_max_c[st:ed] = V_BC.max(dim=0).values

                # Track alpha0 on non-zero-recovery candidates (where V_pos.sum > 0)
                has_pos = V_pos.sum(dim=0) > 0
                if has_pos.any():
                    a0_sum += float((kappa / denom.squeeze(0))[has_pos].sum().item())
                    a0_cnt += int(has_pos.sum().item())
            alpha0_stats[c] = (a0_sum / a0_cnt) if a0_cnt > 0 else 1.0

        s_bar_cols.append(s_bar_c)
        g_cols.append(g_c)
        v_max_cols.append(v_max_c)

    s_bar = torch.stack(s_bar_cols, dim=1)  # [R, N+1]
    g_mat = torch.stack(g_cols, dim=1)  # [R, N+1]
    v_max = torch.stack(v_max_cols, dim=1)  # [R, N+1]

    P_bar = F.softmax(s_bar, dim=-1)
    c_bar_hat = s_bar.argmax(dim=-1)

    # Eq (12): Selective foreground recovery weight w_c(C)
    w_C = torch.zeros((R, num_classes), dtype=z_sp.dtype, device=device)
    for c in range(1, num_novel + 1):
        is_rec = valid_sp & (c0_hat != c) & (c_bar_hat == c) & (g_mat[:, c] > 0)
        w_C[:, c] = is_rec.to(z_sp.dtype) * P_bar[:, c] * (g_mat[:, c] / (1.0 + g_mat[:, c]))

    # Eq (13): Bridge contribution aggregation w_c(B)
    w_B = {}
    eps = 1e-6
    for c in range(1, num_novel + 1):
        b_idx = bridges[c]
        if b_idx.numel() == 0:
            w_B[c] = torch.zeros((0,), dtype=z_sp.dtype, device=device)
            continue
        q_B = q_R[b_idx, c].detach().clamp_min(1e-6)
        rec_idx = torch.nonzero(w_C[:, c] > 0, as_tuple=False).squeeze(-1)
        if rec_idx.numel() == 0:
            w_B[c] = torch.zeros((b_idx.numel(),), dtype=z_sp.dtype, device=device)
            continue
        w_rec = w_C[rec_idx, c]  # [M_rec]
        if differentiable:
            alpha_rec = cached_alpha_v[c][:, rec_idx]  # [Mb, M_rec]
            num_B = (alpha_rec * w_rec.unsqueeze(0)).sum(dim=1)
        else:
            # Fast pass over recovered superpoints ONLY
            z_B = z_sp[b_idx]
            log_qB = torch.log(q_B)
            log_1pqB = torch.log1p(q_B)
            eta_B = eta_dict[c]
            num_B = torch.zeros((b_idx.numel(),), dtype=z_sp.dtype, device=device)
            for st in range(0, rec_idx.numel(), chunk_size):
                ed = min(st + chunk_size, rec_idx.numel())
                r_sub = rec_idx[st:ed]
                z_C = z_sp[r_sub]
                s0_C = s0[r_sub, c]
                sim_BC = (z_B @ z_C.T) / tau
                sB_C = torch.logaddexp(s0_C.unsqueeze(0), log_qB.unsqueeze(1) + sim_BC) - log_1pqB.unsqueeze(1)
                delta_BC = sB_C - s0_C.unsqueeze(0)
                V_pos = F.relu(delta_BC - eta_B.unsqueeze(1))
                # r_sub has c0_hat != c, so disjoint from b_idx by construction
                alpha_sub = V_pos / (kappa + V_pos.sum(dim=0, keepdim=True))
                num_B = num_B + (alpha_sub * w_rec[st:ed].unsqueeze(0)).sum(dim=1)
        w_B[c] = q_B * (num_B / (eps + w_rec.sum()))

    return dict(
        s0=s0,
        s_bar=s_bar,
        P_bar=P_bar,
        c_bar_hat=c_bar_hat,
        g_mat=g_mat,
        v_max=v_max,
        w_C=w_C,
        w_B=w_B,
        eta=eta_dict,
        delta_bd_stats=delta_bd_stats,
        alpha0_stats=alpha0_stats,
    )


def build_class_memory_eq14(
    z_sp: torch.Tensor,
    bridges: dict,
    w_B: dict,
    w_C: torch.Tensor,
    num_novel: int,
    top_m: int = 64,
) -> dict:
    """Eq (14): Support-Anchored Class Memory M_c = {(z_B, w_c(B))} U {(z_C, w_c(C))} (raw Eq 13 weights!)."""
    memory = {}
    for c in range(1, num_novel + 1):
        z_list, w_list = [], []
        b_idx = bridges[c]
        if b_idx.numel() > 0:
            wb = w_B[c]
            mb = wb > 0
            if mb.any():
                z_list.append(z_sp[b_idx[mb]])
                w_list.append(wb[mb])
        mc = w_C[:, c] > 0
        if mc.any():
            z_list.append(z_sp[mc])
            w_list.append(w_C[mc, c])
        if z_list:
            z_all = torch.cat(z_list, dim=0)
            w_all = torch.cat(w_list, dim=0)
            if top_m > 0 and w_all.numel() > top_m:
                topv, topi = torch.topk(w_all, k=top_m)
                z_all, w_all = z_all[topi], topv
            memory[c] = (z_all, w_all)
        else:
            memory[c] = (
                torch.zeros((0, z_sp.shape[1]), dtype=z_sp.dtype, device=z_sp.device),
                torch.zeros((0,), dtype=z_sp.dtype, device=z_sp.device),
            )
    return memory


def score_query_points_eq15(
    z_q: torch.Tensor,
    p_s: torch.Tensor,
    memory: dict,
    tau: float = 0.10,
) -> torch.Tensor:
    """Eq (15): Exact Support-Anchored Query Point-Level Scoring ell_c^q(i)."""
    num_classes = p_s.shape[0]
    num_novel = num_classes - 1
    s_q_s = (z_q @ p_s.T) / tau  # [Pq, N+1]
    cols = [s_q_s[:, 0]]  # Background c=0: support anchor only (Section 3.4.3)
    for c in range(1, num_novel + 1):
        z_M, w_M = memory[c]
        if w_M.numel() == 0:
            cols.append(s_q_s[:, c])
        else:
            log_wM = torch.log(w_M.clamp_min(1e-8))
            sim_qM = (z_q @ z_M.T) / tau  # [Pq, |M_c|]
            lse_M = torch.logsumexp(log_wM.unsqueeze(0) + sim_qM, dim=1)
            log_num = torch.logaddexp(s_q_s[:, c], lse_M)
            cols.append(log_num - torch.log1p(w_M.sum()))
    return torch.stack(cols, dim=1)


def export_option_a_sp_labels(
    res: dict,
    c0_hat: torch.Tensor,
    q_R: torch.Tensor,
    valid_sp: torch.Tensor,
    bridges: dict,
    num_novel: int,
    tau_bg: float = 0.65,
) -> tuple:
    """Export per-superpoint pseudo-labels & weights for Option A unified full-backbone fine-tuning.

    Audit Fix #1: Rescales Eq (13) w_c(B) by per-class maximum:
        w_tilde(B) = q_c(B) * w_c(B) / max_{B'} w_c(B')
    preserving exact Eq (13) ranking and zero-filtering while preventing uint8 / CE collapse.
    """
    R = c0_hat.shape[0]
    p_sp = np.full(R, -1, dtype=np.int8)
    w_sp = np.zeros(R, dtype=np.float32)

    P_bar = res["P_bar"].detach().cpu().numpy()
    c_bar_hat = res["c_bar_hat"].detach().cpu().numpy()
    c0_np = c0_hat.detach().cpu().numpy()
    valid_np = valid_sp.detach().cpu().numpy()
    w_C_np = res["w_C"].detach().cpu().numpy()
    q_R_np = q_R.detach().cpu().numpy()

    # 1. High-confidence background superpoints (kept bg both before & after bridging)
    m_bg = valid_np & (c0_np == 0) & (c_bar_hat == 0) & (P_bar[:, 0] >= tau_bg)
    p_sp[m_bg] = 0
    w_sp[m_bg] = P_bar[m_bg, 0]

    # 2. Recovered omitted foreground superpoints C (Eq 12, w_c(C) > 0)
    w_C_nv = w_C_np[:, 1:]  # [R, N]
    c_rec_val = w_C_nv.max(axis=1)
    c_rec_cls = w_C_nv.argmax(axis=1) + 1
    m_rec = valid_np & (c_rec_val > 0)
    p_sp[m_rec] = c_rec_cls[m_rec].astype(np.int8)
    w_sp[m_rec] = c_rec_val[m_rec]

    # 3. Valid bridges B (Eq 13 + Audit Fix #1 per-class max rescaling)
    for c in range(1, num_novel + 1):
        b_idx = bridges[c].detach().cpu().numpy()
        if b_idx.size == 0:
            continue
        wb = res["w_B"][c].detach().cpu().numpy()
        wb_max = float(wb.max()) if wb.size > 0 else 0.0
        if wb_max <= 0.0:
            continue
        w_tilde = q_R_np[b_idx, c] * (wb / wb_max)
        keep = w_tilde > 0
        if keep.any():
            p_sp[b_idx[keep]] = np.int8(c)
            w_sp[b_idx[keep]] = w_tilde[keep].astype(np.float32)

    return p_sp, w_sp
