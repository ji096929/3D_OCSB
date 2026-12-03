"""3D-OCSB v2 Core Algorithm: Support Negative-Control Driven Asymmetric Semantic Bridging.

Clean, undistorted, zero-scaling-hyperparameter 3D-OCSB v2 pipeline:
  1. Base-Anchored Multi-Prototype Background (Unified 20-way Softmax):
       s_0^0(R) = logsumexp_{b=1..M_base}(z_R^T p_b / tau),
       q_c(R) = P_0(c | R) = Softmax([s_0^0(R), s_1^0(R), ..., s_N^0(R)])_c,
     mathematically equivalent to P(bg | R) = sum_{b=1..M_base} P_{20}(b | R).
  2. Undistorted Support Negative-Control Probability-Quantile Bridge Admission (Component 2a):
       tau_{b,c} = Q_{1-alpha}({q_c(D) : D in N_c}),
       B_c = {B in R(U) : c = argmax_k (q_k(B) / tau_{b,k}) and q_c(B) >= tau_{b,c}},
     replacing fixed tau_b=0.50 WITHOUT shifting or distorting the underlying cosine logits s_0.
  3. Parameter-Free Decision-Boundary Counterfactual Negative BCE Risk (Component 2b, ZERO lambda_eta):
       Delta_c^err(B, D) = [softplus(s_c^B(D) - s_{-c}^0(D))
                            - softplus(s_c^0(D) - s_{-c}^0(D))]_+,
     averaged over the Top-K hardest support negatives in N_c.
  4. Local Top-K_b Bridge Aggregation & Scale-Aligned Eq (12)-(13) Export (Component 3a):
     Restricts per-superpoint bridge aggregation to the Top-K_b highest net-contribution bridges
     with strict B=C self-exclusion, followed by exact Eq (12) w_c(C), Eq (13) w_c(B),
     and per-class 75th-percentile normalization into [0.5, 1.0] aligned with background weights.
"""

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def run_ocsb_v2(
    z_sp: torch.Tensor,          # [R, D] L2-normalized superpoint features
    valid_sp: torch.Tensor,      # [R] bool mask of valid superpoints
    p_fg: torch.Tensor,          # [N, D] L2-normalized novel support prototypes
    p_bg_bank: torch.Tensor,     # [M_base, D] L2-normalized base-class prototypes from 40% D_base
    neg_controls: dict,          # c (1..N) -> [M_d, D] clean support negative superpoints N_c
    tau: float = 0.15,
    kappa: float = 1.0,
    neg_quantile: float = 0.999,
    top_k_neg: int = 32,
    top_k_bridge: int = 16,
    max_bridges: int = 2048,
    chunk_size: int = 4096,
) -> dict:
    """Run undistorted 3D-OCSB v2 bridging and selective recovery on unlabeled superpoints."""
    R, _ = z_sp.shape
    num_novel = p_fg.shape[0]
    device = z_sp.device

    # 1. Unified 20-way Softmax background logit (NO logit shift / distortion)
    s_base = (z_sp @ p_bg_bank.T) / tau                  # [R, M_base]
    s0_bg = torch.logsumexp(s_base, dim=1)               # [R]
    s_fg = (z_sp @ p_fg.T) / tau                         # [R, N]
    s0 = torch.cat([s0_bg.unsqueeze(1), s_fg], dim=1)    # [R, N+1]
    q_R = F.softmax(s0, dim=1)
    c0_hat = q_R.argmax(dim=1)

    # 2. Undistorted Support Negative-Control Probability-Quantile Bridge Admission (Component 2a)
    tau_b = torch.zeros((num_novel,), dtype=z_sp.dtype, device=device)
    for c in range(1, num_novel + 1):
        z_D = neg_controls[c]
        if z_D.shape[0] > 0:
            sD_bg = torch.logsumexp((z_D @ p_bg_bank.T) / tau, dim=1)
            sD_fg = (z_D @ p_fg.T) / tau
            sD_all = torch.cat([sD_bg.unsqueeze(1), sD_fg], dim=1)
            qD_c = F.softmax(sD_all, dim=1)[:, c]
            tau_b[c - 1] = torch.quantile(qD_c, neg_quantile)
        else:
            tau_b[c - 1] = 0.50

    ratio = q_R[:, 1:] / tau_b.clamp_min(1e-4).unsqueeze(0)
    best_fg = ratio.argmax(dim=1)

    bridges = {}
    is_bridge = torch.zeros((R, num_novel + 1), dtype=torch.bool, device=device)
    for c in range(1, num_novel + 1):
        idx = torch.nonzero(
            valid_sp & (best_fg == (c - 1)) & (q_R[:, c] >= tau_b[c - 1]), as_tuple=False
        ).squeeze(-1)
        if idx.numel() > max_bridges:
            order = torch.argsort(q_R[idx, c])
            sel = torch.linspace(0, idx.numel() - 1, steps=max_bridges, device=device).long()
            idx = idx[order][sel]
        bridges[c] = idx
        if idx.numel() > 0:
            is_bridge[idx, c] = True

    # 3. OASB + Parameter-Free Counterfactual Negative BCE Risk + Local Top-K_b Aggregation
    s_bar_cols = [s0[:, 0]]
    g_cols = [torch.zeros((R,), dtype=z_sp.dtype, device=device)]
    eta_dict = {}
    alpha0_stats = {}

    for c in range(1, num_novel + 1):
        b_idx = bridges[c]
        Mb = b_idx.numel()
        if Mb == 0:
            s_bar_cols.append(s0[:, c])
            g_cols.append(torch.zeros((R,), dtype=z_sp.dtype, device=device))
            eta_dict[c] = torch.zeros((0,), dtype=z_sp.dtype, device=device)
            alpha0_stats[c] = 1.0
            continue

        z_B = z_sp[b_idx]
        q_B = q_R[b_idx, c].clamp_min(1e-6)
        log_qB = torch.log(q_B)
        log_1pqB = torch.log1p(q_B)

        # Component 2b: Decision-Boundary Counterfactual Negative BCE Risk (zero lambda_eta)
        z_D = neg_controls[c]
        Md = z_D.shape[0]
        if Md > 0:
            sD_bg = torch.logsumexp((z_D @ p_bg_bank.T) / tau, dim=1)
            sD_fg = (z_D @ p_fg.T) / tau
            sD_all = torch.cat([sD_bg.unsqueeze(1), sD_fg], dim=1)
            mask_nc = torch.ones((num_novel + 1,), dtype=torch.bool, device=device)
            mask_nc[c] = False
            sD_neg_max = sD_all[:, mask_nc].max(dim=1).values      # [Md]
            base_nll = F.softplus(sD_all[:, c] - sD_neg_max)       # [Md]

            k_eff = min(top_k_neg, Md) if top_k_neg > 0 else Md
            top_vals = None
            for dst in range(0, Md, chunk_size):
                ded = min(dst + chunk_size, Md)
                sim_BD = (z_B @ z_D[dst:ded].T) / tau
                s0_Dc = sD_all[dst:ded, c]
                sB_Dc = torch.logaddexp(
                    s0_Dc.unsqueeze(0), log_qB.unsqueeze(1) + sim_BD
                ) - log_1pqB.unsqueeze(1)
                err_BD = F.relu(
                    F.softplus(sB_Dc - sD_neg_max[dst:ded].unsqueeze(0))
                    - base_nll[dst:ded].unsqueeze(0)
                )
                kc = min(k_eff, ded - dst)
                cur_top = torch.topk(err_BD, k=kc, dim=1).values
                if top_vals is None:
                    top_vals = cur_top
                else:
                    top_vals = torch.topk(torch.cat([top_vals, cur_top], dim=1), k=k_eff, dim=1).values
            eta_B = top_vals.mean(dim=1)
        else:
            eta_B = torch.zeros((Mb,), dtype=z_sp.dtype, device=device)
        eta_dict[c] = eta_B

        # Component 3a: Local Top-K_b bridge aggregation with strict B=C self-exclusion
        sp_to_b = torch.full((R,), -1, dtype=torch.long, device=device)
        sp_to_b[b_idx] = torch.arange(Mb, dtype=torch.long, device=device)

        s_bar_c = torch.empty((R,), dtype=z_sp.dtype, device=device)
        g_c = torch.empty((R,), dtype=z_sp.dtype, device=device)
        a0_sum = 0.0

        for st in range(0, R, chunk_size):
            ed = min(st + chunk_size, R)
            z_C = z_sp[st:ed]
            s0_Cr = s0[st:ed, c]
            sim_BC = (z_B @ z_C.T) / tau
            sB_C = torch.logaddexp(
                s0_Cr.unsqueeze(0), log_qB.unsqueeze(1) + sim_BC
            ) - log_1pqB.unsqueeze(1)
            delta_BC = sB_C - s0_Cr.unsqueeze(0)
            V_pos = F.relu(delta_BC - eta_B.unsqueeze(1))

            b_loc = sp_to_b[st:ed]
            has_self = b_loc >= 0
            if has_self.any():
                cols = torch.nonzero(has_self, as_tuple=False).squeeze(-1)
                V_pos[b_loc[cols], cols] = 0.0

            if top_k_bridge > 0 and Mb > top_k_bridge:
                tk_v, tk_i = torch.topk(V_pos, k=top_k_bridge, dim=0)
                tk_d = torch.gather(delta_BC, 0, tk_i)
                denom = kappa + tk_v.sum(dim=0, keepdim=True)
                alp = tk_v / denom
                s_bar_c[st:ed] = s0_Cr + (alp * tk_d).sum(dim=0)
                g_c[st:ed] = (alp * tk_v).sum(dim=0)
                a0_sum += float((kappa / denom.squeeze(0)).sum().item())
            else:
                denom = kappa + V_pos.sum(dim=0, keepdim=True)
                alp = V_pos / denom
                s_bar_c[st:ed] = s0_Cr + (alp * delta_BC).sum(dim=0)
                g_c[st:ed] = (alp * V_pos).sum(dim=0)
                a0_sum += float((kappa / denom.squeeze(0)).sum().item())

        s_bar_cols.append(s_bar_c)
        g_cols.append(g_c)
        alpha0_stats[c] = a0_sum / max(R, 1)

    s_bar = torch.stack(s_bar_cols, dim=1)
    g_mat = torch.stack(g_cols, dim=1)
    P_bar = F.softmax(s_bar, dim=1)
    c_bar_hat = s_bar.argmax(dim=1)

    # Eq (12): Selective recovery weight w_c(C) (strictly excluding bridges of class c)
    w_C = torch.zeros((R, num_novel + 1), dtype=z_sp.dtype, device=device)
    for c in range(1, num_novel + 1):
        m_rec = valid_sp & (~is_bridge[:, c]) & (c0_hat != c) & (c_bar_hat == c) & (g_mat[:, c] > 0)
        if m_rec.any():
            gc = g_mat[m_rec, c]
            w_C[m_rec, c] = P_bar[m_rec, c] * (gc / (1.0 + gc))

    # Eq (13): Exact bridge contribution weight w_c(B)
    w_B = {}
    for c in range(1, num_novel + 1):
        b_idx = bridges[c]
        Mb = b_idx.numel()
        if Mb == 0:
            w_B[c] = torch.zeros((0,), dtype=z_sp.dtype, device=device)
            continue
        rec_idx = torch.nonzero(w_C[:, c] > 0, as_tuple=False).squeeze(-1)
        if rec_idx.numel() == 0:
            w_B[c] = torch.zeros((Mb,), dtype=z_sp.dtype, device=device)
            continue
        z_B = z_sp[b_idx]
        q_B = q_R[b_idx, c].clamp_min(1e-6)
        log_qB = torch.log(q_B)
        log_1pqB = torch.log1p(q_B)
        eta_B = eta_dict[c]
        w_rec = w_C[rec_idx, c]
        denom_sum = w_rec.sum() + 1e-6
        num_B = torch.zeros((Mb,), dtype=z_sp.dtype, device=device)

        for st in range(0, rec_idx.numel(), chunk_size):
            ed = min(st + chunk_size, rec_idx.numel())
            sub_idx = rec_idx[st:ed]
            z_C = z_sp[sub_idx]
            s0_Cr = s0[sub_idx, c]
            sim_BC = (z_B @ z_C.T) / tau
            sB_C = torch.logaddexp(
                s0_Cr.unsqueeze(0), log_qB.unsqueeze(1) + sim_BC
            ) - log_1pqB.unsqueeze(1)
            V_pos = F.relu((sB_C - s0_Cr.unsqueeze(0)) - eta_B.unsqueeze(1))
            if top_k_bridge > 0 and Mb > top_k_bridge:
                tk_v, tk_i = torch.topk(V_pos, k=top_k_bridge, dim=0)
                alp = tk_v / (kappa + tk_v.sum(dim=0, keepdim=True))
                w_sub = w_rec[st:ed].unsqueeze(0)
                num_B.scatter_add_(0, tk_i.reshape(-1), (alp * w_sub).reshape(-1))
            else:
                alp = V_pos / (kappa + V_pos.sum(dim=0, keepdim=True))
                num_B += (alp * w_rec[st:ed].unsqueeze(0)).sum(dim=1)
        w_B[c] = q_B * (num_B / denom_sum)

    return dict(
        c0_hat=c0_hat,
        c_bar_hat=c_bar_hat,
        q_R=q_R,
        P_bar=P_bar,
        tau_b=tau_b,
        bridges=bridges,
        eta=eta_dict,
        w_C=w_C,
        w_B=w_B,
        alpha0_stats=alpha0_stats,
    )


def export_v2_sp_labels(
    res: dict,
    valid_sp: torch.Tensor,
    num_novel: int,
    sp_vox_sizes: np.ndarray = None,
) -> tuple:
    """Zero-hyperparameter scale-aligned Option-A superpoint pseudo-label exporter for 3D-OCSB v2.

    Preserves exact Eq (12) w_c(C) and Eq (13) w_c(B) intra-class reliability rankings
    and zero-filtering, normalizes positive foreground weights per class via their 75th
    percentile into [0.5, 1.0], and selects top-confidence candidate background superpoints
    (c0_hat == 0 & c_bar_hat == 0, ranked by P_bar[:, 0]) until background voxel volume
    matches exported foreground voxel volume 1:1 (eliminating tau_bg and bg_top_frac).
    """
    c0_np = res["c0_hat"].detach().cpu().numpy()
    cb_np = res["c_bar_hat"].detach().cpu().numpy()
    P_bar = res["P_bar"].detach().cpu().numpy()
    val_np = valid_sp.detach().cpu().numpy()
    w_C_np = res["w_C"].detach().cpu().numpy()

    R = c0_np.shape[0]
    p_sp = np.full(R, -1, dtype=np.int8)
    w_sp = np.zeros(R, dtype=np.float32)

    # 1. Recovered omitted foreground superpoints C (Eq 12, scale-aligned per class into [0.5, 1.0])
    w_C_nv = w_C_np[:, 1:]
    c_rec_val = w_C_nv.max(axis=1)
    c_rec_cls = w_C_nv.argmax(axis=1) + 1
    m_rec = val_np & (c_rec_val > 0)
    for c in range(1, num_novel + 1):
        mc = m_rec & (c_rec_cls == c)
        if mc.any():
            wc = c_rec_val[mc]
            ref = float(np.percentile(wc, 75))
            w_norm = np.clip(wc / max(ref, 1e-8), 0.5, 1.0)
            p_sp[mc] = np.int8(c)
            w_sp[mc] = w_norm.astype(np.float32)

    # 2. Validated bridges B (Eq 13, scale-aligned per class into [0.5, 1.0])
    for c in range(1, num_novel + 1):
        b_idx = res["bridges"][c].detach().cpu().numpy()
        if b_idx.size == 0:
            continue
        wb = res["w_B"][c].detach().cpu().numpy()
        keep = wb > 0
        if not keep.any():
            continue
        wb_pos = wb[keep]
        ref_b = float(np.percentile(wb_pos, 75))
        w_norm_b = np.clip(wb_pos / max(ref_b, 1e-8), 0.5, 1.0)
        p_sp[b_idx[keep]] = np.int8(c)
        w_sp[b_idx[keep]] = w_norm_b.astype(np.float32)

    # 3. Parameter-free 1:1 top-confidence background selection matching exported foreground volume
    cand = np.nonzero(val_np & (c0_np == 0) & (cb_np == 0) & (p_sp < 0))[0]
    if cand.size > 0:
        order = cand[np.argsort(P_bar[cand, 0])[::-1]]
        if sp_vox_sizes is not None:
            n_fg_vox = int(sp_vox_sizes[p_sp > 0].sum())
            if n_fg_vox > 0:
                csum = np.cumsum(sp_vox_sizes[order])
                k_match = int(np.searchsorted(csum, n_fg_vox)) + 1
                sel_bg = order[:min(k_match, order.size)]
            else:
                sel_bg = order[:0]
        else:
            n_fg_sp = int((p_sp > 0).sum())
            sel_bg = order[:min(n_fg_sp, order.size)]
        if sel_bg.size > 0:
            p_sp[sel_bg] = 0
            w_sp[sel_bg] = np.clip(P_bar[sel_bg, 0], 0.5, 1.0).astype(np.float32)

    return p_sp, w_sp
