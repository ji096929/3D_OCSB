"""Pure-3D Omission-Aware Counterfactual Selective Bridging (3D-OCSB) and pseudo-label audit."""

import numpy as np
import torch
import torch.nn.functional as F

from ws_ss_fs3d.methods.prototypes import score_fg_local_global


def compute_auroc_fast(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUROC where labels == 1 denotes false bridges and labels == 0 denotes true bridges."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return -1.0
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, scores.size + 1, dtype=np.float64)
    _, _, cnts = np.unique(scores, return_inverse=True, return_counts=True)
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
def run_ocsb_bridging(
    z_sp: torch.Tensor,
    valid_sp: torch.Tensor,
    p_glob: torch.Tensor,
    sub_banks: list,
    p_bg_bank: torch.Tensor,
    neg_controls: dict,
    tau: float = 0.15,
    kappa: float = 1.0,
    neg_quantile: float = 0.999,
    top_k_neg: int = 32,
    top_k_bridge: int = 16,
    max_bridges: int = 2048,
    chunk_size: int = 4096,
    no_bridge: bool = False,
) -> dict:
    """Pure-3D 3D-OCSB: 10-base background prototypes + quantile bridge selection + Top-K counterfactual CSR."""
    R, N = z_sp.shape[0], p_glob.shape[0]
    device = z_sp.device

    s0_bg = torch.logsumexp((z_sp @ p_bg_bank.T) / tau, dim=1)
    s_fg = score_fg_local_global(z_sp, p_glob, sub_banks, tau=tau, tau_p=tau)
    s0 = torch.cat([s0_bg.unsqueeze(1), s_fg], dim=1)
    q_R = F.softmax(s0, dim=1)
    c0_hat = q_R.argmax(dim=1)

    if no_bridge:
        return dict(
            c0_hat=c0_hat, c_bar_hat=c0_hat, q_R=q_R, P_bar=q_R,
            tau_b=torch.full((N,), 0.5, dtype=z_sp.dtype, device=device),
            bridges={c: torch.zeros((0,), dtype=torch.long, device=device) for c in range(1, N + 1)},
            eta={c: torch.zeros((0,), dtype=z_sp.dtype, device=device) for c in range(1, N + 1)},
            w_C=torch.zeros((R, N + 1), dtype=z_sp.dtype, device=device),
            w_B={c: torch.zeros((0,), dtype=z_sp.dtype, device=device) for c in range(1, N + 1)},
            alpha0_stats={c: 0.0 for c in range(1, N + 1)},
            no_bridge=True,
        )

    tau_b = torch.zeros((N,), dtype=z_sp.dtype, device=device)
    for c in range(1, N + 1):
        z_D = neg_controls[c]
        if z_D.shape[0] > 0:
            sD_bg = torch.logsumexp((z_D @ p_bg_bank.T) / tau, dim=1)
            sD_fg = score_fg_local_global(z_D, p_glob, sub_banks, tau=tau, tau_p=tau)
            qD_c = F.softmax(torch.cat([sD_bg.unsqueeze(1), sD_fg], dim=1), dim=1)[:, c]
            tau_b[c - 1] = torch.quantile(qD_c, neg_quantile)
        else:
            tau_b[c - 1] = 0.50

    best_fg = (q_R[:, 1:] / tau_b.clamp_min(1e-4).unsqueeze(0)).argmax(dim=1)
    bridges = {}
    is_bridge = torch.zeros((R, N + 1), dtype=torch.bool, device=device)
    for c in range(1, N + 1):
        idx = torch.nonzero(valid_sp & (best_fg == (c - 1)) & (q_R[:, c] >= tau_b[c - 1]), as_tuple=False).squeeze(-1)
        if idx.numel() > max_bridges:
            ord_i = torch.argsort(q_R[idx, c])
            idx = idx[ord_i][torch.linspace(0, idx.numel() - 1, steps=max_bridges, device=device).long()]
        bridges[c] = idx
        if idx.numel() > 0:
            is_bridge[idx, c] = True

    s_bar_cols = [s0[:, 0]]
    g_cols = [torch.zeros((R,), dtype=z_sp.dtype, device=device)]
    eta_dict = {}

    for c in range(1, N + 1):
        b_idx = bridges[c]
        Mb = b_idx.numel()
        if Mb == 0:
            s_bar_cols.append(s0[:, c])
            g_cols.append(torch.zeros((R,), dtype=z_sp.dtype, device=device))
            eta_dict[c] = torch.zeros((0,), dtype=z_sp.dtype, device=device)
            continue

        z_B = z_sp[b_idx]
        q_B = q_R[b_idx, c].clamp_min(1e-6)
        log_qB, log_1pqB = torch.log(q_B), torch.log1p(q_B)

        z_D = neg_controls[c]
        Md = z_D.shape[0]
        if Md > 0:
            sD_bg = torch.logsumexp((z_D @ p_bg_bank.T) / tau, dim=1)
            sD_fg = score_fg_local_global(z_D, p_glob, sub_banks, tau=tau, tau_p=tau)
            sD_all = torch.cat([sD_bg.unsqueeze(1), sD_fg], dim=1)
            mask_nc = torch.ones((N + 1,), dtype=torch.bool, device=device)
            mask_nc[c] = False
            sD_neg = sD_all[:, mask_nc].max(dim=1).values
            base_nll = F.softplus(sD_all[:, c] - sD_neg)

            k_eff = min(top_k_neg, Md)
            top_vals = None
            for dst in range(0, Md, chunk_size):
                ded = min(dst + chunk_size, Md)
                s0_Dc = sD_all[dst:ded, c]
                sim_BD = (z_B @ z_D[dst:ded].T) / tau
                sB_Dc = torch.logaddexp(s0_Dc.unsqueeze(0), log_qB.unsqueeze(1) + sim_BD) - log_1pqB.unsqueeze(1)
                err = F.relu(F.softplus(sB_Dc - sD_neg[dst:ded].unsqueeze(0)) - base_nll[dst:ded].unsqueeze(0))
                ct = torch.topk(err, k=min(k_eff, ded - dst), dim=1).values
                top_vals = ct if top_vals is None else torch.topk(torch.cat([top_vals, ct], dim=1), k=k_eff, dim=1).values
            eta_B = top_vals.mean(dim=1)
        else:
            eta_B = torch.zeros((Mb,), dtype=z_sp.dtype, device=device)
        eta_dict[c] = eta_B

        sp_to_b = torch.full((R,), -1, dtype=torch.long, device=device)
        sp_to_b[b_idx] = torch.arange(Mb, device=device)
        s_bar_c = torch.empty((R,), dtype=z_sp.dtype, device=device)
        g_c = torch.empty((R,), dtype=z_sp.dtype, device=device)
        for st in range(0, R, chunk_size):
            ed = min(st + chunk_size, R)
            s0_Cr = s0[st:ed, c]
            sim_BC = (z_B @ z_sp[st:ed].T) / tau
            dBC = (torch.logaddexp(s0_Cr.unsqueeze(0), log_qB.unsqueeze(1) + sim_BC) - log_1pqB.unsqueeze(1)) - s0_Cr.unsqueeze(0)
            V_pos = F.relu(dBC - eta_B.unsqueeze(1))
            b_loc = sp_to_b[st:ed]
            hs = b_loc >= 0
            if hs.any():
                cols = torch.nonzero(hs, as_tuple=False).squeeze(-1)
                V_pos[b_loc[cols], cols] = 0.0
            if top_k_bridge > 0 and Mb > top_k_bridge:
                tk_v, tk_i = torch.topk(V_pos, k=top_k_bridge, dim=0)
                tk_d = torch.gather(dBC, 0, tk_i)
                alp = tk_v / (kappa + tk_v.sum(dim=0, keepdim=True))
                s_bar_c[st:ed] = s0_Cr + (alp * tk_d).sum(dim=0)
                g_c[st:ed] = (alp * tk_v).sum(dim=0)
            else:
                alp = V_pos / (kappa + V_pos.sum(dim=0, keepdim=True))
                s_bar_c[st:ed] = s0_Cr + (alp * dBC).sum(dim=0)
                g_c[st:ed] = (alp * V_pos).sum(dim=0)
        s_bar_cols.append(s_bar_c)
        g_cols.append(g_c)

    s_bar = torch.stack(s_bar_cols, dim=1)
    g_mat = torch.stack(g_cols, dim=1)
    P_bar = F.softmax(s_bar, dim=1)
    c_bar_hat = s_bar.argmax(dim=1)

    w_C = torch.zeros((R, N + 1), dtype=z_sp.dtype, device=device)
    for c in range(1, N + 1):
        mr = valid_sp & (~is_bridge[:, c]) & (c_bar_hat == c) & (g_mat[:, c] > 0)
        if mr.any():
            gc = g_mat[mr, c]
            w_C[mr, c] = P_bar[mr, c] * (gc / (1.0 + gc))

    w_B = {}
    for c in range(1, N + 1):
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
        eta_B = eta_dict[c]
        log_qB, log_1pqB = torch.log(q_B), torch.log1p(q_B)
        w_rec = w_C[rec_idx, c]
        denom_sum = w_rec.sum() + 1e-6
        num_B = torch.zeros((Mb,), dtype=z_sp.dtype, device=device)
        for st in range(0, rec_idx.numel(), chunk_size):
            ed = min(st + chunk_size, rec_idx.numel())
            sub_idx = rec_idx[st:ed]
            s0_Cr = s0[sub_idx, c]
            sim_BC = (z_B @ z_sp[sub_idx].T) / tau
            V_pos = F.relu(
                (torch.logaddexp(s0_Cr.unsqueeze(0), log_qB.unsqueeze(1) + sim_BC) - log_1pqB.unsqueeze(1))
                - s0_Cr.unsqueeze(0)
                - eta_B.unsqueeze(1)
            )
            if top_k_bridge > 0 and Mb > top_k_bridge:
                tk_v, tk_i = torch.topk(V_pos, k=top_k_bridge, dim=0)
                alp = tk_v / (kappa + tk_v.sum(dim=0, keepdim=True))
                num_B.scatter_add_(0, tk_i.reshape(-1), (alp * w_rec[st:ed].unsqueeze(0)).reshape(-1))
            else:
                alp = V_pos / (kappa + V_pos.sum(dim=0, keepdim=True))
                num_B += (alp * w_rec[st:ed].unsqueeze(0)).sum(dim=1)
        w_B[c] = q_B * (num_B / denom_sum)

    return dict(
        c0_hat=c0_hat, c_bar_hat=c_bar_hat, q_R=q_R, P_bar=P_bar, tau_b=tau_b,
        bridges=bridges, eta=eta_dict, w_C=w_C, w_B=w_B,
        alpha0_stats={c: 0.0 for c in range(1, N + 1)},
    )


def export_sp_pseudo_labels(
    res: dict,
    valid_sp: torch.Tensor,
    num_novel: int,
    sp_vox_sizes: np.ndarray,
    beta_omit: float = 0.5,
    bg_ratio: float = 0.0,
    abs_prob_weight: bool = True,
    fg_damp: bool = True,
    no_bridge: bool = False,
) -> tuple:
    """Exports superpoint pseudo-labels, confidence weights, and roles (0=BG, 1=bridge/med, 2=omitted C)."""
    c0_np = res["c0_hat"].detach().cpu().numpy()
    cb_np = res["c_bar_hat"].detach().cpu().numpy()
    P_bar = res["P_bar"].detach().cpu().numpy()
    val_np = valid_sp.detach().cpu().numpy()
    w_C_np = res["w_C"].detach().cpu().numpy()
    R = c0_np.shape[0]

    p_sp = np.full(R, -1, dtype=np.int8)
    w_sp = np.zeros(R, dtype=np.float32)
    role_sp = np.full(R, -1, dtype=np.int8)

    if no_bridge or res.get("no_bridge", False):
        keep_fg = val_np & (c0_np > 0)
        if keep_fg.any():
            p_sp[keep_fg] = c0_np[keep_fg].astype(np.int8)
            w_sp[keep_fg] = P_bar[keep_fg, c0_np[keep_fg]].astype(np.float32)
            role_sp[keep_fg] = 1
    else:
        w_C_nv = w_C_np[:, 1:]
        c_rec_val = w_C_nv.max(axis=1)
        c_rec_cls = w_C_nv.argmax(axis=1) + 1
        m_rec = val_np & (c_rec_val > 0)

        for c in range(1, num_novel + 1):
            mc_med = m_rec & (c_rec_cls == c) & (c0_np == c)
            if mc_med.any():
                p_sp[mc_med] = np.int8(c)
                if abs_prob_weight:
                    w_sp[mc_med] = P_bar[mc_med, c].astype(np.float32)
                else:
                    wc = c_rec_val[mc_med]
                    w_sp[mc_med] = np.clip(wc / max(float(np.percentile(wc, 75)), 1e-8), 0.5, 1.0).astype(np.float32)
                role_sp[mc_med] = 1
            mc_omit = m_rec & (c_rec_cls == c) & (c0_np != c)
            if mc_omit.any():
                p_sp[mc_omit] = np.int8(c)
                if abs_prob_weight:
                    w_sp[mc_omit] = np.minimum(c_rec_val[mc_omit] * (1.0 + beta_omit), 1.0).astype(np.float32)
                else:
                    w_sp[mc_omit] = np.clip(c_rec_val[mc_omit] * (1.0 + beta_omit), 0.05, 0.75).astype(np.float32)
                role_sp[mc_omit] = 2

        for c in range(1, num_novel + 1):
            b_idx = res["bridges"][c].detach().cpu().numpy()
            if b_idx.size == 0:
                continue
            wb = res["w_B"][c].detach().cpu().numpy()
            keep = wb > 0
            if not keep.any():
                continue
            p_sp[b_idx[keep]] = np.int8(c)
            if abs_prob_weight:
                w_sp[b_idx[keep]] = P_bar[b_idx[keep], c].astype(np.float32)
            else:
                wb_pos = wb[keep]
                w_sp[b_idx[keep]] = np.clip(wb_pos / max(float(np.percentile(wb_pos, 75)), 1e-8), 0.5, 1.0).astype(np.float32)
            role_sp[b_idx[keep]] = 1

    cls_vols = [int(sp_vox_sizes[p_sp == c].sum()) for c in range(1, num_novel + 1)]
    pos_vols = [v for v in cls_vols if v > 0]
    med_v = float(np.median(pos_vols)) if pos_vols else 0.0
    if fg_damp and med_v > 0:
        for c, v in enumerate(cls_vols, start=1):
            if v > med_v:
                w_sp[p_sp == c] *= float(np.sqrt(med_v / float(v)))

    n_bg_target = int(bg_ratio * sum(min(float(v), med_v) for v in cls_vols)) if bg_ratio > 0.0 else 0
    cand = np.nonzero(val_np & (c0_np == 0) & (cb_np == 0) & (p_sp < 0))[0]
    if cand.size > 0 and n_bg_target > 0:
        order = cand[np.argsort(P_bar[cand, 0])[::-1]]
        k_match = int(np.searchsorted(np.cumsum(sp_vox_sizes[order]), n_bg_target)) + 1
        sel_bg = order[:min(k_match, order.size)]
        if sel_bg.size > 0:
            p_sp[sel_bg] = 0
            w_sp[sel_bg] = P_bar[sel_bg, 0].astype(np.float32) if abs_prob_weight else np.clip(P_bar[sel_bg, 0], 0.5, 1.0).astype(np.float32)
            role_sp[sel_bg] = 0

    return p_sp, w_sp, role_sp


def audit_pseudo_bank(out, p_sp: np.ndarray, sp_gt_all: np.ndarray, u_list: list, offsets: list, num_novel: int) -> dict:
    """Computes offline voxel-level precision/recall/F1 and bridge false-positive AUROC for diagnostic logging."""
    eta_s, eta_l = [], []
    for c in range(1, num_novel + 1):
        b_idx = out["bridges"][c].cpu().numpy() if out is not None else np.zeros((0,), dtype=np.int64)
        if b_idx.size > 0:
            gt_b = sp_gt_all[b_idx]
            kn = gt_b >= 0
            if kn.any():
                eta_s.append(out["eta"][c].cpu().numpy()[kn])
                eta_l.append((gt_b[kn] != c).astype(np.int32))
    auroc = compute_auroc_fast(np.concatenate(eta_s), np.concatenate(eta_l)) if eta_s else 0.0

    w_C_any = (out["w_C"][:, 1:].max(dim=1).values > 0).cpu().numpy() if out is not None else np.zeros_like(p_sp, dtype=bool)
    tp = fp = gt_nv = bg_ok = bg_tot = bg_gt = c_tp = c_fp = 0
    per_tp = np.zeros(num_novel + 1, dtype=np.int64)
    per_fp = np.zeros(num_novel + 1, dtype=np.int64)

    for idx_s, it in enumerate(u_list):
        off = offsets[idx_s]
        vsp, vgt = it["v_sp"], it["v_gt"]
        vp = p_sp[off:off + it["n_sp"]][vsp]
        vc = w_C_any[off:off + it["n_sp"]][vsp]
        kn = vgt >= 0
        gt_nv += int((vgt > 0).sum())
        bg_gt += int((vgt == 0).sum())
        for c in range(1, num_novel + 1):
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
    return dict(
        auroc=round(auroc, 4),
        all_prec=round(allp, 2),
        all_rec=round(allr, 2),
        all_f1=round(2.0 * allp * allr / max(allp + allr, 1e-6), 2),
        c_prec=round(100.0 * c_tp / max(c_tp + c_fp, 1), 2),
        c_rec=round(100.0 * c_tp / max(gt_nv, 1), 2),
        bg_prec=round(100.0 * bg_ok / max(bg_tot, 1), 2),
        bg_pass=round(100.0 * bg_tot / max(bg_gt, 1), 2),
        active_nv=int((per_tp[1:] + per_fp[1:] > 0).sum()),
    )
