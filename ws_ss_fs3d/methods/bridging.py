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


@torch.no_grad()
def _topk_mean_sim(z_q: torch.Tensor, z_ref: torch.Tensor, k: int = 16, chunk: int = 4096) -> torch.Tensor:
    if z_ref.shape[0] == 0:
        return torch.zeros((z_q.shape[0],), device=z_q.device, dtype=z_q.dtype)
    k_eff = min(k, z_ref.shape[0])
    out = torch.empty((z_q.shape[0],), device=z_q.device, dtype=z_q.dtype)
    for st in range(0, z_q.shape[0], chunk):
        ed = min(st + chunk, z_q.shape[0])
        zq = z_q[st:ed]
        top_s = None
        for dst in range(0, z_ref.shape[0], chunk):
            ded = min(dst + chunk, z_ref.shape[0])
            ct = torch.topk(zq @ z_ref[dst:ded].T, k=min(k_eff, ded - dst), dim=1).values
            top_s = ct if top_s is None else torch.topk(torch.cat([top_s, ct], dim=1), k=k_eff, dim=1).values
        out[st:ed] = top_s.mean(dim=1)
    return out


@torch.no_grad()
def compute_dbase_within_metric(z_db: torch.Tensor, y_db: torch.Tensor, num_base: int) -> torch.Tensor:
    """Computes legal 40% D_base Within-Class Covariance Metric A = (Sigma_W + lambda I)^{-1/2}.

    Uses finite-sample dimension-to-sample shrinkage lambda = clip(0.25 + 5*D / N_db, 0.25, 0.60)
    so the exact same formula automatically regularizes both large (ScanNet) and smaller (S3DIS) pools.
    """
    z = z_db.float()
    D = z.shape[1]
    centered = []
    for b in range(num_base):
        mb = y_db == b
        if int(mb.sum().item()) > 1:
            zb = z[mb]
            centered.append(zb - zb.mean(dim=0, keepdim=True))
    if not centered:
        return torch.eye(D, device=z.device, dtype=torch.float32)
    zc = torch.cat(centered, dim=0)
    n = float(zc.shape[0])
    cov_w = (zc.T @ zc) / n
    mu_tr = torch.trace(cov_w) / float(D)
    eff_sh = float(np.clip(0.25 + (5.0 * float(D)) / max(n, 1.0), 0.25, 0.60))
    cov_reg = (1.0 - eff_sh) * cov_w + eff_sh * mu_tr * torch.eye(D, device=z.device, dtype=torch.float32)
    evals, evecs = torch.linalg.eigh(cov_reg)
    return evecs @ torch.diag(evals.clamp_min(1e-5).rsqrt()) @ evecs.T


def build_sp_3d_context(
    z_sp: torch.Tensor,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_contact: np.ndarray = None,
) -> torch.Tensor:
    """Computes contact-weighted 1-hop 3D physical neighborhood context features per superpoint (pure 3D)."""
    n_sp = z_sp.shape[0]
    z_cpu = z_sp.detach().float().cpu()
    ctx = torch.zeros_like(z_cpu)
    cnt = torch.zeros((n_sp, 1), dtype=z_cpu.dtype)
    if edge_src is not None and edge_src.size > 0:
        s = torch.from_numpy(edge_src.astype(np.int64))
        d = torch.from_numpy(edge_dst.astype(np.int64))
        valid_e = (s >= 0) & (s < n_sp) & (d >= 0) & (d < n_sp)
        if valid_e.any():
            s, d = s[valid_e], d[valid_e]
            if edge_contact is not None and edge_contact.size == edge_src.size:
                w = torch.from_numpy(np.log1p(np.maximum(edge_contact[valid_e.numpy()].astype(np.float32), 0.0))).unsqueeze(1)
            else:
                w = torch.ones((s.shape[0], 1), dtype=z_cpu.dtype)
            ctx.index_add_(0, s, z_cpu[d] * w)
            ctx.index_add_(0, d, z_cpu[s] * w)
            cnt.index_add_(0, s, w)
            cnt.index_add_(0, d, w)
    has = cnt.squeeze(1) > 0
    out = z_cpu.clone()
    if has.any():
        out[has] = F.normalize(ctx[has] / cnt[has], dim=-1)
    return out


def _fit_anchored_bn_discriminator(
    base_pools: list,
    sup_pools: list,
    bridge_pools: list,
    bridge_weights: list,
    num_base: int,
    num_novel: int,
    device: torch.device,
    br_frac: float = 0.5,
    steps: int = 160,
    lr: float = 0.05,
    wd: float = 1e-2,
    w_init: torch.Tensor = None,
    b_init: torch.Tensor = None,
    bias_l2: float = 0.0,
) -> tuple:
    """Support-anchored balanced (B+N) cosine discriminator for Counterfactual Bridge EM."""
    D = base_pools[0].shape[1]
    if w_init is None:
        w_list = [
            F.normalize(p.mean(dim=0), dim=-1) if p.shape[0] > 0 else torch.zeros((D,), device=device)
            for p in (base_pools + sup_pools)
        ]
        W = torch.stack(w_list, dim=0).clone().detach().requires_grad_(True)
        bias = torch.zeros((num_base + num_novel,), device=device, requires_grad=True)
    else:
        W = w_init.clone().detach().requires_grad_(True)
        bias = b_init.clone().detach().requires_grad_(True)

    opt = torch.optim.AdamW([W, bias], lr=lr, weight_decay=wd)
    br_probs = []
    for c in range(num_novel):
        bw = bridge_weights[c] if (bridge_weights is not None and c < len(bridge_weights)) else None
        if bw is not None and bw.numel() > 0:
            p = bw.clamp_min(1e-4)
            br_probs.append(p / p.sum())
        else:
            br_probs.append(None)

    with torch.enable_grad():
        for _ in range(steps):
            xs, ys, ws = [], [], []
            for b in range(num_base):
                pb = base_pools[b]
                if pb.shape[0] == 0:
                    continue
                k1 = min(64, pb.shape[0])
                xs.append(pb[torch.randint(0, pb.shape[0], (k1,), device=device)])
                ys.append(torch.full((k1,), b, dtype=torch.long, device=device))
                ws.append(torch.ones((k1,), device=device))
            for c in range(num_novel):
                ps = sup_pools[c]
                pbc = bridge_pools[c] if (bridge_pools is not None and c < len(bridge_pools)) else None
                if pbc is not None and pbc.shape[0] >= 4 and br_frac > 0.0:
                    k_br = max(4, int(round(64 * br_frac)))
                    k_sup = 64 - k_br
                    if ps.shape[0] > 0:
                        xs.append(ps[torch.randint(0, ps.shape[0], (k_sup,), device=device)])
                        ys.append(torch.full((k_sup,), num_base + c, dtype=torch.long, device=device))
                        ws.append(torch.ones((k_sup,), device=device))
                    if br_probs[c] is not None:
                        bi = torch.multinomial(br_probs[c], k_br, replacement=True)
                        wb = bridge_weights[c][bi]
                    else:
                        bi = torch.randint(0, pbc.shape[0], (k_br,), device=device)
                        wb = torch.ones((k_br,), device=device)
                    xs.append(pbc[bi])
                    ys.append(torch.full((k_br,), num_base + c, dtype=torch.long, device=device))
                    ws.append(wb)
                elif ps.shape[0] > 0:
                    k1 = min(64, ps.shape[0])
                    xs.append(ps[torch.randint(0, ps.shape[0], (k1,), device=device)])
                    ys.append(torch.full((k1,), num_base + c, dtype=torch.long, device=device))
                    ws.append(torch.ones((k1,), device=device))
            xb, yb, wb = torch.cat(xs, dim=0), torch.cat(ys, dim=0), torch.cat(ws, dim=0)
            lg = 12.0 * (F.normalize(xb, dim=-1) @ F.normalize(W, dim=-1).T) + bias
            ce = F.cross_entropy(lg, yb, reduction="none")
            loss = (ce * wb).sum() / wb.sum().clamp_min(1e-6)
            if bias_l2 > 0.0:
                loss = loss + bias_l2 * (bias ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return F.normalize(W.detach(), dim=-1), bias.detach()


def run_ocsb_v2_bridging(
    z_u: torch.Tensor,
    val_u: torch.Tensor,
    z_db: torch.Tensor,
    y_db: torch.Tensor,
    z_sfg: torch.Tensor,
    y_sfg: torch.Tensor,
    sub_banks: list,
    neg_sup: dict,
    num_base: int,
    num_novel: int,
    sp_vox_sizes: np.ndarray,
    edges_per_scene: list = None,
    offs: list = None,
    n_em_rounds: int = 2,
    fg_damp: bool = True,
    seed: int = 42,
    g_u: torch.Tensor = None,
    g_db: torch.Tensor = None,
    g_sfg: torch.Tensor = None,
    sb_geo: list = None,
    neg_geo: dict = None,
    alpha_geo: float = 0.0,
    c_u: torch.Tensor = None,
    c_db: torch.Tensor = None,
    c_sfg: torch.Tensor = None,
    sb_ctx: list = None,
    neg_ctx: dict = None,
    alpha_ctx: float = 0.0,
    bias_l2: float = 0.0,
    full_comp_csr: bool = False,
    w_pow: float = 1.0,
    cf_gate: bool = False,
    no_whiten: bool = False,
    no_csr: bool = False,
    verifier_probs: torch.Tensor = None,
    verifier_logits: torch.Tensor = None,
    dual_csr_mode: str = "none",
    export_csr_mode: str = "none",
    dual_consensus: bool = False,
    dual_consensus_mode: str = "avg",
) -> tuple:
    """Pure-3D Context-Geo 3D-OCSB (Within-Class Base-Debiased Metric + Full-Competitor Counterfactual Bridge EM + 1-Way 3D Edges).

    Returns (p_sp, w_sp, role_sp, out_dict) fully compatible with audit_pseudo_bank & trainer loops.
    """
    device = z_u.device
    R = z_u.shape[0]
    torch.manual_seed(seed)

    use_geo = (alpha_geo > 0.0) and (g_u is not None) and (g_db is not None) and (g_sfg is not None)
    use_ctx = (alpha_ctx > 0.0) and (c_u is not None) and (c_db is not None) and (c_sfg is not None)
    mu_g = g_db.float().to(device).mean(dim=0, keepdim=True) if use_geo else None
    sd_g = g_db.float().to(device).std(dim=0, keepdim=True).clamp_min(1e-3) if use_geo else None
    ctx_dim = c_db.shape[1] if use_ctx else 0
    geo_dim = g_db.shape[1] if use_geo else 0

    def _fuse(z: torch.Tensor, c: torch.Tensor = None, g: torch.Tensor = None) -> torch.Tensor:
        zd = z.float().to(device)
        if zd.shape[0] == 0:
            return torch.zeros((0, zd.shape[1] + ctx_dim + geo_dim), device=device)
        if not use_ctx and not use_geo:
            return F.normalize(zd, dim=-1)
        parts = [F.normalize(zd, dim=-1)]
        if use_ctx:
            cd = c.float().to(device) if (c is not None and c.shape[0] == zd.shape[0]) else zd
            parts.append(alpha_ctx * F.normalize(cd, dim=-1))
        if use_geo:
            gd = g.float().to(device) if (g is not None and g.shape[0] == zd.shape[0]) else mu_g.expand(zd.shape[0], -1)
            gn = F.normalize(((gd - mu_g) / sd_g).clamp(-3.0, 3.0), dim=-1)
            parts.append(alpha_geo * gn)
        return F.normalize(torch.cat(parts, dim=-1), dim=-1)

    zu_in = _fuse(z_u, c_u, g_u)
    zdb_in = _fuse(z_db, c_db, g_db)
    zsfg_in = _fuse(z_sfg, c_sfg, g_sfg)
    sbs_in = [
        _fuse(
            sub_banks[i],
            sb_ctx[i] if (use_ctx and sb_ctx is not None and i < len(sb_ctx)) else None,
            sb_geo[i] if (use_geo and sb_geo is not None and i < len(sb_geo)) else None,
        )
        for i in range(num_novel)
    ]
    ns_in = {
        c: _fuse(
            neg_sup[c],
            neg_ctx[c] if (use_ctx and neg_ctx is not None and c in neg_ctx) else None,
            neg_geo[c] if (use_geo and neg_geo is not None and c in neg_geo) else None,
        )
        for c in range(1, num_novel + 1)
    }

    # 1. Legal 40% D_base Within-Class Covariance Metric A = (Sigma_W + lambda I)^{-1/2}
    y_db_dev = y_db.long().to(device)
    A = torch.eye(zdb_in.shape[1], device=device, dtype=torch.float32) if no_whiten else compute_dbase_within_metric(zdb_in, y_db_dev, num_base)

    def _tr(x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x.float().to(device) @ A, dim=-1) if x.shape[0] > 0 else x.float().to(device)

    zu = _tr(zu_in)
    zdb_full = _tr(zdb_in)
    zsfg = _tr(zsfg_in)
    y_sfg_dev = y_sfg.long().to(device)
    sbs = [_tr(sb) for sb in sbs_in]
    nsup = {c: _tr(ns_in[c]) if ns_in[c].shape[0] > 0 else torch.zeros((0, zu.shape[1]), device=device) for c in range(1, num_novel + 1)}
    zdb_sub = zdb_full[torch.linspace(0, zdb_full.shape[0] - 1, min(16000, zdb_full.shape[0])).long()] if zdb_full.shape[0] > 0 else zdb_full

    base_pools = [zdb_full[y_db_dev == b] for b in range(num_base)]
    sup_pools = [zsfg[y_sfg_dev == c] for c in range(1, num_novel + 1)]

    # 2. Initial generalized (B+N) Support+D_base discriminative anchor
    W_cur, b_cur = _fit_anchored_bn_discriminator(
        base_pools, sup_pools, None, None, num_base, num_novel, device, br_frac=0.0, steps=180, bias_l2=bias_l2,
    )

    with torch.no_grad():
        rho_db = _topk_mean_sim(zdb_sub[:min(4000, zdb_sub.shape[0])], zdb_sub, k=17) if zdb_sub.shape[0] > 1 else torch.zeros((1,), device=device)
        base_hi = float(torch.quantile(rho_db, 0.50).item()) if rho_db.numel() > 0 else 0.85
        rho_u = _topk_mean_sim(zu, zdb_sub, k=16)

        lg_j0 = 12.0 * (zu @ W_cur.T) + b_cur
        lg_m0 = torch.cat([torch.logsumexp(lg_j0[:, :num_base], dim=1, keepdim=True), lg_j0[:, num_base:]], dim=1)
        q0 = F.softmax(lg_m0, dim=1)
        c0_hat = q0.argmax(dim=1)

    val_np = val_u.detach().cpu().numpy()
    zu_np = zu.detach().cpu().numpy()
    rho_np = rho_u.detach().cpu().numpy()
    last_bridges = {c: torch.zeros((0,), dtype=torch.long, device=device) for c in range(1, num_novel + 1)}
    last_eta = {c: torch.zeros((0,), device=device) for c in range(1, num_novel + 1)}

    # 3. Counterfactual 3D Omission-Aware Bridge EM (OASB + CSR + 1-Way 3D Physical Edges)
    for _ in range(n_em_rounds):
        with torch.no_grad():
            lg_j = 12.0 * (zu @ W_cur.T) + b_cur
            lg_m = torch.cat([torch.logsumexp(lg_j[:, :num_base], dim=1, keepdim=True), lg_j[:, num_base:]], dim=1)
            q_m = F.softmax(lg_m, dim=1)
            c_m = q_m.argmax(dim=1)

            br_pools, br_wts = [], []
            use_dual_csr = (dual_csr_mode != "none") and (verifier_probs is not None)
            geo_by_c = [[] for _ in range(num_novel)]
            if edges_per_scene is not None and offs is not None:
                p_cur_np = np.where(val_np & (c_m.cpu().numpy() > 0), c_m.cpu().numpy(), -1).astype(np.int8)
                q_np = q_m.cpu().numpy()
                for r_i, (src, dst, ncos) in enumerate(edges_per_scene):
                    if src.size == 0:
                        continue
                    st, ed = offs[r_i], offs[r_i + 1]
                    pl, ql, zl, rl = p_cur_np[st:ed], q_np[st:ed], zu_np[st:ed], rho_np[st:ed]
                    if not (pl > 0).any():
                        continue
                    sim_e = (zl[src] * zl[dst]).sum(axis=1)
                    ok_e = (sim_e >= 0.72) & (ncos >= 0.40)
                    if not ok_e.any():
                        continue
                    se, de = src[ok_e], dst[ok_e]
                    for u_n, v_n in ((se, de), (de, se)):
                        m_g = (pl[u_n] > 0) & (ql[u_n, np.maximum(pl[u_n], 0)] >= 0.60) & (pl[v_n] < 0) & (rl[v_n] < base_hi)
                        if m_g.any():
                            for cc_u, vv_n in zip(pl[u_n[m_g]], v_n[m_g]):
                                geo_by_c[int(cc_u) - 1].append(st + int(vv_n))

            for c in range(1, num_novel + 1):
                idx = torch.nonzero(val_u & (c_m == c) & (q_m[:, c] >= 0.50), as_tuple=False).squeeze(-1)
                if idx.numel() > 2048:
                    idx = idx[torch.argsort(q_m[idx, c])[torch.linspace(0, idx.numel() - 1, 2048, device=device).long()]]
                gi = torch.tensor(list(set(geo_by_c[c - 1])), dtype=torch.long, device=device) if geo_by_c[c - 1] else torch.zeros((0,), dtype=torch.long, device=device)

                if use_dual_csr:
                    w_idx = q_m[idx, c] if idx.numel() > 0 else torch.zeros((0,), device=device)
                    gw = torch.full((gi.numel(),), 0.75, device=device)
                    all_i = torch.cat([idx, gi], dim=0) if (idx.numel() > 0 and gi.numel() > 0) else (idx if idx.numel() > 0 else gi)
                    all_w = torch.cat([w_idx, gw], dim=0) if (idx.numel() > 0 and gi.numel() > 0) else (w_idx if idx.numel() > 0 else gw)
                    if all_i.numel() > 0:
                        pc = verifier_probs[all_i, num_base + c - 1].to(device)
                        pm = pc.mean().clamp_min(1e-6)
                        if dual_csr_mode == "p_soft":
                            all_w = all_w * (pc / pm).clamp(0.05, 3.0)
                        elif dual_csr_mode == "p_mm":
                            all_w = all_w * (pc / (pc + pm))
                        elif dual_csr_mode == "p_med":
                            if all_i.numel() >= 8:
                                kp = pc >= pc.median()
                                all_i, all_w, pc = all_i[kp], all_w[kp], pc[kp]
                            all_w = all_w * (pc / pc.mean().clamp_min(1e-6)).clamp(0.2, 2.0)
                        last_bridges[c] = all_i
                        last_eta[c] = 1.0 - pc
                        br_pools.append(zu[all_i])
                        br_wts.append(all_w)
                    else:
                        last_bridges[c] = torch.zeros((0,), dtype=torch.long, device=device)
                        last_eta[c] = torch.zeros((0,), device=device)
                        br_pools.append(torch.zeros((0, zu.shape[1]), device=device))
                        br_wts.append(torch.zeros((0,), device=device))
                    continue

                last_bridges[c] = idx
                if idx.numel() == 0:
                    last_eta[c] = torch.zeros((0,), device=device)
                    br_pools.append(torch.zeros((0, zu.shape[1]), device=device))
                    br_wts.append(torch.zeros((0,), device=device))
                else:
                    z_B = zu[idx]
                    if no_csr:
                        last_eta[c] = torch.zeros((idx.numel(),), device=device)
                        br_pools.append(z_B)
                        br_wts.append(q_m[idx, c])
                    else:
                        pos_s = (z_B @ sbs[c - 1].T).max(dim=1).values
                        neg_s = rho_u[idx]
                        if nsup[c].shape[0] > 0:
                            neg_s = torch.maximum(neg_s, _topk_mean_sim(z_B, nsup[c], k=16))
                        if full_comp_csr and num_novel > 1:
                            other_sbs = [sbs[j] for j in range(num_novel) if j != (c - 1) and sbs[j].shape[0] > 0]
                            if other_sbs:
                                neg_s = torch.maximum(neg_s, (z_B @ torch.cat(other_sbs, dim=0).T).max(dim=1).values)
                        cf_risk = neg_s - pos_s
                        last_eta[c] = cf_risk
                        keep = (cf_risk <= torch.quantile(cf_risk, 0.70)) if idx.numel() >= 8 else torch.ones_like(cf_risk, dtype=torch.bool)
                        zk = z_B[keep]
                        wk = q_m[idx[keep], c] * torch.sigmoid((pos_s[keep] - neg_s[keep]) / 0.10)
                        br_pools.append(zk)
                        br_wts.append(wk)
                if gi.numel() > 0:
                    br_pools[c - 1] = torch.cat([br_pools[c - 1], zu[gi]], dim=0)
                    br_wts[c - 1] = torch.cat([br_wts[c - 1], torch.full((gi.numel(),), 0.75, device=device)], dim=0)

        W_cur, b_cur = _fit_anchored_bn_discriminator(
            base_pools, sup_pools, br_pools, br_wts, num_base, num_novel, device,
            br_frac=0.5, steps=120, w_init=W_cur, b_init=b_cur, bias_l2=bias_l2,
        )

    # 4. Final posterior & clean reliability-weighted pseudo-label export
    with torch.no_grad():
        lg_jf = 12.0 * (zu @ W_cur.T) + b_cur
        lg_mf = torch.cat([torch.logsumexp(lg_jf[:, :num_base], dim=1, keepdim=True), lg_jf[:, num_base:]], dim=1)
        P_bar = F.softmax(lg_mf, dim=1)
        if dual_consensus and verifier_probs is not None:
            vp_dev = verifier_probs.to(device)
            P_ad = torch.cat([vp_dev[:, :num_base].sum(dim=1, keepdim=True), vp_dev[:, num_base:]], dim=1)
            if dual_consensus_mode == "geom":
                pg = torch.sqrt((P_bar * P_ad).clamp_min(1e-12))
                P_bar = pg / pg.sum(dim=1, keepdim=True).clamp_min(1e-8)
            elif dual_consensus_mode == "agree":
                c_frz = P_bar.argmax(dim=1)
                c_ad = P_ad.argmax(dim=1)
                fg_union = val_u & ((c_frz > 0) | (c_ad > 0))
                fg_inter = val_u & (c_frz > 0) & (c_frz == c_ad)
                rho_ag = float(fg_inter.sum().item()) / float(max(int(fg_union.sum().item()), 1))
                lam = 0.5 * rho_ag
                P_bar = (1.0 - lam) * P_bar + lam * P_ad
            else:
                P_bar = 0.5 * P_bar + 0.5 * P_ad
        c_bar_hat = P_bar.argmax(dim=1)

    cb_np = c_bar_hat.cpu().numpy()
    c0_np = c0_hat.cpu().numpy()
    pb_np = P_bar.cpu().numpy()
    p_sp = np.full(R, -1, dtype=np.int8)
    w_sp = np.zeros(R, dtype=np.float32)
    role_sp = np.full(R, -1, dtype=np.int8)

    cf_rel = [
        float((last_eta[c] < 0.0).float().mean().item()) if last_eta[c].numel() > 0 else 0.0
        for c in range(1, num_novel + 1)
    ]
    keep_fg = val_np & (cb_np > 0)
    if keep_fg.any():
        p_sp[keep_fg] = cb_np[keep_fg].astype(np.int8)
        pw_raw = np.clip(pb_np[keep_fg, cb_np[keep_fg]], 0.0, 1.0)
        w_sp[keep_fg] = (np.power(pw_raw, float(w_pow)) if w_pow != 1.0 else pw_raw).astype(np.float32)
        role_sp[keep_fg] = np.where(c0_np[keep_fg] == cb_np[keep_fg], np.int8(1), np.int8(2))
        if cf_gate:
            for c in range(1, num_novel + 1):
                w_sp[p_sp == c] *= float(np.clip(0.4 + 0.8 * cf_rel[c - 1], 0.4, 1.0))
        if export_csr_mode == "p_mm" and verifier_probs is not None:
            vp_np = verifier_probs.detach().cpu().numpy()
            for c in range(1, num_novel + 1):
                mc = p_sp == c
                if int(mc.sum()) >= 4:
                    pc = vp_np[mc, num_base + c - 1]
                    pm = max(float(pc.mean()), 1e-6)
                    w_sp[mc] *= (pc / (pc + pm)).astype(np.float32)
        elif export_csr_mode == "z_sig" and verifier_logits is not None:
            vl_np = verifier_logits.detach().cpu().numpy()
            n_tot = num_base + num_novel
            for c in range(1, num_novel + 1):
                mc = p_sp == c
                if int(mc.sum()) >= 4:
                    col = num_base + c - 1
                    other_cols = [k for k in range(n_tot) if k != col]
                    mv = vl_np[mc, col] - vl_np[mc][:, other_cols].max(axis=1)
                    zm = (mv - mv.mean()) / max(float(mv.std()), 1e-4)
                    w_sp[mc] *= (1.0 / (1.0 + np.exp(-zm))).astype(np.float32)

    if fg_damp:
        cls_vols = [int(sp_vox_sizes[p_sp == c].sum()) for c in range(1, num_novel + 1)]
        pos_vols = [v for v in cls_vols if v > 0]
        med_v = float(np.median(pos_vols)) if pos_vols else 0.0
        if med_v > 0:
            for c, v in enumerate(cls_vols, start=1):
                if v > med_v:
                    w_sp[p_sp == c] *= float(np.sqrt(med_v / float(v)))

    w_c_mat = torch.zeros((R, num_novel + 1), device=device)
    m_rec = (role_sp == 2) & (p_sp > 0)
    if m_rec.any():
        r_idx = torch.from_numpy(np.nonzero(m_rec)[0]).long().to(device)
        c_idx = torch.from_numpy(p_sp[m_rec].astype(np.int64)).long().to(device)
        w_c_mat[r_idx, c_idx] = torch.from_numpy(w_sp[m_rec]).to(device)
    out_dict = dict(
        c0_hat=c0_hat, c_bar_hat=c_bar_hat, q_R=q0, P_bar=P_bar,
        Q_joint=F.softmax(lg_jf, dim=1), rho_u=rho_u, base_hi=base_hi,
        bridges=last_bridges, eta=last_eta, cf_rel=cf_rel,
        w_C=w_c_mat,
        w_B={c: torch.ones((last_bridges[c].numel(),), device=device) for c in range(1, num_novel + 1)},
    )
    return p_sp, w_sp, role_sp, out_dict


def build_trizone_prob_bank(
    Q_joint: torch.Tensor,
    rho_u: torch.Tensor,
    base_hi: float,
    val_u: torch.Tensor,
    num_base: int,
    num_novel: int,
    u_scenes: list,
    offs: list,
    c0_hat: torch.Tensor = None,
    z2_conf: float = 0.90,
) -> tuple:
    """Omission-Aware Tri-Zone Decomposition on unlabeled superpoints U:
    - Zone I  (Verified Novel Bridges & 3D Omission Recovery): argmax_marg(Q) > 0 -> full (B+N) soft Q_joint.
    - Zone II (Base-Manifold-Certified Safe Base): argmax_marg == 0 & Q_base >= z2_conf & rho_u >= base_hi -> safe (B+N) base Q_joint.
    - Zone III (Omission-Ambiguous Zone): remaining bg superpoints -> abstained (p=-1, w=0), protecting omitted novel objects.
    """
    Q_cpu = Q_joint.detach().float().cpu()
    Q_cpu = Q_cpu / Q_cpu.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    P_marg = torch.cat([Q_cpu[:, :num_base].sum(dim=-1, keepdim=True), Q_cpu[:, num_base:]], dim=-1)
    cb_np = P_marg.argmax(dim=-1).numpy()
    pm_np = P_marg.numpy()
    val_np = val_u.detach().cpu().numpy().astype(bool)
    rho_np = rho_u.detach().cpu().numpy()
    c0_np = c0_hat.detach().cpu().numpy() if c0_hat is not None else cb_np

    R = cb_np.shape[0]
    p_sp = np.full(R, -1, dtype=np.int8)
    w_sp = np.zeros(R, dtype=np.float32)
    role_sp = np.full(R, -1, dtype=np.int8)

    # Zone I: verified novel superpoints
    m_z1 = val_np & (cb_np > 0)
    if m_z1.any():
        p_sp[m_z1] = cb_np[m_z1].astype(np.int8)
        w_sp[m_z1] = pm_np[m_z1, cb_np[m_z1]].astype(np.float32)
        role_sp[m_z1] = np.where(c0_np[m_z1] == cb_np[m_z1], np.int8(1), np.int8(2))

    # Zone II: base-manifold-certified safe background (zero omission risk)
    m_z2 = val_np & (cb_np == 0) & (pm_np[:, 0] >= float(z2_conf)) & (rho_np >= float(base_hi))
    if m_z2.any():
        p_sp[m_z2] = 0
        w_sp[m_z2] = pm_np[m_z2, 0].astype(np.float32)
        role_sp[m_z2] = 0

    Q_np16 = Q_cpu.numpy().astype(np.float16)
    sp_prob_bank = {sc: Q_np16[offs[i]:offs[i + 1]].copy() for i, sc in enumerate(u_scenes)}
    return p_sp, w_sp, role_sp, sp_prob_bank
