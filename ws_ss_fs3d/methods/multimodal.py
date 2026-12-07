"""Multimodal pseudo-label generation (RegionPLC 512d + CLIP text): MM-3D-OCSB, GFS-VL, and GFS-VL+."""

import numpy as np
import torch
import torch.nn.functional as F

from ws_ss_fs3d.methods.prototypes import score_fg_local_global


def _build_dual_space_scorer(
    z3_u: torch.Tensor,
    zvl_u: torch.Tensor,
    valid_sp: torch.Tensor,
    p3_fg: torch.Tensor,
    sb3_fg: list,
    p3_bg: torch.Tensor,
    pvl_fg: torch.Tensor,
    sbvl_fg: list,
    pvl_bg: torch.Tensor,
    T_b: torch.Tensor,
    T_n: torch.Tensor,
    alpha_txt: float = 0.6,
    tau_vis: float = 0.15,
):
    """Constructs 704-d joint [3D, VLM] features and variance-matched visual + CLIP text 20-class scorer."""
    B, N = p3_bg.shape[0], p3_fg.shape[0]
    zj_u = F.normalize(torch.cat([z3_u, zvl_u], dim=1), dim=-1)
    pj_bg = F.normalize(torch.cat([p3_bg, pvl_bg], dim=1), dim=-1)
    pj_fg = F.normalize(torch.cat([p3_fg, pvl_fg], dim=1), dim=-1)
    sb_j = []
    for c in range(N):
        b3, bv = sb3_fg[c], sbvl_fg[c]
        if b3.shape[0] == bv.shape[0] and b3.shape[0] > 1:
            sb_j.append(F.normalize(torch.cat([b3, bv], dim=1), dim=-1))
        else:
            sb_j.append(pj_fg[c].unsqueeze(0))

    sv_u = torch.cat([(zj_u @ pj_bg.T) / tau_vis, score_fg_local_global(zj_u, pj_fg, sb_j, tau=tau_vis, tau_p=tau_vis)], dim=1)
    st_u = torch.cat([zvl_u @ T_b.T, zvl_u @ T_n.T], dim=1)
    scale_t = float(
        (sv_u - sv_u.mean(dim=1, keepdim=True))[valid_sp].std().item()
        / max(1e-6, (st_u - st_u.mean(dim=1, keepdim=True))[valid_sp].std().item())
    )

    def score_20(zj: torch.Tensor, zv: torch.Tensor) -> tuple:
        sv = torch.cat([(zj @ pj_bg.T) / tau_vis, score_fg_local_global(zj, pj_fg, sb_j, tau=tau_vis, tau_p=tau_vis)], dim=1)
        st = torch.cat([zv @ T_b.T, zv @ T_n.T], dim=1)
        st_m = (st - st.mean(dim=1, keepdim=True)) * scale_t + sv.mean(dim=1, keepdim=True)
        s20 = (1.0 - alpha_txt) * sv + alpha_txt * st_m
        return s20[:, :B], s20[:, B:]

    return zj_u, score_20


def _select_bg_superpoints(
    p_sp: np.ndarray,
    w_sp: np.ndarray,
    role_sp: np.ndarray,
    bg_cand: np.ndarray,
    bg_scores: np.ndarray,
    sp_vox_sizes: np.ndarray,
    bg_ratio: float,
    bg_weight_values: np.ndarray = None,
):
    """Selects top-confidence background superpoints matching bg_ratio * foreground voxel volume."""
    if bg_ratio == 0.0 or bg_cand.size == 0:
        return
    if bg_ratio < 0.0:
        sel_bg = bg_cand
    else:
        fg_vol = int(sp_vox_sizes[p_sp > 0].sum())
        target_bg_vol = int(round(bg_ratio * fg_vol))
        if target_bg_vol <= 0:
            return
        ord_bg = bg_cand[np.argsort(-bg_scores[bg_cand])]
        k_bg = int(np.searchsorted(np.cumsum(sp_vox_sizes[ord_bg]), target_bg_vol)) + 1
        sel_bg = ord_bg[:min(k_bg, ord_bg.size)]
    if sel_bg.size > 0:
        p_sp[sel_bg] = np.int8(0)
        w_sp[sel_bg] = bg_weight_values[sel_bg].astype(np.float32) if bg_weight_values is not None else np.float32(1.0)
        role_sp[sel_bg] = np.int8(0)


@torch.no_grad()
def run_mm_ocsb_bridging(
    z3_u: torch.Tensor,
    zvl_u: torch.Tensor,
    valid_sp: torch.Tensor,
    p3_fg: torch.Tensor,
    sb3_fg: list,
    p3_bg: torch.Tensor,
    pvl_fg: torch.Tensor,
    sbvl_fg: list,
    pvl_bg: torch.Tensor,
    T_b: torch.Tensor,
    T_n: torch.Tensor,
    neg3: dict,
    neg_vl: dict,
    sp_vox_sizes: np.ndarray,
    alpha_txt: float = 0.6,
    tau_vis: float = 0.15,
    kappa: float = 1.0,
    neg_quantile: float = 0.999,
    top_k_neg: int = 32,
    top_k_bridge: int = 16,
    max_bridges: int = 2048,
    chunk_size: int = 4096,
    fg_damp: bool = True,
    bg_ratio: float = 0.0,
    no_bridge: bool = False,
) -> tuple:
    """Multimodal MM-3D-OCSB: 704-d joint prototypes + variance-matched text scoring + original Eq.(8) CSR."""
    device = z3_u.device
    R, N = z3_u.shape[0], p3_fg.shape[0]
    zj_u, score_20 = _build_dual_space_scorer(
        z3_u, zvl_u, valid_sp, p3_fg, sb3_fg, p3_bg, pvl_fg, sbvl_fg, pvl_bg, T_b, T_n, alpha_txt, tau_vis
    )

    neg_j, neg_vl_aligned = {}, {}
    for c in range(1, N + 1):
        z3d, zvd = neg3[c], neg_vl[c]
        m_len = min(z3d.shape[0], zvd.shape[0])
        if m_len > 0:
            neg_j[c] = F.normalize(torch.cat([z3d[:m_len], zvd[:m_len]], dim=1), dim=-1)
            neg_vl_aligned[c] = zvd[:m_len]
        else:
            neg_j[c] = torch.zeros((0, zj_u.shape[1]), dtype=zj_u.dtype, device=device)
            neg_vl_aligned[c] = torch.zeros((0, zvl_u.shape[1]), dtype=zvl_u.dtype, device=device)

    s0_b20, s0_f = score_20(zj_u, zvl_u)
    s0 = torch.cat([torch.logsumexp(s0_b20, dim=1, keepdim=True), s0_f], dim=1)
    q_R = F.softmax(s0, dim=1)
    c0_hat = q_R.argmax(dim=1)

    tau_b = torch.zeros((N,), dtype=zj_u.dtype, device=device)
    for c in range(1, N + 1):
        zDj, zDv = neg_j[c], neg_vl_aligned[c]
        if zDj.shape[0] > 0:
            sbD, sfD = score_20(zDj, zDv)
            qDc = F.softmax(torch.cat([torch.logsumexp(sbD, dim=1, keepdim=True), sfD], dim=1), dim=1)[:, c]
            tau_b[c - 1] = torch.quantile(qDc, neg_quantile)
        else:
            tau_b[c - 1] = 0.50

    best_fg = (q_R[:, 1:] / tau_b.clamp_min(1e-4).unsqueeze(0)).argmax(dim=1)
    bridges, eta_dict = {}, {}
    if no_bridge:
        for c in range(1, N + 1):
            bridges[c] = torch.zeros((0,), dtype=torch.long, device=device)
            eta_dict[c] = torch.zeros((0,), dtype=zj_u.dtype, device=device)
        s_bar = s0
        g_mat = torch.zeros_like(s0)
    else:
        s_bar_cols = [s0[:, 0]]
        g_cols = [torch.zeros((R,), dtype=zj_u.dtype, device=device)]
        for c in range(1, N + 1):
            b_idx = torch.nonzero(valid_sp & (best_fg == (c - 1)) & (q_R[:, c] >= tau_b[c - 1]), as_tuple=False).squeeze(-1)
            if b_idx.numel() > max_bridges:
                ord_i = torch.argsort(q_R[b_idx, c])
                b_idx = b_idx[ord_i][torch.linspace(0, b_idx.numel() - 1, steps=max_bridges, device=device).long()]
            bridges[c] = b_idx
            Mb = b_idx.numel()
            if Mb == 0:
                s_bar_cols.append(s0[:, c])
                g_cols.append(torch.zeros((R,), dtype=zj_u.dtype, device=device))
                eta_dict[c] = torch.zeros((0,), dtype=zj_u.dtype, device=device)
                continue

            z_B = zj_u[b_idx]
            q_B = q_R[b_idx, c].clamp_min(1e-6)
            log_qB, log_1pqB = torch.log(q_B), torch.log1p(q_B)
            zDj, zDv = neg_j[c], neg_vl_aligned[c]
            Md = zDj.shape[0]
            if Md > 0:
                _, sfD = score_20(zDj, zDv)
                sD_c = sfD[:, c - 1]
                k_eff = min(top_k_neg, Md)
                top_vals = None
                for dst in range(0, Md, chunk_size):
                    ded = min(dst + chunk_size, Md)
                    s0_Dc = sD_c[dst:ded]
                    sim_BD = (z_B @ zDj[dst:ded].T) / tau_vis
                    err = F.relu((torch.logaddexp(s0_Dc.unsqueeze(0), log_qB.unsqueeze(1) + sim_BD) - log_1pqB.unsqueeze(1)) - s0_Dc.unsqueeze(0))
                    ct = torch.topk(err, k=min(k_eff, ded - dst), dim=1).values
                    top_vals = ct if top_vals is None else torch.topk(torch.cat([top_vals, ct], dim=1), k=k_eff, dim=1).values
                eta_B = top_vals.mean(dim=1)
            else:
                eta_B = torch.zeros((Mb,), dtype=zj_u.dtype, device=device)
            eta_dict[c] = eta_B

            sp_to_b = torch.full((R,), -1, dtype=torch.long, device=device)
            sp_to_b[b_idx] = torch.arange(Mb, device=device)
            s_bar_c = torch.empty((R,), dtype=zj_u.dtype, device=device)
            g_c = torch.empty((R,), dtype=zj_u.dtype, device=device)
            for st in range(0, R, chunk_size):
                ed = min(st + chunk_size, R)
                s0_Cr = s0[st:ed, c]
                sim_BC = (z_B @ zj_u[st:ed].T) / tau_vis
                dBC = (torch.logaddexp(s0_Cr.unsqueeze(0), log_qB.unsqueeze(1) + sim_BC) - log_1pqB.unsqueeze(1)) - s0_Cr.unsqueeze(0)
                V_pos = F.relu(dBC - eta_B.unsqueeze(1))
                b_loc = sp_to_b[st:ed]
                hs = b_loc >= 0
                if hs.any():
                    cols = torch.nonzero(hs, as_tuple=False).squeeze(-1)
                    V_pos[b_loc[cols], cols] = 0.0
                if Mb > top_k_bridge:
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

    p_sp = np.full(R, -1, dtype=np.int8)
    w_sp = np.zeros(R, dtype=np.float32)
    role_sp = np.full(R, -1, dtype=np.int8)
    c0_np, cb_np, pb_np = c0_hat.detach().cpu().numpy(), c_bar_hat.detach().cpu().numpy(), P_bar.detach().cpu().numpy()
    val_np = valid_sp.detach().cpu().numpy()
    keep_fg = val_np & (cb_np > 0)
    if keep_fg.any():
        p_sp[keep_fg] = cb_np[keep_fg].astype(np.int8)
        w_sp[keep_fg] = pb_np[keep_fg, cb_np[keep_fg]].astype(np.float32)
        role_sp[keep_fg] = np.where(c0_np[keep_fg] == cb_np[keep_fg], np.int8(1), np.int8(2))

    if fg_damp:
        cls_vols = [int(sp_vox_sizes[p_sp == c].sum()) for c in range(1, N + 1)]
        pos_vols = [v for v in cls_vols if v > 0]
        med_v = float(np.median(pos_vols)) if pos_vols else 0.0
        for c, v in enumerate(cls_vols, start=1):
            if med_v > 0 and v > med_v:
                w_sp[p_sp == c] *= float(np.sqrt(med_v / float(v)))

    bg_cand = np.nonzero(val_np & (cb_np == 0) & (p_sp < 0))[0]
    _select_bg_superpoints(p_sp, w_sp, role_sp, bg_cand, pb_np[:, 0], sp_vox_sizes, bg_ratio, pb_np[:, 0])

    w_C = torch.zeros((R, N + 1), dtype=zj_u.dtype, device=device)
    w_B = {c: torch.ones((bridges[c].numel(),), dtype=zj_u.dtype, device=device) for c in range(1, N + 1)}
    for c in range(1, N + 1):
        mr = valid_sp & (c_bar_hat == c) & (g_mat[:, c] > 0)
        if mr.any():
            w_C[mr, c] = P_bar[mr, c] * (g_mat[mr, c] / (1.0 + g_mat[mr, c]))
    out_dict = dict(c0_hat=c0_hat, c_bar_hat=c_bar_hat, q_R=q_R, P_bar=P_bar, tau_b=tau_b, bridges=bridges, eta=eta_dict, w_C=w_C, w_B=w_B)
    return p_sp, w_sp, role_sp, out_dict


@torch.no_grad()
def run_gfsvl_plus(
    z3_u: torch.Tensor,
    zvl_u: torch.Tensor,
    valid_sp: torch.Tensor,
    p3_fg: torch.Tensor,
    sb3_fg: list,
    p3_bg: torch.Tensor,
    pvl_fg: torch.Tensor,
    sbvl_fg: list,
    pvl_bg: torch.Tensor,
    T_b: torch.Tensor,
    T_n: torch.Tensor,
    offs: list,
    sp_vox_sizes: np.ndarray,
    alpha_txt: float = 0.6,
    tau_vis: float = 0.15,
    ps_th: float = 0.60,
    ai_th: float = 0.90,
    bg_ratio: float = 0.0,
) -> tuple:
    """Strictly fair GFS-VL+: uses identical 10 dual-space base prototypes to mask base regions,
    then runs official per-room GFS-VL (PS 0.6 multi-proto max + AI 0.9) on non-base regions."""
    device = z3_u.device
    R, N = z3_u.shape[0], p3_fg.shape[0]
    zj_u, score_20 = _build_dual_space_scorer(
        z3_u, zvl_u, valid_sp, p3_fg, sb3_fg, p3_bg, pvl_fg, sbvl_fg, pvl_bg, T_b, T_n, alpha_txt, tau_vis
    )
    s0_b20, s0_f = score_20(zj_u, zvl_u)
    q_R = F.softmax(torch.cat([torch.logsumexp(s0_b20, dim=1, keepdim=True), s0_f], dim=1), dim=1)
    is_base = q_R.argmax(dim=1) == 0

    vlm_nv = (zvl_u @ T_n.T).argmax(dim=1) + 1
    p_sp = np.full(R, -1, dtype=np.int8)
    for i in range(len(offs) - 1):
        st, ed = offs[i], offs[i + 1]
        if ed <= st:
            continue
        zv_r, vn_r = zvl_u[st:ed], vlm_nv[st:ed]
        nb_r = valid_sp[st:ed] & (~is_base[st:ed])
        if not nb_r.any():
            continue
        room_pred = torch.full((ed - st,), -1, dtype=torch.long, device=device)
        room_protos = pvl_fg.clone()
        for c in range(1, N + 1):
            mc = nb_r & (vn_r == c)
            if not mc.any():
                continue
            f_mean = F.normalize(zv_r[mc].mean(dim=0), dim=-1)
            if float((f_mean @ sbvl_fg[c - 1].T).max().item()) >= ps_th:
                room_pred[mc] = c
                room_protos[c - 1] = f_mean
        unc = nb_r & (room_pred < 0)
        if unc.any():
            mx_v, mx_i = (zv_r[unc] @ room_protos.T).max(dim=1)
            fill = mx_v >= ai_th
            if fill.any():
                room_pred[torch.nonzero(unc, as_tuple=False).squeeze(-1)[fill]] = mx_i[fill] + 1
        p_sp[st:ed] = room_pred.detach().cpu().numpy().astype(np.int8)

    w_sp = (p_sp > 0).astype(np.float32)
    role_sp = np.where(p_sp > 0, np.int8(1), np.int8(-1))
    val_np = valid_sp.detach().cpu().numpy()
    bg_cand = np.nonzero(val_np & is_base.detach().cpu().numpy() & (p_sp < 0))[0]
    _select_bg_superpoints(p_sp, w_sp, role_sp, bg_cand, q_R[:, 0].detach().cpu().numpy(), sp_vox_sizes, bg_ratio)
    return p_sp, w_sp, role_sp


@torch.no_grad()
def load_gfsvl_standard(
    vlm_pack: dict,
    fold: int,
    shot: int,
    u_scenes: list,
    base_ids: list,
    novel_ids: list,
    val_u: torch.Tensor,
    sp_vox_sizes: np.ndarray,
    device: torch.device,
    bg_ratio: float = 0.0,
) -> tuple:
    """Loads precomputed faithful per-room GFS-VL bank with optional VLM base-margin BG selection."""
    gfs_bank = vlm_pack["gfsvl_banks"][(fold, shot)]
    p_sp = np.concatenate([gfs_bank[sc] for sc in u_scenes], axis=0).astype(np.int8)
    w_sp = (p_sp > 0).astype(np.float32)
    role_sp = np.where(p_sp > 0, np.int8(1), np.int8(-1))
    if bg_ratio != 0.0:
        zvl = torch.cat([vlm_pack["sp_vlm"][sc].float() for sc in u_scenes], dim=0).to(device)
        margin = ((zvl @ vlm_pack["T20"][base_ids].to(device).T).max(dim=1).values
                  - (zvl @ vlm_pack["T20"][novel_ids].to(device).T).max(dim=1).values).detach().cpu().numpy()
        bg_cand = np.nonzero(val_u.detach().cpu().numpy() & (p_sp < 0) & (margin > 0.0))[0]
        _select_bg_superpoints(p_sp, w_sp, role_sp, bg_cand, margin, sp_vox_sizes, bg_ratio)
    return p_sp, w_sp, role_sp


@torch.no_grad()
def run_centered_ocsb_soft(
    z3_u: torch.Tensor,
    zvl_u: torch.Tensor,
    val_u: torch.Tensor,
    p3_fg: torch.Tensor,
    sb3: list,
    P3_bg: torch.Tensor,
    pvl_fg: torch.Tensor,
    sbvl: list,
    Pvl_bg: torch.Tensor,
    T_b: torch.Tensor,
    T_n: torch.Tensor,
    X3_neg: torch.Tensor,
    Xvl_neg: torch.Tensor,
    alpha_txt: float = 0.70,
    tau: float = 0.15,
    kappa: float = 1.0,
    neg_quantile: float = 0.999,
    top_k_neg: int = 32,
    top_k_bridge: int = 16,
    max_bridges: int = 1536,
    shot: int = 1,
    no_bridge: bool = False,
    X3_sup: torch.Tensor = None,
    Xvl_sup: torch.Tensor = None,
    y_sup: torch.Tensor = None,
    zvl_db: torch.Tensor = None,
    y_db: torch.Tensor = None,
    prob_affine: bool = True,
    sharpen_gamma: float = 1.5,
    sharpen_fg_only: bool = True,
    target_gap_3d: float = None,
    out_stats: dict = None,
) -> tuple:
    """Centered Probability-Space Counterfactual 3D-OCSB outputting (B+N)-class soft posteriors (zero MLP).

    When prob_affine=True (default):
      - Keeps raw decoupled multi-prototype s0 and exact -log(1 + q_B) axiom untouched;
      - Aligns centered bridge similarity to s0's mean/std (capped at 1/tau) to fix scale mismatch (2b);
      - Evaluates counterfactual selectivity in posterior probability space Delta_p_c over real
        per-superpoint negative controls N_c = S_bg U S_{c'!=c} (adaptive top-2%) to fix (2a);
      - Applies exact monotonic marginalized power sharpening (sharpen_gamma) preserving argmax 100%
        while removing flat T=1.0 background tail drag during soft distillation.
    """
    from ws_ss_fs3d.methods.ctb import compute_dual_init_scores

    device = z3_u.device
    R = z3_u.shape[0]
    B, N = P3_bg.shape[0], p3_fg.shape[0]
    val_eff = val_u & (zvl_u.float().norm(dim=-1) > 0.1)
    if not val_eff.any():
        val_eff = val_u
    z3_n = F.normalize(z3_u.float(), dim=-1)
    zvl_n = F.normalize(zvl_u.float(), dim=-1)
    T_bn = F.normalize(T_b.float(), dim=-1)
    T_nn = F.normalize(T_n.float(), dim=-1)
    P3_bgn = F.normalize(P3_bg.float(), dim=-1)
    Pvl_bgn = F.normalize(Pvl_bg.float(), dim=-1)
    p3_fgn = F.normalize(p3_fg.float(), dim=-1)
    pvl_fgn = F.normalize(pvl_fg.float(), dim=-1)
    sb3_n = [F.normalize(t.float(), dim=-1) for t in sb3]
    sbvl_n = [F.normalize(t.float(), dim=-1) for t in sbvl]

    s0, st_m, sc_stats = compute_dual_init_scores(
        z3_n, zvl_n, val_eff, p3_fgn, sb3_n, P3_bgn, pvl_fgn, sbvl_n, Pvl_bgn, T_bn, T_nn,
        alpha_txt=alpha_txt, tau=tau, target_gap_3d=target_gap_3d, return_stats=True,
    )
    if out_stats is not None:
        out_stats.update(sc_stats)
    if shot == 1:
        txt_self = (pvl_fgn * T_nn).sum(dim=-1)
        txt_bg = (Pvl_bgn @ T_nn.T).max(dim=0).values
        pred0 = s0[val_eff].argmax(dim=1)
        for c in range(N):
            if float((pred0 == (B + c)).float().mean().item()) < 0.015 and float(txt_self[c].item()) < float(txt_bg[c].item()):
                s0[:, B + c] = st_m[:, B + c]

    s_bar = s0.clone()
    if not no_bridge:
        mu_3 = z3_n[val_eff].mean(dim=0, keepdim=True)
        mu_v = zvl_n[val_eff].mean(dim=0, keepdim=True)
        z3_m = F.normalize(z3_n - mu_3, dim=-1)
        zvl_m = F.normalize(zvl_n - mu_v, dim=-1)

        q_j = F.softmax(s0, dim=1)
        q_m = torch.cat([q_j[:, :B].sum(dim=1, keepdim=True), q_j[:, B:]], dim=1)

        if prob_affine:
            s0_mean = float(s0[val_eff].mean().item())
            s0_std = float((s0[val_eff] - s0[val_eff].mean(dim=1, keepdim=True)).std().item())
            idx_r = torch.nonzero(val_eff, as_tuple=False).squeeze(-1)
            sub_a = idx_r[torch.linspace(0, idx_r.numel() - 1, steps=min(1024, idx_r.numel()), device=device).long()]
            raw_pair = 0.5 * (z3_m[sub_a] @ z3_m[sub_a].T + zvl_m[sub_a] @ zvl_m[sub_a].T)
            sim_mult = min(s0_std / max(1e-6, float(raw_pair.std().item())), 1.0 / tau)
            sim_shift = s0_mean - float(raw_pair.mean().item()) * sim_mult
            eff_kappa = 0.50
        else:
            sim_mult = 1.0 / tau
            sim_shift = 0.0
            eff_kappa = kappa

        def _prep_neg_pool(z3x, zvx):
            if z3x is None or z3x.shape[0] == 0:
                return None, None, None, None, None, None
            x3, xv = F.normalize(z3x.float(), dim=-1), F.normalize(zvx.float(), dim=-1)
            sx = compute_dual_init_scores(
                x3, xv, torch.ones(x3.shape[0], dtype=torch.bool, device=device),
                p3_fgn, sb3_n, P3_bgn, pvl_fgn, sbvl_n, Pvl_bgn, T_bn, T_nn,
                alpha_txt=alpha_txt, tau=tau,
                base_3d_shift=sc_stats["shift_3d"], sc_t_fixed=sc_stats["sc_t"],
            )
            qx = F.softmax(sx, dim=1)
            return (
                F.normalize(x3 - mu_3, dim=-1),
                F.normalize(xv - mu_v, dim=-1),
                sx,
                qx,
                torch.logsumexp(sx, dim=1),
                torch.cat([qx[:, :B].sum(dim=1, keepdim=True), qx[:, B:]], dim=1),
            )

        bg_3m, bg_vm, bg_s, bg_q, bg_lse, bg_qm = _prep_neg_pool(X3_neg, Xvl_neg)
        sf_3m, sf_vm, sf_s, sf_q, sf_lse, sf_qm = _prep_neg_pool(X3_sup, Xvl_sup) if (prob_affine and X3_sup is not None) else (None, None, None, None, None, None)

        tau_b = torch.zeros((N,), device=device)
        for c in range(N):
            ql = []
            if bg_qm is not None:
                ql.append(bg_qm[:, c + 1])
            if sf_qm is not None and y_sup is not None:
                mo = y_sup != (B + c)
                if mo.any():
                    ql.append(sf_qm[mo, c + 1])
            tau_b[c] = float(torch.quantile(torch.cat(ql, dim=0), neg_quantile).item()) if ql else 0.5
        best_fg = (q_m[:, 1:] / tau_b.clamp_min(1e-4).unsqueeze(0)).argmax(dim=1)
        lse_all_u = torch.logsumexp(s0, dim=1)

        for c in range(N):
            b_idx = torch.nonzero(val_eff & (best_fg == c) & (q_m[:, c + 1] >= tau_b[c]), as_tuple=False).squeeze(-1)
            if b_idx.numel() > max_bridges:
                ord_i = torch.argsort(q_m[b_idx, c + 1])
                b_idx = b_idx[ord_i][torch.linspace(0, b_idx.numel() - 1, steps=max_bridges, device=device).long()]
            Mb = b_idx.numel()
            if Mb == 0:
                continue
            z3_B, zv_B = z3_m[b_idx], zvl_m[b_idx]
            q_B = q_m[b_idx, c + 1].clamp_min(1e-6)
            log_qB, log_1pqB = torch.log(q_B), torch.log1p(q_B)

            d3_l, dv_l, s0d_l, p0d_l, lsed_l = [], [], [], [], []
            if bg_3m is not None:
                d3_l.append(bg_3m); dv_l.append(bg_vm)
                s0d_l.append(bg_s[:, B + c]); p0d_l.append(bg_q[:, B + c].clamp(1e-6, 1.0 - 1e-6)); lsed_l.append(bg_lse)
            if sf_3m is not None and y_sup is not None:
                mo = y_sup != (B + c)
                if mo.any():
                    d3_l.append(sf_3m[mo]); dv_l.append(sf_vm[mo])
                    s0d_l.append(sf_s[mo, B + c]); p0d_l.append(sf_q[mo, B + c].clamp(1e-6, 1.0 - 1e-6)); lsed_l.append(sf_lse[mo])

            if d3_l:
                z3_dm, zv_dm = torch.cat(d3_l, dim=0), torch.cat(dv_l, dim=0)
                s0_Dc, p0_Dc, lse_d = torch.cat(s0d_l, dim=0), torch.cat(p0d_l, dim=0), torch.cat(lsed_l, dim=0)
                lse_oth_D = lse_d + torch.log1p(-p0_Dc)
                k_eff = min(max(8, min(top_k_neg, int(0.02 * z3_dm.shape[0]))), z3_dm.shape[0])
                top_vals = None
                for dst in range(0, z3_dm.shape[0], 2048):
                    ded = min(dst + 2048, z3_dm.shape[0])
                    sim_BD = 0.5 * (z3_B @ z3_dm[dst:ded].T + zv_B @ zv_dm[dst:ded].T) * sim_mult + sim_shift
                    sB_D = torch.logaddexp(s0_Dc[dst:ded].unsqueeze(0), log_qB.unsqueeze(1) + sim_BD) - log_1pqB.unsqueeze(1)
                    if prob_affine:
                        err = F.relu(torch.sigmoid(sB_D - lse_oth_D[dst:ded].unsqueeze(0)) - p0_Dc[dst:ded].unsqueeze(0))
                    else:
                        err = F.relu(sB_D - s0_Dc[dst:ded].unsqueeze(0))
                    ct = torch.topk(err, k=min(k_eff, ded - dst), dim=1).values
                    top_vals = ct if top_vals is None else torch.topk(torch.cat([top_vals, ct], dim=1), k=k_eff, dim=1).values
                eta_B = top_vals.mean(dim=1)
            else:
                eta_B = torch.zeros((Mb,), device=device)

            p0_Uc = q_j[:, B + c].clamp(1e-6, 1.0 - 1e-6)
            lse_oth_U = lse_all_u + torch.log1p(-p0_Uc)
            sp_to_b = torch.full((R,), -1, dtype=torch.long, device=device)
            sp_to_b[b_idx] = torch.arange(Mb, device=device)
            for st in range(0, R, 4096):
                ed = min(st + 4096, R)
                s0_Cr = s0[st:ed, B + c]
                sim_BC = 0.5 * (z3_B @ z3_m[st:ed].T + zv_B @ zvl_m[st:ed].T) * sim_mult + sim_shift
                sB_C = torch.logaddexp(s0_Cr.unsqueeze(0), log_qB.unsqueeze(1) + sim_BC) - log_1pqB.unsqueeze(1)
                dBC_logit = sB_C - s0_Cr.unsqueeze(0)
                if prob_affine:
                    dBC_gate = torch.sigmoid(sB_C - lse_oth_U[st:ed].unsqueeze(0)) - p0_Uc[st:ed].unsqueeze(0)
                else:
                    dBC_gate = dBC_logit
                V_pos = F.relu(dBC_gate - eta_B.unsqueeze(1))
                b_loc = sp_to_b[st:ed]
                hs = b_loc >= 0
                if hs.any():
                    cols = torch.nonzero(hs, as_tuple=False).squeeze(-1)
                    V_pos[b_loc[cols], cols] = 0.0
                if Mb > top_k_bridge:
                    tk_v, tk_i = torch.topk(V_pos, k=top_k_bridge, dim=0)
                    tk_d = torch.gather(dBC_logit, 0, tk_i)
                    alp = tk_v / (eff_kappa + tk_v.sum(dim=0, keepdim=True))
                    s_bar[st:ed, B + c] = s0_Cr + (alp * tk_d).sum(dim=0)
                else:
                    alp = V_pos / (eff_kappa + V_pos.sum(dim=0, keepdim=True))
                    s_bar[st:ed, B + c] = s0_Cr + (alp * dBC_logit).sum(dim=0)

    P_cal = F.softmax(s_bar, dim=1)
    if sharpen_gamma > 1.0:
        q_bg = P_cal[:, :B].sum(dim=1, keepdim=True).clamp_min(1e-7)
        pm = torch.cat([q_bg, P_cal[:, B:]], dim=1).clamp_min(1e-7)
        pms = pm.pow(sharpen_gamma)
        pms = pms / pms.sum(dim=1, keepdim=True).clamp_min(1e-7)
        P_sharp = torch.cat([pms[:, :1] * (P_cal[:, :B] / q_bg), pms[:, 1:]], dim=1)
        if sharpen_fg_only:
            is_fg = (pm.argmax(dim=1) > 0).unsqueeze(1)
            P_joint = torch.where(is_fg, P_sharp, P_cal)
        else:
            P_joint = P_sharp
    else:
        P_joint = P_cal
    P11 = torch.cat([P_joint[:, :B].sum(dim=1, keepdim=True), P_joint[:, B:]], dim=1)
    conf, pred = P11.max(dim=1)
    val_np = val_eff.detach().cpu().numpy()
    p_sp = np.where(val_np, pred.cpu().numpy(), -1).astype(np.int8)
    w_sp = np.where(val_np, conf.cpu().numpy(), 0.0).astype(np.float32)
    role_sp = np.where(val_np & (p_sp > 0), 1, np.where(val_np & (p_sp == 0), 0, -1)).astype(np.int8)
    return P_joint.cpu().to(torch.float16).numpy(), p_sp, w_sp, role_sp
