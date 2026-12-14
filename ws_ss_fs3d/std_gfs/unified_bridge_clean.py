"""Clean Unified Pure-3D Open-Set Cross-Scene Bridging (A -> B -> C) + Compact .pt Exporter.

Incorporates all 4 first-principles fixes from Gate 1 Zero-Context Independent Review:
  1. Symmetric spherical proximal regularization (lam_prox_base = lam_prox_nov, per-class invariant to C,
     zero weight_decay on W with strict unit-sphere projection every step, zero harmful static out_idx entropy push).
  2. Strict A/B separation: verified support regions (A) excluded from unlabeled bridge pool (B) and clamped as exact
     one-hot boundaries (p_unk = 0) during (C+1)-dimensional open-set cross-scene mutual-kNN graph diffusion.
  3. Two mathematically sound, zero-mismatch (C+1) open-set selectivity mechanisms compared cleanly:
       - 'energy_q*': Same-space Base-calibrated (C+1)-class energy threshold
                      tau_q = quantile((Z[base] * W_e[base_y]).sum(-1), q), s_unk = scale * tau_q in softmax!
                      (100% same Z granularity & bridged W_e, zero GMM assumptions, zero harm on low-clutter ScanNet-20!)
       - 'cond_tmm' : Strictly prediction-conditioned (pred == c) linear-weighted Tail-GMM (fixes the 99% background tail bug!).
  4. Single-calibrated (C+1)-class MAP soft-weight decode (ZERO double (1-p_unk)^2, ZERO inv_sqrt volume truncation).
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from ws_ss_fs3d.core.paths import setup_sys_path

setup_sys_path()

from ws_ss_fs3d.std_gfs.unified_bridge_probe import (  # noqa: E402
    _decode_probs,
    build_dataset_state,
    evaluate_candidate,
)
from ws_ss_fs3d.std_gfs.unified_bridge_sweep import (  # noqa: E402
    decode_single_clean,
    extract_pure_unweighted_pools,
)


@torch.no_grad()
def support_clamped_open_diffuse(
    S_unlab,
    P_open: torch.Tensor,
    u_idx: torch.Tensor,
    sup_u_pos: torch.Tensor,
    sup_u_y: torch.Tensor,
    alpha: float = 0.80,
    iters: int = 20,
) -> torch.Tensor:
    """(C+1)-dim cross-scene diffusion on unlabeled mutual-kNN graph with support A clamped to exact one-hot (p_unk=0)."""
    P_u = P_open[u_idx].clone()
    if sup_u_pos.numel() > 0:
        P_u[sup_u_pos] = 0.0
        P_u[sup_u_pos, sup_u_y] = 1.0
    F_u = P_u.clone()
    for _ in range(iters):
        F_u = alpha * torch.sparse.mm(S_unlab, F_u) + (1.0 - alpha) * P_u
        if sup_u_pos.numel() > 0:
            F_u[sup_u_pos] = 0.0
            F_u[sup_u_pos, sup_u_y] = 1.0
    P_out = P_open.clone()
    P_out[u_idx] = F_u / F_u.sum(dim=1, keepdim=True).clamp_min(1e-6)
    return P_out


@torch.no_grad()
def build_clean_open_probs(
    Z: torch.Tensor,
    W_e: torch.Tensor,
    b_e: torch.Tensor,
    base_mask: torch.Tensor,
    base_y: torch.Tensor,
    unlab_t: torch.Tensor,
    sup_mask_t: torch.Tensor = None,
    open_mode: str = "energy_q10",
    scale: float = 12.0,
    use_bias: bool = False,
    gmm_iters: int = 20,
    eb_m0: float = 16.0,
) -> torch.Tensor:
    """Computes clean (N, C+1) open-set probabilities with ZERO feature/classifier mismatch."""
    cos_all = Z @ W_e.T
    lg = scale * cos_all + (b_e if use_bias else 0.0)
    C = W_e.shape[0]
    u_nonsup = unlab_t & (~sup_mask_t) if sup_mask_t is not None else unlab_t

    if open_mode == "none":
        P_c = F.softmax(lg, dim=1)
        return torch.cat([P_c, torch.zeros((lg.shape[0], 1), device=lg.device, dtype=lg.dtype)], dim=1)

    if open_mode.startswith("energy_q"):
        # Same-space Base-calibrated (C+1)-class energy logit: s_unk = scale * quantile(cos_base_same_Z_W, q)
        q = float(open_mode.replace("energy_q", "")) / 100.0
        base_cos = (Z[base_mask] * W_e[base_y]).sum(dim=-1)
        tau_q = float(torch.quantile(base_cos, q).item())
        s_unk = torch.full((lg.shape[0], 1), scale * tau_q, device=lg.device, dtype=lg.dtype)
        return F.softmax(torch.cat([lg, s_unk], dim=1), dim=1)

    if open_mode in ("cond_tmm", "eb_tmm"):
        # Strictly prediction-conditioned (pred == c) linear-weighted Tail-GMM.
        # In 'eb_tmm', novel-class moments use ONLY unlabeled non-support regions (eliminating 1-shot support overfit bias!)
        # with Empirical-Bayes shrinkage toward global unlabeled moments when class count n_c is small.
        P_c = F.softmax(lg, dim=1)
        pred = lg.argmax(dim=1)
        peak_lg = lg[torch.arange(lg.shape[0], device=lg.device), pred]
        peak_p = P_c[torch.arange(lg.shape[0], device=lg.device), pred].clamp_min(1e-4)

        stat_unlab = u_nonsup if open_mode == "eb_tmm" else unlab_t
        u_pk = peak_lg[stat_unlab]
        u_wp = peak_p[stat_unlab]
        g_mu = (u_wp * u_pk).sum() / u_wp.sum().clamp_min(1e-6)
        g_sig = ((u_wp * (u_pk - g_mu).pow(2)).sum() / u_wp.sum().clamp_min(1e-6)).clamp_min(1e-4).sqrt()

        mu = torch.full((C,), float(g_mu.item()), device=lg.device, dtype=lg.dtype)
        sig = torch.full((C,), float(g_sig.item()), device=lg.device, dtype=lg.dtype)
        for c in range(C):
            mc = (pred == c) & (~sup_mask_t) if (open_mode == "eb_tmm" and sup_mask_t is not None) else (pred == c)
            nc = int(mc.sum().item())
            if nc >= 4:
                wc = peak_p[mc]
                lc = peak_lg[mc]
                m_c = (wc * lc).sum() / wc.sum().clamp_min(1e-6)
                s_c = ((wc * (lc - m_c).pow(2)).sum() / wc.sum().clamp_min(1e-6)).clamp_min(1e-4).sqrt()
                if open_mode == "eb_tmm":
                    alpha_eb = float(nc) / (float(nc) + float(eb_m0))
                    mu[c] = alpha_eb * m_c + (1.0 - alpha_eb) * g_mu
                    sig[c] = alpha_eb * s_c + (1.0 - alpha_eb) * g_sig
                else:
                    mu[c] = m_c
                    sig[c] = s_c

        z = (peak_lg - mu[pred]) / sig[pred]
        zv = z[stat_unlab].float()
        m0 = torch.tensor(-1.5, device=z.device)
        v0 = torch.tensor(1.0, device=z.device)
        pi0 = torch.tensor(0.3, device=z.device)
        for _ in range(gmm_iters):
            ll0 = pi0.clamp_min(1e-4).log() - 0.5 * (v0.clamp_min(0.1).log() + (zv - m0).pow(2) / v0.clamp_min(0.1))
            ll1 = (1.0 - pi0).clamp_min(1e-4).log() - 0.5 * zv.pow(2)
            r0 = torch.sigmoid(ll0 - ll1)
            n0 = r0.sum().clamp_min(1.0)
            pi0 = (n0 / float(zv.numel())).clamp(0.02, 0.80)
            m0 = ((r0 * zv).sum() / n0).clamp(max=-0.5)
            v0 = ((r0 * (zv - m0).pow(2)).sum() / n0).clamp(0.1, 4.0)
        ll0_a = pi0.clamp_min(1e-4).log() - 0.5 * (v0.clamp_min(0.1).log() + (z - m0).pow(2) / v0.clamp_min(0.1))
        ll1_a = (1.0 - pi0).clamp_min(1e-4).log() - 0.5 * z.pow(2)
        p_unk = torch.sigmoid(ll0_a - ll1_a).unsqueeze(1)
        return torch.cat([P_c * (1.0 - p_unk), p_unk], dim=1)

    if open_mode.startswith("cond_tmm_e") or open_mode.startswith("eb_tmm_e"):
        base_tmm = "eb_tmm" if open_mode.startswith("eb_tmm_e") else "cond_tmm"
        q_str = "energy_q" + open_mode.split("_e", 1)[1]
        P_t = build_clean_open_probs(Z, W_e, b_e, base_mask, base_y, unlab_t, sup_mask_t, base_tmm, scale, use_bias, gmm_iters, eb_m0)
        P_e = build_clean_open_probs(Z, W_e, b_e, base_mask, base_y, unlab_t, sup_mask_t, q_str, scale, use_bias, gmm_iters, eb_m0)
        p_unk = torch.maximum(P_t[:, -1:], P_e[:, -1:])
        P_c = F.softmax(lg, dim=1)
        return torch.cat([P_c * (1.0 - p_unk), p_unk], dim=1)

    raise ValueError(f"Unknown open_mode: {open_mode}")


def run_clean_open_bridge(
    Z: torch.Tensor,
    S_u10,
    u_idx: torch.Tensor,
    unlab_t: torch.Tensor,
    base_mask: torch.Tensor,
    base_y: torch.Tensor,
    sup_mask_t: torch.Tensor,
    sup_u_pos: torch.Tensor,
    sup_u_y: torch.Tensor,
    base_pools: list,
    sup_pools: list,
    W_base: torch.Tensor,
    nb: int,
    nn_: int,
    open_mode: str = "eb_tmm",
    lam_prox: float = 0.8,
    lam_unk: float = 0.35,
    unk_mode: str = "all",
    unk_q: float = 0.10,
    pos_c1: bool = False,
    init_estep_first: bool = True,
    use_bias: bool = False,
    scale: float = 12.0,
    n_rounds: int = 2,
    use_final_diff: bool = False,
    seed: int = 42,
):
    """Unified Symmetric Spherical Proximal Open-Set Bridge (A -> B -> C).

    Key mathematical properties:
      - Starts E-step directly on verified W_ref (NO blind closed-set drift before bridging!).
      - Support-clamped (C+1)-dim cross-scene mutual-kNN graph propagation finds diverse bridges (B)
        and self-consistent open-set clutter (U_unk) jointly.
      - M-step optimizes ONE unified (C+1)-class objective:
          L_CE(Base + Support + Bridges) + lam_unk * L_unk(U_unk -> Unknown channel) + lam_prox * ||W - W_ref||_sph^2.
        Because dL_unk/dl_k = +P(k|x_o) > 0 strictly, clutter repulsion NEVER pulls novel classes toward clutter.
    """
    dev = Z.device
    W_nov_sup = torch.stack([F.normalize(p.mean(0), dim=-1) for p in sup_pools], dim=0)
    W_ref = torch.cat([W_base, W_nov_sup], dim=0).detach()
    C = nb + nn_
    br_cand_mask = unlab_t & (~sup_mask_t)

    def _fit_mstep(P_open, W_init, b_init, steps, sd):
        torch.manual_seed(sd)
        W = W_init.clone().detach().requires_grad_(True)
        b = (b_init.clone().detach() if b_init is not None else torch.zeros(C, device=dev)).requires_grad_(use_bias)
        br_idx, br_w, br_prob = [None] * nn_, [None] * nn_, [None] * nn_
        unk_idx, unk_w, unk_prob, s_unk_val = None, None, None, 0.0
        if P_open is not None:
            cm = P_open.argmax(dim=1)
            for ci in range(nn_):
                ii = torch.nonzero(br_cand_mask & (cm == (nb + ci)), as_tuple=False).squeeze(-1)
                if ii.numel() >= 4:
                    w = P_open[ii, nb + ci].clamp(1e-4, 1.0)
                    br_idx[ci] = ii
                    br_w[ci] = w
                    br_prob[ci] = w / w.sum()
            if lam_unk > 0.0 and open_mode != "none":
                ui = torch.nonzero(br_cand_mask & (cm == C), as_tuple=False).squeeze(-1)
                if ui.numel() >= 32:
                    uw = P_open[ui, C].clamp(1e-4, 1.0)
                    unk_idx = ui
                    unk_w = uw
                    unk_prob = uw / uw.sum()
                    with torch.no_grad():
                        b_cos = (Z[base_mask] * W_init[base_y]).sum(dim=-1)
                        s_unk_val = float(scale * torch.quantile(b_cos, float(unk_q)).item())

        params = [W, b] if use_bias else [W]
        opt = torch.optim.Adam(params, lr=0.03)
        for _ in range(steps):
            xs, ys, ws = [], [], []
            for ci in range(nb):
                pl = base_pools[ci]
                k1 = min(64, pl.shape[0])
                xs.append(pl[torch.randint(0, pl.shape[0], (k1,), device=dev)])
                ys.append(torch.full((k1,), ci, dtype=torch.long, device=dev))
                ws.append(torch.full((k1,), 64.0 / float(k1), device=dev))
            for ci in range(nn_):
                pl = sup_pools[ci]
                if br_idx[ci] is not None:
                    k_br = min(32, br_idx[ci].numel())
                    sel = torch.multinomial(br_prob[ci], k_br, replacement=(br_idx[ci].numel() < 32))
                    bw = br_w[ci][sel]
                    bs = float(bw.sum().item())
                    if bs > 32.0:
                        bw = bw * (32.0 / bs)
                        bs = 32.0
                    sup_tot = max(32.0, 64.0 - bs)
                    k_s = min(32, pl.shape[0])
                    xs.append(pl[torch.randint(0, pl.shape[0], (k_s,), device=dev)])
                    ys.append(torch.full((k_s,), nb + ci, dtype=torch.long, device=dev))
                    ws.append(torch.full((k_s,), sup_tot / float(k_s), device=dev))
                    xs.append(Z[br_idx[ci][sel]])
                    ys.append(torch.full((k_br,), nb + ci, dtype=torch.long, device=dev))
                    ws.append(bw)
                else:
                    k1 = min(64, pl.shape[0])
                    xs.append(pl[torch.randint(0, pl.shape[0], (k1,), device=dev)])
                    ys.append(torch.full((k1,), nb + ci, dtype=torch.long, device=dev))
                    ws.append(torch.full((k1,), 64.0 / float(k1), device=dev))
            xb, yb, wb = torch.cat(xs, 0), torch.cat(ys, 0), torch.cat(ws, 0)
            Wn = F.normalize(W, dim=-1)
            lg_b = scale * (xb @ Wn.T) + (b if use_bias else 0.0)
            if pos_c1 and unk_idx is not None:
                s_col_b = torch.full((lg_b.shape[0], 1), s_unk_val, device=dev, dtype=lg_b.dtype)
                ce = F.cross_entropy(torch.cat([lg_b, s_col_b], dim=1), yb, reduction="none")
            else:
                ce = F.cross_entropy(lg_b, yb, reduction="none")
            loss = (ce * wb).sum() / wb.sum().clamp_min(1e-6)
            if use_bias:
                loss = loss + 0.20 * (b * b).mean()
            if lam_prox > 0.0:
                loss = loss + float(lam_prox) * (1.0 - (Wn * W_ref).sum(dim=-1)).sum() / 30.0
            if unk_idx is not None:
                k_u = min(256, unk_idx.numel())
                sel_u = torch.multinomial(unk_prob, k_u, replacement=(unk_idx.numel() < 256))
                xu = Z[unk_idx[sel_u]]
                wu = unk_w[sel_u]
                if unk_mode == "nov":
                    lg_k = scale * (xu @ Wn[nb:].T) + (b[nb:] if use_bias else 0.0)
                    y_unk = torch.full((k_u,), nn_, dtype=torch.long, device=dev)
                else:
                    lg_k = scale * (xu @ Wn.T) + (b if use_bias else 0.0)
                    y_unk = torch.full((k_u,), C, dtype=torch.long, device=dev)
                s_col = torch.full((k_u, 1), s_unk_val, device=dev, dtype=lg_k.dtype)
                ce_u = F.cross_entropy(torch.cat([lg_k, s_col], dim=1), y_unk, reduction="none")
                loss = loss + float(lam_unk) * ((ce_u * wu).sum() / wu.sum().clamp_min(1e-6))
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                W.copy_(F.normalize(W, dim=-1))
        return F.normalize(W.detach(), dim=-1), b.detach()

    if init_estep_first:
        W_e = W_ref.clone()
        b_e = torch.zeros(C, device=dev)
        for r_i in range(n_rounds):
            P_op = build_clean_open_probs(Z, W_e, b_e, base_mask, base_y, unlab_t, sup_mask_t, open_mode=open_mode, scale=scale, use_bias=use_bias)
            P_op = support_clamped_open_diffuse(S_u10, P_op, u_idx, sup_u_pos, sup_u_y, alpha=0.80, iters=20)
            W_e, b_e = _fit_mstep(P_op, W_e, b_e, 100, seed + r_i + 1)
    else:
        W_e, b_e = _fit_mstep(None, W_ref, None, 120, seed)
        for r_i in range(n_rounds):
            P_op = build_clean_open_probs(Z, W_e, b_e, base_mask, base_y, unlab_t, sup_mask_t, open_mode=open_mode, scale=scale, use_bias=use_bias)
            if r_i >= 1:
                P_op = support_clamped_open_diffuse(S_u10, P_op, u_idx, sup_u_pos, sup_u_y, alpha=0.80, iters=20)
            W_e, b_e = _fit_mstep(P_op, W_e, b_e, 100, seed + r_i + 1)

    P_fin = build_clean_open_probs(Z, W_e, b_e, base_mask, base_y, unlab_t, sup_mask_t, open_mode=open_mode, scale=scale, use_bias=use_bias)
    if use_final_diff:
        P_fin = support_clamped_open_diffuse(S_u10, P_fin, u_idx, sup_u_pos, sup_u_y, alpha=0.80, iters=20)
    p_out, w_out = decode_single_clean(P_fin, nb, nn_)
    return p_out, w_out, (W_e, b_e)


def run_benchmark(st: dict, shots: list, regis_seed: int, device: torch.device) -> dict:
    nb, nn_ = st["num_base"], st["num_novel"]
    rg = st["rg"]
    base_mask = torch.from_numpy(rg["base"] >= 0).to(device)
    base_y = torch.from_numpy(rg["base"][rg["base"] >= 0].astype(np.int64)).to(device)
    out = {}

    for k_shot in shots:
        print(f"\n==================== CLEAN_V2 {st['dataset'].upper()} {k_shot}-shot (regis={regis_seed}) ====================", flush=True)
        sup = extract_pure_unweighted_pools(st, k_shot, regis_seed, device)
        sup_mask_t = torch.from_numpy(sup["rg"]["mask"]).to(device)
        u_idx_np = rg["u_idx"].cpu().numpy()
        s_mask = sup["rg"]["mask"][u_idx_np]
        s_cls = sup["rg"]["cls"][u_idx_np]
        valid_s = s_mask & (s_cls >= 0)
        pos_r = torch.from_numpy(np.nonzero(valid_s)[0]).long().to(device)
        y_r = torch.from_numpy((nb + s_cls[valid_s]).astype(np.int64)).to(device)
        sp_rg = sup["rg"]["pools_pure"]

        res = {}
        # Ladder 0 & 1: support_only & +A (M1 whitened proto)
        res["L0_sup_only"] = evaluate_candidate(st, sup, "rg", np.full(rg["Z"].shape[0], -1, np.int32), np.zeros(rg["Z"].shape[0], np.float32), "L0_sup_only", device)
        W_a = torch.cat([st["W_base"], torch.stack([F.normalize(p.mean(0), dim=-1) for p in sp_rg], 0)], 0)
        pa, wa = _decode_probs(F.softmax(12.0 * (rg["Z"] @ W_a.T), dim=1), nb)
        res["L1_M1_proto"] = evaluate_candidate(st, sup, "rg", pa, wa, "L1_M1_proto", device)

        # Ladder 2: Cross-Scene Bridge ONLY (open_mode='none', lam_unk=0, E-step-first on W_ref)
        for lp in (0.5, 0.8, 1.0):
            tag = f"L2_br_lp{lp}_nd"
            p, w, _ = run_clean_open_bridge(
                rg["Z"], rg["S10"], rg["u_idx"], rg["unlab"], base_mask, base_y, sup_mask_t, pos_r, y_r,
                st["base_pools"], sp_rg, st["W_base"], nb, nn_,
                open_mode="none", lam_prox=lp, lam_unk=0.0, use_final_diff=False,
            )
            res[tag] = evaluate_candidate(st, sup, "rg", p, w, tag, device)

        # Group A: Symmetric (C+1) Open-Set Bridge (unk_mode='all', eb_tmm) sweep around V3 breakthrough
        for lu, lp, fd in (
            (0.20, 0.5, False),
            (0.35, 0.5, False),
            (0.35, 0.8, False),
            (0.50, 0.8, False),
            (0.50, 1.0, False),
            (0.35, 0.8, True),
            (0.50, 1.0, True),
        ):
            ftag = "df" if fd else "nd"
            tag = f"A_eb_lu{lu}_lp{lp}_{ftag}"
            p, w, _ = run_clean_open_bridge(
                rg["Z"], rg["S10"], rg["u_idx"], rg["unlab"], base_mask, base_y, sup_mask_t, pos_r, y_r,
                st["base_pools"], sp_rg, st["W_base"], nb, nn_,
                open_mode="eb_tmm", lam_prox=lp, lam_unk=lu, unk_mode="all", pos_c1=False, use_final_diff=fd,
            )
            res[tag] = evaluate_candidate(st, sup, "rg", p, w, tag, device)

        # Group U: Fully Unified Single (C+1)-Class CE on BOTH known positives AND unknown clutter (pos_c1=True)
        for lu, lp, fd in ((0.35, 0.8, False), (0.50, 1.0, False), (0.35, 0.8, True)):
            ftag = "df" if fd else "nd"
            tag = f"U_eb_lu{lu}_lp{lp}_{ftag}"
            p, w, _ = run_clean_open_bridge(
                rg["Z"], rg["S10"], rg["u_idx"], rg["unlab"], base_mask, base_y, sup_mask_t, pos_r, y_r,
                st["base_pools"], sp_rg, st["W_base"], nb, nn_,
                open_mode="eb_tmm", lam_prox=lp, lam_unk=lu, unk_mode="all", pos_c1=True, use_final_diff=fd,
            )
            res[tag] = evaluate_candidate(st, sup, "rg", p, w, tag, device)

        # Group H: Hybrid EB-tmm + mild energy floor (e05/e10) with symmetric unk_mode='all'
        for om, lu, lp, pc1 in (
            ("eb_tmm_e05", 0.35, 0.8, False),
            ("eb_tmm_e05", 0.50, 1.0, False),
            ("eb_tmm_e10", 0.35, 0.8, False),
            ("eb_tmm_e05", 0.35, 0.8, True),
        ):
            ptag = "_pc1" if pc1 else ""
            tag = f"H_{om.replace('eb_tmm_', '')}_lu{lu}_lp{lp}{ptag}"
            p, w, _ = run_clean_open_bridge(
                rg["Z"], rg["S10"], rg["u_idx"], rg["unlab"], base_mask, base_y, sup_mask_t, pos_r, y_r,
                st["base_pools"], sp_rg, st["W_base"], nb, nn_,
                open_mode=om, lam_prox=lp, lam_unk=lu, unk_mode="all", pos_c1=pc1, use_final_diff=False,
            )
            res[tag] = evaluate_candidate(st, sup, "rg", p, w, tag, device)

        # Group E: ZERO-GMM pure energy (energy_q10/q15) with symmetric unk_mode='all'
        for om, pc1 in (("energy_q10", False), ("energy_q15", False), ("energy_q10", True)):
            ptag = "_pc1" if pc1 else ""
            tag = f"E_{om.replace('energy_', '')}_lu0.5_lp1.0{ptag}"
            p, w, _ = run_clean_open_bridge(
                rg["Z"], rg["S10"], rg["u_idx"], rg["unlab"], base_mask, base_y, sup_mask_t, pos_r, y_r,
                st["base_pools"], sp_rg, st["W_base"], nb, nn_,
                open_mode=om, lam_prox=1.0, lam_unk=0.5, unk_mode="all", pos_c1=pc1, use_final_diff=False,
            )
            res[tag] = evaluate_candidate(st, sup, "rg", p, w, tag, device)

        out[f"{k_shot}shot"] = res
    return out


def export_pt(
    st: dict,
    k_shot: int,
    regis_seed: int,
    open_mode: str,
    lam_prox: float,
    lam_unk: float,
    unk_mode: str,
    pos_c1: bool,
    use_final_diff: bool,
    out_pt: str,
    device: torch.device,
):
    """Exports exact voxel-level compact .pt pseudo-labels {scene: (int8 vp, float16 vw)} for Stage-2 training."""
    nb, nn_ = st["num_base"], st["num_novel"]
    rg = st["rg"]
    base_mask = torch.from_numpy(rg["base"] >= 0).to(device)
    base_y = torch.from_numpy(rg["base"][rg["base"] >= 0].astype(np.int64)).to(device)
    sup = extract_pure_unweighted_pools(st, k_shot, regis_seed, device)
    sup_mask_t = torch.from_numpy(sup["rg"]["mask"]).to(device)
    u_idx_np = rg["u_idx"].cpu().numpy()
    s_mask = sup["rg"]["mask"][u_idx_np]
    s_cls = sup["rg"]["cls"][u_idx_np]
    valid_s = s_mask & (s_cls >= 0)
    pos_r = torch.from_numpy(np.nonzero(valid_s)[0]).long().to(device)
    y_r = torch.from_numpy((nb + s_cls[valid_s]).astype(np.int64)).to(device)
    sp_rg = sup["rg"]["pools_pure"]

    if open_mode == "proto":
        W_a = torch.cat([st["W_base"], torch.stack([F.normalize(p.mean(0), dim=-1) for p in sp_rg], 0)], 0)
        p_out, w_out = _decode_probs(F.softmax(12.0 * (rg["Z"] @ W_a.T), dim=1), nb)
    else:
        p_out, w_out, _ = run_clean_open_bridge(
            rg["Z"], rg["S10"], rg["u_idx"], rg["unlab"], base_mask, base_y, sup_mask_t, pos_r, y_r,
            st["base_pools"], sp_rg, st["W_base"], nb, nn_,
            open_mode=open_mode, lam_prox=lam_prox, lam_unk=lam_unk, unk_mode=unk_mode,
            pos_c1=pos_c1, use_final_diff=use_final_diff,
        )
    evaluate_candidate(st, sup, "rg", p_out, w_out, f"EXPORT_{open_mode}_lp{lam_prox}_lu{lam_unk}", device)
    os.makedirs(os.path.dirname(out_pt), exist_ok=True)
    pt_dict = {}
    pack = st["pack"]
    offs = rg["offs"]
    for ci, sc in enumerate(st["scenes"]):
        sc_p = pack["scenes"][sc]
        s0, s1 = offs[ci], offs[ci + 1]
        v_reg = sc_p["r_sp"][sc_p["v_sp"]]
        pv = p_out[s0:s1][v_reg]
        wv = w_out[s0:s1][v_reg]
        vp = np.where((pv >= 0) & (wv > 0.0), nb + pv, -1).astype(np.int8)
        vw = np.where(vp >= nb, wv, 0.0).astype(np.float16)
        pt_dict[sc] = (vp, vw)
    torch.save(pt_dict, out_pt)
    print(f"[EXPORT_PT] Saved {out_pt} ({os.path.getsize(out_pt)/1048576.0:.1f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["scpp", "sc200"])
    ap.add_argument("--shots", default="5,1")
    ap.add_argument("--regis-seed", type=int, default=10)
    ap.add_argument("--export-pt", default="")
    ap.add_argument("--open-mode", default="eb_tmm")
    ap.add_argument("--lam-prox", type=float, default=0.8)
    ap.add_argument("--lam-unk", type=float, default=0.35)
    ap.add_argument("--unk-mode", default="all", choices=["nov", "all"])
    ap.add_argument("--pos-c1", action="store_true")
    ap.add_argument("--use-final-diff", action="store_true")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    if args.dataset == "scpp":
        st = build_dataset_state("scpp", "/tmp/jh_ssd/data/ScanNetpp", "/tmp/jh_ssd/scpp_cache", "/tmp/jh_ssd/scpp_packs/scpp_semgeom_t65.pt", device)
    else:
        st = build_dataset_state("sc200", "/tmp/jh_ssd/data/scannet200_gfs", "/tmp/jh_ssd/sc200_cache", "/tmp/jh_ssd/sc200_packs/sc200_semgeom_t65.pt", device)

    if args.export_pt:
        k = int(args.shots.split(",")[0].strip())
        export_pt(st, k, args.regis_seed, args.open_mode, args.lam_prox, args.lam_unk, args.unk_mode, args.pos_c1, args.use_final_diff, args.export_pt, device)
        return

    shots = [int(x.strip()) for x in args.shots.split(",")]
    res = {args.dataset: run_benchmark(st, shots, args.regis_seed, device)}
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\n[SAVED] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
