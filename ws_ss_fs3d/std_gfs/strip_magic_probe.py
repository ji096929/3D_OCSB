"""Three-layer progressive shell-peeling offline verification for unified_bridge_clean.py.

Strictly preserves the verified core mechanism (closed-set cosine discrimination + per-class Z-score
standardization + unknown suppression + cross-scene mutual-kNN graph propagation) while peeling off
redundant magic constants layer-by-layer on the exact same frozen Stage-1 features Z (level='rg'),
whitening A, mpos_sp_crop support pools, S10 graph, and _compute_full_diagnostics evaluator:

  Layer 1 (Peel 7 mini-batch constants: 64/32/32/256, >=4, >=32, seed):
    Replace stochastic mini-batch sampling in _update_prototypes with full-batch deterministic
    1:1 class-balanced loss (every Base & Novel class sums to exactly 1/K; unknown term averages
    deterministically over the full unknown pool). Compares hard-pool m0=0 / m0=8 (w^1 and w^2)
    and soft-pool to verify exact fidelity without soft-tail dilution.

  Layer 2 (Peel 7 constants: 20-step 2-GMM EM + 3 inits + 3 clamps):
    Replace 20-step 2-GMM on standardized Z-scores z_i = (peak_lg - mu_c) / sig_c with 1-line
    analytical left-tail rejection: Phi(-(z_i + c)) and sigmoid(-(z_i + c)), c in {-0.5, 0, +0.5, +1.0}.
    Also logs converged 2-GMM (pi0, m0, v0, z_cross) on BASE_eb_tmm for full mechanistic transparency.

  Layer 3 (Peel 2 constants: base_q10 quantile & eb_m0=16):
    3a) Replace quantile(base_cos, 0.10) with same-language Base mean-std boundary:
        s_unk = scale * (mu_base - k * sig_base) for k in {1.0, 1.28, 1.5}, plus s_unk = 0.0.
    3b) Sweep eb_m0 in {0, 4, 8, 16, 32} (0 = zero EB shrinkage, pure class moments).

  Combined Check:
    Evaluates the cleanest fully-stripped combos (Layer 1 + Layer 2 + Layer 3 together) across all 4 regimes.
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from ws_ss_fs3d.core.paths import setup_sys_path

setup_sys_path()

from ws_ss_fs3d.std_gfs.mpos_support import extract_exact_mpos_support_pools  # noqa: E402
from ws_ss_fs3d.std_gfs.unified_bg_refactor_probe import (  # noqa: E402
    _compute_full_diagnostics,
    run_baseline_eb_tmm,
)
from ws_ss_fs3d.std_gfs.unified_bridge_clean import support_clamped_open_diffuse  # noqa: E402
from ws_ss_fs3d.std_gfs.unified_bridge_probe import build_dataset_state  # noqa: E402
from ws_ss_fs3d.std_gfs.unified_bridge_sweep import extract_pure_unweighted_pools  # noqa: E402


@torch.no_grad()
def _compute_z_scores(
    Z: torch.Tensor,
    W_e: torch.Tensor,
    unlab_t: torch.Tensor,
    sup_mask_t: torch.Tensor,
    scale: float = 12.0,
    eb_m0: float = 16.0,
):
    """Computes closed-set softmax P_c and per-predicted-class standardized peak logit Z-scores."""
    lg = scale * (Z @ W_e.T)
    C = W_e.shape[0]
    P_c = F.softmax(lg, dim=1)
    pred = lg.argmax(dim=1)
    arange_n = torch.arange(lg.shape[0], device=lg.device)
    peak_lg = lg[arange_n, pred]
    peak_p = P_c[arange_n, pred].clamp_min(1e-4)

    stat_unlab = unlab_t & (~sup_mask_t)
    u_pk = peak_lg[stat_unlab]
    u_wp = peak_p[stat_unlab]
    g_mu = (u_wp * u_pk).sum() / u_wp.sum().clamp_min(1e-6)
    g_sig = ((u_wp * (u_pk - g_mu).pow(2)).sum() / u_wp.sum().clamp_min(1e-6)).clamp_min(1e-4).sqrt()

    mu = torch.full((C,), float(g_mu.item()), device=lg.device, dtype=lg.dtype)
    sig = torch.full((C,), float(g_sig.item()), device=lg.device, dtype=lg.dtype)
    min_n = 2 if eb_m0 <= 0.0 else 4
    for c in range(C):
        mc = (pred == c) & (~sup_mask_t)
        nc = int(mc.sum().item())
        if nc >= min_n:
            wc = peak_p[mc]
            lc = peak_lg[mc]
            m_c = (wc * lc).sum() / wc.sum().clamp_min(1e-6)
            s_c = ((wc * (lc - m_c).pow(2)).sum() / wc.sum().clamp_min(1e-6)).clamp_min(1e-4).sqrt()
            if eb_m0 > 0.0:
                alpha_eb = float(nc) / (float(nc) + float(eb_m0))
                mu[c] = alpha_eb * m_c + (1.0 - alpha_eb) * g_mu
                sig[c] = alpha_eb * s_c + (1.0 - alpha_eb) * g_sig
            else:
                mu[c] = m_c
                sig[c] = s_c

    z = (peak_lg - mu[pred]) / sig[pred]
    return P_c, z, stat_unlab


@torch.no_grad()
def build_peeled_open_probs(
    Z: torch.Tensor,
    W_e: torch.Tensor,
    unlab_t: torch.Tensor,
    sup_mask_t: torch.Tensor,
    reject_mode: str = "eb_tmm",
    shift_c: float = 0.0,
    eb_m0: float = 16.0,
    scale: float = 12.0,
    gmm_iters: int = 20,
    diag_out: dict = None,
) -> torch.Tensor:
    """Computes (N, C+1) open-set probabilities with either 2-GMM or 1-line analytical left-tail rejection."""
    P_c, z, stat_unlab = _compute_z_scores(Z, W_e, unlab_t, sup_mask_t, scale=scale, eb_m0=eb_m0)

    if reject_mode == "eb_tmm":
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
        if diag_out is not None:
            # Find numerical z where ll0 == ll1 on [-4, 2]
            grid = torch.linspace(-4.0, 2.0, 601, device=z.device)
            g0 = pi0.clamp_min(1e-4).log() - 0.5 * (v0.clamp_min(0.1).log() + (grid - m0).pow(2) / v0.clamp_min(0.1))
            g1 = (1.0 - pi0).clamp_min(1e-4).log() - 0.5 * grid.pow(2)
            diff = (g0 - g1).abs()
            z_cross = float(grid[torch.argmin(diff)].item())
            diag_out.update(
                gmm_pi0=round(float(pi0.item()), 4),
                gmm_m0=round(float(m0.item()), 4),
                gmm_v0=round(float(v0.item()), 4),
                gmm_z_cross=round(z_cross, 3),
            )
    elif reject_mode == "phi":
        # 1-line standard normal left-tail: Phi(-(z + c)) = 0.5 * erfc((z + c) / sqrt(2))
        p_unk = (0.5 * torch.erfc((z + float(shift_c)) / math.sqrt(2.0))).unsqueeze(1)
    elif reject_mode == "sigmoid":
        # 1-line logistic left-tail: sigma(-(z + c))
        p_unk = torch.sigmoid(-(z + float(shift_c))).unsqueeze(1)
    else:
        raise ValueError(f"Unknown reject_mode: {reject_mode}")

    return torch.cat([P_c * (1.0 - p_unk), p_unk], dim=1)


def _compute_s_unk_val(
    Z: torch.Tensor,
    W_cur: torch.Tensor,
    base_mask: torch.Tensor,
    base_y: torch.Tensor,
    scale: float,
    unk_thresh_mode: str,
    diag_out: dict = None,
) -> float:
    with torch.no_grad():
        b_cos = (Z[base_mask] * W_cur[base_y]).sum(dim=-1)
        mu_b = float(b_cos.mean().item())
        sig_b = float(b_cos.std(unbiased=False).item())
        q10_b = float(torch.quantile(b_cos, 0.10).item())
        if unk_thresh_mode == "q10":
            c_unk = q10_b
        elif unk_thresh_mode.startswith("std_"):
            k = float(unk_thresh_mode.replace("std_", ""))
            c_unk = mu_b - k * sig_b
        elif unk_thresh_mode == "zero":
            c_unk = 0.0
        else:
            raise ValueError(f"Unknown unk_thresh_mode: {unk_thresh_mode}")
        if diag_out is not None:
            diag_out.update(
                base_cos_mu=round(mu_b, 4),
                base_cos_sig=round(sig_b, 4),
                base_cos_q10=round(q10_b, 4),
                s_unk_cos=round(c_unk, 4),
            )
        return float(scale * c_unk)


def _pack_labeled_tensors(base_pools: list, sup_pools: list, device: torch.device):
    nb, nn_ = len(base_pools), len(sup_pools)
    K = nb + nn_
    xs, ys = [], []
    counts = torch.zeros(K, dtype=torch.float32, device=device)
    for b, pl in enumerate(base_pools):
        n_b = int(pl.shape[0])
        xs.append(pl.float().to(device))
        ys.append(torch.full((n_b,), b, dtype=torch.long, device=device))
        counts[b] = float(max(n_b, 1))
    for c, pl in enumerate(sup_pools):
        n_c = int(pl.shape[0])
        xs.append(pl.float().to(device))
        ys.append(torch.full((n_c,), nb + c, dtype=torch.long, device=device))
        counts[nb + c] = float(max(n_c, 1))
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0), counts


def run_peeled_bridge(
    Z: torch.Tensor,
    S10,
    u_idx: torch.Tensor,
    unlab_t: torch.Tensor,
    base_mask: torch.Tensor,
    base_y: torch.Tensor,
    sup_mask_t: torch.Tensor,
    sup_u_pos: torch.Tensor,
    sup_u_y: torch.Tensor,
    Z_lab: torch.Tensor,
    y_lab: torch.Tensor,
    cls_counts: torch.Tensor,
    W_ref: torch.Tensor,
    nb: int,
    nn_: int,
    *,
    reject_mode: str = "eb_tmm",
    shift_c: float = 0.0,
    eb_m0: float = 16.0,
    unk_thresh_mode: str = "q10",
    pool_mode: str = "hard",
    br_m0: float = 8.0,
    weight_pow: float = 1.0,
    lam_prox: float = 1.2,
    lam_unk: float = 0.35,
    scale: float = 12.0,
    n_rounds: int = 2,
    update_steps: int = 100,
):
    """Full-batch deterministic 1:1 class-balanced prototype update + peeled open-set rejection."""
    dev = Z.device
    K = nb + nn_
    u_cand = unlab_t & (~sup_mask_t)
    Z_u = Z[u_cand]
    lab_arange = torch.arange(Z_lab.shape[0], device=dev)

    W_cur = W_ref.detach().clone()
    P_r0 = None
    diag = {}

    for r_i in range(n_rounds):
        P_op = build_peeled_open_probs(
            Z, W_cur, unlab_t, sup_mask_t,
            reject_mode=reject_mode, shift_c=shift_c, eb_m0=eb_m0, scale=scale,
            diag_out=(diag if r_i == 0 else None),
        )
        if r_i == 0:
            P_r0 = P_op.clone()
        Q = support_clamped_open_diffuse(S10, P_op, u_idx, sup_u_pos, sup_u_y, alpha=0.80, iters=20)

        with torch.no_grad():
            s_unk_val = _compute_s_unk_val(
                Z, W_cur, base_mask, base_y, scale, unk_thresh_mode,
                diag_out=(diag if r_i == 0 else None),
            )
            Q_u = Q[u_cand]  # (N_u, K+1)
            cm_u = Q_u.argmax(dim=1)

            # Build per-class bridge weights and exact 1/K conservation with support
            rho_k = torch.zeros(K, dtype=torch.float32, device=dev)
            br_xs, br_ys, br_ws = [], [], []
            if pool_mode == "hard":
                for ci in range(nn_):
                    mc = cm_u == (nb + ci)
                    if mc.any():
                        w = Q_u[mc, nb + ci].clamp(1e-4, 1.0).pow(float(weight_pow))
                        S_c = float(w.sum().item())
                        rho_c = 0.5 if br_m0 <= 0.0 else (0.5 * S_c / (S_c + float(br_m0)))
                        rho_k[nb + ci] = rho_c
                        br_xs.append(Z_u[mc])
                        br_ys.append(torch.full((int(mc.sum().item()),), nb + ci, dtype=torch.long, device=dev))
                        br_ws.append((rho_c / float(K)) * (w / max(S_c, 1e-6)))
                u_unk_mask = cm_u == K
                if u_unk_mask.any():
                    Z_unk = Z_u[u_unk_mask]
                    w_unk = Q_u[u_unk_mask, K].clamp(1e-4, 1.0).pow(float(weight_pow))
                    w_unk = w_unk / w_unk.sum().clamp_min(1e-6)
                else:
                    Z_unk, w_unk = None, None
            elif pool_mode == "soft":
                # Soft full-unlabeled bridge & unknown weights (no hard argmax partition)
                q_nov = Q_u[:, nb:K].clamp_min(0.0).pow(float(weight_pow))
                S_nov = q_nov.sum(dim=0)
                rho_nov = 0.5 * S_nov / (S_nov + max(float(br_m0), 1e-6))
                rho_k[nb:K] = rho_nov
                soft_nov_scale = rho_nov / (float(K) * S_nov.clamp_min(1e-6))
                w_unk = Q_u[:, K].clamp_min(0.0).pow(float(weight_pow))
                if float(w_unk.sum().item()) > 1e-6:
                    Z_unk = Z_u
                    w_unk = w_unk / w_unk.sum().clamp_min(1e-6)
                else:
                    Z_unk, w_unk = None, None
            else:
                raise ValueError(f"Unknown pool_mode: {pool_mode}")

            # Exact 1:1 class-balanced weights for Base (rho_b = 0 -> weight 1/K) and Support (weight (1 - rho_c)/K)
            w_lab = (1.0 - rho_k[y_lab]) / (float(K) * cls_counts[y_lab])
            if pool_mode == "hard" and len(br_xs) > 0:
                Z_br = torch.cat(br_xs, dim=0)
                y_br = torch.cat(br_ys, dim=0)
                w_br = torch.cat(br_ws, dim=0)
            else:
                Z_br, y_br, w_br = None, None, None

        # Full-batch deterministic Adam update (zero stochastic mini-batch sampling, zero random seed!)
        W = W_cur.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([W], lr=0.03)
        for _ in range(update_steps):
            Wn = F.normalize(W, dim=-1)
            lg_lab = scale * (Z_lab @ Wn.T)
            loss = (F.cross_entropy(lg_lab, y_lab, reduction="none") * w_lab).sum()

            if pool_mode == "hard":
                if Z_br is not None:
                    lg_br = scale * (Z_br @ Wn.T)
                    loss = loss + (F.cross_entropy(lg_br, y_br, reduction="none") * w_br).sum()
            else:
                log_p_u = F.log_softmax(scale * (Z_u @ Wn.T), dim=1)
                loss = loss + (((-log_p_u[:, nb:K]) * q_nov).sum(dim=0) * soft_nov_scale).sum()

            if lam_prox > 0.0:
                loss = loss + float(lam_prox) * (1.0 - (Wn * W_ref).sum(dim=-1)).mean()

            if lam_unk > 0.0 and Z_unk is not None:
                lg_u = scale * (Z_unk @ Wn.T)
                # Stable exact (K+1)-way CE targeting column K with constant logit s_unk_val:
                # -log p(K|x) = logaddexp(logsumexp(lg_u), s_unk_val) - s_unk_val = softplus(logsumexp(lg_u) - s_unk_val)
                lse_u = torch.logsumexp(lg_u, dim=1)
                ce_u = F.softplus(lse_u - s_unk_val)
                loss = loss + float(lam_unk) * (ce_u * w_unk).sum()

            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                W.copy_(F.normalize(W, dim=-1))

        W_cur = F.normalize(W.detach(), dim=-1)

    P_fin = build_peeled_open_probs(
        Z, W_cur, unlab_t, sup_mask_t,
        reject_mode=reject_mode, shift_c=shift_c, eb_m0=eb_m0, scale=scale,
        diag_out=diag,
    )
    return P_r0, P_fin, diag


def run_for_shot(
    st: dict, ckpt_path: str, k_shot: int, regis_seed: int, device: torch.device, w2_final: bool = False
) -> dict:
    t0 = time.time()
    nb, nn_ = st["num_base"], st["num_novel"]
    lv = st["rg"]
    Z, S10, u_idx, unlab_t = lv["Z"], lv["S10"], lv["u_idx"], lv["unlab"]
    base_mask = torch.from_numpy(lv["base"] >= 0).to(device)
    base_y = torch.from_numpy(lv["base"][lv["base"] >= 0].astype(np.int64)).to(device)

    print(f"\n==================== STRIP_MAGIC {st['dataset'].upper()} {k_shot}-shot (regis={regis_seed}) ====================", flush=True)
    sup = extract_pure_unweighted_pools(st, k_shot, regis_seed, device)
    mpos = extract_exact_mpos_support_pools(st, ckpt_path, k_shot, regis_seed, device)
    sup_pools = mpos["sp_crop_pools"]

    sup_mask_t = torch.from_numpy(sup["rg"]["mask"]).to(device)
    u_idx_np = u_idx.cpu().numpy()
    s_mask = sup["rg"]["mask"][u_idx_np]
    s_cls = sup["rg"]["cls"][u_idx_np]
    valid_s = s_mask & (s_cls >= 0)
    sup_u_pos = torch.from_numpy(np.nonzero(valid_s)[0]).long().to(device)
    sup_u_y = torch.from_numpy((nb + s_cls[valid_s]).astype(np.int64)).to(device)

    W_nov_sup = torch.stack([F.normalize(p.mean(0), dim=-1) for p in sup_pools], dim=0)
    W_ref = torch.cat([st["W_base"], W_nov_sup], dim=0).detach()
    Z_lab, y_lab, cls_counts = _pack_labeled_tensors(st["base_pools"], sup_pools, device)

    results = {}

    def _run_cfg(tag: str, **kw):
        P_r0, P_fin, diag = run_peeled_bridge(
            Z, S10, u_idx, unlab_t, base_mask, base_y, sup_mask_t, sup_u_pos, sup_u_y,
            Z_lab, y_lab, cls_counts, W_ref, nb, nn_, **kw,
        )
        results[tag] = _compute_full_diagnostics(st, sup, P_r0, P_fin, tag, device, extra=diag)

    # 0) Exact current baseline (stochastic mini-batch + 20-step 2-GMM + base_q10 + eb_m0=16)
    P_r0_base, P_fin_base = run_baseline_eb_tmm(
        st, sup, sup_pools, S10, u_idx, sup_u_pos, sup_u_y, device, lam_prox=1.2, lam_unk=0.35,
    )
    # Also record exact R0 GMM params & base cosine stats on W_ref
    ref_diag = {}
    _ = build_peeled_open_probs(Z, W_ref, unlab_t, sup_mask_t, reject_mode="eb_tmm", eb_m0=16.0, diag_out=ref_diag)
    _ = _compute_s_unk_val(Z, W_ref, base_mask, base_y, 12.0, "q10", diag_out=ref_diag)
    print(f"  [REF_DIAG] {ref_diag}", flush=True)
    results["BASE_eb_tmm"] = _compute_full_diagnostics(st, sup, P_r0_base, P_fin_base, "BASE_eb_tmm", device, extra=ref_diag)

    if w2_final:
        for tag_c, kw_c in (
            ("W2_Phi_c0.5_std1.0_br0", dict(br_m0=0.0, reject_mode="phi", shift_c=0.5, unk_thresh_mode="std_1.0", eb_m0=0.0)),
            ("W2_Phi_c0.5_std1.0_br8", dict(br_m0=8.0, reject_mode="phi", shift_c=0.5, unk_thresh_mode="std_1.0", eb_m0=0.0)),
            ("W2_Phi_c0.5_std1.28_br0", dict(br_m0=0.0, reject_mode="phi", shift_c=0.5, unk_thresh_mode="std_1.28", eb_m0=0.0)),
            ("W2_Phi_c0.5_std1.28_br8", dict(br_m0=8.0, reject_mode="phi", shift_c=0.5, unk_thresh_mode="std_1.28", eb_m0=0.0)),
            ("W2_Sig_c1.0_std1.0_br8", dict(br_m0=8.0, reject_mode="sigmoid", shift_c=1.0, unk_thresh_mode="std_1.0", eb_m0=0.0)),
            ("W2_Sig_c1.0_std1.28_br8", dict(br_m0=8.0, reject_mode="sigmoid", shift_c=1.0, unk_thresh_mode="std_1.28", eb_m0=0.0)),
            ("W2_Phi_c0.0_std1.0_br8", dict(br_m0=8.0, reject_mode="phi", shift_c=0.0, unk_thresh_mode="std_1.0", eb_m0=0.0)),
        ):
            _run_cfg(tag_c, pool_mode="hard", weight_pow=2.0, **kw_c)
        print(f"[SHOT_DONE_W2 {st['dataset'].upper()} {k_shot}s] {len(results)} configs in {time.time()-t0:.1f}s", flush=True)
        return results

    # 1) Layer 1: Full-batch deterministic 1:1 class-balanced loss (peel 7 mini-batch magic numbers)
    _run_cfg("L1_det_hard_w1_m0", pool_mode="hard", br_m0=0.0, weight_pow=1.0)
    _run_cfg("L1_det_hard_w1_m8", pool_mode="hard", br_m0=8.0, weight_pow=1.0)
    _run_cfg("L1_det_hard_w2_m8", pool_mode="hard", br_m0=8.0, weight_pow=2.0)
    _run_cfg("L1_det_soft_w1_m8", pool_mode="soft", br_m0=8.0, weight_pow=1.0)

    # 2) Layer 2 (on top of L1_det_hard_w1_m8): 1-line analytical left-tail rejection (peel 20-step 2-GMM + 6 clamps)
    for rmode, pfx in (("phi", "L2_Phi"), ("sigmoid", "L2_Sig")):
        for sc in (-0.5, 0.0, 0.5, 1.0):
            _run_cfg(f"{pfx}_c{sc:+.1f}", pool_mode="hard", br_m0=8.0, weight_pow=1.0, reject_mode=rmode, shift_c=sc)

    # 3a) Layer 3a (on top of L1_det_hard_w1_m8): replace base_q10 with mu_base - k*sig_base or 0
    for mode_u, tag_u in (
        ("std_1.0", "L3a_mu_m1.0s"),
        ("std_1.28", "L3a_mu_m1.28s"),
        ("std_1.5", "L3a_mu_m1.5s"),
        ("zero", "L3a_sunk0"),
    ):
        _run_cfg(tag_u, pool_mode="hard", br_m0=8.0, weight_pow=1.0, unk_thresh_mode=mode_u)

    # 3b) Layer 3b (on top of L1_det_hard_w1_m8): eb_m0 sensitivity (including 0 = no shrinkage)
    for m0_eb in (0.0, 4.0, 8.0, 32.0):
        _run_cfg(f"L3b_ebm0_{int(m0_eb)}", pool_mode="hard", br_m0=8.0, weight_pow=1.0, eb_m0=m0_eb)

    # 4) Combined All-3-Layers-Peeled candidates (zero mini-batch, zero 2-GMM, zero q10, minimal/zero eb_m0)
    for tag_c, kw_c in (
        ("ALL_Phi_c0.0_std1.0_m0", dict(br_m0=0.0, reject_mode="phi", shift_c=0.0, unk_thresh_mode="std_1.0", eb_m0=0.0)),
        ("ALL_Phi_c0.0_std1.0_eb8", dict(br_m0=8.0, reject_mode="phi", shift_c=0.0, unk_thresh_mode="std_1.0", eb_m0=8.0)),
        ("ALL_Phi_c+0.5_std1.0_eb8", dict(br_m0=8.0, reject_mode="phi", shift_c=0.5, unk_thresh_mode="std_1.0", eb_m0=8.0)),
        ("ALL_Phi_c+0.5_std1.28_eb8", dict(br_m0=8.0, reject_mode="phi", shift_c=0.5, unk_thresh_mode="std_1.28", eb_m0=8.0)),
        ("ALL_Sig_c0.0_std1.0_eb8", dict(br_m0=8.0, reject_mode="sigmoid", shift_c=0.0, unk_thresh_mode="std_1.0", eb_m0=8.0)),
        ("ALL_Sig_c+0.5_std1.0_eb8", dict(br_m0=8.0, reject_mode="sigmoid", shift_c=0.5, unk_thresh_mode="std_1.0", eb_m0=8.0)),
        ("ALL_L1L3_tmm_std1.0_m0", dict(br_m0=0.0, reject_mode="eb_tmm", shift_c=0.0, unk_thresh_mode="std_1.0", eb_m0=0.0)),
        ("ALL_L1L3_tmm_std1.28_eb8", dict(br_m0=8.0, reject_mode="eb_tmm", shift_c=0.0, unk_thresh_mode="std_1.28", eb_m0=8.0)),
    ):
        _run_cfg(tag_c, pool_mode="hard", weight_pow=1.0, **kw_c)

    print(f"[SHOT_DONE {st['dataset'].upper()} {k_shot}s] {len(results)} configs in {time.time()-t0:.1f}s", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["scpp", "sc200"])
    ap.add_argument("--shots", default="5,1")
    ap.add_argument("--regis-seed", type=int, default=10)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--w2-final", action="store_true")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    if args.dataset == "scpp":
        dr, cd, pp, ck = (
            "/data/jinhan/data/ScanNetpp",
            "/data/jinhan/exp/20261213_gfs_std_scpp/cache",
            "/data/jinhan/exp/20261213_gfs_std_scpp/packs/scpp_semgeom_t65.pt",
            "/data/jinhan/weights/scannetpp_ptv3_bk/model_best.pth",
        )
    else:
        dr, cd, pp, ck = (
            "/data/jinhan/data/scannet200_gfs",
            "/data/jinhan/sc200_cache",
            "/data/jinhan/sc200_packs/sc200_semgeom_t65.pt",
            "/data/jinhan/weights/scannet200_ptv3_bk/model_best.pth",
        )

    st = build_dataset_state(args.dataset, dr, cd, pp, device)
    all_out = dict(dataset=args.dataset, regis_seed=args.regis_seed, shots={})
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    for k_shot in [int(x.strip()) for x in args.shots.split(",")]:
        all_out["shots"][f"{k_shot}s"] = run_for_shot(st, ck, k_shot, args.regis_seed, device, w2_final=args.w2_final)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(all_out, f, indent=2)
    print(f"\n[ALL_DONE] Saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
