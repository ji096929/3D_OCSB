"""Clean Unified Cross-Scene Bridging (A -> B -> C) Zero-Training Sweep on Calibrated 80/20 Proxy.

Fixes all identified bugs from Round 1:
  1. Keeps clean unweighted support pooling (fixes whiteboard 161M wall-clutter blowup) while strictly
     excluding contaminated 1-pt fallback merged clutter regions on tiny objects.
  2. Restores (C+1) low-confidence rejection inside BOTH the propagation bridge selector AND final decode
     (preventing 60-80% clutter from flooding the bridge pool B).
  3. Eliminates double (1 - p_unk)^2 squaring, inv_sqrt volume truncation, and weight_decay angular amplification.
  4. Tests unbiased linear-weighted Tail-GMM (w=P instead of P^2) AND zero-GMM Base-calibrated cosine open-set gating
     (tau = Base whitened cosine quantile q10/q15/q20, naturally zero-harm on low-clutter ScanNet-20!).
  5. Compares BOTH raw whitened superpoints (NO M1) and M1 merged regions across SCPP (5s/1s) & SC200 (5s/1s).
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

from ws_ss_fs3d.obj_gfs.unified_osg_em import build_tail_gmm_open_set_probs  # noqa: E402
from ws_ss_fs3d.std_gfs.unified_bridge_probe import (  # noqa: E402
    _decode_probs,
    _support_clamped_diffuse,
    build_dataset_state,
    evaluate_candidate,
    extract_supports,
)
from ws_ss_fs3d.std_gfs.unified_prox_oab import run_unified_osem  # noqa: E402


@torch.no_grad()
def build_unbiased_open_probs(
    lg: torch.Tensor,
    unlab_t: torch.Tensor,
    mode: str = "tmm_p1",
    Z: torch.Tensor = None,
    W_proto: torch.Tensor = None,
    base_q: dict = None,
    gmm_iters: int = 20,
) -> torch.Tensor:
    """Computes (N, C+1) open-set probabilities without the biased P^2 shift or over-aggressive cutoffs.

    Modes:
      - 'tmm_p2'   : original P^2-weighted Tail-GMM (for direct ablation reference)
      - 'tmm_p1'   : unbiased linear P-weighted Tail-GMM (computed strictly on unlabeled+known class moments,
                     avoids P^2 peak right-shift that crushed whiteboard/windowsill/shelf!)
      - 'base_q10' / 'base_q15' / 'base_q20':
                     ZERO Tail-GMM! Calibrates unknown logit/probability strictly from clean whitened Base
                     within-class cosine quantile tau_q. Naturally degrades to p_unk -> 0 on low-clutter datasets!
    """
    P_c = F.softmax(lg, dim=1)
    if mode == "tmm_p2":
        return build_tail_gmm_open_set_probs(lg, unlab_t, gmm_iters=gmm_iters)

    if mode == "tmm_p1":
        # Linear probability weighting P (not P^2) + unlabeled-only class moments so dense Base classes don't skew sigma
        w1 = P_c
        wsum = w1.sum(dim=0).clamp_min(1e-6)
        pred = lg.argmax(dim=1)
        mu = (w1 * lg).sum(dim=0) / wsum
        sig = ((w1 * (lg - mu.unsqueeze(0)).pow(2)).sum(dim=0) / wsum).clamp_min(1e-4).sqrt()
        peak_lg = lg[torch.arange(lg.shape[0], device=lg.device), pred]
        z = (peak_lg - mu[pred]) / sig[pred]
        zv = z[unlab_t].float()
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

    # Base-calibrated cosine open-set channel: s_unk = scale * tau_base (ZERO GMM, ZERO assumption of clutter!)
    # Works by adding a calibrated (C+1)-th open-set threshold logit directly into softmax!
    # Wait: scale * cos_max vs scale * tau -> p_unk = exp(scale*tau) / (sum_c exp(lg_c) + exp(scale*tau))
    # Equivalent to: a region wins a novel class ONLY if its logit exceeds the Base in-distribution quantile logit!
    q_map = {
        "base_q05": float(base_q["q05"]),
        "base_q10": float(base_q["q10"]),
        "base_q15": 0.5 * (float(base_q["q10"]) + float(base_q["q20"])),
        "base_q20": float(base_q["q20"]),
    }
    tau = q_map[mode]
    if Z is not None and W_proto is not None:
        # Use geometric proximity to verified prototypes + bridged prototypes so classifier logit drift can't cheat!
        s_geo = (Z @ W_proto.T).max(dim=1).values
        # Smooth open-set probability calibrated on Base std
        p_unk = torch.sigmoid((tau - s_geo) / max(0.5 * float(base_q["std"]), 0.03)).unsqueeze(1)
        return torch.cat([P_c * (1.0 - p_unk), p_unk], dim=1)
    # Fallback: energy/logit threshold at 12.0 * tau
    s_unk = torch.full((lg.shape[0], 1), 12.0 * tau, device=lg.device, dtype=lg.dtype)
    return F.softmax(torch.cat([lg, s_unk], dim=1), dim=1)


@torch.no_grad()
def decode_single_clean(P_open: torch.Tensor, nb: int, nn_: int):
    """Single-calibrated (C+1)-class argmax soft-weight decode (no double (1-p_unk)^2, no inv_sqrt truncation)."""
    P_cpu = P_open.cpu()
    C_tot = nb + nn_
    raw = P_cpu.argmax(dim=1).numpy()
    p = np.where((raw >= nb) & (raw < C_tot), raw - nb, -1).astype(np.int32)
    w = np.where(p >= 0, P_cpu[np.arange(len(p)), np.clip(raw, 0, C_tot - 1)].numpy(), 0.0).astype(np.float32)
    return p, w


def extract_pure_unweighted_pools(st: dict, k_shot: int, regis_seed: int, device: torch.device):
    """Exact clean support extraction: keeps legacy unweighted feature scale (no wall-dominance blowup!)
    while fixing ONLY the tiny-object 1-pt clutter region contamination."""
    sup_leg = extract_supports(st, k_shot, regis_seed, device, mode="legacy")
    # For M1 regions, if a novel class had zero pure_rg (tiny object fallback), use ONLY its pure superpoints zwh
    # instead of pulling in the whole merged clutter region!
    ds = st["dataset"]
    A = st["A"]
    pack = st["pack"]
    from ws_ss_fs3d.std_gfs.scannet200_probe import load_sc200_regis
    from ws_ss_fs3d.std_gfs.scannetpp_probe import load_regis_support
    cls2scans = load_regis_support(st["data_root"], k_shot, regis_seed) if ds == "scpp" else load_sc200_regis(st["data_root"], k_shot, regis_seed)
    rg_pools_fixed = []
    for ni in range(st["num_novel"]):
        vecs = []
        for oid, scn in cls2scans[ni]:
            sc_p = pack["scenes"][scn]
            inv = np.load(os.path.join(st["cache_dir"], f"{scn}.npz"))["inverse_idx"].astype(np.int32)
            raw_seg = (
                np.load(os.path.join(st["split_root"], scn, "segment.npy"))[:, 0].astype(np.int32)
                if ds == "scpp"
                else np.load(os.path.join(st["split_root"], scn, "segment200.npy")).reshape(-1).astype(np.int32)
            )
            sp_full = sc_p["v_sp"][inv]
            n_sp = int(sc_p["sp_sizes"].shape[0])
            sp_tot = np.bincount(sp_full, minlength=n_sp)
            m_pos = raw_seg == oid
            if not m_pos.any():
                continue
            sp_pos = np.bincount(sp_full[m_pos], minlength=n_sp)
            pos_sp = np.nonzero((sp_pos >= 5) & (sp_pos >= 0.4 * np.maximum(sp_tot, 1)))[0]
            if pos_sp.size == 0:
                pos_sp = np.nonzero(sp_pos > 0)[0]
            if pos_sp.size == 0:
                continue
            zwh = F.normalize(torch.from_numpy(sc_p["zs_raw"][pos_sp].astype(np.float32)).to(device) @ A, dim=-1)
            vecs.append(zwh)
            # Only include M1 merged regions that are genuinely >=40% target (never 1-pt clutter regions!)
            r_sp = sc_p["r_sp"]
            n_r = int(sc_p["z_r"].shape[0])
            rg_tot = np.bincount(r_sp[sp_full], minlength=n_r)
            rg_pos = np.bincount(r_sp[sp_full[m_pos]], minlength=n_r)
            pure_rg = np.nonzero((rg_pos >= 5) & (rg_pos >= 0.4 * np.maximum(rg_tot, 1)))[0]
            if pure_rg.size > 0:
                vecs.append(F.normalize(torch.from_numpy(sc_p["z_r"][pure_rg].astype(np.float32)).to(device), dim=-1))
        rg_pools_fixed.append(torch.cat(vecs, 0))
    sup_leg["rg"]["pools_pure"] = rg_pools_fixed
    return sup_leg


def run_unified_prox_open_bridge(
    Z, S_u10, u_idx, unlab_t, sup_u_pos, sup_u_y, base_pools, sup_pools, W_base, base_q,
    nb, nn_,
    open_mode="tmm_p1",
    lam_prox_nov=0.5,
    lam_prox_base=0.0,
    use_bias=False,
    ent_weight=0.0,
    scale=12.0,
    n_rounds=2,
    use_final_diff=False,
    out_q_key="q05",
    seed=42,
):
    """Unified Spherical Proximal Open-Set Bridge (A -> B -> C):
      - Zero weight_decay on W (strict unit-sphere projection every step -> eliminates angular step blowup!)
      - Novel-aware spherical proximal pull toward verified support prototype (prevents tiny-class clutter drift
        while allowing Base & multi-shot classes to build clean inter-class discriminative boundaries!)
      - (C+1)-class low-confidence rejection in propagation bridge selection (low-confidence regions excluded from bridge pool B!)
      - Support-clamped cross-scene mutual-10NN diffusion (support A clamped as exact boundary!)
      - Single-calibrated clean soft-weight decode (ZERO double squaring, ZERO inv_sqrt truncation!)
    """
    dev = Z.device
    W_nov_sup = torch.stack([F.normalize(p.mean(0), dim=-1) for p in sup_pools], dim=0)
    W_ref = torch.cat([W_base, W_nov_sup], dim=0).detach()
    C = nb + nn_

    # Proximal weight vector per class: Base can stay flexible (lam_prox_base), Novel pulled to support (lam_prox_nov)
    prox_vec = torch.cat([
        torch.full((nb,), float(lam_prox_base), device=dev),
        torch.full((nn_,), float(lam_prox_nov), device=dev),
    ], dim=0)

    # Low-similarity open-set outlier pool for optional max-entropy repulsion
    with torch.no_grad():
        s0_u = (Z[u_idx] @ W_ref.T).max(dim=1).values
        out_mask = s0_u < float(base_q[out_q_key])
        out_idx = u_idx[out_mask] if out_mask.any() else None

    def _update_prototypes(P_open, W_init, b_init, steps, sd):
        torch.manual_seed(sd)
        W = W_init.clone().detach().requires_grad_(True)
        b = (b_init.clone().detach() if b_init is not None else torch.zeros(C, device=dev)).requires_grad_(use_bias)
        br_idx, br_w, br_prob = [None] * nn_, [None] * nn_, [None] * nn_
        if P_open is not None:
            cm = P_open.argmax(dim=1)
            for ci in range(nn_):
                ii = torch.nonzero(unlab_t & (cm == (nb + ci)), as_tuple=False).squeeze(-1)
                if ii.numel() >= 4:
                    # Single clean open-set weight P_open[ii, nb+ci] (already includes 1 - p_unk!)
                    w = P_open[ii, nb + ci].clamp(1e-4, 1.0)
                    br_idx[ci] = ii
                    br_w[ci] = w
                    br_prob[ci] = w / w.sum()
        params = [W, b] if use_bias else [W]
        # ZERO weight_decay -> no ||W|| shrinkage!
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
            ce = F.cross_entropy(lg_b, yb, reduction="none")
            loss = (ce * wb).sum() / wb.sum().clamp_min(1e-6)
            if use_bias:
                loss = loss + 0.20 * (b * b).mean()
            if prox_vec.sum() > 0:
                loss = loss + (prox_vec * (1.0 - (Wn * W_ref).sum(dim=-1))).mean()
            if ent_weight > 0.0 and out_idx is not None and out_idx.numel() >= 32:
                k_out = min(256, out_idx.numel())
                xo = Z[out_idx[torch.randint(0, out_idx.numel(), (k_out,), device=dev)]]
                log_po = F.log_softmax(scale * (xo @ Wn.T) + (b if use_bias else 0.0), dim=1)
                loss = loss + float(ent_weight) * (-log_po.mean())
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                W.copy_(F.normalize(W, dim=-1))
        return F.normalize(W.detach(), dim=-1), b.detach()

    W_e, b_e = _update_prototypes(None, W_ref, None, 120, seed)
    for r_i in range(n_rounds):
        with torch.no_grad():
            lg = scale * (Z @ W_e.T) + (b_e if use_bias else 0.0)
            # Always use support-clamped cross-scene graph in the propagation step!
            P_cl = F.softmax(lg, dim=1)
            if r_i >= 1:
                P_cl = _support_clamped_diffuse(S_u10, P_cl, u_idx, sup_u_pos, sup_u_y, alpha=0.80, iters=20)
            lg_eff = torch.log(P_cl.clamp_min(1e-6)) if r_i >= 1 else lg
            if open_mode == "none":
                P_op = torch.cat([P_cl, torch.zeros((P_cl.shape[0], 1), device=dev, dtype=P_cl.dtype)], dim=1)
            else:
                P_op = build_unbiased_open_probs(
                    lg if open_mode != "tmm_p1_diff" else lg_eff,
                    unlab_t,
                    mode=("tmm_p1" if open_mode == "tmm_p1_diff" else open_mode),
                    Z=Z, W_proto=W_ref, base_q=base_q,
                )
                if r_i >= 1 and open_mode.startswith("base_"):
                    p_unk = P_op[:, -1:]
                    P_op = torch.cat([P_cl * (1.0 - p_unk), p_unk], dim=1)
        W_e, b_e = _update_prototypes(P_op, W_e, b_e, 100, seed + r_i + 1)

    with torch.no_grad():
        lg_f = scale * (Z @ W_e.T) + (b_e if use_bias else 0.0)
        P_cl_f = F.softmax(lg_f, dim=1)
        if use_final_diff:
            P_cl_f = _support_clamped_diffuse(S_u10, P_cl_f, u_idx, sup_u_pos, sup_u_y, alpha=0.80, iters=20)
        if open_mode == "none":
            P_op_f = torch.cat([P_cl_f, torch.zeros((P_cl_f.shape[0], 1), device=dev, dtype=P_cl_f.dtype)], dim=1)
        else:
            P_op_f = build_unbiased_open_probs(lg_f, unlab_t, mode=open_mode, Z=Z, W_proto=W_ref, base_q=base_q)
            if use_final_diff:
                p_unk_f = P_op_f[:, -1:]
                P_op_f = torch.cat([P_cl_f * (1.0 - p_unk_f), p_unk_f], dim=1)
    return decode_single_clean(P_op_f, nb, nn_)


def run_span_lda_open_bridge(
    Z, S_u10, u_idx, unlab_t, sup_u_pos, sup_u_y, W_base, sup_pools, base_q, nb, nn_,
    gamma=0.5, open_mode="tmm_p1", scale=12.0, n_rounds=2, use_final_diff=True
):
    """Closed-Form Span-Constrained Discriminative Bridge W = (M M^T + gamma I)^{-1} M + Propagation & Decode."""
    W_nov_sup = torch.stack([F.normalize(p.mean(0), dim=-1) for p in sup_pools], dim=0)
    M_cur = torch.cat([W_base, W_nov_sup], dim=0)

    def _solve(M):
        G = M @ M.T + float(gamma) * torch.eye(M.shape[0], device=M.device, dtype=M.dtype)
        return F.normalize(torch.linalg.solve(G, M), dim=-1)

    W_cur = _solve(M_cur)
    for _ in range(n_rounds):
        with torch.no_grad():
            lg = scale * (Z @ W_cur.T)
            P_cl = _support_clamped_diffuse(S_u10, F.softmax(lg, dim=1), u_idx, sup_u_pos, sup_u_y, alpha=0.80, iters=20)
            P_op = build_unbiased_open_probs(lg, unlab_t, mode=open_mode, Z=Z, W_proto=M_cur, base_q=base_q)
            p_unk = P_op[:, -1:]
            P_comb = torch.cat([P_cl * (1.0 - p_unk), p_unk], dim=1)
            cm = P_comb.argmax(dim=1)
            new_nov = []
            for ci in range(nn_):
                ii = torch.nonzero(unlab_t & (cm == (nb + ci)), as_tuple=False).squeeze(-1)
                if ii.numel() >= 4:
                    wc = P_comb[ii, nb + ci].clamp(1e-4, 1.0)
                    mu_b = F.normalize((Z[ii] * wc.unsqueeze(1)).sum(dim=0), dim=-1)
                    beta = float(wc.mean().clamp(0.0, 0.5).item())
                    new_nov.append(F.normalize((1.0 - beta) * W_nov_sup[ci] + beta * mu_b, dim=-1))
                else:
                    new_nov.append(W_nov_sup[ci])
            M_cur = torch.cat([W_base, torch.stack(new_nov, 0)], dim=0)
            W_cur = _solve(M_cur)

    with torch.no_grad():
        lg_f = scale * (Z @ W_cur.T)
        P_cl_f = _support_clamped_diffuse(S_u10, F.softmax(lg_f, dim=1), u_idx, sup_u_pos, sup_u_y, alpha=0.80, iters=20) if use_final_diff else F.softmax(lg_f, dim=1)
        P_op_f = build_unbiased_open_probs(lg_f, unlab_t, mode=open_mode, Z=Z, W_proto=M_cur, base_q=base_q)
        p_unk_f = P_op_f[:, -1:]
        P_fin = torch.cat([P_cl_f * (1.0 - p_unk_f), p_unk_f], dim=1)
    return decode_single_clean(P_fin, nb, nn_)


def run_sweep(st: dict, shots: list, regis_seed: int, device: torch.device) -> dict:
    nb, nn_ = st["num_base"], st["num_novel"]
    out = {}
    for k_shot in shots:
        print(f"\n==================== {st['dataset'].upper()} {k_shot}-shot (regis={regis_seed}) ====================", flush=True)
        sup = extract_pure_unweighted_pools(st, k_shot, regis_seed, device)
        sup_u_info = {}
        for lv_name in ("sp", "rg"):
            u_idx_np = st[lv_name]["u_idx"].cpu().numpy()
            s_mask = sup[lv_name]["mask"][u_idx_np]
            s_cls = sup[lv_name]["cls"][u_idx_np]
            valid_s = s_mask & (s_cls >= 0)
            sup_u_info[lv_name] = (
                torch.from_numpy(np.nonzero(valid_s)[0]).long().to(device),
                torch.from_numpy((nb + s_cls[valid_s]).astype(np.int64)).to(device),
            )

        res = {}
        rg = st["rg"]
        val1_t = torch.from_numpy(rg["vox"] >= 1).to(device)
        # Reference baselines
        res["H0_sup_only"] = evaluate_candidate(st, sup, "rg", np.full(rg["Z"].shape[0], -1, np.int32), np.zeros(rg["Z"].shape[0], np.float32), "H0_sup_only", device)

        # +A on SP (NO M1) vs RG (WITH M1)
        for lv_name, p_key in (("sp", "pools"), ("rg", "pools_pure")):
            lv = st[lv_name]
            W_a = torch.cat([st["W_base"], torch.stack([F.normalize(p.mean(0), dim=-1) for p in sup[lv_name][p_key]], 0)], 0)
            pa, wa = _decode_probs(F.softmax(12.0 * (lv["Z"] @ W_a.T), dim=1), nb)
            res[f"A_{lv_name.upper()}_proto"] = evaluate_candidate(st, sup, lv_name, pa, wa, f"A_{lv_name.upper()}_proto", device)

        # Legacy OSEM reference + single-gate fix
        p_osd, w_osd, _, _, (We_l, be_l) = run_unified_osem(
            rg["Z"], val1_t, rg["vox"], rg["sc"], rg["unlab"], st["base_pools"], sup["rg"]["pools"],
            S_unlab=rg["S10"], u_idx=rg["u_idx"], use_abs_diff=False, seed=42,
        )
        res["H2_OSEM_dir"] = evaluate_candidate(st, sup, "rg", p_osd, w_osd, "H2_OSEM_dir", device)
        P_op_l = build_tail_gmm_open_set_probs(12.0 * (rg["Z"] @ We_l.T) + be_l, val1_t & rg["unlab"])
        pf1, wf1 = decode_single_clean(P_op_l, nb, nn_)
        res["F1_OSEM_1gate"] = evaluate_candidate(st, sup, "rg", pf1, wf1, "F1_OSEM_1gate", device)

        # Clean Unified Candidates on M1 (RG) first
        pos_r, y_r = sup_u_info["rg"]
        sp_rg = sup["rg"]["pools_pure"]

        # U1: Spherical Proximal Bridge (Novel-only pull, b=0, wd=0) + unbiased P1 Tail-GMM
        for lpn in (0.15, 0.4, 0.8):
            p, w = run_unified_prox_open_bridge(
                rg["Z"], rg["S10"], rg["u_idx"], rg["unlab"], pos_r, y_r, st["base_pools"], sp_rg, st["W_base"], st["base_q"],
                nb, nn_, open_mode="tmm_p1", lam_prox_nov=lpn, lam_prox_base=0.0, use_bias=False, use_final_diff=False,
            )
            res[f"U1_proxN{lpn}_p1"] = evaluate_candidate(st, sup, "rg", p, w, f"U1_proxN{lpn}_p1", device)

        # U1b: Same with final cross-scene diffusion on known probs (keeps open-set gate intact!)
        p, w = run_unified_prox_open_bridge(
            rg["Z"], rg["S10"], rg["u_idx"], rg["unlab"], pos_r, y_r, st["base_pools"], sp_rg, st["W_base"], st["base_q"],
            nb, nn_, open_mode="tmm_p1", lam_prox_nov=0.4, lam_prox_base=0.0, use_bias=False, use_final_diff=True,
        )
        res["U1d_proxN0.4_p1_df"] = evaluate_candidate(st, sup, "rg", p, w, "U1d_proxN0.4_p1_df", device)

        # U2: ZERO-GMM Base-Calibrated Quantile Open-Set Bridge (q10, q15, q20)
        for bm in ("base_q10", "base_q15", "base_q20"):
            p, w = run_unified_prox_open_bridge(
                rg["Z"], rg["S10"], rg["u_idx"], rg["unlab"], pos_r, y_r, st["base_pools"], sp_rg, st["W_base"], st["base_q"],
                nb, nn_, open_mode=bm, lam_prox_nov=0.4, lam_prox_base=0.0, use_bias=False, use_final_diff=True,
            )
            res[f"U2_prox_{bm}"] = evaluate_candidate(st, sup, "rg", p, w, f"U2_prox_{bm}", device)

        # U3: U1 + gentle max-entropy repulsion on < q05 clutter
        p, w = run_unified_prox_open_bridge(
            rg["Z"], rg["S10"], rg["u_idx"], rg["unlab"], pos_r, y_r, st["base_pools"], sp_rg, st["W_base"], st["base_q"],
            nb, nn_, open_mode="tmm_p1", lam_prox_nov=0.4, lam_prox_base=0.0, use_bias=False, ent_weight=0.10, use_final_diff=True,
        )
        res["U3_prox_ent_p1"] = evaluate_candidate(st, sup, "rg", p, w, "U3_prox_ent_p1", device)

        # U4: Closed-Form Span-LDA Bridge (ZERO AdamW!) + Open-Set (tmm_p1 & base_q15)
        for om in ("tmm_p1", "base_q15"):
            for gm in (0.3, 0.8):
                p, w = run_span_lda_open_bridge(
                    rg["Z"], rg["S10"], rg["u_idx"], rg["unlab"], pos_r, y_r, st["W_base"], sp_rg, st["base_q"], nb, nn_,
                    gamma=gm, open_mode=om, use_final_diff=True,
                )
                res[f"U4_span_g{gm}_{om}"] = evaluate_candidate(st, sup, "rg", p, w, f"U4_span_g{gm}_{om}", device)

        # SP (NO M1!) mirror of top clean architectures (U1d, U2_q15, U4_span)
        sp_lv = st["sp"]
        pos_s, y_s = sup_u_info["sp"]
        sp_p = sup["sp"]["pools"]
        p, w = run_unified_prox_open_bridge(
            sp_lv["Z"], sp_lv["S10"], sp_lv["u_idx"], sp_lv["unlab"], pos_s, y_s, st["base_pools"], sp_p, st["W_base"], st["base_q"],
            nb, nn_, open_mode="tmm_p1", lam_prox_nov=0.4, lam_prox_base=0.0, use_bias=False, use_final_diff=True,
        )
        res["SP_U1d_prox_p1_df"] = evaluate_candidate(st, sup, "sp", p, w, "SP_U1d_prox_p1_df", device)

        p, w = run_unified_prox_open_bridge(
            sp_lv["Z"], sp_lv["S10"], sp_lv["u_idx"], sp_lv["unlab"], pos_s, y_s, st["base_pools"], sp_p, st["W_base"], st["base_q"],
            nb, nn_, open_mode="base_q15", lam_prox_nov=0.4, lam_prox_base=0.0, use_bias=False, use_final_diff=True,
        )
        res["SP_U2_prox_q15"] = evaluate_candidate(st, sup, "sp", p, w, "SP_U2_prox_q15", device)

        p, w = run_span_lda_open_bridge(
            sp_lv["Z"], sp_lv["S10"], sp_lv["u_idx"], sp_lv["unlab"], pos_s, y_s, st["W_base"], sp_p, st["base_q"], nb, nn_,
            gamma=0.3, open_mode="tmm_p1", use_final_diff=True,
        )
        res["SP_U4_span_p1"] = evaluate_candidate(st, sup, "sp", p, w, "SP_U4_span_p1", device)

        out[f"{k_shot}shot"] = res
    return out


def run_refine(st: dict, shots: list, regis_seed: int, device: torch.device) -> dict:
    """Focused refinement of U3 (Spherical Proximal Bridge + Base-Calibrated Max-Entropy Repulsion)
    comparing ZERO-GMM base_q gating vs unbiased linear Tail-GMM, plus full monotonic ablation ladder."""
    nb, nn_ = st["num_base"], st["num_novel"]
    out = {}
    for k_shot in shots:
        print(f"\n==================== REFINE {st['dataset'].upper()} {k_shot}-shot (regis={regis_seed}) ====================", flush=True)
        sup = extract_pure_unweighted_pools(st, k_shot, regis_seed, device)
        rg = st["rg"]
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

        # Ladder 2: Closed-set Proximal Bridge ONLY (no ent repulsion, no open-set gate)
        p, w = run_unified_prox_open_bridge(
            rg["Z"], rg["S10"], rg["u_idx"], rg["unlab"], pos_r, y_r, st["base_pools"], sp_rg, st["W_base"], st["base_q"],
            nb, nn_, open_mode="none", lam_prox_nov=0.4, ent_weight=0.0, use_final_diff=True,
        )
        res["L2_bridge_only"] = evaluate_candidate(st, sup, "rg", p, w, "L2_bridge_only", device)

        # Ladder 2b: Proximal Bridge + Max-Entropy Repulsion ONLY (no decode open-set rejection)
        p, w = run_unified_prox_open_bridge(
            rg["Z"], rg["S10"], rg["u_idx"], rg["unlab"], pos_r, y_r, st["base_pools"], sp_rg, st["W_base"], st["base_q"],
            nb, nn_, open_mode="none", lam_prox_nov=0.4, ent_weight=0.10, use_final_diff=True,
        )
        res["L2b_bridge_ent"] = evaluate_candidate(st, sup, "rg", p, w, "L2b_bridge_ent", device)

        # Sweep ZERO-GMM Base-Calibrated Open-Set (base_q05 / base_q10 / base_q15) x ent_weight (0.05, 0.10, 0.15)
        for om in ("base_q05", "base_q10", "base_q15"):
            for ew in (0.05, 0.10, 0.15):
                p, w = run_unified_prox_open_bridge(
                    rg["Z"], rg["S10"], rg["u_idx"], rg["unlab"], pos_r, y_r, st["base_pools"], sp_rg, st["W_base"], st["base_q"],
                    nb, nn_, open_mode=om, lam_prox_nov=0.4, ent_weight=ew, use_final_diff=True, out_q_key="q05",
                )
                res[f"R_{om}_e{ew}"] = evaluate_candidate(st, sup, "rg", p, w, f"R_{om}_e{ew}", device)

        # Compare tmm_p1 with ent_weight (0.05, 0.10, 0.15) & lam_prox_nov=0.4, plus no-final-diff check
        for ew in (0.05, 0.10, 0.15):
            p, w = run_unified_prox_open_bridge(
                rg["Z"], rg["S10"], rg["u_idx"], rg["unlab"], pos_r, y_r, st["base_pools"], sp_rg, st["W_base"], st["base_q"],
                nb, nn_, open_mode="tmm_p1", lam_prox_nov=0.4, ent_weight=ew, use_final_diff=True, out_q_key="q05",
            )
            res[f"R_tmmp1_e{ew}_df"] = evaluate_candidate(st, sup, "rg", p, w, f"R_tmmp1_e{ew}_df", device)

        for ew in (0.05, 0.10):
            p, w = run_unified_prox_open_bridge(
                rg["Z"], rg["S10"], rg["u_idx"], rg["unlab"], pos_r, y_r, st["base_pools"], sp_rg, st["W_base"], st["base_q"],
                nb, nn_, open_mode="tmm_p1", lam_prox_nov=0.4, ent_weight=ew, use_final_diff=False, out_q_key="q05",
            )
            res[f"R_tmmp1_e{ew}_nd"] = evaluate_candidate(st, sup, "rg", p, w, f"R_tmmp1_e{ew}_nd", device)

        # Also test energy/logit Base-calibrated open-set (Z=None -> s_unk = 12 * tau directly in softmax!)
        for om in ("base_q10", "base_q15"):
            p, w = run_unified_prox_open_bridge(
                rg["Z"], rg["S10"], rg["u_idx"], rg["unlab"], pos_r, y_r, st["base_pools"], sp_rg, st["W_base"], st["base_q"],
                nb, nn_, open_mode=om, lam_prox_nov=0.4, ent_weight=0.10, use_final_diff=False, out_q_key="q05",
            )
            res[f"R_{om}_e0.10_nd"] = evaluate_candidate(st, sup, "rg", p, w, f"R_{om}_e0.10_nd", device)

        out[f"{k_shot}shot"] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["scpp", "sc200"])
    ap.add_argument("--mode", default="sweep", choices=["sweep", "refine"])
    ap.add_argument("--shots", default="5,1")
    ap.add_argument("--regis-seed", type=int, default=10)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    shots = [int(x.strip()) for x in args.shots.split(",")]
    if args.dataset == "scpp":
        st = build_dataset_state("scpp", "/tmp/jh_ssd/data/ScanNetpp", "/tmp/jh_ssd/scpp_cache", "/tmp/jh_ssd/scpp_packs/scpp_semgeom_t65.pt", device)
    else:
        st = build_dataset_state("sc200", "/tmp/jh_ssd/data/scannet200_gfs", "/tmp/jh_ssd/sc200_cache", "/tmp/jh_ssd/sc200_packs/sc200_semgeom_t65.pt", device)
    fn = run_refine if args.mode == "refine" else run_sweep
    res = {args.dataset: fn(st, shots, args.regis_seed, device)}
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\n[SAVED] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
