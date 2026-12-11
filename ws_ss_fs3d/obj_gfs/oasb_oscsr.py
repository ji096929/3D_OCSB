"""Region-Level OASB + Open-Set Absorbing CSR (Competitive Selective Recovery).

Pure-3D, zero leakage, zero fold/shot branching, zero modifications to M1 regions.
Builds directly on `ws_ss_fs3d.obj_gfs.manifold_prop` (commit 0b35168) with two
Step-0 core hyperparameters (plus `--reg-consist 0.25` during fine-tuning = 3 total):
  1. `delta_ood = 1.0`: Peak-relative 21st open-set absorbing channel margin below
     each known class's parameter-free squared-confidence weighted mean logit.
  2. `tau_pi = 0.45`: Closed-form 1-step decoupled within-novel volume prior
     calibration exponent preserving each region's base-vs-novel probability mass.

When `delta_ood == 0.0` and `tau_pi == 0.0`, reduces bit-for-bit identically to 0b35168.
"""

import numpy as np
import torch
import torch.nn.functional as F

from ws_ss_fs3d.obj_gfs.manifold_prop import build_cross_scene_mutual_knn, diffuse_manifold
from ws_ss_fs3d.methods.bridging import _fit_anchored_bn_discriminator


@torch.no_grad()
def calibrate_within_novel_prior(
    P20: torch.Tensor,
    vox_t: torch.Tensor,
    tau_pi: float,
) -> torch.Tensor:
    """1-step decoupled within-novel volume prior calibration.

    Preserves exact per-region base-class vs novel-class total probability mass
    while correcting class-volume imbalance solely among the 10 novel classes.
    """
    if tau_pi <= 0.0:
        return P20
    P_base = P20[:, :10]
    P_nov = P20[:, 10:]
    nov_mass = P_nov.sum(dim=1, keepdim=True)
    Q_nov = P_nov / nov_mass.clamp(min=1e-6)
    w_n = vox_t.float().clamp(min=1.0) * nov_mass.squeeze(1)
    pi = (Q_nov * w_n.unsqueeze(1)).sum(dim=0)
    pi = pi / pi.sum().clamp(min=1e-6)
    Q = Q_nov * (pi.clamp(min=1e-4) ** tau_pi).unsqueeze(0)
    Q = Q / Q.sum(dim=1, keepdim=True).clamp(min=1e-6)
    return torch.cat([P_base, Q * nov_mass], dim=1)


@torch.no_grad()
def build_open_set_prior_probs(
    lg: torch.Tensor,
    vox_t: torch.Tensor,
    delta_ood: float,
    tau_pi: float,
):
    """Constructs 20-way or 21-way (20 known + 1 open-set absorbing) probabilities."""
    P20 = F.softmax(lg, dim=1)
    if delta_ood > 0.0:
        # Parameter-free squared-confidence weighted per-class peak logit
        w2 = P20.pow(2)
        mu_peak = (w2 * lg).sum(dim=0) / w2.sum(dim=0).clamp(min=1e-6)
        pred = lg.argmax(dim=1)
        s_ood = mu_peak[pred] - delta_ood
        P21 = F.softmax(torch.cat([lg, s_ood.unsqueeze(1)], dim=1), dim=1)
        if tau_pi > 0.0:
            known_m = P21[:, :20].sum(dim=1, keepdim=True)
            P20_k = P21[:, :20] / known_m.clamp(min=1e-6)
            P20_c = calibrate_within_novel_prior(P20_k, vox_t, tau_pi=tau_pi)
            P21 = torch.cat([P20_c * known_m, P21[:, 20:21]], dim=1)
        return P21, True
    if tau_pi > 0.0:
        P20 = calibrate_within_novel_prior(P20, vox_t, tau_pi=tau_pi)
    return P20, False


def run_oasb_oscsr_probs(
    Z_u: torch.Tensor,
    val_t: torch.Tensor,
    vox_t: torch.Tensor,
    sc_u: torch.Tensor,
    base_pools: list,
    sup_mixed: list,
    delta_ood: float = 1.0,
    tau_pi: float = 0.45,
    post_prior: bool = True,
    k_knn: int = 20,
    gamma: float = 3.0,
    alpha_em: float = 0.75,
    alpha_final: float = 0.80,
    seed: int = 42,
):
    """Runs Region-Level OASB + Open-Set Absorbing CSR on frozen whitened region features.

    Returns:
      Fn        : [N, 21] (or [N, 20] if delta_ood==0) float32 CPU diffused probabilities
      mass_gate : [N] float32 CPU mutual-graph connectivity mass clamped to [0, 1]
    """
    dev = Z_u.device
    S, _ = build_cross_scene_mutual_knn(Z_u, sc_u, k=k_knn, gamma=gamma)

    # Identical 2-round support-anchored OASB EM bridge adaptation as 0b35168
    torch.manual_seed(seed)
    W_c, b_c = _fit_anchored_bn_discriminator(
        base_pools, sup_mixed, None, None, 10, 10, dev, br_frac=0.0, steps=180, bias_l2=0.20,
    )
    for r_i in range(2):
        with torch.no_grad():
            lg = 12.0 * (Z_u @ W_c.T) + b_c
            if r_i == 0:
                qm = F.softmax(
                    torch.cat([torch.logsumexp(lg[:, :10], 1, keepdim=True), lg[:, 10:]], 1),
                    dim=1,
                )
            else:
                F20_r = diffuse_manifold(S, F.softmax(lg, dim=1), alpha=alpha_em, iters=20)
                Fn_r = F20_r / F20_r.sum(dim=1, keepdim=True).clamp(min=1e-6)
                qm = torch.cat([Fn_r[:, :10].sum(dim=1, keepdim=True), Fn_r[:, 10:]], dim=1)
            cm = qm.argmax(1)
            bp, bw = [], []
            for c in range(1, 11):
                ii = torch.nonzero(val_t & (cm == c) & (qm[:, c] >= 0.50), as_tuple=False).squeeze(-1)
                if ii.numel() > 2048:
                    ii = ii[
                        torch.argsort(qm[ii, c])[
                            torch.linspace(0, ii.numel() - 1, 2048, device=dev).long()
                        ]
                    ]
                bp.append(Z_u[ii])
                bw.append(qm[ii, c])
        W_c, b_c = _fit_anchored_bn_discriminator(
            base_pools, sup_mixed, bp, bw, 10, 10, dev, br_frac=0.5, steps=120,
            w_init=W_c, b_init=b_c, bias_l2=0.20,
        )

    # Final CSR absorbing diffusion (20 known + 1 open-set clutter channel + decoupled prior)
    with torch.no_grad():
        lg_f = 12.0 * (Z_u @ W_c.T) + b_c
        P_in, has21 = build_open_set_prior_probs(lg_f, vox_t, delta_ood=delta_ood, tau_pi=tau_pi)
        F_f = diffuse_manifold(S, P_in, alpha=alpha_final, iters=20)
        F_mass = F_f.sum(dim=1, keepdim=True)
        Fn = F_f / F_mass.clamp(min=1e-6)
        if post_prior and tau_pi > 0.0:
            if has21:
                known_m = Fn[:, :20].sum(dim=1, keepdim=True)
                P20_c = calibrate_within_novel_prior(Fn[:, :20] / known_m.clamp(min=1e-6), vox_t, tau_pi=tau_pi)
                Fn = torch.cat([P20_c * known_m, Fn[:, 20:21]], dim=1)
            else:
                Fn = calibrate_within_novel_prior(Fn, vox_t, tau_pi=tau_pi)
        mass_gate = F_mass.squeeze(1).clamp(0.0, 1.0)
    return Fn.detach().cpu(), mass_gate.detach().cpu()


@torch.no_grad()
def decode_probs_to_pseudo(
    Fn: torch.Tensor,
    mass_gate: torch.Tensor,
    val_np: np.ndarray,
    vox_sizes: np.ndarray,
    u_scenes: list,
    rg_offs: list,
    u_ridx_list: list,
    u_vgt_list: list = None,
):
    """Decodes 20/21-channel diffused probabilities into voxel-level pseudo-label dict
    with base-competitive / open-set rejection and parameter-free sqrt(med_v / v_c) damping.
    """
    bg_l2 = Fn[:, :10].pow(2).sum(dim=1, keepdim=True).sqrt()
    if Fn.shape[1] == 21:
        bg_eff = torch.maximum(bg_l2, Fn[:, 20:21])
        cb = torch.cat([bg_eff, Fn[:, 10:20]], dim=1).argmax(dim=1).numpy()
        nov_conf = (Fn[:, 10:20] * mass_gate.unsqueeze(1)).numpy()
    else:
        cb = torch.cat([bg_l2, Fn[:, 10:]], dim=1).argmax(dim=1).numpy()
        nov_conf = (Fn[:, 10:] * mass_gate.unsqueeze(1)).numpy()

    p_u = np.where(val_np & (cb > 0), cb, -1).astype(np.int8)
    w_u = np.zeros(p_u.shape[0], dtype=np.float32)
    fg = p_u > 0
    if fg.any():
        w_u[fg] = np.clip(nov_conf[fg, p_u[fg] - 1], 0.0, 1.0).astype(np.float32)

    cls_v = [int(vox_sizes[p_u == c].sum()) for c in range(1, 11)]
    pos_v = [v for v in cls_v if v > 0]
    med_v = float(np.median(pos_v)) if pos_v else 0.0
    if med_v > 0:
        for c, v in enumerate(cls_v, start=1):
            if v > med_v:
                w_u[p_u == c] *= float(np.sqrt(med_v / float(v)))

    out_dict = {}
    tp = fp = gn = 0
    ptp, pfp, pfn = np.zeros(10, np.int64), np.zeros(10, np.int64), np.zeros(10, np.int64)
    for i, sc in enumerate(u_scenes):
        st, ed = rg_offs[i], rg_offs[i + 1]
        ridx = u_ridx_list[i]
        vp = p_u[st:ed][ridx].astype(np.int8)
        vw = np.clip(w_u[st:ed][ridx], 0.0, 1.0).astype(np.float16)
        out_dict[f"{sc}__p"] = vp
        out_dict[f"{sc}__w"] = vw
        if u_vgt_list is not None:
            vgt = u_vgt_list[i]
            kn = vgt >= 0
            act = (vp > 0) & (vw > 0)
            gn += int((vgt > 0).sum())
            tp += int((act & (vp == vgt)).sum())
            fp += int((act & kn & (vp != vgt)).sum())
            for c in range(1, 11):
                ptp[c - 1] += int((act & (vp == c) & (vgt == c)).sum())
                pfp[c - 1] += int((act & (vp == c) & kn & (vgt != c)).sum())
                pfn[c - 1] += int(((~act | (vp != c)) & (vgt == c)).sum())

    if u_vgt_list is not None:
        pr = 100.0 * tp / max(tp + fp, 1)
        rc_v = 100.0 * tp / max(gn, 1)
        miou = float(np.mean([100.0 * ptp[c] / max(ptp[c] + pfp[c] + pfn[c], 1) for c in range(10)]))
        return out_dict, dict(prec=round(pr, 2), rec=round(rc_v, 2), miou_u=round(miou, 2))
    return out_dict, {}
