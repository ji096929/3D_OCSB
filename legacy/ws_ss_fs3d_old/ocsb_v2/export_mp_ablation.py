"""Clean Attribution Exporter: P0_raw_atg (No Bridge) vs OCSB_noDZ_atg (Counterfactual Bridge).

Uses clean support hierarchical multi-prototypes with global-anchored local attention
(inst + attn_g) on dec0_dec2, unified 20-way Softmax with 10 base prototypes from 40% D_base,
and threshold-free 1:1 foreground-background equal-volume sampling.

Exports two strictly controlled banks per (fold, shot):
  1. p0_raw_atg:    No bridging at all (all c0_hat > 0 exported with clip(q_R, 0.5, 1.0)).
  2. ocsb_nodz_atg: Counterfactual bridge verification on all non-bridge superpoints R(U) \\ B_c:
                    - Validated Bridges B (Eq 13 > 0): per-class q75 normalized into [0.5, 1.0]
                    - Validated Medium-Conf (c0_hat == c, c_bar_hat == c, g > 0): q75 into [0.5, 1.0]
                    - Omitted Flipped (c0_hat != c, c_bar_hat == c, g > 0): raw Eq 12 w_c(C)
                      (preserves gentler reliability weight without artificial inflation)
"""

import os
import sys
import json
import time
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F

_BASE = os.environ.get("WS_BASE_DIR", "/6TB/jh/ws_local")
sys.path.insert(0, os.path.join(_BASE, "code/3D_OCSB_v2"))

from ws_ss_fs3d.baselines.mine_u_pseudo_s1 import save_bank
from ws_ss_fs3d.ocsb_v1.ocsb_core import project_voxels
from ws_ss_fs3d.ocsb_v2.ablate_zero_train import load_adapt_scene, gpu_cosine_kmeans


def dedup_protos(plist: list, cos_th: float = 0.92) -> torch.Tensor:
    if len(plist) <= 1:
        return torch.stack(plist, dim=0)
    clusters = [[p] for p in plist]
    changed = True
    while changed and len(clusters) > 1:
        changed = False
        means = torch.stack([F.normalize(torch.stack(g).mean(0), dim=-1) for g in clusters])
        sim = means @ means.T
        sim.fill_diagonal_(-2.0)
        if float(sim.max().item()) > cos_th:
            i, j = divmod(int(sim.argmax().item()), len(clusters))
            if i > j:
                i, j = j, i
            clusters[i].extend(clusters[j])
            clusters.pop(j)
            changed = True
    return torch.stack([F.normalize(torch.stack(g).mean(0), dim=-1) for g in clusters], dim=0)


@torch.no_grad()
def build_clean_support_multiprotos(sup_items: list, mem_map: dict, num_novel: int, k_shot: int, device):
    """Build clean global prototypes p_glob [N, D] + adaptive sub-prototypes per novel class."""
    by_sc = {}
    for it in sup_items:
        by_sc.setdefault(it["scene_id"], []).append(it)
    cls_vox = {c: [] for c in range(1, num_novel + 1)}
    cls_inst = {c: [] for c in range(1, num_novel + 1)}
    cls_sp = {c: [] for c in range(1, num_novel + 1)}

    for sc, items in by_sc.items():
        it_sc = mem_map[sc]
        z_v = project_voxels(torch.from_numpy(it_sc["h_vox"].astype(np.float32)).to(device), None)
        v_raw, v_inst, v_sp = it_sc["v_raw"], it_sc["v_inst"], it_sc["v_sp"]
        for s_it in items:
            cid, iid, c = s_it["orig_class_id"], s_it["instance_id"], s_it["novel_idx"]
            m = ((v_raw == cid) & (v_inst == iid)) if iid >= 0 else (v_raw == cid)
            idx = np.nonzero(m)[0]
            if idx.size == 0:
                continue
            z_sub = z_v[torch.from_numpy(idx).to(device)]
            cls_vox[c].append(z_sub)
            cls_inst[c].append(F.normalize(z_sub.mean(dim=0), dim=-1))
            sp_sub = v_sp[idx]
            u_sps, cnts = np.unique(sp_sub, return_counts=True)
            for usp, cnt in zip(u_sps, cnts):
                if cnt >= 15:
                    loc = np.nonzero(sp_sub == usp)[0]
                    cls_sp[c].append(F.normalize(z_sub[torch.from_numpy(loc).to(device)].mean(dim=0), dim=-1))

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
def expand_sub_banks_from_bridges(
    z_sp: torch.Tensor,
    res0: dict,
    p_glob: torch.Tensor,
    k_clusters: int = 3,
    min_cluster_sz: int = 3,
) -> list:
    """Expands 1-shot prototypes with w_B-weighted K-means centroids of top-50% validated bridges."""
    N = p_glob.shape[0]
    banks = []
    for c in range(1, N + 1):
        pg = p_glob[c - 1]
        b_idx = res0["bridges"][c]
        wb = res0["w_B"][c]
        keep = wb > 0
        if b_idx.numel() == 0 or int(keep.sum().item()) < min_cluster_sz:
            banks.append(pg.unsqueeze(0))
            continue
        b_valid, wb_valid = b_idx[keep], wb[keep]
        k_top = max(min_cluster_sz, (wb_valid.numel() + 1) // 2)
        ord_i = torch.argsort(wb_valid, descending=True)[:k_top]
        cand_z = z_sp[b_valid[ord_i]]
        cand_w = wb_valid[ord_i]
        k_eff = min(k_clusters, max(1, cand_z.shape[0] // min_cluster_sz))
        if k_eff <= 1:
            c_mean = F.normalize((cand_z * cand_w.unsqueeze(1)).sum(dim=0), dim=-1)
            banks.append(torch.stack([pg, c_mean], dim=0))
            continue
        km = gpu_cosine_kmeans(cand_z, k=k_eff, n_iter=20, seed=42 + c)
        assign = (cand_z @ km.T).argmax(dim=1)
        chosen = [pg]
        for j in range(k_eff):
            mj = assign == j
            if int(mj.sum().item()) >= min_cluster_sz:
                cj = F.normalize((cand_z[mj] * cand_w[mj].unsqueeze(1)).sum(dim=0), dim=-1)
                chosen.append(cj)
        banks.append(torch.stack(chosen, dim=0))
    return banks


@torch.no_grad()
def score_fg_attn_glob(z: torch.Tensor, p_glob: torch.Tensor, sub_banks: list, tau: float = 0.15, tau_p: float = 0.15):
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


@torch.no_grad()
def run_ocsb_nodz_atg(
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
    wb_all_pos: bool = False,
    zcau_eps: float = 0.0,
    zcau_power: float = 0.5,
    k_recip: int = 0,
) -> dict:
    R = z_sp.shape[0]
    N = p_glob.shape[0]
    device = z_sp.device

    if zcau_eps > 0.0:
        z_ref = z_sp[valid_sp]
        if z_ref.shape[0] > 1:
            cov = (z_ref.T @ z_ref) / float(z_ref.shape[0] - 1)
            ev, V = torch.linalg.eigh(cov)
            ev = ev.clamp_min(0.0)
            W_zca = (V * (ev + zcau_eps * ev.mean()).pow(-zcau_power).unsqueeze(0)) @ V.T
            z_sp = F.normalize(z_sp @ W_zca, dim=-1)
            p_glob = F.normalize(p_glob @ W_zca, dim=-1)
            sub_banks = [F.normalize(sb @ W_zca, dim=-1) for sb in sub_banks]
            p_bg_bank = F.normalize(p_bg_bank @ W_zca, dim=-1)
            neg_controls = {
                c: (F.normalize(v @ W_zca, dim=-1) if v.shape[0] > 0 else v)
                for c, v in neg_controls.items()
            }

    s0_bg = torch.logsumexp((z_sp @ p_bg_bank.T) / tau, dim=1)
    s_fg = score_fg_attn_glob(z_sp, p_glob, sub_banks, tau=tau, tau_p=tau)
    s0 = torch.cat([s0_bg.unsqueeze(1), s_fg], dim=1)
    q_R = F.softmax(s0, dim=1)
    c0_hat = q_R.argmax(dim=1)

    tau_b = torch.zeros((N,), dtype=z_sp.dtype, device=device)
    for c in range(1, N + 1):
        z_D = neg_controls[c]
        if z_D.shape[0] > 0:
            sD_bg = torch.logsumexp((z_D @ p_bg_bank.T) / tau, dim=1)
            sD_fg = score_fg_attn_glob(z_D, p_glob, sub_banks, tau=tau, tau_p=tau)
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
    sum_ag_dict = {}
    b_thr_dict = {}
    r_thr = None
    z_ref_k = None
    k_ref = 0
    if k_recip > 0:
        vidx_k = torch.nonzero(valid_sp, as_tuple=False).squeeze(-1)
        n_ref_k = min(8192, vidx_k.numel())
        if n_ref_k > 0:
            z_ref_k = z_sp[vidx_k[torch.linspace(0, vidx_k.numel() - 1, steps=n_ref_k, device=device).long()]]
            k_ref = max(4, int(round(k_recip * (n_ref_k / float(max(1, vidx_k.numel()))))))
            k_ref = min(k_ref, n_ref_k)
            r_thr = torch.full((R,), -2.0, dtype=z_sp.dtype, device=device)
            for st in range(0, R, chunk_size):
                ed = min(st + chunk_size, R)
                r_thr[st:ed] = torch.topk(z_sp[st:ed] @ z_ref_k.T, k=k_ref, dim=1).values[:, -1]

    for c in range(1, N + 1):
        b_idx = bridges[c]
        Mb = b_idx.numel()
        if Mb == 0:
            s_bar_cols.append(s0[:, c])
            g_cols.append(torch.zeros((R,), dtype=z_sp.dtype, device=device))
            eta_dict[c] = torch.zeros((0,), dtype=z_sp.dtype, device=device)
            sum_ag_dict[c] = torch.zeros((0,), dtype=z_sp.dtype, device=device)
            continue

        z_B = z_sp[b_idx]
        q_B = q_R[b_idx, c].clamp_min(1e-6)
        log_qB, log_1pqB = torch.log(q_B), torch.log1p(q_B)
        b_thr_c = None
        if r_thr is not None:
            b_thr_c = torch.topk(z_B @ z_ref_k.T, k=k_ref, dim=1).values[:, -1]
            b_thr_dict[c] = b_thr_c

        z_D = neg_controls[c]
        Md = z_D.shape[0]
        if Md > 0:
            sD_bg = torch.logsumexp((z_D @ p_bg_bank.T) / tau, dim=1)
            sD_fg = score_fg_attn_glob(z_D, p_glob, sub_banks, tau=tau, tau_p=tau)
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
        sum_ag = torch.zeros((Mb,), dtype=z_sp.dtype, device=device)
        for st in range(0, R, chunk_size):
            ed = min(st + chunk_size, R)
            s0_Cr = s0[st:ed, c]
            cos_BC = z_B @ z_sp[st:ed].T
            sim_BC = cos_BC / tau
            dBC = (torch.logaddexp(s0_Cr.unsqueeze(0), log_qB.unsqueeze(1) + sim_BC) - log_1pqB.unsqueeze(1)) - s0_Cr.unsqueeze(0)
            V_pos = F.relu(dBC - eta_B.unsqueeze(1))
            if b_thr_c is not None:
                recip = (cos_BC >= b_thr_c.unsqueeze(1)) & (cos_BC >= r_thr[st:ed].unsqueeze(0))
                V_pos = V_pos * recip.to(z_sp.dtype)
            b_loc = sp_to_b[st:ed]
            hs = b_loc >= 0
            if hs.any():
                cols = torch.nonzero(hs, as_tuple=False).squeeze(-1)
                V_pos[b_loc[cols], cols] = 0.0
            non_b = (~is_bridge[st:ed, c]).to(z_sp.dtype)
            if top_k_bridge > 0 and Mb > top_k_bridge:
                tk_v, tk_i = torch.topk(V_pos, k=top_k_bridge, dim=0)
                tk_d = torch.gather(dBC, 0, tk_i)
                alp = tk_v / (kappa + tk_v.sum(dim=0, keepdim=True))
                s_bar_c[st:ed] = s0_Cr + (alp * tk_d).sum(dim=0)
                g_ci = (alp * tk_v).sum(dim=0)
                g_c[st:ed] = g_ci
                if wb_all_pos:
                    sum_ag.scatter_add_(0, tk_i.reshape(-1), (alp * (g_ci * non_b).unsqueeze(0)).reshape(-1))
            else:
                alp = V_pos / (kappa + V_pos.sum(dim=0, keepdim=True))
                s_bar_c[st:ed] = s0_Cr + (alp * dBC).sum(dim=0)
                g_ci = (alp * V_pos).sum(dim=0)
                g_c[st:ed] = g_ci
                if wb_all_pos:
                    sum_ag += (alp * (g_ci * non_b).unsqueeze(0)).sum(dim=1)
        s_bar_cols.append(s_bar_c)
        g_cols.append(g_c)
        sum_ag_dict[c] = sum_ag

    s_bar = torch.stack(s_bar_cols, dim=1)
    g_mat = torch.stack(g_cols, dim=1)
    P_bar = F.softmax(s_bar, dim=1)
    c_bar_hat = s_bar.argmax(dim=1)

    # All non-bridge superpoints R(U) \ B_c verified by counterfactual bridges (g > 0 & c_bar_hat == c)
    w_C = torch.zeros((R, N + 1), dtype=z_sp.dtype, device=device)
    for c in range(1, N + 1):
        mr = valid_sp & (~is_bridge[:, c]) & (c_bar_hat == c) & (g_mat[:, c] > 0)
        if mr.any():
            gc = g_mat[mr, c]
            w_C[mr, c] = P_bar[mr, c] * (gc / (1.0 + gc))

    # Bridge contribution weight w_c(B)
    w_B = {}
    for c in range(1, N + 1):
        b_idx = bridges[c]
        Mb = b_idx.numel()
        if Mb == 0:
            w_B[c] = torch.zeros((0,), dtype=z_sp.dtype, device=device)
            continue
        if wb_all_pos:
            q_B = q_R[b_idx, c].clamp_min(1e-6)
            w_B[c] = q_B * (sum_ag_dict[c] / (1.0 + sum_ag_dict[c]))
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
        b_thr_c = b_thr_dict.get(c, None)
        for st in range(0, rec_idx.numel(), chunk_size):
            ed = min(st + chunk_size, rec_idx.numel())
            sub_idx = rec_idx[st:ed]
            s0_Cr = s0[sub_idx, c]
            cos_BC = z_B @ z_sp[sub_idx].T
            sim_BC = cos_BC / tau
            V_pos = F.relu(
                (torch.logaddexp(s0_Cr.unsqueeze(0), log_qB.unsqueeze(1) + sim_BC) - log_1pqB.unsqueeze(1))
                - s0_Cr.unsqueeze(0)
                - eta_B.unsqueeze(1)
            )
            if b_thr_c is not None:
                recip = (cos_BC >= b_thr_c.unsqueeze(1)) & (cos_BC >= r_thr[sub_idx].unsqueeze(0))
                V_pos = V_pos * recip.to(z_sp.dtype)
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


@torch.no_grad()
def apply_paddle_20_cap_export(
    res: dict,
    z_sp: torch.Tensor,
    valid_sp: torch.Tensor,
    p_bg_bank: torch.Tensor,
    offs: list,
    sp_vox_sizes: np.ndarray,
    num_novel: int,
    lam_mdl: float = 0.5,
    tau: float = 0.15,
    fg_damp: bool = True,
    n_iter: int = 15,
):
    """Per-scene scale-exact (B+N)-class capped MDL sparse prior refinement on 3D-OCSB post-bridge logits."""
    device = z_sp.device
    R = z_sp.shape[0]
    B = p_bg_bank.shape[0]
    K = B + num_novel
    pi_cap = 1.0 / float(K)

    s_base = (z_sp @ p_bg_bank.T) / tau
    s0_bg = torch.logsumexp(s_base, dim=1, keepdim=True)
    log_pb = torch.log(res["P_bar"].clamp_min(1e-7))
    s_bar_fg = log_pb[:, 1:] - log_pb[:, :1] + s0_bg
    s_all = torch.cat([s_base, s_bar_fg], dim=1)

    p_sp = np.full(R, -1, dtype=np.int8)
    w_sp = np.zeros(R, dtype=np.float32)
    role_sp = np.full(R, -1, dtype=np.int8)
    c0_np = res["c0_hat"].detach().cpu().numpy()

    for i in range(len(offs) - 1):
        st, ed = offs[i], offs[i + 1]
        vm = valid_sp[st:ed]
        if int(vm.sum().item()) < 4:
            continue
        su = s_all[st:ed][vm]
        U = F.softmax(su, dim=1)
        for _ in range(n_iter):
            pi = U.mean(dim=0).clamp_min(1e-5)
            prior_bias = lam_mdl * torch.log(pi.clamp_max(pi_cap) / pi_cap)
            U = F.softmax(su + prior_bias.unsqueeze(0), dim=1)
        p_bg_u = U[:, :B].sum(dim=1, keepdim=True)
        p_1n = torch.cat([p_bg_u, U[:, B:]], dim=1)
        conf, pred = p_1n.max(dim=1)
        keep = pred > 0
        if keep.any():
            iv = torch.nonzero(vm, as_tuple=False).squeeze(-1)[keep].cpu().numpy() + st
            pr_k = pred[keep].cpu().numpy().astype(np.int8)
            cf_k = conf[keep].cpu().numpy().astype(np.float32)
            p_sp[iv] = pr_k
            w_sp[iv] = cf_k
            role_sp[iv] = np.where(c0_np[iv] == pr_k, np.int8(1), np.int8(2))

    if fg_damp:
        cls_vols = [int(sp_vox_sizes[p_sp == c].sum()) for c in range(1, num_novel + 1)]
        pos_vols = [v for v in cls_vols if v > 0]
        med_v = float(np.median(pos_vols)) if pos_vols else 0.0
        for c, v in enumerate(cls_vols, start=1):
            if med_v > 0 and v > med_v:
                w_sp[p_sp == c] = w_sp[p_sp == c] * float(np.sqrt(med_v / float(v)))

    return p_sp, w_sp, role_sp


@torch.no_grad()
def run_mm_ocsb_raw_eq8_export(
    z3_u: torch.Tensor,
    zvl_u: torch.Tensor,
    valid_sp: torch.Tensor,
    p3_fg: torch.Tensor,
    sb3: list,
    P3d_b: torch.Tensor,
    pvl_fg: torch.Tensor,
    sb_vl: list,
    Pvl_b: torch.Tensor,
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
):
    """Dual-modal (3D PTv3 + frozen 3D-VLM) 3D-OCSB with variance-matched visual/text scoring
    and original scale-matched Eq.(8) counterfactual negative control."""
    device = z3_u.device
    R, N = z3_u.shape[0], p3_fg.shape[0]
    B = P3d_b.shape[0]

    zj_u = F.normalize(torch.cat([z3_u, zvl_u], dim=-1), dim=-1)
    pj_fg = F.normalize(torch.cat([p3_fg, pvl_fg], dim=-1), dim=-1)
    pj_bg = F.normalize(torch.cat([P3d_b, Pvl_b], dim=-1), dim=-1)
    sb_j = []
    for c in range(N):
        k3, kvl = sb3[c].shape[0], sb_vl[c].shape[0]
        km = min(k3, kvl)
        if km > 1:
            sb_j.append(F.normalize(torch.cat([sb3[c][:km], sb_vl[c][:km]], dim=-1), dim=-1))
        else:
            sb_j.append(pj_fg[c].unsqueeze(0))

    neg_j, neg_vl_aligned = {}, {}
    for c in range(1, N + 1):
        m = min(neg3[c].shape[0], neg_vl[c].shape[0])
        if m > 0:
            neg_j[c] = F.normalize(torch.cat([neg3[c][:m], neg_vl[c][:m]], dim=-1), dim=-1)
            neg_vl_aligned[c] = neg_vl[c][:m]
        else:
            neg_j[c] = torch.zeros((0, zj_u.shape[1]), dtype=zj_u.dtype, device=device)
            neg_vl_aligned[c] = torch.zeros((0, zvl_u.shape[1]), dtype=zvl_u.dtype, device=device)

    sv_u = torch.cat([(zj_u @ pj_bg.T) / tau_vis, score_fg_attn_glob(zj_u, pj_fg, sb_j, tau=tau_vis, tau_p=tau_vis)], dim=1)
    st_u = torch.cat([zvl_u @ T_b.T, zvl_u @ T_n.T], dim=1)
    scale_t = float(
        (sv_u - sv_u.mean(dim=1, keepdim=True))[valid_sp].std().item()
        / max(1e-6, (st_u - st_u.mean(dim=1, keepdim=True))[valid_sp].std().item())
    )

    def score_20(zj, zv):
        sv = torch.cat([(zj @ pj_bg.T) / tau_vis, score_fg_attn_glob(zj, pj_fg, sb_j, tau=tau_vis, tau_p=tau_vis)], dim=1)
        st = torch.cat([zv @ T_b.T, zv @ T_n.T], dim=1)
        st_m = (st - st.mean(dim=1, keepdim=True)) * scale_t + sv.mean(dim=1, keepdim=True)
        s20 = (1.0 - alpha_txt) * sv + alpha_txt * st_m
        return s20[:, :B], s20[:, B:]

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
    c0_np = c0_hat.detach().cpu().numpy()
    cb_np = c_bar_hat.detach().cpu().numpy()
    pb_np = P_bar.detach().cpu().numpy()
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
                w_sp[p_sp == c] = w_sp[p_sp == c] * float(np.sqrt(med_v / float(v)))

    if bg_ratio != 0.0:
        bg_cand = np.nonzero(val_np & (cb_np == 0) & (p_sp < 0))[0]
        if bg_cand.size > 0:
            if bg_ratio < 0.0:
                sel_bg = bg_cand
            else:
                fg_vol = int(sp_vox_sizes[p_sp > 0].sum())
                target_bg_vol = int(round(bg_ratio * fg_vol))
                if target_bg_vol > 0:
                    ord_bg = bg_cand[np.argsort(-pb_np[bg_cand, 0])]
                    csum = np.cumsum(sp_vox_sizes[ord_bg])
                    k_bg = int(np.searchsorted(csum, target_bg_vol)) + 1
                    sel_bg = ord_bg[:min(k_bg, ord_bg.size)]
                else:
                    sel_bg = np.zeros((0,), dtype=np.int64)
            if sel_bg.size > 0:
                p_sp[sel_bg] = np.int8(0)
                w_sp[sel_bg] = pb_np[sel_bg, 0].astype(np.float32)
                role_sp[sel_bg] = np.int8(0)

    w_C = torch.zeros((R, N + 1), dtype=zj_u.dtype, device=device)
    w_B = {c: torch.ones((bridges[c].numel(),), dtype=zj_u.dtype, device=device) for c in range(1, N + 1)}
    for c in range(1, N + 1):
        mr = valid_sp & (c_bar_hat == c) & (g_mat[:, c] > 0)
        if mr.any():
            w_C[mr, c] = P_bar[mr, c] * (g_mat[mr, c] / (1.0 + g_mat[mr, c]))
    out_dict = dict(
        c0_hat=c0_hat, c_bar_hat=c_bar_hat, q_R=q_R, P_bar=P_bar, tau_b=tau_b,
        bridges=bridges, eta=eta_dict, w_C=w_C, w_B=w_B,
        alpha0_stats={c: 0.0 for c in range(1, N + 1)},
    )
    return p_sp, w_sp, role_sp, out_dict


@torch.no_grad()
def run_gfsvl_plus_export(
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
):
    """Strictly enhanced GFS-VL+: applies the exact same 10 dual-space base prototypes to mask base regions,
    then runs official per-room GFS-VL (PS 0.6 with multi-proto max + AI 0.9) on non-base regions."""
    device = z3_u.device
    R = z3_u.shape[0]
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

    sv_u = torch.cat([(zj_u @ pj_bg.T) / tau_vis, score_fg_attn_glob(zj_u, pj_fg, sb_j, tau=tau_vis, tau_p=tau_vis)], dim=1)
    st_u = torch.cat([zvl_u @ T_b.T, zvl_u @ T_n.T], dim=1)
    scale_t = float(
        (sv_u - sv_u.mean(dim=1, keepdim=True))[valid_sp].std().item()
        / max(1e-6, (st_u - st_u.mean(dim=1, keepdim=True))[valid_sp].std().item())
    )
    st_m = (st_u - st_u.mean(dim=1, keepdim=True)) * scale_t + sv_u.mean(dim=1, keepdim=True)
    s20 = (1.0 - alpha_txt) * sv_u + alpha_txt * st_m
    s0 = torch.cat([torch.logsumexp(s20[:, :B], dim=1, keepdim=True), s20[:, B:]], dim=1)
    q_R = F.softmax(s0, dim=1)
    is_base = q_R.argmax(dim=1) == 0

    vlm_nv = (zvl_u @ T_n.T).argmax(dim=1) + 1
    p_sp = np.full(R, -1, dtype=np.int8)
    val_np = valid_sp.detach().cpu().numpy()
    is_base_np = is_base.detach().cpu().numpy()
    q0_np = q_R[:, 0].detach().cpu().numpy()

    for i in range(len(offs) - 1):
        st, ed = offs[i], offs[i + 1]
        if ed <= st:
            continue
        zv_r = zvl_u[st:ed]
        vn_r = vlm_nv[st:ed]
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
            sim_ps = float((f_mean @ sbvl_fg[c - 1].T).max().item())
            if sim_ps >= ps_th:
                room_pred[mc] = c
                room_protos[c - 1] = f_mean
        unc = nb_r & (room_pred < 0)
        if unc.any():
            sim_ai = zv_r[unc] @ room_protos.T
            mx_v, mx_i = sim_ai.max(dim=1)
            fill = mx_v >= ai_th
            if fill.any():
                unc_idx = torch.nonzero(unc, as_tuple=False).squeeze(-1)
                room_pred[unc_idx[fill]] = mx_i[fill] + 1
        p_sp[st:ed] = room_pred.detach().cpu().numpy().astype(np.int8)

    w_sp = (p_sp > 0).astype(np.float32)
    role_sp = np.where(p_sp > 0, np.int8(1), np.int8(-1))
    if bg_ratio != 0.0:
        bg_cand = np.nonzero(val_np & is_base_np & (p_sp < 0))[0]
        if bg_cand.size > 0:
            if bg_ratio < 0.0:
                sel_bg = bg_cand
            else:
                fg_vol = int(sp_vox_sizes[p_sp > 0].sum())
                target_bg_vol = int(round(bg_ratio * fg_vol))
                ord_bg = bg_cand[np.argsort(-q0_np[bg_cand])]
                csum = np.cumsum(sp_vox_sizes[ord_bg])
                k_bg = int(np.searchsorted(csum, target_bg_vol)) + 1
                sel_bg = ord_bg[:min(k_bg, ord_bg.size)] if target_bg_vol > 0 else np.zeros((0,), dtype=np.int64)
            if sel_bg.size > 0:
                p_sp[sel_bg] = np.int8(0)
                w_sp[sel_bg] = np.float32(1.0)
                role_sp[sel_bg] = np.int8(0)
    return p_sp, w_sp, role_sp


def export_p0_raw_bank(res: dict, valid_sp: torch.Tensor, sp_vox_sizes: np.ndarray):
    """Export no-bridge baseline P0_raw_atg with identical 1:1 FG-BG equal-volume sampling."""
    c0_np = res["c0_hat"].detach().cpu().numpy()
    q_np = res["q_R"].detach().cpu().numpy()
    val_np = valid_sp.detach().cpu().numpy()
    R = c0_np.shape[0]
    p_sp = np.full(R, -1, dtype=np.int8)
    w_sp = np.zeros(R, dtype=np.float32)

    fg_m = val_np & (c0_np > 0)
    if fg_m.any():
        p_sp[fg_m] = c0_np[fg_m].astype(np.int8)
        w_sp[fg_m] = np.clip(q_np[fg_m, c0_np[fg_m]], 0.5, 1.0).astype(np.float32)

    cand = np.nonzero(val_np & (c0_np == 0))[0]
    n_fg_vox = int(sp_vox_sizes[p_sp > 0].sum())
    if cand.size > 0 and n_fg_vox > 0:
        order = cand[np.argsort(q_np[cand, 0])[::-1]]
        k_match = int(np.searchsorted(np.cumsum(sp_vox_sizes[order]), n_fg_vox)) + 1
        sel_bg = order[:min(k_match, order.size)]
        p_sp[sel_bg] = 0
        w_sp[sel_bg] = np.clip(q_np[sel_bg, 0], 0.5, 1.0).astype(np.float32)
    return p_sp, w_sp


def export_ocsb_tiered_bank(res: dict, valid_sp: torch.Tensor, num_novel: int, sp_vox_sizes: np.ndarray):
    """Export counterfactual-bridged bank with reliability-separated weights and 1:1 FG-BG volume."""
    c0_np = res["c0_hat"].detach().cpu().numpy()
    cb_np = res["c_bar_hat"].detach().cpu().numpy()
    P_bar = res["P_bar"].detach().cpu().numpy()
    val_np = valid_sp.detach().cpu().numpy()
    w_C_np = res["w_C"].detach().cpu().numpy()
    R = c0_np.shape[0]
    p_sp = np.full(R, -1, dtype=np.int8)
    w_sp = np.zeros(R, dtype=np.float32)

    w_C_nv = w_C_np[:, 1:]
    c_rec_val = w_C_nv.max(axis=1)
    c_rec_cls = w_C_nv.argmax(axis=1) + 1
    m_rec = val_np & (c_rec_val > 0)

    # 1. Validated medium-conf (c0_hat == c): high purity -> q75 normalized into [0.5, 1.0]
    #    Omitted flipped (c0_hat != c): lower purity -> preserve raw gentle Eq (12) w_C (no inflation!)
    for c in range(1, num_novel + 1):
        mc_med = m_rec & (c_rec_cls == c) & (c0_np == c)
        if mc_med.any():
            wc = c_rec_val[mc_med]
            ref = float(np.percentile(wc, 75))
            p_sp[mc_med] = np.int8(c)
            w_sp[mc_med] = np.clip(wc / max(ref, 1e-8), 0.5, 1.0).astype(np.float32)

        mc_omit = m_rec & (c_rec_cls == c) & (c0_np != c)
        if mc_omit.any():
            p_sp[mc_omit] = np.int8(c)
            w_sp[mc_omit] = np.clip(c_rec_val[mc_omit], 0.05, 0.5).astype(np.float32)

    # 2. Validated Bridges B (Eq 13 > 0): high purity -> q75 normalized into [0.5, 1.0]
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
        p_sp[b_idx[keep]] = np.int8(c)
        w_sp[b_idx[keep]] = np.clip(wb_pos / max(ref_b, 1e-8), 0.5, 1.0).astype(np.float32)

    # 3. Threshold-free 1:1 FG-BG equal-volume background sampling
    cand = np.nonzero(val_np & (c0_np == 0) & (cb_np == 0) & (p_sp < 0))[0]
    n_fg_vox = int(sp_vox_sizes[p_sp > 0].sum())
    if cand.size > 0 and n_fg_vox > 0:
        order = cand[np.argsort(P_bar[cand, 0])[::-1]]
        k_match = int(np.searchsorted(np.cumsum(sp_vox_sizes[order]), n_fg_vox)) + 1
        sel_bg = order[:min(k_match, order.size)]
        p_sp[sel_bg] = 0
        w_sp[sel_bg] = np.clip(P_bar[sel_bg, 0], 0.5, 1.0).astype(np.float32)

    return p_sp, w_sp


def eval_bank_metrics(p_sp: np.ndarray, w_sp: np.ndarray, u_list: list, offsets: list):
    tp = np.zeros(11, dtype=np.int64)
    fp = np.zeros(11, dtype=np.int64)
    gt = np.zeros(11, dtype=np.int64)
    bg_ok = bg_tot = bg_gt = 0
    for i, it in enumerate(u_list):
        vp = p_sp[offsets[i]:offsets[i + 1]][it["v_sp"]]
        vg = it["v_gt"]
        kn = vg >= 0
        bg_gt += int((vg == 0).sum())
        bg_tot += int((vp == 0).sum())
        bg_ok += int(((vp == 0) & (vg == 0)).sum())
        for c in range(1, 11):
            gt[c] += int((vg == c).sum())
            tp[c] += int(((vp == c) & (vg == c)).sum())
            fp[c] += int(((vp == c) & kn & (vg != c)).sum())
    P = 100.0 * tp[1:].sum() / max((tp[1:] + fp[1:]).sum(), 1)
    R = 100.0 * tp[1:].sum() / max(gt[1:].sum(), 1)
    F1 = 2 * P * R / max(P + R, 1e-6)
    miou = float(np.mean([100.0 * tp[c] / max(gt[c] + fp[c], 1) for c in range(1, 11)]))
    bgp = 100.0 * bg_ok / max(bg_tot, 1)
    bgpct = 100.0 * bg_tot / max(bg_gt, 1)
    fg_w = float(w_sp[p_sp > 0].mean()) if (p_sp > 0).any() else 0.0
    bg_w = float(w_sp[p_sp == 0].mean()) if (p_sp == 0).any() else 0.0
    return dict(prec=round(P, 2), rec=round(R, 2), f1=round(F1, 2), miou_u=round(miou, 2),
                bg_prec=round(bgp, 2), bg_pass=round(bgpct, 2), w_fg=round(fg_w, 3), w_bg=round(bg_w, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, choices=[0, 1])
    ap.add_argument("--shot", type=int, required=True, choices=[1, 5])
    ap.add_argument("--split-id", type=int, default=0)
    ap.add_argument("--prep-dir", default="/nas_data/jh_ws_ss/exp/ocsb_v2_ablate")
    ap.add_argument("--full-cache", default="/nas_data/jh_ws_ss/data/ws_ss_cache_s1_full")
    ap.add_argument("--splits-dir", default="/6TB/jh/ws_local/code/3D_OCSB_v2/ws_ss_fs3d/splits_s1")
    ap.add_argument("--out-dir", default="/nas_data/jh_ws_ss/data/ws_ss_pseudo_mp_ablate")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda:0")
    ck = torch.load(os.path.join(args.prep_dir, f"prep_f{args.fold}_dec0_dec2.pt"), map_location="cpu", weights_only=False)
    P10 = ck["P_base10"].to(device)
    sp_cache = ck["sp_cache"]
    u_map = ck["u_light_map"]

    cfg = json.load(open(os.path.join(args.splits_dir, f"scannet20_s1_f{args.fold}_k{args.shot}.json"), "r", encoding="utf-8"))
    sp_obj = cfg["splits"][args.split_id]
    u_scans = sp_obj["unlabeled_all_scans"]
    num_novel = len(cfg["novel_ids"])

    sup_sc_set = sorted(set(it["scene_id"] for it in sp_obj["support"]))
    with ThreadPoolExecutor(max_workers=4) as ex:
        sup_mem = dict(ex.map(
            load_adapt_scene,
            [(sc, os.path.join(args.full_cache, f"f{args.fold}"), cfg["novel_ids"], "dec0_dec2") for sc in sup_sc_set],
        ))
    p_glob, sub_banks = build_clean_support_multiprotos(sp_obj["support"], sup_mem, num_novel, args.shot, device)
    neg = {c: v.to(device) for c, v in ck["sup_pack"][args.shot]["neg_controls"].items()}

    z_l, v_l, u_l, offs = [], [], [], [0]
    for sc in u_scans:
        zs, vs = sp_cache[sc]
        z_l.append(zs)
        v_l.append(vs)
        it = u_map[sc]
        u_l.append(it)
        offs.append(offs[-1] + int(it["n_sp"]))
    z_u = torch.cat(z_l, dim=0).to(device)
    val_u = torch.cat(v_l, dim=0).to(device)
    sp_vox = np.concatenate([np.bincount(it["v_sp"], minlength=int(it["n_sp"])) for it in u_l], axis=0)

    res = run_ocsb_nodz_atg(z_u, val_u, p_glob, sub_banks, P10, neg)
    p0_sp, w0_sp = export_p0_raw_bank(res, val_u, sp_vox)
    oc_sp, woc_sp = export_ocsb_tiered_bank(res, val_u, num_novel, sp_vox)

    os.makedirs(args.out_dir, exist_ok=True)
    for tag, ps, ws in [("p0_raw_atg", p0_sp, w0_sp), ("ocsb_nodz_atg", oc_sp, woc_sp)]:
        out_npz = os.path.join(args.out_dir, f"f{args.fold}_dec0_dec2_k{args.shot}_sp{args.split_id}_{tag}.npz")
        preds_vox = {
            sc: (ps[offs[i]:offs[i + 1]][u_l[i]["v_sp"]], ws[offs[i]:offs[i + 1]][u_l[i]["v_sp"]])
            for i, sc in enumerate(u_scans)
        }
        save_bank(out_npz, preds_vox)
        m = eval_bank_metrics(ps, ws, u_l, offs)
        print(
            f"[EXPORT F{args.fold} k{args.shot} {tag:14s}] "
            f"All={m['prec']:4.1f}/{m['rec']:4.1f} F1={m['f1']:4.1f} mIoU_U={m['miou_u']:4.1f} "
            f"Bg={m['bg_prec']:4.1f}({m['bg_pass']:4.1f}%) w={m['w_fg']:.2f}/{m['w_bg']:.2f} ({time.time()-t0:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
