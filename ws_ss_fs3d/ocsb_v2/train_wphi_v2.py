"""3D-OCSB v2 Base-Only Episodic Meta-Training of W_phi (40% D_base only, zero leakage).

Upgrades v1 W_phi meta-training to match 3D-OCSB v2 exactly:
  1. Layer-Balanced Residual Projection (BalancedResidualProjection):
       - For dec0 (64d): standard 64x64 zero-init residual projection.
       - For dec0_dec2 (192d = 64 + 128): independent 64x64 + 128x128 zero-init residual
         projections with per-layer L2 normalization before concatenation, strictly preserving
         1:1 (0.707:0.707) dec0:dec2 energy balance so base-class training cannot suppress dec2.
  2. Multi-Prototype Background (5 individual bg base prototypes per 5-way episode):
       s0_bg = logsumexp_{b in BG_5}(z^T p_b / tau), matching v2's unified Softmax.
  3. Parameter-Free Decision-Boundary Counterfactual Negative BCE Risk (Top-32, zero lambda_eta)
     and Local Top-16 Bridge Aggregation inside differentiable OASB+CSR.
"""

import os
import sys
import json
import time
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_BASE = os.environ.get("WS_BASE_DIR", "/nas_data/jh_ws_ss")
sys.path.insert(0, os.path.join(_BASE, "code/3D_OCSB_v2"))

from ws_ss_fs3d.ocsb_v1.train_wphi_base import (
    room_prefix,
    load_base_scene,
    map_episode_labels,
    make_support_1shot_labels,
)
from ws_ss_fs3d.ocsb_v1.ocsb_core import (
    project_voxels,
    pool_superpoints_eq1,
    compute_support_prototypes_eq2,
    build_support_negative_controls_eq8,
    build_class_memory_eq14,
)


class BalancedResidualProjection(nn.Module):
    """Layer-balanced residual projection preserving exact 1:1 dec0/dec2 energy on 192d."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        if dim == 192:
            self.proj0 = nn.Linear(64, 64, bias=False)
            self.proj2 = nn.Linear(128, 128, bias=False)
            nn.init.zeros_(self.proj0.weight)
            nn.init.zeros_(self.proj2.weight)
        else:
            self.proj = nn.Linear(dim, dim, bias=False)
            nn.init.zeros_(self.proj.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.dim == 192:
            f0 = F.normalize(h[:, :64], dim=-1)
            f2 = F.normalize(h[:, 64:], dim=-1)
            z0 = F.normalize(f0 + self.proj0(f0), dim=-1)
            z2 = F.normalize(f2 + self.proj2(f2), dim=-1)
            return F.normalize(torch.cat([z0, z2], dim=-1), dim=-1)
        f = F.normalize(h, dim=-1)
        return F.normalize(f + self.proj(f), dim=-1)

    def weight_norm(self) -> float:
        if self.dim == 192:
            return float((self.proj0.weight.detach().norm() ** 2 + self.proj2.weight.detach().norm() ** 2).sqrt().item())
        return float(self.proj.weight.detach().norm().item())


def compute_bg_base_protos(z_sup_list, v_base_list, bg_base_indices, device):
    """Extract individual prototypes for each of the 5 background base classes in the episode."""
    D = z_sup_list[0].shape[1]
    protos = []
    for b_idx in bg_base_indices:
        parts = [z[vb == b_idx] for z, vb in zip(z_sup_list, v_base_list) if (vb == b_idx).any()]
        if parts:
            protos.append(F.normalize(torch.cat(parts, dim=0).mean(dim=0), dim=-1))
    if not protos:
        return torch.zeros((1, D), dtype=torch.float32, device=device)
    return torch.stack(protos, dim=0)


def run_v2_differentiable(
    z_sp: torch.Tensor,
    valid_sp: torch.Tensor,
    p_fg: torch.Tensor,
    p_bg_bank: torch.Tensor,
    q_R: torch.Tensor,
    c0_hat: torch.Tensor,
    bridges: dict,
    neg_controls: dict,
    tau: float = 0.15,
    kappa: float = 1.0,
    top_k_neg: int = 32,
    top_k_bridge: int = 16,
):
    """Differentiable 3D-OCSB v2 forward pass for episodic W_phi meta-training."""
    R = z_sp.shape[0]
    N = p_fg.shape[0]
    device = z_sp.device

    s0_bg = torch.logsumexp((z_sp @ p_bg_bank.T) / tau, dim=1)
    s_fg = (z_sp @ p_fg.T) / tau
    s0 = torch.cat([s0_bg.unsqueeze(1), s_fg], dim=1)

    s_bar_cols = [s0[:, 0]]
    g_cols = [torch.zeros((R,), dtype=z_sp.dtype, device=device)]
    v_max_cols = [torch.full((R,), -1e4, dtype=z_sp.dtype, device=device)]
    eta_dict = {}
    is_bridge = torch.zeros((R, N + 1), dtype=torch.bool, device=device)

    for c in range(1, N + 1):
        b_idx = bridges[c]
        Mb = b_idx.numel()
        if Mb == 0:
            s_bar_cols.append(s0[:, c])
            g_cols.append(torch.zeros((R,), dtype=z_sp.dtype, device=device))
            v_max_cols.append(torch.full((R,), -1e4, dtype=z_sp.dtype, device=device))
            eta_dict[c] = torch.zeros((0,), dtype=z_sp.dtype, device=device)
            continue
        is_bridge[b_idx, c] = True
        z_B = z_sp[b_idx]
        q_B = q_R[b_idx, c].clamp_min(1e-6)
        log_qB, log_1pqB = torch.log(q_B), torch.log1p(q_B)

        z_D = neg_controls[c]
        Md = z_D.shape[0]
        if Md > 0:
            sD_bg = torch.logsumexp((z_D @ p_bg_bank.T) / tau, dim=1)
            sD_fg = (z_D @ p_fg.T) / tau
            sD_all = torch.cat([sD_bg.unsqueeze(1), sD_fg], dim=1)
            mask_nc = torch.ones((N + 1,), dtype=torch.bool, device=device)
            mask_nc[c] = False
            sD_neg = sD_all[:, mask_nc].max(dim=1).values
            base_nll = F.softplus(sD_all[:, c] - sD_neg)
            sim_BD = (z_B @ z_D.T) / tau
            s0_Dc = sD_all[:, c]
            sB_Dc = torch.logaddexp(s0_Dc.unsqueeze(0), log_qB.unsqueeze(1) + sim_BD) - log_1pqB.unsqueeze(1)
            err_BD = F.relu(F.softplus(sB_Dc - sD_neg.unsqueeze(0)) - base_nll.unsqueeze(0))
            k_eff = min(top_k_neg, Md)
            eta_B = torch.topk(err_BD, k=k_eff, dim=1).values.mean(dim=1)
        else:
            eta_B = torch.zeros((Mb,), dtype=z_sp.dtype, device=device)
        eta_dict[c] = eta_B

        sim_BC = (z_B @ z_sp.T) / tau
        s0_Cr = s0[:, c]
        sB_C = torch.logaddexp(s0_Cr.unsqueeze(0), log_qB.unsqueeze(1) + sim_BC) - log_1pqB.unsqueeze(1)
        delta_BC = sB_C - s0_Cr.unsqueeze(0)
        V_raw = delta_BC - eta_B.unsqueeze(1)
        # Mask self B=C cleanly without in-place autograd violation
        self_mask = torch.zeros((Mb, R), dtype=torch.bool, device=device)
        self_mask[torch.arange(Mb, device=device), b_idx] = True
        V_masked = V_raw.masked_fill(self_mask, -1e4)
        v_max_cols.append(V_masked.max(dim=0).values)
        V_pos = F.relu(V_raw).masked_fill(self_mask, 0.0)

        if top_k_bridge > 0 and Mb > top_k_bridge:
            tk_v, tk_i = torch.topk(V_pos, k=top_k_bridge, dim=0)
            tk_d = torch.gather(delta_BC, 0, tk_i)
            alp = tk_v / (kappa + tk_v.sum(dim=0, keepdim=True))
            s_bar_c = s0_Cr + (alp * tk_d).sum(dim=0)
            g_c = (alp * tk_v).sum(dim=0)
        else:
            alp = V_pos / (kappa + V_pos.sum(dim=0, keepdim=True))
            s_bar_c = s0_Cr + (alp * delta_BC).sum(dim=0)
            g_c = (alp * V_pos).sum(dim=0)
        s_bar_cols.append(s_bar_c)
        g_cols.append(g_c)

    s_bar = torch.stack(s_bar_cols, dim=1)
    g_mat = torch.stack(g_cols, dim=1)
    v_max = torch.stack(v_max_cols, dim=1)
    P_bar = F.softmax(s_bar, dim=1)
    c_bar_hat = s_bar.argmax(dim=1)

    w_C_cols = [torch.zeros((R,), dtype=z_sp.dtype, device=device)]
    for c in range(1, N + 1):
        mr = valid_sp & (~is_bridge[:, c]) & (c0_hat != c) & (c_bar_hat == c) & (g_mat[:, c] > 0)
        gc = g_mat[:, c]
        wc = torch.where(mr, P_bar[:, c] * (gc / (1.0 + gc)), torch.zeros_like(gc))
        w_C_cols.append(wc)
    w_C = torch.stack(w_C_cols, dim=1)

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
        sim_BC = (z_B @ z_sp[rec_idx].T) / tau
        s0_Cr = s0[rec_idx, c]
        sB_C = torch.logaddexp(s0_Cr.unsqueeze(0), torch.log(q_B).unsqueeze(1) + sim_BC) - torch.log1p(q_B).unsqueeze(1)
        V_pos = F.relu((sB_C - s0_Cr.unsqueeze(0)) - eta_dict[c].unsqueeze(1))
        if top_k_bridge > 0 and Mb > top_k_bridge:
            tk_v, tk_i = torch.topk(V_pos, k=top_k_bridge, dim=0)
            alp = tk_v / (kappa + tk_v.sum(dim=0, keepdim=True))
            w_sub = w_C[rec_idx, c].unsqueeze(0)
            num_B = torch.zeros((Mb,), dtype=z_sp.dtype, device=device)
            num_B = num_B.scatter_add(0, tk_i.reshape(-1), (alp * w_sub).reshape(-1))
        else:
            alp = V_pos / (kappa + V_pos.sum(dim=0, keepdim=True))
            num_B = (alp * w_C[rec_idx, c].unsqueeze(0)).sum(dim=1)
        w_B[c] = q_B * (num_B / (w_C[rec_idx, c].sum() + 1e-6))

    return dict(s_bar=s_bar, v_max=v_max, w_C=w_C, w_B=w_B)


def score_query_v2(z_q, p_fg, p_bg_bank, mem, tau=0.15):
    s0_bg = torch.logsumexp((z_q @ p_bg_bank.T) / tau, dim=1)
    s_fg = (z_q @ p_fg.T) / tau
    cols = [s0_bg]
    for c in range(1, p_fg.shape[0] + 1):
        z_M, w_M = mem[c]
        if w_M.numel() == 0:
            cols.append(s_fg[:, c - 1])
        else:
            lse_M = torch.logsumexp(torch.log(w_M.clamp_min(1e-8)).unsqueeze(0) + (z_q @ z_M.T) / tau, dim=1)
            cols.append(torch.logaddexp(s_fg[:, c - 1], lse_M) - torch.log1p(w_M.sum()))
    return torch.stack(cols, dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-json", required=True)
    ap.add_argument("--dbase-json", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--layer", default="dec0", choices=["dec0", "dec0_dec2"])
    ap.add_argument("--tau", type=float, default=0.15)
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--u-rooms", type=int, default=10)
    ap.add_argument("--q-rooms", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=2e-2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    cfg = json.load(open(args.split_json, "r", encoding="utf-8"))
    novel_ids = set(cfg["novel_ids"])
    base_ids = [i for i in range(20) if i not in novel_ids]
    dbase_obj = json.load(open(args.dbase_json, "r", encoding="utf-8"))
    dbase_scans = dbase_obj["d_base_scans"] if "d_base_scans" in dbase_obj else dbase_obj["d_base_rooms"]

    adapt_prefixes = set(room_prefix(sc) for sc in cfg["splits"][0]["unlabeled_all_scans"])
    for it in cfg["splits"][0]["support"]:
        adapt_prefixes.add(room_prefix(it["scene_id"]))
    val_prefixes = set(room_prefix(sc) for sc in cfg["query_val_scenes"])

    if len(dbase_scans) < 300 and "_" not in dbase_scans[0]:
        allowed_pref = set(dbase_scans)
        all_train = sorted(f[:-4] for f in os.listdir(os.path.join(args.cache_dir, "train")) if f.endswith(".npz"))
        dbase_scans = [sc for sc in all_train if room_prefix(sc) in allowed_pref]

    dbase_prefixes = set(room_prefix(sc) for sc in dbase_scans)
    assert len(dbase_prefixes & adapt_prefixes) == 0 and len(dbase_prefixes & val_prefixes) == 0

    tasks = [(sc, args.cache_dir, base_ids, args.layer) for sc in dbase_scans]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        scenes = list(ex.map(load_base_scene, tasks))
    D = scenes[0]["h_vox"].shape[1]
    print(f"[WPHI_V2] Loaded {len(scenes)} D_base scenes (D={D}) in {time.time()-t0:.1f}s", flush=True)

    by_base_cls = {b: [] for b in range(10)}
    for idx, sc in enumerate(scenes):
        for b in sc["present_base"]:
            by_base_cls[b].append(idx)

    all_prefs = sorted(dbase_prefixes)
    perm_p = np.random.default_rng(123).permutation(len(all_prefs))
    val_pref_set = set(all_prefs[i] for i in perm_p[:max(1, len(all_prefs) // 5)])
    train_indices = [i for i, s in enumerate(scenes) if s["prefix"] not in val_pref_set]

    proj = BalancedResidualProjection(D).to(device)
    opt = torch.optim.AdamW(proj.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.episodes, eta_min=args.lr * 0.05)

    N_ep = 5
    num_cls_ep = N_ep + 1
    history = []

    for ep in range(1, args.episodes + 1):
        proj.train()
        fg_bases = [int(x) for x in rng.choice(10, size=N_ep, replace=False)]
        bg_bases = [b for b in range(10) if b not in fg_bases]

        used_prefs = set()
        s_indices = []
        ok_ep = True
        for b in fg_bases:
            cands = [i for i in by_base_cls[b] if scenes[i]["prefix"] not in val_pref_set and scenes[i]["prefix"] not in used_prefs]
            if not cands:
                ok_ep = False
                break
            ch = cands[int(rng.integers(0, len(cands)))]
            s_indices.append(ch)
            used_prefs.add(scenes[ch]["prefix"])
        if not ok_ep:
            continue

        rem = [i for i in train_indices if scenes[i]["prefix"] not in used_prefs]
        if len(rem) < args.u_rooms + args.q_rooms:
            continue
        rng.shuffle(rem)
        u_indices, q_indices = [], []
        for idx in rem:
            pf = scenes[idx]["prefix"]
            if pf in used_prefs:
                continue
            if len(u_indices) < args.u_rooms:
                u_indices.append(idx); used_prefs.add(pf)
            elif len(q_indices) < args.q_rooms:
                q_indices.append(idx); used_prefs.add(pf)
            else:
                break
        if len(u_indices) < args.u_rooms or len(q_indices) < args.q_rooms:
            continue

        z_sup_f, z_sup_p, y_sup_t, vb_sup_t, r_sup_t, vsp_sup_t, nsp_sup = [], [], [], [], [], [], []
        for ep_c, (b_idx, sc_i) in enumerate(zip(fg_bases, s_indices), start=1):
            sc = scenes[sc_i]
            h_t = torch.from_numpy(sc["h_vox"].astype(np.float32)).to(device)
            with torch.no_grad():
                zf = project_voxels(h_t, None)
            zp = proj(h_t)
            y_s = make_support_1shot_labels(sc, b_idx, ep_c, fg_bases, rng)
            z_sup_f.append(zf); z_sup_p.append(zp)
            y_sup_t.append(torch.from_numpy(y_s).to(device))
            vb_sup_t.append(torch.from_numpy(sc["v_base"].astype(np.int64)).to(device))
            r_sup_t.append(torch.from_numpy(sc["v_raw"].astype(np.int64)).to(device))
            vsp_sup_t.append(torch.from_numpy(sc["v_sp"].astype(np.int64)).to(device))
            nsp_sup.append(sc["n_sp"])

        with torch.no_grad():
            p_fg_f = compute_support_prototypes_eq2(z_sup_f, y_sup_t, num_cls_ep, device)[1:]
            p_bg_f = compute_bg_base_protos(z_sup_f, vb_sup_t, bg_bases, device)
            neg_f = build_support_negative_controls_eq8(z_sup_f, y_sup_t, r_sup_t, vsp_sup_t, nsp_sup, N_ep, 5)
        p_fg = compute_support_prototypes_eq2(z_sup_p, y_sup_t, num_cls_ep, device)[1:]
        p_bg = compute_bg_base_protos(z_sup_p, vb_sup_t, bg_bases, device)
        neg_p = build_support_negative_controls_eq8(z_sup_p, y_sup_t, r_sup_t, vsp_sup_t, nsp_sup, N_ep, 5)

        z_sp_f_l, z_sp_p_l, val_l, y_dist_l = [], [], [], []
        for sc_i in u_indices:
            sc = scenes[sc_i]
            h_t = torch.from_numpy(sc["h_vox"].astype(np.float32)).to(device)
            v_sp_t = torch.from_numpy(sc["v_sp"].astype(np.int64)).to(device)
            with torch.no_grad():
                zsf, val_sp, _ = pool_superpoints_eq1(project_voxels(h_t, None), v_sp_t, sc["n_sp"])
            zsp, _, _ = pool_superpoints_eq1(proj(h_t), v_sp_t, sc["n_sp"])
            z_sp_f_l.append(zsf); z_sp_p_l.append(zsp); val_l.append(val_sp)
            y_u = map_episode_labels(sc["v_base"], fg_bases)
            y_dist = np.zeros((sc["n_sp"], num_cls_ep), dtype=np.float32)
            mv = y_u >= 0
            if mv.any():
                np.add.at(y_dist, (sc["v_sp"][mv], y_u[mv]), 1.0)
            y_dist_l.append(y_dist)

        z_sp_f = torch.cat(z_sp_f_l, dim=0)
        z_sp_p = torch.cat(z_sp_p_l, dim=0)
        valid_sp = torch.cat(val_l, dim=0)
        y_cnt = np.concatenate(y_dist_l, axis=0)
        y_tot = y_cnt.sum(axis=1)
        has_gt = torch.from_numpy(y_tot > 0).to(device) & valid_sp
        y_dist_t = torch.from_numpy(y_cnt / np.maximum(y_tot[:, None], 1.0)).to(device)
        c_star = y_dist_t.argmax(dim=-1)

        # Strictly frozen P_0 using v2 unified Softmax + prob-quantile admission
        with torch.no_grad():
            s0_f_bg = torch.logsumexp((z_sp_f @ p_bg_f.T) / args.tau, dim=1)
            s0_f = torch.cat([s0_f_bg.unsqueeze(1), (z_sp_f @ p_fg_f.T) / args.tau], dim=1)
            q_R = F.softmax(s0_f, dim=1)
            c0_hat = q_R.argmax(dim=-1)
            tb = torch.full((N_ep,), 0.50, device=device)
            for c in range(1, N_ep + 1):
                zd = neg_f[c]
                if zd.shape[0] > 0:
                    sd_all = torch.cat([torch.logsumexp((zd @ p_bg_f.T) / args.tau, dim=1).unsqueeze(1), (zd @ p_fg_f.T) / args.tau], dim=1)
                    tb[c - 1] = torch.quantile(F.softmax(sd_all, dim=1)[:, c], 0.995)
            best_fg = (q_R[:, 1:] / tb.clamp_min(1e-4).unsqueeze(0)).argmax(dim=1)
            bridges = {}
            for c in range(1, N_ep + 1):
                idx = torch.nonzero(valid_sp & (best_fg == (c - 1)) & (q_R[:, c] >= tb[c - 1]), as_tuple=False).squeeze(-1)
                if idx.numel() > 256:
                    ord_i = torch.argsort(q_R[idx, c])
                    idx = idx[ord_i][torch.linspace(0, idx.numel() - 1, steps=256, device=device).long()]
                bridges[c] = idx

        res = run_v2_differentiable(z_sp_p, valid_sp, p_fg, p_bg, q_R, c0_hat, bridges, neg_p, tau=args.tau)

        log_P_bar = F.log_softmax(res["s_bar"], dim=-1)
        is_omit = has_gt & (c_star > 0) & (c0_hat != c_star)
        omega_R = 1.0 + 2.0 * is_omit.float()
        ce_sp = -(y_dist_t * log_P_bar).sum(dim=-1)
        L_omit = (omega_R[has_gt] * ce_sp[has_gt]).mean() if has_gt.any() else (z_sp_p.sum() * 0.0)

        sel_losses = []
        v_max = res["v_max"]
        for c in range(1, N_ep + 1):
            if bridges[c].numel() == 0:
                continue
            pm = has_gt & (c_star == c) & (c0_hat != c)
            dm = has_gt & (c_star != c)
            if not pm.any() or not dm.any():
                continue
            vp = v_max[pm, c]
            vn = v_max[dm, c]
            kh = min(int(vn.numel()), max(32, 4 * int(vp.numel())))
            sel_losses.append(F.softplus(-vp).mean() + F.softplus(torch.topk(vn, k=kh).values).mean())
        L_select = torch.stack(sel_losses).mean() if sel_losses else (z_sp_p.sum() * 0.0)

        mem = build_class_memory_eq14(z_sp_p, bridges, res["w_B"], res["w_C"], N_ep, top_m=64)
        q_ce = []
        for sc_i in q_indices:
            sc = scenes[sc_i]
            yq_np = map_episode_labels(sc["v_base"], fg_bases)
            mq = yq_np >= 0
            if not mq.any():
                continue
            hq = torch.from_numpy(sc["h_vox"][mq].astype(np.float32)).to(device)
            yq = torch.from_numpy(yq_np[mq]).to(device)
            if hq.shape[0] > 16384:
                sel = torch.randperm(hq.shape[0], device=device)[:16384]
                hq, yq = hq[sel], yq[sel]
            zq = proj(hq)
            q_ce.append(F.cross_entropy(score_query_v2(zq, p_fg, p_bg, mem, tau=args.tau), yq))
        L_seg = torch.stack(q_ce).mean() if q_ce else (z_sp_p.sum() * 0.0)

        loss = L_seg + 1.0 * L_omit + 0.5 * L_select
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(proj.parameters(), 2.0)
        opt.step()
        sched.step()

        if ep % 100 == 0 or ep == 1:
            wn = proj.weight_norm()
            history.append(dict(ep=ep, loss=round(float(loss.item()), 4), seg=round(float(L_seg.item()), 4), omit=round(float(L_omit.item()), 4), sel=round(float(L_select.item()), 4), w_norm=round(wn, 4)))
            print(f"  [ep {ep:3d}/{args.episodes}] loss={loss.item():.3f} (seg={L_seg.item():.3f} omit={L_omit.item():.3f} sel={L_select.item():.3f}) |W|={wn:.3f} ({time.time()-t0:.0f}s)", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    ck = os.path.join(args.out_dir, f"wphi_v2_{args.layer}.pth")
    torch.save(proj.state_dict(), ck)
    with open(os.path.join(args.out_dir, f"wphi_v2_{args.layer}_log.json"), "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), history=history), f, indent=2)
    print(f"[SAVED] {ck} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
