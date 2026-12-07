"""Counterfactual Transductive Bridging (CTB) in joint [3D, VLM] superpoint space.

Formulates multimodal cross-scene selective bridging as a unified (B + N)-class
transductive optimization problem over unlabeled scenes U:
  1. Natural-distribution soft-target distillation on U weighted by counterfactual risk
     against known base-class surfaces in D_base + mild conditional entropy sharpening.
  2. Class-balanced exact supervision on few-shot support instances S + guaranteed
     support background negative controls, with CLIP text-residual parameterization
     (W_vl = scale * T_0 + dW_vl) to preserve rare-class semantics under 1-shot.
  3. Focal counterfactual hard-negative margin on zero-leakage D_base superpoints
     (zero gradient on already-correct base surfaces; sharp boundary only where
     base surfaces falsely activate novel classes).
  4. Intra-scene feature-gated manifold propagation to turn local discoveries into
     coherent object-level calibrated (B + N)-class soft posteriors.
"""

import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ws_ss_fs3d.methods.prototypes import pool_superpoints_eq1, score_fg_local_global


def load_dbase_vlm_superpoints(
    d_base_rooms: set,
    base_ids: list,
    full_cache_dir: str,
    vlm_pack: dict,
    scannet_train_dir: str,
    max_scans: int = 160,
    device: torch.device = None,
) -> tuple:
    """Loads zero-leakage D_base superpoint VLM features and base class indices (0..B-1)."""
    train_dir = os.path.join(full_cache_dir, "train")
    sp_vlm_map = vlm_pack["sp_vlm"]
    scans = sorted(
        f[:-4] for f in os.listdir(train_dir)
        if f.endswith(".npz") and f[:-4].split("_")[0] in d_base_rooms and f[:-4] in sp_vlm_map
    )
    if len(scans) > max_scans:
        idx = np.linspace(0, len(scans) - 1, num=max_scans).astype(int)
        scans = [scans[i] for i in idx]
    base_lut = {int(b): i for i, b in enumerate(base_ids)}
    num_raw = max(max(base_ids) + 1, 20)

    def _one(sc: str):
        sp_ids = np.load(os.path.join(train_dir, f"{sc}.npz"))["sp_ids"].astype(np.int64)
        raw_seg = np.load(os.path.join(scannet_train_dir, sc, "segment20.npy")).reshape(-1)
        zvl_sp = sp_vlm_map[sc].float()
        n_sp = zvl_sp.shape[0]
        vp = (sp_ids >= 0) & (sp_ids < n_sp) & (raw_seg >= 0) & (raw_seg < num_raw)
        cnts = np.zeros((n_sp, num_raw), dtype=np.int32)
        np.add.at(cnts, (sp_ids[vp], raw_seg[vp]), 1)
        tot = cnts.sum(axis=1)
        maj = cnts.argmax(axis=1)
        pur = cnts.max(axis=1) / np.maximum(1, tot)
        is_b = np.isin(maj, base_ids) & (tot >= 15) & (pur >= 0.85) & (zvl_sp.norm(dim=1).numpy() > 0.1)
        if not is_b.any():
            return None
        return (
            F.normalize(zvl_sp[is_b], dim=-1),
            torch.tensor([base_lut[int(c)] for c in maj[is_b]], dtype=torch.long),
        )

    with ThreadPoolExecutor(max_workers=6) as ex:
        res = [r for r in ex.map(_one, scans) if r is not None]
    zvl_db = torch.cat([r[0] for r in res], dim=0)
    y_db = torch.cat([r[1] for r in res], dim=0)
    if device is not None:
        zvl_db, y_db = zvl_db.to(device), y_db.to(device)
    return zvl_db, y_db


@torch.no_grad()
def collect_support_sp_samples(
    sup_scenes_ordered: list,
    z_sup_l: list,
    y_sup_l: list,
    vsp_sup_l: list,
    nsp_sup_l: list,
    vlm_sp_map: dict,
    num_base: int,
    num_novel: int,
    device: torch.device,
) -> tuple:
    """Pools pure support novel superpoints and strictly uncontaminated BG superpoints (excluding y==-1 ignored novel!)."""
    s3_x, svl_x, s_y, n3_x, nvl_x = [], [], [], [], []
    for sc, zv, yv, vsp, n_sp in zip(sup_scenes_ordered, z_sup_l, y_sup_l, vsp_sup_l, nsp_sup_l):
        z3_sp, val_sp, _ = pool_superpoints_eq1(zv, vsp, n_sp)
        zvl_sp = F.normalize(vlm_sp_map[sc].float().to(device), dim=-1)
        y_np = yv.detach().cpu().numpy()
        vsp_np = vsp.detach().cpu().numpy()
        val_np = val_sp.detach().cpu().numpy()
        valid = (vsp_np >= 0) & (vsp_np < n_sp)
        tot = np.bincount(vsp_np[valid], minlength=n_sp)
        cnt_bg = np.bincount(vsp_np[valid & (y_np == 0)], minlength=n_sp)
        cnt_ign = np.bincount(vsp_np[valid & (y_np < 0)], minlength=n_sp)
        cnt_fg = np.bincount(vsp_np[valid & (y_np > 0)], minlength=n_sp)

        # Strictly guaranteed BG: >=95% labeled BG (0), ZERO foreground (>0), ZERO ignored unselected novel (-1)!
        pure_bg = np.nonzero(val_np & (tot >= 5) & (cnt_ign == 0) & (cnt_fg == 0) & (cnt_bg >= 0.95 * tot))[0]
        if pure_bg.size > 0:
            idx_b = torch.from_numpy(pure_bg).long().to(device)
            n3_x.append(z3_sp[idx_b])
            nvl_x.append(zvl_sp[idx_b])

        for n_idx in range(1, num_novel + 1):
            cnt_c = np.bincount(vsp_np[valid & (y_np == n_idx)], minlength=n_sp)
            pure_c = np.nonzero(val_np & (cnt_c >= 3) & (cnt_c >= 0.5 * tot))[0]
            if pure_c.size == 0:
                pure_c = np.nonzero(val_np & (cnt_c > 0))[0]
            if pure_c.size > 0:
                idx_t = torch.from_numpy(pure_c).long().to(device)
                s3_x.append(z3_sp[idx_t])
                svl_x.append(zvl_sp[idx_t])
                s_y.append(torch.full((pure_c.size,), num_base + n_idx - 1, dtype=torch.long, device=device))

    d3 = z_sup_l[0].shape[1]
    dvl = next(iter(vlm_sp_map.values())).shape[1]
    X3_sup = torch.cat(s3_x, dim=0) if s3_x else torch.zeros((0, d3), device=device)
    Xvl_sup = torch.cat(svl_x, dim=0) if svl_x else torch.zeros((0, dvl), device=device)
    y_sup = torch.cat(s_y, dim=0) if s_y else torch.zeros((0,), dtype=torch.long, device=device)
    X3_neg = torch.cat(n3_x, dim=0) if n3_x else torch.zeros((0, d3), device=device)
    Xvl_neg = torch.cat(nvl_x, dim=0) if nvl_x else torch.zeros((0, dvl), device=device)
    return X3_sup, Xvl_sup, y_sup, X3_neg, Xvl_neg


@torch.no_grad()
def compute_dual_init_scores(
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
    alpha_txt: float = 0.6,
    tau: float = 0.15,
    target_gap_3d: float = None,
    base_3d_shift: float = 0.0,
    sc_t_fixed: float = None,
    return_stats: bool = False,
):
    """Decoupled 3D + VLM multi-prototype visual & variance-matched CLIP text (B + N)-class scorer."""
    s3_b = (z3_u @ P3_bg.T) / tau
    s3_f = score_fg_local_global(z3_u, p3_fg, sb3, tau=tau, tau_p=tau)
    gap_3d = float(s3_b[val_u].mean().item() - s3_f[val_u].mean().item()) if val_u.any() else 0.0
    shift_3d = (gap_3d - float(target_gap_3d)) if (target_gap_3d is not None and val_u.any()) else float(base_3d_shift)
    s3_b_adj = s3_b - shift_3d

    svl_b = (zvl_u @ Pvl_bg.T) / tau
    svl_f = score_fg_local_global(zvl_u, pvl_fg, sbvl, tau=tau, tau_p=tau)
    sv = 0.5 * torch.cat([s3_b_adj, s3_f], dim=1) + 0.5 * torch.cat([svl_b, svl_f], dim=1)
    st = torch.cat([zvl_u @ T_b.T, zvl_u @ T_n.T], dim=1)
    if sc_t_fixed is None:
        sc_t = float(
            (sv - sv.mean(dim=1, keepdim=True))[val_u].std().item()
            / max(1e-6, (st - st.mean(dim=1, keepdim=True))[val_u].std().item())
        )
    else:
        sc_t = float(sc_t_fixed)
    st_m = (st - st.mean(dim=1, keepdim=True)) * sc_t + sv.mean(dim=1, keepdim=True)
    s0 = (1.0 - alpha_txt) * sv + alpha_txt * st_m
    if return_stats:
        return s0, st_m, dict(gap_3d=gap_3d, shift_3d=shift_3d, sc_t=sc_t)
    return s0


@torch.no_grad()
def intra_scene_diffusion(
    probs: torch.Tensor,
    z3_u: torch.Tensor,
    zvl_u: torch.Tensor,
    offs: list,
    k_nn: int = 12,
    alpha: float = 0.55,
    steps: int = 3,
    temp: float = 0.08,
    sim_th: float = 0.55,
) -> torch.Tensor:
    """Feature-gated intra-scene manifold diffusion over superpoint neighborhoods."""
    out = probs.clone()
    for i in range(len(offs) - 1):
        a, b = offs[i], offs[i + 1]
        m = b - a
        if m <= 2:
            continue
        Z = F.normalize(torch.cat([z3_u[a:b], zvl_u[a:b]], dim=1), dim=-1)
        P0 = probs[a:b]
        sim = Z @ Z.T
        sim.fill_diagonal_(-1e9)
        vals, idxs = torch.topk(sim, k=min(k_nn, m - 1), dim=1)
        W = F.softmax(vals / temp, dim=1) * torch.clamp((vals - sim_th) / (1.0 - sim_th), 0.0, 1.0)
        W_sum = W.sum(dim=1, keepdim=True)
        P = P0.clone()
        for _ in range(steps):
            eff_a = alpha * W_sum
            P = (1.0 - eff_a) * P0 + eff_a * (P[idxs] * W.unsqueeze(-1)).sum(dim=1)
        out[a:b] = P
    return out


class CTBHead(nn.Module):
    """Text-residual joint [3D, VLM] Counterfactual Transductive Bridge classifier."""

    def __init__(self, d3: int, dvl: int, n_cls: int, T_init: torch.Tensor, use_mlp: bool = True, hidden: int = 128):
        super().__init__()
        self.head_3d = nn.Linear(d3, n_cls, bias=False)
        self.head_vl = nn.Linear(dvl, n_cls, bias=True)
        nn.init.normal_(self.head_3d.weight, std=0.02)
        nn.init.zeros_(self.head_vl.weight)
        nn.init.zeros_(self.head_vl.bias)
        self.register_buffer("T0", T_init.detach().clone())
        self.scale_t = nn.Parameter(torch.tensor(8.0))
        self.use_mlp = use_mlp
        if use_mlp:
            self.mlp = nn.Sequential(
                nn.Linear(d3 + dvl, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(hidden, n_cls),
            )
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, z3: torch.Tensor, zvl: torch.Tensor) -> torch.Tensor:
        lg = self.head_3d(z3) + self.head_vl(zvl) + self.scale_t * (zvl @ self.T0.T)
        if self.use_mlp:
            lg = lg + self.mlp(torch.cat([z3, zvl], dim=1))
        return lg


def run_ctb_bridging(
    z3_u: torch.Tensor,
    zvl_u: torch.Tensor,
    val_u: torch.Tensor,
    offs: list,
    p3_fg: torch.Tensor,
    sb3: list,
    P3_bg: torch.Tensor,
    pvl_fg: torch.Tensor,
    sbvl: list,
    Pvl_bg: torch.Tensor,
    T_b: torch.Tensor,
    T_n: torch.Tensor,
    X3_sup: torch.Tensor,
    Xvl_sup: torch.Tensor,
    y_sup: torch.Tensor,
    X3_neg: torch.Tensor,
    Xvl_neg: torch.Tensor,
    zvl_db: torch.Tensor,
    y_db: torch.Tensor,
    alpha_txt: float = 0.6,
    temp_init: float = 0.65,
    use_mlp: bool = True,
    use_diff: bool = True,
    w_hard_db: float = 0.8,
    w_sup: float = 0.5,
    w_ent: float = 0.15,
    steps: int = 240,
    lr: float = 0.025,
    shot: int = 1,
    fixed_sim_3d_base: torch.Tensor = None,
) -> tuple:
    """Runs Counterfactual Transductive Bridging and returns calibrated (B+N)-class posteriors + hard pseudo bank."""
    device = z3_u.device
    B, N = P3_bg.shape[0], p3_fg.shape[0]
    C = B + N
    T_ord = torch.cat([T_b, T_n], dim=0)
    zvl_u_n = F.normalize(zvl_u, dim=-1)

    with torch.no_grad():
        # Strong open-vocabulary text prior (default alpha_txt=0.75) + targeted 1-shot starvation guard
        s_init = compute_dual_init_scores(
            z3_u, zvl_u_n, val_u, p3_fg, sb3, P3_bg, pvl_fg, sbvl, Pvl_bg, T_b, T_n, alpha_txt=alpha_txt,
        )
        st_raw = zvl_u_n @ T_ord.T
        sc_t = float(
            (s_init - s_init.mean(dim=1, keepdim=True))[val_u].std().item()
            / max(1e-6, (st_raw - st_raw.mean(dim=1, keepdim=True))[val_u].std().item())
        )
        st_m = (st_raw - st_raw.mean(dim=1, keepdim=True)) * sc_t + s_init.mean(dim=1, keepdim=True)
        s_cal = s_init.clone()
        sup_cls_weights = [1.0] * N
        if shot == 1:
            txt_self = (F.normalize(pvl_fg, dim=-1) * F.normalize(T_n, dim=-1)).sum(dim=-1)
            txt_bg = (F.normalize(Pvl_bg, dim=-1) @ F.normalize(T_n, dim=-1).T).max(dim=0).values
            pred0 = s_init[val_u].argmax(dim=1)
            for c in range(N):
                frac_c = float((pred0 == (B + c)).float().mean().item())
                if frac_c < 0.015 and float(txt_self[c].item()) < float(txt_bg[c].item()):
                    s_cal[:, B + c] = st_m[:, B + c]
                    sup_cls_weights[c] = 0.20

        P_tgt = F.softmax(s_cal / temp_init, dim=1)
        top2 = torch.topk(P_tgt, k=2, dim=1).values
        w_u = (top2[:, 0] - top2[:, 1]).clamp(0.05, 1.0)
        z3_db = P3_bg[y_db]
        sub_db_i = torch.linspace(0, zvl_db.shape[0] - 1, steps=min(2048, zvl_db.shape[0]), device=device).long()
        db3_s, dbv_s = z3_db[sub_db_i], zvl_db[sub_db_i]
        pred_init = P_tgt.argmax(dim=1)
        nv_idx = torch.nonzero(val_u & (pred_init >= B), as_tuple=False).squeeze(-1)
        if nv_idx.numel() > 0:
            for st in range(0, nv_idx.numel(), 8192):
                sub = nv_idx[st:st + 8192]
                sim_j = 0.5 * (z3_u[sub] @ db3_s.T + zvl_u_n[sub] @ dbv_s.T)
                hn = torch.topk(sim_j, k=min(16, dbv_s.shape[0]), dim=1).values.mean(dim=1)
                w_u[sub] = w_u[sub] * torch.exp(-5.0 * F.relu(hn - 0.62))
        sup_cls_pairs = []
        for c_i in range(N):
            ci = torch.nonzero(y_sup == (B + c_i), as_tuple=False).squeeze(-1)
            if ci.numel() > 0:
                sup_cls_pairs.append((ci, sup_cls_weights[c_i]))
        idx_val = torch.nonzero(val_u, as_tuple=False).squeeze(-1)

    # Scale transductive optimization steps to dataset superpoint count (~4 epochs max -> prevents small-dataset overfit)
    eff_steps = min(steps, max(60, int(idx_val.numel() // 1500)))
    model = CTBHead(z3_u.shape[1], zvl_u_n.shape[1], C, T_init=T_ord, use_mlp=use_mlp).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=eff_steps, eta_min=lr * 0.05)

    with torch.enable_grad():
        model.train()
        for st in range(eff_steps):
            opt.zero_grad()
            sub = idx_val[torch.randint(0, idx_val.numel(), (min(8192, idx_val.numel()),), device=device)]
            lg_u = model(z3_u[sub], zvl_u_n[sub])
            log_p = F.log_softmax(lg_u, dim=1)
            p_u = log_p.exp()
            ce_u = -(P_tgt[sub] * log_p).sum(dim=1)
            wu = w_u[sub]
            loss_u = (ce_u * wu).sum() / wu.sum().clamp_min(1e-6)

            if w_ent > 0.0 and st >= eff_steps // 3:
                ent = -(p_u * log_p).sum(dim=1)
                m_conf = p_u.max(dim=1).values > 0.55
                if m_conf.any():
                    loss_u = loss_u + w_ent * ent[m_conf].mean()

            # One-sided collapse guard: zero penalty on healthy classes; prevents extreme 1-shot starvation (<0.4% mass)
            p_bar_nv = p_u[:, B:].mean(dim=0).clamp_min(1e-6)
            loss_u = loss_u + 1.5 * F.relu(0.004 - p_bar_nv).sum()

            loss_s = torch.tensor(0.0, device=device)
            if sup_cls_pairs:
                lg_s = model(X3_sup, Xvl_sup)
                w_tot = sum(wc for _, wc in sup_cls_pairs)
                loss_s = sum(wc * F.cross_entropy(lg_s[ci], y_sup[ci]) for ci, wc in sup_cls_pairs) / max(1e-6, w_tot)
            if X3_neg.shape[0] > 0:
                idx_sn = torch.randint(0, X3_neg.shape[0], (min(2048, X3_neg.shape[0]),), device=device)
                lg_sn = model(X3_neg[idx_sn], Xvl_neg[idx_sn])
                p_sn_bg = F.softmax(lg_sn, dim=1)[:, :B].sum(dim=1).clamp_min(1e-6)
                loss_s = loss_s + 0.5 * (-torch.log(p_sn_bg)).mean()

            loss_db = torch.tensor(0.0, device=device)
            if w_hard_db > 0.0 and zvl_db.shape[0] > 0:
                idx_d = torch.randint(0, zvl_db.shape[0], (min(4096, zvl_db.shape[0]),), device=device)
                lg_d = model(z3_db[idx_d], zvl_db[idx_d])
                p_d_bg = F.softmax(lg_d, dim=1)[:, :B].sum(dim=1).clamp_min(1e-6)
                p_d_nv = (1.0 - p_d_bg).clamp(0.0, 1.0)
                loss_db = ((p_d_nv ** 2) * (-torch.log(p_d_bg))).mean() + 0.25 * F.cross_entropy(lg_d[:, :B], y_db[idx_d])

            loss = loss_u + w_sup * loss_s + w_hard_db * loss_db + 0.1 * (model.head_vl.weight ** 2).mean()
            loss.backward()
            opt.step()
            sched.step()

    with torch.no_grad():
        model.eval()
        lg_all = torch.empty((z3_u.shape[0], C), device=device)
        for st in range(0, z3_u.shape[0], 65536):
            ed = min(st + 65536, z3_u.shape[0])
            lg_all[st:ed] = model(z3_u[st:ed], zvl_u_n[st:ed])
        P_joint = F.softmax(lg_all, dim=1)
        if use_diff:
            P_joint = intra_scene_diffusion(P_joint, z3_u, zvl_u_n, offs)
        P11 = torch.cat([P_joint[:, :B].sum(dim=1, keepdim=True), P_joint[:, B:]], dim=1)
        conf, pred = P11.max(dim=1)
        val_np = val_u.detach().cpu().numpy()
        p_sp = np.where(val_np, pred.cpu().numpy(), -1).astype(np.int8)
        w_sp = np.where(val_np, conf.cpu().numpy(), 0.0).astype(np.float32)
        role_sp = np.where(val_np & (p_sp > 0), 1, np.where(val_np & (p_sp == 0), 0, -1)).astype(np.int8)
        P_joint_np = P_joint.cpu().to(torch.float16).numpy()

    return P_joint_np, p_sp, w_sp, role_sp
