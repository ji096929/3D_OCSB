"""Dataset-agnostic Unified Slimmed Pure-3D OAB + SR (No Bias, Proximal Prototype Anchor, Direct Tail-GMM).

Eliminates:
  - Free classifier bias drift (b = 0 fixed) & 5-shot tiny-class overfitting (proximal cosine anchor to W_proto)
  - s_cal=15.0 logit scale calibration (fixed shared scale = 12.0)
  - Volume-proportional Bayes prior pi_n^{+1.0} (which killed tiny classes)
  - Redundant 3rd absorbing diffusion over unknown clutter
  - r_vox >= 4 tiny-object drop filter (uses r_vox >= 1)
  - Dense known-Base nodes in the unlabeled cross-scene mutual-kNN graph (graph built strictly on r_base < 0)

Also provides CLI mode to export ScanNet++ 5-shot / 1-shot PX_lam1_direct_gmm pseudo-labels directly onto SSD.
"""

import argparse
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from ws_ss_fs3d.core.paths import setup_sys_path

setup_sys_path()

from ws_ss_fs3d.obj_gfs.manifold_prop import build_cross_scene_mutual_knn, diffuse_manifold  # noqa: E402
from ws_ss_fs3d.obj_gfs.unified_osg_em import build_tail_gmm_open_set_probs  # noqa: E402


def fit_prox_bridge_head(
    base_pools: list,
    sup_pools: list,
    Z_u: torch.Tensor,
    qm: torch.Tensor,
    val_t: torch.Tensor,
    unlab_t: torch.Tensor,
    W_ref: torch.Tensor,
    scale: float = 12.0,
    lam_prox: float = 1.0,
    steps: int = 120,
    lr: float = 0.03,
    seed: int = 42,
) -> torch.Tensor:
    """Zero-bias proximal-regularized cosine classifier with exact 64/64 Base-Novel balance."""
    dev = Z_u.device
    torch.manual_seed(seed)
    n_b, n_n = len(base_pools), len(sup_pools)
    W = W_ref.clone().detach().requires_grad_(True)

    br_idx, br_w, br_prob = [None] * n_n, [None] * n_n, [None] * n_n
    if qm is not None:
        cm = qm.argmax(dim=1)
        cand = val_t & unlab_t
        for ci in range(n_n):
            ii = torch.nonzero(cand & (cm == (1 + ci)), as_tuple=False).squeeze(-1)
            if ii.numel() >= 4:
                w = qm[ii, 1 + ci].clamp(min=1e-4)
                br_idx[ci] = ii
                br_w[ci] = w
                br_prob[ci] = w / w.sum()

    opt = torch.optim.AdamW([W], lr=lr, weight_decay=1e-2)
    for _ in range(steps):
        xs, ys, ws = [], [], []
        for ci in range(n_b):
            pl = base_pools[ci]
            k1 = min(64, pl.shape[0])
            xs.append(pl[torch.randint(0, pl.shape[0], (k1,), device=dev)])
            ys.append(torch.full((k1,), ci, dtype=torch.long, device=dev))
            ws.append(torch.full((k1,), 64.0 / float(k1), device=dev))
        for ci in range(n_n):
            pl = sup_pools[ci]
            if br_idx[ci] is not None:
                xs.append(pl[torch.randint(0, pl.shape[0], (32,), device=dev)])
                ys.append(torch.full((32,), n_b + ci, dtype=torch.long, device=dev))
                ws.append(torch.ones((32,), device=dev))
                sel = torch.multinomial(br_prob[ci], 32, replacement=True)
                xs.append(Z_u[br_idx[ci][sel]])
                ys.append(torch.full((32,), n_b + ci, dtype=torch.long, device=dev))
                bw = br_w[ci][sel]
                ws.append(bw * (32.0 / bw.sum().clamp_min(1e-6)))
            else:
                k1 = min(64, pl.shape[0])
                xs.append(pl[torch.randint(0, pl.shape[0], (k1,), device=dev)])
                ys.append(torch.full((k1,), n_b + ci, dtype=torch.long, device=dev))
                ws.append(torch.full((k1,), 64.0 / float(k1), device=dev))
        xb = torch.cat(xs, 0)
        yb = torch.cat(ys, 0)
        wb = torch.cat(ws, 0)
        Wn = F.normalize(W, dim=-1)
        ce = F.cross_entropy(scale * (xb @ Wn.T), yb, reduction="none")
        prox = (1.0 - (Wn * W_ref).sum(dim=-1)).mean()
        loss = (ce * wb).sum() / wb.sum().clamp_min(1e-6) + float(lam_prox) * prox
        opt.zero_grad()
        loss.backward()
        opt.step()

    return F.normalize(W.detach(), dim=-1)


def decode_open_map(
    P_open_cpu: torch.Tensor,
    val_np: np.ndarray,
    vox_np: np.ndarray,
    num_base: int,
    num_novel: int,
    use_inv_sqrt_damp: bool = True,
):
    """Pure (C+1)-class MAP decode with confidence weight P_c * (1 - p_unk) and optional inv-sqrt damping."""
    C_tot = num_base + num_novel
    raw_f = P_open_cpu.argmax(dim=1).numpy()
    p_f = np.where(val_np & (raw_f >= num_base) & (raw_f < C_tot), raw_f - num_base, -1).astype(np.int32)
    mass_gate = 1.0 - P_open_cpu[:, -1]
    nov_conf = (P_open_cpu[:, num_base:C_tot] * mass_gate.unsqueeze(1)).numpy()
    w_f = np.zeros(p_f.shape[0], dtype=np.float32)
    fg = p_f >= 0
    if fg.any():
        w_f[fg] = np.clip(nov_conf[fg, p_f[fg]], 0.0, 1.0)
    if use_inv_sqrt_damp:
        cls_v = [int(vox_np[p_f == c].sum()) for c in range(num_novel)]
        pos_v = [v for v in cls_v if v > 0]
        med_v = float(np.median(pos_v)) if pos_v else 0.0
        if med_v > 0:
            for c, v in enumerate(cls_v):
                if v > med_v:
                    w_f[p_f == c] *= float(np.sqrt(med_v / float(v)))
    return p_f, w_f


def run_unified_prox_oab_sr(
    Z_u: torch.Tensor,
    val_t: torch.Tensor,
    vox_np: np.ndarray,
    sc_u: torch.Tensor,
    unlab_t: torch.Tensor,
    base_pools: list,
    sup_pools: list,
    S_unlab=None,
    u_idx: torch.Tensor = None,
    scale: float = 12.0,
    lam_prox: float = 1.0,
    k_knn: int = 10,
    gamma: float = 3.0,
    alpha: float = 0.80,
    n_em_rounds: int = 2,
    use_abs_diff: bool = False,
    use_inv_sqrt_damp: bool = True,
    seed: int = 42,
):
    """Runs unified zero-bias proximal OAB + direct Tail-GMM SR.

    Returns (p_gmm, w_gmm, p_oab_nodel, w_oab_nodel, W_final).
    """
    num_base, num_novel = len(base_pools), len(sup_pools)
    if u_idx is None:
        u_idx = torch.nonzero(unlab_t, as_tuple=False).squeeze(-1)
    if S_unlab is None:
        S_unlab, _ = build_cross_scene_mutual_knn(Z_u[u_idx], sc_u[u_idx], k=k_knn, gamma=gamma)

    def _diff(P_all):
        P_out = P_all.clone()
        F_ul = diffuse_manifold(S_unlab, P_all[u_idx], alpha=alpha, iters=20)
        P_out[u_idx] = F_ul / F_ul.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return P_out

    with torch.no_grad():
        W_proto = torch.stack(
            [F.normalize(p.mean(0), dim=-1) for p in base_pools] + [F.normalize(p.mean(0), dim=-1) for p in sup_pools],
            dim=0,
        )

    W_e = fit_prox_bridge_head(
        base_pools, sup_pools, Z_u, None, val_t, unlab_t, W_proto,
        scale=scale, lam_prox=lam_prox, steps=150, seed=seed,
    )
    for r_i in range(n_em_rounds):
        with torch.no_grad():
            Fnk = _diff(F.softmax(scale * (Z_u @ W_e.T), dim=1))
            qm = torch.cat([Fnk[:, :num_base].sum(dim=1, keepdim=True), Fnk[:, num_base:]], dim=1)
        W_e = fit_prox_bridge_head(
            base_pools, sup_pools, Z_u, qm, val_t, unlab_t, W_proto,
            scale=scale, lam_prox=lam_prox, steps=100, seed=seed + r_i + 1,
        )

    val_np = val_t.cpu().numpy()
    with torch.no_grad():
        lg_e = scale * (Z_u @ W_e.T)
        P_diff = _diff(F.softmax(lg_e, dim=1)).cpu()
        raw_o = P_diff.argmax(dim=1).numpy()
        p_oab = np.where(val_np & (raw_o >= num_base), raw_o - num_base, -1).astype(np.int32)
        w_oab = np.where(p_oab >= 0, P_diff[np.arange(len(p_oab)), np.clip(raw_o, 0, num_base + num_novel - 1)].numpy(), 0.0).astype(np.float32)

        P_open = build_tail_gmm_open_set_probs(lg_e, val_t & unlab_t)
        if use_abs_diff:
            P_open = _diff(P_open)
        p_gmm, w_gmm = decode_open_map(P_open.cpu(), val_np, vox_np, num_base, num_novel, use_inv_sqrt_damp=use_inv_sqrt_damp)

    return p_gmm, w_gmm, p_oab, w_oab, W_e


def fit_osem_bridge_head(
    base_pools: list,
    sup_pools: list,
    Z_u: torch.Tensor,
    P_open: torch.Tensor,
    val_t: torch.Tensor,
    unlab_t: torch.Tensor,
    W_init: torch.Tensor = None,
    b_init: torch.Tensor = None,
    scale: float = 12.0,
    steps: int = 160,
    lr: float = 0.05,
    b_reg: float = 0.20,
    max_br_w: float = 32.0,
    min_sup_w: float = 32.0,
    seed: int = 42,
):
    """Confidence-capped Open-Set EM M-step with exact 64/64 Base-Novel class balance and ZERO noise inflation.

    Bridges are selected strictly by (C+1)-class open-set MAP (novel class beats all Base, other Novel, AND Unknown
    clutter p_unk). Each bridge carries its true open-set weight P_open[c]*(1-p_unk) in (0, 1] without inflating
    uncertain clutter up to 32.0; remaining class weight (64.0 - sum(bw)) stays on verified K-shot support regions.
    """
    dev = Z_u.device
    torch.manual_seed(seed)
    n_b, n_n = len(base_pools), len(sup_pools)
    C = n_b + n_n
    if W_init is None:
        mus = [F.normalize(p.mean(0), dim=-1) for p in base_pools] + [F.normalize(p.mean(0), dim=-1) for p in sup_pools]
        W = torch.stack(mus, dim=0).clone().detach().requires_grad_(True)
        b = torch.zeros(C, device=dev, requires_grad=True)
    else:
        W = W_init.clone().detach().requires_grad_(True)
        b = b_init.clone().detach().requires_grad_(True)

    br_idx, br_w, br_prob = [None] * n_n, [None] * n_n, [None] * n_n
    if P_open is not None:
        cm = P_open.argmax(dim=1)
        mass_known = (1.0 - P_open[:, -1]).clamp(0.0, 1.0)
        cand = val_t & unlab_t
        for ci in range(n_n):
            ii = torch.nonzero(cand & (cm == (n_b + ci)), as_tuple=False).squeeze(-1)
            if ii.numel() >= 4:
                w = (P_open[ii, n_b + ci] * mass_known[ii]).clamp(min=1e-4, max=1.0)
                br_idx[ci] = ii
                br_w[ci] = w
                br_prob[ci] = w / w.sum()

    opt = torch.optim.AdamW([W, b], lr=lr, weight_decay=1e-2)
    for _ in range(steps):
        xs, ys, ws = [], [], []
        for ci in range(n_b):
            pl = base_pools[ci]
            k1 = min(64, pl.shape[0])
            xs.append(pl[torch.randint(0, pl.shape[0], (k1,), device=dev)])
            ys.append(torch.full((k1,), ci, dtype=torch.long, device=dev))
            ws.append(torch.full((k1,), 64.0 / float(k1), device=dev))
        for ci in range(n_n):
            pl = sup_pools[ci]
            if br_idx[ci] is not None:
                n_av = br_idx[ci].numel()
                k_br = min(32, n_av)
                sel = torch.multinomial(br_prob[ci], k_br, replacement=(n_av < 32))
                bw = br_w[ci][sel]
                bw_sum = float(bw.sum().item())
                if bw_sum > max_br_w:
                    bw = bw * (max_br_w / bw_sum)
                    bw_sum = max_br_w
                sup_tot = max(min_sup_w, 64.0 - bw_sum)
                k_sup = min(32, pl.shape[0])
                xs.append(pl[torch.randint(0, pl.shape[0], (k_sup,), device=dev)])
                ys.append(torch.full((k_sup,), n_b + ci, dtype=torch.long, device=dev))
                ws.append(torch.full((k_sup,), sup_tot / float(k_sup), device=dev))
                xs.append(Z_u[br_idx[ci][sel]])
                ys.append(torch.full((k_br,), n_b + ci, dtype=torch.long, device=dev))
                ws.append(bw)
            else:
                k1 = min(64, pl.shape[0])
                xs.append(pl[torch.randint(0, pl.shape[0], (k1,), device=dev)])
                ys.append(torch.full((k1,), n_b + ci, dtype=torch.long, device=dev))
                ws.append(torch.full((k1,), 64.0 / float(k1), device=dev))
        xb = torch.cat(xs, 0)
        yb = torch.cat(ys, 0)
        wb = torch.cat(ws, 0)
        Wn = F.normalize(W, dim=-1)
        ce = F.cross_entropy(scale * (xb @ Wn.T) + b, yb, reduction="none")
        loss = (ce * wb).sum() / wb.sum().clamp_min(1e-6) + b_reg * (b * b).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return F.normalize(W.detach(), dim=-1), b.detach()


def run_unified_osem(
    Z_u: torch.Tensor,
    val_t: torch.Tensor,
    vox_np: np.ndarray,
    sc_u: torch.Tensor,
    unlab_t: torch.Tensor,
    base_pools: list,
    sup_pools: list,
    S_unlab=None,
    u_idx: torch.Tensor = None,
    scale: float = 12.0,
    k_knn: int = 10,
    gamma: float = 3.0,
    alpha: float = 0.80,
    n_em_rounds: int = 2,
    use_abs_diff: bool = False,
    use_inv_sqrt_damp: bool = True,
    seed: int = 42,
):
    """Unified Open-Set EM combining Cross-Scene Bridge Graph & Tail-GMM Open-Set Rejection into ONE algorithm.

    Returns (p_gmm, w_gmm, p_oab_nodel, w_oab_nodel, (W_final, b_final)).
    """
    num_base, num_novel = len(base_pools), len(sup_pools)
    if u_idx is None:
        u_idx = torch.nonzero(unlab_t, as_tuple=False).squeeze(-1)
    if S_unlab is None:
        S_unlab, _ = build_cross_scene_mutual_knn(Z_u[u_idx], sc_u[u_idx], k=k_knn, gamma=gamma)

    def _diff(P_all):
        P_out = P_all.clone()
        F_ul = diffuse_manifold(S_unlab, P_all[u_idx], alpha=alpha, iters=20)
        P_out[u_idx] = F_ul / F_ul.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return P_out

    W_e, b_e = fit_osem_bridge_head(
        base_pools, sup_pools, Z_u, None, val_t, unlab_t, scale=scale, steps=160, seed=seed,
    )
    for r_i in range(n_em_rounds):
        with torch.no_grad():
            lg = scale * (Z_u @ W_e.T) + b_e
            P_op = build_tail_gmm_open_set_probs(lg, val_t & unlab_t)
            if r_i >= 1:
                P_op = _diff(P_op)
        W_e, b_e = fit_osem_bridge_head(
            base_pools, sup_pools, Z_u, P_op, val_t, unlab_t,
            W_init=W_e, b_init=b_e, scale=scale, steps=120, seed=seed + r_i + 1,
        )

    val_np = val_t.cpu().numpy()
    with torch.no_grad():
        lg_e = scale * (Z_u @ W_e.T) + b_e
        P_diff = _diff(F.softmax(lg_e, dim=1)).cpu()
        raw_o = P_diff.argmax(dim=1).numpy()
        p_oab = np.where(val_np & (raw_o >= num_base), raw_o - num_base, -1).astype(np.int32)
        w_oab = np.where(p_oab >= 0, P_diff[np.arange(len(p_oab)), np.clip(raw_o, 0, num_base + num_novel - 1)].numpy(), 0.0).astype(np.float32)

        P_open = build_tail_gmm_open_set_probs(lg_e, val_t & unlab_t)
        if use_abs_diff:
            P_open = _diff(P_open)
        p_gmm, w_gmm = decode_open_map(P_open.cpu(), val_np, vox_np, num_base, num_novel, use_inv_sqrt_damp=use_inv_sqrt_damp)

    return p_gmm, w_gmm, p_oab, w_oab, (W_e, b_e)


def main():
    """Exports ScanNet++ 5-shot and/or 1-shot PX_lam1_direct_gmm pseudo-labels directly onto SSD."""
    from ws_ss_fs3d.std_gfs.scannetpp_diag_probe import build_exact_region_gt_table, eval_fast_exact, export_pl_dir
    from ws_ss_fs3d.std_gfs.scannetpp_probe import NUM_BASE, NUM_NOVEL, chunk_to_room, load_regis_support

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/tmp/jh_ssd/data/ScanNetpp")
    ap.add_argument("--split-dir", default="train_grid1mm_chunk6x6_stride3x3")
    ap.add_argument("--cache-dir", default="/tmp/jh_ssd/scpp_cache")
    ap.add_argument("--pack-path", default="/tmp/jh_ssd/scpp_packs/scpp_semgeom_t65.pt")
    ap.add_argument("--regis-seed", type=int, default=10)
    ap.add_argument("--shots", default="5,1")
    ap.add_argument("--algo", default="osem", choices=["osem", "prox"])
    ap.add_argument("--use-abs-diff", action="store_true")
    ap.add_argument("--lam-prox", type=float, default=1.0)
    ap.add_argument("--export-root", default="")
    ap.add_argument("--export-pt-dir", default="")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    t0 = time.time()
    pack = torch.load(args.pack_path, map_location="cpu", weights_only=False)
    chunks = sorted(pack["scenes"].keys())
    A = pack["A"].to(device)
    z_db_wh = F.normalize(pack["z_db_raw"].to(device) @ A, dim=-1)
    y_db = pack["y_db"].to(device)
    base_pools = [z_db_wh[y_db == b] for b in range(NUM_BASE)]

    room_to_id, z_l, sc_l, vox_l, rb_l, rg_offs = {}, [], [], [], [], [0]
    for ch in chunks:
        sc_p = pack["scenes"][ch]
        rm = chunk_to_room(ch)
        if rm not in room_to_id:
            room_to_id[rm] = len(room_to_id)
        nr = int(sc_p["z_r"].shape[0])
        z_l.append(torch.from_numpy(sc_p["z_r"].astype(np.float32)))
        sc_l.append(torch.full((nr,), room_to_id[rm], dtype=torch.long))
        vox_l.append(sc_p["r_vox"].astype(np.int64))
        rb_l.append(sc_p["r_base"].astype(np.int16))
        rg_offs.append(rg_offs[-1] + nr)

    Z_u = F.normalize(torch.cat(z_l, 0).to(device), dim=-1)
    sc_u = torch.cat(sc_l, 0).to(device)
    vox_np = np.concatenate(vox_l, 0)
    val1_t = torch.from_numpy(vox_np >= 1).to(device)
    unlab_t = torch.from_numpy(np.concatenate(rb_l, 0) < 0).to(device)
    u_idx = torch.nonzero(unlab_t, as_tuple=False).squeeze(-1)
    S_u10, _ = build_cross_scene_mutual_knn(Z_u[u_idx], sc_u[u_idx], k=10, gamma=3.0)

    chunk_root = os.path.join(args.data_root, args.split_dir)
    for s in args.shots.split(","):
        k_shot = int(s.strip())
        cls2chunks = load_regis_support(args.data_root, k_shot, args.regis_seed)
        sup_chunk_cls = defaultdict(list)
        for ni, pairs in cls2chunks.items():
            for oid, chn in pairs:
                sup_chunk_cls[chn].append(oid)
        sup_mixed = []
        for ni in range(NUM_NOVEL):
            vecs = []
            for oid, chn in cls2chunks[ni]:
                sc_p = pack["scenes"][chn]
                npz = np.load(os.path.join(args.cache_dir, f"{chn}.npz"))
                raw_seg = np.load(os.path.join(chunk_root, chn, "segment.npy"))[:, 0].astype(np.int32)
                sp_full = sc_p["v_sp"][npz["inverse_idx"].astype(np.int32)]
                n_sp = int(sc_p["sp_sizes"].shape[0])
                sp_tot = np.bincount(sp_full, minlength=n_sp)
                m_pos = raw_seg == oid
                if not m_pos.any():
                    continue
                sp_pos = np.bincount(sp_full[m_pos], minlength=n_sp)
                pos_sp = np.nonzero((sp_pos >= 5) & (sp_pos >= 0.4 * np.maximum(sp_tot, 1)))[0]
                if pos_sp.size == 0:
                    pos_sp = np.nonzero(sp_pos > 0)[0]
                if pos_sp.size > 0:
                    vecs.append(F.normalize(torch.from_numpy(sc_p["zs_raw"][pos_sp].astype(np.float32)).to(device) @ A, dim=-1))
                    vecs.append(F.normalize(torch.from_numpy(sc_p["z_r"][np.unique(sc_p["r_sp"][pos_sp])].astype(np.float32)).to(device), dim=-1))
            sup_mixed.append(torch.cat(vecs, 0))

        reg_unk_tot, reg_nov_pts = build_exact_region_gt_table(
            pack, chunks, args.data_root, args.split_dir, args.cache_dir, sup_chunk_cls, rg_offs
        )
        if args.algo == "osem":
            p_gmm, w_gmm, p_oab, w_oab, _ = run_unified_osem(
                Z_u, val1_t, vox_np, sc_u, unlab_t, base_pools, sup_mixed,
                S_unlab=S_u10, u_idx=u_idx, use_abs_diff=args.use_abs_diff, seed=42,
            )
            tag_algo = "osem_ad" if args.use_abs_diff else "osem"
        else:
            p_gmm, w_gmm, p_oab, w_oab, _ = run_unified_prox_oab_sr(
                Z_u, val1_t, vox_np, sc_u, unlab_t, base_pools, sup_mixed,
                S_unlab=S_u10, u_idx=u_idx, lam_prox=args.lam_prox, seed=42,
            )
            tag_algo = f"px{args.lam_prox:g}_direct_gmm"
        eval_fast_exact(p_oab, w_oab, reg_unk_tot, reg_nov_pts, f"SCPP_{k_shot}s_{tag_algo}_oab")
        eval_fast_exact(p_gmm, w_gmm, reg_unk_tot, reg_nov_pts, f"SCPP_{k_shot}s_{tag_algo}_gmm")
        if args.export_root:
            out_dir = os.path.join(args.export_root, f"pl_{k_shot}s_{tag_algo}")
            export_pl_dir(p_gmm, w_gmm, pack, chunks, rg_offs, args.cache_dir, out_dir)
        if args.export_pt_dir:
            os.makedirs(args.export_pt_dir, exist_ok=True)
            out_pt = os.path.join(args.export_pt_dir, f"pl_{k_shot}s_r{args.regis_seed}_{tag_algo}.pt")
            pt_dict = {}
            for ci, ch in enumerate(chunks):
                sc_p = pack["scenes"][ch]
                s0, s1 = rg_offs[ci], rg_offs[ci + 1]
                v_reg = sc_p["r_sp"][sc_p["v_sp"]]
                pv = p_gmm[s0:s1][v_reg]
                wv = w_gmm[s0:s1][v_reg]
                vp = np.where((pv >= 0) & (wv > 0.0), NUM_BASE + pv, -1).astype(np.int8)
                vw = np.where(vp >= NUM_BASE, wv, 0.0).astype(np.float16)
                pt_dict[ch] = (vp, vw)
            torch.save(pt_dict, out_pt)
            print(f"  [EXPORT_PT] {out_pt} ({os.path.getsize(out_pt)/1048576.0:.1f} MB)", flush=True)
    print(f"[DONE] All ScanNet++ unified PL exports finished in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
