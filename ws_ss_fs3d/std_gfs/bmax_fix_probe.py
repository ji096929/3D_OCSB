"""Final single-round offline verification for Fixed B_max (M=16, 32; Single-stage T=0/T=1 vs 2-round T=2).

Applies ONLY the 2 targeted root-cause fixes to B_max (zero new hyperparameters):
  Fix 1 (Exact Symmetric 1:1 Class-Weight Conservation across ALL K Base+Novel classes):
      For every class k in {0..K-1}:
          rho_k = 0.5 * S_k / (S_k + m0),   S_k = sum_{i in U} q_{ik},  m0 = 8.0
          L_k   = (1/K) * [(1 - rho_k) * L_label_k + rho_k * L_unlab_k]
      Guarantees Base and Novel have identical total positive weight 1/K AND symmetric Base
      self-preservation on unlabeled mixed regions.
  Fix 2 (Collision-Free Background Prototype Initialization, max_cos_init < 0.65):
      Restricts spherical K-means to unlabeled regions with max_k (z_i . w_k^ref) < 0.60
      (fallback: bottom 30%), then replaces any post-K-means centroid having max_k (u_m . w_k^ref) >= 0.65
      via greedy farthest-point resampling from safe regions (< 0.65).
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

from ws_ss_fs3d.std_gfs.mpos_support import extract_exact_mpos_support_pools  # noqa: E402
from ws_ss_fs3d.std_gfs.unified_bg_refactor_probe import (  # noqa: E402
    _compute_full_diagnostics,
    _plan_b_log_probs,
    run_baseline_eb_tmm,
)
from ws_ss_fs3d.std_gfs.unified_bridge_clean import support_clamped_open_diffuse  # noqa: E402
from ws_ss_fs3d.std_gfs.unified_bridge_probe import build_dataset_state  # noqa: E402
from ws_ss_fs3d.std_gfs.unified_bridge_sweep import extract_pure_unweighted_pools  # noqa: E402


def _pack_labeled_pools_with_counts(base_pools: list, sup_pools: list, device: torch.device):
    nb, nn_ = len(base_pools), len(sup_pools)
    K = nb + nn_
    xs, ys = [], []
    counts = torch.zeros(K, dtype=torch.float32, device=device)
    for b, pl in enumerate(base_pools):
        n_b = int(pl.shape[0])
        if n_b > 0:
            xs.append(pl.float().to(device))
            ys.append(torch.full((n_b,), b, dtype=torch.long, device=device))
            counts[b] = float(n_b)
    for c, pl in enumerate(sup_pools):
        n_c = int(pl.shape[0])
        if n_c > 0:
            xs.append(pl.float().to(device))
            ys.append(torch.full((n_c,), nb + c, dtype=torch.long, device=device))
            counts[nb + c] = float(n_c)
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0), counts.clamp_min(1.0)


@torch.no_grad()
def init_collision_free_bg_kmeans(
    Z_u: torch.Tensor,
    W_ref: torch.Tensor,
    M: int,
    cos_cut: float = 0.60,
    purge_cut: float = 0.65,
    iters: int = 20,
    seed: int = 42,
) -> torch.Tensor:
    """Collision-free spherical K-means guaranteeing max_{k,m} (w_k^ref . u_m) < purge_cut."""
    dev = Z_u.device
    n_u, d = Z_u.shape
    s_max = (Z_u @ W_ref.T).max(dim=1).values

    far_mask = s_max < float(cos_cut)
    min_req = max(int(0.30 * n_u), 10 * M)
    if int(far_mask.sum().item()) < min_req:
        q30 = torch.quantile(s_max, 0.30)
        far_mask = s_max <= q30
    U_far = Z_u[far_mask]
    n_far = int(U_far.shape[0])

    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(n_far, generator=gen)[:M].to(dev)
    C_cur = F.normalize(U_far[perm].clone(), dim=-1)

    chunk = 65536
    for _ in range(iters):
        assign = torch.empty(n_far, dtype=torch.long, device=dev)
        max_s = torch.empty(n_far, dtype=torch.float32, device=dev)
        for st_i in range(0, n_far, chunk):
            ed_i = min(st_i + chunk, n_far)
            sim = U_far[st_i:ed_i] @ C_cur.T
            ms, idx = sim.max(dim=1)
            assign[st_i:ed_i] = idx
            max_s[st_i:ed_i] = ms
        C_new = torch.zeros((M, d), device=dev, dtype=torch.float32)
        C_new.index_add_(0, assign, U_far)
        norms = C_new.norm(dim=1)
        empty = norms < 1e-6
        if empty.any():
            n_emp = int(empty.sum().item())
            worst = torch.topk(-max_s, k=n_emp).indices
            C_new[empty] = U_far[worst]
        C_cur = F.normalize(C_new, dim=-1)

    # Post-K-means collision purge via greedy farthest-point resampling from safe pool (< purge_cut)
    safe_mask = s_max < float(purge_cut)
    if int(safe_mask.sum().item()) < M:
        safe_mask = s_max <= torch.quantile(s_max, 0.30)
    U_safe = Z_u[safe_mask]
    n_safe = int(U_safe.shape[0])

    cos_all = (C_cur @ W_ref.T).max(dim=1).values
    bad_idx = torch.nonzero(cos_all >= float(purge_cut), as_tuple=False).squeeze(-1)
    n_purged = int(bad_idx.numel())
    if n_purged > 0:
        good_mask = cos_all < float(purge_cut)
        kept = C_cur[good_mask]
        # Track max similarity from each safe candidate to already-kept centroids
        if kept.shape[0] > 0:
            max_to_kept = torch.full((n_safe,), -1.0, device=dev, dtype=torch.float32)
            for st_i in range(0, n_safe, chunk):
                ed_i = min(st_i + chunk, n_safe)
                max_to_kept[st_i:ed_i] = (U_safe[st_i:ed_i] @ kept.T).max(dim=1).values
        else:
            max_to_kept = s_max[safe_mask].clone()
        for bi in bad_idx.tolist():
            pick = int(torch.argmin(max_to_kept).item())
            new_u = F.normalize(U_safe[pick], dim=-1)
            C_cur[bi] = new_u
            # Update max_to_kept
            for st_i in range(0, n_safe, chunk):
                ed_i = min(st_i + chunk, n_safe)
                sim_new = U_safe[st_i:ed_i] @ new_u
                max_to_kept[st_i:ed_i] = torch.maximum(max_to_kept[st_i:ed_i], sim_new)

    max_all = float((C_cur @ W_ref.T).max().item())
    print(
        f"  [BG_INIT M={M:2d}] far_pool={n_far}/{n_u} ({100.0*n_far/n_u:.1f}%) purged={n_purged}/{M} "
        f"max_cos_init_allK={max_all:.4f}",
        flush=True,
    )
    return C_cur


def run_bmax_fixed_t1_t2(
    Z: torch.Tensor,
    S_use,
    u_idx: torch.Tensor,
    unlab_t: torch.Tensor,
    sup_mask_t: torch.Tensor,
    sup_u_pos: torch.Tensor,
    sup_u_y: torch.Tensor,
    Z_lab: torch.Tensor,
    y_lab: torch.Tensor,
    cls_counts: torch.Tensor,
    W_ref: torch.Tensor,
    U_init: torch.Tensor,
    nb: int,
    nn_: int,
    lam_bg: float,
    lam_prox_bg: float,
    lam_prox: float = 1.0,
    m0: float = 8.0,
    beta: float = 12.0,
    update_steps: int = 100,
):
    """Runs fixed B_max for 2 rounds and returns BOTH Single-stage (T=1, zero alternation) and 2-round (T=2)."""
    dev = Z.device
    K = nb + nn_
    u_cand = unlab_t & (~sup_mask_t)
    Z_u = Z[u_cand]
    lab_arange = torch.arange(Z_lab.shape[0], device=dev)

    W_cur = W_ref.detach().clone()
    U_cur = U_init.detach().clone()

    with torch.no_grad():
        P_r0 = _plan_b_log_probs(Z, W_cur, U_cur, beta, "B_max").exp()
        max_cos_init_all = float((W_ref @ U_init.T).max().item())
        max_cos_init_nov = float((W_ref[nb:] @ U_init.T).max().item())

    out_by_round = {}
    for r_idx in (1, 2):
        with torch.no_grad():
            P0 = _plan_b_log_probs(Z, W_cur, U_cur, beta, "B_max").exp()
            Q = support_clamped_open_diffuse(S_use, P0, u_idx, sup_u_pos, sup_u_y, alpha=0.80, iters=20)
            Q_u = Q[u_cand]
            q_k = Q_u[:, :K]                      # (N_u, K) BOTH Base and Novel symmetrically!
            q_bg = Q_u[:, K]
            S_k = q_k.sum(dim=0)                  # (K,)
            rho_k = 0.5 * S_k / (S_k + float(m0)) # in [0, 0.5]
            w_lab_sym = (1.0 - rho_k[y_lab]) / (float(K) * cls_counts[y_lab])
            unlab_scale_k = rho_k / (float(K) * (S_k + 1e-6))
            q_bg_sum = q_bg.sum() + 1e-6

        W = W_cur.clone().detach().requires_grad_(True)
        U = U_cur.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([W, U], lr=0.03)
        for _ in range(update_steps):
            Wn = F.normalize(W, dim=-1)
            Un = F.normalize(U, dim=-1)
            log_p_lab = _plan_b_log_probs(Z_lab, Wn, Un, beta, "B_max")
            l_lab_part = (-log_p_lab[lab_arange, y_lab] * w_lab_sym).sum()

            log_p_u = _plan_b_log_probs(Z_u, Wn, Un, beta, "B_max")
            l_unlab_part = (((-log_p_u[:, :K]) * q_k).sum(dim=0) * unlab_scale_k).sum()
            l_bg = float(lam_bg) * (((-log_p_u[:, K]) * q_bg).sum() / q_bg_sum)

            l_prox = float(lam_prox) * (1.0 - (Wn * W_ref).sum(dim=-1)).mean()
            loss = l_lab_part + l_unlab_part + l_bg + l_prox
            if lam_prox_bg > 0.0:
                loss = loss + float(lam_prox_bg) * (1.0 - (Un * U_init).sum(dim=-1)).mean()

            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                W.copy_(F.normalize(W, dim=-1))
                U.copy_(F.normalize(U, dim=-1))

        W_cur = F.normalize(W.detach(), dim=-1)
        U_cur = F.normalize(U.detach(), dim=-1)
        with torch.no_grad():
            P_fin = _plan_b_log_probs(Z, W_cur, U_cur, beta, "B_max").exp()
            health = dict(
                M=int(U_cur.shape[0]),
                rounds=r_idx,
                max_cos_init_all=round(max_cos_init_all, 4),
                max_cos_init_nov=round(max_cos_init_nov, 4),
                max_cos_ref=round(float((W_ref[nb:] @ U_cur.T).max().item()), 4),
                max_cos_fin=round(float((W_cur[nb:] @ U_cur.T).max().item()), 4),
            )
        out_by_round[r_idx] = (P_r0, P_fin, health)
    return out_by_round


def run_for_shot(st: dict, ckpt_path: str, k_shot: int, regis_seed: int, device: torch.device) -> dict:
    t0 = time.time()
    nb, nn_ = st["num_base"], st["num_novel"]
    lv = st["rg"]
    Z, S10, u_idx, unlab_t = lv["Z"], lv["S10"], lv["u_idx"], lv["unlab"]

    print(f"\n==================== BMAX_FIX {st['dataset'].upper()} {k_shot}-shot (regis={regis_seed}) ====================", flush=True)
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
    Z_lab, y_lab, cls_counts = _pack_labeled_pools_with_counts(st["base_pools"], sup_pools, device)
    Z_u = Z[unlab_t & (~sup_mask_t)]

    results = {}

    # 0. Exact Baseline
    P_r0_base, P_fin_base = run_baseline_eb_tmm(
        st, sup, sup_pools, S10, u_idx, sup_u_pos, sup_u_y, device, lam_prox=1.2, lam_unk=0.35,
    )
    results["BASE_eb_tmm_lp1.2_lu0.35"] = _compute_full_diagnostics(
        st, sup, P_r0_base, P_fin_base, "BASE_eb_tmm", device,
    )

    # 1. Init collision-free U^(0) for M in {16, 32} + T=0 pure diffusion (zero Adam)
    U_cache = {}
    for M in (16, 32):
        U_cache[M] = init_collision_free_bg_kmeans(Z_u, W_ref, M=M, cos_cut=0.60, purge_cut=0.65, iters=20, seed=42)
        with torch.no_grad():
            P0 = _plan_b_log_probs(Z, W_ref, U_cache[M], 12.0, "B_max").exp()
            Q0 = support_clamped_open_diffuse(S10, P0, u_idx, sup_u_pos, sup_u_y, alpha=0.80, iters=20)
            h0 = dict(
                M=M, rounds=0,
                max_cos_init_all=round(float((W_ref @ U_cache[M].T).max().item()), 4),
                max_cos_ref=round(float((W_ref[nb:] @ U_cache[M].T).max().item()), 4),
                max_cos_fin=round(float((W_ref[nb:] @ U_cache[M].T).max().item()), 4),
            )
        tag0 = f"SingleT0_Bmax_M{M}"
        results[tag0] = _compute_full_diagnostics(st, sup, P0, Q0, tag0, device, extra=h0)

    # 2. Fixed B_max: Single-stage (T=1, zero alternation) vs 2-round alternating (T=2)
    for M in (16, 32):
        for lam_bg in (0.3, 0.5, 0.7, 1.0):
            for lam_pbg in (0.0, 0.2):
                outs = run_bmax_fixed_t1_t2(
                    Z, S10, u_idx, unlab_t, sup_mask_t, sup_u_pos, sup_u_y,
                    Z_lab, y_lab, cls_counts, W_ref, U_cache[M], nb, nn_,
                    lam_bg=lam_bg, lam_prox_bg=lam_pbg,
                )
                for r_idx, pfx in ((1, "SingleT1"), (2, "AltT2")):
                    P_r0, P_fin, health = outs[r_idx]
                    tag = f"{pfx}_Bmax_M{M}_lb{lam_bg:.1f}_pbg{lam_pbg:.1f}"
                    results[tag] = _compute_full_diagnostics(st, sup, P_r0, P_fin, tag, device, extra=health)

    print(f"[SHOT_DONE {st['dataset'].upper()} {k_shot}s] {len(results)} configs in {time.time()-t0:.1f}s", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["scpp", "sc200"])
    ap.add_argument("--shots", default="5,1")
    ap.add_argument("--regis-seed", type=int, default=10)
    ap.add_argument("--gpu", type=int, default=0)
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
        all_out["shots"][f"{k_shot}s"] = run_for_shot(st, ck, k_shot, args.regis_seed, device)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(all_out, f, indent=2)
    print(f"\n[ALL_DONE] Saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
