"""Stage-II Base-Only Episodic Meta-Training of W_phi (Eq 16–19 of 3D OCSB原始idea.md).

Strictly enforces ALL Red-Team Audit & zero-leakage guarantees:
  - Uses ONLY the 40% D_base rooms (226 physical rooms, zero overlap with D_adapt or val).
  - Uses ONLY the 10 Base classes of the fold; all 10 Novel classes + ScanNet -1 are strictly -1.
  - Fixes N_ep = 5 (Audit Fix #2): 5 random Base classes as foreground 1..5, remaining 5 Base
    classes as clean multi-class Background 0 (zero -1 leakage into Background).
  - Uses FROZEN P_0 (Audit Fix #3): q_R, c0_hat, B_c, C_c, omega_R, P_c are computed from
    W_phi = I (detached) so W_phi cannot reward-hack Eq (16)/(17).
  - Per-voxel projection + L2-Norm BEFORE superpoint pooling (Audit Fix #5).
  - Hard-negative sampling D_c in Eq (17) + raw_seg >= 0 support negative controls (Audit Fix #6).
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

_BASE = os.environ.get("WS_BASE_DIR", "/data01/jh")
sys.path.insert(0, os.path.join(_BASE, "code/3D_OCSB_v2"))

from ws_ss_fs3d.bridging.run_bridging_eval import load_raw_labels
from ws_ss_fs3d.ocsb_v1.ocsb_core import (
    ResidualProjection,
    extract_raw_voxel_feat,
    project_voxels,
    pool_superpoints_eq1,
    compute_support_prototypes_eq2,
    build_support_negative_controls_eq8,
    select_bridges_stratified,
    run_oasb_csr_eq5_to_13,
    build_class_memory_eq14,
    score_query_points_eq15,
)


def room_prefix(scene_id: str) -> str:
    return scene_id.split("_")[0]


def load_base_scene(args_tuple):
    sc, cache_dir, base_ids, layer = args_tuple
    npz = np.load(os.path.join(cache_dir, "train", f"{sc}.npz"))
    h_vox = extract_raw_voxel_feat(npz, layer).astype(np.float16)
    inv = npz["inverse_idx"]
    sp_ids_full = npz["sp_ids"]
    n_vox = h_vox.shape[0]
    n_sp = int(npz["sp_sizes"].shape[0])
    first_idx = np.zeros(n_vox, dtype=np.int32)
    first_idx[inv] = np.arange(inv.shape[0], dtype=np.int32)
    v_sp = sp_ids_full[first_idx].astype(np.int32)

    raw_seg, raw_inst = load_raw_labels("scannet20", "train", sc)
    v_raw = raw_seg[first_idx].astype(np.int16)
    v_inst = raw_inst[first_idx].astype(np.int32)

    # Map ONLY the 10 Base classes to 0..9; ALL 10 Novel classes & raw -1 stay -1!
    base_lut = np.full(256, -1, dtype=np.int16)
    for b_idx, cid in enumerate(base_ids):
        base_lut[cid] = b_idx
    v_base = np.where((v_raw >= 0) & (v_raw < 256), base_lut[np.clip(v_raw, 0, 255)], -1).astype(np.int16)

    present_base = [int(b) for b in np.unique(v_base[v_base >= 0]) if int((v_base == b).sum()) >= 20]
    return dict(
        scene_id=sc,
        prefix=room_prefix(sc),
        n_vox=n_vox,
        n_sp=n_sp,
        h_vox=h_vox,
        v_sp=v_sp,
        v_raw=v_raw,
        v_inst=v_inst,
        v_base=v_base,
        present_base=present_base,
    )


def map_episode_labels(v_base: np.ndarray, fg_base_indices: list) -> np.ndarray:
    """Maps 5 chosen Base classes -> 1..5, remaining 5 Base classes -> 0 (clean Bg), Novel/-1 -> -1."""
    out = np.full(v_base.shape[0], -1, dtype=np.int64)
    valid = v_base >= 0
    out[valid] = 0
    for ep_cls, b_idx in enumerate(fg_base_indices, start=1):
        out[v_base == b_idx] = ep_cls
    return out


def make_support_1shot_labels(sc_dict: dict, target_b_idx: int, target_ep_cls: int, fg_base_indices: list, rng) -> np.ndarray:
    """Exact 1-shot support labeling for one base class: 1 instance -> target_ep_cls, 5 bg base classes -> 0, other fg -> -1."""
    v_base = sc_dict["v_base"]
    v_inst = sc_dict["v_inst"]
    ep_full = map_episode_labels(v_base, fg_base_indices)
    sup_lbl = np.full(v_base.shape[0], -1, dtype=np.int64)
    sup_lbl[ep_full == 0] = 0
    m_cls = v_base == target_b_idx
    insts = np.unique(v_inst[m_cls])
    valid_insts = [int(iid) for iid in insts if int((m_cls & (v_inst == iid)).sum()) >= 20]
    if valid_insts:
        chosen = valid_insts[int(rng.integers(0, len(valid_insts)))]
        sup_lbl[m_cls & (v_inst == chosen)] = target_ep_cls
    else:
        sup_lbl[m_cls] = target_ep_cls
    return sup_lbl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-json", required=True)
    ap.add_argument("--dbase-json", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--layer", default="dec0", choices=["dec0", "dec2", "dec0_dec2"])
    ap.add_argument("--tau", type=float, default=0.10)
    ap.add_argument("--tau-b", type=float, default=0.50)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--beta-omit", type=float, default=2.0)
    ap.add_argument("--lambda-o", type=float, default=1.0)
    ap.add_argument("--lambda-s", type=float, default=0.5)
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--u-rooms", type=int, default=10)
    ap.add_argument("--q-rooms", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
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
    assert len(base_ids) == 10

    dbase_obj = json.load(open(args.dbase_json, "r", encoding="utf-8"))
    dbase_scans = dbase_obj["d_base_scans"] if "d_base_scans" in dbase_obj else dbase_obj["d_base_rooms"]

    # Hard zero-leakage assertion: ZERO overlap with D_adapt or val!
    adapt_prefixes = set(room_prefix(sc) for sc in cfg["splits"][0]["unlabeled_all_scans"])
    for it in cfg["splits"][0]["support"]:
        adapt_prefixes.add(room_prefix(it["scene_id"]))
    val_prefixes = set(room_prefix(sc) for sc in cfg["query_val_scenes"])

    # If dbase_json stores physical room prefixes, expand via cache dir train/*.npz
    if len(dbase_scans) < 300 and "_" not in dbase_scans[0]:
        allowed_pref = set(dbase_scans)
        all_train = sorted(f[:-4] for f in os.listdir(os.path.join(args.cache_dir, "train")) if f.endswith(".npz"))
        dbase_scans = [sc for sc in all_train if room_prefix(sc) in allowed_pref]

    dbase_prefixes = set(room_prefix(sc) for sc in dbase_scans)
    assert len(dbase_prefixes & adapt_prefixes) == 0, "LEAKAGE: D_base overlaps D_adapt!"
    assert len(dbase_prefixes & val_prefixes) == 0, "LEAKAGE: D_base overlaps val!"
    print(f"[ZERO_LEAK_OK] D_base={len(dbase_scans)} scans ({len(dbase_prefixes)} rooms), base_ids={base_ids}", flush=True)

    tasks = [(sc, args.cache_dir, base_ids, args.layer) for sc in dbase_scans]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        scenes = list(ex.map(load_base_scene, tasks))
    D = scenes[0]["h_vox"].shape[1]
    print(f"[LOADED] {len(scenes)} D_base scenes (D={D}) in {time.time() - t0:.1f}s", flush=True)

    # Index scenes by present base class
    by_base_cls = {b: [] for b in range(10)}
    for idx, sc in enumerate(scenes):
        for b in sc["present_base"]:
            by_base_cls[b].append(idx)

    # Hold out 20% of D_base physical rooms for internal base-episode monitoring (still inside D_base!)
    all_prefs = sorted(dbase_prefixes)
    rng_split = np.random.default_rng(123)
    perm_p = rng_split.permutation(len(all_prefs))
    val_pref_set = set(all_prefs[i] for i in perm_p[:max(1, len(all_prefs) // 5)])
    train_indices = [i for i, s in enumerate(scenes) if s["prefix"] not in val_pref_set]

    proj = ResidualProjection(D).to(device)
    opt = torch.optim.AdamW(proj.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.episodes, eta_min=args.lr * 0.05)

    N_ep = 5  # Audit Fix #2: strictly 5 fg + 5 clean bg base classes
    num_cls_ep = N_ep + 1
    history = []
    omit_rates = []

    for ep in range(1, args.episodes + 1):
        proj.train()
        fg_bases = [int(x) for x in rng.choice(10, size=N_ep, replace=False)]

        # Sample disjoint rooms for S_ep (5 rooms, 1 per fg class), U^m_ep, Q_ep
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
                u_indices.append(idx)
                used_prefs.add(pf)
            elif len(q_indices) < args.q_rooms:
                q_indices.append(idx)
                used_prefs.add(pf)
            else:
                break
        if len(u_indices) < args.u_rooms or len(q_indices) < args.q_rooms:
            continue

        # Prepare S_ep (both frozen & projected)
        z_sup_f, z_sup_p, y_sup_t, r_sup_t, vsp_sup_t, nsp_sup = [], [], [], [], [], []
        for ep_c, (b_idx, sc_i) in enumerate(zip(fg_bases, s_indices), start=1):
            sc = scenes[sc_i]
            h_t = torch.from_numpy(sc["h_vox"].astype(np.float32)).to(device)
            with torch.no_grad():
                zf = project_voxels(h_t, None)
            zp = project_voxels(h_t, proj)
            y_s = make_support_1shot_labels(sc, b_idx, ep_c, fg_bases, rng)
            z_sup_f.append(zf)
            z_sup_p.append(zp)
            y_sup_t.append(torch.from_numpy(y_s).to(device))
            r_sup_t.append(torch.from_numpy(sc["v_raw"].astype(np.int64)).to(device))
            vsp_sup_t.append(torch.from_numpy(sc["v_sp"].astype(np.int64)).to(device))
            nsp_sup.append(sc["n_sp"])

        with torch.no_grad():
            p_s_frozen = compute_support_prototypes_eq2(z_sup_f, y_sup_t, num_cls_ep, device)
        p_s = compute_support_prototypes_eq2(z_sup_p, y_sup_t, num_cls_ep, device)
        neg_controls = build_support_negative_controls_eq8(
            z_sup_p, y_sup_t, r_sup_t, vsp_sup_t, nsp_sup, N_ep, min_neg_vox=5
        )

        # Prepare U^m_ep superpoints (frozen for P_0, differentiable through W_phi for OASB/CSR)
        z_sp_f_list, z_sp_p_list, valid_list, sp_y_dist_list = [], [], [], []
        for sc_i in u_indices:
            sc = scenes[sc_i]
            h_t = torch.from_numpy(sc["h_vox"].astype(np.float32)).to(device)
            v_sp_t = torch.from_numpy(sc["v_sp"].astype(np.int64)).to(device)
            with torch.no_grad():
                zf = project_voxels(h_t, None)
                zsf, val_sp, _ = pool_superpoints_eq1(zf, v_sp_t, sc["n_sp"])
            zp = project_voxels(h_t, proj)
            zsp, _, _ = pool_superpoints_eq1(zp, v_sp_t, sc["n_sp"])
            z_sp_f_list.append(zsf)
            z_sp_p_list.append(zsp)
            valid_list.append(val_sp)

            # Soft true distribution y_R(c) for Eq (16) (ONLY over valid Base voxels y >= 0, excluding -1!)
            y_u = map_episode_labels(sc["v_base"], fg_bases)
            y_dist = np.zeros((sc["n_sp"], num_cls_ep), dtype=np.float32)
            m_val = y_u >= 0
            if m_val.any():
                np.add.at(y_dist, (sc["v_sp"][m_val], y_u[m_val]), 1.0)
            sp_y_dist_list.append(y_dist)

        z_sp_f = torch.cat(z_sp_f_list, dim=0)
        z_sp_p = torch.cat(z_sp_p_list, dim=0)
        valid_sp = torch.cat(valid_list, dim=0)
        y_cnt_np = np.concatenate(sp_y_dist_list, axis=0)
        y_tot_np = y_cnt_np.sum(axis=1)
        has_gt_sp = torch.from_numpy(y_tot_np > 0).to(device) & valid_sp
        y_dist_t = torch.from_numpy(y_cnt_np / np.maximum(y_tot_np[:, None], 1.0)).to(device)
        c_star = y_dist_t.argmax(dim=-1)  # majority true class in {0..5}

        # Audit Fix #3: Strictly FROZEN initial predictor P_0
        with torch.no_grad():
            q_R = F.softmax((z_sp_f @ p_s_frozen.T) / args.tau, dim=-1)
            c0_hat = q_R.argmax(dim=-1)
            bridges = select_bridges_stratified(c0_hat, q_R, valid_sp, N_ep, tau_b=args.tau_b, max_bridges=256)

        # Forward OASB + CSR (Eq 5–13, differentiable to W_phi)
        res = run_oasb_csr_eq5_to_13(
            z_sp_p, valid_sp, p_s, q_R, c0_hat, bridges, neg_controls,
            tau=args.tau, kappa=args.kappa, differentiable=True,
        )

        # Eq (16): Omission-Aware Recovery Loss L_omit
        log_P_bar = F.log_softmax(res["s_bar"], dim=-1)
        is_omitted_fg = has_gt_sp & (c_star > 0) & (c0_hat != c_star)
        tot_fg_sp = int((has_gt_sp & (c_star > 0)).sum().item())
        omit_rate = float(is_omitted_fg.sum().item()) / max(tot_fg_sp, 1)
        omit_rates.append(omit_rate)

        omega_R = 1.0 + args.beta_omit * is_omitted_fg.float()
        ce_sp = -(y_dist_t * log_P_bar).sum(dim=-1)
        L_omit = (omega_R[has_gt_sp] * ce_sp[has_gt_sp]).mean() if has_gt_sp.any() else (z_sp_p.sum() * 0.0)

        # Eq (17): Bridge Selectivity Loss L_select with Hard-Negative sampling D_c (Audit Fix #6)
        sel_losses = []
        v_max = res["v_max"]
        for c in range(1, N_ep + 1):
            if bridges[c].numel() == 0:
                continue
            p_mask = has_gt_sp & (c_star == c) & (c0_hat != c)
            d_mask = has_gt_sp & (c_star != c)
            if not p_mask.any() or not d_mask.any():
                continue
            v_pos = v_max[p_mask, c]
            v_neg_all = v_max[d_mask, c]
            k_hard = min(int(v_neg_all.numel()), max(32, 4 * int(v_pos.numel())))
            v_neg_hard = torch.topk(v_neg_all, k=k_hard).values
            sel_losses.append(F.softplus(-v_pos).mean() + F.softplus(v_neg_hard).mean())
        L_select = torch.stack(sel_losses).mean() if sel_losses else (z_sp_p.sum() * 0.0)

        # Eq (14)–(15) & Eq (18): Query Segmentation Loss L_seg
        mem = build_class_memory_eq14(z_sp_p, bridges, res["w_B"], res["w_C"], N_ep, top_m=64)
        q_ce_list = []
        for sc_i in q_indices:
            sc = scenes[sc_i]
            y_q_np = map_episode_labels(sc["v_base"], fg_bases)
            m_q = y_q_np >= 0
            if not m_q.any():
                continue
            h_q = torch.from_numpy(sc["h_vox"][m_q].astype(np.float32)).to(device)
            y_q = torch.from_numpy(y_q_np[m_q]).to(device)
            # Subsample query voxels if huge to keep episode step fast & balanced
            if h_q.shape[0] > 16384:
                sel_q = torch.randperm(h_q.shape[0], device=device)[:16384]
                h_q, y_q = h_q[sel_q], y_q[sel_q]
            z_q = project_voxels(h_q, proj)
            lg_q = score_query_points_eq15(z_q, p_s, mem, tau=args.tau)
            q_ce_list.append(F.cross_entropy(lg_q, y_q))
        L_seg = torch.stack(q_ce_list).mean() if q_ce_list else (z_sp_p.sum() * 0.0)

        # Eq (19): Overall Objective
        loss = L_seg + args.lambda_o * L_omit + args.lambda_s * L_select
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(proj.parameters(), 2.0)
        opt.step()
        sched.step()

        if ep % 50 == 0 or ep == 1:
            w_norm = float(proj.proj.weight.detach().norm().item())
            rec_row = dict(
                ep=ep, loss=round(float(loss.item()), 4),
                L_seg=round(float(L_seg.item()), 4),
                L_omit=round(float(L_omit.item()), 4),
                L_select=round(float(L_select.item()), 4),
                omit_rate=round(float(np.mean(omit_rates[-50:])), 4),
                w_norm=round(w_norm, 4),
            )
            history.append(rec_row)
            print(
                f"  [ep {ep:4d}/{args.episodes}] loss={rec_row['loss']:.3f} "
                f"(seg={rec_row['L_seg']:.3f} omit={rec_row['L_omit']:.3f} sel={rec_row['L_select']:.3f}) "
                f"omit_rate={100*rec_row['omit_rate']:.1f}% |W|={w_norm:.3f} ({time.time()-t0:.0f}s)",
                flush=True,
            )

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, f"wphi_{args.layer}.pth")
    torch.save(proj.state_dict(), ckpt_path)
    log_path = os.path.join(args.out_dir, f"wphi_{args.layer}_log.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), history=history, mean_omit_rate=round(float(np.mean(omit_rates)), 4)), f, indent=2)
    print(f"[SAVED] {ckpt_path} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
