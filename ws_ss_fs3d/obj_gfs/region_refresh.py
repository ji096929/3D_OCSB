"""Mid-Training Region-Level OASB + Open-Set Absorbing CSR Refresh & Bridged Prototype Init.

Pure-3D, zero leakage, zero fold/shot branching, zero changes to M1 regions, zero spatial
context graph (`edge_dir` not required). Reuses the exact frozen Step-0 OASB+CSR core
(`delta_ood=1.0`, `tau_pi=0.45`) with adapted-head cross-scene mutual k-NN diffusion
(`tau_pi=0.0` at refresh to avoid double-counting empirical scene volume prior) and
parameter-free 0.5/0.5 temporal stabilization against the frozen Step-0 probabilities.
"""

import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from pointcept.datasets.transform import GridSample, CenterShift, NormalizeColor
from ws_ss_fs3d.core.paths import get_scannet_raw_root
from ws_ss_fs3d.methods.prototypes import pool_superpoints_eq1
from ws_ss_fs3d.obj_gfs.manifold_prop import build_cross_scene_mutual_knn, diffuse_manifold
from ws_ss_fs3d.obj_gfs.oasb_oscsr import (
    build_open_set_prior_probs,
    run_oasb_oscsr_probs,
    decode_probs_to_pseudo,
)


def build_region_refresh_bank(
    sp_obj: dict,
    novel_ids: list,
    prep_cache_path: str,
    dbase_sp_pt: str,
    region_cache_path: str,
    extra_cache_path: str,
    full_sp_dir: str,
    device: torch.device,
    delta_ood: float = 1.0,
    tau_pi: float = 0.45,
    post_prior: bool = True,
    seed: int = 42,
):
    """Preloads M1 frozen region assignments and computes the frozen Step-0 anchor Fn_0."""
    t0 = time.time()
    nov_lut = {int(n): i + 1 for i, n in enumerate(novel_ids)}
    u_scenes = sp_obj["unlabeled_all_scans"]

    ck = torch.load(prep_cache_path, map_location="cpu", weights_only=False)
    dbp = torch.load(dbase_sp_pt, map_location="cpu", weights_only=False)
    rc = torch.load(region_cache_path, map_location="cpu", weights_only=False)
    sp_cache = dict(ck["sp_cache"])
    u_map = dict(ck["u_light_map"])
    reg_scenes = dict(rc["scenes"])
    if extra_cache_path and os.path.isfile(extra_cache_path):
        ex = torch.load(extra_cache_path, map_location="cpu", weights_only=False)
        for k, v in ex["sp_cache"].items():
            sp_cache.setdefault(k, v)
        for k, v in ex["u_light_map"].items():
            u_map.setdefault(k, v)
        for k, v in ex["reg_scenes"].items():
            reg_scenes.setdefault(k, v)

    A = rc["A"].to(device)
    z_db = F.normalize(F.normalize(dbp["z_sp"].float(), dim=-1).to(device) @ A, dim=-1)
    y_db = dbp["y_b"].long().to(device)
    base_pools = [z_db[y_db == b] for b in range(10)]

    cz_sp, cz_ob = {c: [] for c in range(1, 11)}, {c: [] for c in range(1, 11)}
    by_sc = {}
    for it in sp_obj["support"]:
        by_sc.setdefault(it["scene_id"], []).append(it)
    for sc, items in by_sc.items():
        zs_raw_t, vs_t = sp_cache[sc]
        sp_full = np.load(os.path.join(full_sp_dir, "train", f"{sc}.npz"))["sp_ids"].astype(np.int32)
        raw_seg = np.load(os.path.join(get_scannet_raw_root(), "train", sc, "segment20.npy")).astype(np.int32)
        raw_inst = np.load(os.path.join(get_scannet_raw_root(), "train", sc, "instance.npy")).astype(np.int32)
        nsp = zs_raw_t.shape[0]
        zs_wh = F.normalize(F.normalize(zs_raw_t.float(), dim=-1).to(device) @ A, dim=-1).cpu().numpy()
        tot = np.bincount(sp_full, minlength=nsp)
        for it in items:
            oid, iid = int(it["orig_class_id"]), int(it["instance_id"])
            ni = nov_lut[oid]
            m = (raw_seg == oid) & (raw_inst == iid)
            if not m.any():
                continue
            bc = np.bincount(sp_full[m], minlength=nsp)
            sel = (vs_t.numpy() > 0) & (bc >= 5) & (bc >= 0.4 * np.maximum(tot, 1))
            if not sel.any():
                sel = (vs_t.numpy() > 0) & (bc > 0)
            if sel.any():
                cz_sp[ni].append(torch.from_numpy(zs_wh[sel].astype(np.float32)))
            step_s = max(1, int(m.sum()) // 5000)
            z_o = zs_wh[sp_full[m][::step_s]].mean(axis=0)
            z_o = z_o / max(np.linalg.norm(z_o), 1e-6)
            cz_ob[ni].append(torch.from_numpy(z_o.astype(np.float32)))
    sup_sp_pools = [torch.cat(cz_sp[c], 0).to(device) for c in range(1, 11)]
    sup_ob_pools = [torch.stack(cz_ob[c], 0).to(device) for c in range(1, 11)]
    sup_mixed = [
        torch.cat(
            [sup_sp_pools[i], sup_ob_pools[i].repeat(max(1, sup_sp_pools[i].shape[0] // sup_ob_pools[i].shape[0]), 1)],
            0,
        )
        for i in range(10)
    ]

    rg_z_l, rg_val_l, rg_vox_l, rg_sc_l, rg_offs = [], [], [], [], [0]
    u_ridx_list, u_vgt_list, r_sp_list, n_reg_list = [], [], [], []
    for si, sc in enumerate(u_scenes):
        rs, it = reg_scenes[sc], u_map[sc]
        r_sp = rs["r_sp"].astype(np.int32)
        z_r = rs["z_r"].astype(np.float32)
        r_vox = rs["r_vox"].astype(np.int64)
        n_r = z_r.shape[0]
        rg_z_l.append(torch.from_numpy(z_r))
        rg_val_l.append(r_vox > 0)
        rg_vox_l.append(r_vox)
        rg_sc_l.append(np.full(n_r, si, dtype=np.int32))
        rg_offs.append(rg_offs[-1] + n_r)
        r_sp_list.append(r_sp)
        n_reg_list.append(n_r)
        u_ridx_list.append(r_sp[it["v_sp"]].astype(np.int32))
        u_vgt_list.append(it["v_gt"])

    Z_u = F.normalize(torch.cat(rg_z_l, 0).to(device), dim=-1)
    val_np = np.concatenate(rg_val_l)
    vox_sizes = np.concatenate(rg_vox_l)
    val_t = torch.from_numpy(val_np).to(device)
    vox_t = torch.from_numpy(vox_sizes).to(device)
    sc_u = torch.from_numpy(np.concatenate(rg_sc_l)).to(device)

    Fn_0, mass_0 = run_oasb_oscsr_probs(
        Z_u, val_t, vox_t, sc_u, base_pools, sup_mixed,
        delta_ood=delta_ood, tau_pi=tau_pi, post_prior=post_prior,
        k_knn=20, gamma=3.0, alpha_em=0.75, alpha_final=0.80, seed=seed,
    )
    del Z_u, val_t, vox_t, sc_u, base_pools, sup_mixed, z_db, A
    torch.cuda.empty_cache()

    print(f"[REFRESH_BANK_INIT] u_scenes={len(u_scenes)} n_reg={rg_offs[-1]} ({time.time()-t0:.1f}s)", flush=True)
    return dict(
        u_scenes=u_scenes,
        rg_offs=rg_offs,
        val_np=val_np,
        vox_sizes=vox_sizes,
        sc_u_np=np.concatenate(rg_sc_l),
        r_sp_list=r_sp_list,
        n_reg_list=n_reg_list,
        u_ridx_list=u_ridx_list,
        u_vgt_list=u_vgt_list,
        full_sp_dir=full_sp_dir,
        delta_ood=delta_ood,
        Fn_0=Fn_0,
        mass_0=mass_0,
        reg_sp_map={sc: r_sp_list[i] for i, sc in enumerate(u_scenes)},
    )


@torch.no_grad()
def apply_bridged_proto_init(
    model,
    pseudo_npz,
    prep_cache_path: str,
    extra_cache_path: str,
    u_scenes: list,
    num_base_head: int,
    num_novel: int,
    device: torch.device,
):
    """Initializes novel cosine head rows by 0.5/0.5 blend of support prototype and
    CSR-weighted bridged U centroid in Step-0 unwhitened feature space.
    """
    ck = torch.load(prep_cache_path, map_location="cpu", weights_only=False)
    sp_cache = dict(ck["sp_cache"])
    u_map = dict(ck["u_light_map"])
    if extra_cache_path and os.path.isfile(extra_cache_path):
        ex = torch.load(extra_cache_path, map_location="cpu", weights_only=False)
        for k, v in ex["sp_cache"].items():
            sp_cache.setdefault(k, v)
        for k, v in ex["u_light_map"].items():
            u_map.setdefault(k, v)

    D = model.head.weight.shape[1]
    sums = torch.zeros((num_novel, D), dtype=torch.float64)
    wsums = torch.zeros((num_novel,), dtype=torch.float64)
    for sc in u_scenes:
        pk, wk = f"{sc}__p", f"{sc}__w"
        if pk not in pseudo_npz:
            continue
        vp = np.asarray(pseudo_npz[pk], dtype=np.int32)
        vw_raw = pseudo_npz[wk]
        vw = (vw_raw.astype(np.float32) / 255.0) if vw_raw.dtype == np.uint8 else np.asarray(vw_raw, dtype=np.float32)
        m = (vp > 0) & (vw > 0.0)
        if not m.any():
            continue
        zs_raw, _ = sp_cache[sc]
        v_sp = u_map[sc]["v_sp"]
        zs_n = F.normalize(zs_raw.float(), dim=-1).numpy()
        for c in range(1, num_novel + 1):
            mc = m & (vp == c)
            if not mc.any():
                continue
            sp_w = np.bincount(v_sp[mc], weights=vw[mc], minlength=zs_n.shape[0])
            nz = sp_w > 0
            if nz.any():
                sums[c - 1] += torch.from_numpy((zs_n[nz] * sp_w[nz, None]).sum(axis=0))
                wsums[c - 1] += float(sp_w[nz].sum())

    W = model.head.weight.data
    n_blended = 0
    for c in range(num_novel):
        if wsums[c] >= 5.0 and sums[c].norm().item() > 1e-6:
            p_sup = F.normalize(W[num_base_head + c].float(), dim=-1)
            p_br = F.normalize(sums[c].float().to(device), dim=-1)
            W[num_base_head + c] = F.normalize(0.5 * p_sup + 0.5 * p_br, dim=-1).to(W.dtype)
            n_blended += 1
    print(f"[PROTO_INIT] Blended Step-0 OASB+CSR bridged centroids into {n_blended}/{num_novel} novel head rows", flush=True)


@torch.no_grad()
def run_region_oasb_refresh(
    model,
    bank: dict,
    device: torch.device,
    step_tag: int = 0,
):
    """Mid-training region-level OASB + Open-Set Absorbing CSR refresh (head_nopri).

    Forwards only unlabeled scenes U through the adapted PTv3 backbone, builds the
    adapted cross-scene mutual k-NN graph on M1 region features, applies 1 pass of
    21-channel open-set absorbing diffusion (`delta_ood=1.0`, `tau_pi=0.0`), and
    stabilizes 0.5/0.5 with frozen Step-0 probabilities.
    """
    t0 = time.time()
    was_train = model.training
    model.eval()

    cs1 = CenterShift(apply_z=True)
    gs = GridSample(grid_size=0.02, hash_type="fnv", mode="train", keys=("coord", "color", "normal"), return_grid_coord=True, return_inverse=True)
    cs2 = CenterShift(apply_z=False)
    nc = NormalizeColor()
    full_sp_dir = bank["full_sp_dir"]
    raw_train_root = os.path.join(get_scannet_raw_root(), "train")

    reg_h_l, reg_lg_l = [], []
    for i, sc in enumerate(bank["u_scenes"]):
        sc_dir = os.path.join(raw_train_root, sc)
        coord = np.load(os.path.join(sc_dir, "coord.npy")).astype(np.float32)
        color = np.load(os.path.join(sc_dir, "color.npy")).astype(np.float32)
        normal = np.load(os.path.join(sc_dir, "normal.npy")).astype(np.float32)
        d = nc(cs2(gs(cs1(dict(coord=coord, color=color, normal=normal)))))
        inv = d["inverse"].astype(np.int32)
        fidx = np.zeros(d["coord"].shape[0], dtype=np.int32)
        fidx[inv] = np.arange(inv.shape[0], dtype=np.int32)
        feat = np.concatenate([d["color"], d["normal"]], axis=1).astype(np.float32)
        inp = dict(
            coord=torch.from_numpy(d["coord"].astype(np.float32)).to(device),
            grid_coord=torch.from_numpy(d["grid_coord"].astype(np.int32)).to(device),
            feat=torch.from_numpy(feat).to(device),
            offset=torch.tensor([d["coord"].shape[0]], dtype=torch.long, device=device),
        )
        h_v = F.normalize(model.extract_feat(inp).float(), dim=-1)
        sp_full = np.load(os.path.join(full_sp_dir, "train", f"{sc}.npz"))["sp_ids"].astype(np.int32)
        v_sp = sp_full[fidx].astype(np.int32)
        r_sp = bank["r_sp_list"][i]
        n_r = bank["n_reg_list"][i]
        v_reg = torch.from_numpy(r_sp[np.minimum(v_sp, r_sp.shape[0] - 1)]).long().to(device)
        h_r, _, _ = pool_superpoints_eq1(h_v, v_reg, n_r)
        h_r = F.normalize(h_r, dim=-1)
        reg_h_l.append(h_r.cpu())
        reg_lg_l.append(model.head(h_r).cpu())

    t_u = time.time() - t0
    H_u = torch.cat(reg_h_l, dim=0).to(device)
    LG_u = torch.cat(reg_lg_l, dim=0).to(device)
    vox_t = torch.from_numpy(bank["vox_sizes"]).to(device)
    sc_u = torch.from_numpy(bank["sc_u_np"]).to(device)

    S_ad, _ = build_cross_scene_mutual_knn(H_u, sc_u, k=20, gamma=3.0)
    P_in, _ = build_open_set_prior_probs(LG_u, vox_t, delta_ood=bank["delta_ood"], tau_pi=0.0)
    F_f = diffuse_manifold(S_ad, P_in, alpha=0.80, iters=20)
    F_mass = F_f.sum(dim=1, keepdim=True)
    Fn_ad = (F_f / F_mass.clamp(min=1e-6)).cpu()
    mass_ad = F_mass.squeeze(1).clamp(0.0, 1.0).cpu()
    del H_u, LG_u, S_ad, P_in, F_f

    Fn_stab = 0.5 * bank["Fn_0"] + 0.5 * Fn_ad
    mass_stab = 0.5 * bank["mass_0"] + 0.5 * mass_ad
    pseudo_dict, diag = decode_probs_to_pseudo(
        Fn_stab, mass_stab, bank["val_np"], bank["vox_sizes"],
        bank["u_scenes"], bank["rg_offs"], bank["u_ridx_list"], bank["u_vgt_list"],
    )
    diag["step"] = step_tag
    diag["mode"] = "head_nopri"
    diag["sec"] = round(time.time() - t0, 1)
    print(
        f"  [REG_REFRESH step {step_tag} mode=head_nopri] P={diag['prec']:.1f}% R={diag['rec']:.1f}% "
        f"mIoU_U={diag['miou_u']:.2f}% (u_ext={t_u:.1f}s tot={diag['sec']:.1f}s)",
        flush=True,
    )
    if was_train:
        model.train()
    torch.cuda.empty_cache()
    return pseudo_dict, diag
