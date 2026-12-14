"""ScanNet200 (12 Base / 45 Novel) official GFS-VL benchmark:
1. Extract frozen Stage-1 PTv3 (scannet200/ptv3_bk) dec0+dec2 features & geometric superpoints on all 1,201 train scenes.
2. Build Module-1 pure-3D semantic-boundary regions (strictly trained on labeled 12 Base classes, ZERO instance.npy).
3. Run bit-exact zero-training cross-dataset probe on BOTH 5-shot and 1-shot (sc200_regis_{5,1}_10.txt),
   explicitly checking:
     - P0_raw_sp_dec0    : Raw superpoint dec0 prototype (ZERO M1, ZERO dec2, ZERO whitening)
     - P2_sp_wh192       : Raw superpoint + dec0+dec2 + Base whitening A (ZERO M1 region merging!)
     - P3_m1_proto       : M1 region merging + whitening A + prototype (checks (-1,-1) tabletop over-merging risk!)
     - PX_lam1_sp_gmm    : Unified Proximal OAB + Direct Tail-GMM directly on SUPERPOINTS (no M1 merging)
     - PX_lam1_m1_oab    : Unified Proximal OAB on M1 regions (no SR)
     - PX_lam1_m1_gmm    : Unified Proximal OAB + Direct Tail-GMM on M1 regions (full unified method!)
   Strictly masks same physical room (sceneXXXX_00/_01/_02 -> sceneXXXX) in cross-scene graph S_unlab.
"""

import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from ws_ss_fs3d.core.paths import setup_sys_path

setup_sys_path()

from pointcept.datasets.preprocessing.scannet.meta_data.scannet200_constants import (  # noqa: E402
    CLASS_LABELS_200,
    CLASS_LABELS_BASE,
    CLASS_LABELS_BASE_NOVEL,
)
from pointcept.datasets.transform import CenterShift, GridSample, NormalizeColor  # noqa: E402
from ws_ss_fs3d.core.ptv3_extractor import PTv3FeatureHooks, build_ptv3_model  # noqa: E402
from ws_ss_fs3d.core.superpoints import build_geometric_superpoints, build_spatial_adjacency  # noqa: E402
from ws_ss_fs3d.methods.bridging import compute_dbase_within_metric  # noqa: E402
from ws_ss_fs3d.obj_gfs.edge_cutter import (  # noqa: E402
    build_edge_features,
    extract_sp_geom_stats,
    group_superpoints_avg_linkage,
    predict_edge_probs,
    train_boundary_cutter,
)
from ws_ss_fs3d.obj_gfs.manifold_prop import build_cross_scene_mutual_knn  # noqa: E402
from ws_ss_fs3d.std_gfs.unified_prox_oab import run_unified_osem, run_unified_prox_oab_sr  # noqa: E402


BASE_NAMES = list(CLASS_LABELS_BASE)
NOVEL_NAMES = [x for x in CLASS_LABELS_BASE_NOVEL if x not in CLASS_LABELS_BASE]
NUM_BASE = len(BASE_NAMES)    # 12
NUM_NOVEL = len(NOVEL_NAMES)  # 45
BASE_NAME_TO_IDX = {n: i for i, n in enumerate(BASE_NAMES)}
NOVEL_NAME_TO_IDX = {n: i for i, n in enumerate(NOVEL_NAMES)}

BASE_LUT_200 = np.full(len(CLASS_LABELS_200), -1, dtype=np.int32)
NOVEL_LUT_200 = np.full(len(CLASS_LABELS_200), -1, dtype=np.int32)
ORIG200_TO_NOVEL_IDX = {}
for _i, _name in enumerate(CLASS_LABELS_200):
    if _name in BASE_NAME_TO_IDX:
        BASE_LUT_200[_i] = BASE_NAME_TO_IDX[_name]
    elif _name in NOVEL_NAME_TO_IDX:
        NOVEL_LUT_200[_i] = NOVEL_NAME_TO_IDX[_name]
        ORIG200_TO_NOVEL_IDX[_i] = NOVEL_NAME_TO_IDX[_name]


def map_raw_sc200(seg_1d: np.ndarray, lut: np.ndarray) -> np.ndarray:
    out = np.full(seg_1d.shape, -1, dtype=np.int32)
    m = (seg_1d >= 0) & (seg_1d < lut.shape[0])
    out[m] = lut[seg_1d[m]]
    return out


def scene_to_room(scene_name: str) -> str:
    return scene_name.split("_")[0]


def _norm_sp_192(sp_d0: np.ndarray, sp_d2: np.ndarray) -> np.ndarray:
    d0 = sp_d0.astype(np.float32)
    d2 = sp_d2.astype(np.float32)
    d0 = d0 / np.maximum(np.linalg.norm(d0, axis=1, keepdims=True), 1e-6)
    d2 = d2 / np.maximum(np.linalg.norm(d2, axis=1, keepdims=True), 1e-6)
    z = np.concatenate([d0, d2], axis=1)
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-6)


@torch.no_grad()
def extract_sc200_train_cache(
    data_root: str,
    ckpt_path: str,
    cache_dir: str,
    device: torch.device,
    grid_size: float = 0.02,
    sp_voxel: float = 0.08,
    sp_normal_cos: float = 0.85,
):
    os.makedirs(cache_dir, exist_ok=True)
    split_root = os.path.join(data_root, "train")
    scenes = sorted([d for d in os.listdir(split_root) if os.path.isdir(os.path.join(split_root, d))])
    todo = [s for s in scenes if not os.path.isfile(os.path.join(cache_dir, f"{s}.npz"))]
    print(f"[EXTRACT_SC200] total={len(scenes)} cached={len(scenes)-len(todo)} todo={len(todo)}", flush=True)
    if not todo:
        return scenes

    seg_model = build_ptv3_model(ckpt_path, num_classes=NUM_BASE, device=device)
    backbone = seg_model.backbone
    backbone.eval()
    hooks = PTv3FeatureHooks(backbone)

    cs_z = CenterShift(apply_z=True)
    gs = GridSample(
        grid_size=grid_size, hash_type="fnv", mode="train",
        keys=("coord", "color", "normal"),
        return_grid_coord=True, return_inverse=True,
    )
    cs_no = CenterShift(apply_z=False)
    nc = NormalizeColor()

    t0 = time.time()
    for idx, sc in enumerate(todo, 1):
        d = os.path.join(split_root, sc)
        coord = np.load(os.path.join(d, "coord.npy")).astype(np.float32)
        color = np.load(os.path.join(d, "color.npy")).astype(np.float32)
        normal = np.load(os.path.join(d, "normal.npy")).astype(np.float32)

        dd = cs_z(dict(coord=coord.copy(), color=color.copy(), normal=normal.copy()))
        dd = gs(dd)
        inv = dd["inverse"].astype(np.int32)
        v_coord_raw = dd["coord"].astype(np.float32)
        v_color_raw = dd["color"].astype(np.float32)
        v_normal_raw = dd["normal"].astype(np.float32)

        dd_in = nc(cs_no(dict(coord=v_coord_raw.copy(), grid_coord=dd["grid_coord"], color=v_color_raw.copy(), normal=v_normal_raw.copy())))
        feat = np.concatenate([dd_in["color"], dd_in["normal"]], axis=1).astype(np.float32)

        batch = dict(
            coord=torch.from_numpy(dd_in["coord"]).to(device),
            grid_coord=torch.from_numpy(dd_in["grid_coord"]).to(device),
            feat=torch.from_numpy(feat).to(device),
            offset=torch.tensor([dd_in["coord"].shape[0]], dtype=torch.long, device=device),
        )
        _ = backbone(batch)
        d0, d2 = hooks.get_dec0_dec2()
        d0, d2 = d0.float(), d2.float()

        v_sp = build_geometric_superpoints(v_coord_raw, v_normal_raw, voxel_size=sp_voxel, normal_cos_thresh=sp_normal_cos)
        n_sp = int(v_sp.max()) + 1
        sp_sizes = np.bincount(v_sp, minlength=n_sp).astype(np.int32)

        v_sp_t = torch.from_numpy(v_sp).long().to(device)
        sp_cnt_t = torch.from_numpy(np.maximum(sp_sizes, 1)).float().to(device).unsqueeze(1)
        sp_d0 = torch.zeros((n_sp, d0.shape[1]), device=device, dtype=torch.float32)
        sp_d0.index_add_(0, v_sp_t, d0)
        sp_d0 = (sp_d0 / sp_cnt_t).cpu().numpy().astype(np.float16)

        sp_d2 = torch.zeros((n_sp, d2.shape[1]), device=device, dtype=torch.float32)
        sp_d2.index_add_(0, v_sp_t, d2)
        sp_d2 = (sp_d2 / sp_cnt_t).cpu().numpy().astype(np.float16)

        adj = build_spatial_adjacency(v_coord_raw, v_normal_raw, v_sp, radius=0.05, sub_voxel=0.03)
        es, ed = adj["edge_src"], adj["edge_dst"]
        ect, enc = adj["edge_contact"], adj["edge_normal_cos"]
        stats = extract_sp_geom_stats(v_coord_raw, v_color_raw, v_normal_raw, v_sp, n_sp)

        np.savez(
            os.path.join(cache_dir, f"{sc}.npz"),
            v_sp=v_sp.astype(np.int32),
            inverse_idx=inv,
            sp_sizes=sp_sizes,
            sp_dec0=sp_d0,
            sp_dec2=sp_d2,
            edge_src=es.astype(np.int32),
            edge_dst=ed.astype(np.int32),
            edge_contact=ect.astype(np.float32),
            edge_normal_cos=enc.astype(np.float32),
            st_cnt=stats["cnt"].astype(np.float32),
            st_cen=stats["cen"].astype(np.float32),
            st_std=stats["std"].astype(np.float32),
            st_rgb=stats["rgb"].astype(np.float32),
            st_nrm=stats["nrm"].astype(np.float32),
            st_nrm_len=stats["nrm_len"].astype(np.float32),
        )
        if idx % 200 == 0 or idx == len(todo):
            dt = time.time() - t0
            print(f"  [EXTRACT {idx:4d}/{len(todo)}] {sc} M={v_sp.shape[0]} S={n_sp} ({dt:.1f}s, {dt/idx:.2f}s/sc)", flush=True)

    hooks.close()
    del seg_model, backbone
    torch.cuda.empty_cache()
    return scenes


def build_sc200_m1_pack(
    data_root: str,
    scenes: list,
    cache_dir: str,
    pack_path: str,
    device: torch.device,
    tau_merge: float = 0.65,
    veto_min_p: float = 0.20,
) -> dict:
    if os.path.isfile(pack_path):
        print(f"[M1_SC200] Loading cached {pack_path}", flush=True)
        return torch.load(pack_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    split_root = os.path.join(data_root, "train")
    z_db_l, y_db_l = [], []
    xg_bb_l, y_bb_l, xg_bnb_l, y_bnb_l = [], [], [], []
    per_sc_meta = {}

    for sc in scenes:
        npz = np.load(os.path.join(cache_dir, f"{sc}.npz"))
        raw_seg = np.load(os.path.join(split_root, sc, "segment200.npy")).reshape(-1).astype(np.int32)
        v_sp = npz["v_sp"].astype(np.int32)
        inv = npz["inverse_idx"].astype(np.int32)
        sp_sizes = npz["sp_sizes"].astype(np.int32)
        n_sp = int(sp_sizes.shape[0])
        zs_raw = _norm_sp_192(npz["sp_dec0"], npz["sp_dec2"])

        sp_full = v_sp[inv]
        full_sizes = np.bincount(sp_full, minlength=n_sp).astype(np.int32)
        base_full = map_raw_sc200(raw_seg, BASE_LUT_200)
        sp_b_cnt = np.zeros((n_sp, NUM_BASE), dtype=np.int32)
        mb = base_full >= 0
        if mb.any():
            np.add.at(sp_b_cnt, (sp_full[mb], base_full[mb]), 1)
        best_b = sp_b_cnt.argmax(axis=1)
        best_c = sp_b_cnt[np.arange(n_sp), best_b]
        pure_b = (sp_sizes >= 4) & (best_c >= 0.6 * np.maximum(full_sizes, 1))
        sp_base = np.full(n_sp, -1, dtype=np.int32)
        sp_base[pure_b] = best_b[pure_b]
        if pure_b.any():
            z_db_l.append(zs_raw[pure_b])
            y_db_l.append(sp_base[pure_b])

        es = npz["edge_src"].astype(np.int32)
        ed = npz["edge_dst"].astype(np.int32)
        enc = npz["edge_normal_cos"].astype(np.float32)
        ect = npz["edge_contact"].astype(np.float32)
        stats = dict(
            cnt=npz["st_cnt"], cen=npz["st_cen"], std=npz["st_std"],
            rgb=npz["st_rgb"], nrm=npz["st_nrm"], nrm_len=npz["st_nrm_len"],
        )
        if es.size > 0:
            Xg, _ = build_edge_features(stats, es, ed, enc, ect)
            lu, lv = sp_base[es], sp_base[ed]
            both_b = (lu >= 0) & (lv >= 0)
            one_b = (lu >= 0) ^ (lv >= 0)
            if both_b.any():
                xg_bb_l.append(Xg[both_b])
                y_bb_l.append((lu[both_b] == lv[both_b]).astype(np.float32))
            if one_b.any():
                xg_bnb_l.append(Xg[one_b])
                y_bnb_l.append(np.zeros(int(one_b.sum()), dtype=np.float32))
        else:
            Xg = None
        per_sc_meta[sc] = (zs_raw, sp_base, sp_sizes, v_sp, es, ed, ect, Xg, stats["cnt"])

    z_db_np = np.concatenate(z_db_l, axis=0).astype(np.float32)
    y_db_np = np.concatenate(y_db_l, axis=0).astype(np.int64)
    z_db_t = F.normalize(torch.from_numpy(z_db_np).to(device), dim=-1)
    y_db_t = torch.from_numpy(y_db_np).to(device)
    A = compute_dbase_within_metric(z_db_t, y_db_t, NUM_BASE)

    X_tr = np.vstack(xg_bb_l + xg_bnb_l)
    y_tr = np.concatenate(y_bb_l + y_bnb_l)
    if X_tr.shape[0] > 300000:
        rng_e = np.random.default_rng(42)
        sel = rng_e.choice(X_tr.shape[0], size=300000, replace=False)
        X_tr, y_tr = X_tr[sel], y_tr[sel]
    cutter = train_boundary_cutter(X_tr, y_tr, device, steps=400, seed=42)
    print(f"[M1_SC200] Base_sp={z_db_np.shape[0]} edges={X_tr.shape[0]} cutter trained ({time.time()-t0:.1f}s)", flush=True)

    scenes_out = {}
    tot_sp = tot_reg = 0
    for sc in scenes:
        zs_raw, sp_base, sp_sizes, v_sp, es, ed, ect, Xg, w_cnt = per_sc_meta[sc]
        n_sp = int(sp_sizes.shape[0])
        zs_wh = F.normalize(torch.from_numpy(zs_raw).to(device) @ A, dim=-1).cpu().numpy()

        if es.size > 0 and Xg is not None:
            ps = predict_edge_probs(cutter, Xg, device)
            lu, lv = sp_base[es], sp_base[ed]
            forbid = ((lu >= 0) ^ (lv >= 0)) | ((lu >= 0) & (lv >= 0) & (lu != lv))
            ps[forbid] = 0.0
            r_sp = group_superpoints_avg_linkage(n_sp, es, ed, ps, ect, tau_merge=tau_merge, veto_min_p=veto_min_p)
        else:
            r_sp = np.arange(n_sp, dtype=np.int32)

        n_r = int(r_sp.max()) + 1
        tot_sp += n_sp
        tot_reg += n_r
        z_sum = np.zeros((n_r, 192), dtype=np.float32)
        w_eff = np.maximum(w_cnt, 1.0)[:, None]
        np.add.at(z_sum, r_sp, zs_wh * w_eff)
        z_r = z_sum / np.maximum(np.linalg.norm(z_sum, axis=1, keepdims=True), 1e-6)
        r_vox = np.bincount(r_sp[v_sp], minlength=n_r).astype(np.int32)

        r_is_base = np.full(n_r, -1, dtype=np.int16)
        b_sp_idx = np.nonzero(sp_base >= 0)[0]
        if b_sp_idx.size > 0:
            r_is_base[r_sp[b_sp_idx]] = sp_base[b_sp_idx].astype(np.int16)

        scenes_out[sc] = dict(
            r_sp=r_sp.astype(np.int32),
            z_r=z_r.astype(np.float16),
            r_vox=r_vox,
            r_base=r_is_base,
            sp_base=sp_base.astype(np.int16),
            zs_raw=zs_raw.astype(np.float16),
            sp_sizes=sp_sizes,
            v_sp=v_sp,
        )

    pack = dict(A=A.cpu(), z_db_raw=torch.from_numpy(z_db_np), y_db=torch.from_numpy(y_db_np), scenes=scenes_out)
    os.makedirs(os.path.dirname(pack_path), exist_ok=True)
    torch.save(pack, pack_path)
    print(f"[M1_SC200] Saved {pack_path} | scenes={len(scenes)} mean_sp={tot_sp/len(scenes):.1f} -> mean_reg={tot_reg/len(scenes):.1f} ({time.time()-t0:.1f}s)", flush=True)
    return pack


def load_sc200_regis(data_root: str, k_shot: int, seed: int) -> dict:
    reg_file = os.path.join(data_root, f"sc200_regis_{k_shot}_{seed}.txt")
    cls2scans = defaultdict(list)
    with open(reg_file, "r", encoding="utf-8") as f:
        for line in f.read().splitlines():
            if not line.strip():
                continue
            cid_s, rel_scan = line.split("\t")
            orig_id = int(cid_s)
            sc_name = os.path.basename(rel_scan.strip())
            n_idx = ORIG200_TO_NOVEL_IDX[orig_id]
            cls2scans[n_idx].append((orig_id, sc_name))
    assert len(cls2scans) == NUM_NOVEL, f"Expected {NUM_NOVEL}, got {len(cls2scans)}"
    return cls2scans


def build_sc200_gt_tables(pack: dict, scenes: list, data_root: str, cache_dir: str, sup_sc_cls: dict, sp_offs: list, rg_offs: list):
    sp_unk = np.zeros(sp_offs[-1], dtype=np.int64)
    sp_nov = np.zeros((sp_offs[-1], NUM_NOVEL), dtype=np.int64)
    rg_unk = np.zeros(rg_offs[-1], dtype=np.int64)
    rg_nov = np.zeros((rg_offs[-1], NUM_NOVEL), dtype=np.int64)
    split_root = os.path.join(data_root, "train")
    for i, sc in enumerate(scenes):
        sc_p = pack["scenes"][sc]
        raw_seg = np.load(os.path.join(split_root, sc, "segment200.npy")).reshape(-1).astype(np.int32)
        base_gt = map_raw_sc200(raw_seg, BASE_LUT_200)
        nov_gt = map_raw_sc200(raw_seg, NOVEL_LUT_200)
        inv = np.load(os.path.join(cache_dir, f"{sc}.npz"))["inverse_idx"].astype(np.int32)
        sp_full = sp_offs[i] + sc_p["v_sp"][inv]
        rg_full = rg_offs[i] + sc_p["r_sp"][sc_p["v_sp"]][inv]

        ev = base_gt < 0
        for s_orig in sup_sc_cls.get(sc, []):
            ev &= (raw_seg != s_orig)
        if not ev.any():
            continue
        g_ev = nov_gt[ev]
        mn = g_ev >= 0
        s_ev = sp_full[ev]
        r_ev = rg_full[ev]
        np.add.at(sp_unk, s_ev, 1)
        np.add.at(rg_unk, r_ev, 1)
        if mn.any():
            np.add.at(sp_nov, (s_ev[mn], g_ev[mn]), 1)
            np.add.at(rg_nov, (r_ev[mn], g_ev[mn]), 1)
    return sp_unk, sp_nov, rg_unk, rg_nov


def eval_sc200_fast(p_arr: np.ndarray, w_arr: np.ndarray, unk_tot: np.ndarray, nov_pts: np.ndarray, tag: str) -> dict:
    act = (p_arr >= 0) & (w_arr > 0.0)
    tot_unk = int(unk_tot.sum())
    tot_act = int(unk_tot[act].sum())
    gt_c = nov_pts.sum(axis=0)
    tp = np.zeros(NUM_NOVEL, dtype=np.int64)
    fp = np.zeros(NUM_NOVEL, dtype=np.int64)
    fn = np.zeros(NUM_NOVEL, dtype=np.int64)
    pred_cnt = np.zeros(NUM_NOVEL, dtype=np.int64)
    fp_nov_conf = 0
    for c in range(NUM_NOVEL):
        pc = act & (p_arr == c)
        ptot = int(unk_tot[pc].sum())
        pred_cnt[c] = ptot
        tpc = int(nov_pts[pc, c].sum())
        tp[c] = tpc
        fp[c] = ptot - tpc
        fn[c] = int(gt_c[c]) - tpc
        fp_nov_conf += (int(nov_pts[pc].sum()) - tpc)
    denom = tp + fp + fn
    iou = np.where(denom > 0, tp / np.maximum(denom, 1), 0.0) * 100.0
    rec_c = np.where(gt_c > 0, tp / np.maximum(gt_c, 1), 0.0) * 100.0
    t_tp, t_fp, t_fn = int(tp.sum()), int(fp.sum()), int(fn.sum())
    p_raw = 100.0 * t_tp / max(t_tp + t_fp, 1)
    p_in = 100.0 * t_tp / max(t_tp + fp_nov_conf, 1)
    r_mic = 100.0 * t_tp / max(t_tp + t_fn, 1)
    r_mac = float(rec_c.mean())
    mean_w = float((w_arr[act] * unk_tot[act]).sum() / max(tot_act, 1)) if tot_act > 0 else 0.0
    n_dead = int((pred_cnt == 0).sum())
    # Also report purity check: how many classes have IoU >= 5% and >= 20%
    n_ge5 = int((iou >= 5.0).sum())
    n_ge20 = int((iou >= 20.0).sum())
    print(
        f"[{tag:20s}] mIoU-N(45)={iou.mean():5.2f}% | R_mac={r_mac:5.2f}% R_mic={r_mic:5.2f}% "
        f"| P_raw={p_raw:5.2f}% P_in={p_in:5.2f}% | act={100.0*tot_act/max(tot_unk,1):4.1f}% w={mean_w:.3f} dead={n_dead} >=5%:{n_ge5}/45 >=20%:{n_ge20}/45",
        flush=True,
    )
    return dict(
        tag=tag, miou_n=float(iou.mean()), rec_mac=r_mac, rec_mic=r_mic,
        prec_raw=p_raw, prec_inbench=p_in, act_pct=float(100.0 * tot_act / max(tot_unk, 1)),
        mean_w=mean_w, n_dead=n_dead, n_ge5=n_ge5, n_ge20=n_ge20,
        per_class_iou={NOVEL_NAMES[i]: round(float(iou[i]), 2) for i in range(NUM_NOVEL)},
    )


def export_sc200_pl_pt(
    p_unit: np.ndarray,
    w_unit: np.ndarray,
    pack: dict,
    scenes: list,
    offs: list,
    is_region: bool,
    out_pt: str,
):
    """Exports compact single-file voxel-level pseudo-labels (~50 MB, <1.5s): {scene: (int8 vp, float16 vw)}."""
    t0 = time.time()
    out_dict = {}
    n_vox_tot, n_pl_tot = 0, 0
    for si, sc in enumerate(scenes):
        sc_p = pack["scenes"][sc]
        s0, s1 = offs[si], offs[si + 1]
        pu = p_unit[s0:s1]
        wu = w_unit[s0:s1]
        v_unit = sc_p["r_sp"][sc_p["v_sp"]] if is_region else sc_p["v_sp"]
        p_vox = pu[v_unit]
        w_vox = wu[v_unit]
        vp = np.where((p_vox >= 0) & (w_vox > 0.0), NUM_BASE + p_vox, -1).astype(np.int8)
        vw = np.where(vp >= NUM_BASE, w_vox, 0.0).astype(np.float16)
        out_dict[sc] = (vp, vw)
        n_vox_tot += vp.size
        n_pl_tot += int((vp >= NUM_BASE).sum())
    os.makedirs(os.path.dirname(out_pt), exist_ok=True)
    torch.save(out_dict, out_pt)
    mb = os.path.getsize(out_pt) / (1024.0 * 1024.0)
    print(
        f"  [EXPORT_PT] {os.path.basename(out_pt)}: {mb:.1f} MB | active_vox={n_pl_tot}/{n_vox_tot} "
        f"({100.0*n_pl_tot/max(n_vox_tot,1):.2f}%) ({time.time()-t0:.2f}s)",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/tmp/jh_ssd/data/scannet200_gfs")
    ap.add_argument("--ckpt", default="/6TB/jh/ws_local/weights/scannet200_ptv3_bk/model_best.pth")
    ap.add_argument("--cache-dir", default="/tmp/jh_ssd/sc200_cache")
    ap.add_argument("--pack-path", default="/tmp/jh_ssd/sc200_packs/sc200_semgeom_t65.pt")
    ap.add_argument("--regis-seed", type=int, default=10)
    ap.add_argument("--shots", default="5,1")
    ap.add_argument("--algo", default="osem", choices=["osem", "prox"])
    ap.add_argument("--lam-prox", type=float, default=1.0)
    ap.add_argument("--export-pl-root", default="")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    scenes = extract_sc200_train_cache(args.data_root, args.ckpt, args.cache_dir, device)
    pack = build_sc200_m1_pack(args.data_root, scenes, args.cache_dir, args.pack_path, device)

    A = pack["A"].to(device)
    z_db_raw = pack["z_db_raw"].float().to(device)
    z_db_d0 = F.normalize(z_db_raw[:, :64], dim=-1)
    z_db_wh = F.normalize(z_db_raw @ A, dim=-1)
    y_db = pack["y_db"].to(device)
    base_pools_wh = [z_db_wh[y_db == b] for b in range(NUM_BASE)]
    W_b_d0 = torch.stack([F.normalize(z_db_d0[y_db == b].mean(0), dim=-1) for b in range(NUM_BASE)], dim=0)
    W_b_wh = torch.stack([F.normalize(p.mean(0), dim=-1) for p in base_pools_wh], dim=0)

    room_to_id = {}
    sp_raw_l, sp_sc_l, sp_vox_l, sp_b_l, sp_offs = [], [], [], [], [0]
    rg_z_l, rg_sc_l, rg_vox_l, rg_b_l, rg_offs = [], [], [], [], [0]
    for sc in scenes:
        sc_p = pack["scenes"][sc]
        rm = scene_to_room(sc)
        if rm not in room_to_id:
            room_to_id[rm] = len(room_to_id)
        rm_id = room_to_id[rm]
        nsp = int(sc_p["zs_raw"].shape[0])
        nr = int(sc_p["z_r"].shape[0])
        sp_raw_l.append(torch.from_numpy(sc_p["zs_raw"].astype(np.float32)))
        sp_sc_l.append(torch.full((nsp,), rm_id, dtype=torch.long))
        sp_vox_l.append(sc_p["sp_sizes"].astype(np.int64))
        sp_b_l.append(sc_p["sp_base"].astype(np.int16))
        sp_offs.append(sp_offs[-1] + nsp)

        rg_z_l.append(torch.from_numpy(sc_p["z_r"].astype(np.float32)))
        rg_sc_l.append(torch.full((nr,), rm_id, dtype=torch.long))
        rg_vox_l.append(sc_p["r_vox"].astype(np.int64))
        rg_b_l.append(sc_p["r_base"].astype(np.int16))
        rg_offs.append(rg_offs[-1] + nr)

    Z_sp_raw = torch.cat(sp_raw_l, 0).to(device)
    Z_sp_d0 = F.normalize(Z_sp_raw[:, :64], dim=-1)
    Z_sp_wh = F.normalize(Z_sp_raw @ A, dim=-1)
    del Z_sp_raw
    sp_sc_u = torch.cat(sp_sc_l, 0).to(device)
    sp_vox_np = np.concatenate(sp_vox_l, 0)
    sp_unlab_t = torch.from_numpy(np.concatenate(sp_b_l, 0) < 0).to(device)
    sp_val_t = torch.from_numpy(sp_vox_np >= 1).to(device)

    Z_rg = F.normalize(torch.cat(rg_z_l, 0).to(device), dim=-1)
    rg_sc_u = torch.cat(rg_sc_l, 0).to(device)
    rg_vox_np = np.concatenate(rg_vox_l, 0)
    rg_unlab_t = torch.from_numpy(np.concatenate(rg_b_l, 0) < 0).to(device)
    rg_val_t = torch.from_numpy(rg_vox_np >= 1).to(device)

    print(f"[SC200_SETUP] scenes={len(scenes)} rooms={len(room_to_id)} sp={sp_offs[-1]} (unlab={int(sp_unlab_t.sum())}) reg={rg_offs[-1]} (unlab={int(rg_unlab_t.sum())})", flush=True)

    rg_u_idx = torch.nonzero(rg_unlab_t, as_tuple=False).squeeze(-1)
    S_rg_u10, _ = build_cross_scene_mutual_knn(Z_rg[rg_u_idx], rg_sc_u[rg_u_idx], k=10, gamma=3.0)
    sp_u_idx = torch.nonzero(sp_unlab_t, as_tuple=False).squeeze(-1)
    S_sp_u10, _ = build_cross_scene_mutual_knn(Z_sp_wh[sp_u_idx], sp_sc_u[sp_u_idx], k=10, gamma=3.0)

    def _proto_decode(Z, W_b, nov_list):
        W_n = torch.stack([F.normalize(p.mean(0), dim=-1) for p in nov_list], dim=0)
        P = F.softmax(12.0 * (Z @ torch.cat([W_b, W_n], dim=0).T), dim=1).cpu()
        raw = P.argmax(dim=1).numpy()
        p = np.where(raw >= NUM_BASE, raw - NUM_BASE, -1).astype(np.int32)
        w = np.where(p >= 0, P[np.arange(len(p)), np.clip(raw, 0, NUM_BASE + NUM_NOVEL - 1)].numpy(), 0.0).astype(np.float32)
        return p, w

    split_root = os.path.join(args.data_root, "train")
    all_res = {}
    for s in args.shots.split(","):
        k_shot = int(s.strip())
        print(f"\n==================== ScanNet200 {k_shot}-shot (regis seed={args.regis_seed}) ====================", flush=True)
        cls2scans = load_sc200_regis(args.data_root, k_shot, args.regis_seed)
        sup_sc_cls = defaultdict(list)
        for ni, pairs in cls2scans.items():
            for oid, scn in pairs:
                sup_sc_cls[scn].append(oid)

        sup_d0, sup_sp_wh, sup_m1 = [], [], []
        for ni in range(NUM_NOVEL):
            vd0, vsp, vm1 = [], [], []
            for oid, scn in cls2scans[ni]:
                sc_p = pack["scenes"][scn]
                npz = np.load(os.path.join(args.cache_dir, f"{scn}.npz"))
                raw_seg = np.load(os.path.join(split_root, scn, "segment200.npy")).reshape(-1).astype(np.int32)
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
                    zr = torch.from_numpy(sc_p["zs_raw"][pos_sp].astype(np.float32)).to(device)
                    vd0.append(F.normalize(zr[:, :64], dim=-1))
                    zwh = F.normalize(zr @ A, dim=-1)
                    vsp.append(zwh)
                    pos_r = np.unique(sc_p["r_sp"][pos_sp])
                    zreg = F.normalize(torch.from_numpy(sc_p["z_r"][pos_r].astype(np.float32)).to(device), dim=-1)
                    vm1.append(zwh)
                    vm1.append(zreg)
            sup_d0.append(torch.cat(vd0, 0))
            sup_sp_wh.append(torch.cat(vsp, 0))
            sup_m1.append(torch.cat(vm1, 0))

        sp_unk, sp_nov, rg_unk, rg_nov = build_sc200_gt_tables(pack, scenes, args.data_root, args.cache_dir, sup_sc_cls, sp_offs, rg_offs)
        res_k = {}
        with torch.no_grad():
            p0, w0 = _proto_decode(Z_sp_d0, W_b_d0, sup_d0)
            res_k["P0_raw_sp_dec0"] = eval_sc200_fast(p0, w0, sp_unk, sp_nov, "P0_raw_sp_dec0")
            p2, w2 = _proto_decode(Z_sp_wh, W_b_wh, sup_sp_wh)
            res_k["P2_sp_wh192"] = eval_sc200_fast(p2, w2, sp_unk, sp_nov, "P2_sp_wh192")
            p3, w3 = _proto_decode(Z_rg, W_b_wh, sup_m1)
            res_k["P3_m1_proto"] = eval_sc200_fast(p3, w3, rg_unk, rg_nov, "P3_m1_proto")

        if args.algo == "osem":
            p_sg, w_sg, p_so, w_so, _ = run_unified_osem(
                Z_sp_wh, sp_val_t, sp_vox_np, sp_sc_u, sp_unlab_t, base_pools_wh, sup_sp_wh,
                S_unlab=S_sp_u10, u_idx=sp_u_idx, seed=42,
            )
            p_mg, w_mg, p_mo, w_mo, _ = run_unified_osem(
                Z_rg, rg_val_t, rg_vox_np, rg_sc_u, rg_unlab_t, base_pools_wh, sup_m1,
                S_unlab=S_rg_u10, u_idx=rg_u_idx, seed=42,
            )
            tag_a = "osem"
        else:
            p_sg, w_sg, p_so, w_so, _ = run_unified_prox_oab_sr(
                Z_sp_wh, sp_val_t, sp_vox_np, sp_sc_u, sp_unlab_t, base_pools_wh, sup_sp_wh,
                S_unlab=S_sp_u10, u_idx=sp_u_idx, lam_prox=args.lam_prox, seed=42,
            )
            p_mg, w_mg, p_mo, w_mo, _ = run_unified_prox_oab_sr(
                Z_rg, rg_val_t, rg_vox_np, rg_sc_u, rg_unlab_t, base_pools_wh, sup_m1,
                S_unlab=S_rg_u10, u_idx=rg_u_idx, lam_prox=args.lam_prox, seed=42,
            )
            tag_a = f"px{args.lam_prox:g}"
        res_k["sp_oab"] = eval_sc200_fast(p_so, w_so, sp_unk, sp_nov, f"{tag_a}_sp_oab")
        res_k["sp_gmm"] = eval_sc200_fast(p_sg, w_sg, sp_unk, sp_nov, f"{tag_a}_sp_gmm")
        res_k["m1_oab"] = eval_sc200_fast(p_mo, w_mo, rg_unk, rg_nov, f"{tag_a}_m1_oab")
        res_k["m1_gmm"] = eval_sc200_fast(p_mg, w_mg, rg_unk, rg_nov, f"{tag_a}_m1_gmm")
        all_res[f"{k_shot}shot"] = res_k

        if args.export_pl_root:
            tag_base = f"pl_{k_shot}s_r{args.regis_seed}"
            export_sc200_pl_pt(p3, w3, pack, scenes, rg_offs, True, os.path.join(args.export_pl_root, f"{tag_base}_p3_m1_proto.pt"))
            export_sc200_pl_pt(p_mo, w_mo, pack, scenes, rg_offs, True, os.path.join(args.export_pl_root, f"{tag_base}_{tag_a}_m1_oab.pt"))
            export_sc200_pl_pt(p_mg, w_mg, pack, scenes, rg_offs, True, os.path.join(args.export_pl_root, f"{tag_base}_{tag_a}_m1_gmm.pt"))
            export_sc200_pl_pt(p_sg, w_sg, pack, scenes, sp_offs, False, os.path.join(args.export_pl_root, f"{tag_base}_{tag_a}_sp_gmm.pt"))

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)
    print(f"\n[SAVED] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
