"""ScanNet++ (12 Base / 18 Novel) official GFS-VL benchmark:
1. Extract frozen Stage-1 PTv3 (scannetpp/ptv3_bk) dec0+dec2 features & geometric superpoints on 712 train chunks.
2. Build Module-1 pure-3D semantic-boundary regions (strictly trained on labeled Base points, ZERO instance.npy).
3. Run zero-training OAB + SR open-set cross-scene graph probe on unlabeled (-1) regions (masking same physical room!)
   and export full-resolution soft-weighted pseudo-labels for official RegisTrainSegmentor fine-tuning.
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from ws_ss_fs3d.core.paths import setup_sys_path

setup_sys_path()

from pointcept.datasets.preprocessing.scannetpp.metadata.semantic_benchmark.top100 import (  # noqa: E402
    CLASS_LABELS_100,
    CLASS_LABELS_BASE,
    CLASS_LABELS_BASE_NOVEL,
)
from pointcept.datasets.transform import CenterShift, GridSample, NormalizeColor  # noqa: E402
from ws_ss_fs3d.core.ptv3_extractor import PTv3FeatureHooks, build_ptv3_model  # noqa: E402
from ws_ss_fs3d.core.superpoints import build_geometric_superpoints, build_spatial_adjacency  # noqa: E402
from ws_ss_fs3d.obj_gfs.manifold_prop import build_cross_scene_mutual_knn, diffuse_manifold  # noqa: E402
from ws_ss_fs3d.obj_gfs.region_grouping import (  # noqa: E402
    build_edge_features,
    extract_sp_geom_stats,
    group_superpoints_avg_linkage,
    predict_edge_probs,
    train_boundary_cutter,
)
from ws_ss_fs3d.obj_gfs.unified_osg_em import (  # noqa: E402
    fit_soft_map_head,
    run_unified_osg_em_probs,
)
from ws_ss_fs3d.obj_gfs.region_oasb import compute_dbase_within_metric  # noqa: E402


BASE_NAMES = list(CLASS_LABELS_BASE)
NOVEL_NAMES = [x for x in CLASS_LABELS_BASE_NOVEL if x not in CLASS_LABELS_BASE]
NUM_BASE = len(BASE_NAMES)    # 12
NUM_NOVEL = len(NOVEL_NAMES)  # 18
BASE_NAME_TO_IDX = {n: i for i, n in enumerate(BASE_NAMES)}
NOVEL_NAME_TO_IDX = {n: i for i, n in enumerate(NOVEL_NAMES)}

BASE_LUT_100 = np.full(len(CLASS_LABELS_100), -1, dtype=np.int32)
NOVEL_LUT_100 = np.full(len(CLASS_LABELS_100), -1, dtype=np.int32)
ORIG100_TO_NOVEL_IDX = {}
for _i, _name in enumerate(CLASS_LABELS_100):
    if _name in BASE_NAME_TO_IDX:
        BASE_LUT_100[_i] = BASE_NAME_TO_IDX[_name]
    elif _name in NOVEL_NAME_TO_IDX:
        NOVEL_LUT_100[_i] = NOVEL_NAME_TO_IDX[_name]
        ORIG100_TO_NOVEL_IDX[_i] = NOVEL_NAME_TO_IDX[_name]


def map_raw_scpp(seg_col0: np.ndarray, lut: np.ndarray) -> np.ndarray:
    out = np.full(seg_col0.shape, -1, dtype=np.int32)
    m = (seg_col0 >= 0) & (seg_col0 < lut.shape[0])
    out[m] = lut[seg_col0[m]]
    return out


def chunk_to_room(chunk_name: str) -> str:
    return chunk_name.split("_")[0]


def _norm_sp_192(sp_d0: np.ndarray, sp_d2: np.ndarray) -> np.ndarray:
    d0 = sp_d0.astype(np.float32)
    d2 = sp_d2.astype(np.float32)
    d0 = d0 / np.maximum(np.linalg.norm(d0, axis=1, keepdims=True), 1e-6)
    d2 = d2 / np.maximum(np.linalg.norm(d2, axis=1, keepdims=True), 1e-6)
    z = np.concatenate([d0, d2], axis=1)
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-6)


@torch.no_grad()
def extract_scpp_train_cache(
    data_root: str,
    split_dir: str,
    ckpt_path: str,
    cache_dir: str,
    device: torch.device,
    grid_size: float = 0.02,
    sp_voxel: float = 0.08,
    sp_normal_cos: float = 0.85,
):
    """Extracts frozen Stage-1 PTv3 dec0+dec2 superpoint caches + geom stats on all 712 ScanNet++ chunks."""
    os.makedirs(cache_dir, exist_ok=True)
    chunk_root = os.path.join(data_root, split_dir)
    chunks = sorted([d for d in os.listdir(chunk_root) if os.path.isdir(os.path.join(chunk_root, d))])
    todo = [c for c in chunks if not os.path.isfile(os.path.join(cache_dir, f"{c}.npz"))]
    print(f"[EXTRACT_SCPP] total={len(chunks)} cached={len(chunks)-len(todo)} todo={len(todo)}", flush=True)
    if not todo:
        return chunks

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
    for idx, ch in enumerate(todo, 1):
        d = os.path.join(chunk_root, ch)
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

        out_p = os.path.join(cache_dir, f"{ch}.npz")
        np.savez(
            out_p,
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
            st_cent=stats["cent"].astype(np.float32),
            st_std=stats["std"].astype(np.float32),
            st_rgb=stats["rgb"].astype(np.float32),
            st_nrm=stats["nrm"].astype(np.float32),
            st_zmin=stats["zmin"].astype(np.float32),
            st_zmax=stats["zmax"].astype(np.float32),
        )
        if idx % 100 == 0 or idx == len(todo):
            dt = time.time() - t0
            print(f"  [EXTRACT {idx:3d}/{len(todo)}] {ch} M={v_sp.shape[0]} S={n_sp} ({dt:.1f}s, {dt/idx:.2f}s/ch)", flush=True)

    hooks.close()
    del seg_model, backbone
    torch.cuda.empty_cache()
    return chunks


def build_scpp_m1_pack(
    data_root: str,
    split_dir: str,
    chunks: list,
    cache_dir: str,
    pack_path: str,
    device: torch.device,
    tau_merge: float = 0.65,
    veto_min_p: float = 0.20,
) -> dict:
    """Module 1 on ScanNet++: strictly base-only (0..11) boundary merger & whitening; ZERO instance.npy / novel labels."""
    if os.path.isfile(pack_path):
        print(f"[M1_PACK] Loading cached {pack_path}", flush=True)
        return torch.load(pack_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    chunk_root = os.path.join(data_root, split_dir)
    z_db_l, y_db_l = [], []
    xg_bb_l, y_bb_l, xg_bnb_l, y_bnb_l = [], [], [], []
    per_ch_meta = {}

    # Pass 1: collect strictly labeled Base superpoints + Base boundary training edges across all 712 chunks
    for ch in chunks:
        npz = np.load(os.path.join(cache_dir, f"{ch}.npz"))
        raw_seg = np.load(os.path.join(chunk_root, ch, "segment.npy"))[:, 0].astype(np.int32)
        v_sp = npz["v_sp"].astype(np.int32)
        inv = npz["inverse_idx"].astype(np.int32)
        sp_sizes = npz["sp_sizes"].astype(np.int32)
        n_sp = int(sp_sizes.shape[0])
        zs_raw = _norm_sp_192(npz["sp_dec0"], npz["sp_dec2"])

        sp_full = v_sp[inv]
        full_sizes = np.bincount(sp_full, minlength=n_sp).astype(np.int32)
        base_full = map_raw_scpp(raw_seg, BASE_LUT_100)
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
            cnt=npz["st_cnt"], cent=npz["st_cent"], std=npz["st_std"],
            rgb=npz["st_rgb"], nrm=npz["st_nrm"], zmin=npz["st_zmin"], zmax=npz["st_zmax"],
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
        per_ch_meta[ch] = (zs_raw, sp_base, sp_sizes, v_sp, es, ed, ect, Xg, stats["cnt"])

    z_db_np = np.concatenate(z_db_l, axis=0).astype(np.float32)
    y_db_np = np.concatenate(y_db_l, axis=0).astype(np.int64)
    z_db_t = F.normalize(torch.from_numpy(z_db_np).to(device), dim=-1)
    y_db_t = torch.from_numpy(y_db_np).to(device)
    A = compute_dbase_within_metric(z_db_t, y_db_t, NUM_BASE)

    # Cap boundary training edges deterministically if huge (>400k) for fast MLP training
    X_tr = np.vstack(xg_bb_l + xg_bnb_l)
    y_tr = np.concatenate(y_bb_l + y_bnb_l)
    if X_tr.shape[0] > 300000:
        rng_e = np.random.default_rng(42)
        sel = rng_e.choice(X_tr.shape[0], size=300000, replace=False)
        X_tr, y_tr = X_tr[sel], y_tr[sel]
    cutter = train_boundary_cutter(X_tr, y_tr, device, steps=400, seed=42)
    print(f"[M1_PACK] Base_sp={z_db_np.shape[0]} edges={X_tr.shape[0]} cutter trained ({time.time()-t0:.1f}s)", flush=True)

    # Pass 2: merge superpoints into pure-3D regions (respecting known Base vs Unlabeled boundaries)
    scenes_out = {}
    tot_sp = tot_reg = 0
    for ch in chunks:
        zs_raw, sp_base, sp_sizes, v_sp, es, ed, ect, Xg, w_cnt = per_ch_meta[ch]
        n_sp = int(sp_sizes.shape[0])
        zs_wh = F.normalize(torch.from_numpy(zs_raw).to(device) @ A, dim=-1).cpu().numpy()

        if es.size > 0 and Xg is not None:
            ps = predict_edge_probs(cutter, Xg, device)
            # Never merge known Base superpoint with unlabeled (-1) superpoint or different known Base classes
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
        h0_sum = np.zeros((n_r, 192), dtype=np.float32)
        w_eff = np.maximum(w_cnt, 1.0)[:, None]
        np.add.at(z_sum, r_sp, zs_wh * w_eff)
        np.add.at(h0_sum, r_sp, zs_raw * w_eff)
        z_r = z_sum / np.maximum(np.linalg.norm(z_sum, axis=1, keepdims=True), 1e-6)
        h0_r = h0_sum / np.maximum(np.linalg.norm(h0_sum, axis=1, keepdims=True), 1e-6)
        r_vox = np.bincount(r_sp[v_sp], minlength=n_r).astype(np.int32)

        # Region-level Base flag (strictly from known Base GT >= 0)
        r_is_base = np.full(n_r, -1, dtype=np.int16)
        b_sp_idx = np.nonzero(sp_base >= 0)[0]
        if b_sp_idx.size > 0:
            r_is_base[r_sp[b_sp_idx]] = sp_base[b_sp_idx].astype(np.int16)

        scenes_out[ch] = dict(
            r_sp=r_sp.astype(np.int32),
            z_r=z_r.astype(np.float16),
            h0_r=h0_r.astype(np.float16),
            r_vox=r_vox,
            r_base=r_is_base,
            zs_raw=zs_raw.astype(np.float16),
            sp_sizes=sp_sizes,
            v_sp=v_sp,
        )

    pack = dict(
        A=A.cpu(),
        z_db_raw=torch.from_numpy(z_db_np),
        y_db=torch.from_numpy(y_db_np),
        scenes=scenes_out,
    )
    os.makedirs(os.path.dirname(pack_path), exist_ok=True)
    torch.save(pack, pack_path)
    print(f"[M1_PACK] Saved {pack_path} | chunks={len(chunks)} mean_sp={tot_sp/len(chunks):.1f} -> mean_reg={tot_reg/len(chunks):.1f} ({time.time()-t0:.1f}s)", flush=True)
    return pack


def load_regis_support(data_root: str, k_shot: int, seed: int) -> dict:
    """Returns dict: novel_idx (0..17) -> list of (orig_cls_100_id, chunk_name)."""
    reg_file = os.path.join(data_root, f"scpp_regis_{k_shot}_{seed}.txt")
    cls2chunks = defaultdict(list)
    with open(reg_file, "r", encoding="utf-8") as f:
        for line in f.read().splitlines():
            if not line.strip():
                continue
            cid_s, rel_scan = line.split("\t")
            orig_id = int(cid_s)
            ch_name = os.path.basename(rel_scan.strip())
            n_idx = ORIG100_TO_NOVEL_IDX[orig_id]
            cls2chunks[n_idx].append((orig_id, ch_name))
    assert len(cls2chunks) == NUM_NOVEL, f"Expected {NUM_NOVEL} novel classes, got {len(cls2chunks)}"
    return cls2chunks


def eval_unlabeled_pseudo(
    pl_pred_per_ch: dict,
    pl_w_per_ch: dict,
    data_root: str,
    split_dir: str,
    cache_dir: str,
    chunks: list,
    sup_chunk_cls: dict,
    tag: str,
):
    """Evaluates pseudo-label quality STRICTLY on unlabeled (base_gt == -1) points across all 712 chunks.
    Excludes labeled support mask points of (chunk, novel_cls) so metrics measure pure generalization on U.
    """
    chunk_root = os.path.join(data_root, split_dir)
    tp = np.zeros(NUM_NOVEL, dtype=np.int64)
    fp = np.zeros(NUM_NOVEL, dtype=np.int64)
    fn = np.zeros(NUM_NOVEL, dtype=np.int64)
    fp_clutter = 0
    fp_nov_conf = 0
    tot_unk_pts = 0
    tot_act_pts = 0

    for ch in chunks:
        raw_seg = np.load(os.path.join(chunk_root, ch, "segment.npy"))[:, 0].astype(np.int32)
        base_gt = map_raw_scpp(raw_seg, BASE_LUT_100)
        nov_gt = map_raw_scpp(raw_seg, NOVEL_LUT_100)  # -1 or 0..17
        inv = np.load(os.path.join(cache_dir, f"{ch}.npz"))["inverse_idx"].astype(np.int32)

        vp = pl_pred_per_ch[ch]  # voxel-level -1 or 0..17
        vw = pl_w_per_ch[ch]
        pred_full = vp[inv]
        w_full = vw[inv]

        # Strictly evaluate on unlabeled (-1) non-base points, excluding explicit support masks
        eval_m = base_gt < 0
        for s_orig in sup_chunk_cls.get(ch, []):
            eval_m &= (raw_seg != s_orig)
        if not eval_m.any():
            continue

        tot_unk_pts += int(eval_m.sum())
        pf = pred_full[eval_m]
        wf = w_full[eval_m]
        gf = nov_gt[eval_m]
        act = (pf >= 0) & (wf > 0.0)
        tot_act_pts += int(act.sum())

        for c in range(NUM_NOVEL):
            pc = act & (pf == c)
            gc = gf == c
            tp[c] += int((pc & gc).sum())
            fp[c] += int((pc & ~gc).sum())
            fn[c] += int((~pc & gc).sum())

        fp_m = act & (pf != gf)
        fp_clutter += int((fp_m & (gf < 0)).sum())
        fp_nov_conf += int((fp_m & (gf >= 0)).sum())

    denom = tp + fp + fn
    iou = np.where(denom > 0, tp / np.maximum(denom, 1), 0.0) * 100.0
    t_tp, t_fp, t_fn = int(tp.sum()), int(fp.sum()), int(fn.sum())
    prec = 100.0 * t_tp / max(t_tp + t_fp, 1)
    rec = 100.0 * t_tp / max(t_tp + t_fn, 1)
    fp_tot = max(t_fp, 1)
    print(
        f"[{tag:16s}] U(-1) mIoU-N={iou.mean():5.2f}% | P={prec:5.2f}% R={rec:5.2f}% FP/TP={t_fp/max(t_tp,1):.2f} "
        f"| act={100.0*tot_act_pts/max(tot_unk_pts,1):4.1f}% | FP_split: clutter={100.0*fp_clutter/fp_tot:4.1f}% nov_conf={100.0*fp_nov_conf/fp_tot:4.1f}%",
        flush=True,
    )
    return dict(
        tag=tag,
        miou_n=float(iou.mean()),
        prec=float(prec),
        rec=float(rec),
        fp_div_tp=float(t_fp / max(t_tp, 1)),
        act_pct=float(100.0 * tot_act_pts / max(tot_unk_pts, 1)),
        fp_clutter_pct=float(100.0 * fp_clutter / fp_tot),
        fp_nov_conf_pct=float(100.0 * fp_nov_conf / fp_tot),
        per_class_iou={NOVEL_NAMES[i]: round(float(iou[i]), 2) for i in range(NUM_NOVEL)},
    )


def run_scpp_probe_and_export(
    data_root: str,
    split_dir: str,
    cache_dir: str,
    pack: dict,
    chunks: list,
    k_shot: int,
    seed: int,
    out_pl_dir: str,
    out_summary_json: str,
    device: torch.device,
):
    t0 = time.time()
    A = pack["A"].to(device)
    z_db_wh = F.normalize(pack["z_db_raw"].to(device) @ A, dim=-1)
    y_db = pack["y_db"].to(device)
    base_pools = [z_db_wh[y_db == b] for b in range(NUM_BASE)]

    cls2chunks = load_regis_support(data_root, k_shot, seed)
    sup_chunk_cls = defaultdict(list)
    for n_idx, pairs in cls2chunks.items():
        for orig_id, ch_name in pairs:
            sup_chunk_cls[ch_name].append(orig_id)

    # Build pure-3D Support pools strictly from binary novel masks in K-shot support chunks
    chunk_root = os.path.join(data_root, split_dir)
    sup_mixed = []
    for n_idx in range(NUM_NOVEL):
        vecs = []
        for orig_id, ch_name in cls2chunks[n_idx]:
            sc_p = pack["scenes"][ch_name]
            npz = np.load(os.path.join(cache_dir, f"{ch_name}.npz"))
            raw_seg = np.load(os.path.join(chunk_root, ch_name, "segment.npy"))[:, 0].astype(np.int32)
            v_sp = sc_p["v_sp"]
            inv = npz["inverse_idx"].astype(np.int32)
            sp_full = v_sp[inv]
            n_sp = int(sc_p["sp_sizes"].shape[0])
            sp_tot = np.bincount(sp_full, minlength=n_sp)
            m_pos = raw_seg == orig_id
            if not m_pos.any():
                continue
            sp_pos = np.bincount(sp_full[m_pos], minlength=n_sp)
            pos_sp = np.nonzero((sp_pos >= 5) & (sp_pos >= 0.4 * np.maximum(sp_tot, 1)))[0]
            if pos_sp.size == 0:
                pos_sp = np.nonzero(sp_pos > 0)[0]
            if pos_sp.size > 0:
                z_sp = F.normalize(torch.from_numpy(sc_p["zs_raw"][pos_sp].astype(np.float32)).to(device) @ A, dim=-1)
                vecs.append(z_sp)
                r_sp = sc_p["r_sp"]
                pos_r = np.unique(r_sp[pos_sp])
                z_reg = torch.from_numpy(sc_p["z_r"][pos_r].astype(np.float32)).to(device)
                vecs.append(F.normalize(z_reg, dim=-1))
        assert vecs, f"Empty support pool for novel class {n_idx} ({NOVEL_NAMES[n_idx]})"
        sup_mixed.append(torch.cat(vecs, dim=0))

    # Concatenate ALL regions across 712 chunks, grouping scene_id strictly by PHYSICAL ROOM prefix!
    room_to_id = {}
    z_l, sc_l, vox_l, val_l, rg_offs = [], [], [], [], [0]
    for ch in chunks:
        sc_p = pack["scenes"][ch]
        rm = chunk_to_room(ch)
        if rm not in room_to_id:
            room_to_id[rm] = len(room_to_id)
        rm_id = room_to_id[rm]
        nr = int(sc_p["z_r"].shape[0])
        z_l.append(torch.from_numpy(sc_p["z_r"].astype(np.float32)))
        sc_l.append(torch.full((nr,), rm_id, dtype=torch.long))
        vox_l.append(sc_p["r_vox"].astype(np.int64))
        # Valid regions for graph + open-set modeling: >= 4 voxels
        val_l.append((sc_p["r_vox"] >= 4))
        rg_offs.append(rg_offs[-1] + nr)

    Z_u = F.normalize(torch.cat(z_l, dim=0).to(device), dim=-1)
    sc_u = torch.cat(sc_l, dim=0).to(device)
    vox_np = np.concatenate(vox_l, axis=0)
    vox_t = torch.from_numpy(vox_np).to(device)
    val_np = np.concatenate(val_l, axis=0)
    val_t = torch.from_numpy(val_np).to(device)
    print(
        f"[PROBE_SETUP] chunks={len(chunks)} unique_rooms={len(room_to_id)} total_regions={Z_u.shape[0]} "
        f"valid={int(val_np.sum())} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    def _regions_to_voxels(p_reg: np.ndarray, w_reg: np.ndarray):
        pl_p, pl_w = {}, {}
        for i, ch in enumerate(chunks):
            st, ed = rg_offs[i], rg_offs[i + 1]
            sc_p = pack["scenes"][ch]
            ridx = sc_p["r_sp"][sc_p["v_sp"]]
            pl_p[ch] = p_reg[st:ed][ridx].astype(np.int8)
            pl_w[ch] = w_reg[st:ed][ridx].astype(np.float32)
        return pl_p, pl_w

    results = {}

    # 1. Baseline A: Pure Support Cosine Prototype (no graph, no OAB/SR)
    with torch.no_grad():
        W_proto = torch.stack(
            [F.normalize(p.mean(0), dim=-1) for p in base_pools] + [F.normalize(p.mean(0), dim=-1) for p in sup_mixed],
            dim=0,
        )
        P_proto = F.softmax(12.0 * (Z_u @ W_proto.T), dim=1).cpu()
        raw_p = P_proto.argmax(dim=1).numpy()
        p_reg = np.where(val_np & (raw_p >= NUM_BASE), raw_p - NUM_BASE, -1)
        w_reg = np.where(p_reg >= 0, P_proto[np.arange(len(p_reg)), np.clip(raw_p, 0, NUM_BASE + NUM_NOVEL - 1)].numpy(), 0.0)
    pl_p, pl_w = _regions_to_voxels(p_reg, w_reg)
    results["support_proto"] = eval_unlabeled_pseudo(pl_p, pl_w, data_root, split_dir, cache_dir, chunks, sup_chunk_cls, "support_proto")

    # 2. Baseline B: M1 No-Bridge (supervised linear/cosine head on D_base + S, no cross-scene graph)
    W0, b0 = fit_soft_map_head(base_pools, sup_mixed, Z_u, None, val_t, device, temp=12.0, steps=180, seed=42)
    with torch.no_grad():
        P0 = F.softmax(12.0 * (Z_u @ W0.T) + b0, dim=1).cpu()
        raw0 = P0.argmax(dim=1).numpy()
        p_reg0 = np.where(val_np & (raw0 >= NUM_BASE), raw0 - NUM_BASE, -1)
        w_reg0 = np.where(p_reg0 >= 0, P0[np.arange(len(p_reg0)), np.clip(raw0, 0, NUM_BASE + NUM_NOVEL - 1)].numpy(), 0.0)
    pl_p0, pl_w0 = _regions_to_voxels(p_reg0, w_reg0)
    results["m1_nobridge"] = eval_unlabeled_pseudo(pl_p0, pl_w0, data_root, split_dir, cache_dir, chunks, sup_chunk_cls, "m1_nobridge")

    # 3. Module 2 only (OAB: 2-round EM + cross-scene diffusion, no open-set Tail-GMM / prior)
    S_graph, _ = build_cross_scene_mutual_knn(Z_u, sc_u, k=20, gamma=3.0)
    W_em, b_em = W0.clone(), b0.clone()
    for r_i in range(2):
        with torch.no_grad():
            lg = 12.0 * (Z_u @ W_em.T) + b_em
            if r_i == 0:
                qm = F.softmax(torch.cat([torch.logsumexp(lg[:, :NUM_BASE], dim=1, keepdim=True), lg[:, NUM_BASE:]], dim=1), dim=1)
            else:
                Fk = diffuse_manifold(S_graph, F.softmax(lg, dim=1), alpha=0.80, iters=20)
                Fnk = Fk / Fk.sum(dim=1, keepdim=True).clamp(min=1e-6)
                qm = torch.cat([Fnk[:, :NUM_BASE].sum(dim=1, keepdim=True), Fnk[:, NUM_BASE:]], dim=1)
        W_em, b_em = fit_soft_map_head(base_pools, sup_mixed, Z_u, qm, val_t, device, temp=12.0, steps=120, w_init=W_em, b_init=b_em, seed=43 + r_i)
    with torch.no_grad():
        F_oab = diffuse_manifold(S_graph, F.softmax(12.0 * (Z_u @ W_em.T) + b_em, dim=1), alpha=0.80, iters=20).cpu()
        F_oab_n = F_oab / F_oab.sum(dim=1, keepdim=True).clamp(min=1e-6)
        raw_oab = F_oab_n.argmax(dim=1).numpy()
        p_oab = np.where(val_np & (raw_oab >= NUM_BASE), raw_oab - NUM_BASE, -1)
        w_oab = np.where(p_oab >= 0, F_oab_n[np.arange(len(p_oab)), np.clip(raw_oab, 0, NUM_BASE + NUM_NOVEL - 1)].numpy(), 0.0)
    pl_po, pl_wo = _regions_to_voxels(p_oab, w_oab)
    results["oab_only"] = eval_unlabeled_pseudo(pl_po, pl_wo, data_root, split_dir, cache_dir, chunks, sup_chunk_cls, "oab_only")
    del S_graph

    # 4. Full Zero-Constant Module 2 (OAB) + Module 3 (SR)
    Fn_full, mass_gate, T_cal = run_unified_osg_em_probs(
        Z_u, val_t, vox_t, sc_u, base_pools, sup_mixed,
        z_db=z_db_wh, y_db=y_db, temp_mode="nll", n_em_rounds=2, k_knn=20, gamma=3.0, alpha=0.80, seed=42,
    )
    C_tot = NUM_BASE + NUM_NOVEL
    raw_f = Fn_full.argmax(dim=1).numpy()
    p_f = np.where(val_np & (raw_f >= NUM_BASE) & (raw_f < C_tot), raw_f - NUM_BASE, -1).astype(np.int32)
    nov_conf = (Fn_full[:, NUM_BASE:C_tot] * mass_gate.unsqueeze(1)).numpy()
    w_f = np.zeros(p_f.shape[0], dtype=np.float32)
    fg = p_f >= 0
    if fg.any():
        w_f[fg] = np.clip(nov_conf[fg, p_f[fg]], 0.0, 1.0)
    # Parameter-free inverse-sqrt volume damping on over-represented novel classes (exact same as decode_pure_argmax21_pseudo)
    cls_v = [int(vox_np[p_f == c].sum()) for c in range(NUM_NOVEL)]
    pos_v = [v for v in cls_v if v > 0]
    med_v = float(np.median(pos_v)) if pos_v else 0.0
    if med_v > 0:
        for c, v in enumerate(cls_v):
            if v > med_v:
                w_f[p_f == c] *= float(np.sqrt(med_v / float(v)))

    pl_pf, pl_wf = _regions_to_voxels(p_f, w_f)
    results["full_oab_sr"] = eval_unlabeled_pseudo(pl_pf, pl_wf, data_root, split_dir, cache_dir, chunks, sup_chunk_cls, f"full_oab_sr(T={T_cal:.1f})")
    results["T_cal"] = float(T_cal)

    # Export full-resolution GFS_OFFLINE_PL files (strictly in GFS-VL class space: -1 or 12..29; Base points untouched!)
    if out_pl_dir:
        os.makedirs(out_pl_dir, exist_ok=True)
        n_written_pts = 0
        for ch in chunks:
            npz = np.load(os.path.join(cache_dir, f"{ch}.npz"))
            inv = npz["inverse_idx"].astype(np.int32)
            vp = pl_pf[ch]  # -1 or 0..17
            vw = pl_wf[ch]
            full_pl = np.where((vp >= 0) & (vw > 0.0), vp + NUM_BASE, -1).astype(np.int8)[inv]
            full_w = np.where((vp >= 0) & (vw > 0.0), vw, 0.0).astype(np.float16)[inv]
            n_written_pts += int((full_pl >= NUM_BASE).sum())
            np.save(os.path.join(out_pl_dir, f"{ch}_pl.npy"), full_pl)
            np.save(os.path.join(out_pl_dir, f"{ch}_w.npy"), full_w)
        print(f"[EXPORT_PL] Saved {len(chunks)} chunks to {out_pl_dir} (active novel pts={n_written_pts:,})", flush=True)

    os.makedirs(os.path.dirname(out_summary_json), exist_ok=True)
    with open(out_summary_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[SAVED] {out_summary_json} ({time.time()-t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/data01/jh/data/ScanNetpp")
    ap.add_argument("--split-dir", default="train_grid1mm_chunk6x6_stride3x3")
    ap.add_argument("--ckpt", default="/data01/jh/code/GFS-VL/exp/scannetpp/ptv3_bk/model/model_best.pth")
    ap.add_argument("--cache-dir", default="/data01/jh/exp/20261213_gfs_std_scpp/cache")
    ap.add_argument("--pack-path", default="/data01/jh/exp/20261213_gfs_std_scpp/packs/scpp_semgeom_t65.pt")
    ap.add_argument("--k-shot", type=int, default=5)
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--out-pl-dir", default="/data01/jh/exp/20261213_gfs_std_scpp/pl_5s_regis1_oab_sr")
    ap.add_argument("--out-json", default="/data01/jh/exp/20261213_gfs_std_scpp/probe_5s_regis1.json")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    chunks = extract_scpp_train_cache(args.data_root, args.split_dir, args.ckpt, args.cache_dir, device)
    pack = build_scpp_m1_pack(args.data_root, args.split_dir, chunks, args.cache_dir, args.pack_path, device)
    run_scpp_probe_and_export(
        args.data_root, args.split_dir, args.cache_dir, pack, chunks,
        args.k_shot, args.seed, args.out_pl_dir, args.out_json, device,
    )


if __name__ == "__main__":
    main()
