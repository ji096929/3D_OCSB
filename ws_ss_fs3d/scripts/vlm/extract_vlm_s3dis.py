"""Extract zero-leakage RegionPLC 512-d superpoint VLM features + CLIP text embeddings for S3DIS.

Produces `/6TB/jh/s3dis_local/exp/vlm_probe/s3dis_vlm_s0_pack.pt` with the exact same packed schema as
`scannet20_vlm_s0_pack.pt`, strictly isolating 40% D_base / S / U / Area_5 val with zero leakage.
"""

import os
import sys
import json
import time
import logging
import types
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ws_ss_fs3d.core.paths import setup_sys_path

setup_sys_path()
from ws_ss_fs3d.core.eval import map_raw_to_novel_labels
from ws_ss_fs3d.methods.prototypes import build_support_negative_controls_eq8
from ws_ss_fs3d.s3dis.extract_s3dis_cache import sc_to_fname, load_s3dis_raw
from ws_ss_fs3d.scripts.vlm.gfsvl_faithful_ref import run_gfsvl_faithful

S3DIS_NAMES = [
    "ceiling", "floor", "wall", "beam", "column", "window",
    "door", "table", "chair", "sofa", "bookcase", "board", "clutter",
]


def build_regionplc_s3dis(gfs_root: Path):
    pla = gfs_root / "pointcept/models/PLA"
    for p in (str(pla), str(gfs_root)):
        if p not in sys.path:
            sys.path.insert(0, p)
    if "pcseg.version" not in sys.modules:
        vm = types.ModuleType("pcseg.version")
        vm.__version__ = "0.2.0+local"
        sys.modules["pcseg.version"] = vm
    if "SharedArray" not in sys.modules:
        sys.modules["SharedArray"] = types.ModuleType("SharedArray")
    # Pure-PyTorch drop-in for softgroup_ops voxelization (identical mean-pooling, avoids GLIBC 2.32 mismatch on jh170)
    if "softgroup_ops" not in sys.modules:
        sg_fn = types.ModuleType("pcseg.external_libs.softgroup_ops.ops.functions")
        def _pt_voxelization_idx(coords_cpu, batch_size, mode=4):
            uniq, inv = torch.unique(coords_cpu, dim=0, return_inverse=True)
            return uniq.to(torch.int32), inv.to(torch.int32), inv.to(torch.int32)
        def _pt_voxelization(feats, p2v_map, mode=4):
            inv = p2v_map.long()
            m = int(inv.max().item()) + 1
            out = torch.zeros((m, feats.shape[1]), dtype=feats.dtype, device=feats.device)
            cnt = torch.zeros((m, 1), dtype=feats.dtype, device=feats.device)
            out.index_add_(0, inv, feats)
            cnt.index_add_(0, inv, torch.ones((feats.shape[0], 1), dtype=feats.dtype, device=feats.device))
            return out / cnt.clamp_min(1.0)
        sg_fn.voxelization_idx = _pt_voxelization_idx
        sg_fn.voxelization = _pt_voxelization
        sg_ops_pkg = types.ModuleType("pcseg.external_libs.softgroup_ops.ops")
        sg_ops_pkg.functions = sg_fn
        sg_root_pkg = types.ModuleType("pcseg.external_libs.softgroup_ops")
        sg_root_pkg.ops = sg_ops_pkg
        sys.modules["softgroup_ops"] = types.ModuleType("softgroup_ops")
        sys.modules["pcseg.external_libs.softgroup_ops"] = sg_root_pkg
        sys.modules["pcseg.external_libs.softgroup_ops.ops"] = sg_ops_pkg
        sys.modules["pcseg.external_libs.softgroup_ops.ops.functions"] = sg_fn
    if "pcseg.ops.pool_by_idx.pool_by_idx" not in sys.modules:
        pb_mod = types.ModuleType("pcseg.ops.pool_by_idx.pool_by_idx")
        sys.modules["pcseg.ops.pool_by_idx.pool_by_idx"] = pb_mod

    from pcseg.config import cfg, cfg_from_yaml_file, cfg_from_list
    from pcseg.models import build_vision_network, build_text_network
    from pcseg.models.text_networks import load_text_embedding_from_encoder

    prev = os.getcwd()
    os.chdir(gfs_root)
    try:
        cfg_file = "./pointcept/models/PLA/tools/cfgs/scannet200_models/zs/spconv_clip_caption_openscene.yaml"
        cfg_from_yaml_file(cfg_file, cfg)
    finally:
        os.chdir(prev)
    cfg.TAG = "spconv_clip_caption_openscene"
    cfg.ROOT_DIR = str(pla)
    cfg.DATA_CONFIG.DATA_PATH = str(pla)
    cfg.CLASS_NAMES = list(S3DIS_NAMES)
    cfg_from_list(["TEXT_ENCODER.EXTRACT_EMBED", True], cfg)
    logger = logging.getLogger("vlm_s3dis")
    logger.addHandler(logging.NullHandler())

    text_encoder = build_text_network(cfg.TEXT_ENCODER).cuda()
    text_embed = load_text_embedding_from_encoder(cfg.TEXT_ENCODER, text_encoder, logger)
    text_embed = F.normalize(text_embed.float().cuda(), dim=-1)  # (13, 512)
    del text_encoder

    cfg.MODEL.TASK_HEAD.TEXT_EMBED.CHANNEL = text_embed.shape[1]
    cfg.MODEL.TASK_HEAD.TEXT_EMBED.NUM_CLASS = text_embed.shape[0]
    if cfg.MODEL.get("ADAPTER", False):
        cfg.MODEL.ADAPTER.TEXT_DIM = text_embed.shape[1]
    model = build_vision_network(model_cfg=cfg.MODEL, num_class=cfg.CLASS_NAMES, dataset=cfg.DATA_CONFIG)
    ck = torch.load(str(gfs_root / "pretrain_weights/sparseunet32_636.pth"), map_location="cpu", weights_only=False)
    state = ck.get("model_state", ck.get("state_dict", ck))
    state = {k.replace("module.", ""): v for k, v in state.items() if not k.replace("module.", "").startswith("task_head.cls_head.")}
    model.load_state_dict(state, strict=False)
    model.task_head.set_cls_head_with_text_embed(text_embed)
    model = model.cuda().eval()
    return cfg, model, text_embed


@torch.no_grad()
def _vlm_forward_chunk(model, cfg, xyz_c: np.ndarray, color_u8: np.ndarray, device: torch.device) -> torch.Tensor:
    xyz = torch.as_tensor(xyz_c, dtype=torch.float32, device=device)
    rgb = torch.as_tensor(color_u8, dtype=torch.float32, device=device) / 127.5 - 1.0
    voxel_scale = cfg.DATA_CONFIG.DATA_PROCESSOR.voxel_scale
    xyz_v = xyz * voxel_scale
    xyz_v = xyz_v - xyz_v.min(0).values
    indexed = torch.cat([torch.zeros((xyz_v.shape[0], 1), dtype=torch.float32, device=device), xyz_v], dim=-1).to(torch.int64)
    data = {
        "points_xyz": xyz,
        "rgb": rgb,
        "feats": torch.cat((rgb, xyz), dim=1),
        "points_xyz_voxel_scale": indexed,
        "batch_idxs": indexed[:, 0].to(torch.int32),
        "batch_size": 1,
        "offsets": torch.tensor([0, indexed.shape[0]], dtype=torch.int32),
        "spatial_shape": torch.clamp(indexed.max(0).values[1:] + 1, min=cfg.DATA_CONFIG.MIN_SPATIAL_SCALE),
        "seg_labels": torch.full((xyz.shape[0],), -1, dtype=torch.int64, device=device),
    }
    out = model(data)
    return F.normalize(out["all_feats"].float(), dim=-1)


@torch.no_grad()
def vlm_forward_s3dis(model, cfg, coord: np.ndarray, color_u8: np.ndarray, device: torch.device, max_vox: int = 180000) -> tuple:
    """Runs RegionPLC on 2cm-voxelized, centered S3DIS room with automatic spatial tiling for huge rooms."""
    xyz_c = coord.astype(np.float32) - coord.astype(np.float32).mean(axis=0, keepdims=True)
    vc = np.floor((xyz_c - xyz_c.min(axis=0)) * 50.0).astype(np.int64)
    dims = vc.max(axis=0) + 2
    keys = vc[:, 0] * (dims[1] * dims[2]) + vc[:, 1] * dims[2] + vc[:, 2]
    _, uniq_idx, inv_idx = np.unique(keys, return_index=True, return_inverse=True)

    xyz_u = xyz_c[uniq_idx]
    col_u = color_u8[uniq_idx]
    if xyz_u.shape[0] <= max_vox:
        feats_v = _vlm_forward_chunk(model, cfg, xyz_u, col_u, device)
    else:
        # Tile along longest XY axis with 0.5m overlap so huge auditorium/hallway rooms stay <2.5 GB VRAM
        axis = int(np.argmax(xyz_u[:, :2].max(0) - xyz_u[:, :2].min(0)))
        n_tiles = int(np.ceil(xyz_u.shape[0] / float(max_vox))) + 1
        qs = np.linspace(0.0, 1.0, n_tiles + 1)
        edges = np.quantile(xyz_u[:, axis], qs)
        feats_v = torch.zeros((xyz_u.shape[0], 512), dtype=torch.float32, device=device)
        for ti in range(n_tiles):
            lo, hi = edges[ti], edges[ti + 1]
            in_core = (xyz_u[:, axis] >= lo) & (xyz_u[:, axis] <= hi if ti == n_tiles - 1 else xyz_u[:, axis] < hi)
            in_pad = (xyz_u[:, axis] >= lo - 0.5) & (xyz_u[:, axis] <= hi + 0.5)
            pad_idx = np.nonzero(in_pad)[0]
            if pad_idx.size == 0:
                continue
            f_pad = _vlm_forward_chunk(model, cfg, xyz_u[pad_idx], col_u[pad_idx], device)
            core_in_pad = in_core[pad_idx]
            feats_v[torch.from_numpy(pad_idx[core_in_pad]).long().to(device)] = f_pad[torch.from_numpy(core_in_pad).to(device)]
            del f_pad
            torch.cuda.empty_cache()
    return feats_v, inv_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s3dis-root", default="/6TB/jh/s3dis_local/data/s3dis")
    ap.add_argument("--cache-root", default="/6TB/jh/s3dis_local/data/s3dis_cache")
    ap.add_argument("--prep-dir", default="/6TB/jh/s3dis_local/exp/s3dis_prep")
    ap.add_argument("--splits-dir", default="/6TB/jh/s3dis_local/code/3D_OCSB_v2/ws_ss_fs3d/splits_s1")
    ap.add_argument("--gfs-root", default="/6TB/jh/s3dis_local/code/GFS-VL")
    ap.add_argument("--out-pack", default="/6TB/jh/s3dis_local/exp/vlm_probe/s3dis_vlm_s0_pack.pt")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda:0")
    cfg_vlm, model_vlm, T13 = build_regionplc_s3dis(Path(args.gfs_root))
    print(f"[S3DIS_VLM] Loaded RegionPLC + CLIP T13 {tuple(T13.shape)} in {time.time()-t0:.1f}s", flush=True)

    cfg0 = json.load(open(f"{args.splits_dir}/s3dis_s1_f0_k1.json"))
    cfg1 = json.load(open(f"{args.splits_dir}/s3dis_s1_f1_k1.json"))
    dbase_f0, dbase_f1 = set(cfg0["d_base_rooms"]), set(cfg1["d_base_rooms"])
    base_ids_f0, base_ids_f1 = cfg0["base_ids"], cfg1["base_ids"]

    # Collect ALL non-Area_5 rooms (strictly excludes query_val_scenes!)
    val_set = set(cfg0["query_val_scenes"])
    all_train_rooms = sorted(
        set(cfg0["d_base_rooms"])
        | set(cfg0["splits"][0]["unlabeled_all_scans"])
        | set(it["scene_id"] for it in cfg0["splits"][0]["support"])
        | set(cfg1["splits"][0]["unlabeled_all_scans"])
        | set(it["scene_id"] for it in cfg1["splits"][0]["support"])
    )
    for f in (0, 1):
        for k in (1, 5):
            c_fk = json.load(open(f"{args.splits_dir}/s3dis_s1_f{f}_k{k}.json"))
            for sp in c_fk["splits"]:
                all_train_rooms.extend(sp["unlabeled_all_scans"])
                all_train_rooms.extend([it["scene_id"] for it in sp["support"]])
    all_train_rooms = sorted(set(all_train_rooms) - val_set)
    print(f"[S3DIS_VLM] Extracting {len(all_train_rooms)} train rooms (Area_5 val strictly excluded)...", flush=True)

    sum_f0 = torch.zeros((len(base_ids_f0), 512), dtype=torch.float64, device=device)
    cnt_f0 = torch.zeros((len(base_ids_f0),), dtype=torch.float64, device=device)
    sum_f1 = torch.zeros((len(base_ids_f1), 512), dtype=torch.float64, device=device)
    cnt_f1 = torch.zeros((len(base_ids_f1),), dtype=torch.float64, device=device)
    db_vlm_list = {0: [], 1: []}
    db_y_list = {0: [], 1: []}
    base_lut_f0 = {b: i for i, b in enumerate(base_ids_f0)}
    base_lut_f1 = {b: i for i, b in enumerate(base_ids_f1)}

    sp_vlm = {}
    room_vlm_vox = {}  # temporary cache only for support rooms to avoid re-forward
    sup_rooms_all = set()
    for f in (0, 1):
        for k in (1, 5):
            c_fk = json.load(open(f"{args.splits_dir}/s3dis_s1_f{f}_k{k}.json"))
            for it in c_fk["splits"][0]["support"]:
                sup_rooms_all.add(it["scene_id"])

    for idx, sc in enumerate(all_train_rooms):
        coord, color, _, raw_seg, _ = load_s3dis_raw(args.s3dis_root, sc)
        feats_v, inv2cm = vlm_forward_s3dis(model_vlm, cfg_vlm, coord, color, device)
        npz = np.load(os.path.join(args.cache_root, "f0", f"{sc_to_fname(sc)}.npz"))
        sp_ids = npz["sp_ids"].astype(np.int64)
        n_sp = int(npz["sp_sizes"].shape[0])

        # Pool 2cm VLM features onto geometric superpoints via exact point-to-voxel map
        sp_t = torch.from_numpy(sp_ids).to(device)
        inv_t = torch.from_numpy(inv2cm).long().to(device)
        sp_sum = torch.zeros((n_sp, 512), dtype=torch.float32, device=device)
        sp_cnt = torch.zeros((n_sp,), dtype=torch.float32, device=device)
        chunk = 200000
        for st in range(0, sp_ids.shape[0], chunk):
            ed = min(st + chunk, sp_ids.shape[0])
            s_c = sp_t[st:ed]
            f_c = feats_v[inv_t[st:ed]]
            sp_sum.index_add_(0, s_c, f_c)
            sp_cnt.index_add_(0, s_c, torch.ones((ed - st,), dtype=torch.float32, device=device))
        zvl_sp = F.normalize(sp_sum / sp_cnt.clamp_min(1.0).unsqueeze(1), dim=-1)
        zvl_sp[sp_cnt <= 0] = 0.0
        sp_vlm[sc] = zvl_sp.half().cpu()

        if sc in sup_rooms_all:
            room_vlm_vox[sc] = (feats_v.half().cpu(), inv2cm)

        # Accumulate strictly zero-leakage 40% D_base prototypes & D_base superpoints
        for fold_i, db_set, b_ids, b_lut, s_acc, c_acc in [
            (0, dbase_f0, base_ids_f0, base_lut_f0, sum_f0, cnt_f0),
            (1, dbase_f1, base_ids_f1, base_lut_f1, sum_f1, cnt_f1),
        ]:
            if sc in db_set:
                # Point-level prototypes from 2cm voxels
                fidx2 = np.zeros(feats_v.shape[0], dtype=np.int32)
                fidx2[inv2cm] = np.arange(inv2cm.shape[0], dtype=np.int32)
                v_seg = raw_seg[fidx2]
                for bi, bid in enumerate(b_ids):
                    m = v_seg == bid
                    if m.any():
                        mi = torch.from_numpy(np.nonzero(m)[0]).to(device)
                        s_acc[bi] += feats_v[mi].double().sum(dim=0)
                        c_acc[bi] += float(mi.numel())
                # Pure base superpoints for CTB counterfactual negative controls
                vp = (sp_ids >= 0) & (sp_ids < n_sp) & (raw_seg >= 0) & (raw_seg < 13)
                cnts = np.zeros((n_sp, 13), dtype=np.int32)
                np.add.at(cnts, (sp_ids[vp], raw_seg[vp]), 1)
                tot = cnts.sum(1); maj = cnts.argmax(1); pur = cnts.max(1) / np.maximum(1, tot)
                is_b = np.isin(maj, b_ids) & (tot >= 15) & (pur >= 0.85) & (sp_cnt.cpu().numpy() >= 1)
                if is_b.any():
                    db_vlm_list[fold_i].append(zvl_sp[is_b].half().cpu())
                    db_y_list[fold_i].append(torch.tensor([b_lut[int(c)] for c in maj[is_b]], dtype=torch.long))

        if (idx + 1) % 40 == 0 or (idx + 1) == len(all_train_rooms):
            print(f"  [S3DIS_VLM] {idx+1}/{len(all_train_rooms)} rooms ({time.time()-t0:.1f}s)", flush=True)

    P_vl_base = {
        0: F.normalize((sum_f0 / cnt_f0.clamp_min(1.0).unsqueeze(1)).float(), dim=-1).cpu(),
        1: F.normalize((sum_f1 / cnt_f1.clamp_min(1.0).unsqueeze(1)).float(), dim=-1).cpu(),
    }
    dbase_vlm_sp = {
        f: (torch.cat(db_vlm_list[f], dim=0), torch.cat(db_y_list[f], dim=0)) for f in (0, 1)
    }
    print(f"[S3DIS_VLM] D_base SP counts: F0={dbase_vlm_sp[0][0].shape[0]}, F1={dbase_vlm_sp[1][0].shape[0]}", flush=True)

    # Build support VLM prototypes, negative controls, and strictly faithful GFS-VL static banks (split 0)
    sup_glob_vl, sup_inst_vl, sup_neg_vl, gfsvl_banks = {}, {}, {}, {}
    for fold in (0, 1):
        ck = torch.load(f"{args.prep_dir}/prep_s3dis_f{fold}_dec0_dec2.pt", map_location="cpu", weights_only=False)
        sp_cache, u_map = ck["sp_cache"], ck["u_light_map"]
        for shot in (1, 5):
            c_fk = json.load(open(f"{args.splits_dir}/s3dis_s1_f{fold}_k{shot}.json"))
            sp_obj = c_fk["splits"][0]
            b_ids, n_ids = c_fk["base_ids"], c_fk["novel_ids"]
            N = len(n_ids)
            T_b, T_n = T13[b_ids], T13[n_ids]
            u_sc = sp_obj["unlabeled_all_scans"]
            by_sc = {}
            for it in sp_obj["support"]:
                by_sc.setdefault(it["scene_id"], []).append(it)

            sum_vl = torch.zeros((N, 512), dtype=torch.float64, device=device)
            cnt_fg = torch.zeros((N,), dtype=torch.float64, device=device)
            cls_vl_inst = {c: [] for c in range(1, N + 1)}
            zvl_sl, y_sl, r_sl, vsp_sl, nsp_sl = [], [], [], [], []
            for sc in sorted(by_sc.keys()):
                npz = np.load(os.path.join(args.cache_root, f"f{fold}", f"{sc_to_fname(sc)}.npz"))
                inv4 = npz["inverse_idx"]
                n_v4 = int(npz["voxel_dec0"].shape[0])
                fidx4 = np.zeros(n_v4, dtype=np.int32)
                fidx4[inv4] = np.arange(inv4.shape[0], dtype=np.int32)
                feats2_h, inv2 = room_vlm_vox[sc]
                zvl = feats2_h[inv2[fidx4]].float().to(device)
                _, _, _, raw_seg, raw_inst = load_s3dis_raw(args.s3dis_root, sc)
                vr, vi = raw_seg[fidx4], raw_inst[fidx4]
                vs = npz["sp_ids"][fidx4].astype(np.int64)
                vg = map_raw_to_novel_labels(vr, n_ids)
                sl = np.full(n_v4, -1, dtype=np.int32)
                sl[vg == 0] = 0
                for s_it in by_sc[sc]:
                    cid, iid, ni = s_it["orig_class_id"], s_it["instance_id"], s_it["novel_idx"]
                    m = ((vr == cid) & (vi == iid)) if iid >= 0 else (vr == cid)
                    sl[m] = ni
                    if m.any():
                        mi = torch.from_numpy(np.nonzero(m)[0]).to(device)
                        sum_vl[ni - 1] += zvl[mi].double().sum(dim=0)
                        cnt_fg[ni - 1] += float(mi.numel())
                        cls_vl_inst[ni].append(F.normalize(zvl[mi].mean(dim=0), dim=-1).cpu())
                zvl_sl.append(zvl)
                y_sl.append(torch.from_numpy(sl).to(device))
                r_sl.append(torch.from_numpy(vr.astype(np.int32)).to(device))
                vsp_sl.append(torch.from_numpy(vs).to(device))
                nsp_sl.append(int(npz["sp_sizes"].shape[0]))

            p_glob = F.normalize((sum_vl / cnt_fg.clamp_min(1.0).unsqueeze(1)).float(), dim=-1).cpu()
            neg_vl = build_support_negative_controls_eq8(zvl_sl, y_sl, r_sl, vsp_sl, nsp_sl, N)
            sup_glob_vl[(fold, shot)] = p_glob
            sup_inst_vl[(fold, shot)] = [torch.stack(cls_vl_inst[c], dim=0) for c in range(1, N + 1)]
            sup_neg_vl[(fold, shot)] = {c: v.half().cpu() for c, v in neg_vl.items()}

            # Strictly faithful GFS-VL static bank (PS 0.60 + AI 0.90)
            zvl_l, v_l, gt_l, vox_l, offs = [], [], [], [], [0]
            for sc in u_sc:
                _, vs = sp_cache[sc]
                zvl_l.append(sp_vlm[sc].float())
                v_l.append(vs)
                gt_l.append(u_map[sc]["sp_gt"])
                vox_l.append(np.bincount(u_map[sc]["v_sp"], minlength=int(u_map[sc]["n_sp"])))
                offs.append(offs[-1] + int(u_map[sc]["n_sp"]))
            zvl_u = torch.cat(zvl_l, 0).to(device)
            v_u = torch.cat(v_l, 0).to(device)
            gt_u = np.concatenate(gt_l, 0)
            vox_u = np.concatenate(vox_l, 0)
            sup_multi_gpu = [t.to(device) for t in sup_inst_vl[(fold, shot)]]
            p_gfs = run_gfsvl_faithful(zvl_u, v_u, offs, T_b, T_n, sup_multi_gpu, ps_th=0.60, ai_th=0.90)

            ious = [100.0 * vox_u[(p_gfs == c) & (gt_u == c)].sum() / max(1, vox_u[(p_gfs == c) | (gt_u == c)].sum()) for c in range(1, N + 1)]
            tp = vox_u[(p_gfs > 0) & (p_gfs == gt_u)].sum()
            fp = vox_u[(p_gfs > 0) & (p_gfs != gt_u)].sum()
            fn = vox_u[(gt_u > 0) & (p_gfs != gt_u)].sum()
            print(f"[S3DIS PACK F{fold}k{shot} GFSVL] U-mIoU={np.mean(ious):.2f}% P={100*tp/max(1,tp+fp):.1f}% R={100*tp/max(1,tp+fn):.1f}%", flush=True)
            gfsvl_banks[(fold, shot)] = {sc: p_gfs[offs[i]:offs[i + 1]].astype(np.int8) for i, sc in enumerate(u_sc)}
            del zvl_u, v_u, sup_multi_gpu
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.out_pack), exist_ok=True)
    pack = dict(
        T20=T13.cpu(),  # keep key name T20 for unified loader compatibility
        T13=T13.cpu(),
        sp_vlm=sp_vlm,
        P_vl_base=P_vl_base,
        dbase_vlm_sp=dbase_vlm_sp,
        sup_glob_vl=sup_glob_vl,
        sup_inst_vl=sup_inst_vl,
        sup_neg_vl=sup_neg_vl,
        gfsvl_banks=gfsvl_banks,
    )
    torch.save(pack, args.out_pack)
    print(f"[SAVED] {args.out_pack} ({os.path.getsize(args.out_pack)/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
