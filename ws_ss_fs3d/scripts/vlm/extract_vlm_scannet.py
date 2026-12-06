import os, sys, json, time, logging, types
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

GFS = Path("/data01/jh/code/GFS-VL")
PLA = GFS / "pointcept/models/PLA"
sys.path.insert(0, "/data01/jh/code/3D_OCSB_v2")
sys.path.insert(0, str(PLA))
sys.path.insert(0, str(GFS))

from ws_ss_fs3d.ocsb_v2.export_mp_ablation import (
    score_fg_attn_glob,
    build_clean_support_multiprotos,
    run_ocsb_nodz_atg,
    apply_paddle_20_cap_export,
)
from ws_ss_fs3d.ocsb_v1.ocsb_core import (
    project_voxels,
    pool_superpoints_eq1,
    compute_support_prototypes_eq2,
    build_support_negative_controls_eq8,
)
from ws_ss_fs3d.ocsb_v2.ablate_zero_train import load_adapt_scene
from ws_ss_fs3d.core.eval import map_raw_to_novel_labels

SCANNET20_NAMES = [
    "wall", "floor", "cabinet", "bed", "chair",
    "sofa", "table", "door", "window", "bookshelf",
    "picture", "counter", "desk", "curtain", "refrigerator",
    "shower curtain", "toilet", "sink", "bathtub", "otherfurniture",
]

dev = torch.device("cuda:0")
CACHE_PT = "/data01/jh/exp/vlm_probe/scannet20_regionplc_sp.pt"
DATA_DIR = "/data01/jh/data/scannet200_gfs/train"
FULL_SP_DIR = "/nas_data/jh_ws_ss/data/ws_ss_cache_s1_full"
PREP_DIR = "/nas_data/jh_ws_ss/exp/ocsb_v2_ablate"
SPLITS_DIR = "/data01/jh/code/3D_OCSB_v2/ws_ss_fs3d/splits_s1"


def build_regionplc_scannet20():
    if "pcseg.version" not in sys.modules:
        vm = types.ModuleType("pcseg.version")
        vm.__version__ = "0.2.0+local"
        sys.modules["pcseg.version"] = vm
    from pcseg.config import cfg, cfg_from_yaml_file, cfg_from_list
    from pcseg.models import build_vision_network, build_text_network
    from pcseg.models.text_networks import load_text_embedding_from_encoder

    prev = os.getcwd()
    os.chdir(GFS)
    try:
        cfg_file = "./pointcept/models/PLA/tools/cfgs/scannet200_models/zs/spconv_clip_caption_openscene.yaml"
        cfg_from_yaml_file(cfg_file, cfg)
    finally:
        os.chdir(prev)
    cfg.TAG = "spconv_clip_caption_openscene"
    cfg.ROOT_DIR = str(PLA)
    cfg.DATA_CONFIG.DATA_PATH = str(PLA)
    cfg.CLASS_NAMES = list(SCANNET20_NAMES)
    cfg_from_list(["TEXT_ENCODER.EXTRACT_EMBED", True], cfg)
    logger = logging.getLogger("vlm_probe")
    logger.addHandler(logging.NullHandler())

    text_encoder = build_text_network(cfg.TEXT_ENCODER).cuda()
    text_embed = load_text_embedding_from_encoder(cfg.TEXT_ENCODER, text_encoder, logger)
    text_embed = F.normalize(text_embed.float().cuda(), dim=-1)  # (20, 512)
    del text_encoder

    cfg.MODEL.TASK_HEAD.TEXT_EMBED.CHANNEL = text_embed.shape[1]
    cfg.MODEL.TASK_HEAD.TEXT_EMBED.NUM_CLASS = text_embed.shape[0]
    if cfg.MODEL.get("ADAPTER", False):
        cfg.MODEL.ADAPTER.TEXT_DIM = text_embed.shape[1]
    model = build_vision_network(model_cfg=cfg.MODEL, num_class=cfg.CLASS_NAMES, dataset=cfg.DATA_CONFIG)
    ck = torch.load(str(GFS / "pretrain_weights/sparseunet32_636.pth"), map_location="cpu", weights_only=False)
    state = ck.get("model_state", ck.get("state_dict", ck))
    state = {k.replace("module.", ""): v for k, v in state.items() if not k.replace("module.", "").startswith("task_head.cls_head.")}
    model.load_state_dict(state, strict=False)
    model.task_head.set_cls_head_with_text_embed(text_embed)
    model = model.cuda().eval()
    return cfg, model, text_embed


@torch.no_grad()
def vlm_forward_pts(model, cfg, coord, color_u8):
    xyz = torch.as_tensor(coord, dtype=torch.float32, device=dev)
    rgb = torch.as_tensor(color_u8, dtype=torch.float32, device=dev) / 127.5 - 1.0
    voxel_scale = cfg.DATA_CONFIG.DATA_PROCESSOR.voxel_scale
    xyz_v = xyz * voxel_scale
    xyz_v = xyz_v - xyz_v.min(0).values
    indexed = torch.cat([torch.zeros((xyz_v.shape[0], 1), dtype=torch.float32, device=dev), xyz_v], dim=-1).to(torch.int64)
    data = {
        "points_xyz": xyz,
        "rgb": rgb,
        "feats": torch.cat((rgb, xyz), dim=1),
        "points_xyz_voxel_scale": indexed,
        "batch_idxs": indexed[:, 0].to(torch.int32),
        "batch_size": 1,
        "offsets": torch.tensor([0, indexed.shape[0]], dtype=torch.int32),
        "spatial_shape": torch.clamp(indexed.max(0).values[1:] + 1, min=cfg.DATA_CONFIG.MIN_SPATIAL_SCALE),
        "seg_labels": torch.full((xyz.shape[0],), -1, dtype=torch.int64, device=dev),
    }
    out = model(data)
    return F.normalize(out["all_feats"].float(), dim=-1)


def extract_or_load_vlm_cache(shard_idx=-1, num_shards=1):
    if shard_idx < 0 and os.path.exists(CACHE_PT):
        print(f"[CACHE] Loading existing {CACHE_PT}", flush=True)
        return torch.load(CACHE_PT, map_location="cpu", weights_only=False)

    t0 = time.time()
    cfg, model, T20 = build_regionplc_scannet20()
    print(f"[VLM s{shard_idx}] Loaded RegionPLC + CLIP T20 {tuple(T20.shape)} in {time.time()-t0:.1f}s", flush=True)

    # Collect all scans we need: all 1,201 train scenes
    scans = sorted(d for d in os.listdir(DATA_DIR) if d.startswith("scene") and os.path.isdir(os.path.join(DATA_DIR, d)))
    if shard_idx >= 0:
        scans = scans[shard_idx::num_shards]
    # Also compute exact 40% D_base base-class prototypes per fold (strictly zero novel labels!)
    cfg0 = json.load(open(f"{SPLITS_DIR}/scannet20_s1_f0_k1.json"))
    cfg1 = json.load(open(f"{SPLITS_DIR}/scannet20_s1_f1_k1.json"))
    dbase_rooms_f0 = set(cfg0["d_base_rooms"])
    dbase_rooms_f1 = set(cfg1["d_base_rooms"])
    base_ids_f0 = cfg0["base_ids"]
    base_ids_f1 = cfg1["base_ids"]

    sum_f0 = torch.zeros((len(base_ids_f0), 512), dtype=torch.float64, device=dev)
    cnt_f0 = torch.zeros((len(base_ids_f0),), dtype=torch.float64, device=dev)
    sum_f1 = torch.zeros((len(base_ids_f1), 512), dtype=torch.float64, device=dev)
    cnt_f1 = torch.zeros((len(base_ids_f1),), dtype=torch.float64, device=dev)

    sp_vlm = {}
    for idx, sc in enumerate(scans):
        sc_dir = os.path.join(DATA_DIR, sc)
        coord = np.load(os.path.join(sc_dir, "coord.npy")).astype(np.float32)
        color = np.load(os.path.join(sc_dir, "color.npy")).astype(np.float32)
        feats = vlm_forward_pts(model, cfg, coord, color)  # (N_pts, 512) on GPU

        npz_p = os.path.join(FULL_SP_DIR, "f0/train", f"{sc}.npz")
        if os.path.exists(npz_p):
            z_npz = np.load(npz_p)
            sp_ids = torch.from_numpy(z_npz["sp_ids"].astype(np.int64)).to(dev)
            n_sp = int(z_npz["sp_sizes"].shape[0])
            z_sp, _, _ = pool_superpoints_eq1(feats, sp_ids, n_sp)
            sp_vlm[sc] = z_sp.half().cpu()

        room = sc.split("_")[0]
        if room in dbase_rooms_f0 or room in dbase_rooms_f1:
            seg20 = torch.from_numpy(np.load(os.path.join(sc_dir, "segment20.npy")).astype(np.int32)).to(dev)
            if room in dbase_rooms_f0:
                for bi, cid in enumerate(base_ids_f0):
                    m = seg20 == cid
                    if m.any():
                        sum_f0[bi] += feats[m].double().sum(dim=0)
                        cnt_f0[bi] += float(m.sum().item())
            if room in dbase_rooms_f1:
                for bi, cid in enumerate(base_ids_f1):
                    m = seg20 == cid
                    if m.any():
                        sum_f1[bi] += feats[m].double().sum(dim=0)
                        cnt_f1[bi] += float(m.sum().item())

        if (idx + 1) % 300 == 0 or (idx + 1) == len(scans):
            print(f"  extracted {idx+1}/{len(scans)} scans ({time.time()-t0:.1f}s)", flush=True)

    os.makedirs(os.path.dirname(CACHE_PT), exist_ok=True)
    if shard_idx >= 0:
        sp_path = CACHE_PT.replace(".pt", f"_s{shard_idx}.pt")
        torch.save(dict(T20=T20.cpu(), sp_vlm=sp_vlm, sum_f0=sum_f0.cpu(), cnt_f0=cnt_f0.cpu(), sum_f1=sum_f1.cpu(), cnt_f1=cnt_f1.cpu()), sp_path)
        print(f"[SHARD {shard_idx}] saved {len(sp_vlm)} scans in {time.time()-t0:.1f}s", flush=True)
        return None
    P_vl_b0 = F.normalize((sum_f0 / cnt_f0.clamp_min(1.0).unsqueeze(1)).float(), dim=-1).cpu()
    P_vl_b1 = F.normalize((sum_f1 / cnt_f1.clamp_min(1.0).unsqueeze(1)).float(), dim=-1).cpu()
    payload = dict(T20=T20.cpu(), sp_vlm=sp_vlm, P_vl_base={0: P_vl_b0, 1: P_vl_b1})
    torch.save(payload, CACHE_PT)
    print(f"[SAVED] {CACHE_PT} ({len(sp_vlm)} scenes) in {time.time()-t0:.1f}s", flush=True)
    del model
    torch.cuda.empty_cache()
    return payload


def merge_shards(num_shards=4):
    sp_vlm = {}
    sum_f0 = cnt_f0 = sum_f1 = cnt_f1 = T20 = None
    for s in range(num_shards):
        p = CACHE_PT.replace(".pt", f"_s{s}.pt")
        d = torch.load(p, map_location="cpu", weights_only=False)
        T20 = d["T20"]
        sp_vlm.update(d["sp_vlm"])
        sum_f0 = d["sum_f0"] if sum_f0 is None else sum_f0 + d["sum_f0"]
        cnt_f0 = d["cnt_f0"] if cnt_f0 is None else cnt_f0 + d["cnt_f0"]
        sum_f1 = d["sum_f1"] if sum_f1 is None else sum_f1 + d["sum_f1"]
        cnt_f1 = d["cnt_f1"] if cnt_f1 is None else cnt_f1 + d["cnt_f1"]
        os.remove(p)
    P_vl_b0 = F.normalize((sum_f0 / cnt_f0.clamp_min(1.0).unsqueeze(1)).float(), dim=-1)
    P_vl_b1 = F.normalize((sum_f1 / cnt_f1.clamp_min(1.0).unsqueeze(1)).float(), dim=-1)
    payload = dict(T20=T20, sp_vlm=sp_vlm, P_vl_base={0: P_vl_b0, 1: P_vl_b1})
    torch.save(payload, CACHE_PT)
    print(f"[MERGED] {CACHE_PT} ({len(sp_vlm)} scenes)", flush=True)


def eval_pred(tag, p_sp, gt, N, names=None):
    fg = p_sp > 0
    tp = fg & (p_sp == gt)
    gt_fg = gt > 0
    P = 100.0 * tp.sum() / max(1, fg.sum())
    R = 100.0 * tp.sum() / max(1, gt_fg.sum())
    F1 = 2 * P * R / max(1e-6, P + R)
    ious = [100.0 * ((p_sp == c) & (gt == c)).sum() / max(1, ((p_sp == c) | (gt == c)).sum()) for c in range(1, N + 1)]
    print(f"{tag:26s} | P={P:4.1f}% R={R:4.1f}% F1={F1:4.1f} | mIoU_U={np.mean(ious):5.2f}%", flush=True)
    if names is not None:
        s = " ".join(f"{n[:4]}:{v:.1f}" for n, v in zip(names, ious))
        print(f"   {s}", flush=True)
    return ious


def extract_ocsb_pred(out, v_u, N):
    p = torch.full((v_u.shape[0],), -1, dtype=torch.long, device=dev)
    cb = out["c_bar_hat"]
    wc = out["w_C"][:, 1:].max(dim=1).values
    for c in range(1, N + 1):
        p[v_u & (cb == c) & (wc > 0)] = c
        bi, wb = out["bridges"][c], out["w_B"][c]
        if bi.numel() > 0:
            p[bi[wb > 0]] = c
    return p.cpu().numpy()


@torch.no_grad()
def run_gfsvl_ps_ai(z_vl, v_u, offs, T_base, T_nov, p_sup_vl, ps_th=0.60, ai_th=0.90):
    """Faithful CVPR'25 GFS-VL (VLM + PS + AI) on unlabeled scenes U."""
    R = z_vl.shape[0]
    B, N = T_base.shape[0], T_nov.shape[0]
    T_all = torch.cat([T_base, T_nov], dim=0)  # (20, 512)
    sim_t = z_vl @ T_all.T  # (R, 20)
    raw_pred = sim_t.argmax(dim=1)  # 0..B-1 base, B..B+N-1 novel
    p_out = torch.full((R,), -1, dtype=torch.long, device=dev)

    # PS: per-scene prototype-guided selection
    ps_kept_feats = {c: [] for c in range(1, N + 1)}
    for i in range(len(offs) - 1):
        st, ed = offs[i], offs[i + 1]
        vm = v_u[st:ed]
        rp = raw_pred[st:ed]
        zu = z_vl[st:ed]
        for c in range(1, N + 1):
            m = vm & (rp == (B + c - 1))
            if not m.any():
                continue
            mu = F.normalize(zu[m].mean(dim=0), dim=-1)
            if float((mu * p_sup_vl[c - 1]).sum().item()) >= ps_th:
                p_out[st:ed][m] = c
                ps_kept_feats[c].append(zu[m])

    # AI: adaptive infilling on remaining unlabeled superpoints
    p_ai = []
    for c in range(1, N + 1):
        if ps_kept_feats[c]:
            mu_ps = F.normalize(torch.cat(ps_kept_feats[c], dim=0).mean(dim=0), dim=-1)
            p_ai.append(F.normalize(0.5 * p_sup_vl[c - 1] + 0.5 * mu_ps, dim=-1))
        else:
            p_ai.append(p_sup_vl[c - 1])
    P_ai = torch.stack(p_ai, dim=0)  # (N, 512)
    sim_ai = z_vl @ P_ai.T
    max_s, max_c = sim_ai.max(dim=1)
    fill = v_u & (p_out < 0) & (max_s >= ai_th)
    p_out[fill] = max_c[fill] + 1
    return p_out.cpu().numpy()


def main():
    payload = extract_or_load_vlm_cache()
    T20 = payload["T20"].to(dev)
    sp_vlm = payload["sp_vlm"]
    P_vl_base_map = payload["P_vl_base"]

    # Load RegionPLC once to extract exact point-level support VLM prototypes & negative controls (~2s total!)
    vlm_cfg, vlm_model, _ = build_regionplc_scannet20()
    sup_vlm_pts_cache = {}

    def get_sup_vlm_pts(sc):
        if sc not in sup_vlm_pts_cache:
            sc_dir = os.path.join(DATA_DIR, sc)
            coord = np.load(os.path.join(sc_dir, "coord.npy")).astype(np.float32)
            color = np.load(os.path.join(sc_dir, "color.npy")).astype(np.float32)
            sup_vlm_pts_cache[sc] = vlm_forward_pts(vlm_model, vlm_cfg, coord, color).cpu()
        return sup_vlm_pts_cache[sc]

    for fold in [0, 1]:
        ck = torch.load(f"{PREP_DIR}/prep_f{fold}_dec0_dec2.pt", map_location="cpu", weights_only=False)
        P3d_b = ck["P_base10"].to(dev)
        Pvl_b_raw = P_vl_base_map[fold].to(dev)
        sp_cache = ck["sp_cache"]
        u_map = ck["u_light_map"]

        for shot in [1, 5]:
            cfg = json.load(open(f"{SPLITS_DIR}/scannet20_s1_f{fold}_k{shot}.json"))
            sp_obj = cfg["splits"][0]
            b_ids, n_ids, n_names = cfg["base_ids"], cfg["novel_ids"], cfg["novel_names"]
            N = len(n_ids)
            T_b = T20[b_ids]  # (10, 512)
            T_n = T20[n_ids]  # (10, 512)

            u_sc = sp_obj["unlabeled_all_scans"]
            sup_sc = sorted(set(it["scene_id"] for it in sp_obj["support"]))
            sup_mem = dict(load_adapt_scene((sc, f"{FULL_SP_DIR}/f{fold}", n_ids, "dec0_dec2")) for sc in sup_sc)
            by_sc = {}
            for it in sp_obj["support"]:
                by_sc.setdefault(it["scene_id"], []).append(it)

            # Build exact 3D, VLM, and Joint support prototypes & negative controls
            z3_sl, zvl_sl, zj_sl, y_sl, r_sl, vsp_sl, nsp_sl = [], [], [], [], [], [], []
            cls_vl_inst = {c: [] for c in range(1, N + 1)}
            cls_j_inst = {c: [] for c in range(1, N + 1)}
            for sc in sup_sc:
                it_sc = sup_mem[sc]
                z3 = project_voxels(torch.from_numpy(it_sc["h_vox"].astype(np.float32)).to(dev), None)
                # Map full-point VLM features onto the exact voxel subset of sup_mem
                z_npz = np.load(f"{FULL_SP_DIR}/f{fold}/train/{sc}.npz")
                inv = z_npz["inverse_idx"]
                fidx = np.zeros(z3.shape[0], dtype=np.int32)
                fidx[inv] = np.arange(inv.shape[0], dtype=np.int32)
                zvl = get_sup_vlm_pts(sc)[fidx].to(dev)
                zj = F.normalize(torch.cat([z3, zvl], dim=-1), dim=-1)

                vr, vi, vs = it_sc["v_raw"], it_sc["v_inst"], it_sc["v_sp"]
                vg = map_raw_to_novel_labels(vr, n_ids)
                sl = np.full(z3.shape[0], -1, np.int32)
                sl[vg == 0] = 0
                for s_it in by_sc[sc]:
                    cid, iid, ni = s_it["orig_class_id"], s_it["instance_id"], s_it["novel_idx"]
                    m = ((vr == cid) & (vi == iid)) if iid >= 0 else (vr == cid)
                    sl[m] = ni
                    if m.any():
                        mi = torch.from_numpy(np.nonzero(m)[0]).to(dev)
                        cls_vl_inst[ni].append(F.normalize(zvl[mi].mean(dim=0), dim=-1))
                        cls_j_inst[ni].append(F.normalize(zj[mi].mean(dim=0), dim=-1))
                z3_sl.append(z3)
                zvl_sl.append(zvl)
                zj_sl.append(zj)
                y_sl.append(torch.from_numpy(sl).to(dev))
                r_sl.append(torch.from_numpy(vr.astype(np.int32)).to(dev))
                vsp_sl.append(torch.from_numpy(vs.astype(np.int64)).to(dev))
                nsp_sl.append(int(it_sc["n_sp"]))

            p3_fg, sb3 = build_clean_support_multiprotos(sp_obj["support"], sup_mem, N, shot, dev)
            neg3 = build_support_negative_controls_eq8(z3_sl, y_sl, r_sl, vsp_sl, nsp_sl, N)

            pvl_sup = compute_support_prototypes_eq2(zvl_sl, y_sl, N + 1, dev)[1:]
            neg_vl = build_support_negative_controls_eq8(zvl_sl, y_sl, r_sl, vsp_sl, nsp_sl, N)

            # Support+Text calibrated VLM prototypes (gamma=1.0: equal blend of visual support & CLIP text)
            pvl_cal_fg = F.normalize(pvl_sup + T_n, dim=-1)
            pvl_cal_bg = F.normalize(Pvl_b_raw + T_b, dim=-1)
            sb_vl = [
                torch.stack([F.normalize(p + T_n[c - 1], dim=-1) for p in cls_vl_inst[c]], dim=0)
                if (shot > 1 and len(cls_vl_inst[c]) > 1) else pvl_cal_fg[c - 1].unsqueeze(0)
                for c in range(1, N + 1)
            ]

            # Joint [3D_192d, VLM_512d] prototypes & negative controls (zero extra hyperparam!)
            pj_fg = F.normalize(torch.cat([p3_fg, pvl_cal_fg], dim=-1), dim=-1)
            pj_bg = F.normalize(torch.cat([P3d_b, pvl_cal_bg], dim=-1), dim=-1)
            sb_j = [
                torch.stack([F.normalize(torch.cat([sb3[c - 1][k], sb_vl[c - 1][k]], dim=-1), dim=-1)
                             for k in range(min(sb3[c - 1].shape[0], sb_vl[c - 1].shape[0]))], dim=0)
                if (shot > 1 and min(sb3[c - 1].shape[0], sb_vl[c - 1].shape[0]) > 1) else pj_fg[c - 1].unsqueeze(0)
                for c in range(1, N + 1)
            ]
            neg_j = build_support_negative_controls_eq8(zj_sl, y_sl, r_sl, vsp_sl, nsp_sl, N)

            # Assemble unlabeled superpoint tensors
            z3_l, zvl_l, v_l, gt_l, offs = [], [], [], [], [0]
            for sc in u_sc:
                zs3, vs = sp_cache[sc]
                z3_l.append(zs3)
                zvl_l.append(sp_vlm[sc].float())
                v_l.append(vs)
                gt_l.append(u_map[sc]["sp_gt"])
                offs.append(offs[-1] + int(u_map[sc]["n_sp"]))
            z3_u = torch.cat(z3_l, 0).to(dev)
            zvl_u = torch.cat(zvl_l, 0).to(dev)
            zj_u = F.normalize(torch.cat([z3_u, zvl_u], dim=-1), dim=-1)
            v_u = torch.cat(v_l, 0).to(dev)
            gt = np.concatenate(gt_l, 0)
            sp_vox = np.concatenate([np.bincount(u_map[sc]["v_sp"], minlength=int(u_map[sc]["n_sp"])) for sc in u_sc], 0)

            pfx = f"SN F{fold}k{shot}"
            print(f"================ {pfx} ================", flush=True)
            # 1) Pure-3D OCSB
            out3 = run_ocsb_nodz_atg(z3_u, v_u, p3_fg, sb3, P3d_b, neg3, tau=0.15)
            eval_pred(f"{pfx} 1_Pure3D_OCSB", extract_ocsb_pred(out3, v_u, N), gt, N)

            # 2) Raw RegionPLC Zero-Shot VLM (20-class text argmax)
            T_all = torch.cat([T_b, T_n], dim=0)
            rp_zs = (zvl_u @ T_all.T).argmax(dim=1)
            p_zs = torch.where(v_u & (rp_zs >= 10), rp_zs - 9, torch.full_like(rp_zs, -1)).cpu().numpy()
            eval_pred(f"{pfx} 2_RawVLM_ZS", p_zs, gt, N)

            # 3) Full CVPR'25 GFS-VL (VLM + PS + AI) at official 0.6/0.9 and looser 0.5/0.8
            p_gfs = run_gfsvl_ps_ai(zvl_u, v_u, offs, T_b, T_n, pvl_sup, ps_th=0.60, ai_th=0.90)
            eval_pred(f"{pfx} 3a_GFSVL(0.6/0.9)", p_gfs, gt, N)
            p_gfs2 = run_gfsvl_ps_ai(zvl_u, v_u, offs, T_b, T_n, pvl_sup, ps_th=0.50, ai_th=0.80)
            eval_pred(f"{pfx} 3b_GFSVL(0.5/0.8)", p_gfs2, gt, N)

            # 4) Calibrated VLM P0 (no bridging, 10 base + 10 novel support+text protos)
            s_bg_vl = torch.logsumexp((zvl_u @ pvl_cal_bg.T) / 0.15, dim=1, keepdim=True)
            s_fg_vl = score_fg_attn_glob(zvl_u, pvl_cal_fg, sb_vl, tau=0.15, tau_p=0.15)
            c0_vl = torch.cat([s_bg_vl, s_fg_vl], dim=1).argmax(dim=1)
            p_p0vl = torch.where(v_u & (c0_vl > 0), c0_vl, torch.full_like(c0_vl, -1)).cpu().numpy()
            eval_pred(f"{pfx} 4_VLM_Calib_P0", p_p0vl, gt, N)

            # 5) MM-OCSB in VLM space
            out_vl = run_ocsb_nodz_atg(zvl_u, v_u, pvl_cal_fg, sb_vl, pvl_cal_bg, neg_vl, tau=0.15)
            eval_pred(f"{pfx} 5_MM_OCSB_VLM", extract_ocsb_pred(out_vl, v_u, N), gt, N)

            # 6) MM-OCSB in Joint [3D, VLM] space (equal 50/50)
            out_j = run_ocsb_nodz_atg(zj_u, v_u, pj_fg, sb_j, pj_bg, neg_j, tau=0.15)
            eval_pred(f"{pfx} 6_MM_OCSB_Joint", extract_ocsb_pred(out_j, v_u, N), gt, N, names=n_names)

            # 7) MM-OCSB Joint + 20-class capped PADDLE (lam=0.5)
            p_jpad, _, _ = apply_paddle_20_cap_export(out_j, zj_u, v_u, pj_bg, offs, sp_vox, N, lam_mdl=0.5, tau=0.15)
            eval_pred(f"{pfx} 7_MM_Joint+PAD", p_jpad, gt, N)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--shard":
        si, ns = map(int, sys.argv[2].split("/"))
        extract_or_load_vlm_cache(si, ns)
    elif len(sys.argv) == 3 and sys.argv[1] == "--merge":
        merge_shards(int(sys.argv[2]))
    else:
        main()
