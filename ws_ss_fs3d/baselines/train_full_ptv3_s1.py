"""Stage 3: Unified Full-Backbone Unfrozen PTv3 Fine-Tuning Engine.

Supports selectable decoder feature layer via --layer:
    - dec0      (64-dim default PTv3 final decoder layer -> standard setting for all 7 baselines)
    - dec2      (128-dim intermediate decoder layer)
    - dec0_dec2 (192-dim normalized concat of dec0 + dec2 -> cross-layer setting / ablation)

Methods supported:
    - s_only         (Support S only -> lower-bound anchor)
    - fixmatch_3d    (NeurIPS'20 online weak->strong 3D consistency + EMA teacher)
    - freematch_3d   (ICLR'23 online self-adaptive EMA thresholds + EMA teacher)
    - point_conf     (Offline Point-Conf pseudo-labels + full-backbone PTv3)
    - attmpti_3d     (Offline attMPTI-3D pseudo-labels + full-backbone PTv3)
    - gfsvl_3d       (Offline GFS-VL 3D-PS+AI pseudo-labels + full-backbone PTv3)
    - scope_adapted  (Offline SCOPE-adapted IPB pseudo-labels + full-backbone PTv3)
    - dual_bridge    (Offline feature + 3D spatial bridging pseudo-labels + full-backbone PTv3)
    - spat_bridge    (Ablation: 3D spatial bridging only + full-backbone PTv3)
    - oracle         (Support S + U=ALL GT -> learnable full-backbone upper bound)

CRITICAL: Uses differentiable PTv3TrainHooks (NO .detach() on out.feat!) and asserts
non-zero encoder & decoder gradients on step 1. Runs in fp32 (safe on both A6000 & 6000 Ada).
"""

import os
import sys
import glob
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ws_ss_fs3d.core.paths import setup_sys_path, get_scannet_raw_root
from ws_ss_fs3d.core.exp_meta import MetricsLogger

setup_sys_path()
from pointcept.models.losses.lovasz import LovaszLoss
from ws_ss_fs3d.core.ptv3_extractor import build_ptv3_model
from ws_ss_fs3d.core.eval import map_raw_to_novel_labels, resolve_class_names
from ws_ss_fs3d.core.aug3d import base_voxelize_and_crop, apply_weak_3d_aug, apply_strong_3d_aug
from ws_ss_fs3d.core.losses import weighted_pointwise_ce, weighted_balanced_ce, conf_balanced_weighted_ce, joint_base_supervision_loss
from ws_ss_fs3d.data.datasets import (
    load_raw_scene,
    to_batch,
    voxelize_crop_with_weights,
    prepare_support_scenes,
    preload_val_scenes,
)
from ws_ss_fs3d.engine.models import (
    BalancedCosineHead,
    PTv3TrainHooks,
    FullBackbonePTv3,
    init_head_from_support,
    evaluate_full_res,
    evaluate_generalized_full_res,
)


def load_u_scene_with_labels(method: str, sc: str, novel_ids: list, cache_dir: str, pseudo_npz, full_sp_dir: str = ""):
    coord, color, normal, raw_seg, _ = load_raw_scene("train", sc)
    sp_full = np.load(os.path.join(full_sp_dir, "train", f"{sc}.npz"))["sp_ids"].astype(np.int32) if full_sp_dir else None
    if method == "oracle":
        lbl = map_raw_to_novel_labels(raw_seg, novel_ids).astype(np.int32)
        w = np.ones(lbl.shape[0], dtype=np.float32)
        return coord, color, normal, lbl, w, sp_full
    elif method in ("fixmatch_3d", "freematch_3d", "online_sym_oasb", "online_selftrain"):
        lbl = np.full(coord.shape[0], -1, dtype=np.int32)
        w = np.zeros(coord.shape[0], dtype=np.float32)
        return coord, color, normal, lbl, w, sp_full
    else:
        # Offline pseudo-label bank mapped losslessly to 100% full-res points via inverse_idx
        inv = np.load(os.path.join(cache_dir, "train", f"{sc}.npz"))["inverse_idx"]
        vp = pseudo_npz[f"{sc}__p"].astype(np.int32)
        raw_w = pseudo_npz[f"{sc}__w"]
        vw = (raw_w.astype(np.float32) / 255.0) if raw_w.dtype == np.uint8 else raw_w.astype(np.float32)
        return coord, color, normal, vp[inv], vw[inv], sp_full


def _build_cls_u_pools(pseudo_npz, u_scenes, num_novel):
    pools = {c: [] for c in range(1, num_novel + 1)}
    for sc in u_scenes:
        pk = f"{sc}__p"
        if pk not in pseudo_npz:
            continue
        vp = np.asarray(pseudo_npz[pk], dtype=np.int32)
        if (vp > 0).any():
            bc = np.bincount(vp[vp > 0], minlength=num_novel + 1)
            for c in range(1, num_novel + 1):
                if bc[c] >= 50:
                    pools[c].append(sc)
    return {c: v for c, v in pools.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-json", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--method", required=True, choices=[
        "s_only", "pifs", "pop_3d", "fixmatch_3d", "freematch_3d",
        "online_sym_oasb", "online_selftrain",
        "point_conf", "attmpti_3d", "gfsvl_3d", "scope_adapted", "dual_bridge", "spat_bridge", "ocsb_v1", "oracle",
    ])
    ap.add_argument("--pseudo-npz", default="")
    ap.add_argument("--layer", default="dec0", choices=["dec0", "dec2", "dec0_dec2"])
    ap.add_argument("--split-id", type=int, default=0)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr-enc", type=float, default=1e-4)
    ap.add_argument("--lr-dec", type=float, default=3e-4)
    ap.add_argument("--lr-head", type=float, default=3e-3)
    ap.add_argument("--u-weight", type=float, default=0.5)
    ap.add_argument("--u-loss-mode", default="pointwise", choices=["pointwise", "balanced", "conf_balanced"])
    ap.add_argument("--lovasz-w", type=float, default=0.5)
    ap.add_argument("--pseudo-lovasz-w", type=float, default=0.0)
    ap.add_argument("--tau", type=float, default=0.85)
    ap.add_argument("--burnin-steps", type=int, default=200)
    ap.add_argument("--rampup-steps", type=int, default=200)
    ap.add_argument("--ema-decay", type=float, default=0.99)
    ap.add_argument("--joint-head", action="store_true", help="Use unified (B + N)-class cosine head and evaluate generalized metrics (mIoU-B/N/A/HM).")
    ap.add_argument("--base-replay", type=float, default=0.0, help="Clean 40% D_base supervision weight for generalized base retention.")
    ap.add_argument("--focal-base-replay", action="store_true")
    ap.add_argument("--prep-cache", default="", help="Optional prep cache providing P_base10 when --joint-head is used with dec0_dec2.")
    ap.add_argument("--clean-warmup-steps", type=int, default=0, help="Steps to train solely on clean S + D_base before introducing U pseudo-labels.")
    ap.add_argument("--u-ramp-steps", type=int, default=100, help="Linear ramp-up steps for U pseudo-label weight after clean warmup.")
    ap.add_argument("--dual-csr-steps", type=int, nargs="*", default=[], help="Steps at which to run Dual-State OASB + CSR refresh.")
    ap.add_argument("--dual-csr-mode", default="p_soft", choices=["none", "p_soft", "p_mm", "p_med"])
    ap.add_argument("--export-csr-mode", default="p_mm", choices=["none", "p_mm", "z_sig"])
    ap.add_argument("--dual-alpha-ctx", type=float, default=0.40)
    ap.add_argument("--dual-no-edges", action="store_true")
    ap.add_argument("--dual-no-whiten", action="store_true")
    ap.add_argument("--dual-no-bridge", action="store_true")
    ap.add_argument("--dual-no-fg-damp", action="store_true")
    ap.add_argument("--dual-consensus-from-step", type=int, default=0, help="If >0, blend P_oasb and P_adapted at dual-csr steps >= this value.")
    ap.add_argument("--dual-consensus-mode", default="avg", choices=["avg", "geom", "agree"])
    ap.add_argument("--dual-adapt-oasb-from-step", type=int, default=0, help="If >0, run OASB+CSR in adapted feature space and blend 0.5*P_frz + 0.5*P_ad_oasb at steps >= this value.")
    ap.add_argument("--online-clean-verify", action="store_true", help="Enable continuous online false-bridge reweighting via a clean-only (S+D_base) verifier.")
    ap.add_argument("--online-clean-mode", default="head_v1", choices=["head_v1", "head_v2", "proto_v2"], help="Online verifier type: head_v1 (legacy), head_v2 (CE-only + fixed denom + clamp01), proto_v2 (zero-param clean EMA prototypes + fixed denom).")
    ap.add_argument("--online-clean-recover", action="store_true", help="Enable continuous online dual-head agreement recovery on abstained U superpoints.")
    ap.add_argument("--online-fg-damp", action="store_true", help="Enable parameter-free online inverse-sqrt class volume damping sqrt(med/vol_c) on U novel loss.")
    ap.add_argument("--online-no-omission-lock", action="store_true", help="Ablation: disable Eq.(3)-(4) confident-novel bridge lock in online_sym_oasb.")
    ap.add_argument("--dbase-sp-pt", default="")
    ap.add_argument("--full-sp-dir", default="")
    ap.add_argument("--edge-dir", default="")
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--sup-weight-end", type=float, default=-1.0)
    ap.add_argument("--cb-u-sample", action="store_true")
    ap.add_argument("--ocsb-proto-init", action="store_true")
    ap.add_argument("--reg-consist", type=float, default=0.0)
    ap.add_argument("--region-cache", default="")
    ap.add_argument("--extra-cache", default="")
    ap.add_argument("--unified-em-rounds", type=int, default=0)
    ap.add_argument("--unified-temp-mode", default="nll", choices=["ece", "nll"])
    ap.add_argument("--unified-rf-ood", default="gmm", choices=["sigma1", "gmm"])
    ap.add_argument("--unified-rf-fuse", default="poe", choices=["poe", "avg"])
    ap.add_argument("--online-mem-evolve", action="store_true", help="Zero-stoppage online region memory bank + epoch-boundary graph co-evolution.")
    ap.add_argument("--online-mem-pool", default="avg", choices=["avg", "log"], help="Cumulative cross-epoch pooling mode for online region memory.")
    ap.add_argument("--region-refresh-steps", type=int, nargs="*", default=[])
    ap.add_argument("--save-ckpt", default="")
    args = ap.parse_args()

    t0 = time.time()
    cfg = json.load(open(args.split_json, "r", encoding="utf-8"))
    base_ids = cfg["base_ids"]
    base_names = resolve_class_names(base_ids, "scannet20")
    novel_ids = cfg["novel_ids"]
    novel_names = cfg["novel_names"]
    val_scenes = cfg["query_val_scenes"]
    num_novel = len(novel_ids)
    sp_obj = cfg["splits"][args.split_id]
    u_scenes = sp_obj["unlabeled_all_scans"]
    device = torch.device("cuda:0")

    all_base_scans = []
    base_id_lut = {int(b): idx for idx, b in enumerate(base_ids)}
    if args.base_replay > 0.0:
        d_base_rooms = set(cfg["d_base_rooms"])
        scannet_train_dir = os.path.join(get_scannet_raw_root(), "train")
        all_base_scans = sorted([
            os.path.basename(p) for p in glob.glob(os.path.join(scannet_train_dir, "scene*"))
            if os.path.isdir(p) and os.path.basename(p).split("_")[0] in d_base_rooms
        ])
        adapt_set = set(u_scenes) | set(it["scene_id"] for it in sp_obj["support"])
        assert len(set(all_base_scans) & adapt_set) == 0, "PROTOCOL VIOLATION: D_base overlaps D_adapt!"

    seed = 1000 + args.split_id
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # Load offline pseudo-label archive into memory (~80 MB) if applicable
    pseudo_npz = None
    dual_csr_steps = set(args.dual_csr_steps or [])
    need_init_npz = (not args.online_mem_evolve) and ((not dual_csr_steps) or (args.clean_warmup_steps < min(dual_csr_steps)))
    if args.method in ("point_conf", "attmpti_3d", "gfsvl_3d", "scope_adapted", "dual_bridge", "spat_bridge", "ocsb_v1"):
        if need_init_npz:
            assert args.pseudo_npz and os.path.isfile(args.pseudo_npz), f"Missing --pseudo-npz {args.pseudo_npz}"
            pseudo_npz = np.load(args.pseudo_npz)
        else:
            pseudo_npz = {}

    dual_bank = None
    dual_csr_logs = []
    if dual_csr_steps:
        from ws_ss_fs3d.methods.dual_state_csr import build_frozen_oasb_bank, run_dual_state_refresh
        assert args.prep_cache and args.dbase_sp_pt and args.full_sp_dir, "Dual-state CSR requires --prep-cache, --dbase-sp-pt, and --full-sp-dir"
        dual_bank = build_frozen_oasb_bank(
            sp_obj, novel_ids, len(base_ids), args.layer, args.ckpt,
            args.prep_cache, args.dbase_sp_pt, args.full_sp_dir, args.cache_dir,
            args.edge_dir, args.dual_alpha_ctx, device,
        )

    reg_refresh_steps = set(args.region_refresh_steps or [])
    reg_refresh_bank = None
    online_mem_bank = None
    reg_refresh_logs = []
    reg_sp_map = None
    if args.online_mem_evolve:
        from ws_ss_fs3d.obj_gfs.unified_osg_em import build_online_memory_bank
        assert args.region_cache and args.prep_cache and args.dbase_sp_pt and args.full_sp_dir
        online_mem_bank, pseudo_npz, init_mem_diag = build_online_memory_bank(
            sp_obj, novel_ids, args.prep_cache, args.dbase_sp_pt, args.region_cache,
            args.extra_cache, args.full_sp_dir, device,
            n_em_rounds=max(args.unified_em_rounds, 2),
            temp_mode=args.unified_temp_mode,
            refresh_ood=args.unified_rf_ood,
            pool_mode=args.online_mem_pool,
            feat_dim=FullBackbonePTv3.LAYER_DIMS[args.layer],
            seed=42,
        )
        init_mem_diag["step"] = 0
        init_mem_diag["epoch"] = 0
        reg_refresh_logs.append(init_mem_diag)
        reg_sp_map = online_mem_bank.reg_sp_map
    elif reg_refresh_steps:
        assert args.region_cache and args.prep_cache and args.dbase_sp_pt and args.full_sp_dir
        if args.unified_em_rounds > 0:
            from ws_ss_fs3d.obj_gfs.unified_osg_em import build_unified_refresh_bank as _build_rb, run_unified_region_refresh as _run_rr
            reg_refresh_bank = _build_rb(
                sp_obj, novel_ids, args.prep_cache, args.dbase_sp_pt, args.region_cache,
                args.extra_cache, args.full_sp_dir, device,
                n_em_rounds=args.unified_em_rounds,
                temp_mode=args.unified_temp_mode,
                refresh_ood=args.unified_rf_ood,
                refresh_fuse=args.unified_rf_fuse,
                seed=42,
            )
        else:
            from ws_ss_fs3d.obj_gfs.region_refresh import build_region_refresh_bank as _build_rb, run_region_oasb_refresh as _run_rr
            reg_refresh_bank = _build_rb(
                sp_obj, novel_ids, args.prep_cache, args.dbase_sp_pt, args.region_cache,
                args.extra_cache, args.full_sp_dir, device,
                delta_ood=1.0, tau_pi=0.45, post_prior=True, seed=42,
            )
        reg_sp_map = reg_refresh_bank["reg_sp_map"]
    elif args.reg_consist > 0.0 and args.region_cache and os.path.isfile(args.region_cache):
        rc_tmp = torch.load(args.region_cache, map_location="cpu", weights_only=False)["scenes"]
        reg_sp_map = {sc: rc_tmp[sc]["r_sp"].astype(np.int32) for sc in u_scenes if sc in rc_tmp}
        if args.extra_cache and os.path.isfile(args.extra_cache):
            ex_rc = torch.load(args.extra_cache, map_location="cpu", weights_only=False)["reg_scenes"]
            for sc in u_scenes:
                if sc not in reg_sp_map and sc in ex_rc:
                    reg_sp_map[sc] = ex_rc[sc]["r_sp"].astype(np.int32)
        del rc_tmp

    sup_scenes = prepare_support_scenes(sp_obj, novel_ids)
    val_cache = preload_val_scenes(val_scenes, novel_ids, base_ids=base_ids if args.joint_head else None)
    metrics_logger = MetricsLogger(args.out_json)
    print(
        f"[START] method={args.method} layer={args.layer} joint={args.joint_head} base_rep={args.base_replay} u_loss={args.u_loss_mode} split={args.split_id} "
        f"S_scenes={len(sup_scenes)} U_scans={len(u_scenes)} D_base={len(all_base_scans)} steps={args.steps}x{args.grad_accum} preload={time.time()-t0:.1f}s",
        flush=True,
    )

    seg_model = build_ptv3_model(args.ckpt, num_classes=10, device=device)
    num_base_head = len(base_ids) if args.joint_head else 0
    p_base_init = None
    if args.joint_head:
        if args.layer == "dec0" and hasattr(seg_model, "seg_head") and seg_model.seg_head.weight.shape == (num_base_head, 64):
            p_base_init = F.normalize(seg_model.seg_head.weight.detach().float(), dim=-1)
        elif args.prep_cache and os.path.isfile(args.prep_cache):
            p_base_init = torch.load(args.prep_cache, map_location="cpu", weights_only=False)["P_base10"].to(device)
    model = FullBackbonePTv3(seg_model.backbone, num_novel, layer=args.layer, num_base=num_base_head).to(device)
    init_head_from_support(model, sup_scenes, num_novel, device, rng, p_base=p_base_init)
    if args.joint_head and args.ocsb_proto_init and pseudo_npz is not None and args.prep_cache:
        from ws_ss_fs3d.obj_gfs.region_refresh import apply_bridged_proto_init
        apply_bridged_proto_init(
            model, pseudo_npz, args.prep_cache, args.extra_cache,
            u_scenes, num_base_head, num_novel, device,
        )

    # Independent EMA Teacher for online SSL, or frozen Stage-1 reference teacher for PIFS base-logit KD
    teacher = None
    ref_teacher = None
    sym_oasb_q = None
    is_online_ssl = args.method in ("fixmatch_3d", "freematch_3d")
    is_online_oasb = args.method in ("online_sym_oasb", "online_selftrain")
    if is_online_oasb:
        assert args.joint_head and args.full_sp_dir, "online_sym_oasb / online_selftrain requires --joint-head and --full-sp-dir"
        from ws_ss_fs3d.methods.online_sym_oasb import OnlineSymOASBQueue
        sym_oasb_q = OnlineSymOASBQueue(
            num_base_head, num_novel, model.feat_dim, device,
            omission_lock=(not args.online_no_omission_lock),
        )
        for sc_s_it in sup_scenes:
            sc_s_it["sp_ids"] = np.load(os.path.join(args.full_sp_dir, "train", f"{sc_s_it['scene_id']}.npz"))["sp_ids"].astype(np.int32)
    if is_online_ssl:
        t_seg = build_ptv3_model(args.ckpt, num_classes=10, device=device)
        teacher = FullBackbonePTv3(t_seg.backbone, num_novel, layer=args.layer, num_base=num_base_head).to(device)
        teacher.load_state_dict(model.state_dict())
        for p in teacher.parameters():
            p.requires_grad = False
        teacher.eval()
    if args.method == "pifs" and args.joint_head:
        r_seg = build_ptv3_model(args.ckpt, num_classes=10, device=device)
        ref_teacher = FullBackbonePTv3(r_seg.backbone, num_novel, layer=args.layer, num_base=num_base_head).to(device)
        ref_teacher.load_state_dict(model.state_dict())
        for p in ref_teacher.parameters():
            p.requires_grad = False
        ref_teacher.eval()

    # Full-backbone unfreezing with differential LRs
    clean_head = None
    clean_protos = None
    if args.online_clean_verify and args.joint_head:
        if args.online_clean_mode == "proto_v2":
            clean_protos = F.normalize(model.head.weight.detach().float().clone(), dim=-1)
        else:
            clean_head = BalancedCosineHead(model.feat_dim, num_base_head + num_novel, scale=12.0).to(device)
            clean_head.load_state_dict(model.head.state_dict())
    enc_params, dec_params, head_params = [], [], list(model.head.parameters()) + (list(clean_head.parameters()) if clean_head is not None else [])
    for name, p in model.backbone.named_parameters():
        p.requires_grad = True
        if name.startswith("dec."):
            dec_params.append(p)
        else:
            enc_params.append(p)
    assert len(enc_params) > 0 and len(dec_params) > 0

    opt = torch.optim.AdamW([
        dict(params=enc_params, lr=args.lr_enc, weight_decay=1e-2),
        dict(params=dec_params, lr=args.lr_dec, weight_decay=1e-2),
        dict(params=head_params, lr=args.lr_head, weight_decay=1e-3),
    ])
    warmup = max(10, int(0.05 * args.steps))

    def lr_lambda(st):
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, args.steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    lovasz_fn = LovaszLoss(mode="multiclass", ignore_index=-1)

    # FreeMatch EMA state & online clean-head verification stats
    ema_p_glob = 0.5
    ema_p_cls = np.full(num_novel + 1, 1.0 / (num_novel + 1), dtype=np.float32)
    ema_clean_p = np.zeros(num_novel + 1, dtype=np.float32)
    ema_clean_init = np.zeros(num_novel + 1, dtype=bool)
    diag_bg_pass, diag_fg_pass, diag_act_nv = [], [], []
    diag_cv_w, diag_cv_rec = [], []
    diag_ob_fg, diag_ob_fn, diag_ob_fb = [], [], []
    ema_u_vol = np.zeros(num_novel + 1, dtype=np.float32)
    ema_u_vol_steps = 0
    eval_history = []

    u_order = rng.permutation(len(u_scenes))
    u_ptr = 0
    cls_u_pools = _build_cls_u_pools(pseudo_npz, u_scenes, num_novel) if (args.cb_u_sample and pseudo_npz is not None) else None
    grad_checked = False
    base_u_scale = 1.0 if args.method == "oracle" else args.u_weight
    if args.joint_head:
        res0, gen0 = evaluate_generalized_full_res(model, val_cache, base_names, novel_names, device)
        eval_history.append(dict(step=0, **res0, gen=gen0))
        print(
            f"  [INIT-EVAL step 0] mIoU-B={gen0['mIoU_B']:.2f}% mIoU-N={gen0['mIoU_N']:.2f}% "
            f"mIoU-A={gen0['mIoU_A']:.2f}% HM={gen0['HM']:.2f}% | marg_N={res0['mIoU']:.2f}%",
            flush=True,
        )

    for step in range(1, args.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        tot_loss_val = 0.0

        # Effective u_scale: online SSL uses supervised burn-in + linear ramp-up; offline uses gentle 100-step ramp
        if args.method in ("s_only", "pifs", "pop_3d"):
            eff_u_scale = 0.0
        elif args.method == "oracle":
            eff_u_scale = 1.0
        elif is_online_ssl:
            if step <= args.burnin_steps:
                eff_u_scale = 0.0
            else:
                ramp = min(1.0, float(step - args.burnin_steps) / float(max(1, args.rampup_steps)))
                eff_u_scale = base_u_scale * ramp
        else:
            if step <= args.clean_warmup_steps:
                eff_u_scale = 0.0
            else:
                ramp = min(1.0, float(step - args.clean_warmup_steps) / float(max(1, args.u_ramp_steps)))
                eff_u_scale = base_u_scale * ramp

        for _ in range(args.grad_accum):
            # 1. Support S supervised forward
            sc_s = sup_scenes[int(rng.integers(0, len(sup_scenes)))]
            if is_online_oasb:
                cs_v, cols_v, nors_v, lbls_v, _, sps_v = voxelize_crop_with_weights(
                    sc_s["coord"], sc_s["color"], sc_s["normal"], sc_s["lbl"], None,
                    point_max=65536, rng=rng, center_on_fg=True, extra_ids=sc_s["sp_ids"],
                )
            else:
                cs_v, cols_v, nors_v, lbls_v = base_voxelize_and_crop(
                    sc_s["coord"], sc_s["color"], sc_s["normal"], sc_s["lbl"],
                    point_max=65536, rng=rng, center_on_fg=True,
                )
                sps_v = None
            aug_s = apply_strong_3d_aug(cs_v, cols_v, nors_v, rng=rng)
            y_s = torch.from_numpy(lbls_v[aug_s["keep_idx"]]).long().to(device)
            w_s = torch.ones_like(y_s, dtype=torch.float32)
            b_s = to_batch(aug_s, device)
            lg_s_j, feat_s = model.forward_joint(b_s)
            lg_s = model.marginalize_to_novel(lg_s_j)
            if args.method == "online_sym_oasb" and sym_oasb_q is not None and sps_v is not None:
                sp_s_t = torch.from_numpy(sps_v[aug_s["keep_idx"]]).long().to(device)
                sym_oasb_q.update_from_support(feat_s, y_s, sp_s_t, model.head)
            loss_s = weighted_balanced_ce(lg_s, y_s, w_s, num_novel)
            if args.lovasz_w > 0 and (y_s > 0).any():
                loss_s = loss_s + args.lovasz_w * lovasz_fn(lg_s, y_s)
            if args.method == "pifs" and ref_teacher is not None and (y_s == 0).any():
                with torch.no_grad():
                    ref_j, _ = ref_teacher.forward_joint(b_s)
                    p_ref_b = F.softmax(ref_j[y_s == 0, :num_base_head], dim=-1)
                loss_kd = F.kl_div(F.log_softmax(lg_s_j[y_s == 0, :num_base_head], dim=-1), p_ref_b, reduction="batchmean")
                loss_s = loss_s + 1.0 * loss_kd
            if args.sup_weight_end >= 0.0:
                prog_s = float(step - 1) / float(max(1, args.steps - 1))
                eff_sup_w = args.sup_weight_end + (1.0 - args.sup_weight_end) * 0.5 * (1.0 + float(np.cos(np.pi * prog_s)))
            else:
                eff_sup_w = 1.0
            ((eff_sup_w * loss_s) / float(args.grad_accum)).backward()
            tot_loss_val += float(eff_sup_w * loss_s.item()) / float(args.grad_accum)
            if clean_head is not None:
                lg_sc = model.marginalize_to_novel(clean_head(feat_s.detach()))
                loss_sc = weighted_balanced_ce(lg_sc, y_s, w_s, num_novel)
                if args.online_clean_mode == "head_v1" and args.lovasz_w > 0 and (y_s > 0).any():
                    loss_sc = loss_sc + args.lovasz_w * lovasz_fn(lg_sc, y_s)
                (loss_sc / float(args.grad_accum)).backward()
                del lg_sc, loss_sc
            elif clean_protos is not None:
                with torch.no_grad():
                    fs_d = F.normalize(feat_s.detach().float(), dim=-1)
                    for c_i in range(1, num_novel + 1):
                        mcs = y_s == c_i
                        if int(mcs.sum().item()) >= 16:
                            mu_c = F.normalize(fs_d[mcs].mean(dim=0), dim=-1)
                            clean_protos[num_base_head + c_i - 1] = F.normalize(0.95 * clean_protos[num_base_head + c_i - 1] + 0.05 * mu_c, dim=-1)
            del lg_s_j, feat_s, lg_s, loss_s

            if eff_u_scale > 0.0:
                if cls_u_pools and rng.random() < 0.5:
                    avail_cls = list(cls_u_pools.keys())
                    c_pick = avail_cls[int(rng.integers(0, len(avail_cls)))]
                    sc_list = cls_u_pools[c_pick]
                    sc_u_id = sc_list[int(rng.integers(0, len(sc_list)))]
                else:
                    if u_ptr >= len(u_order):
                        u_order = rng.permutation(len(u_scenes))
                        u_ptr = 0
                    sc_u_id = u_scenes[int(u_order[u_ptr])]
                    u_ptr += 1

                use_clean_v = (clean_head is not None or clean_protos is not None)
                need_sp = ((use_clean_v or is_online_oasb or args.reg_consist > 0.0 or (online_mem_bank is not None)) and bool(args.full_sp_dir))
                c_u, col_u, nrm_u, lbl_u, wt_u, sp_full_u = load_u_scene_with_labels(
                    args.method, sc_u_id, novel_ids, args.cache_dir, pseudo_npz,
                    full_sp_dir=(args.full_sp_dir if need_sp else ""),
                )
                if need_sp and sp_full_u is not None:
                    cu_v, colu_v, noru_v, lblu_v, wu_v, spu_v = voxelize_crop_with_weights(
                        c_u, col_u, nrm_u, lbl_u, wt_u, point_max=65536, rng=rng, center_on_fg=False, extra_ids=sp_full_u,
                    )
                else:
                    cu_v, colu_v, noru_v, lblu_v, wu_v = voxelize_crop_with_weights(
                        c_u, col_u, nrm_u, lbl_u, wt_u, point_max=65536, rng=rng, center_on_fg=False,
                    )
                    spu_v = None

                loss_u = None
                if is_online_ssl:
                    aug_w = apply_weak_3d_aug(cu_v, colu_v, noru_v, rng=rng)
                    teacher.eval()
                    with torch.no_grad():
                        pw = F.softmax(teacher(to_batch(aug_w, device)), dim=-1)
                        conf_w, pred_w = pw.max(dim=-1)

                    if args.method == "fixmatch_3d":
                        mask_w = conf_w >= args.tau
                    else:
                        c_np = conf_w.detach().cpu().numpy()
                        p_np = pred_w.detach().cpu().numpy()
                        ema_p_glob = 0.99 * ema_p_glob + 0.01 * float(c_np.mean())
                        for c in range(num_novel + 1):
                            mc = p_np == c
                            if mc.any():
                                ema_p_cls[c] = 0.99 * ema_p_cls[c] + 0.01 * float(c_np[mc].mean())
                        tau_cls = torch.from_numpy(ema_p_glob * (ema_p_cls / max(float(ema_p_cls.max()), 1e-6))).to(device)
                        mask_w = conf_w >= tau_cls[pred_w].clamp(0.70, 0.95)

                    # Diagnostics
                    m_bg_w = pred_w == 0
                    m_fg_w = pred_w > 0
                    diag_bg_pass.append(float(mask_w[m_bg_w].float().mean().item()) if m_bg_w.any() else 0.0)
                    diag_fg_pass.append(float(mask_w[m_fg_w].float().mean().item()) if m_fg_w.any() else 0.0)
                    diag_act_nv.append(int(torch.unique(pred_w[mask_w & m_fg_w]).numel()))

                    aug_st = apply_strong_3d_aug(cu_v, colu_v, noru_v, rng=rng)
                    kidx = torch.from_numpy(aug_st["keep_idx"]).long().to(device)
                    y_u = torch.where(mask_w[kidx], pred_w[kidx], torch.full_like(pred_w[kidx], -1))
                    w_u = conf_w[kidx].detach()
                    if (y_u >= 0).any():
                        lg_u = model(to_batch(aug_st, device))
                        if args.u_loss_mode == "pointwise":
                            loss_u = weighted_pointwise_ce(lg_u, y_u, w_u)
                        else:
                            loss_u = weighted_balanced_ce(lg_u, y_u, w_u, num_novel)
                        if args.pseudo_lovasz_w > 0 and (y_u > 0).any():
                            loss_u = loss_u + args.pseudo_lovasz_w * lovasz_fn(lg_u, y_u)
                elif is_online_oasb:
                    aug_st = apply_strong_3d_aug(cu_v, colu_v, noru_v, rng=rng)
                    kidx = aug_st["keep_idx"]
                    sp_u_t = torch.from_numpy(spu_v[kidx]).long().to(device)
                    lg_u_j, feat_u = model.forward_joint(to_batch(aug_st, device))
                    lg_u = model.marginalize_to_novel(lg_u_j)
                    y_u, w_u, ob_d = sym_oasb_q.bridge_and_predict(
                        feat_u, sp_u_t, model.head,
                        use_bridge=(args.method == "online_sym_oasb"),
                        update_u_queue=(args.method == "online_sym_oasb"),
                    )
                    diag_ob_fg.append(ob_d["fg_ratio"])
                    diag_ob_fn.append(ob_d["flip_to_nov"])
                    diag_ob_fb.append(ob_d["flip_to_base"])
                    if ((y_u >= 0) & (w_u > 0)).any():
                        if args.online_fg_damp:
                            ema_u_vol_steps += 1
                            mom_v = min(0.98, float(ema_u_vol_steps - 1) / float(max(ema_u_vol_steps, 1)))
                            for c_i in range(1, num_novel + 1):
                                cnt_ci = float((y_u == c_i).sum().item())
                                ema_u_vol[c_i] = mom_v * ema_u_vol[c_i] + (1.0 - mom_v) * cnt_ci
                            pos_vs = [float(ema_u_vol[c_i]) for c_i in range(1, num_novel + 1) if ema_u_vol[c_i] > 0.0]
                            if len(pos_vs) >= 2:
                                med_v = float(np.median(pos_vs))
                                for c_i in range(1, num_novel + 1):
                                    if ema_u_vol[c_i] > med_v:
                                        w_u[y_u == c_i] *= float(np.sqrt(med_v / float(ema_u_vol[c_i])))
                        loss_u = weighted_pointwise_ce(lg_u, y_u, w_u)
                    del lg_u_j, feat_u
                else:
                    # Offline pseudo-label OR Oracle GT
                    aug_st = apply_strong_3d_aug(cu_v, colu_v, noru_v, rng=rng)
                    kidx = aug_st["keep_idx"]
                    y_u = torch.from_numpy(lblu_v[kidx]).long().to(device)
                    w_u = torch.from_numpy(wu_v[kidx]).float().to(device)
                    can_rec = (use_clean_v and args.online_clean_recover and step > args.u_ramp_steps)
                    has_u_sup = bool(((y_u >= 0) & (w_u > 0)).any())
                    if has_u_sup or can_rec:
                        lg_u_j, feat_u = model.forward_joint(to_batch(aug_st, device))
                        if online_mem_bank is not None and spu_v is not None:
                            has_col = bool(np.abs(aug_st["feat"][:, :3]).max() > 1e-4)
                            online_mem_bank.observe_scene(sc_u_id, feat_u, spu_v[kidx], has_color=has_col)
                        lg_u = model.marginalize_to_novel(lg_u_j)
                        v_u = None
                        if use_clean_v:
                            with torch.no_grad():
                                f_n = F.normalize(feat_u.detach().float(), dim=-1)
                                def _score_clean(z_in):
                                    if clean_head is not None:
                                        return F.softmax(clean_head(z_in), dim=-1)
                                    return F.softmax(12.0 * (z_in @ clean_protos.T), dim=-1)
                                if spu_v is not None:
                                    sp_t = torch.from_numpy(spu_v[kidx]).long().to(device)
                                    uniq_sp, inv_sp, cnt_sp = torch.unique(sp_t, return_inverse=True, return_counts=True)
                                    sp_sum = torch.zeros((uniq_sp.shape[0], f_n.shape[1]), device=device, dtype=f_n.dtype)
                                    sp_sum.index_add_(0, inv_sp, f_n)
                                    z_sp = F.normalize(sp_sum / cnt_sp.float().clamp_min(1.0).unsqueeze(1), dim=-1)
                                    p_cl_v = _score_clean(z_sp)[inv_sp]
                                    p_mn_v = F.softmax(model.head(z_sp), dim=-1)[inv_sp]
                                else:
                                    p_cl_v = _score_clean(f_n)
                                    p_mn_v = F.softmax(lg_u_j.detach().float(), dim=-1)
                                m_fg_u = (y_u > 0) & (w_u > 0)
                                v_u = torch.ones_like(w_u)
                                if m_fg_u.any():
                                    v_acc = []
                                    for c_i in range(1, num_novel + 1):
                                        mc = m_fg_u & (y_u == c_i)
                                        if mc.any():
                                            pc_v = p_cl_v[mc, num_base_head + c_i - 1]
                                            cur_m = float(pc_v.mean().item())
                                            if not ema_clean_init[c_i]:
                                                ema_clean_p[c_i] = cur_m
                                                ema_clean_init[c_i] = True
                                            else:
                                                ema_clean_p[c_i] = 0.98 * ema_clean_p[c_i] + 0.02 * cur_m
                                            pm_c = max(float(ema_clean_p[c_i]), 1e-6)
                                            if args.online_clean_mode == "head_v1":
                                                v_w = pc_v / (pc_v + pm_c)
                                                w_u[mc] = w_u[mc] * v_w
                                            else:
                                                v_w = (pc_v / pm_c).clamp(0.0, 1.0)
                                                v_u[mc] = v_w
                                            v_acc.append(float(v_w.mean().item()))
                                    if v_acc:
                                        diag_cv_w.append(float(np.mean(v_acc)))
                                if can_rec:
                                    m_unk = y_u < 0
                                    if m_unk.any():
                                        P_cl_m = torch.cat([p_cl_v[m_unk, :num_base_head].sum(dim=-1, keepdim=True), p_cl_v[m_unk, num_base_head:]], dim=-1)
                                        P_mn_m = torch.cat([p_mn_v[m_unk, :num_base_head].sum(dim=-1, keepdim=True), p_mn_v[m_unk, num_base_head:]], dim=-1)
                                        c_cl = P_cl_m.argmax(dim=-1)
                                        c_mn = P_mn_m.argmax(dim=-1)
                                        p_cl_top = P_cl_m.gather(1, c_mn.unsqueeze(1)).squeeze(1)
                                        p_mn_top = P_mn_m.gather(1, c_mn.unsqueeze(1)).squeeze(1)
                                        conf_g = torch.sqrt((p_cl_top * p_mn_top).clamp_min(1e-12))
                                        m_rec = (c_mn > 0) & (c_mn == c_cl) & (conf_g >= 0.50)
                                        diag_cv_rec.append(float(m_rec.float().mean().item()))
                                        if m_rec.any():
                                            unk_idx = torch.nonzero(m_unk, as_tuple=False).squeeze(-1)[m_rec]
                                            y_u[unk_idx] = c_mn[m_rec]
                                            w_u[unk_idx] = conf_g[m_rec]
                        if ((y_u >= 0) & (w_u > 0)).any():
                            if use_clean_v and args.online_clean_mode != "head_v1" and v_u is not None:
                                m_vu = (y_u >= 0) & (w_u > 0)
                                ce_u = F.cross_entropy(lg_u[m_vu], y_u[m_vu], reduction="none")
                                loss_u = (ce_u * w_u[m_vu] * v_u[m_vu]).sum() / w_u[m_vu].sum().clamp_min(1e-6)
                            elif args.method == "oracle" or args.u_loss_mode == "balanced":
                                loss_u = weighted_balanced_ce(lg_u, y_u, w_u, num_novel)
                            elif args.u_loss_mode == "conf_balanced":
                                loss_u = conf_balanced_weighted_ce(lg_u, y_u, w_u, num_novel)
                            else:
                                loss_u = weighted_pointwise_ce(lg_u, y_u, w_u)
                            lw = args.lovasz_w if args.method == "oracle" else args.pseudo_lovasz_w
                            if lw > 0 and ((y_u > 0) & (w_u > 0)).any():
                                loss_u = loss_u + lw * lovasz_fn(lg_u, y_u)
                            if args.reg_consist > 0.0 and spu_v is not None and reg_sp_map is not None and sc_u_id in reg_sp_map:
                                r_lut = reg_sp_map[sc_u_id]
                                sp_k = np.minimum(spu_v[aug_st["keep_idx"]], r_lut.shape[0] - 1)
                                reg_t = torch.from_numpy(r_lut[sp_k]).long().to(device)
                                m_rc = (y_u > 0) & (w_u > 0) & (reg_t >= 0)
                                if int(m_rc.sum().item()) >= 16:
                                    r_sel = reg_t[m_rc]
                                    uniq_r, inv_r, cnt_r = torch.unique(r_sel, return_inverse=True, return_counts=True)
                                    f_sel = F.normalize(feat_u[m_rc], dim=-1)
                                    r_sum = torch.zeros((uniq_r.shape[0], f_sel.shape[1]), device=device, dtype=f_sel.dtype)
                                    r_sum.index_add_(0, inv_r, f_sel.detach())
                                    r_mean = F.normalize(r_sum / cnt_r.float().clamp_min(1.0).unsqueeze(1), dim=-1)
                                    multi_r = cnt_r[inv_r] >= 4
                                    if multi_r.any():
                                        w_rc = w_u[m_rc][multi_r]
                                        loss_rc = (((1.0 - (f_sel[multi_r] * r_mean[inv_r[multi_r]]).sum(dim=-1)) * w_rc).sum() / w_rc.sum().clamp_min(1e-6))
                                        loss_u = loss_u + args.reg_consist * loss_rc
                        del lg_u_j, feat_u
                    elif online_mem_bank is not None and spu_v is not None:
                        has_col = bool(np.abs(aug_st["feat"][:, :3]).max() > 1e-4)
                        if has_col:
                            with torch.no_grad():
                                feat_u_ng = model.extract_feat(to_batch(aug_st, device))
                            online_mem_bank.observe_scene(sc_u_id, feat_u_ng, spu_v[kidx], has_color=True)
                            del feat_u_ng
                        else:
                            online_mem_bank.observe_scene(sc_u_id, None, None, has_color=False)

                if loss_u is not None:
                    ((eff_u_scale * loss_u) / float(args.grad_accum)).backward()
                    tot_loss_val += float(eff_u_scale * loss_u.item()) / float(args.grad_accum)
                    del lg_u, loss_u

        if args.joint_head and args.base_replay > 0.0 and all_base_scans:
            sc_b = all_base_scans[int(rng.integers(0, len(all_base_scans)))]
            cb, colb, nrmb, raw_b, _ = load_raw_scene("train", sc_b)
            yb = np.full(raw_b.shape[0], -1, dtype=np.int32)
            for orig_id, b_idx in base_id_lut.items():
                yb[raw_b == orig_id] = b_idx
            if args.method == "online_sym_oasb" and sym_oasb_q is not None and args.full_sp_dir:
                sp_b_full = np.load(os.path.join(args.full_sp_dir, "train", f"{sc_b}.npz"))["sp_ids"].astype(np.int32)
                cb_v, colb_v, norb_v, yb_v, _, spb_v = voxelize_crop_with_weights(
                    cb, colb, nrmb, yb, None, point_max=65536, rng=rng, center_on_fg=False, extra_ids=sp_b_full,
                )
            else:
                cb_v, colb_v, norb_v, yb_v = base_voxelize_and_crop(cb, colb, nrmb, yb, point_max=65536, rng=rng, center_on_fg=False)
                spb_v = None
            aug_b = apply_strong_3d_aug(cb_v, colb_v, norb_v, rng=rng)
            yb_t = torch.from_numpy(yb_v[aug_b["keep_idx"]]).long().to(device)
            mb = yb_t >= 0
            if mb.any():
                b_b = to_batch(aug_b, device)
                lg_b, feat_b = model.forward_joint(b_b)
                if args.method == "online_sym_oasb" and sym_oasb_q is not None and spb_v is not None:
                    sp_b_t = torch.from_numpy(spb_v[aug_b["keep_idx"]]).long().to(device)
                    sym_oasb_q.update_from_base(feat_b, yb_t, sp_b_t, model.head)
                loss_rep = joint_base_supervision_loss(lg_b[mb], yb_t[mb], num_base_head, args.base_replay, focal=args.focal_base_replay)
                if args.method == "pifs" and ref_teacher is not None:
                    with torch.no_grad():
                        ref_b, _ = ref_teacher.forward_joint(b_b)
                        p_rb = F.softmax(ref_b[mb, :num_base_head], dim=-1)
                    loss_rep = loss_rep + 1.0 * F.kl_div(F.log_softmax(lg_b[mb, :num_base_head], dim=-1), p_rb, reduction="batchmean")
                loss_rep.backward()
                tot_loss_val += float(loss_rep.item())
                if clean_head is not None:
                    loss_bc = joint_base_supervision_loss(clean_head(feat_b[mb].detach()), yb_t[mb], num_base_head, args.base_replay, focal=False)
                    loss_bc.backward()
                    del loss_bc
                elif clean_protos is not None:
                    with torch.no_grad():
                        fb_d = F.normalize(feat_b[mb].detach().float(), dim=-1)
                        yb_m = yb_t[mb]
                        for b_i in range(num_base_head):
                            mcb = yb_m == b_i
                            if int(mcb.sum().item()) >= 16:
                                mu_b = F.normalize(fb_d[mcb].mean(dim=0), dim=-1)
                                clean_protos[b_i] = F.normalize(0.95 * clean_protos[b_i] + 0.05 * mu_b, dim=-1)
                del lg_b, feat_b, loss_rep

        if args.method == "pop_3d" and args.joint_head:
            w_all = F.normalize(model.head.weight, dim=-1)
            w_b, w_n = w_all[:num_base_head].detach(), w_all[num_base_head:]
            eye_n = torch.eye(num_novel, device=device, dtype=w_n.dtype)
            loss_pop = 0.5 * ((w_n @ w_b.T).pow(2).mean() + ((w_n @ w_n.T - eye_n).pow(2).sum() / float(max(num_novel, 1))))
            loss_pop.backward()
            tot_loss_val += float(loss_pop.item())

        if not grad_checked:
            enc_gn = sum(float(p.grad.abs().sum().item()) for p in enc_params if p.grad is not None)
            dec_gn = sum(float(p.grad.abs().sum().item()) for p in dec_params if p.grad is not None)
            assert enc_gn > 0 and dec_gn > 0, f"DEAD BACKBONE GRADIENT! enc={enc_gn}, dec={dec_gn}"
            print(f"[GRAD_OK] Step 1 verified full-backbone gradients: enc_sum={enc_gn:.2f}, dec_sum={dec_gn:.2f}", flush=True)
            grad_checked = True

        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        if clean_head is not None:
            torch.nn.utils.clip_grad_norm_(clean_head.parameters(), 2.0)
        opt.step()
        sched.step()

        if online_mem_bank is not None and online_mem_bank.ready_to_evolve():
            pseudo_npz, r_diag = online_mem_bank.evolve(model, device, step_tag=step)
            reg_refresh_logs.append(r_diag)
            if args.cb_u_sample:
                cls_u_pools = _build_cls_u_pools(pseudo_npz, u_scenes, num_novel)

        if step in reg_refresh_steps and reg_refresh_bank is not None:
            pseudo_npz, r_diag = _run_rr(
                model, reg_refresh_bank, device, step_tag=step,
            )
            reg_refresh_logs.append(r_diag)
            if args.cb_u_sample:
                cls_u_pools = _build_cls_u_pools(pseudo_npz, u_scenes, num_novel)

        if step in dual_csr_steps and dual_bank is not None:
            use_ad_oasb = (args.dual_adapt_oasb_from_step > 0 and step >= args.dual_adapt_oasb_from_step)
            b_sub = [all_base_scans[i] for i in np.linspace(0, len(all_base_scans) - 1, min(60, len(all_base_scans))).astype(int)] if (use_ad_oasb and all_base_scans) else None
            pseudo_npz, d_diag = run_dual_state_refresh(
                model, dual_bank, device,
                dual_csr_mode=args.dual_csr_mode,
                export_csr_mode=args.export_csr_mode,
                no_edges=args.dual_no_edges,
                no_whiten=args.dual_no_whiten,
                no_bridge=args.dual_no_bridge,
                fg_damp=(not args.dual_no_fg_damp),
                dual_consensus=(args.dual_consensus_from_step > 0 and step >= args.dual_consensus_from_step),
                dual_consensus_mode=args.dual_consensus_mode,
                adapt_oasb_blend=use_ad_oasb,
                base_scans_refresh=b_sub,
                base_id_lut=base_id_lut,
                sp_obj=sp_obj,
                novel_ids=novel_ids,
                seed=seed + step,
                step_tag=step,
            )
            dual_csr_logs.append(d_diag)

        # Update EMA teacher
        if teacher is not None:
            with torch.no_grad():
                if step <= args.burnin_steps:
                    teacher.load_state_dict(model.state_dict())
                else:
                    m = args.ema_decay
                    for tp, sp in zip(teacher.parameters(), model.parameters()):
                        tp.mul_(m).add_(sp, alpha=1.0 - m)
                    for tb, sb in zip(teacher.buffers(), model.buffers()):
                        tb.copy_(sb)

        if step % 50 == 0 or step == args.steps:
            extra = ""
            if diag_fg_pass:
                extra = f" | bg_p={100*np.mean(diag_bg_pass[-100:]):.1f}% fg_p={100*np.mean(diag_fg_pass[-100:]):.1f}% act_nv={np.mean(diag_act_nv[-100:]):.1f}"
            elif diag_cv_w:
                rec_s = f" rec={100*np.mean(diag_cv_rec[-100:]):.2f}%" if diag_cv_rec else ""
                extra = f" | cv_w={np.mean(diag_cv_w[-100:]):.3f}{rec_s}"
            elif diag_ob_fg:
                qb_a = sum(t.shape[0] for t in sym_oasb_q.q_base_z) / max(sym_oasb_q.num_base, 1)
                qu_a = sum(t.shape[0] for t in sym_oasb_q.q_u_z) / max(sym_oasb_q.num_novel, 1)
                extra = f" | fg={100*np.mean(diag_ob_fg[-100:]):.1f}% +N={np.mean(diag_ob_fn[-100:]):.1f} +B={np.mean(diag_ob_fb[-100:]):.1f} qB={qb_a:.0f} qU={qu_a:.0f}"
            print(f"  [step {step:4d}/{args.steps}] loss={tot_loss_val:.3f} lr_enc={opt.param_groups[0]['lr']:.2e}{extra} ({time.time()-t0:.0f}s)", flush=True)
            metrics_logger.log(dict(step=step, elapsed_sec=round(time.time() - t0, 1), lr=opt.param_groups[0]["lr"], loss=round(tot_loss_val, 4)))

        if args.eval_every > 0 and step % args.eval_every == 0 and step < args.steps:
            if args.joint_head:
                res_mid, gen_mid = evaluate_generalized_full_res(model, val_cache, base_names, novel_names, device)
                eval_history.append(dict(step=step, **res_mid, gen=gen_mid))
                metrics_logger.log(dict(
                    step=step, val_miou=round(res_mid["mIoU"], 2), val_miou_b=round(gen_mid["mIoU_B"], 2),
                    val_miou_n=round(gen_mid["mIoU_N"], 2), val_miou_a=round(gen_mid["mIoU_A"], 2), val_hm=round(gen_mid["HM"], 2),
                ))
                print(
                    f"  [MID-EVAL step {step}] mIoU-B={gen_mid['mIoU_B']:.2f}% mIoU-N={gen_mid['mIoU_N']:.2f}% mIoU-A={gen_mid['mIoU_A']:.2f}% HM={gen_mid['HM']:.2f}% "
                    f"| marg={res_mid['mIoU']:.2f}% (P={res_mid['prec']:.1f}% R={res_mid['rec']:.1f}%)",
                    flush=True,
                )
            else:
                res_mid = evaluate_full_res(model, val_cache, novel_names, device)
                eval_history.append(dict(step=step, **res_mid))
                print(f"  [MID-EVAL step {step}] mIoU={res_mid['mIoU']:.2f}% Prec={res_mid['prec']:.2f}% Rec={res_mid['rec']:.2f}% FP/TP={res_mid['fp_div_tp']:.2f}", flush=True)

    gen_final = gen_student = None
    if args.joint_head:
        res_final, gen_final = evaluate_generalized_full_res(teacher if teacher is not None else model, val_cache, base_names, novel_names, device)
        if teacher is not None:
            res_student, gen_student = evaluate_generalized_full_res(model, val_cache, base_names, novel_names, device)
        else:
            res_student = None
        metrics_logger.log(dict(
            step=args.steps, val_miou=round(res_final["mIoU"], 2), val_miou_b=round(gen_final["mIoU_B"], 2),
            val_miou_n=round(gen_final["mIoU_N"], 2), val_miou_a=round(gen_final["mIoU_A"], 2), val_hm=round(gen_final["HM"], 2),
        ))
    else:
        res_final = evaluate_full_res(teacher if teacher is not None else model, val_cache, novel_names, device)
        res_student = evaluate_full_res(model, val_cache, novel_names, device) if teacher is not None else None
    diag = {}
    if diag_fg_pass:
        diag = dict(
            bg_pass=round(100.0 * float(np.mean(diag_bg_pass)), 2),
            fg_pass=round(100.0 * float(np.mean(diag_fg_pass)), 2),
            act_nv=round(float(np.mean(diag_act_nv)), 2),
        )
    st_msg = f" (student={res_student['mIoU']:.2f}%)" if res_student is not None else ""
    if gen_final is not None:
        print(
            f"[FINAL] method={args.method} split={args.split_id} | GEN B={gen_final['mIoU_B']:.2f}% N={gen_final['mIoU_N']:.2f}% A={gen_final['mIoU_A']:.2f}% HM={gen_final['HM']:.2f}% "
            f"| mIoU={res_final['mIoU']:.2f}%{st_msg} Prec={res_final['prec']:.2f}% Rec={res_final['rec']:.2f}% ({time.time()-t0:.1f}s)",
            flush=True,
        )
    else:
        print(
            f"[FINAL] method={args.method} split={args.split_id} | mIoU={res_final['mIoU']:.2f}%{st_msg} "
            f"Prec={res_final['prec']:.2f}% Rec={res_final['rec']:.2f}% FP/TP={res_final['fp_div_tp']:.2f} "
            f"({time.time()-t0:.1f}s)",
            flush=True,
        )
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    payload = dict(args=vars(args), result=res_final, student_result=res_student, eval_history=eval_history, diag=diag)
    if dual_csr_logs:
        payload["dual_csr_logs"] = dual_csr_logs
    if reg_refresh_logs:
        payload["region_refresh_logs"] = reg_refresh_logs
    if gen_final is not None:
        payload["gen_result"] = gen_final
        payload["student_gen_result"] = gen_student
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    if args.save_ckpt:
        os.makedirs(os.path.dirname(args.save_ckpt), exist_ok=True)
        save_m = teacher if teacher is not None else model
        torch.save(
            dict(
                backbone=save_m.backbone.state_dict(),
                head=save_m.head.state_dict(),
                layer=args.layer,
                num_novel=num_novel,
            ),
            args.save_ckpt,
        )
        print(f"[SAVED_CKPT] {args.save_ckpt}", flush=True)
    print(f"[SAVED] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
