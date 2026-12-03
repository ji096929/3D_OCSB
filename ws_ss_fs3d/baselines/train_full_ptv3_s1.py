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
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_BASE = os.environ.get("WS_BASE_DIR", "/data01/jh")
sys.path.insert(0, os.path.join(_BASE, "code/3D_OCSB_v2"))
sys.path.insert(0, os.path.join(_BASE, "code/GFS-VL"))
sys.path.insert(0, os.path.join(_BASE, "code/GFS-VL/pointcept/models/PLA"))

from pointcept.datasets.transform import GridSample, CenterShift, NormalizeColor
from pointcept.models.losses.lovasz import LovaszLoss
from ws_ss_fs3d.core.ptv3_extractor import build_ptv3_model
from ws_ss_fs3d.core.eval import FullResCumulEvaluator, map_raw_to_novel_labels
from ws_ss_fs3d.core.aug3d import base_voxelize_and_crop, apply_weak_3d_aug, apply_strong_3d_aug
from ws_ss_fs3d.bridging.run_bridging_eval import BalancedCosineHead, load_raw_labels


class PTv3TrainHooks:
    """Differentiable hooks capturing dec0 (64d) and/or upsampled dec2 (128d) WITH gradients intact."""

    def __init__(self, backbone, layer: str = "dec0"):
        self.layer = layer
        self.buf = {}
        self.handles = []
        if layer in ("dec2", "dec0_dec2"):
            self.handles.append(backbone.dec.dec2.register_forward_hook(self._hook("dec2")))
            self.handles.append(backbone.dec.dec1.register_forward_hook(self._hook("dec1")))
        if layer in ("dec0", "dec0_dec2"):
            self.handles.append(backbone.dec.dec0.register_forward_hook(self._hook("dec0")))

    def _hook(self, name):
        def fn(module, inp, out):
            # DO NOT detach out.feat! Keep full autograd graph to enc + dec!
            self.buf[name + "_feat"] = out.feat
            if "pooling_inverse" in out.keys():
                self.buf[name + "_inv"] = out["pooling_inverse"].detach()
        return fn

    def get_dec0(self):
        dec0 = self.buf["dec0_feat"]
        self.buf.clear()
        return dec0

    def get_dec2(self):
        dec2 = self.buf["dec2_feat"]
        dec2_up1 = dec2[self.buf["dec2_inv"]]
        dec2_up0 = dec2_up1[self.buf["dec1_inv"]]
        self.buf.clear()
        return dec2_up0

    def get_dec0_dec2(self):
        dec0 = self.buf["dec0_feat"]
        dec2 = self.buf["dec2_feat"]
        dec2_up1 = dec2[self.buf["dec2_inv"]]
        dec2_up0 = dec2_up1[self.buf["dec1_inv"]]
        self.buf.clear()
        return dec0, dec2_up0

    def close(self):
        for h in self.handles:
            h.remove()


class FullBackbonePTv3(nn.Module):
    LAYER_DIMS = {"dec0": 64, "dec2": 128, "dec0_dec2": 192}

    def __init__(self, backbone: nn.Module, num_novel: int, layer: str = "dec0"):
        super().__init__()
        assert layer in self.LAYER_DIMS, f"Unsupported layer: {layer}"
        self.layer = layer
        self.feat_dim = self.LAYER_DIMS[layer]
        self.backbone = backbone
        self.hooks = PTv3TrainHooks(backbone, layer=layer)
        self.head = BalancedCosineHead(self.feat_dim, num_novel + 1, scale=12.0)

    def extract_feat(self, batch: dict) -> torch.Tensor:
        _ = self.backbone(batch)
        if self.layer == "dec0":
            return F.normalize(self.hooks.get_dec0(), dim=-1)
        elif self.layer == "dec2":
            return F.normalize(self.hooks.get_dec2(), dim=-1)
        else:
            dec0, dec2 = self.hooks.get_dec0_dec2()
            f0 = F.normalize(dec0, dim=-1)
            f2 = F.normalize(dec2, dim=-1)
            return F.normalize(torch.cat([f0, f2], dim=-1), dim=-1)

    def forward(self, batch: dict) -> torch.Tensor:
        return self.head(self.extract_feat(batch))


def load_raw_scene(split_dir: str, scene_id: str):
    base = os.path.join(_BASE, "data/scannet200_gfs", split_dir, scene_id)
    coord = np.load(os.path.join(base, "coord.npy")).astype(np.float32)
    color = np.load(os.path.join(base, "color.npy")).astype(np.float32)
    normal = np.load(os.path.join(base, "normal.npy")).astype(np.float32)
    seg, inst = load_raw_labels("scannet20", split_dir, scene_id)
    return coord, color, normal, seg, inst


def to_batch(aug_dict: dict, device: torch.device) -> dict:
    c = torch.from_numpy(aug_dict["coord"]).to(device)
    return dict(
        coord=c,
        grid_coord=torch.from_numpy(aug_dict["grid_coord"]).to(device),
        feat=torch.from_numpy(aug_dict["feat"]).to(device),
        offset=torch.tensor([c.shape[0]], dtype=torch.long, device=device),
    )


def weighted_pointwise_ce(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Standard point-wise confidence-weighted CE for unlabeled pseudo-labels (prevents magnifying rare-class FPs)."""
    valid = (target >= 0) & (weight > 0)
    if not valid.any():
        return logits.sum() * 0.0
    ce_all = F.cross_entropy(logits[valid], target[valid], reduction="none")
    wt = weight[valid]
    return (ce_all * wt).sum() / wt.sum().clamp_min(1e-6)


def weighted_balanced_ce(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor, num_novel: int) -> torch.Tensor:
    valid = (target >= 0) & (weight > 0)
    if not valid.any():
        return logits.sum() * 0.0
    lg = logits[valid]
    tg = target[valid]
    wt = weight[valid]
    ce_all = F.cross_entropy(lg, tg, reduction="none")

    losses = []
    m_bg = tg == 0
    if m_bg.any():
        losses.append((ce_all[m_bg] * wt[m_bg]).sum() / wt[m_bg].sum().clamp_min(1e-6))
    nv_losses = []
    for c in range(1, num_novel + 1):
        mc = tg == c
        if mc.any():
            nv_losses.append((ce_all[mc] * wt[mc]).sum() / wt[mc].sum().clamp_min(1e-6))
    if nv_losses:
        losses.append(2.0 * torch.stack(nv_losses).mean())
    return sum(losses) / max(len(losses), 1)


def prepare_support_scenes(split_obj: dict, novel_ids: list):
    by_scene = {}
    for it in split_obj["support"]:
        by_scene.setdefault(it["scene_id"], []).append(it)
    out = []
    for sc, items in by_scene.items():
        coord, color, normal, raw_seg, raw_inst = load_raw_scene("train", sc)
        full_gt = map_raw_to_novel_labels(raw_seg, novel_ids)
        sup_lbl = np.full(raw_seg.shape[0], -1, dtype=np.int32)
        sup_lbl[full_gt == 0] = 0
        for it in items:
            cid, iid, n_idx = it["orig_class_id"], it["instance_id"], it["novel_idx"]
            m = ((raw_seg == cid) & (raw_inst == iid)) if iid >= 0 else (raw_seg == cid)
            sup_lbl[m] = n_idx
        out.append(dict(scene_id=sc, coord=coord, color=color, normal=normal, lbl=sup_lbl))
    return out


def preload_val_scenes(val_scenes: list, novel_ids: list):
    """Pre-voxelizes 312 official val scans once into CPU RAM (~1.2 GB) for ~15s exact full-res eval."""
    cs1 = CenterShift(apply_z=True)
    gs = GridSample(grid_size=0.02, hash_type="fnv", mode="train", keys=("coord", "color", "normal"), return_grid_coord=True, return_inverse=True)
    cs2 = CenterShift(apply_z=False)
    nc = NormalizeColor()
    out = []
    for sc in val_scenes:
        coord, color, normal, raw_seg, _ = load_raw_scene("val", sc)
        d = cs1(dict(coord=coord.copy(), color=color.copy(), normal=normal.copy()))
        d = gs(d)
        inv = d["inverse"].astype(np.int32)
        d = nc(cs2(d))
        feat = np.concatenate([d["color"], d["normal"]], axis=1).astype(np.float32)
        full_gt = map_raw_to_novel_labels(raw_seg, novel_ids).astype(np.int8)
        out.append((d["coord"].astype(np.float32), d["grid_coord"].astype(np.int32), feat, inv, full_gt))
    return out


@torch.no_grad()
def evaluate_full_res(model: FullBackbonePTv3, val_cache: list, novel_names: list, device: torch.device):
    model.eval()
    ev = FullResCumulEvaluator(novel_names)
    for coord, grid_coord, feat, inv, full_gt in val_cache:
        batch = dict(
            coord=torch.from_numpy(coord).to(device),
            grid_coord=torch.from_numpy(grid_coord).to(device),
            feat=torch.from_numpy(feat).to(device),
            offset=torch.tensor([coord.shape[0]], dtype=torch.long, device=device),
        )
        v_pred = model(batch).argmax(dim=-1).cpu().numpy().astype(np.int32)
        ev.update(v_pred[inv], full_gt)
    return ev.summary()


def voxelize_crop_with_weights(
    coord: np.ndarray,
    color: np.ndarray,
    normal: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray = None,
    grid_size: float = 0.02,
    point_max: int = 65536,
    rng: np.random.Generator = None,
    center_on_fg: bool = False,
):
    """Exact same canonical voxelization + SphereCrop as aug3d, also tracking per-point weights."""
    if rng is None:
        rng = np.random.default_rng()
    coord = coord.astype(np.float32)
    coord = coord - coord.mean(axis=0, keepdims=True)
    vc = np.floor((coord - coord.min(axis=0)) / grid_size).astype(np.int64)
    dims = vc.max(axis=0) + 2
    keys = vc[:, 0] * (dims[1] * dims[2]) + vc[:, 1] * dims[2] + vc[:, 2]
    _, uniq_idx = np.unique(keys, return_index=True)

    c_v = coord[uniq_idx]
    col_v = color[uniq_idx].astype(np.float32)
    nor_v = normal[uniq_idx].astype(np.float32)
    lbl_v = labels[uniq_idx].copy()
    w_v = weights[uniq_idx].copy() if weights is not None else np.ones(c_v.shape[0], dtype=np.float32)

    if c_v.shape[0] > point_max:
        if center_on_fg and (lbl_v > 0).any():
            fg_idx = np.nonzero(lbl_v > 0)[0]
            anchor = c_v[fg_idx[int(rng.integers(0, fg_idx.size))]]
        else:
            anchor = c_v[int(rng.integers(0, c_v.shape[0]))]
        dist2 = ((c_v - anchor) ** 2).sum(axis=1)
        keep = np.argpartition(dist2, point_max)[:point_max]
        c_v, col_v, nor_v, lbl_v, w_v = c_v[keep], col_v[keep], nor_v[keep], lbl_v[keep], w_v[keep]
    return c_v, col_v, nor_v, lbl_v, w_v


@torch.no_grad()
def init_head_from_support(model: FullBackbonePTv3, sup_scenes: list, num_novel: int, device: torch.device, rng):
    model.eval()
    sums = torch.zeros((num_novel + 1, model.feat_dim), device=device)
    cnts = torch.zeros(num_novel + 1, device=device)
    for sc in sup_scenes:
        c_v, col_v, nor_v, lbl_v = base_voxelize_and_crop(
            sc["coord"], sc["color"], sc["normal"], sc["lbl"],
            point_max=65536, rng=rng, center_on_fg=True,
        )
        aug = apply_weak_3d_aug(c_v, col_v, nor_v, rng=rng)
        f = model.extract_feat(to_batch(aug, device))
        y = torch.from_numpy(lbl_v).long().to(device)
        for c in range(num_novel + 1):
            m = y == c
            if m.any():
                sums[c] += f[m].sum(dim=0)
                cnts[c] += m.sum()
    for c in range(num_novel + 1):
        if cnts[c] > 0:
            p = sums[c] / cnts[c]
            model.head.weight[c] = F.normalize(p, dim=-1)
    model.head.bias[0] = 0.5


def load_u_scene_with_labels(method: str, sc: str, novel_ids: list, cache_dir: str, pseudo_npz):
    coord, color, normal, raw_seg, _ = load_raw_scene("train", sc)
    if method == "oracle":
        lbl = map_raw_to_novel_labels(raw_seg, novel_ids).astype(np.int32)
        w = np.ones(lbl.shape[0], dtype=np.float32)
        return coord, color, normal, lbl, w
    elif method in ("fixmatch_3d", "freematch_3d"):
        lbl = np.full(coord.shape[0], -1, dtype=np.int32)
        w = np.zeros(coord.shape[0], dtype=np.float32)
        return coord, color, normal, lbl, w
    else:
        # Offline pseudo-label bank mapped losslessly to 100% full-res points via inverse_idx
        inv = np.load(os.path.join(cache_dir, "train", f"{sc}.npz"))["inverse_idx"]
        vp = pseudo_npz[f"{sc}__p"].astype(np.int32)
        vw = pseudo_npz[f"{sc}__w"].astype(np.float32) / 255.0
        return coord, color, normal, vp[inv], vw[inv]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-json", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--method", required=True, choices=[
        "s_only", "fixmatch_3d", "freematch_3d",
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
    ap.add_argument("--u-loss-mode", default="pointwise", choices=["pointwise", "balanced"])
    ap.add_argument("--lovasz-w", type=float, default=0.5)
    ap.add_argument("--pseudo-lovasz-w", type=float, default=0.0)
    ap.add_argument("--tau", type=float, default=0.85)
    ap.add_argument("--burnin-steps", type=int, default=200)
    ap.add_argument("--rampup-steps", type=int, default=200)
    ap.add_argument("--ema-decay", type=float, default=0.99)
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--save-ckpt", default="")
    args = ap.parse_args()

    t0 = time.time()
    cfg = json.load(open(args.split_json, "r", encoding="utf-8"))
    novel_ids = cfg["novel_ids"]
    novel_names = cfg["novel_names"]
    val_scenes = cfg["query_val_scenes"]
    num_novel = len(novel_ids)
    sp_obj = cfg["splits"][args.split_id]
    u_scenes = sp_obj["unlabeled_all_scans"]
    device = torch.device("cuda:0")

    seed = 1000 + args.split_id
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # Load offline pseudo-label archive into memory (~80 MB) if applicable
    pseudo_npz = None
    if args.method in ("point_conf", "attmpti_3d", "gfsvl_3d", "scope_adapted", "dual_bridge", "spat_bridge", "ocsb_v1"):
        assert args.pseudo_npz and os.path.isfile(args.pseudo_npz), f"Missing --pseudo-npz {args.pseudo_npz}"
        pseudo_npz = np.load(args.pseudo_npz)

    sup_scenes = prepare_support_scenes(sp_obj, novel_ids)
    val_cache = preload_val_scenes(val_scenes, novel_ids)
    print(
        f"[START] method={args.method} layer={args.layer} u_loss={args.u_loss_mode} split={args.split_id} "
        f"S_scenes={len(sup_scenes)} U_scans={len(u_scenes)} steps={args.steps}x{args.grad_accum} preload={time.time()-t0:.1f}s",
        flush=True,
    )

    seg_model = build_ptv3_model(args.ckpt, num_classes=10, device=device)
    model = FullBackbonePTv3(seg_model.backbone, num_novel, layer=args.layer).to(device)
    init_head_from_support(model, sup_scenes, num_novel, device, rng)

    # Independent EMA Teacher for online SSL (clean separate hooks, zero aliasing)
    teacher = None
    is_online_ssl = args.method in ("fixmatch_3d", "freematch_3d")
    if is_online_ssl:
        t_seg = build_ptv3_model(args.ckpt, num_classes=10, device=device)
        teacher = FullBackbonePTv3(t_seg.backbone, num_novel, layer=args.layer).to(device)
        teacher.load_state_dict(model.state_dict())
        for p in teacher.parameters():
            p.requires_grad = False
        teacher.eval()

    # Full-backbone unfreezing with differential LRs
    enc_params, dec_params, head_params = [], [], list(model.head.parameters())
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

    # FreeMatch EMA state
    ema_p_glob = 0.5
    ema_p_cls = np.full(num_novel + 1, 1.0 / (num_novel + 1), dtype=np.float32)
    diag_bg_pass, diag_fg_pass, diag_act_nv = [], [], []
    eval_history = []

    u_order = rng.permutation(len(u_scenes))
    u_ptr = 0
    grad_checked = False
    base_u_scale = 1.0 if args.method == "oracle" else args.u_weight

    for step in range(1, args.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        tot_loss_val = 0.0

        # Effective u_scale: online SSL uses supervised burn-in + linear ramp-up; offline uses gentle 100-step ramp
        if args.method == "s_only":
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
            ramp = min(1.0, float(step) / 100.0)
            eff_u_scale = base_u_scale * ramp

        for _ in range(args.grad_accum):
            # 1. Support S supervised forward
            sc_s = sup_scenes[int(rng.integers(0, len(sup_scenes)))]
            cs_v, cols_v, nors_v, lbls_v = base_voxelize_and_crop(
                sc_s["coord"], sc_s["color"], sc_s["normal"], sc_s["lbl"],
                point_max=65536, rng=rng, center_on_fg=True,
            )
            aug_s = apply_strong_3d_aug(cs_v, cols_v, nors_v, rng=rng)
            y_s = torch.from_numpy(lbls_v[aug_s["keep_idx"]]).long().to(device)
            w_s = torch.ones_like(y_s, dtype=torch.float32)
            lg_s = model(to_batch(aug_s, device))
            loss_s = weighted_balanced_ce(lg_s, y_s, w_s, num_novel)
            if args.lovasz_w > 0 and (y_s > 0).any():
                loss_s = loss_s + args.lovasz_w * lovasz_fn(lg_s, y_s)
            (loss_s / float(args.grad_accum)).backward()
            tot_loss_val += float(loss_s.item()) / float(args.grad_accum)
            del lg_s, loss_s

            if eff_u_scale > 0.0:
                if u_ptr >= len(u_order):
                    u_order = rng.permutation(len(u_scenes))
                    u_ptr = 0
                sc_u_id = u_scenes[int(u_order[u_ptr])]
                u_ptr += 1

                c_u, col_u, nrm_u, lbl_u, wt_u = load_u_scene_with_labels(args.method, sc_u_id, novel_ids, args.cache_dir, pseudo_npz)
                cu_v, colu_v, noru_v, lblu_v, wu_v = voxelize_crop_with_weights(
                    c_u, col_u, nrm_u, lbl_u, wt_u, point_max=65536, rng=rng, center_on_fg=False,
                )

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
                else:
                    # Offline pseudo-label OR Oracle GT
                    aug_st = apply_strong_3d_aug(cu_v, colu_v, noru_v, rng=rng)
                    kidx = aug_st["keep_idx"]
                    y_u = torch.from_numpy(lblu_v[kidx]).long().to(device)
                    w_u = torch.from_numpy(wu_v[kidx]).float().to(device)
                    if ((y_u >= 0) & (w_u > 0)).any():
                        lg_u = model(to_batch(aug_st, device))
                        if args.method == "oracle" or args.u_loss_mode == "balanced":
                            loss_u = weighted_balanced_ce(lg_u, y_u, w_u, num_novel)
                        else:
                            loss_u = weighted_pointwise_ce(lg_u, y_u, w_u)
                        lw = args.lovasz_w if args.method == "oracle" else args.pseudo_lovasz_w
                        if lw > 0 and ((y_u > 0) & (w_u > 0)).any():
                            loss_u = loss_u + lw * lovasz_fn(lg_u, y_u)

                if loss_u is not None:
                    ((eff_u_scale * loss_u) / float(args.grad_accum)).backward()
                    tot_loss_val += float(eff_u_scale * loss_u.item()) / float(args.grad_accum)
                    del lg_u, loss_u

        if not grad_checked:
            enc_gn = sum(float(p.grad.abs().sum().item()) for p in enc_params if p.grad is not None)
            dec_gn = sum(float(p.grad.abs().sum().item()) for p in dec_params if p.grad is not None)
            assert enc_gn > 0 and dec_gn > 0, f"DEAD BACKBONE GRADIENT! enc={enc_gn}, dec={dec_gn}"
            print(f"[GRAD_OK] Step 1 verified full-backbone gradients: enc_sum={enc_gn:.2f}, dec_sum={dec_gn:.2f}", flush=True)
            grad_checked = True

        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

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

        if step % 100 == 0:
            extra = ""
            if diag_fg_pass:
                extra = f" | bg_p={100*np.mean(diag_bg_pass[-100:]):.1f}% fg_p={100*np.mean(diag_fg_pass[-100:]):.1f}% act_nv={np.mean(diag_act_nv[-100:]):.1f}"
            print(f"  [step {step:4d}/{args.steps}] loss={tot_loss_val:.3f} lr_enc={opt.param_groups[0]['lr']:.2e}{extra} ({time.time()-t0:.0f}s)", flush=True)

        if args.eval_every > 0 and step % args.eval_every == 0 and step < args.steps:
            res_mid = evaluate_full_res(model, val_cache, novel_names, device)
            eval_history.append(dict(step=step, **res_mid))
            print(f"  [MID-EVAL step {step}] mIoU={res_mid['mIoU']:.2f}% Prec={res_mid['prec']:.2f}% Rec={res_mid['rec']:.2f}% FP/TP={res_mid['fp_div_tp']:.2f}", flush=True)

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
    print(
        f"[FINAL] method={args.method} split={args.split_id} | mIoU={res_final['mIoU']:.2f}%{st_msg} "
        f"Prec={res_final['prec']:.2f}% Rec={res_final['rec']:.2f}% FP/TP={res_final['fp_div_tp']:.2f} "
        f"({time.time()-t0:.1f}s)",
        flush=True,
    )
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), result=res_final, student_result=res_student, eval_history=eval_history, diag=diag), f, indent=2)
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
