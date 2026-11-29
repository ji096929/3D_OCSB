"""Stage 3B: Unified End-to-End 3D Semi-Supervised PTv3 Trainer (True 3D Weak/Strong Augmentations).

Supports 4 same-backbone methods with exact weak->strong point-index alignment:
    - s_only_e2e   (Support S only -> lower-bound anchor)
    - fixmatch_3d  (NeurIPS'20: weak 3D aug pseudo-labels >= tau -> strong 3D aug consistency)
    - freematch_3d (ICLR'23: self-adaptive global + per-class EMA thresholding on 3D weak/strong)
    - oracle_e2e   (Support S + ground-truth U -> learnable upper bound)

Evaluates on 100% official full-resolution val set via FullResCumulEvaluator.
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

sys.path.insert(0, "/data01/jh/code/3D_OCSB_v2")
sys.path.insert(0, "/data01/jh/code/GFS-VL")
sys.path.insert(0, "/data01/jh/code/GFS-VL/pointcept/models/PLA")

from pointcept.datasets.transform import GridSample, CenterShift, NormalizeColor
from ws_ss_fs3d.core.ptv3_extractor import build_ptv3_model, PTv3FeatureHooks
from ws_ss_fs3d.core.eval import FullResCumulEvaluator, map_raw_to_novel_labels, aggregate_splits
from ws_ss_fs3d.core.aug3d import base_voxelize_and_crop, apply_weak_3d_aug, apply_strong_3d_aug
from ws_ss_fs3d.bridging.run_bridging_eval import BalancedCosineHead, load_raw_labels


def load_raw_scene(dataset: str, split_dir: str, scene_id: str):
    base = f"/data01/jh/data/scannet200_gfs/{split_dir}/{scene_id}" if dataset == "scannet20" else f"/data01/jh/data/ScanNetpp/{split_dir}/{scene_id}"
    coord = np.load(os.path.join(base, "coord.npy")).astype(np.float32)
    color = np.load(os.path.join(base, "color.npy")).astype(np.float32)
    normal = np.load(os.path.join(base, "normal.npy")).astype(np.float32)
    seg, inst = load_raw_labels(dataset, split_dir, scene_id)
    return coord, color, normal, seg, inst


class PTv3WithMultiLayerHead(nn.Module):
    """Wraps PTv3 backbone + hooks (dec0/dec2/dec0_dec2) + BalancedCosineHead (fp32 safe on Ada & A6000)."""

    def __init__(self, backbone: nn.Module, layer: str, num_novel: int):
        super().__init__()
        self.backbone = backbone
        self.layer = layer
        self.hooks = PTv3FeatureHooks(backbone)
        dim = 64 if layer == "dec0" else (128 if layer == "dec2" else 192)
        self.head = BalancedCosineHead(dim, num_novel + 1, scale=12.0)

    def extract_feat(self, batch: dict) -> torch.Tensor:
        _ = self.backbone(batch)
        dec0, dec2 = self.hooks.get_dec0_dec2()
        if self.layer == "dec0":
            return F.normalize(dec0, dim=-1)
        elif self.layer == "dec2":
            return F.normalize(dec2, dim=-1)
        else:
            return F.normalize(torch.cat([F.normalize(dec0, dim=-1), F.normalize(dec2, dim=-1)], dim=-1), dim=-1)

    def forward(self, batch: dict) -> torch.Tensor:
        feat = self.extract_feat(batch)
        return self.head(feat)


def to_batch(aug_dict: dict, device: torch.device) -> dict:
    c = torch.from_numpy(aug_dict["coord"]).to(device)
    return dict(
        coord=c,
        grid_coord=torch.from_numpy(aug_dict["grid_coord"]).to(device),
        feat=torch.from_numpy(aug_dict["feat"]).to(device),
        offset=torch.tensor([c.shape[0]], dtype=torch.long, device=device),
    )


def balanced_ce_loss(logits: torch.Tensor, target: torch.Tensor, num_novel: int) -> torch.Tensor:
    """Class-balanced CE so 1-shot foreground instances aren't drowned by 95% room background."""
    valid = target >= 0
    if not valid.any():
        return logits.sum() * 0.0
    lg = logits[valid]
    tg = target[valid]
    losses = []
    # Background loss (weight 1.0)
    m_bg = tg == 0
    if m_bg.any():
        losses.append(F.cross_entropy(lg[m_bg], tg[m_bg]))
    # Mean over present novel classes (weight 2.0 total so novel gets strong gradient)
    nv_losses = []
    for c in range(1, num_novel + 1):
        mc = tg == c
        if mc.any():
            nv_losses.append(F.cross_entropy(lg[mc], tg[mc]))
    if nv_losses:
        losses.append(2.0 * torch.stack(nv_losses).mean())
    return sum(losses) / max(len(losses), 1)


@torch.no_grad()
def evaluate_full_res(model: PTv3WithMultiLayerHead, dataset: str, val_scenes: list, novel_ids: list, novel_names: list, device: torch.device):
    model.eval()
    ev = FullResCumulEvaluator(novel_names)
    cs1 = CenterShift(apply_z=True)
    gs = GridSample(grid_size=0.02, hash_type="fnv", mode="train", keys=("coord", "color", "normal"), return_grid_coord=True, return_inverse=True)
    cs2 = CenterShift(apply_z=False)
    nc = NormalizeColor()

    for sc in val_scenes:
        coord, color, normal, raw_seg, _ = load_raw_scene(dataset, "val", sc)
        d = dict(coord=coord.copy(), color=color.copy(), normal=normal.copy())
        d = cs1(d)
        d = gs(d)
        inv = d["inverse"].astype(np.int32)
        d = cs2(d)
        d = nc(d)
        feat = np.concatenate([d["color"], d["normal"]], axis=1).astype(np.float32)
        batch = dict(
            coord=torch.from_numpy(d["coord"]).to(device),
            grid_coord=torch.from_numpy(d["grid_coord"]).to(device),
            feat=torch.from_numpy(feat).to(device),
            offset=torch.tensor([d["coord"].shape[0]], dtype=torch.long, device=device),
        )
        logits = model(batch)
        v_pred = logits.argmax(dim=-1).cpu().numpy().astype(np.int32)
        full_pred = v_pred[inv]  # 100% exact full resolution
        full_gt = map_raw_to_novel_labels(raw_seg, novel_ids)
        ev.update(full_pred, full_gt)
    return ev.summary()


def prepare_support_scenes(dataset: str, split_obj: dict, novel_ids: list):
    by_scene = {}
    for it in split_obj["support"]:
        by_scene.setdefault(it["scene_id"], []).append(it)
    out = []
    for sc, items in by_scene.items():
        coord, color, normal, raw_seg, raw_inst = load_raw_scene(dataset, "train", sc)
        full_gt = map_raw_to_novel_labels(raw_seg, novel_ids)
        sup_lbl = np.full(raw_seg.shape[0], -1, dtype=np.int32)
        sup_lbl[full_gt == 0] = 0
        for it in items:
            cid, iid, n_idx = it["orig_class_id"], it["instance_id"], it["novel_idx"]
            m = ((raw_seg == cid) & (raw_inst == iid)) if iid >= 0 else (raw_seg == cid)
            sup_lbl[m] = n_idx
        out.append(dict(scene_id=sc, coord=coord, color=color, normal=normal, lbl=sup_lbl))
    return out


def prepare_u_scenes(dataset: str, u_scene_ids: list, novel_ids: list, need_gt: bool):
    out = []
    for sc in u_scene_ids:
        coord, color, normal, raw_seg, _ = load_raw_scene(dataset, "train", sc)
        gt = map_raw_to_novel_labels(raw_seg, novel_ids) if need_gt else None
        out.append(dict(scene_id=sc, coord=coord, color=color, normal=normal, gt=gt))
    return out


def run_one_split(args, cfg: dict, sp_id: int, device: torch.device):
    dataset = cfg["dataset"]
    novel_ids = cfg["novel_ids"]
    novel_names = cfg["novel_names"]
    val_scenes = cfg["query_val_scenes"]
    num_novel = len(novel_ids)
    sp_obj = cfg["splits"][sp_id]

    rng = np.random.default_rng(42 + sp_id)
    torch.manual_seed(42 + sp_id)

    base_model = build_ptv3_model(args.ckpt, args.stage1_classes, device)
    model = PTv3WithMultiLayerHead(base_model.backbone, args.layer, num_novel).to(device)

    # Freeze encoder, fine-tune decoder + BalancedCosineHead (stable on 1-shot whole scenes)
    for p in model.backbone.parameters():
        p.requires_grad = False
    for p in model.backbone.dec.parameters():
        p.requires_grad = True
    for p in model.head.parameters():
        p.requires_grad = True

    sup_scenes = prepare_support_scenes(dataset, sp_obj, novel_ids)
    u_scenes = []
    if args.method != "s_only_e2e":
        u_scenes = prepare_u_scenes(dataset, sp_obj["unlabeled_scenes_nested"][:args.M], novel_ids, need_gt=(args.method == "oracle_e2e"))

    # Initialize head weights from support prototypes (fast, stable start)
    model.eval()
    proto_sum = torch.zeros(num_novel + 1, model.head.weight.shape[1], device=device)
    proto_cnt = torch.zeros(num_novel + 1, device=device)
    with torch.no_grad():
        for sc in sup_scenes:
            cv, colv, norv, lblv = base_voxelize_and_crop(sc["coord"], sc["color"], sc["normal"], sc["lbl"], point_max=65536, rng=rng, center_on_fg=True)
            aug = apply_weak_3d_aug(cv, colv, norv, rng=rng)
            feat = model.extract_feat(to_batch(aug, device))
            lbl_t = torch.from_numpy(lblv).long().to(device)
            for c in range(num_novel + 1):
                mc = lbl_t == c
                if mc.any():
                    proto_sum[c] += feat[mc].sum(dim=0)
                    proto_cnt[c] += mc.sum()
        for c in range(num_novel + 1):
            if proto_cnt[c] > 0:
                model.head.weight[c] = F.normalize(proto_sum[c] / proto_cnt[c], dim=0)
        model.head.bias[0] = 0.5

    opt = torch.optim.AdamW(
        [
            {"params": list(model.backbone.dec.parameters()), "lr": args.lr_dec},
            {"params": list(model.head.parameters()), "lr": args.lr_head},
        ],
        weight_decay=1e-3,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    # FreeMatch-3D EMA state
    tau_g = torch.tensor(0.5, device=device)
    p_tilde = torch.full((num_novel + 1,), 1.0 / (num_novel + 1), device=device)
    ema_m = 0.99

    telemetry = dict(bg_pass_rates=[], fg_pass_rates=[], active_novel_cls=[])
    t0 = time.time()

    for step in range(1, args.steps + 1):
        model.train()
        # 1. Labeled support step
        sc = sup_scenes[int(rng.integers(0, len(sup_scenes)))]
        cv, colv, norv, lblv = base_voxelize_and_crop(sc["coord"], sc["color"], sc["normal"], sc["lbl"], point_max=65536, rng=rng, center_on_fg=True)
        aug_s = apply_weak_3d_aug(cv, colv, norv, rng=rng)
        logits_sup = model(to_batch(aug_s, device))
        loss_s = balanced_ce_loss(logits_sup, torch.from_numpy(lblv).long().to(device), num_novel)

        loss_u = logits_sup.sum() * 0.0
        if args.method == "oracle_e2e":
            u_sc = u_scenes[int(rng.integers(0, len(u_scenes)))]
            uv, ucol, unor, ugt = base_voxelize_and_crop(u_sc["coord"], u_sc["color"], u_sc["normal"], u_sc["gt"], point_max=65536, rng=rng, center_on_fg=True)
            aug_u = apply_strong_3d_aug(uv, ucol, unor, drop_ratio=0.15, rng=rng)
            logits_u = model(to_batch(aug_u, device))
            ugt_k = torch.from_numpy(ugt[aug_u["keep_idx"]]).long().to(device)
            loss_u = balanced_ce_loss(logits_u, ugt_k, num_novel)

        elif args.method in ("fixmatch_3d", "freematch_3d") and step > args.warmup_steps:
            u_sc = u_scenes[int(rng.integers(0, len(u_scenes)))]
            uv, ucol, unor, _ = base_voxelize_and_crop(u_sc["coord"], u_sc["color"], u_sc["normal"], None, point_max=65536, rng=rng)
            # Weak view (no grad) -> pseudo-labels
            aug_w = apply_weak_3d_aug(uv, ucol, unor, rng=rng)
            model.eval()
            with torch.no_grad():
                logits_w = model(to_batch(aug_w, device))
                probs_w = F.softmax(logits_w, dim=-1)
                conf_w, y_w = probs_w.max(dim=-1)
                if args.method == "fixmatch_3d":
                    mask_w = conf_w >= args.tau
                else:
                    # FreeMatch self-adaptive global + per-class threshold
                    tau_g = ema_m * tau_g + (1.0 - ema_m) * conf_w.mean()
                    p_tilde = ema_m * p_tilde + (1.0 - ema_m) * probs_w.mean(dim=0)
                    tau_c = tau_g * (p_tilde / p_tilde.max().clamp_min(1e-6))
                    mask_w = conf_w >= tau_c[y_w]

                # Telemetry
                is_bg_pred = y_w == 0
                bg_pr = float((mask_w & is_bg_pred).sum().item() / max(int(is_bg_pred.sum().item()), 1))
                fg_pr = float((mask_w & (~is_bg_pred)).sum().item() / max(int((~is_bg_pred).sum().item()), 1))
                act_c = int(torch.unique(y_w[mask_w & (~is_bg_pred)]).numel())
                telemetry["bg_pass_rates"].append(bg_pr)
                telemetry["fg_pass_rates"].append(fg_pr)
                telemetry["active_novel_cls"].append(act_c)

            # Strong view (with grad) aligned via exact keep_idx!
            model.train()
            aug_st = apply_strong_3d_aug(uv, ucol, unor, drop_ratio=0.15, rng=rng)
            keep_t = torch.from_numpy(aug_st["keep_idx"]).long().to(device)
            logits_st = model(to_batch(aug_st, device))
            y_aligned = y_w[keep_t]
            m_aligned = mask_w[keep_t]
            if m_aligned.any():
                ce_u = F.cross_entropy(logits_st[m_aligned], y_aligned[m_aligned], reduction="none")
                loss_u = ce_u.mean()

        loss = loss_s + args.lambda_u * loss_u
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % 100 == 0 or step == args.steps:
            msg = f"[{args.method} sp={sp_id} step {step}/{args.steps}] Ls={loss_s.item():.3f} Lu={loss_u.item():.3f}"
            if telemetry["bg_pass_rates"]:
                msg += f" | bg_pass={np.mean(telemetry['bg_pass_rates'][-50:])*100:.1f}% fg_pass={np.mean(telemetry['fg_pass_rates'][-50:])*100:.1f}% act_nv={np.mean(telemetry['active_novel_cls'][-50:]):.1f}/{num_novel}"
            print(msg + f" ({time.time()-t0:.0f}s)", flush=True)

    val_res = evaluate_full_res(model, dataset, val_scenes, novel_ids, novel_names, device)
    model.hooks.close()
    val_res["telemetry"] = dict(
        bg_pass_mean=round(float(np.mean(telemetry["bg_pass_rates"]) * 100.0), 2) if telemetry["bg_pass_rates"] else 0.0,
        fg_pass_mean=round(float(np.mean(telemetry["fg_pass_rates"]) * 100.0), 2) if telemetry["fg_pass_rates"] else 0.0,
        active_novel_mean=round(float(np.mean(telemetry["active_novel_cls"])), 2) if telemetry["active_novel_cls"] else 0.0,
    )
    print(f"==> [{args.method} sp={sp_id}] Val Full-Res mIoU={val_res['mIoU']:.2f}% Prec={val_res['prec']:.2f}% Rec={val_res['rec']:.2f}% FP/TP={val_res['fp_div_tp']:.2f}", flush=True)
    return val_res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["s_only_e2e", "fixmatch_3d", "freematch_3d", "oracle_e2e"])
    ap.add_argument("--split-json", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stage1-classes", type=int, default=10)
    ap.add_argument("--layer", default="dec0_dec2", choices=["dec0", "dec2", "dec0_dec2"])
    ap.add_argument("--M", type=int, default=20)
    ap.add_argument("--splits", type=int, nargs="+", default=[0])
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--warmup-steps", type=int, default=40)
    ap.add_argument("--tau", type=float, default=0.90)
    ap.add_argument("--lambda-u", type=float, default=0.5)
    ap.add_argument("--lr-dec", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=5e-3)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    cfg = json.load(open(args.split_json, "r", encoding="utf-8"))
    device = torch.device("cuda:0")
    results = [run_one_split(args, cfg, sp_id, device) for sp_id in args.splits]
    agg = aggregate_splits(results)
    print(f"\n=== E2E SUMMARY ({args.method}, {os.path.basename(args.split_json)}, splits={args.splits}) ===")
    print(f"  mIoU={agg['mIoU_mean']:.2f} +/- {agg['mIoU_std']:.2f} | per_split={agg['per_split_mIoU']}")

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), summary=agg, per_split=results), f, indent=2)
    print(f"[SAVED] {args.out_json}")


if __name__ == "__main__":
    main()
