"""Official GFS-VL ScanNet++ (12 Base / 18 Novel) Pure-3D Stage-2 Trainer & Exact Evaluator.

100% aligned with GFS-VL (CVPR'25) official protocol (ZERO 2D/VLM, ZERO ELR/EMA/Focal/Lovasz):
  - Backbone & Base Head: Official RegisTrainSegmentor loaded from scannetpp/ptv3_bk (Stage-1 seg_head 100% preserved!)
  - Dataset & Augs: Exact official ScanNetPPDataset_REGISTrain (nb_mix_blks=3, 102400 pts, grid_size=0.02, official 3D augs)
  - Optimizer & Schedule: Exact official Adam (lr=0.007 head, lr=0.0007 backbone, 20 epochs, eff batch_size=12, AMP)
  - Official Eval: Exact official ScanNetPPDataset_TEST(split='val', test_mode=True) fragment inference on all 50 val rooms

Supports 2 controlled pure-3D arms:
  1. support_only  : Official RegisTrainSegmentor + Novel-Base Mix, ZERO pseudo-labels on -1 (exact pure-3D lower bound)
  2. static_oab_sr : + Offline soft-weighted novel pseudo-labels injected strictly on segment == -1
"""

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from ws_ss_fs3d.core.paths import setup_sys_path

setup_sys_path()

from pointcept.datasets.preprocessing.scannetpp.metadata.semantic_benchmark.top100 import (  # noqa: E402
    CLASS_LABELS_100,
    CLASS_LABELS_BASE,
    CLASS_LABELS_BASE_NOVEL,
)
from pointcept.datasets.scannetpp import ScanNetPPDataset_REGISTrain, ScanNetPPDataset_TEST  # noqa: E402
from pointcept.datasets.utils import collate_fn, point_collate_fn  # noqa: E402
from pointcept.models import build_model  # noqa: E402
from pointcept.utils.config import ConfigDict  # noqa: E402
from ws_ss_fs3d.std_gfs.gpu_augment import (  # noqa: E402
    FastAsyncGPUPrefetcher,
    assemble_fast_nbmix_parts,
    augment_and_collate_scpp_gpu,
    compute_scene_edge_anchors,
    identity_collate,
    preextract_nbmix_patch,
)
from ws_ss_fs3d.std_gfs.ptv3_fast_attn import (  # noqa: E402
    compute_grad_norm_gpu,
    enable_tf32_and_spconv,
    half_eval_context,
)
from ws_ss_fs3d.std_gfs.scannetpp_probe import (  # noqa: E402
    BASE_NAMES,
    NOVEL_NAMES,
    NUM_BASE,
    NUM_NOVEL,
)
from ws_ss_fs3d.std_gfs.stage2_decoupled import (  # noqa: E402
    DualScaleResidualWrapper,
    compute_stage2_loss,
)


def init_dist_if_needed(gpu_arg: int):
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        return True, rank, world_size, torch.device(f"cuda:{local_rank}")
    return False, 0, 1, torch.device(f"cuda:{gpu_arg}")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_official_train_transform(with_instance: bool = False):
    grid_keys = ("coord", "color", "normal", "segment", "instance") if with_instance else ("coord", "color", "normal", "segment")
    collect_keys = ("coord", "grid_coord", "segment", "color", "mask", "pl_weight", "instance") if with_instance else (
        "coord", "grid_coord", "segment", "color", "mask", "pl_weight",
    )
    return [
        dict(type="CenterShift", apply_z=True),
        dict(type="RandomDropout", dropout_ratio=0.2, dropout_application_ratio=0.2),
        dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.5),
        dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="x", p=0.5),
        dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="y", p=0.5),
        dict(type="RandomScale", scale=[0.9, 1.1]),
        dict(type="RandomFlip", p=0.5),
        dict(type="RandomJitter", sigma=0.005, clip=0.02),
        dict(type="ElasticDistortion", distortion_params=[[0.2, 0.4], [0.8, 1.6]]),
        dict(type="ChromaticAutoContrast", p=0.2, blend_factor=None),
        dict(type="ChromaticTranslation", p=0.95, ratio=0.05),
        dict(type="ChromaticJitter", p=0.95, std=0.05),
        dict(
            type="GridSample",
            grid_size=0.02,
            hash_type="fnv",
            mode="train",
            keys=grid_keys,
            return_grid_coord=True,
        ),
        dict(type="SphereCrop", point_max=102400, mode="random"),
        dict(type="CenterShift", apply_z=False),
        dict(type="NormalizeColor"),
        dict(type="ToTensor"),
        dict(type="Collect", keys=collect_keys, feat_keys=("color", "normal")),
    ]


def build_official_test_cfg():
    return dict(
        transform=[
            dict(type="CenterShift", apply_z=True),
            dict(type="NormalizeColor"),
            dict(type="Copy", keys_dict={"segment": "origin_segment"}),
            dict(
                type="GridSample",
                grid_size=0.01,
                hash_type="fnv",
                mode="train",
                keys=("coord", "color", "normal", "segment"),
                return_inverse=True,
            ),
        ],
        test_cfg=dict(
            voxelize=dict(
                type="GridSample",
                grid_size=0.02,
                hash_type="fnv",
                mode="test",
                keys=("coord", "color", "normal"),
                return_grid_coord=True,
            ),
            crop=None,
            post_transform=[
                dict(type="CenterShift", apply_z=False),
                dict(type="ToTensor"),
                dict(type="Collect", keys=("coord", "grid_coord", "index", "color"), feat_keys=("color", "normal")),
            ],
            aug_transform=[
                [dict(type="RandomRotateTargetAngle", angle=[0], axis="z", center=[0, 0, 0], p=1)],
            ],
        ),
    )


class ScanNetPPPure3DTrainDataset(ScanNetPPDataset_REGISTrain):
    """Exact official ScanNetPPDataset_REGISTrain + pure-3D soft-weighted PL injection on segment == -1."""

    def __init__(
        self,
        pl_dir: str = "",
        pl_file: str = "",
        ram_1cm_dir: str = "",
        pl_weight_scale: float = 1.0,
        pl_const_weight: float = -1.0,
        cache_dir: str = "",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.pl_dir = pl_dir
        self.pl_file = pl_file
        self.ram_1cm_dir = ram_1cm_dir
        self.pl_weight_scale = float(pl_weight_scale)
        self.pl_const_weight = float(pl_const_weight)
        self.cache_dir = cache_dir
        self._inv_cache = {}
        self._inst_mem_cache = {}
        self._pl_dict = (
            torch.load(pl_file, map_location="cpu", weights_only=False)
            if (pl_file and os.path.isfile(pl_file))
            else None
        )
        self._ram_chunks = None
        self._name_to_ram = None

        if self.ram_1cm_dir and os.path.isdir(self.ram_1cm_dir):
            from concurrent.futures import ThreadPoolExecutor

            t_ram = time.time()

            def _load_1cm(data_path: str):
                name = os.path.basename(data_path)
                d = np.load(os.path.join(self.ram_1cm_dir, f"{name}.npz"))
                coord = d["coord"].astype(np.float32)
                color = d["color"].astype(np.uint8)
                normal = d["normal"].astype(np.float16)
                seg_raw = d["segment"].astype(np.int16)
                orig_idx = d["orig_idx"].astype(np.int32)
                seg_base = self.convert_index(seg_raw.astype(np.int32)).reshape(-1).astype(np.int16)
                pl_w = np.ones(seg_base.shape[0], dtype=np.float16)

                if self._pl_dict is not None and name in self._pl_dict:
                    vp, vw = self._pl_dict[name]
                    inv = np.load(os.path.join(self.cache_dir, f"{name}.npz"))["inverse_idx"].astype(np.int32)
                    inv_sub = inv[orig_idx]
                    pl_f = vp[inv_sub].astype(np.int16)
                    wt_f = vw[inv_sub].astype(np.float32) * self.pl_weight_scale
                    fill = (seg_base == self.bg_label) & (pl_f >= NUM_BASE) & (wt_f > 0.0)
                    seg_base[fill] = pl_f[fill]
                    pl_w[fill] = np.float16(self.pl_const_weight) if self.pl_const_weight >= 0.0 else wt_f[fill].astype(np.float16)
                elif self.pl_dir:
                    p_pl = os.path.join(self.pl_dir, f"{name}_pl.npy")
                    p_wt = os.path.join(self.pl_dir, f"{name}_w.npy")
                    if os.path.isfile(p_pl) and os.path.isfile(p_wt):
                        pl_f = np.load(p_pl)[orig_idx].astype(np.int16)
                        wt_f = np.load(p_wt)[orig_idx].astype(np.float32) * self.pl_weight_scale
                        fill = (seg_base == self.bg_label) & (pl_f >= NUM_BASE) & (wt_f > 0.0)
                        seg_base[fill] = pl_f[fill]
                        pl_w[fill] = np.float16(self.pl_const_weight) if self.pl_const_weight >= 0.0 else wt_f[fill].astype(np.float16)
                return (name, coord, color, normal, seg_base, pl_w, seg_raw, compute_scene_edge_anchors(coord))

            with ThreadPoolExecutor(max_workers=8) as ex:
                self._ram_chunks = list(ex.map(_load_1cm, self.data_list))
            self._name_to_ram = {e[0]: e for e in self._ram_chunks}

            # Pre-extract K-shot support NB-Mix patches & 4 edge anchors once at startup (zero CPU copy per step!)
            self._fast_inst_ram = {}
            for cid_str in self.novel_classes:
                cid_int = int(cid_str)
                cls_mapped = int(self.regis_lookup_array[cid_int])
                insts = []
                for spath in self.regis_cls2scans[cid_str]:
                    sn = os.path.basename(spath)
                    if sn in self._name_to_ram:
                        _, coord, color, normal, _, _, seg_raw, _ = self._name_to_ram[sn]
                        insts.append(preextract_nbmix_patch(coord, color, normal, (seg_raw == cid_int).astype(np.int32), cls_mapped))
                if len(insts) == len(self.regis_cls2scans[cid_str]):
                    self._fast_inst_ram[cid_str] = insts

            if int(os.environ.get("RANK", "0")) == 0:
                pl_tag = "PT" if self._pl_dict else ("DIR" if self.pl_dir else "OFF")
                print(
                    f"[SCPP_RAM_1CM] Preloaded {len(self._ram_chunks)} 1cm chunks + "
                    f"{len(self._fast_inst_ram)}/{len(self.novel_classes)} pre-cropped support classes in "
                    f"{time.time()-t_ram:.1f}s (pl={pl_tag})",
                    flush=True,
                )

    def _get_instances_from_class(self, class_id):
        if class_id not in self._inst_mem_cache:
            self._inst_mem_cache[class_id] = super()._get_instances_from_class(class_id)
        return self._inst_mem_cache[class_id]

    def _get_inv(self, name: str) -> np.ndarray:
        if name not in self._inv_cache:
            self._inv_cache[name] = np.load(os.path.join(self.cache_dir, f"{name}.npz"))["inverse_idx"].astype(np.int32)
        return self._inv_cache[name]

    def get_data(self, idx):
        if self._ram_chunks is not None:
            sample_name, coord, color, normal, seg_base, pl_w, _, anchors = self._ram_chunks[idx % len(self._ram_chunks)]
            selected_novels = random.sample(self.novel_classes, self.nb_mix_blks)
            chosen = [random.choice(self._fast_inst_ram[nc]) for nc in selected_novels]
            return assemble_fast_nbmix_parts(sample_name, coord, color, normal, seg_base, pl_w, anchors, chosen)

        data_path = self.data_list[idx % len(self.data_list)]
        sample_name = self.get_data_name(idx)
        sample = {}
        for fn in os.listdir(data_path):
            if fn.endswith(".npy") and fn[:-4] in self.VALID_ASSETS:
                sample[fn[:-4]] = np.load(os.path.join(data_path, fn))
        sample["name"] = sample_name
        sample["coord"] = sample["coord"].astype(np.float32)
        sample["color"] = sample["color"].astype(np.float32)
        sample["normal"] = sample["normal"].astype(np.float32)

        seg = sample.pop("segment")
        seg_base = self.convert_index(seg[:, 0]).reshape(-1).astype(np.int32)
        n_orig = seg_base.shape[0]
        pl_w = np.ones(n_orig, dtype=np.float32)

        # Inject pure-3D soft-weighted pseudo-labels ONLY into unlabeled (-1) points
        if self._pl_dict is not None and sample_name in self._pl_dict:
            vp, vw = self._pl_dict[sample_name]
            inv = self._get_inv(sample_name)
            pl = vp[inv].astype(np.int32)
            wt = vw[inv].astype(np.float32) * self.pl_weight_scale
            fill = (seg_base == self.bg_label) & (pl >= NUM_BASE) & (wt > 0.0)
            seg_base[fill] = pl[fill]
            pl_w[fill] = self.pl_const_weight if self.pl_const_weight >= 0.0 else wt[fill]
        elif self.pl_dir:
            p_pl = os.path.join(self.pl_dir, f"{sample_name}_pl.npy")
            p_wt = os.path.join(self.pl_dir, f"{sample_name}_w.npy")
            if os.path.isfile(p_pl) and os.path.isfile(p_wt):
                pl = np.load(p_pl).astype(np.int32)
                wt = np.load(p_wt).astype(np.float32) * self.pl_weight_scale
                if pl.shape[0] == n_orig:
                    fill = (seg_base == self.bg_label) & (pl >= NUM_BASE) & (wt > 0.0)
                    seg_base[fill] = pl[fill]
                    if self.pl_const_weight >= 0.0:
                        pl_w[fill] = self.pl_const_weight
                    else:
                        pl_w[fill] = wt[fill]

        sample["segment"] = seg_base

        # Official Novel-Base Mix (pure-3D K-shot support blocks, nb_mix_blks=3)
        selected_novels = random.sample(self.novel_classes, self.nb_mix_blks)
        novel_instances = []
        for novel_cls in selected_novels:
            inst_samples = self._get_instances_from_class(novel_cls)
            assert len(inst_samples) > 0
            novel_instances.extend(random.sample(inst_samples, 1))

        (
            sample["coord"],
            sample["color"],
            sample["normal"],
            sample["segment"],
            sample["mask"],
        ) = self._augment_with_novel_instances(
            sample["coord"], sample["color"], sample["normal"], sample["segment"], novel_instances,
        )

        n_extra = sample["coord"].shape[0] - n_orig
        if n_extra > 0:
            pl_w = np.concatenate([pl_w, np.ones(n_extra, dtype=np.float32)])
        sample["pl_weight"] = pl_w
        return sample


def build_regis_model(ckpt_path: str, device: torch.device, enable_flash: bool = True) -> nn.Module:
    model_cfg = dict(
        type="RegisTrainSegmentor",
        num_base_classes=NUM_BASE,
        num_novel_classes=NUM_NOVEL,
        backbone_out_channels=64,
        backbone=dict(
            type="PT-v3m1",
            in_channels=6,
            order=["z", "z-trans", "hilbert", "hilbert-trans"],
            stride=(2, 2, 2, 2),
            enc_depths=(2, 2, 2, 6, 2),
            enc_channels=(32, 64, 128, 256, 512),
            enc_num_head=(2, 4, 8, 16, 32),
            enc_patch_size=(1024, 1024, 1024, 1024, 1024),
            dec_depths=(2, 2, 2, 2),
            dec_channels=(64, 64, 128, 256),
            dec_num_head=(4, 4, 8, 16),
            dec_patch_size=(1024, 1024, 1024, 1024),
            mlp_ratio=4,
            qkv_bias=True,
            qk_scale=None,
            attn_drop=0.0,
            proj_drop=0.0,
            drop_path=0.3,
            shuffle_orders=True,
            pre_norm=True,
            enable_rpe=False,
            enable_flash=bool(enable_flash),
            upcast_attention=False,
            upcast_softmax=False,
            cls_mode=False,
            pdnorm_bn=False,
            pdnorm_ln=False,
            pdnorm_decouple=True,
            pdnorm_adaptive=False,
            pdnorm_affine=True,
            pdnorm_conditions=("ScanNet", "S3DIS", "Structured3D"),
        ),
        criteria=[dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=-1)],
    )
    model = build_model(model_cfg)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck)
    clean_sd = {}
    for k, v in sd.items():
        nk = k[7:] if k.startswith("module.") else k
        if nk in model.state_dict() and model.state_dict()[nk].shape == v.shape:
            clean_sd[nk] = v
    missing, unexpected = model.load_state_dict(clean_sd, strict=False)
    assert "seg_head.weight" in clean_sd and "seg_head.bias" in clean_sd, "Stage-1 seg_head NOT loaded!"
    print(f"[MODEL] Loaded {len(clean_sd)} keys (Stage-1 seg_head INTACT; missing={len(missing)}) from {ckpt_path}", flush=True)
    return model.to(device)


@torch.no_grad()
def evaluate_scpp_official(
    model: nn.Module,
    test_dataset,
    device: torch.device,
    is_ddp: bool = False,
    rank: int = 0,
    world_size: int = 1,
    eval_max_pts: int = 1200000,
    eval_max_frags: int = 24,
    eval_fp16: bool = False,
) -> dict:
    """Exact official GFSSemSegTester fragment inference on all 50 full-res ScanNet++ val rooms (OOM-safe, GPU accum)."""
    from concurrent.futures import ThreadPoolExecutor

    raw_m = model.module if isinstance(model, DDP) else model
    raw_m.eval()
    torch.cuda.empty_cache()
    num_cls = NUM_BASE + NUM_NOVEL
    conf_mat = np.zeros((num_cls, num_cls), dtype=np.int64)
    ood_pred_cnt = np.zeros(num_cls, dtype=np.int64)
    t0 = time.time()
    indices = list(range(rank, len(test_dataset), world_size))
    with half_eval_context(raw_m, eval_fp16), ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(test_dataset.__getitem__, idx) for idx in indices[:2]]
        next_sub = 2
        for _ in range(len(indices)):
            data_dict = futs.pop(0).result()
            if next_sub < len(indices):
                futs.append(ex.submit(test_dataset.__getitem__, indices[next_sub]))
                next_sub += 1
            fragment_list = data_dict.pop("fragment_list")
            segment = data_dict.pop("segment")
            pred_gpu = torch.zeros((segment.size, num_cls), dtype=torch.float32, device=device)

            cur_grp, cur_pts, groups = [], 0, []
            for frag in fragment_list:
                n_f = int(frag["coord"].shape[0])
                if cur_grp and (cur_pts + n_f > eval_max_pts or len(cur_grp) >= eval_max_frags):
                    groups.append(cur_grp)
                    cur_grp, cur_pts = [frag], n_f
                else:
                    cur_grp.append(frag)
                    cur_pts += n_f
            if cur_grp:
                groups.append(cur_grp)

            for grp in groups:
                inp = collate_fn(grp)
                for k, v in inp.items():
                    if isinstance(v, torch.Tensor):
                        inp[k] = v.to(device, non_blocking=True)
                if eval_fp16:
                    if "feat" in inp and torch.is_tensor(inp["feat"]):
                        inp["feat"] = inp["feat"].half()
                    if "coord" in inp and torch.is_tensor(inp["coord"]):
                        inp["coord"] = inp["coord"].half()
                idx_part = inp["index"].long()
                lg = raw_m(inp)["seg_logits"]
                p_part = F.softmax(lg.float(), dim=-1)
                pred_gpu.index_add_(0, idx_part, p_part)
                del inp, lg, p_part, idx_part
            pred_cls = pred_gpu.argmax(dim=1).cpu().numpy().astype(np.int64)
            del pred_gpu
            torch.cuda.empty_cache()
            if "origin_segment" in data_dict:
                pred_cls = pred_cls[data_dict["inverse"]]
                segment = data_dict["origin_segment"]
            valid = (segment >= 0) & (segment < num_cls)
            if valid.any():
                g = segment[valid].astype(np.int64)
                p = pred_cls[valid]
                conf_mat += np.bincount(g * num_cls + p, minlength=num_cls * num_cls).reshape(num_cls, num_cls)
            ood_m = ~valid
            if ood_m.any():
                ood_pred_cnt += np.bincount(pred_cls[ood_m], minlength=num_cls)

    if is_ddp:
        cm_t = torch.from_numpy(conf_mat).to(device)
        dist.all_reduce(cm_t, op=dist.ReduceOp.SUM)
        conf_mat = cm_t.cpu().numpy()
        ood_t = torch.from_numpy(ood_pred_cnt).to(device)
        dist.all_reduce(ood_t, op=dist.ReduceOp.SUM)
        ood_pred_cnt = ood_t.cpu().numpy()

    tp = np.diag(conf_mat)
    fp = conf_mat.sum(axis=0) - tp
    fn = conf_mat.sum(axis=1) - tp
    denom = tp + fp + fn
    iou = np.where(denom > 0, tp / np.maximum(denom, 1), 0.0) * 100.0
    miou_b = float(iou[:NUM_BASE].mean())
    miou_n = float(iou[NUM_BASE:].mean())
    miou_a = float(iou.mean())
    hm = float(2.0 * miou_b * miou_n / max(miou_b + miou_n, 1e-12)) if (miou_b > 0 and miou_n > 0) else 0.0
    all_names = BASE_NAMES + NOVEL_NAMES
    novel_diag = {}
    for ni, cname in enumerate(NOVEL_NAMES):
        ci = NUM_BASE + ni
        row = conf_mat[ci]
        col = conf_mat[:, ci]
        gt_tot = int(row.sum())
        pr_tot = int(col.sum())
        tp_i = int(row[ci])
        rec_i = 100.0 * tp_i / max(gt_tot, 1)
        prec_i = 100.0 * tp_i / max(pr_tot, 1)
        fn_tot = max(gt_tot - tp_i, 0)
        fn_base = int(row[:NUM_BASE].sum())
        fn_nov = max(fn_tot - fn_base, 0)
        row_other = row.copy()
        row_other[ci] = 0
        top3 = np.argsort(-row_other)[:3]
        top3_list = [
            [all_names[int(j)], round(100.0 * float(row_other[j]) / max(gt_tot, 1), 1)]
            for j in top3 if row_other[j] > 0
        ]
        fp_col = col.copy()
        fp_col[ci] = 0
        top3_fp = np.argsort(-fp_col)[:3]
        top3_fp_list = [
            [all_names[int(j)], round(100.0 * float(fp_col[j]) / max(pr_tot, 1), 1)]
            for j in top3_fp if fp_col[j] > 0
        ]
        novel_diag[cname] = dict(
            iou=round(float(iou[ci]), 2),
            prec=round(prec_i, 1),
            rec=round(rec_i, 1),
            gt_pts=gt_tot,
            pred_pts=pr_tot,
            fn_to_base_pct=round(100.0 * fn_base / max(gt_tot, 1), 1),
            fn_to_nov_pct=round(100.0 * fn_nov / max(gt_tot, 1), 1),
            top3_gt_pred=top3_list,
            top3_fp_from=top3_fp_list,
        )
    ood_pts = int(ood_pred_cnt.sum())
    ood_to_base = int(ood_pred_cnt[:NUM_BASE].sum())
    ood_to_nov = int(ood_pred_cnt[NUM_BASE:].sum())
    tot_all_pts = int(conf_mat.sum()) + ood_pts
    pred_nov_in = int(conf_mat[:, NUM_BASE:].sum())
    val_ood_diag = dict(
        ood_pts=ood_pts,
        ood_share_of_val_pct=round(100.0 * ood_pts / max(tot_all_pts, 1), 2),
        ood_to_base_pct=round(100.0 * ood_to_base / max(ood_pts, 1), 2),
        ood_to_novel_pct=round(100.0 * ood_to_nov / max(ood_pts, 1), 2),
        pred_novel_share_all_pct=round(100.0 * (pred_nov_in + ood_to_nov) / max(tot_all_pts, 1), 2),
        per_novel_ood_fp={
            NOVEL_NAMES[ni]: dict(
                ood_fp_pts=int(ood_pred_cnt[NUM_BASE + ni]),
                ood_fp_share_of_pred_pct=round(
                    100.0 * float(ood_pred_cnt[NUM_BASE + ni]) / max(float(conf_mat[:, NUM_BASE + ni].sum() + ood_pred_cnt[NUM_BASE + ni]), 1.0),
                    1,
                ),
            )
            for ni in range(NUM_NOVEL)
        },
    )
    if rank == 0:
        print(
            f"[OFFICIAL_VAL {len(test_dataset)} rooms ({time.time()-t0:.1f}s)] "
            f"mIoU-B={miou_b:.2f}% | mIoU-N={miou_n:.2f}% | mIoU-A={miou_a:.2f}% | HM={hm:.2f}% | "
            f"OOD->Nov={val_ood_diag['ood_to_novel_pct']:.2f}% (OOD={val_ood_diag['ood_share_of_val_pct']:.1f}%, PredNovAll={val_ood_diag['pred_novel_share_all_pct']:.2f}%)",
            flush=True,
        )
    return dict(
        mIoU_B=miou_b,
        mIoU_N=miou_n,
        mIoU_A=miou_a,
        HM=hm,
        val_ood_diag=val_ood_diag,
        per_class_base={BASE_NAMES[i]: round(float(iou[i]), 2) for i in range(NUM_BASE)},
        per_class_novel={NOVEL_NAMES[i]: round(float(iou[NUM_BASE + i]), 2) for i in range(NUM_NOVEL)},
        novel_diag=novel_diag,
        per_class_all={all_names[i]: round(float(iou[i]), 2) for i in range(num_cls)},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["support_only", "static_oab_sr"])
    ap.add_argument("--data-root", default="/data/jinhan/data/ScanNetpp")
    ap.add_argument("--split-dir", default="train_grid1mm_chunk6x6_stride3x3")
    ap.add_argument("--ckpt", default="/data/jinhan/weights/scannetpp_ptv3_bk/model_best.pth")
    ap.add_argument("--cache-dir", default="/data/jinhan/exp/20261213_gfs_std_scpp/cache")
    ap.add_argument("--pl-dir", default="")
    ap.add_argument("--pl-file", default="")
    ap.add_argument("--ram-1cm-dir", default="")
    ap.add_argument("--k-shot", type=int, default=5)
    ap.add_argument("--regis-seed", type=int, default=10)
    ap.add_argument("--train-seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=3)  # 4 * 3 = 12 exact official batch_size!
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--lr-head", type=float, default=0.007)
    ap.add_argument("--lr-backbone", type=float, default=0.0007)
    ap.add_argument("--lr-cross", type=float, default=0.001)
    ap.add_argument("--pl-weight-scale", type=float, default=1.0)
    ap.add_argument("--pl-const-weight", type=float, default=-1.0)
    ap.add_argument("--cross-mode", default="none", choices=["none", "m5", "m5_h1", "proto128_frozenA", "proto128_res_adapter"])
    ap.add_argument("--h1-alpha", type=float, default=1.0, help="Total dimensionless bounded decay alpha_tot for m5_h1")
    ap.add_argument("--h1-ema", type=float, default=0.99, help="Online per-Base-class EMA momentum for m5_h1")
    ap.add_argument("--h1-init-scenes", type=int, default=240, help="Chunks used for Step-0 Sigma_W^(2)(0) estimation")
    ap.add_argument("--proto-meta", default="", help="Path to aligned .meta128.pt for proto128_* modes")
    ap.add_argument("--eval-mid", type=int, default=0)
    ap.add_argument("--gpu-aug", action="store_true")
    ap.add_argument("--no-flash", action="store_true")
    ap.add_argument("--eval-z0", action="store_true", help="Run extra z0_only diagnostic eval pass (doubles eval time)")
    ap.add_argument("--val-cache-dir", default="", help="Optional offline lossless val fragment cache directory")
    ap.add_argument("--eval-max-pts", type=int, default=1200000)
    ap.add_argument("--eval-max-frags", type=int, default=24)
    ap.add_argument("--eval-fp16", action="store_true", help="Run eval forward in pure FP16 + spconv ConvAlgo.Native (accum stays FP32)")
    ap.add_argument("--no-tf32", action="store_true", help="Disable TF32 Tensor Core paths for matmul/cuDNN/spconv")
    ap.add_argument("--save-ckpt", default="")
    ap.add_argument("--eval-only-ckpt", default="")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    tf32_cfg = enable_tf32_and_spconv(allow_tf32=(not args.no_tf32))
    is_ddp, rank, world_size, device = init_dist_if_needed(args.gpu)
    set_seed(args.train_seed + rank)
    t0 = time.time()
    if rank == 0:
        print(f"[INFRA_SCPP] tf32={tf32_cfg} eval_fp16={args.eval_fp16} eval_max_pts={args.eval_max_pts} eval_max_frags={args.eval_max_frags} val_cache={args.val_cache_dir or 'OFF'}", flush=True)

    use_gd_cross = args.cross_mode != "none"

    if args.eval_only_ckpt:
        if args.val_cache_dir and os.path.isfile(os.path.join(args.val_cache_dir, "meta.json")):
            from ws_ss_fs3d.std_gfs.build_val_cache import CachedValDataset

            test_ds = CachedValDataset(args.val_cache_dir)
        else:
            test_cfg_d = build_official_test_cfg()
            test_ds = ScanNetPPDataset_TEST(
                split="val",
                data_root=args.data_root,
                transform=test_cfg_d["transform"],
                test_mode=True,
                test_cfg=ConfigDict(test_cfg_d["test_cfg"]),
            )
        model = build_regis_model(args.ckpt, device=device, enable_flash=(not args.no_flash))
        if use_gd_cross:
            model = DualScaleResidualWrapper(
                model, NUM_BASE, NUM_NOVEL, cross_mode=args.cross_mode, proto_meta=args.proto_meta
            ).to(device)
            if rank == 0:
                print(f"[CROSS_SCPP] Enabled DualScaleResidualWrapper mode={args.cross_mode}", flush=True)
        ck = torch.load(args.eval_only_ckpt, map_location="cpu", weights_only=False)
        sd = ck.get("state_dict", ck)
        clean_eval_sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
        model.load_state_dict(clean_eval_sd, strict=True)
        if rank == 0:
            print(f"[EVAL_ONLY] Loaded trained weights from {args.eval_only_ckpt}", flush=True)
        res_final = evaluate_scpp_official(
            model, test_ds, device, is_ddp, rank, world_size,
            eval_max_pts=args.eval_max_pts, eval_max_frags=args.eval_max_frags,
            eval_fp16=args.eval_fp16,
        )
        if rank == 0:
            os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(dict(args=vars(args), final=res_final, total_sec=round(time.time() - t0, 1)), f, indent=2)
            print(f"[SAVED] {args.out_json}", flush=True)
        if is_ddp:
            dist.destroy_process_group()
        return

    use_fast_ram = bool(args.ram_1cm_dir and os.path.isdir(args.ram_1cm_dir) and args.gpu_aug)
    train_ds = ScanNetPPPure3DTrainDataset(
        pl_dir="" if args.mode == "support_only" else ("" if args.pl_file else args.pl_dir),
        pl_file="" if args.mode == "support_only" else args.pl_file,
        ram_1cm_dir=args.ram_1cm_dir if use_fast_ram else "",
        pl_weight_scale=args.pl_weight_scale,
        pl_const_weight=args.pl_const_weight,
        cache_dir=args.cache_dir,
        split=args.split_dir,
        data_root=args.data_root,
        transform=[] if args.gpu_aug else build_official_train_transform(with_instance=False),
        test_mode=False,
        nb_mix_blks=3,
        k_shot=args.k_shot,
        seed=args.regis_seed,
    )
    if not use_fast_ram:
        for _nc in train_ds.novel_classes:
            train_ds._get_instances_from_class(_nc)
    train_sampler = None
    train_loader = None
    if not use_fast_ram:
        if is_ddp:
            train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True)
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=args.num_workers,
            pin_memory=(not args.gpu_aug),
            collate_fn=identity_collate if args.gpu_aug else point_collate_fn,
            drop_last=True,
            persistent_workers=(args.num_workers > 0),
        )

    if args.val_cache_dir and os.path.isfile(os.path.join(args.val_cache_dir, "meta.json")):
        from ws_ss_fs3d.std_gfs.build_val_cache import CachedValDataset

        test_ds = CachedValDataset(args.val_cache_dir)
    else:
        test_cfg_d = build_official_test_cfg()
        test_ds = ScanNetPPDataset_TEST(
            split="val",
            data_root=args.data_root,
            transform=test_cfg_d["transform"],
            test_mode=True,
            test_cfg=ConfigDict(test_cfg_d["test_cfg"]),
        )

    model = build_regis_model(args.ckpt, device=device, enable_flash=(not args.no_flash))
    if use_gd_cross:
        if args.cross_mode.startswith("proto128_"):
            assert args.proto_meta and os.path.isfile(args.proto_meta), f"--proto-meta required for {args.cross_mode}"
        model = DualScaleResidualWrapper(
            model, NUM_BASE, NUM_NOVEL, cross_mode=args.cross_mode, proto_meta=args.proto_meta, h1_ema=args.h1_ema
        ).to(device)
        if rank == 0:
            print(f"[CROSS_SCPP] Enabled DualScaleResidualWrapper mode={args.cross_mode} meta={args.proto_meta or '-'}", flush=True)
    if is_ddp:
        model = DDP(model, device_ids=[device.index], find_unused_parameters=False)
    raw_m = model.module if is_ddp else model

    h1_init_diag = None
    if args.cross_mode == "m5_h1":
        t_h1 = time.time()
        rng_h1 = np.random.default_rng(args.train_seed + 777)
        n_init_sc = min(len(train_ds), max(int(args.h1_init_scenes), args.batch_size * world_size))
        perm_h1 = rng_h1.permutation(len(train_ds))[:n_init_sc].tolist()
        n_h1_even = (len(perm_h1) // (args.batch_size * world_size)) * (args.batch_size * world_size)
        shard_h1 = perm_h1[rank:n_h1_even:world_size]
        assert use_fast_ram, "m5_h1 Step-0 init expects --ram-1cm-dir fast RAM prefetcher"
        init_loader = FastAsyncGPUPrefetcher(
            train_ds, shard_h1, batch_size=args.batch_size, device=device,
            grid_size=0.02, point_max=102400, with_instance=False, drop_last=True,
        )
        h1_init_diag = raw_m.init_h1_from_loader(init_loader, device, amp_dtype=torch.float16, is_ddp=is_ddp)
        del init_loader
        if rank == 0:
            print(f"[H1_INIT] chunks={n_h1_even} ({time.time()-t_h1:.1f}s) alpha={args.h1_alpha} ema={args.h1_ema} stats={h1_init_diag}", flush=True)

    # Exact official GFS-VL optimizer grouping (Adam: backbone 0.0007, cross 0.001, head 0.007)
    bk_params, cross_params, head_params = [], [], []
    cross_names = []
    for name, p in raw_m.named_parameters():
        if not p.requires_grad:
            continue
        if "backbone" in name:
            bk_params.append(p)
        elif any(k in name for k in ("cross_", "base_cross_head", "novel_cross_head")):
            cross_params.append(p)
            cross_names.append(f"{name}:{tuple(p.shape)}")
        else:
            head_params.append(p)
    if rank == 0 and cross_params:
        n_cp = sum(p.numel() for p in cross_params)
        print(f"[CROSS_PARAMS] count={n_cp} lr={args.lr_cross} tensors={cross_names}", flush=True)
    pgs = [
        dict(params=head_params, lr=args.lr_head),
        dict(params=bk_params, lr=args.lr_backbone),
    ]
    if cross_params:
        pgs.append(dict(params=cross_params, lr=args.lr_cross))
    try:
        opt = torch.optim.Adam(pgs, fused=True)
    except Exception:
        opt = torch.optim.Adam(pgs)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[50, 100], gamma=0.5)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    n_per_rank_ep = (len(train_ds) // world_size) * world_size
    n_b_ep = (n_per_rank_ep // world_size) // args.batch_size
    steps_per_ep = max((n_b_ep + args.grad_accum - 1) // args.grad_accum, 1)
    h1_total_steps = max(args.epochs * steps_per_ep, 1)
    h1_step_decay = (float(args.h1_alpha) / float(h1_total_steps)) if args.cross_mode == "m5_h1" else 0.0

    eff_bs = args.batch_size * args.grad_accum * world_size
    if rank == 0:
        print(
            f"[START_SCPP] mode={args.mode} world={world_size} fast_ram={use_fast_ram} gpu_aug={args.gpu_aug} "
            f"pl_const_w={args.pl_const_weight} k={args.k_shot} regis_seed={args.regis_seed} train_seed={args.train_seed} "
            f"epochs={args.epochs} bs={args.batch_size}x{args.grad_accum}x{world_size}={eff_bs} "
            f"train_chunks={len(train_ds)} val_rooms={len(test_ds)}",
            flush=True,
        )

    eval_history = []
    cross_diag_history = []
    first_step_logged = False
    for ep in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        ep_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        ep_gnorm_t = torch.zeros((), device=device, dtype=torch.float32)
        ep1_bw_t = torch.zeros((), device=device, dtype=torch.float32)
        ep1_sw_t = torch.zeros((), device=device, dtype=torch.float32)
        ep1_pw_t = torch.zeros((), device=device, dtype=torch.float32)
        n_opt_steps = 0
        last_diag = {}
        n_batches = 0
        t_ep = time.time()

        if use_fast_ram:
            rng = np.random.default_rng(args.train_seed + ep * 1009)
            perm = rng.permutation(len(train_ds)).tolist()
            n_per_rank = (len(perm) // world_size) * world_size
            shard = perm[rank:n_per_rank:world_size]
            ep_iter = FastAsyncGPUPrefetcher(
                train_ds, shard, batch_size=args.batch_size, device=device,
                grid_size=0.02, point_max=102400, with_instance=False, drop_last=True,
            )
            n_tot_b = len(ep_iter)
        else:
            if train_sampler is not None:
                train_sampler.set_epoch(ep)
            ep_iter = train_loader
            n_tot_b = len(train_loader)

        for it, batch in enumerate(ep_iter, 1):
            if not use_fast_ram:
                if args.gpu_aug:
                    batch = augment_and_collate_scpp_gpu(
                        batch, device=device, grid_size=0.02, point_max=102400, with_instance=False
                    )
                else:
                    for k, v in batch.items():
                        if isinstance(v, torch.Tensor):
                            batch[k] = v.to(device, non_blocking=True)
            target = batch["segment"].long()
            pw = batch["pl_weight"].float()
            valid = (target >= 0) & (pw > 0.0)
            if ep == 1 and "mask" in batch:
                orig_m = batch["mask"]
                ep1_bw_t += torch.where(valid & (target < NUM_BASE), pw, torch.zeros_like(pw)).sum()
                ep1_sw_t += torch.where(valid & (target >= NUM_BASE) & (orig_m == 0), pw, torch.zeros_like(pw)).sum()
                ep1_pw_t += torch.where(valid & (target >= NUM_BASE) & (orig_m == 1), pw, torch.zeros_like(pw)).sum()

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                out = model(batch)
                loss, l_main_t = compute_stage2_loss(out, target, pw, valid)
                if use_gd_cross:
                    for dk in ("dz2_rms", "z0_rms", "g_base", "g_nov"):
                        if dk in out:
                            last_diag[dk] = out[dk]

            scaler.scale(loss / float(args.grad_accum)).backward()
            ep_loss_t += l_main_t
            n_batches += 1

            if it % args.grad_accum == 0 or it == n_tot_b:
                scaler.unscale_(opt)
                gn_t = compute_grad_norm_gpu(raw_m)
                ep_gnorm_t += gn_t
                n_opt_steps += 1
                prev_scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if (scaler.get_scale() >= prev_scale) and h1_step_decay > 0.0:
                    raw_m.apply_h1_decay(h1_step_decay)
                opt.zero_grad(set_to_none=True)
                if not first_step_logged and rank == 0:
                    mem_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
                    print(
                        f"[FIRST_STEP_OK] ep={ep} it={it} loss={float(loss.item()):.4f} "
                        f"gnorm={float(gn_t.item()):.3f} mem_gb={mem_gb:.2f} step_sec={time.time()-t_ep:.1f}",
                        flush=True,
                    )
                    first_step_logged = True

        sched.step()
        h1_ep_diag = raw_m.recompute_h1_operator(is_ddp=is_ddp) if args.cross_mode == "m5_h1" else None
        if rank == 0:
            ep_loss = float(ep_loss_t.item())
            ep_gnorm = float(ep_gnorm_t.item())
            extra = ""
            if use_gd_cross:
                def _val(v, dflt):
                    return float(v.item()) if torch.is_tensor(v) else float(v) if v is not None else dflt
                dz2_v = _val(last_diag.get("dz2_rms", None), 0.0)
                z0_v = _val(last_diag.get("z0_rms", None), 0.0)
                extra = f" dz2/z0={dz2_v:.2f}/{z0_v:.2f}"
                rec = dict(ep=ep, dz2_rms=round(dz2_v, 4), z0_rms=round(z0_v, 4))
                if h1_ep_diag is not None:
                    extra += f" bAlign={h1_ep_diag['b_align']:.3f} rSw={h1_ep_diag['eff_rank_sw']:.1f}"
                    rec["h1"] = h1_ep_diag
                if "g_base" in last_diag and "g_nov" in last_diag:
                    gb_v = _val(last_diag["g_base"], 0.0)
                    gn_v = _val(last_diag["g_nov"], 0.0)
                    extra += f" gB/gN={gb_v:.4f}/{gn_v:.4f}"
                    rec["g_base"] = round(gb_v, 5)
                    rec["g_nov"] = round(gn_v, 5)
                cross_diag_history.append(rec)
            print(
                f"  [ep {ep:2d}/{args.epochs}] loss={ep_loss/max(n_batches,1):.4f} "
                f"gnorm={ep_gnorm/max(n_opt_steps,1):.2f}{extra} ({time.time()-t_ep:.1f}s)",
                flush=True,
            )
            if ep == 1:
                bw, sw, plw = float(ep1_bw_t.item()), float(ep1_sw_t.item()), float(ep1_pw_t.item())
                b_safe = max(bw, 1.0)
                print(
                    f"  [EP1_REALIZED_MASS] base_w={bw/1e6:.2f}M sup_w={sw/1e6:.3f}M pl_w={plw/1e6:.3f}M | "
                    f"sup/B={100.0*sw/b_safe:.2f}% pl/B={100.0*plw/b_safe:.2f}% totN/B={100.0*(sw+plw)/b_safe:.2f}%",
                    flush=True,
                )

        if args.eval_mid > 0 and ep == args.eval_mid and ep < args.epochs:
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            res_mid = evaluate_scpp_official(model, test_ds, device, is_ddp, rank, world_size)
            eval_history.append(dict(epoch=ep, **res_mid))

    # Free training optimizer states & save model checkpoint BEFORE full-resolution 50-room official eval
    opt.zero_grad(set_to_none=True)
    del opt, sched, scaler
    if train_loader is not None:
        del train_loader
    del train_ds
    torch.cuda.empty_cache()
    if rank == 0 and args.save_ckpt:
        os.makedirs(os.path.dirname(args.save_ckpt), exist_ok=True)
        torch.save(dict(state_dict=raw_m.state_dict(), args=vars(args)), args.save_ckpt)
        print(f"[CKPT] Saved {args.save_ckpt}", flush=True)
    if is_ddp:
        dist.barrier()

    res_final = evaluate_scpp_official(
        model, test_ds, device, is_ddp, rank, world_size,
        eval_max_pts=args.eval_max_pts, eval_max_frags=args.eval_max_frags,
        eval_fp16=args.eval_fp16,
    )
    eval_history.append(dict(epoch=args.epochs, **res_final))
    z0_diag = None
    if use_gd_cross and args.eval_z0:
        raw_m.eval_branch = "z0_only"
        res_z0 = evaluate_scpp_official(
            model, test_ds, device, is_ddp, rank, world_size,
            eval_max_pts=args.eval_max_pts, eval_max_frags=args.eval_max_frags,
            eval_fp16=args.eval_fp16,
        )
        raw_m.eval_branch = "fused"
        z0_diag = dict(mIoU_B=res_z0["mIoU_B"], mIoU_N=res_z0["mIoU_N"], HM=res_z0["HM"])
        if rank == 0:
            print(f"[Z0_ONLY_DIAG] B={z0_diag['mIoU_B']:.2f}% N={z0_diag['mIoU_N']:.2f}% HM={z0_diag['HM']:.2f}%", flush=True)
    if rank == 0:
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        payload = dict(args=vars(args), final=res_final, eval_history=eval_history, total_sec=round(time.time() - t0, 1))
        if cross_diag_history:
            payload["cross_diag_history"] = cross_diag_history
        if h1_init_diag is not None:
            payload["h1_init_diag"] = h1_init_diag
        if z0_diag is not None:
            payload["z0_only_diag"] = z0_diag
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[SAVED] {args.out_json} (total={time.time()-t0:.1f}s)", flush=True)
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
