"""Official GFS-VL ScanNet++ (12 Base / 18 Novel) Pure-3D Stage-2 Trainer & Exact Evaluator.

100% aligned with GFS-VL (CVPR'25) official protocol (ZERO 2D/VLM, ZERO ELR/EMA/Focal/Lovasz):
  - Backbone & Base Head: Official RegisTrainSegmentor loaded from scannetpp/ptv3_bk (Stage-1 seg_head 100% preserved!)
  - Dataset & Augs: Exact official ScanNetPPDataset_REGISTrain (nb_mix_blks=3, 102400 pts, grid_size=0.02, official 3D augs)
  - Optimizer & Schedule: Exact official Adam (lr=0.007 head, lr=0.0007 backbone, 20 epochs, eff batch_size=12, AMP)
  - Official Eval: Exact official ScanNetPPDataset_TEST(split='val', test_mode=True) fragment inference on all 50 val rooms

Supports 3 controlled pure-3D arms:
  1. support_only    : Official RegisTrainSegmentor + Novel-Base Mix, ZERO pseudo-labels on -1 (exact pure-3D lower bound)
  2. static_oab_sr   : + Offline soft-weighted novel pseudo-labels injected strictly on segment == -1
  3. full_online_mem : [LEGACY / FALSIFIED] Early online region-memory co-evolution branch (kept for archival parity)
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
from ws_ss_fs3d.obj_gfs.manifold_prop import build_cross_scene_mutual_knn, diffuse_manifold  # noqa: E402
from ws_ss_fs3d.obj_gfs.unified_osg_em import (  # noqa: E402
    apply_exact_bayes_novel_prior,
    build_tail_gmm_open_set_probs,
    calibrate_temp_on_dbase,
    fit_soft_map_head,
    run_unified_osg_em_probs,
)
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
    BASE_LUT_100,
    BASE_NAMES,
    NOVEL_NAMES,
    NUM_BASE,
    NUM_NOVEL,
    chunk_to_room,
    load_regis_support,
)
from ws_ss_fs3d.std_gfs.stage2_decoupled import (  # noqa: E402
    DualScaleResidualWrapper,
    compute_novel_weight_scale,
    compute_per_class_monotonic_scales,
    compute_stage2_loss,
    estimate_expected_nbmix_support_pts,
    estimate_expected_nbmix_support_pts_per_class,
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
        mass_tau: float = 0.0,
        mass_mode: str = "pl_only",
        cls_alpha: float = 0.5,
        max_kappa: float = -1.0,
        live_pl_state: dict = None,
        cache_dir: str = "",
        chunk_reg_info: dict = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.pl_dir = pl_dir
        self.pl_file = pl_file
        self.ram_1cm_dir = ram_1cm_dir
        self.pl_weight_scale = float(pl_weight_scale)
        self.pl_const_weight = float(pl_const_weight)
        self.mass_tau = float(mass_tau)
        self.mass_mode = str(mass_mode)
        self.cls_alpha = float(cls_alpha)
        self.max_kappa = float(max_kappa)
        self.mass_kappa = 1.0
        self.sup_weight_scale = 1.0
        self.live_pl_state = live_pl_state  # shared dict: ch_name -> (vox_pl int8, vox_w float16)
        self.cache_dir = cache_dir
        self.chunk_reg_info = chunk_reg_info  # ch_name -> (rg_off, r_sp, v_sp)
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

            self.sup_pts_exp = estimate_expected_nbmix_support_pts(self._fast_inst_ram, len(self._ram_chunks), self.nb_mix_blks, NUM_BASE)
            if self.mass_mode == "cls_mono":
                base_pts = sum(int(((e[4] >= 0) & (e[4] < NUM_BASE)).sum()) for e in self._ram_chunks)
                sup_per_cls = estimate_expected_nbmix_support_pts_per_class(
                    self._fast_inst_ram, len(self._ram_chunks), self.nb_mix_blks, NUM_BASE, NUM_NOVEL
                )
                pl_per_cls = np.zeros(NUM_NOVEL, dtype=np.float64)
                for e in self._ram_chunks:
                    m_pl = e[4] >= NUM_BASE
                    if m_pl.any():
                        np.add.at(pl_per_cls, e[4][m_pl].astype(np.int64) - NUM_BASE, e[5][m_pl].astype(np.float64))
                eff_max_k = self.max_kappa if self.max_kappa > 0.0 else 4.0
                kappa_vec = compute_per_class_monotonic_scales(
                    base_pts, sup_per_cls, pl_per_cls,
                    tau=self.mass_tau, alpha=self.cls_alpha, min_kappa=0.5, max_kappa=eff_max_k,
                    class_names=NOVEL_NAMES, tag="SCPP_CLS_MONO",
                    verbose=(int(os.environ.get("RANK", "0")) == 0),
                )
                self.sup_weight_scale = {NUM_BASE + ci: float(kappa_vec[ci]) for ci in range(NUM_NOVEL)}
                for e in self._ram_chunks:
                    m_pl = e[4] >= NUM_BASE
                    if m_pl.any():
                        cls_idx = e[4][m_pl].astype(np.int64) - NUM_BASE
                        e[5][m_pl] = (e[5][m_pl].astype(np.float32) * kappa_vec[cls_idx]).astype(np.float16)
            elif self.mass_tau > 0.0 and (self._pl_dict is not None or self.pl_dir or self.mass_mode == "unified"):
                base_pts = sum(int(((e[4] >= 0) & (e[4] < NUM_BASE)).sum()) for e in self._ram_chunks)
                pl_w_sum = sum(float(e[5][e[4] >= NUM_BASE].astype(np.float64).sum()) for e in self._ram_chunks)
                eff_max_k = self.max_kappa if self.max_kappa > 0.0 else 10.0
                kappa = compute_novel_weight_scale(
                    base_pts, pl_w_sum, self.mass_tau, max_kappa=eff_max_k,
                    sup_pts_exp=self.sup_pts_exp, mass_mode=self.mass_mode,
                    tag="SCPP_NOVEL_SCALE", verbose=(int(os.environ.get("RANK", "0")) == 0),
                )
                self.mass_kappa = kappa
                if self.mass_mode == "unified":
                    self.sup_weight_scale = kappa
                if kappa != 1.0:
                    for e in self._ram_chunks:
                        m_pl = e[4] >= NUM_BASE
                        if m_pl.any():
                            e[5][m_pl] = (e[5][m_pl].astype(np.float32) * kappa).astype(np.float16)

            if int(os.environ.get("RANK", "0")) == 0:
                pl_tag = "PT" if self._pl_dict else ("DIR" if self.pl_dir else "OFF")
                if isinstance(self.sup_weight_scale, dict):
                    vals = list(self.sup_weight_scale.values())
                    sup_tag = f"cls_mono[{min(vals):.2f}..{max(vals):.2f}]"
                else:
                    sup_tag = f"{self.sup_weight_scale:.3f}"
                print(
                    f"[SCPP_RAM_1CM] Preloaded {len(self._ram_chunks)} 1cm chunks + "
                    f"{len(self._fast_inst_ram)}/{len(self.novel_classes)} pre-cropped support classes in "
                    f"{time.time()-t_ram:.1f}s (pl={pl_tag} sup_w={sup_tag})",
                    flush=True,
                )
        elif self.mass_tau > 0.0 and self._pl_dict is not None:
            # Disk-mode exact dataset-level 3.4 single-scalar kappa (computed once at startup)
            from concurrent.futures import ThreadPoolExecutor

            def _stat_one(data_path: str):
                name = os.path.basename(data_path)
                seg_raw = np.load(os.path.join(data_path, "segment.npy"))[:, 0]
                seg_base = self.convert_index(seg_raw).reshape(-1)
                b_cnt = int(((seg_base >= 0) & (seg_base < NUM_BASE)).sum())
                p_w = 0.0
                if name in self._pl_dict:
                    vp, vw = self._pl_dict[name]
                    inv = np.load(os.path.join(self.cache_dir, f"{name}.npz"))["inverse_idx"].astype(np.int32)
                    pl_f = vp[inv]
                    wt_f = vw[inv].astype(np.float32) * self.pl_weight_scale
                    fill = (seg_base == self.bg_label) & (pl_f >= NUM_BASE) & (wt_f > 0.0)
                    if fill.any():
                        p_w = float(fill.sum() * self.pl_const_weight) if self.pl_const_weight >= 0.0 else float(wt_f[fill].sum())
                return b_cnt, p_w

            with ThreadPoolExecutor(max_workers=8) as ex:
                stats = list(ex.map(_stat_one, self.data_list))
            base_pts = sum(s[0] for s in stats)
            pl_w_sum = sum(s[1] for s in stats)
            kappa = compute_novel_weight_scale(
                base_pts, pl_w_sum, self.mass_tau, tag="SCPP_NOVEL_SCALE", verbose=(int(os.environ.get("RANK", "0")) == 0)
            )
            self.mass_kappa = kappa
            self.pl_weight_scale *= kappa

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
            return assemble_fast_nbmix_parts(sample_name, coord, color, normal, seg_base, pl_w, anchors, chosen, sup_weight=self.sup_weight_scale)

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
        if self.live_pl_state is not None and sample_name in self.live_pl_state:
            vp, vw = self.live_pl_state[sample_name]
            inv = self._get_inv(sample_name)
            pl = vp[inv].astype(np.int32)
            wt = vw[inv].astype(np.float32) * self.pl_weight_scale
            fill = (seg_base == self.bg_label) & (pl >= NUM_BASE) & (wt > 0.0)
            seg_base[fill] = pl[fill]
            pl_w[fill] = wt[fill]
        elif self._pl_dict is not None and sample_name in self._pl_dict:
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

        if self.chunk_reg_info is not None and sample_name in self.chunk_reg_info:
            rg_off, r_sp, v_sp = self.chunk_reg_info[sample_name]
            inv = self._get_inv(sample_name)
            reg_orig = (rg_off + r_sp[v_sp])[inv].astype(np.int32)
            if n_extra > 0:
                reg_orig = np.concatenate([reg_orig, np.full(n_extra, -1, dtype=np.int32)])
            sample["instance"] = reg_orig
        return sample


class ScanNetPPOnlineRegionMemory:
    """Dataset-invariant Online Region-Memory Bank for ScanNet++ (warmup-gated + 0.5*Fn_0 + 0.5*P_adapt_avg)."""

    def __init__(
        self,
        pack: dict,
        chunks: list,
        data_root: str,
        split_dir: str,
        cache_dir: str,
        k_shot: int,
        seed: int,
        device: torch.device,
    ):
        self.pack = pack
        self.chunks = list(chunks)
        self.device = device
        self.A = pack["A"].float().to(device)
        self.z_db_wh = F.normalize(pack["z_db_raw"].float().to(device) @ self.A, dim=-1)
        self.y_db = pack["y_db"].to(device)
        self.base_pools = [self.z_db_wh[self.y_db == b] for b in range(NUM_BASE)]

        # Build chunk_reg_info & concatenated Step-0 unwhitened region features H0_raw
        self.chunk_reg_info = {}
        self.rg_offs = [0]
        h0_l, sc_l, vox_l, val_l = [], [], [], []
        room_to_id = {}
        for ch in self.chunks:
            sc_p = pack["scenes"][ch]
            rm = chunk_to_room(ch)
            if rm not in room_to_id:
                room_to_id[rm] = len(room_to_id)
            nr = int(sc_p["h0_r"].shape[0])
            self.chunk_reg_info[ch] = (self.rg_offs[-1], sc_p["r_sp"], sc_p["v_sp"])
            h0_l.append(torch.from_numpy(sc_p["h0_r"].astype(np.float32)))
            sc_l.append(torch.full((nr,), room_to_id[rm], dtype=torch.long))
            vox_l.append(sc_p["r_vox"].astype(np.int64))
            val_l.append((sc_p["r_vox"] >= 4))
            self.rg_offs.append(self.rg_offs[-1] + nr)

        self.n_reg = self.rg_offs[-1]
        self.H0_raw = F.normalize(torch.cat(h0_l, dim=0), dim=-1)  # CPU float32 (N_reg, 192)
        self.sc_u = torch.cat(sc_l, dim=0).to(device)
        self.vox_np = np.concatenate(vox_l, axis=0)
        self.vox_t = torch.from_numpy(self.vox_np).to(device)
        self.val_np = np.concatenate(val_l, axis=0)
        self.val_t = torch.from_numpy(self.val_np).to(device)

        # Support region IDs for online adapted support prototypes
        cls2chunks = load_regis_support(data_root, k_shot, seed)
        chunk_root = os.path.join(data_root, split_dir)
        self.sup_reg_ids = []
        sup_mixed_0 = []
        for n_idx in range(NUM_NOVEL):
            r_ids = []
            vecs = []
            for orig_id, ch_name in cls2chunks[n_idx]:
                sc_p = pack["scenes"][ch_name]
                rg_off = self.chunk_reg_info[ch_name][0]
                npz = np.load(os.path.join(cache_dir, f"{ch_name}.npz"))
                raw_seg = np.load(os.path.join(chunk_root, ch_name, "segment.npy"))[:, 0].astype(np.int32)
                sp_full = sc_p["v_sp"][npz["inverse_idx"].astype(np.int32)]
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
                    z_sp = F.normalize(torch.from_numpy(sc_p["zs_raw"][pos_sp].astype(np.float32)).to(device) @ self.A, dim=-1)
                    vecs.append(z_sp)
                    pos_r = np.unique(sc_p["r_sp"][pos_sp])
                    r_ids.extend((rg_off + pos_r).tolist())
                    vecs.append(F.normalize(torch.from_numpy(sc_p["z_r"][pos_r].astype(np.float32)).to(device), dim=-1))
            self.sup_reg_ids.append(sorted(set(r_ids)))
            sup_mixed_0.append(torch.cat(vecs, dim=0))

        # Step-0 initial OAB+SR posterior Fn_0 (symmetric anchor!)
        Z_u0 = F.normalize(self.H0_raw.to(device) @ self.A, dim=-1)
        self.Fn_0, self.mass_0, self.T_cal = run_unified_osg_em_probs(
            Z_u0, self.val_t, self.vox_t, self.sc_u, self.base_pools, sup_mixed_0,
            z_db=self.z_db_wh, y_db=self.y_db, temp_mode="nll", n_em_rounds=2, k_knn=20, gamma=3.0, alpha=0.80, seed=42,
        )
        self.live_pl_state = self._decode_to_live_dict(self.Fn_0, self.mass_0)

        # Adapted online feature memory bank (warm-started with H0_raw -> 100%-complete hybrid graph!)
        self.H_mem = self.H0_raw.clone()
        self.seen_mask = torch.zeros(self.n_reg, dtype=torch.bool)
        self.adapt_fn_sum = None
        self.adapt_mass_sum = None
        self.n_evolves = 0
        self.r_base_all = np.concatenate([pack["scenes"][ch]["r_base"] for ch in self.chunks], axis=0)

    def _decode_to_live_dict(self, Fn: torch.Tensor, mass: torch.Tensor) -> dict:
        C_tot = NUM_BASE + NUM_NOVEL
        raw_c = Fn.argmax(dim=1).numpy()
        p_f = np.where(self.val_np & (raw_c >= NUM_BASE) & (raw_c < C_tot), raw_c - NUM_BASE, -1).astype(np.int32)
        nov_conf = (Fn[:, NUM_BASE:C_tot] * mass.unsqueeze(1)).numpy()
        w_f = np.zeros(p_f.shape[0], dtype=np.float32)
        fg = p_f >= 0
        if fg.any():
            w_f[fg] = np.clip(nov_conf[fg, p_f[fg]], 0.0, 1.0)
        cls_v = [int(self.vox_np[p_f == c].sum()) for c in range(NUM_NOVEL)]
        pos_v = [v for v in cls_v if v > 0]
        med_v = float(np.median(pos_v)) if pos_v else 0.0
        if med_v > 0:
            for c, v in enumerate(cls_v):
                if v > med_v:
                    w_f[p_f == c] *= float(np.sqrt(med_v / float(v)))

        out = {}
        for i, ch in enumerate(self.chunks):
            st, ed = self.rg_offs[i], self.rg_offs[i + 1]
            sc_p = self.pack["scenes"][ch]
            ridx = sc_p["r_sp"][sc_p["v_sp"]]
            vp = p_f[st:ed][ridx]
            vw = w_f[st:ed][ridx]
            v_pl = np.where((vp >= 0) & (vw > 0.0), vp + NUM_BASE, -1).astype(np.int8)
            v_wt = np.where((vp >= 0) & (vw > 0.0), vw, 0.0).astype(np.float16)
            out[ch] = (v_pl, v_wt)
        return out

    @torch.no_grad()
    def observe_batch(self, con_d0: torch.Tensor, con_d2: torch.Tensor, reg_ids: torch.Tensor, orig_mask: torch.Tensor):
        """Harvests normalized 192-d region embeddings for free during training forward pass."""
        m = (orig_mask == 1) & (reg_ids >= 0) & (reg_ids < self.n_reg)
        if not m.any():
            return
        r_sel = reg_ids[m].long()
        f192 = F.normalize(
            torch.cat([F.normalize(con_d0[m].float(), dim=-1), F.normalize(con_d2[m].float(), dim=-1)], dim=-1),
            dim=-1,
        )
        uniq_r, inv_r, cnt_r = torch.unique(r_sel, return_inverse=True, return_counts=True)
        keep = cnt_r >= 4
        if not keep.any():
            return
        r_sum = torch.zeros((uniq_r.shape[0], 192), device=f192.device, dtype=torch.float32)
        r_sum.index_add_(0, inv_r, f192)
        r_mean = F.normalize(r_sum[keep], dim=-1).cpu()
        u_keep = uniq_r[keep].cpu()
        self.H_mem[u_keep] = r_mean
        self.seen_mask[u_keep] = True

    def evolve(self, epoch_tag: int) -> dict:
        """Evolves graph in ~3s using 100%-complete hybrid H_mem + symmetric 0.5*Fn_0 + 0.5*P_adapt_avg anchor."""
        t0 = time.time()
        cov = float(self.seen_mask.float().mean().item())
        with torch.no_grad():
            Z_ad = F.normalize(self.H_mem.to(self.device), dim=-1)
            base_pools_ad = []
            z_db_ad_l, y_db_ad_l = [], []
            for b in range(NUM_BASE):
                idx_b = np.nonzero(self.r_base_all == b)[0]
                tb = Z_ad[torch.from_numpy(idx_b).to(self.device)]
                base_pools_ad.append(tb)
                z_db_ad_l.append(tb)
                y_db_ad_l.append(torch.full((tb.shape[0],), b, dtype=torch.long, device=self.device))
            z_db_ad = torch.cat(z_db_ad_l, dim=0)
            y_db_ad = torch.cat(y_db_ad_l, dim=0)
            sup_pools_ad = [Z_ad[torch.tensor(rids, dtype=torch.long, device=self.device)] for rids in self.sup_reg_ids]

        Fn_ad, mass_ad, T_ad = run_unified_osg_em_probs(
            Z_ad, self.val_t, self.vox_t, self.sc_u, base_pools_ad, sup_pools_ad,
            z_db=z_db_ad, y_db=y_db_ad, temp_mode="nll", n_em_rounds=2, k_knn=20, gamma=3.0, alpha=0.80, seed=42 + epoch_tag,
        )
        self.n_evolves += 1
        if self.adapt_fn_sum is None:
            self.adapt_fn_sum = Fn_ad.clone()
            self.adapt_mass_sum = mass_ad.clone()
        else:
            self.adapt_fn_sum += Fn_ad
            self.adapt_mass_sum += mass_ad

        # Dataset-invariant symmetric anchor: Step-0 Fn_0 ALWAYS keeps 50% weight vs cumulative adapted average!
        Fn_cur = 0.5 * self.Fn_0 + 0.5 * (self.adapt_fn_sum / float(self.n_evolves))
        mass_cur = 0.5 * self.mass_0 + 0.5 * (self.adapt_mass_sum / float(self.n_evolves))
        new_live = self._decode_to_live_dict(Fn_cur, mass_cur)
        self.live_pl_state.clear()
        self.live_pl_state.update(new_live)

        dt = time.time() - t0
        n_act = sum(int((v[0] >= NUM_BASE).sum()) for v in self.live_pl_state.values())
        info = dict(epoch=epoch_tag, cov=round(cov, 3), T_ad=round(float(T_ad), 2), active_vox=n_act, sec=round(dt, 2))
        print(f"  [ONLINE_EVOLVE ep={epoch_tag}] cov={cov*100:.1f}% T_ad={T_ad:.1f} act_vox={n_act:,} ({dt:.2f}s)", flush=True)
        return info


def build_regis_model(ckpt_path: str, use_cross_dec2: bool, device: torch.device, enable_flash: bool = True) -> nn.Module:
    model_cfg = dict(
        type="RegisTrainSegmentor",
        num_base_classes=NUM_BASE,
        num_novel_classes=NUM_NOVEL,
        backbone_out_channels=64,
        cross_layers=(2,) if use_cross_dec2 else (),
        cross_dims=(128,) if use_cross_dec2 else (),
        cross_dim=64,
        cross_zero_head=bool(use_cross_dec2),
        base_cross=bool(use_cross_dec2),
        return_con_feats=bool(use_cross_dec2),
        con_proj_dim=0,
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
    ap.add_argument("--mode", required=True, choices=["support_only", "static_oab_sr", "full_online_mem"])
    ap.add_argument("--data-root", default="/data01/jh/data/ScanNetpp")
    ap.add_argument("--split-dir", default="train_grid1mm_chunk6x6_stride3x3")
    ap.add_argument("--ckpt", default="/data01/jh/code/GFS-VL/exp/scannetpp/ptv3_bk/model/model_best.pth")
    ap.add_argument("--cache-dir", default="/data01/jh/exp/20261213_gfs_std_scpp/cache")
    ap.add_argument("--pack-path", default="/data01/jh/exp/20261213_gfs_std_scpp/packs/scpp_semgeom_t65.pt")
    ap.add_argument("--pl-dir", default="/data01/jh/exp/20261213_gfs_std_scpp/pl_5s_regis1_oab_sr")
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
    ap.add_argument("--cross-mode", default="none", choices=["none", "m5", "gd_route", "gd_rescoarse", "proto_128", "proto_192"])
    ap.add_argument("--proto-meta", default="", help="Path to offline .meta.pt containing whitening A and prototypes W_fin")
    ap.add_argument("--proto-shared-gate", action="store_true", help="Share a single zero-init gate for base & novel in proto_* mode")
    ap.add_argument("--alpha-coarse", type=float, default=0.25)
    ap.add_argument("--mass-tau", type=float, default=0.0)
    ap.add_argument("--mass-mode", default="pl_only", choices=["pl_only", "unified", "cls_mono"])
    ap.add_argument("--cls-alpha", type=float, default=0.5)
    ap.add_argument("--max-kappa", type=float, default=-1.0)
    ap.add_argument("--reg-consist", type=float, default=0.25)
    ap.add_argument("--evolve-every", type=int, default=4)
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

    use_cross = args.mode == "full_online_mem"
    use_gd_cross = (args.cross_mode != "none") and (not use_cross)
    use_online = args.mode == "full_online_mem"
    eff_reg_consist = args.reg_consist if use_online else 0.0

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
        model = build_regis_model(args.ckpt, use_cross_dec2=use_cross, device=device, enable_flash=(not args.no_flash))
        if use_gd_cross:
            model = DualScaleResidualWrapper(
                model, NUM_BASE, NUM_NOVEL, cross_mode=args.cross_mode,
                proto_meta_path=args.proto_meta, shared_gate=args.proto_shared_gate,
            ).to(device)
            if rank == 0:
                print(f"[CROSS_SCPP] Enabled DualScaleResidualWrapper mode={args.cross_mode} alpha_coarse={args.alpha_coarse} proto_meta={args.proto_meta or 'NONE'}", flush=True)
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

    online_mem = None
    live_pl_state = None
    chunk_reg_info = None
    if use_online:
        pack = torch.load(args.pack_path, map_location="cpu", weights_only=False)
        chunks = sorted(pack["scenes"].keys())
        online_mem = ScanNetPPOnlineRegionMemory(
            pack, chunks, args.data_root, args.split_dir, args.cache_dir, args.k_shot, args.regis_seed, device,
        )
        live_pl_state = online_mem.live_pl_state
        chunk_reg_info = online_mem.chunk_reg_info

    use_fast_ram = bool(args.ram_1cm_dir and os.path.isdir(args.ram_1cm_dir) and args.gpu_aug and not use_online)
    train_ds = ScanNetPPPure3DTrainDataset(
        pl_dir="" if args.mode == "support_only" else ("" if use_online else ("" if args.pl_file else args.pl_dir)),
        pl_file="" if args.mode == "support_only" else ("" if use_online else args.pl_file),
        ram_1cm_dir=args.ram_1cm_dir if use_fast_ram else "",
        pl_weight_scale=args.pl_weight_scale,
        pl_const_weight=args.pl_const_weight,
        mass_tau=args.mass_tau,
        mass_mode=args.mass_mode,
        cls_alpha=args.cls_alpha,
        max_kappa=args.max_kappa,
        live_pl_state=live_pl_state,
        cache_dir=args.cache_dir,
        chunk_reg_info=chunk_reg_info,
        split=args.split_dir,
        data_root=args.data_root,
        transform=[] if args.gpu_aug else build_official_train_transform(with_instance=use_online),
        test_mode=False,
        nb_mix_blks=3,
        k_shot=args.k_shot,
        seed=args.regis_seed,
    )
    # Pre-warm support instance RAM cache (and inverse_idx cache if online) once before fork for CoW sharing
    if not use_fast_ram:
        for _nc in train_ds.novel_classes:
            train_ds._get_instances_from_class(_nc)
    if use_online and chunk_reg_info is not None:
        for _ch in chunk_reg_info:
            train_ds._get_inv(_ch)
    train_sampler = None
    train_loader = None
    if not use_fast_ram:
        if is_ddp:
            train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True)
        # Static modes can safely keep persistent workers; online mode forks per epoch to see updated live_pl_state.
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=args.num_workers,
            pin_memory=(not args.gpu_aug),
            collate_fn=identity_collate if args.gpu_aug else point_collate_fn,
            drop_last=True,
            persistent_workers=(args.num_workers > 0 and not use_online),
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

    model = build_regis_model(args.ckpt, use_cross_dec2=use_cross, device=device, enable_flash=(not args.no_flash))
    if use_gd_cross:
        if args.cross_mode in ("proto_128", "proto_192"):
            assert args.proto_meta and os.path.isfile(args.proto_meta), f"--proto-meta required for {args.cross_mode}"
        model = DualScaleResidualWrapper(
            model, NUM_BASE, NUM_NOVEL, cross_mode=args.cross_mode,
            proto_meta_path=args.proto_meta, shared_gate=args.proto_shared_gate,
        ).to(device)
        if rank == 0:
            print(f"[CROSS_SCPP] Enabled DualScaleResidualWrapper mode={args.cross_mode} alpha_coarse={args.alpha_coarse} proto_meta={args.proto_meta or 'NONE'} shared_gate={args.proto_shared_gate}", flush=True)
    if is_ddp:
        model = DDP(model, device_ids=[device.index], find_unused_parameters=False)
    raw_m = model.module if is_ddp else model

    # Exact official GFS-VL optimizer grouping (Adam: backbone 0.0007, cross 0.001, head 0.007)
    bk_params, cross_params, head_params = [], [], []
    for name, p in raw_m.named_parameters():
        if not p.requires_grad:
            continue
        if "backbone" in name:
            bk_params.append(p)
        elif any(k in name for k in ("cross_", "base_cross_head", "novel_cross_head", "proto_")):
            cross_params.append(p)
        else:
            head_params.append(p)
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
    evolve_logs = []
    first_step_logged = False
    for ep in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        ep_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        ep_loss_c_t = torch.zeros((), device=device, dtype=torch.float32)
        ep_gnorm_t = torch.zeros((), device=device, dtype=torch.float32)
        ep1_bw_t = torch.zeros((), device=device, dtype=torch.float32)
        ep1_sw_t = torch.zeros((), device=device, dtype=torch.float32)
        ep1_pw_t = torch.zeros((), device=device, dtype=torch.float32)
        n_opt_steps = 0
        last_diag = {}
        n_batches = 0
        t_ep = time.time()
        eff_alpha_c = args.alpha_coarse if (use_gd_cross and args.cross_mode == "gd_rescoarse") else 0.0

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
                        batch, device=device, grid_size=0.02, point_max=102400, with_instance=use_online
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
                if use_gd_cross:
                    out = model(batch, target=target, tw=pw, valid=valid)
                    loss, l_main_t, l_c_t = compute_stage2_loss(out, target, pw, valid, alpha_coarse=eff_alpha_c)
                    for dk in ("mean_rho", "dz2_rms", "z0_rms", "gate_b", "gate_n"):
                        if dk in out:
                            last_diag[dk] = out[dk]
                else:
                    out = model(batch)
                    loss, l_main_t, l_c_t = compute_stage2_loss(out, target, pw, valid, alpha_coarse=0.0)

                if use_online and "con_dec0" in out and "con_dec2" in out and "instance" in batch:
                    con_d0 = out["con_dec0"]
                    con_d2 = out["con_dec2"]
                    reg_ids = batch["instance"].long()
                    orig_m = batch["mask"].long()
                    online_mem.observe_batch(con_d0.detach(), con_d2.detach(), reg_ids, orig_m)
                    if eff_reg_consist > 0.0:
                        m_rc = (orig_m == 1) & (target >= NUM_BASE) & (pw > 0.0) & (reg_ids >= 0)
                        if int(m_rc.sum().item()) >= 16:
                            r_sel = reg_ids[m_rc]
                            uniq_r, inv_r, cnt_r = torch.unique(r_sel, return_inverse=True, return_counts=True)
                            f_sel = F.normalize(
                                torch.cat([F.normalize(con_d0[m_rc].float(), dim=-1), F.normalize(con_d2[m_rc].float(), dim=-1)], dim=-1),
                                dim=-1,
                            )
                            r_sum = torch.zeros((uniq_r.shape[0], 192), device=device, dtype=torch.float32)
                            r_sum.index_add_(0, inv_r, f_sel.detach())
                            r_mean = F.normalize(r_sum / cnt_r.float().clamp_min(1.0).unsqueeze(1), dim=-1)
                            multi_r = cnt_r[inv_r] >= 4
                            if multi_r.any():
                                w_rc = pw[m_rc][multi_r]
                                loss_rc = (((1.0 - (f_sel[multi_r] * r_mean[inv_r[multi_r]]).sum(dim=-1)) * w_rc).sum() / w_rc.sum().clamp_min(1e-6))
                                loss = loss + eff_reg_consist * loss_rc

            scaler.scale(loss / float(args.grad_accum)).backward()
            ep_loss_t += l_main_t
            ep_loss_c_t += l_c_t
            n_batches += 1

            if it % args.grad_accum == 0 or it == n_tot_b:
                scaler.unscale_(opt)
                gn_t = compute_grad_norm_gpu(raw_m)
                ep_gnorm_t += gn_t
                n_opt_steps += 1
                scaler.step(opt)
                scaler.update()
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
        if rank == 0:
            ep_loss = float(ep_loss_t.item())
            ep_loss_c = float(ep_loss_c_t.item())
            ep_gnorm = float(ep_gnorm_t.item())
            extra = ""
            if use_gd_cross:
                def _val(v, dflt):
                    return float(v.item()) if torch.is_tensor(v) else float(v) if v is not None else dflt
                extra = (
                    f" lc={ep_loss_c/max(n_batches,1):.4f}"
                    f" rho={_val(last_diag.get('mean_rho', None), 1.0):.3f}"
                    f" dz2/z0={_val(last_diag.get('dz2_rms', None), 0.0):.2f}/{_val(last_diag.get('z0_rms', None), 0.0):.2f}"
                )
                if "gate_b" in last_diag or "gate_n" in last_diag:
                    extra += f" g={_val(last_diag.get('gate_b', None), 0.0):.3f}/{_val(last_diag.get('gate_n', None), 0.0):.3f}"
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

        if use_online and ep < args.epochs and ep >= args.evolve_every and ep % args.evolve_every == 0:
            evolve_logs.append(online_mem.evolve(ep))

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
    if online_mem is not None:
        del online_mem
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
        payload = dict(args=vars(args), final=res_final, eval_history=eval_history, evolve_logs=evolve_logs, total_sec=round(time.time() - t0, 1))
        if z0_diag is not None:
            payload["z0_only_diag"] = z0_diag
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[SAVED] {args.out_json} (total={time.time()-t0:.1f}s)", flush=True)
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
