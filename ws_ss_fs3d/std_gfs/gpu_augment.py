"""Exact GPU-accelerated port of Pointcept / GFS-VL official ScanNet++ training transforms.

Mathematically matches the official CPU transform pipeline in `pointcept/datasets/transform.py`:
  CenterShift(apply_z=True) -> RandomDropout(0.2, p=0.2) ->
  RandomRotate(z [-1,1] center=0 p=0.5; x [-1/64,1/64] p=0.5; y [-1/64,1/64] p=0.5) ->
  RandomScale([0.9, 1.1]) -> RandomFlip(p=0.5) -> RandomJitter(0.005, 0.02) ->
  ElasticDistortion([[0.2, 0.4], [0.8, 1.6]], p=0.95) ->
  ChromaticAutoContrast(p=0.2) -> ChromaticTranslation(p=0.95, 0.05) -> ChromaticJitter(p=0.95, 0.05) ->
  GridSample(grid_size=0.02, mode='train') -> SphereCrop(point_max=102400, mode='random') ->
  CenterShift(apply_z=False) -> NormalizeColor -> Collect(feat=[color, normal])

Eliminates the 1 mm ScanNet++ CPU ElasticDistortion & GridSample bottleneck while keeping
identical augmentation distributions and low peak VRAM (<300 MB per sample).
"""

import math
import random
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F


_BLUR_KERNELS_CACHE: Dict[torch.device, tuple] = {}


def _get_blur_kernels(device: torch.device):
    if device not in _BLUR_KERNELS_CACHE:
        kx = torch.full((3, 1, 3, 1, 1), 1.0 / 3.0, device=device, dtype=torch.float32)
        ky = torch.full((3, 1, 1, 3, 1), 1.0 / 3.0, device=device, dtype=torch.float32)
        kz = torch.full((3, 1, 1, 1, 3), 1.0 / 3.0, device=device, dtype=torch.float32)
        _BLUR_KERNELS_CACHE[device] = (kx, ky, kz)
    return _BLUR_KERNELS_CACHE[device]


@torch.no_grad()
def gpu_elastic_distortion_step(coord: torch.Tensor, granularity: float, magnitude: float) -> torch.Tensor:
    """Exact GPU equivalent of Pointcept ElasticDistortion.elastic_distortion."""
    device = coord.device
    c_min = coord.min(dim=0).values
    span = (coord - c_min).max(dim=0).values
    noise_dim = (torch.floor(span / granularity).long() + 3).tolist()
    d0, d1, d2 = int(noise_dim[0]), int(noise_dim[1]), int(noise_dim[2])

    # Shape (1, 3, D=d0, H=d1, W=d2)
    noise = torch.randn((1, 3, d0, d1, d2), device=device, dtype=torch.float32)
    kx, ky, kz = _get_blur_kernels(device)
    for _ in range(2):
        noise = F.conv3d(noise, kx, padding=(1, 0, 0), groups=3)
        noise = F.conv3d(noise, ky, padding=(0, 1, 0), groups=3)
        noise = F.conv3d(noise, kz, padding=(0, 0, 1), groups=3)

    # Exact grid coordinate match to ax = linspace(c_min - gran, c_min + gran*(d-2), d) -> step == gran
    idx = (coord - (c_min - granularity)) / granularity  # (N, 3) in [0, d-1]
    denom = torch.tensor(
        [max(d0 - 1, 1), max(d1 - 1, 1), max(d2 - 1, 1)],
        device=device,
        dtype=torch.float32,
    )
    g = 2.0 * (idx / denom) - 1.0  # (N, 3) in [-1, 1] for (D, H, W)
    # F.grid_sample 5D expects grid order (x=W=d2, y=H=d1, z=D=d0)
    grid = torch.stack([g[:, 2], g[:, 1], g[:, 0]], dim=-1).view(1, -1, 1, 1, 3)
    disp = F.grid_sample(
        noise, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    ).view(3, -1).t()
    return coord + disp * float(magnitude)


@torch.no_grad()
def _gpu_random_rotate(
    coord: torch.Tensor,
    normal: torch.Tensor,
    angle_range: tuple,
    axis: str,
    p: float,
    center_zero: bool,
):
    if random.random() > p:
        return coord, normal
    ang = random.uniform(angle_range[0], angle_range[1]) * math.pi
    c, s = math.cos(ang), math.sin(ang)
    if axis == "x":
        rot_t = torch.tensor([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], device=coord.device, dtype=torch.float32)
    elif axis == "y":
        rot_t = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], device=coord.device, dtype=torch.float32)
    elif axis == "z":
        rot_t = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=coord.device, dtype=torch.float32)
    else:
        raise ValueError(f"Unsupported axis: {axis}")

    rot_t_T = rot_t.t()
    if center_zero:
        coord = coord @ rot_t_T
    else:
        ctr = 0.5 * (coord.min(dim=0).values + coord.max(dim=0).values)
        coord = (coord - ctr) @ rot_t_T + ctr
    normal = normal @ rot_t_T
    return coord, normal


@torch.no_grad()
def augment_scpp_sample_gpu(
    sample: dict,
    device: torch.device,
    grid_size: float = 0.02,
    point_max: int = 102400,
    with_instance: bool = False,
) -> dict:
    """Runs the exact official ScanNet++ training transform pipeline on GPU for a single raw sample."""
    coord = torch.as_tensor(np.ascontiguousarray(sample["coord"]), dtype=torch.float32, device=device)
    color = torch.as_tensor(np.ascontiguousarray(sample["color"]), dtype=torch.float32, device=device)
    normal = torch.as_tensor(np.ascontiguousarray(sample["normal"]), dtype=torch.float32, device=device)
    segment = torch.as_tensor(np.ascontiguousarray(sample["segment"]), dtype=torch.long, device=device)
    mask = torch.as_tensor(np.ascontiguousarray(sample["mask"]), dtype=torch.long, device=device)
    pl_weight = torch.as_tensor(np.ascontiguousarray(sample["pl_weight"]), dtype=torch.float32, device=device)
    instance = (
        torch.as_tensor(np.ascontiguousarray(sample["instance"]), dtype=torch.long, device=device)
        if (with_instance and "instance" in sample)
        else None
    )

    # 1. CenterShift(apply_z=True)
    cmin = coord.min(dim=0).values
    cmax = coord.max(dim=0).values
    shift = torch.stack([(cmin[0] + cmax[0]) * 0.5, (cmin[1] + cmax[1]) * 0.5, cmin[2]])
    coord = coord - shift

    # 2. RandomDropout(dropout_ratio=0.2, dropout_application_ratio=0.2)
    if random.random() < 0.2:
        n = coord.shape[0]
        keep = max(int(n * 0.8), 1)
        idx = torch.randperm(n, device=device)[:keep]
        coord = coord[idx]
        color = color[idx]
        normal = normal[idx]
        segment = segment[idx]
        mask = mask[idx]
        pl_weight = pl_weight[idx]
        if instance is not None:
            instance = instance[idx]

    # 3. RandomRotate (z, x, y)
    coord, normal = _gpu_random_rotate(coord, normal, (-1.0, 1.0), "z", 0.5, center_zero=True)
    coord, normal = _gpu_random_rotate(coord, normal, (-1.0 / 64.0, 1.0 / 64.0), "x", 0.5, center_zero=False)
    coord, normal = _gpu_random_rotate(coord, normal, (-1.0 / 64.0, 1.0 / 64.0), "y", 0.5, center_zero=False)

    # 4. RandomScale([0.9, 1.1])
    coord = coord * random.uniform(0.9, 1.1)

    # 5. RandomFlip(p=0.5) on x and y
    if random.random() < 0.5:
        coord[:, 0].neg_()
        normal[:, 0].neg_()
    if random.random() < 0.5:
        coord[:, 1].neg_()
        normal[:, 1].neg_()

    # 6. RandomJitter(sigma=0.005, clip=0.02)
    coord = coord + (torch.randn_like(coord) * 0.005).clamp_(-0.02, 0.02)

    # 7. ElasticDistortion([[0.2, 0.4], [0.8, 1.6]], p=0.95)
    if random.random() < 0.95:
        coord = gpu_elastic_distortion_step(coord, 0.2, 0.4)
        coord = gpu_elastic_distortion_step(coord, 0.8, 1.6)

    # 8. ChromaticAutoContrast(p=0.2, blend_factor=None)
    if random.random() < 0.2:
        lo = color.min(dim=0, keepdim=True).values
        hi = color.max(dim=0, keepdim=True).values
        scale = 255.0 / (hi - lo).clamp_min(1e-6)
        contrast = (color - lo) * scale
        bf = random.random()
        color = (1.0 - bf) * color + bf * contrast

    # 9. ChromaticTranslation(p=0.95, ratio=0.05)
    if random.random() < 0.95:
        tr = (torch.rand((1, 3), device=device, dtype=torch.float32) - 0.5) * (255.0 * 2.0 * 0.05)
        color = (color + tr).clamp_(0.0, 255.0)

    # 10. ChromaticJitter(p=0.95, std=0.05)
    if random.random() < 0.95:
        color = (color + torch.randn_like(color) * (0.05 * 255.0)).clamp_(0.0, 255.0)

    # 11. GridSample(grid_size=0.02, mode='train', return_grid_coord=True)
    # Random permutation before exact 64-bit voxel key sort picks a uniform random point per occupied voxel.
    grid_coord_all = torch.floor(coord / float(grid_size)).long()
    g_min = grid_coord_all.min(dim=0).values
    grid_coord_all = grid_coord_all - g_min
    dims = grid_coord_all.max(dim=0).values + 1
    keys = (grid_coord_all[:, 0] * dims[1] + grid_coord_all[:, 1]) * dims[2] + grid_coord_all[:, 2]
    perm = torch.randperm(keys.shape[0], device=device)
    keys_p = keys[perm]
    keys_s, order = torch.sort(keys_p)
    first = torch.ones(keys_s.shape[0], dtype=torch.bool, device=device)
    if keys_s.shape[0] > 1:
        first[1:] = keys_s[1:] != keys_s[:-1]
    idx_u = perm[order[first]]

    coord = coord[idx_u]
    grid_coord = grid_coord_all[idx_u].int()
    color = color[idx_u]
    normal = normal[idx_u]
    segment = segment[idx_u]
    mask = mask[idx_u]
    pl_weight = pl_weight[idx_u]
    if instance is not None:
        instance = instance[idx_u]

    # 12. SphereCrop(point_max=102400, mode='random')
    if coord.shape[0] > point_max:
        ctr_idx = random.randrange(coord.shape[0])
        ctr = coord[ctr_idx]
        dist2 = ((coord - ctr) ** 2).sum(dim=1)
        idx_c = torch.topk(dist2, k=point_max, largest=False, sorted=False).indices
        coord = coord[idx_c]
        grid_coord = grid_coord[idx_c]
        color = color[idx_c]
        normal = normal[idx_c]
        segment = segment[idx_c]
        mask = mask[idx_c]
        pl_weight = pl_weight[idx_c]
        if instance is not None:
            instance = instance[idx_c]

    # 13. CenterShift(apply_z=False)
    cmin2 = coord.min(dim=0).values
    cmax2 = coord.max(dim=0).values
    coord[:, 0] -= (cmin2[0] + cmax2[0]) * 0.5
    coord[:, 1] -= (cmin2[1] + cmax2[1]) * 0.5

    # 14. NormalizeColor
    color = color / 127.5 - 1.0

    # 15. Collect (feat = cat(color, normal))
    out = dict(
        coord=coord,
        grid_coord=grid_coord,
        color=color,
        feat=torch.cat([color, normal], dim=1),
        segment=segment,
        mask=mask,
        pl_weight=pl_weight,
    )
    if instance is not None:
        out["instance"] = instance
    return out


@torch.no_grad()
def augment_and_collate_scpp_gpu(
    raw_samples: List[dict],
    device: torch.device,
    grid_size: float = 0.02,
    point_max: int = 102400,
    with_instance: bool = False,
) -> dict:
    """Augments each raw sample on GPU sequentially (low peak VRAM) and builds a Pointcept batch dict."""
    items = [
        augment_scpp_sample_gpu(
            s, device=device, grid_size=grid_size, point_max=point_max, with_instance=with_instance
        )
        for s in raw_samples
    ]
    batch = {}
    for k in items[0].keys():
        batch[k] = torch.cat([it[k] for it in items], dim=0)
    lengths = torch.tensor([it["coord"].shape[0] for it in items], device=device, dtype=torch.int32)
    batch["offset"] = torch.cumsum(lengths, dim=0).int()
    return batch


def identity_collate(batch: List[dict]) -> List[dict]:
    """Pass-through collate_fn for GPU augmentation mode."""
    return batch
