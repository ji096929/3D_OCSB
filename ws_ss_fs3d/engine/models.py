"""Full-backbone PTv3 wrapper, cosine classification head, and full-resolution evaluator."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ws_ss_fs3d.core.eval import FullResCumulEvaluator
from ws_ss_fs3d.core.aug3d import base_voxelize_and_crop, apply_weak_3d_aug
from ws_ss_fs3d.data.datasets import to_batch


class BalancedCosineHead(nn.Module):
    """L2-normalized cosine classifier (class 0 = BG, classes 1..N = novel)."""

    def __init__(self, dim: int, num_classes: int, scale: float = 12.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, dim) * 0.02)
        self.bias = nn.Parameter(torch.zeros(num_classes))
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = F.normalize(x, dim=-1)
        wn = F.normalize(self.weight, dim=-1)
        return self.scale * (xn @ wn.T) + self.bias


class PTv3TrainHooks:
    """Differentiable forward hooks capturing dec0 (64d) and/or upsampled dec2 (128d) with gradients intact."""

    def __init__(self, backbone: nn.Module, layer: str = "dec0"):
        self.layer = layer
        self.buf = {}
        self.handles = []
        if layer in ("dec2", "dec0_dec2"):
            self.handles.append(backbone.dec.dec2.register_forward_hook(self._hook("dec2")))
            self.handles.append(backbone.dec.dec1.register_forward_hook(self._hook("dec1")))
        if layer in ("dec0", "dec0_dec2"):
            self.handles.append(backbone.dec.dec0.register_forward_hook(self._hook("dec0")))

    def _hook(self, name: str):
        def fn(module, inp, out):
            self.buf[name + "_feat"] = out.feat
            if "pooling_inverse" in out.keys():
                self.buf[name + "_inv"] = out["pooling_inverse"].detach()
        return fn

    def get_dec0(self) -> torch.Tensor:
        dec0 = self.buf["dec0_feat"]
        self.buf.clear()
        return dec0

    def get_dec2(self) -> torch.Tensor:
        dec2 = self.buf["dec2_feat"]
        dec2_up = dec2[self.buf["dec2_inv"]][self.buf["dec1_inv"]]
        self.buf.clear()
        return dec2_up

    def get_dec0_dec2(self) -> tuple:
        dec0 = self.buf["dec0_feat"]
        dec2 = self.buf["dec2_feat"]
        dec2_up = dec2[self.buf["dec2_inv"]][self.buf["dec1_inv"]]
        self.buf.clear()
        return dec0, dec2_up

    def close(self):
        for h in self.handles:
            h.remove()


class FullBackbonePTv3(nn.Module):
    LAYER_DIMS = {"dec0": 64, "dec2": 128, "dec0_dec2": 192}

    def __init__(self, backbone: nn.Module, num_novel: int, layer: str = "dec0", num_base: int = 0, vlm_dim: int = 0):
        super().__init__()
        assert layer in self.LAYER_DIMS, f"Unsupported layer: {layer}"
        self.layer = layer
        self.feat_dim = self.LAYER_DIMS[layer]
        self.num_base = int(num_base)
        self.num_novel = int(num_novel)
        self.backbone = backbone
        self.hooks = PTv3TrainHooks(backbone, layer=layer)
        head_classes = (self.num_base + self.num_novel) if self.num_base > 0 else (self.num_novel + 1)
        self.head = BalancedCosineHead(self.feat_dim, head_classes, scale=12.0)
        if vlm_dim > 0:
            self.vlm_proj = nn.Sequential(
                nn.Linear(self.feat_dim, vlm_dim),
                nn.LayerNorm(vlm_dim),
                nn.GELU(),
                nn.Linear(vlm_dim, vlm_dim, bias=False),
            )
        else:
            self.vlm_proj = None

    def extract_feat(self, batch: dict) -> torch.Tensor:
        _ = self.backbone(batch)
        if self.layer == "dec0":
            return F.normalize(self.hooks.get_dec0(), dim=-1)
        if self.layer == "dec2":
            return F.normalize(self.hooks.get_dec2(), dim=-1)
        dec0, dec2 = self.hooks.get_dec0_dec2()
        return F.normalize(torch.cat([F.normalize(dec0, dim=-1), F.normalize(dec2, dim=-1)], dim=-1), dim=-1)

    def marginalize_to_novel(self, lg_joint: torch.Tensor) -> torch.Tensor:
        if self.num_base <= 0:
            return lg_joint
        return torch.cat([torch.logsumexp(lg_joint[:, :self.num_base], dim=-1, keepdim=True), lg_joint[:, self.num_base:]], dim=-1)

    def forward_joint(self, batch: dict) -> tuple:
        feat = self.extract_feat(batch)
        return self.head(feat), feat

    def forward(self, batch: dict) -> torch.Tensor:
        return self.marginalize_to_novel(self.head(self.extract_feat(batch)))


@torch.no_grad()
def init_head_from_support(
    model: FullBackbonePTv3,
    sup_scenes: list,
    num_novel: int,
    device: torch.device,
    rng,
    p_base: torch.Tensor = None,
):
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
    if model.num_base > 0:
        if p_base is not None and p_base.shape[0] == model.num_base:
            model.head.weight[:model.num_base] = F.normalize(p_base.to(device), dim=-1)
        for c in range(1, num_novel + 1):
            if cnts[c] > 0:
                model.head.weight[model.num_base + c - 1] = F.normalize(sums[c] / cnts[c], dim=-1)
        model.head.bias.zero_()
    else:
        for c in range(num_novel + 1):
            if cnts[c] > 0:
                model.head.weight[c] = F.normalize(sums[c] / cnts[c], dim=-1)
        model.head.bias[0] = 0.5


@torch.no_grad()
def evaluate_full_res(model: FullBackbonePTv3, val_cache: list, novel_names: list, device: torch.device) -> dict:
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
