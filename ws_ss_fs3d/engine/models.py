"""Full-backbone PTv3 wrapper, cosine classification head, and full-resolution evaluator."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ws_ss_fs3d.core.eval import FullResCumulEvaluator, FullResGeneralizedEvaluator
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
    """Differentiable forward hooks capturing dec0 (64d), upsampled dec2 (128d), and optional dec3 (256d) room context."""

    def __init__(self, backbone: nn.Module, layer: str = "dec0", capture_ctx: bool = False):
        self.layer = layer
        self.capture_ctx = bool(capture_ctx and hasattr(backbone.dec, "dec3"))
        self.buf = {}
        self.handles = []
        if self.capture_ctx:
            self.handles.append(backbone.dec.dec3.register_forward_hook(self._hook("dec3")))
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

    def get_dec0_dec2_ctx(self) -> tuple:
        dec0 = self.buf["dec0_feat"]
        d1_inv = self.buf["dec1_inv"]
        d2_inv = self.buf["dec2_inv"]
        dec2_up = self.buf["dec2_feat"][d2_inv][d1_inv]
        dec3_up = self.buf["dec3_feat"][self.buf["dec3_inv"]][d2_inv][d1_inv] if "dec3_feat" in self.buf else None
        self.buf.clear()
        return dec0, dec2_up, dec3_up

    def close(self):
        for h in self.handles:
            h.remove()


class FullBackbonePTv3(nn.Module):
    LAYER_DIMS = {"dec0": 64, "dec2": 128, "dec0_dec2": 192}

    def __init__(self, backbone: nn.Module, num_novel: int, layer: str = "dec0", num_base: int = 0, vlm_dim: int = 0, dual_head: bool = False):
        super().__init__()
        assert layer in self.LAYER_DIMS, f"Unsupported layer: {layer}"
        self.layer = layer
        self.feat_dim = self.LAYER_DIMS[layer]
        self.num_base = int(num_base)
        self.num_novel = int(num_novel)
        self.dual_head = bool(dual_head and vlm_dim > 0)
        self.backbone = backbone
        self.hooks = PTv3TrainHooks(backbone, layer=layer, capture_ctx=(self.dual_head and layer == "dec0_dec2"))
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
        if self.dual_head:
            self.vlm_ctx_proj = nn.Sequential(
                nn.Linear(256, vlm_dim),
                nn.LayerNorm(vlm_dim),
                nn.GELU(),
                nn.Linear(vlm_dim, vlm_dim, bias=False),
            )
            nn.init.zeros_(self.vlm_ctx_proj[-1].weight)
            self.register_buffer("sem_text", torch.zeros(head_classes, vlm_dim))
            self.sem_delta = nn.Parameter(torch.zeros(head_classes, vlm_dim))
            self.sem_scale = nn.Parameter(torch.full((head_classes,), 8.0))
        else:
            self.vlm_ctx_proj = None
            self.sem_text = None
            self.sem_delta = None
            self.sem_scale = None

    def head_parameters(self) -> list:
        params = list(self.head.parameters())
        if self.vlm_proj is not None:
            params.extend(list(self.vlm_proj.parameters()))
        if self.vlm_ctx_proj is not None:
            params.extend(list(self.vlm_ctx_proj.parameters()))
        if self.dual_head:
            params.extend([self.sem_delta, self.sem_scale])
        return params

    def predict_sem(self, feat: torch.Tensor, ctx: torch.Tensor = None) -> torch.Tensor:
        out = self.vlm_proj(feat)
        if ctx is not None and self.vlm_ctx_proj is not None:
            out = out + self.vlm_ctx_proj(ctx)
        return F.normalize(out, dim=-1)

    def forward_head(self, feat: torch.Tensor, ctx: torch.Tensor = None) -> torch.Tensor:
        lg = self.head(feat)
        if self.dual_head and self.vlm_proj is not None:
            z_sem = self.predict_sem(feat, ctx)
            w_sem = F.normalize(self.sem_text + self.sem_delta, dim=-1)
            lg = lg + self.sem_scale.clamp(0.0, 16.0).unsqueeze(0) * (z_sem @ w_sem.T)
        return lg

    def extract_feat(self, batch: dict) -> torch.Tensor:
        _ = self.backbone(batch)
        if self.layer == "dec0":
            return F.normalize(self.hooks.get_dec0(), dim=-1)
        if self.layer == "dec2":
            return F.normalize(self.hooks.get_dec2(), dim=-1)
        dec0, dec2 = self.hooks.get_dec0_dec2()
        return F.normalize(torch.cat([F.normalize(dec0, dim=-1), F.normalize(dec2, dim=-1)], dim=-1), dim=-1)

    def extract_feat_and_ctx(self, batch: dict) -> tuple:
        if self.dual_head and self.layer == "dec0_dec2":
            _ = self.backbone(batch)
            dec0, dec2, dec3 = self.hooks.get_dec0_dec2_ctx()
            feat = F.normalize(torch.cat([F.normalize(dec0, dim=-1), F.normalize(dec2, dim=-1)], dim=-1), dim=-1)
            ctx = F.normalize(dec3, dim=-1) if dec3 is not None else None
            return feat, ctx
        return self.extract_feat(batch), None

    def marginalize_to_novel(self, lg_joint: torch.Tensor) -> torch.Tensor:
        if self.num_base <= 0:
            return lg_joint
        return torch.cat([torch.logsumexp(lg_joint[:, :self.num_base], dim=-1, keepdim=True), lg_joint[:, self.num_base:]], dim=-1)

    def forward_joint(self, batch: dict) -> tuple:
        feat, ctx = self.extract_feat_and_ctx(batch)
        return self.forward_head(feat, ctx), feat

    def forward_joint_with_sem(self, batch: dict) -> tuple:
        feat, ctx = self.extract_feat_and_ctx(batch)
        lg = self.head(feat)
        z_sem = None
        if self.vlm_proj is not None:
            z_sem = self.predict_sem(feat, ctx)
            if self.dual_head:
                w_sem = F.normalize(self.sem_text + self.sem_delta, dim=-1)
                lg = lg + self.sem_scale.clamp(0.0, 16.0).unsqueeze(0) * (z_sem @ w_sem.T)
        return lg, feat, z_sem

    def forward(self, batch: dict) -> torch.Tensor:
        feat, ctx = self.extract_feat_and_ctx(batch)
        return self.marginalize_to_novel(self.forward_head(feat, ctx))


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


def init_dual_semantic_head(
    model: FullBackbonePTv3,
    z3_u: torch.Tensor,
    zvl_u: torch.Tensor,
    val_u: torch.Tensor,
    T_joint: torch.Tensor,
    mu_vlm: torch.Tensor,
    device: torch.device,
    steps: int = 250,
    sem_scale_init: torch.Tensor = None,
) -> float:
    """Initializes centered CLIP text anchors and pre-warms vlm_proj unsupervisedly on U (~1.5s)."""
    if not model.dual_head or model.vlm_proj is None:
        return 0.0
    with torch.no_grad():
        t_raw = F.normalize(T_joint.float().to(device), dim=-1)
        t_c = F.normalize(t_raw - mu_vlm.to(device), dim=-1)
        model.sem_text.copy_(t_c)
        model.sem_delta.zero_()
        if sem_scale_init is not None and sem_scale_init.numel() == model.sem_scale.numel():
            model.sem_scale.copy_(sem_scale_init.float().to(device))
        else:
            model.sem_scale.fill_(8.0)

    z3_d = F.normalize(z3_u.float().to(device), dim=-1)
    zvl_d = zvl_u.float().to(device)
    m_ok = val_u.to(device) & (zvl_d.norm(dim=-1) > 0.1)
    idx_ok = torch.nonzero(m_ok, as_tuple=False).squeeze(-1)
    if idx_ok.numel() < 16:
        return 0.0
    zv_t = F.normalize(F.normalize(zvl_d[idx_ok], dim=-1) - mu_vlm.to(device), dim=-1)
    z3_ok = z3_d[idx_ok]
    model.vlm_proj.train()
    opt_p = torch.optim.AdamW(model.vlm_proj.parameters(), lr=3e-3, weight_decay=1e-3)
    bs = min(4096, idx_ok.numel())
    last_cos = 0.0
    for _ in range(steps):
        ii = torch.randint(0, idx_ok.numel(), (bs,), device=device)
        zp = F.normalize(model.vlm_proj(z3_ok[ii]), dim=-1)
        cos = (zp * zv_t[ii]).sum(dim=-1).mean()
        loss = 1.0 - cos
        opt_p.zero_grad(); loss.backward(); opt_p.step()
        last_cos = float(cos.item())
    return last_cos


@torch.no_grad()
def evaluate_full_res(model: FullBackbonePTv3, val_cache: list, novel_names: list, device: torch.device) -> dict:
    model.eval()
    ev = FullResCumulEvaluator(novel_names)
    for item in val_cache:
        coord, grid_coord, feat, inv, full_gt = item[:5]
        batch = dict(
            coord=torch.from_numpy(coord).to(device),
            grid_coord=torch.from_numpy(grid_coord).to(device),
            feat=torch.from_numpy(feat).to(device),
            offset=torch.tensor([coord.shape[0]], dtype=torch.long, device=device),
        )
        v_pred = model(batch).argmax(dim=-1).cpu().numpy().astype(np.int32)
        ev.update(v_pred[inv], full_gt)
    return ev.summary()


@torch.no_grad()
def evaluate_generalized_full_res(
    model: FullBackbonePTv3,
    val_cache: list,
    base_names: list,
    novel_names: list,
    device: torch.device,
) -> tuple:
    """Single-pass full-resolution evaluation returning BOTH (marginalized novel, generalized B+N) dicts."""
    model.eval()
    ev_nov = FullResCumulEvaluator(novel_names)
    ev_gen = FullResGeneralizedEvaluator(base_names, novel_names)
    n_base = len(base_names)
    for item in val_cache:
        coord, grid_coord, feat, inv, full_gt, full_gen_gt = item
        batch = dict(
            coord=torch.from_numpy(coord).to(device),
            grid_coord=torch.from_numpy(grid_coord).to(device),
            feat=torch.from_numpy(feat).to(device),
            offset=torch.tensor([coord.shape[0]], dtype=torch.long, device=device),
        )
        lg_joint, _ = model.forward_joint(batch)
        v_pred_nov = model.marginalize_to_novel(lg_joint).argmax(dim=-1).cpu().numpy().astype(np.int32)
        ev_nov.update(v_pred_nov[inv], full_gt)
        if lg_joint.shape[-1] == n_base + len(novel_names):
            v_pred_gen = lg_joint.argmax(dim=-1).cpu().numpy().astype(np.int32)
        else:
            lg_use = torch.cat([lg_joint[:, :n_base], lg_joint[:, model.num_base:]], dim=-1)
            v_pred_gen = lg_use.argmax(dim=-1).cpu().numpy().astype(np.int32)
        ev_gen.update(v_pred_gen[inv], full_gen_gt)
    return ev_nov.summary(), ev_gen.summary()
