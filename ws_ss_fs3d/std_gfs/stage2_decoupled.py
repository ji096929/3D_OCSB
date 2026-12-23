"""Stage-2 minimal zero-initialized dual-scale residual readout (bare M5, no weight scaling).

Wraps official RegisTrainSegmentor via forward hooks on PTv3 decoder without editing external pointcept files:
  - Hooks backbone.dec.dec{0..n-1}.up (pooling_inverse) and backbone.dec.dec2 (128-d coarse features).
  - Adds symmetric zero-initialized residual logits z_fuse = z0 + dz2[pi] (0 auxiliary loss, 0 gating, 0 scaling).
  - Preserves exact Stage-1 Base calibration at Step 0 while opening a direct gradient path into high-rank dec2.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DualScaleResidualWrapper(nn.Module):
    """Wraps a standard dec0 RegisTrainSegmentor with a zero-initialized dec2 residual readout (bare M5)."""

    def __init__(
        self,
        base_model: nn.Module,
        num_base: int,
        num_novel: int,
        dec2_dim: int = 128,
        cross_dim: int = 64,
    ):
        super().__init__()
        self.base_model = base_model
        self.num_base = int(num_base)
        self.num_novel = int(num_novel)
        self.num_classes = self.num_base + self.num_novel
        self.eval_branch = "fused"  # "fused" or "z0_only" for diagnostic readout

        # Coarse-scale dec2 projection (runs on M_2 coarse tokens, ~8x cheaper than point-level)
        self.cross_norm = nn.LayerNorm(int(dec2_dim))
        self.cross_proj = nn.Linear(int(dec2_dim), int(cross_dim))
        self.cross_out = nn.LayerNorm(int(cross_dim))

        # Symmetric zero-initialized residual heads (preserves exact Stage-1 calibration at Step 0)
        self.base_cross_head = nn.Linear(int(cross_dim), self.num_base, bias=False)
        self.novel_cross_head = nn.Linear(int(cross_dim), self.num_novel, bias=False)
        nn.init.zeros_(self.base_cross_head.weight)
        nn.init.zeros_(self.novel_cross_head.weight)

        self._cr = {}
        dec_mods = self.base_model.backbone.dec._modules
        n_dec = len(dec_mods)
        assert "dec2" in dec_mods, f"Expected dec2 in PTv3 decoder, got {list(dec_mods.keys())}"
        for s in range(n_dec):
            up = dec_mods[f"dec{s}"]._modules["up"]
            up.register_forward_pre_hook(self._make_inv_hook(s))
        dec_mods["dec2"].register_forward_hook(self._make_feat_hook(2))

    def _make_inv_hook(self, s: int):
        key = f"inv{s}"

        def _hook(_mod, inputs):
            self._cr[key] = inputs[0]["pooling_inverse"]

        return _hook

    def _make_feat_hook(self, s: int):
        key = f"f{s}"

        def _hook(_mod, _inputs, output):
            self._cr[key] = output.feat

        return _hook

    def _get_coarse_map(self) -> torch.Tensor:
        """Returns exact fine-to-coarse index pi: [0..N-1] -> [0..M_2-1]."""
        return self._cr["inv1"][self._cr["inv0"]].long()

    def forward(self, input_dict: dict) -> dict:
        try:
            out = self.base_model(input_dict)
            z0 = out["seg_logits"]
            if (not self.training) and self.eval_branch == "z0_only":
                return dict(seg_logits=z0)

            f2 = self._cr["f2"].float()
            pi = self._get_coarse_map()
            h2 = self.cross_out(F.gelu(self.cross_proj(self.cross_norm(f2))))
            dz2 = torch.cat([self.base_cross_head(h2), self.novel_cross_head(h2)], dim=1)
            dz2_pt = dz2[pi].to(z0.dtype)
            res = dict(seg_logits=z0 + dz2_pt)
            if self.training:
                with torch.no_grad():
                    res["dz2_rms"] = dz2_pt.detach().float().pow(2).mean().sqrt()
                    res["z0_rms"] = z0.detach().float().pow(2).mean().sqrt()
            return res
        finally:
            self._cr.clear()


def compute_stage2_loss(
    out: dict,
    target: torch.Tensor,
    tw: torch.Tensor,
    valid: torch.Tensor,
) -> tuple:
    """Computes standard soft-weighted cross-entropy without GPU->CPU synchronization stalls.

    Returns (loss_main, loss_main_detached_gpu_scalar).
    """
    lg = out["seg_logits"].float()
    safe_t = target.clamp_min(0)
    ce = F.cross_entropy(lg, safe_t, reduction="none")
    w_v = torch.where(valid, tw, torch.zeros_like(tw))
    loss_main = (ce * w_v).sum() / w_v.sum().clamp_min(1e-6)
    return loss_main, loss_main.detach()
