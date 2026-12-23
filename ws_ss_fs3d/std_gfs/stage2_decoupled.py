"""Stage-2 zero-initialized dual-scale dec2 residual readouts (bare M5 and frozen-whitening bridged prototype heads).

Wraps official RegisTrainSegmentor via forward hooks on PTv3 decoder without editing external pointcept files:
  - Hooks backbone.dec.dec{0..n-1}.up (pooling_inverse) and backbone.dec.dec2 (128-d coarse features).
  - Supports 3 controlled modes (0 auxiliary loss, 0 weight scaling, exact Step-0 Base preservation):
      * m5                   : bare zero-initialized MLP residual head (locked baseline)
      * proto128_frozenA     : frozen dec2 Base whitening A_2 (buffer) + trainable bridged prototypes W_2 + zero-init scalar gates
      * proto128_res_adapter : frozen A_2 + zero-init bottleneck residual adapter (128->64->128) + trainable W_2 + zero-init gates
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DualScaleResidualWrapper(nn.Module):
    """Wraps a standard dec0 RegisTrainSegmentor with a zero-initialized dec2 residual readout."""

    def __init__(
        self,
        base_model: nn.Module,
        num_base: int,
        num_novel: int,
        dec2_dim: int = 128,
        cross_dim: int = 64,
        cross_mode: str = "m5",
        proto_meta: str = "",
    ):
        super().__init__()
        self.base_model = base_model
        self.num_base = int(num_base)
        self.num_novel = int(num_novel)
        self.num_classes = self.num_base + self.num_novel
        self.cross_mode = str(cross_mode)
        self.eval_branch = "fused"  # "fused" or "z0_only" for diagnostic readout

        if self.cross_mode == "m5":
            # Coarse-scale dec2 projection (runs on M_2 coarse tokens, ~8x cheaper than point-level)
            self.cross_norm = nn.LayerNorm(int(dec2_dim))
            self.cross_proj = nn.Linear(int(dec2_dim), int(cross_dim))
            self.cross_out = nn.LayerNorm(int(cross_dim))

            # Symmetric zero-initialized residual heads (preserves exact Stage-1 calibration at Step 0)
            self.base_cross_head = nn.Linear(int(cross_dim), self.num_base, bias=False)
            self.novel_cross_head = nn.Linear(int(cross_dim), self.num_novel, bias=False)
            nn.init.zeros_(self.base_cross_head.weight)
            nn.init.zeros_(self.novel_cross_head.weight)
        elif self.cross_mode in ("proto128_frozenA", "proto128_res_adapter"):
            self.proto_scale = 12.0
            if proto_meta:
                meta = torch.load(proto_meta, map_location="cpu", weights_only=False)
                a2 = meta["A_2"].float().clone()
                w2 = F.normalize(meta["W_2"].float().clone(), dim=-1)
                assert a2.shape == (int(dec2_dim), int(dec2_dim)), f"Expected A_2 ({dec2_dim},{dec2_dim}), got {tuple(a2.shape)}"
                assert w2.shape == (self.num_classes, int(dec2_dim)), f"Expected W_2 ({self.num_classes},{dec2_dim}), got {tuple(w2.shape)}"
            else:
                # Fallback placeholder strictly for eval-only checkpoint loading (overwritten by strict load_state_dict)
                a2 = torch.eye(int(dec2_dim), dtype=torch.float32)
                w2 = torch.zeros((self.num_classes, int(dec2_dim)), dtype=torch.float32)

            # Frozen Base within-class whitening buffer (0 trainable parameters)
            self.register_buffer("cross_A2", a2)
            # All trainable wrapper parameters carry prefix 'cross_' so optimizers route them to lr_cross
            self.cross_proto_w = nn.Parameter(w2)
            self.cross_gate_base = nn.Parameter(torch.zeros((), dtype=torch.float32))
            self.cross_gate_nov = nn.Parameter(torch.zeros((), dtype=torch.float32))

            if self.cross_mode == "proto128_res_adapter":
                self.cross_adapt_norm = nn.LayerNorm(int(dec2_dim))
                self.cross_adapt_fc1 = nn.Linear(int(dec2_dim), int(cross_dim))
                self.cross_adapt_fc2 = nn.Linear(int(cross_dim), int(dec2_dim))
                nn.init.zeros_(self.cross_adapt_fc2.weight)
                nn.init.zeros_(self.cross_adapt_fc2.bias)
        else:
            raise ValueError(f"Unknown cross_mode: {self.cross_mode}")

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
            if self.cross_mode == "m5":
                h2 = self.cross_out(F.gelu(self.cross_proj(self.cross_norm(f2))))
                dz2 = torch.cat([self.base_cross_head(h2), self.novel_cross_head(h2)], dim=1)
            else:
                d2 = F.normalize(f2, dim=-1, eps=1e-6)
                z_wh = F.normalize(d2 @ self.cross_A2.float(), dim=-1, eps=1e-6)
                if self.cross_mode == "proto128_res_adapter":
                    delta = self.cross_adapt_fc2(F.gelu(self.cross_adapt_fc1(self.cross_adapt_norm(z_wh))))
                    z_use = F.normalize(z_wh + delta, dim=-1, eps=1e-6)
                else:
                    z_use = z_wh
                w_n = F.normalize(self.cross_proto_w.float(), dim=-1, eps=1e-6)
                cos_all = z_use @ w_n.T
                dz_b = self.cross_gate_base.float() * (self.proto_scale * cos_all[:, : self.num_base])
                dz_n = self.cross_gate_nov.float() * (self.proto_scale * cos_all[:, self.num_base :])
                dz2 = torch.cat([dz_b, dz_n], dim=1)

            dz2_pt = dz2[pi].to(z0.dtype)
            res = dict(seg_logits=z0 + dz2_pt)
            if self.training:
                with torch.no_grad():
                    res["dz2_rms"] = dz2_pt.detach().float().pow(2).mean().sqrt()
                    res["z0_rms"] = z0.detach().float().pow(2).mean().sqrt()
                    if self.cross_mode != "m5":
                        res["g_base"] = self.cross_gate_base.detach().float()
                        res["g_nov"] = self.cross_gate_nov.detach().float()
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
