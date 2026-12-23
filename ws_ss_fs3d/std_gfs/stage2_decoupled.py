"""Stage-2 zero-initialized dual-scale dec2 residual readouts (bare M5, H1-Init, and prototype heads).

Wraps official RegisTrainSegmentor via forward hooks on PTv3 decoder without editing external pointcept files:
  - Hooks backbone.dec.dec{0..n-1}.up (pooling_inverse) and backbone.dec.dec2 (128-d coarse features).
  - Supports 4 controlled modes (0 auxiliary loss, 0 weight scaling, exact Step-0 Base preservation):
      * m5                   : bare zero-initialized MLP residual head (locked baseline)
      * m5_h1                : exact m5 architecture (zero extra inference cost) with Step-0 Sigma_W^(2)
                               direction-aligned W_in init + online pure-Base EMA bounded decay B_tau(t)
      * proto128_frozenA     : frozen dec2 Base whitening A_2 (buffer) + trainable bridged prototypes W_2 + zero-init scalar gates
      * proto128_res_adapter : frozen A_2 + zero-init bottleneck residual adapter (128->64->128) + trainable W_2 + zero-init gates
"""

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


def _eff_rank_from_evals(evals: torch.Tensor) -> float:
    ev = evals.float().clamp_min(0.0)
    s = float(ev.sum().item())
    if s <= 1e-12:
        return 0.0
    p = (ev / s).clamp_min(1e-12)
    return float(torch.exp(-(p * p.log()).sum()).item())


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
        h1_ema: float = 0.99,
    ):
        super().__init__()
        self.base_model = base_model
        self.num_base = int(num_base)
        self.num_novel = int(num_novel)
        self.num_classes = self.num_base + self.num_novel
        self.dec2_dim = int(dec2_dim)
        self.cross_mode = str(cross_mode)
        self.h1_ema = float(h1_ema)
        self.eval_branch = "fused"  # "fused" or "z0_only" for diagnostic readout

        if self.cross_mode in ("m5", "m5_h1"):
            # Coarse-scale dec2 projection (runs on M_2 coarse tokens, ~8x cheaper than point-level)
            self.cross_norm = nn.LayerNorm(int(dec2_dim))
            self.cross_proj = nn.Linear(int(dec2_dim), int(cross_dim))
            self.cross_out = nn.LayerNorm(int(cross_dim))

            # Symmetric zero-initialized residual heads (preserves exact Stage-1 calibration at Step 0)
            self.base_cross_head = nn.Linear(int(cross_dim), self.num_base, bias=False)
            self.novel_cross_head = nn.Linear(int(cross_dim), self.num_novel, bias=False)
            nn.init.zeros_(self.base_cross_head.weight)
            nn.init.zeros_(self.novel_cross_head.weight)

            if self.cross_mode == "m5_h1":
                # Non-persistent training-only buffers: checkpoint & inference stay 100% identical to bare m5
                self.register_buffer("h1_mu_b", torch.zeros(self.num_base, int(dec2_dim)), persistent=False)
                self.register_buffer("h1_cov_b", torch.zeros(self.num_base, int(dec2_dim), int(dec2_dim)), persistent=False)
                self.register_buffer("h1_seen", torch.zeros(self.num_base, dtype=torch.bool), persistent=False)
                self.register_buffer("h1_B_tau", torch.zeros(int(dec2_dim), int(dec2_dim)), persistent=False)
                self.register_buffer("h1_tau", torch.ones(()), persistent=False)
                self._h1_collect = False
                self._h1_acc = None
                self._h1_pure_toks = 0
                self._h1_tot_toks = 0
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

    @torch.no_grad()
    def _extract_pure_base(self, x_in: torch.Tensor, pi: torch.Tensor, target: torch.Tensor) -> tuple:
        """Selects 100% pure single-Base-class 8cm coarse tokens via fine-to-coarse index pi."""
        M2 = x_in.shape[0]
        nb = self.num_base
        dev = x_in.device
        lbl = torch.where((target >= 0) & (target < nb), target, torch.full_like(target, -1))
        t_min = torch.full((M2,), nb, dtype=torch.long, device=dev)
        t_max = torch.full((M2,), -2, dtype=torch.long, device=dev)
        t_min.scatter_reduce_(0, pi, lbl, reduce="amin", include_self=True)
        t_max.scatter_reduce_(0, pi, lbl, reduce="amax", include_self=True)
        pure_mask = (t_min >= 0) & (t_min == t_max)
        return x_in[pure_mask], t_min[pure_mask], int(M2)

    @torch.no_grad()
    def _update_h1_ema(self, x_in: torch.Tensor, pi: torch.Tensor, target: torch.Tensor):
        pure_x, pure_y, m2_tot = self._extract_pure_base(x_in, pi, target)
        self._h1_tot_toks += m2_tot
        if pure_y.numel() == 0:
            return
        self._h1_pure_toks += int(pure_y.numel())
        nb = self.num_base
        cnts = torch.bincount(pure_y, minlength=nb).tolist()
        if self._h1_collect and self._h1_acc is not None:
            for b in range(nb):
                n_b = cnts[b]
                if n_b == 0:
                    continue
                xb = pure_x[pure_y == b].double()
                self._h1_acc["sum_x"][b].add_(xb.sum(dim=0))
                self._h1_acc["sum_xx"][b].add_(xb.T @ xb)
                self._h1_acc["cnt"][b] += float(n_b)
            self._h1_acc["tot_m2"] += m2_tot
            return
        m = self.h1_ema
        for b in range(nb):
            n_b = cnts[b]
            if n_b < 4:
                continue
            xb = pure_x[pure_y == b]
            mu_cur = xb.mean(dim=0)
            if not bool(self.h1_seen[b].item()):
                self.h1_mu_b[b].copy_(mu_cur)
                xc = xb - mu_cur
                self.h1_cov_b[b].copy_((xc.T @ xc) / float(n_b))
                self.h1_seen[b] = True
            else:
                self.h1_mu_b[b].mul_(m).add_(mu_cur, alpha=(1.0 - m))
                xc = xb - self.h1_mu_b[b]
                cov_cur = (xc.T @ xc) / float(n_b)
                self.h1_cov_b[b].mul_(m).add_(cov_cur, alpha=(1.0 - m))

    @torch.no_grad()
    def init_h1_from_loader(self, loader, device: torch.device, amp_dtype=torch.float16, is_ddp: bool = False) -> dict:
        """Step-0 exact pure-Base Sigma_W^(2)(0) estimation on cross_norm(f2) and Frobenius-preserving W_in alignment."""
        assert self.cross_mode == "m5_h1"
        nb, D = self.num_base, self.dec2_dim
        self._h1_acc = dict(
            sum_x=torch.zeros((nb, D), dtype=torch.float64, device=device),
            sum_xx=torch.zeros((nb, D, D), dtype=torch.float64, device=device),
            cnt=torch.zeros((nb,), dtype=torch.float64, device=device),
            tot_m2=0,
        )
        was_train = self.training
        self.eval()
        self._h1_collect = True
        try:
            for batch in loader:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True):
                    _ = self(batch)
        finally:
            self._h1_collect = False
            self.train(was_train)

        sum_x = self._h1_acc["sum_x"]
        sum_xx = self._h1_acc["sum_xx"]
        cnt = self._h1_acc["cnt"]
        tot_m2 = int(self._h1_acc["tot_m2"])
        self._h1_acc = None
        if is_ddp:
            dist.all_reduce(sum_x, op=dist.ReduceOp.SUM)
            dist.all_reduce(sum_xx, op=dist.ReduceOp.SUM)
            dist.all_reduce(cnt, op=dist.ReduceOp.SUM)

        self.h1_seen.zero_()
        for b in range(nb):
            n_b = float(cnt[b].item())
            if n_b >= 8.0:
                mu_b = sum_x[b] / n_b
                cov_b = (sum_xx[b] / n_b) - torch.outer(mu_b, mu_b)
                cov_b = 0.5 * (cov_b + cov_b.T)
                self.h1_mu_b[b].copy_(mu_b.float())
                self.h1_cov_b[b].copy_(cov_b.float())
                self.h1_seen[b] = True

        seen_n = int(self.h1_seen.sum().item())
        assert seen_n > 0, "H1-Init found 0 pure-Base 8cm coarse tokens in initialization pass"
        sig_w = self.h1_cov_b[self.h1_seen].mean(dim=0).float()
        sig_w = 0.5 * (sig_w + sig_w.T)
        tau = max(float(torch.trace(sig_w).item()) / float(D), 1e-5)
        evals, evecs = torch.linalg.eigh(sig_w)
        evals = evals.clamp_min(0.0)
        d_scale = torch.sqrt(tau / (evals + tau))
        b_scale = evals / (evals + tau)
        D_tau0 = (evecs * d_scale.unsqueeze(0)) @ evecs.T
        B_tau0 = (evecs * b_scale.unsqueeze(0)) @ evecs.T
        self.h1_B_tau.copy_(B_tau0)
        self.h1_tau.fill_(tau)

        W_raw = self.cross_proj.weight.data.float()
        norm_before = W_raw.norm().clamp_min(1e-8)
        b_align_before = float(((W_raw @ B_tau0) * W_raw).sum().item() / W_raw.pow(2).sum().clamp_min(1e-12).item())
        W_new = W_raw @ D_tau0
        W_new = W_new * (norm_before / W_new.norm().clamp_min(1e-8))
        self.cross_proj.weight.data.copy_(W_new.to(self.cross_proj.weight.dtype))
        b_align_after = float(((W_new @ B_tau0) * W_new).sum().item() / W_new.pow(2).sum().clamp_min(1e-12).item())
        self._h1_pure_toks = 0
        self._h1_tot_toks = 0
        return dict(
            seen_base=seen_n,
            pure_toks=int(cnt.sum().item()),
            pure_pct=round(100.0 * float(cnt.sum().item()) / max(tot_m2, 1), 1),
            tau=round(tau, 4),
            eff_rank_sw=round(_eff_rank_from_evals(evals), 2),
            b_align_before=round(b_align_before, 4),
            b_align_after=round(b_align_after, 4),
        )

    @torch.no_grad()
    def recompute_h1_operator(self, is_ddp: bool = False) -> dict:
        """End-of-epoch recomputation of bounded operator B_tau(t) = Sigma_W(t) (Sigma_W(t) + tau I)^{-1}."""
        assert self.cross_mode == "m5_h1"
        if is_ddp:
            ws = float(dist.get_world_size())
            dist.all_reduce(self.h1_cov_b, op=dist.ReduceOp.SUM)
            self.h1_cov_b.div_(ws)
            dist.all_reduce(self.h1_mu_b, op=dist.ReduceOp.SUM)
            self.h1_mu_b.div_(ws)
        D = self.dec2_dim
        sig_w = self.h1_cov_b[self.h1_seen].mean(dim=0).float()
        sig_w = 0.5 * (sig_w + sig_w.T)
        tau = max(float(torch.trace(sig_w).item()) / float(D), 1e-5)
        evals, evecs = torch.linalg.eigh(sig_w)
        evals = evals.clamp_min(0.0)
        b_scale = evals / (evals + tau)
        B_tau = (evecs * b_scale.unsqueeze(0)) @ evecs.T
        self.h1_B_tau.copy_(B_tau)
        self.h1_tau.fill_(tau)
        W = self.cross_proj.weight.data.float()
        b_align = float(((W @ B_tau) * W).sum().item() / W.pow(2).sum().clamp_min(1e-12).item())
        w_norm = float(W.norm().item())
        pure_pct = round(100.0 * float(self._h1_pure_toks) / max(self._h1_tot_toks, 1), 1)
        self._h1_pure_toks = 0
        self._h1_tot_toks = 0
        return dict(
            tau=round(tau, 4),
            eff_rank_sw=round(_eff_rank_from_evals(evals), 2),
            b_align=round(b_align, 4),
            w_norm=round(w_norm, 3),
            pure_pct=pure_pct,
        )

    @torch.no_grad()
    def apply_h1_decay(self, step_decay: float):
        """Step-normalized decoupled bounded decay W_in <- W_in - (alpha_tot / T_tot) * (W_in @ B_tau(t))."""
        if step_decay <= 0.0:
            return
        W = self.cross_proj.weight.data.float()
        W.sub_(float(step_decay) * (W @ self.h1_B_tau.float()))
        self.cross_proj.weight.data.copy_(W.to(self.cross_proj.weight.dtype))

    def forward(self, input_dict: dict) -> dict:
        try:
            out = self.base_model(input_dict)
            z0 = out["seg_logits"]
            if (not self.training) and (not getattr(self, "_h1_collect", False)) and self.eval_branch == "z0_only":
                return dict(seg_logits=z0)

            f2 = self._cr["f2"].float()
            pi = self._get_coarse_map()
            if self.cross_mode in ("m5", "m5_h1"):
                x_in = self.cross_norm(f2)
                if self.cross_mode == "m5_h1" and (self.training or self._h1_collect) and ("segment" in input_dict):
                    self._update_h1_ema(x_in.detach().float(), pi, input_dict["segment"].long())
                h2 = self.cross_out(F.gelu(self.cross_proj(x_in)))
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
                    if self.cross_mode not in ("m5", "m5_h1"):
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
