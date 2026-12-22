"""Stage-2 adaptation modules for sparse bridged novel supervision (3.3 + 3.4).

3.4 Dataset-Level Novel Weight Scaling (single hyperparameter tau, zero batch variance):
    - pl_only : kappa = min(tau * M_base / M_pl, max_kappa), applied only to offline novel PL
                (Base GT and NB-Mix Support GT stay 1.0).
    - unified  : kappa_N = min(tau * M_base / (M_sup_exp + M_pl), max_kappa), applied jointly to
                 NB-Mix Support GT (1.0 -> kappa_N) and offline novel PL (w_i -> kappa_N * w_i).
    - cls_mono : Per-novel-class monotonic balancing with power-tempered target budget T_c ~ M_c^alpha;
                 kappa_c = clip(T_c / M_c, min_kappa, max_kappa) applied identically to BOTH support GT
                 and offline PL of class c, preserving strict monotonicity w_sup(c) >= w_pl(c) per class
                 and exact total novel mass (zero global inflation) when tau <= 0.

3.3 Dual-Scale Zero-Initialized Residual Readout (wrapping RegisTrainSegmentor via hooks):
    - m5 (active)               : Symmetric zero-initialized dec2 (128-d) residual logits added to
                                  dec0 logits z_fuse = z0 + dz2[pi] (0 aux loss, 0 gating).
    - proto_128 / proto_192     : Offline learned whitening A + spherical prototypes W_fin directly
                                  connected as Stage-2 residual readout with zero-initialized learnable
                                  scalar gates (gate_base, gate_nov), jointly fine-tuned with backbone.
    - gd_route [DEPRECATED]     : Falsified coarse-cell purity gradient routing (rho_u ~ 0.987).
    - gd_rescoarse [DEPRECATED] : Falsified coarse-cell residual auxiliary loss.
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def estimate_expected_nbmix_support_pts(
    inst_ram: dict,
    num_scenes: int,
    nb_mix_blks: int,
    num_base: int,
    mc_draws: int = 8,
) -> float:
    """Computes exact 1-epoch expected positive support points pasted by NB-Mix (same resolution/scale as M_base, M_pl)."""
    if not inst_ram or num_scenes <= 0 or nb_mix_blks <= 0:
        return 0.0
    rng = np.random.default_rng(0)
    cls_means = []
    for insts in inst_ram.values():
        if not insts:
            continue
        inst_cnts = []
        for patch in insts:
            if patch.get("deterministic", False):
                inst_cnts.append(float((patch["segment"] >= num_base).sum()))
            else:
                pos_idx = patch["pos_idx"]
                if len(pos_idx) == 0:
                    inst_cnts.append(0.0)
                    continue
                c_all = patch["coord"]
                pm = patch["pos_mask"]
                hx, hy = float(patch["half_x"]) * 0.5, float(patch["half_y"]) * 0.5
                tot = 0.0
                for _ in range(mc_draws):
                    ridx = int(pos_idx[int(rng.integers(0, len(pos_idx)))])
                    sq = (np.abs(c_all[:, 0] - float(c_all[ridx, 0])) <= hx) & (np.abs(c_all[:, 1] - float(c_all[ridx, 1])) <= hy)
                    tot += float((sq & pm).sum())
                inst_cnts.append(tot / float(mc_draws))
        if inst_cnts:
            cls_means.append(float(np.mean(inst_cnts)))
    if not cls_means:
        return 0.0
    return float(num_scenes) * float(nb_mix_blks) * float(np.mean(cls_means))


def compute_novel_weight_scale(
    base_pts: float,
    pl_weight_sum: float,
    tau: float,
    max_kappa: float = 10.0,
    sup_pts_exp: float = 0.0,
    mass_mode: str = "pl_only",
    tag: str = "NOVEL_SCALE",
    verbose: bool = True,
) -> float:
    """Computes single dataset-level scalar kappa (0 batch variance).

    Modes:
      - pl_only : kappa = min(tau * M_base / M_pl, max_kappa), applied only to offline PL (NB-Mix support stays 1.0).
      - unified : kappa_N = min(tau * M_base / (M_sup_exp + M_pl), max_kappa), applied to BOTH NB-Mix support GT
                  (1.0 -> kappa_N) and offline PL (w_i -> kappa_N * w_i), strictly guaranteeing w_sup >= w_pl.
    """
    assert mass_mode in ("pl_only", "unified"), f"Invalid mass_mode={mass_mode}"
    if tau <= 0.0 or base_pts <= 0.0:
        return 1.0
    if mass_mode == "pl_only":
        if pl_weight_sum <= 0.0:
            return 1.0
        denom = float(pl_weight_sum)
    else:
        denom = float(sup_pts_exp) + float(pl_weight_sum)
        if denom <= 0.0:
            return 1.0
    kappa = min(float(tau) * float(base_pts) / denom, float(max_kappa))
    if verbose:
        raw_sup = 100.0 * float(sup_pts_exp) / float(base_pts)
        raw_pl = 100.0 * float(pl_weight_sum) / float(base_pts)
        post_sup = raw_sup * (kappa if mass_mode == "unified" else 1.0)
        post_pl = raw_pl * kappa
        print(
            f"[{tag} mode={mass_mode}] tau={tau:.3f} M_base={base_pts/1e6:.2f}M "
            f"M_sup_exp={sup_pts_exp/1e6:.3f}M M_pl={pl_weight_sum/1e6:.3f}M "
            f"raw(sup={raw_sup:.2f}%, pl={raw_pl:.2f}%, totN={raw_sup+raw_pl:.2f}%) -> "
            f"kappa={kappa:.3f} post(sup={post_sup:.2f}%, pl={post_pl:.2f}%, totN={post_sup+post_pl:.2f}%)",
            flush=True,
        )
    return float(kappa)


# Backward-compatible alias for older scripts
compute_mass_conserving_scale = compute_novel_weight_scale


def estimate_expected_nbmix_support_pts_per_class(
    inst_ram: dict,
    num_scenes: int,
    nb_mix_blks: int,
    num_base: int,
    num_novel: int,
    mc_draws: int = 8,
) -> np.ndarray:
    """Returns 1-epoch expected NB-Mix positive support point count per novel class (shape: [num_novel])."""
    out = np.zeros(int(num_novel), dtype=np.float64)
    if not inst_ram or num_scenes <= 0 or nb_mix_blks <= 0:
        return out
    n_cls_avail = sum(1 for v in inst_ram.values() if v)
    if n_cls_avail <= 0:
        return out
    exp_pastes_per_cls = float(num_scenes) * float(nb_mix_blks) / float(n_cls_avail)
    rng = np.random.default_rng(0)
    for insts in inst_ram.values():
        if not insts:
            continue
        cls_id = int(insts[0]["class_id"])
        ni = cls_id - int(num_base)
        if ni < 0 or ni >= int(num_novel):
            continue
        inst_cnts = []
        for patch in insts:
            if patch.get("deterministic", False):
                inst_cnts.append(float((patch["segment"] >= num_base).sum()))
            else:
                pos_idx = patch["pos_idx"]
                if len(pos_idx) == 0:
                    inst_cnts.append(0.0)
                    continue
                c_all = patch["coord"]
                pm = patch["pos_mask"]
                hx, hy = float(patch["half_x"]) * 0.5, float(patch["half_y"]) * 0.5
                tot = 0.0
                for _ in range(mc_draws):
                    ridx = int(pos_idx[int(rng.integers(0, len(pos_idx)))])
                    sq = (np.abs(c_all[:, 0] - float(c_all[ridx, 0])) <= hx) & (np.abs(c_all[:, 1] - float(c_all[ridx, 1])) <= hy)
                    tot += float((sq & pm).sum())
                inst_cnts.append(tot / float(mc_draws))
        if inst_cnts:
            out[ni] = exp_pastes_per_cls * float(np.mean(inst_cnts))
    return out


def compute_per_class_monotonic_scales(
    base_pts: float,
    sup_per_cls: np.ndarray,
    pl_per_cls: np.ndarray,
    tau: float = 0.0,
    alpha: float = 0.5,
    min_kappa: float = 0.5,
    max_kappa: float = 4.0,
    class_names: list = None,
    tag: str = "CLS_MONO",
    verbose: bool = True,
) -> np.ndarray:
    """Computes bounded per-novel-class multipliers kappa_c applied identically to support GT & PL of class c.

    Properties:
      - Strict monotonicity per class: w_sup(c) = kappa_c >= kappa_c * w_i = w_pl(i) for all w_i in (0, 1].
      - Zero global novel inflation when tau <= 0 (target total novel mass equals raw sum(M_sup + M_pl)).
      - Square-root tempering (alpha=0.5) lifts severely starved tiny classes without blowing up 1-shot outliers.
    """
    sup = np.asarray(sup_per_cls, dtype=np.float64)
    pl = np.asarray(pl_per_cls, dtype=np.float64)
    tot_c = sup + pl
    raw_tot_n = float(tot_c.sum())
    nn_ = tot_c.shape[0]
    if raw_tot_n <= 0.0 or base_pts <= 0.0:
        return np.ones(nn_, dtype=np.float64)

    target_tot_n = float(tau) * float(base_pts) if tau > 0.0 else raw_tot_n
    active = tot_c > 0.0
    raw_share = np.where(active, np.power(np.maximum(tot_c, 1.0), float(alpha)), 0.0)
    share_sum = max(float(raw_share.sum()), 1e-8)
    target_c = target_tot_n * (raw_share / share_sum)
    kappa_c = np.where(
        active,
        np.clip(target_c / np.maximum(tot_c, 1.0), float(min_kappa), float(max_kappa)),
        1.0,
    )

    if verbose:
        post_sup = float((sup * kappa_c).sum())
        post_pl = float((pl * kappa_c).sum())
        print(
            f"[{tag}] tau={tau:.3f} alpha={alpha:.2f} bounds=[{min_kappa:.2f},{max_kappa:.2f}] "
            f"M_base={base_pts/1e6:.2f}M raw_totN/B={100.0*raw_tot_n/base_pts:.2f}% -> "
            f"post(sup={100.0*post_sup/base_pts:.2f}%, pl={100.0*post_pl/base_pts:.2f}%, "
            f"totN={100.0*(post_sup+post_pl)/base_pts:.2f}%) | "
            f"kappa min/med/max={kappa_c.min():.2f}/{np.median(kappa_c):.2f}/{kappa_c.max():.2f}",
            flush=True,
        )
        items = []
        for ci in range(nn_):
            nm = class_names[ci] if (class_names and ci < len(class_names)) else f"c{ci}"
            items.append(f"{nm}:{kappa_c[ci]:.2f}")
        print(f"  [{tag}_PER_CLS] " + " ".join(items), flush=True)
    return kappa_c


class DualScaleResidualWrapper(nn.Module):
    """Wraps a standard dec0 RegisTrainSegmentor with a zero-initialized dec2 residual readout.

    Zero edits to external GFS-VL/pointcept/models/default.py are needed: hooks directly into
    backbone.dec.dec{0..n-1}.up (pooling_inverse) and backbone.dec.dec2 (128-d coarse features).
    """

    def __init__(
        self,
        base_model: nn.Module,
        num_base: int,
        num_novel: int,
        cross_mode: str = "m5",
        dec2_dim: int = 128,
        cross_dim: int = 64,
        proto_meta_path: str = "",
        shared_gate: bool = False,
        proto_scale: float = 12.0,
    ):
        super().__init__()
        assert cross_mode in ("m5", "gd_route", "gd_rescoarse", "proto_128", "proto_192"), (
            f"Invalid cross_mode={cross_mode}"
        )
        self.base_model = base_model
        self.num_base = int(num_base)
        self.num_novel = int(num_novel)
        self.num_classes = self.num_base + self.num_novel
        self.cross_mode = str(cross_mode)
        self.is_proto = self.cross_mode in ("proto_128", "proto_192")
        self.shared_gate = bool(shared_gate)
        self.proto_scale = float(proto_scale)
        self.eval_branch = "fused"  # "fused" or "z0_only" for diagnostic readout

        if self.is_proto:
            pdim = 192 if self.cross_mode == "proto_192" else int(dec2_dim)
            A_init = torch.eye(pdim, dtype=torch.float32)
            W_init = torch.zeros((self.num_classes, pdim), dtype=torch.float32)
            if proto_meta_path:
                assert os.path.isfile(proto_meta_path), f"Missing proto_meta_path={proto_meta_path}"
                meta = torch.load(proto_meta_path, map_location="cpu", weights_only=False)
                A_raw = meta["A"].float()
                W_raw = meta["W_fin"].float()
                assert A_raw.shape == (pdim, pdim), f"A shape {tuple(A_raw.shape)} != ({pdim}, {pdim}) for {cross_mode}"
                assert W_raw.shape == (self.num_classes, pdim), (
                    f"W_fin shape {tuple(W_raw.shape)} != ({self.num_classes}, {pdim})"
                )
                # Scale-invariant RMS normalization of A keeps exact initial z_wh while stabilizing Adam step size
                a_rms = float(A_raw.pow(2).mean().sqrt().clamp_min(1e-6).item())
                A_init = A_raw / a_rms
                W_init = F.normalize(W_raw, dim=-1, eps=1e-6)
            self.proto_A = nn.Parameter(A_init)
            self.proto_W = nn.Parameter(W_init)
            # Zero-initialized learnable scalar gates preserve exact Stage-1 calibration at Step 0
            if self.shared_gate:
                self.proto_gate = nn.Parameter(torch.zeros((), dtype=torch.float32))
            else:
                self.proto_gate_base = nn.Parameter(torch.zeros((), dtype=torch.float32))
                self.proto_gate_nov = nn.Parameter(torch.zeros((), dtype=torch.float32))
        else:
            # Coarse-scale dec2 projection (runs on M_2 coarse tokens, ~8x cheaper than point-level)
            self.cross_norm = nn.LayerNorm(int(dec2_dim))
            self.cross_proj = nn.Linear(int(dec2_dim), int(cross_dim))
            self.cross_out = nn.LayerNorm(int(cross_dim))

            # Symmetric zero-initialized residual heads (preserves exact Stage-1 calibration at step 0)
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
        if self.cross_mode == "proto_192":
            assert "dec0" in dec_mods, f"Expected dec0 in PTv3 decoder, got {list(dec_mods.keys())}"
            dec_mods["dec0"].register_forward_hook(self._make_feat_hook(0))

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

    def _compute_coarse_stats(
        self,
        pi: torch.Tensor,
        m2: int,
        target: torch.Tensor,
        tw: torch.Tensor,
        valid: torch.Tensor,
    ):
        """Computes unified-weight coarse-cell soft label distribution q_u, purity rho_u, and mean weight w_bar_u."""
        dev = pi.device
        K = self.num_classes
        pi_v = pi[valid]
        y_v = target[valid]
        w_v = tw[valid].float()

        w_sum_u = torch.zeros(m2, device=dev, dtype=torch.float32)
        cnt_u = torch.zeros(m2, device=dev, dtype=torch.float32)
        w_sum_u.index_add_(0, pi_v, w_v)
        cnt_u.index_add_(0, pi_v, torch.ones_like(w_v))

        # Vectorized (m2, K) weighted class histogram via flattened scatter
        cls_w = torch.zeros(m2 * K, device=dev, dtype=torch.float32)
        cls_w.index_add_(0, pi_v * K + y_v, w_v)
        cls_w = cls_w.view(m2, K)

        valid_u = (cnt_u > 0.0) & (w_sum_u > 1e-8)
        q_u = cls_w / w_sum_u.clamp_min(1e-8).unsqueeze(1)
        rho_u = torch.where(valid_u, q_u.max(dim=1).values, torch.zeros_like(w_sum_u)).clamp(0.0, 1.0)
        w_bar_u = torch.where(valid_u, w_sum_u / cnt_u.clamp_min(1.0), torch.zeros_like(w_sum_u))
        return q_u, rho_u, w_bar_u, w_sum_u, valid_u

    def forward(
        self,
        input_dict: dict,
        target: torch.Tensor = None,
        tw: torch.Tensor = None,
        valid: torch.Tensor = None,
    ) -> dict:
        try:
            out = self.base_model(input_dict)
            z0 = out["seg_logits"]
            if (not self.training) and self.eval_branch == "z0_only":
                return dict(seg_logits=z0)

            f2 = self._cr["f2"].float()
            pi = self._get_coarse_map()

            if self.is_proto:
                Wn = F.normalize(self.proto_W.float(), dim=-1, eps=1e-6)
                g_b = self.proto_gate.float() if self.shared_gate else self.proto_gate_base.float()
                g_n = self.proto_gate.float() if self.shared_gate else self.proto_gate_nov.float()
                d2 = F.normalize(f2, dim=-1, eps=1e-6)
                if self.cross_mode == "proto_128":
                    z_wh = F.normalize(d2 @ self.proto_A.float(), dim=-1, eps=1e-6)
                    lg_c = self.proto_scale * (z_wh @ Wn.t())  # (M_2, K)
                    dz_c = torch.cat([g_b * lg_c[:, : self.num_base], g_n * lg_c[:, self.num_base :]], dim=1)
                    dz_pt = dz_c[pi]
                else:
                    # Exact offline 192d whitened similarity: normalize(d0 @ A[:64] + (d2 @ A[64:])[pi])
                    d0 = F.normalize(self._cr["f0"].float(), dim=-1, eps=1e-6)
                    A_f = self.proto_A.float()
                    u0 = d0 @ A_f[:64, :]
                    u2 = d2 @ A_f[64:, :]
                    z_wh = F.normalize(u0 + u2[pi], dim=-1, eps=1e-6)
                    lg_pt = self.proto_scale * (z_wh @ Wn.t())  # (N, K)
                    dz_pt = torch.cat([g_b * lg_pt[:, : self.num_base], g_n * lg_pt[:, self.num_base :]], dim=1)
                res = dict(seg_logits=z0 + dz_pt.to(z0.dtype))
                if self.training:
                    with torch.no_grad():
                        res["dz2_rms"] = dz_pt.detach().pow(2).mean().sqrt()
                        res["z0_rms"] = z0.detach().float().pow(2).mean().sqrt()
                        res["gate_b"] = g_b.detach()
                        res["gate_n"] = g_n.detach()
                return res

            h2 = self.cross_out(F.gelu(self.cross_proj(self.cross_norm(f2))))
            dz2_b = self.base_cross_head(h2)
            dz2_n = self.novel_cross_head(h2)
            dz2 = torch.cat([dz2_b, dz2_n], dim=1)  # (M_2, K) fp32

            if (not self.training) or self.cross_mode == "m5" or target is None or tw is None or valid is None:
                dz2_pt = dz2[pi].to(z0.dtype)
                res = dict(seg_logits=z0 + dz2_pt)
                if self.training:
                    with torch.no_grad():
                        res["dz2_rms"] = dz2_pt.detach().float().pow(2).mean().sqrt()
                        res["z0_rms"] = z0.detach().float().pow(2).mean().sqrt()
                return res

            # gd_route or gd_rescoarse during training
            m2 = int(f2.shape[0])
            with torch.no_grad():
                q_u, rho_u, w_bar_u, w_sum_u, valid_u = self._compute_coarse_stats(pi, m2, target, tw, valid)
                rho_pt = rho_u[pi].unsqueeze(1)

            dz2_pt_raw = dz2[pi]
            # Forward-identity, backward-routed residual: interior (rho=1) -> dec2; boundary (rho<1) -> dec0
            dz2_pt_routed = rho_pt * dz2_pt_raw + (1.0 - rho_pt) * dz2_pt_raw.detach()
            z_fuse = z0.float() + dz2_pt_routed

            # Keep diagnostic scalars on GPU to avoid per-step host sync stalls
            v_f = valid_u.float()
            rho_mean_gpu = (rho_u * v_f).sum() / v_f.sum().clamp_min(1.0)
            res = dict(
                seg_logits=z_fuse,
                mean_rho=rho_mean_gpu.detach(),
                dz2_rms=dz2_pt_raw.detach().pow(2).mean().sqrt(),
                z0_rms=z0.detach().float().pow(2).mean().sqrt(),
            )

            if self.cross_mode == "gd_rescoarse":
                # Coarse-pooled frozen z0 + learnable dz2 residual (eliminates double-counting / temperature halving)
                with torch.no_grad():
                    pi_v = pi[valid]
                    w_v = tw[valid].float().unsqueeze(1)
                    z0_sum = torch.zeros((m2, self.num_classes), device=z0.device, dtype=torch.float32)
                    z0_sum.index_add_(0, pi_v, z0[valid].detach().float() * w_v)
                    z0_bar = z0_sum / w_sum_u.clamp_min(1e-8).unsqueeze(1)
                z_coarse = z0_bar + dz2
                log_p = F.log_softmax(z_coarse, dim=-1)
                ce_u = -(q_u * log_p).sum(dim=-1)
                cw = w_bar_u * rho_u * v_f
                res["coarse_loss"] = (ce_u * cw).sum() / cw.sum().clamp_min(1e-6)
            else:
                res["coarse_loss"] = z_fuse.sum() * 0.0
            return res
        finally:
            self._cr.clear()


# Backward-compatible alias for older scripts
GranularityDecoupledWrapper = DualScaleResidualWrapper


def compute_stage2_loss(
    out: dict,
    target: torch.Tensor,
    tw: torch.Tensor,
    valid: torch.Tensor,
    alpha_coarse: float = 0.0,
) -> tuple:
    """Computes unified normalized Stage-2 loss without per-step GPU->CPU .item() sync stalls.

    Returns (total_loss, loss_main_detached_gpu_scalar, loss_coarse_detached_gpu_scalar).
    """
    lg = out["seg_logits"].float()
    # Branchless masked reduction avoids GPU->CPU valid.any() synchronization
    safe_t = target.clamp_min(0)
    ce = F.cross_entropy(lg, safe_t, reduction="none")
    w_v = torch.where(valid, tw, torch.zeros_like(tw))
    loss_main = (ce * w_v).sum() / w_v.sum().clamp_min(1e-6)
    loss_coarse = out.get("coarse_loss", None)
    if alpha_coarse > 0.0 and loss_coarse is not None:
        loss = loss_main + float(alpha_coarse) * loss_coarse
        return loss, loss_main.detach(), loss_coarse.detach()
    return loss_main, loss_main.detach(), loss_main.detach() * 0.0
