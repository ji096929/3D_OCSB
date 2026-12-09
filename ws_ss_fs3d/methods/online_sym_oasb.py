"""Online per-class FIFO superpoint queue for 20-class symmetric original OASB (Eq. 3-7).

Zero offline .npz preprocessing, zero mid-training restarts, zero 3D adjacency magic thresholds:
- All 20 classes (clean D_base, clean S, and high-conf cross-scene U) use the exact same model
  posterior probability q_20 as bridge reliability q_B (strict 20-class symmetry, no q_B=1 privilege).
- Strictly follows Original OASB Eq. (3)-(4): confident novel bridges (c20 >= B and q20 >= 0.50)
  belong to the bridge set B and are preserved; all omitted (c20 < B) and uncertain (q20 < 0.50)
  superpoints belong to candidate set C and undergo 20-class symmetric Eq. (6)-(7) bridging.
"""

import torch
import torch.nn.functional as F


class OnlineSymOASBQueue:
    """Strictly symmetric (Base + Novel) online FIFO superpoint bridge bank for Eq. (3)-(7)."""

    def __init__(
        self,
        num_base: int,
        num_novel: int,
        feat_dim: int,
        device: torch.device,
        base_cap: int = 256,
        sup_cap: int = 64,
        u_cap: int = 192,
        max_per_scene: int = 16,
        scale: float = 12.0,
        kappa: float = 1.0,
        topk: int = 16,
        omission_lock: bool = True,
    ):
        self.num_base = int(num_base)
        self.num_novel = int(num_novel)
        self.num_all = self.num_base + self.num_novel
        self.feat_dim = int(feat_dim)
        self.device = device
        self.base_cap = int(base_cap)
        self.sup_cap = int(sup_cap)
        self.u_cap = int(u_cap)
        self.max_per_scene = int(max_per_scene)
        self.scale = float(scale)
        self.kappa = float(kappa)
        self.topk = int(topk)
        self.omission_lock = bool(omission_lock)

        self.q_base_z = [torch.zeros((0, feat_dim), device=device) for _ in range(self.num_base)]
        self.q_base_q = [torch.zeros((0,), device=device) for _ in range(self.num_base)]
        self.q_sup_z = [torch.zeros((0, feat_dim), device=device) for _ in range(self.num_novel)]
        self.q_sup_q = [torch.zeros((0,), device=device) for _ in range(self.num_novel)]
        self.q_u_z = [torch.zeros((0, feat_dim), device=device) for _ in range(self.num_novel)]
        self.q_u_q = [torch.zeros((0,), device=device) for _ in range(self.num_novel)]

    @staticmethod
    def pool_superpoints(feat_v: torch.Tensor, sp_ids: torch.Tensor) -> tuple:
        f_n = F.normalize(feat_v.detach().float(), dim=-1)
        uniq_sp, inv_sp, cnt_sp = torch.unique(sp_ids, return_inverse=True, return_counts=True)
        sp_sum = torch.zeros((uniq_sp.shape[0], f_n.shape[1]), device=f_n.device, dtype=f_n.dtype)
        sp_sum.index_add_(0, inv_sp, f_n)
        z_sp = F.normalize(sp_sum / cnt_sp.float().clamp_min(1.0).unsqueeze(1), dim=-1)
        return z_sp, inv_sp, cnt_sp

    @staticmethod
    def _push_fifo_pair(cur_z: torch.Tensor, cur_q: torch.Tensor, new_z: torch.Tensor, new_q: torch.Tensor, cap: int) -> tuple:
        if new_z.shape[0] == 0:
            return cur_z, cur_q
        out_z = torch.cat([cur_z, new_z], dim=0)
        out_q = torch.cat([cur_q, new_q], dim=0)
        if out_z.shape[0] > cap:
            out_z, out_q = out_z[-cap:], out_q[-cap:]
        return out_z, out_q

    def _subsample(self, z: torch.Tensor, q: torch.Tensor) -> tuple:
        n = z.shape[0]
        if n <= self.max_per_scene:
            return z, q
        idx = torch.linspace(0, n - 1, self.max_per_scene, device=z.device).long()
        return z[idx], q[idx]

    @torch.no_grad()
    def update_from_support(self, feat_s: torch.Tensor, y_s: torch.Tensor, sp_s: torch.Tensor, head) -> None:
        z_sp, inv_sp, cnt_sp = self.pool_superpoints(feat_s, sp_s)
        q20 = F.softmax(head(z_sp), dim=-1)
        n_sp = z_sp.shape[0]
        for c in range(1, self.num_novel + 1):
            mc = (y_s == c)
            if not mc.any():
                continue
            hit_cnt = torch.zeros((n_sp,), device=self.device, dtype=torch.float32)
            hit_cnt.index_add_(0, inv_sp, mc.float())
            sel = (hit_cnt >= 5.0) & (hit_cnt >= 0.5 * cnt_sp.float())
            if not sel.any():
                sel = hit_cnt > 0.0
            if sel.any():
                k_col = self.num_base + c - 1
                z_new, q_new = self._subsample(z_sp[sel], q20[sel, k_col].clamp_min(0.10))
                self.q_sup_z[c - 1], self.q_sup_q[c - 1] = self._push_fifo_pair(
                    self.q_sup_z[c - 1], self.q_sup_q[c - 1], z_new, q_new, self.sup_cap,
                )

    @torch.no_grad()
    def update_from_base(self, feat_b: torch.Tensor, y_b: torch.Tensor, sp_b: torch.Tensor, head) -> None:
        z_sp, inv_sp, cnt_sp = self.pool_superpoints(feat_b, sp_b)
        q20 = F.softmax(head(z_sp), dim=-1)
        n_sp = z_sp.shape[0]
        for b in range(self.num_base):
            mb = (y_b == b)
            if not mb.any():
                continue
            hit_cnt = torch.zeros((n_sp,), device=self.device, dtype=torch.float32)
            hit_cnt.index_add_(0, inv_sp, mb.float())
            pure = (hit_cnt >= 8.0) & (hit_cnt >= 0.7 * cnt_sp.float())
            sel = pure & (q20[:, b] >= 0.50)
            if not sel.any():
                sel = pure
            if sel.any():
                z_new, q_new = self._subsample(z_sp[sel], q20[sel, b].clamp_min(0.10))
                self.q_base_z[b], self.q_base_q[b] = self._push_fifo_pair(
                    self.q_base_z[b], self.q_base_q[b], z_new, q_new, self.base_cap,
                )

    @torch.no_grad()
    def _bridge_one_class(self, s0_k: torch.Tensor, z_sp: torch.Tensor, z_b: torch.Tensor, q_b: torch.Tensor) -> torch.Tensor:
        if z_b.shape[0] == 0:
            return s0_k
        lq = torch.log(q_b.clamp_min(1e-6))
        l1q = torch.log1p(q_b.clamp_min(1e-6))
        sim_bc = self.scale * (z_b @ z_sp.T)
        d_bc = (torch.logaddexp(s0_k.unsqueeze(0), lq.unsqueeze(1) + sim_bc) - l1q.unsqueeze(1)) - s0_k.unsqueeze(0)
        v_pos = F.relu(d_bc)
        if z_b.shape[0] > self.topk:
            tk_v, tk_i = torch.topk(v_pos, k=self.topk, dim=0)
            tk_d = torch.gather(d_bc, 0, tk_i)
            alp = tk_v / (self.kappa + tk_v.sum(dim=0, keepdim=True))
            return s0_k + (alp * tk_d).sum(dim=0)
        alp = v_pos / (self.kappa + v_pos.sum(dim=0, keepdim=True))
        return s0_k + (alp * d_bc).sum(dim=0)

    @torch.no_grad()
    def bridge_and_predict(
        self,
        feat_u: torch.Tensor,
        sp_u: torch.Tensor,
        head,
        use_bridge: bool = True,
        update_u_queue: bool = True,
    ) -> tuple:
        z_sp, inv_sp, cnt_sp = self.pool_superpoints(feat_u, sp_u)
        lg_sp = head(z_sp)
        q20 = F.softmax(lg_sp, dim=-1)
        q20_max, c20 = q20.max(dim=-1)

        if not use_bridge:
            s_bar = lg_sp
        else:
            s_cols = []
            for k in range(self.num_all):
                if k < self.num_base:
                    zb, qb = self.q_base_z[k], self.q_base_q[k]
                else:
                    ci = k - self.num_base
                    zs, qs = self.q_sup_z[ci], self.q_sup_q[ci]
                    zu, qu = self.q_u_z[ci], self.q_u_q[ci]
                    if zs.shape[0] > 0 and zu.shape[0] > 0:
                        zb = torch.cat([zs, zu], dim=0)
                        qb = torch.cat([qs, qu], dim=0)
                    elif zs.shape[0] > 0:
                        zb, qb = zs, qs
                    else:
                        zb, qb = zu, qu
                s_cols.append(self._bridge_one_class(lg_sp[:, k], z_sp, zb, qb))
            s_bar = torch.stack(s_cols, dim=1)

            # Push current crop's high-conf novel superpoints AFTER bridging (zero self-bridging)
            if update_u_queue:
                for ci in range(self.num_novel):
                    k = self.num_base + ci
                    sel = (cnt_sp >= 8) & (c20 == k) & (q20[:, k] >= 0.50)
                    if sel.any():
                        zn, qn = self._subsample(z_sp[sel], q20[sel, k])
                        self.q_u_z[ci], self.q_u_q[ci] = self._push_fifo_pair(
                            self.q_u_z[ci], self.q_u_q[ci], zn, qn, self.u_cap,
                        )

        p_bar20 = F.softmax(s_bar, dim=-1)
        p_bar_max, c_bar20 = p_bar20.max(dim=-1)

        # Original Eq. (3)-(4) Omission-Aware lock: established confident novel bridges (c20 >= B & q20 >= 0.50)
        # belong to B, not omission candidates C, so symmetric base bridging cannot overwrite them.
        if use_bridge and self.omission_lock:
            is_conf_nov = (c20 >= self.num_base) & (q20_max >= 0.50)
            c_bar20 = torch.where(is_conf_nov, c20, c_bar20)
            p_bar_max = torch.where(is_conf_nov, torch.maximum(p_bar_max, q20_max), p_bar_max)

        c_vox = c_bar20[inv_sp]
        p_vox = p_bar_max[inv_sp]
        m_nv = c_vox >= self.num_base
        y_u = torch.where(m_nv, c_vox - self.num_base + 1, torch.full_like(c_vox, -1))
        w_u = torch.where(m_nv, p_vox, torch.zeros_like(p_vox))

        diag = dict(
            fg_ratio=float(m_nv.float().mean().item()),
            flip_to_nov=int(((c20 < self.num_base) & (c_bar20 >= self.num_base)).sum().item()),
            flip_to_base=int(((c20 >= self.num_base) & (c_bar20 < self.num_base)).sum().item()),
            q_base_avg=float(sum(t.shape[0] for t in self.q_base_z) / max(self.num_base, 1)),
            q_unov_avg=float(sum(t.shape[0] for t in self.q_u_z) / max(self.num_novel, 1)),
        )
        return y_u, w_u, diag
