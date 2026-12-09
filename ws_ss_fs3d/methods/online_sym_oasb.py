"""Online per-class FIFO superpoint queue for 20-class symmetric original OASB (Eq. 6-7).

Zero offline .npz preprocessing, zero mid-training restarts, zero 3D adjacency magic thresholds:
- Base classes (0..B-1) bridge symmetrically from clean D_base superpoints (q_B = 1.0).
- Novel classes (B..B+N-1) bridge from clean support S superpoints (q_B = 1.0) + high-confidence
  cross-scene unlabeled U superpoints (q_20 >= 0.50), with strictly symmetric per-class capacity.
"""

import torch
import torch.nn.functional as F


class OnlineSymOASBQueue:
    """Strictly symmetric (Base + Novel) online FIFO superpoint bridge bank for Eq. (6)-(7)."""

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

        self.q_base_z = [torch.zeros((0, feat_dim), device=device) for _ in range(self.num_base)]
        self.q_sup_z = [torch.zeros((0, feat_dim), device=device) for _ in range(self.num_novel)]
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
    def _push_fifo(cur_z: torch.Tensor, new_z: torch.Tensor, cap: int) -> torch.Tensor:
        if new_z.shape[0] == 0:
            return cur_z
        out = torch.cat([cur_z, new_z], dim=0)
        return out[-cap:] if out.shape[0] > cap else out

    @staticmethod
    def _push_fifo_pair(cur_z: torch.Tensor, cur_q: torch.Tensor, new_z: torch.Tensor, new_q: torch.Tensor, cap: int) -> tuple:
        if new_z.shape[0] == 0:
            return cur_z, cur_q
        out_z = torch.cat([cur_z, new_z], dim=0)
        out_q = torch.cat([cur_q, new_q], dim=0)
        if out_z.shape[0] > cap:
            out_z, out_q = out_z[-cap:], out_q[-cap:]
        return out_z, out_q

    def _subsample(self, z: torch.Tensor, q: torch.Tensor = None):
        n = z.shape[0]
        if n <= self.max_per_scene:
            return (z, q) if q is not None else z
        idx = torch.linspace(0, n - 1, self.max_per_scene, device=z.device).long()
        return (z[idx], q[idx]) if q is not None else z[idx]

    @torch.no_grad()
    def update_from_support(self, feat_s: torch.Tensor, y_s: torch.Tensor, sp_s: torch.Tensor) -> None:
        z_sp, inv_sp, cnt_sp = self.pool_superpoints(feat_s, sp_s)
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
                z_new = self._subsample(z_sp[sel])
                self.q_sup_z[c - 1] = self._push_fifo(self.q_sup_z[c - 1], z_new, self.sup_cap)

    @torch.no_grad()
    def update_from_base(self, feat_b: torch.Tensor, y_b: torch.Tensor, sp_b: torch.Tensor) -> None:
        z_sp, inv_sp, cnt_sp = self.pool_superpoints(feat_b, sp_b)
        n_sp = z_sp.shape[0]
        for b in range(self.num_base):
            mb = (y_b == b)
            if not mb.any():
                continue
            hit_cnt = torch.zeros((n_sp,), device=self.device, dtype=torch.float32)
            hit_cnt.index_add_(0, inv_sp, mb.float())
            sel = (hit_cnt >= 8.0) & (hit_cnt >= 0.7 * cnt_sp.float())
            if sel.any():
                z_new = self._subsample(z_sp[sel])
                self.q_base_z[b] = self._push_fifo(self.q_base_z[b], z_new, self.base_cap)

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
        c20 = q20.argmax(dim=-1)

        if not use_bridge:
            s_bar = lg_sp
        else:
            s_cols = []
            for k in range(self.num_all):
                if k < self.num_base:
                    zb = self.q_base_z[k]
                    qb = torch.ones((zb.shape[0],), device=self.device)
                else:
                    ci = k - self.num_base
                    zs, zu = self.q_sup_z[ci], self.q_u_z[ci]
                    if zs.shape[0] > 0 and zu.shape[0] > 0:
                        zb = torch.cat([zs, zu], dim=0)
                        qb = torch.cat([torch.ones((zs.shape[0],), device=self.device), self.q_u_q[ci]], dim=0)
                    elif zs.shape[0] > 0:
                        zb = zs
                        qb = torch.ones((zs.shape[0],), device=self.device)
                    else:
                        zb = zu
                        qb = self.q_u_q[ci]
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
        c_bar20 = p_bar20.argmax(dim=-1)
        c_vox = c_bar20[inv_sp]
        p_vox = p_bar20[inv_sp, c_vox]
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
