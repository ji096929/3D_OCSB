"""Module 2 v3 Verification: Clean-Bridge Sub-Center + 20-Way Mutual k-NN Diffusion.

Tests the exact root-cause fix identified in v2 per-class diagnostics:
  - Replace leaky EM bridge selection (arg20 >= 0.40, 20% base leakage that hijacked
    bathtub/curtain sub-centers on F0 5s) with clean sum_bg manifold-consistent bridges
    (>= 0.50 / >= 0.60) + optional mild cosine anchor regularization on sub-centers.
  - Same unified algorithm across ALL 4 settings (F0/F1 x 1s/5s), ZERO shot-specific rules.
"""

import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = "/6TB/jh/s3dis_local"
REPO = f"{ROOT}/code/3D_ObjGFS"
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from ws_ss_fs3d.core.paths import setup_sys_path, get_scannet_raw_root
setup_sys_path()
from ws_ss_fs3d.methods.bridging import _fit_anchored_bn_discriminator
from ws_ss_fs3d.obj_gfs.probe_module2_region_prop import (
    gpu_kmeans_cosine, build_cross_scene_mutual_knn, eval_subcenter_logits,
)
from ws_ss_fs3d.obj_gfs.probe_module2_v2 import diffuse, p20_to_pred


def fit_subcenter_anchored(
    base_pools, sup_pools, br_pools, br_weights,
    n_base: int, n_novel: int, dev: torch.device,
    n_sub: int = 4, br_frac: float = 0.0, steps: int = 160,
    w_init=None, b_init=None, w_anchor=None, anchor_l2: float = 0.0,
    bias_l2: float = 0.20, scale: float = 12.0, lr: float = 0.05,
):
    D = base_pools[0].shape[-1]
    C_tot = n_base + n_novel
    if w_init is None:
        W_l = []
        for b in range(n_base):
            W_l.append(gpu_kmeans_cosine(base_pools[b], n_sub, iters=15, seed=42 + b))
        for c in range(n_novel):
            W_l.append(gpu_kmeans_cosine(sup_pools[c], n_sub, iters=15, seed=100 + c))
        W0 = torch.stack(W_l, 0)
        b0 = torch.zeros(C_tot, device=dev, dtype=torch.float32)
    else:
        W0 = w_init.detach().clone()
        b0 = b_init.detach().clone()

    W = torch.nn.Parameter(W0)
    b = torch.nn.Parameter(b0)
    opt = torch.optim.AdamW([W, b], lr=lr, weight_decay=1e-4)
    torch.manual_seed(42)

    bs_c = 24
    for _ in range(steps):
        xs, ys, ws = [], [], []
        for bi in range(n_base):
            pb = base_pools[bi]
            idx = torch.randint(0, pb.shape[0], (bs_c,), device=dev)
            xs.append(pb[idx])
            ys.append(torch.full((bs_c,), bi, dtype=torch.long, device=dev))
            ws.append(torch.ones(bs_c, device=dev))
        for ci in range(n_novel):
            ps = sup_pools[ci]
            has_br = (br_frac > 0.0) and (br_pools is not None) and (br_pools[ci].shape[0] > 0)
            n_br = int(round(bs_c * br_frac)) if has_br else 0
            n_sp = bs_c - n_br
            idx_s = torch.randint(0, ps.shape[0], (n_sp,), device=dev)
            xs.append(ps[idx_s])
            ys.append(torch.full((n_sp,), n_base + ci, dtype=torch.long, device=dev))
            ws.append(torch.ones(n_sp, device=dev))
            if n_br > 0:
                pb_n = br_pools[ci]
                wb_n = br_weights[ci]
                idx_b = torch.randint(0, pb_n.shape[0], (n_br,), device=dev)
                xs.append(pb_n[idx_b])
                ys.append(torch.full((n_br,), n_base + ci, dtype=torch.long, device=dev))
                ws.append(wb_n[idx_b])
        X = torch.cat(xs, 0)
        Y = torch.cat(ys, 0)
        Wt = torch.cat(ws, 0)
        Wn = F.normalize(W, dim=-1)
        sim = torch.einsum("bd,cmd->bcm", X, Wn)
        lg = torch.logsumexp(scale * sim, dim=-1) + b.unsqueeze(0)
        ce = F.cross_entropy(lg, Y, reduction="none")
        loss = (ce * Wt).sum() / Wt.sum().clamp(min=1e-6) + bias_l2 * (b ** 2).mean()
        if anchor_l2 > 0.0 and w_anchor is not None:
            # Keep sub-centers gently anchored to clean Stage-0 support/base prototypes
            loss = loss + anchor_l2 * (1.0 - (Wn * w_anchor).sum(dim=-1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            W.data.copy_(F.normalize(W.data, dim=-1))
    return W.detach(), b.detach()


def main():
    fold = int(sys.argv[1])
    shot = int(sys.argv[2])
    t0 = time.time()
    dev = torch.device("cuda:0")

    cfg = json.load(open(f"{REPO}/ws_ss_fs3d/splits_s1/scannet20_s1_f{fold}_k{shot}.json"))
    sp_obj = cfg["splits"][0]
    u_scenes = sp_obj["unlabeled_all_scans"]
    nov_lut = {int(n): i + 1 for i, n in enumerate(cfg["novel_ids"])}
    nov_names = cfg["novel_names"]

    ck = torch.load(f"{ROOT}/exp/scannet_prep/prep_f{fold}_dec0_dec2.pt", map_location="cpu", weights_only=False)
    dbp = torch.load(f"{ROOT}/exp/scannet_prep/dbase_sp_geoct_f{fold}.pt", map_location="cpu", weights_only=False)
    rc = torch.load(f"{ROOT}/exp/obj_gfs_stage1_probe/semgeom_t65_regions_f{fold}.pt", map_location="cpu", weights_only=False)
    sp_cache, u_map = ck["sp_cache"], ck["u_light_map"]
    A = rc["A"].to(dev)
    reg_scenes = rc["scenes"]
    full_sp_dir = f"{ROOT}/data/scannet_full_sp/f{fold}/train"

    z_db_raw = F.normalize(dbp["z_sp"].float(), dim=-1).to(dev)
    y_db = dbp["y_b"].long().to(dev)
    z_db = F.normalize(z_db_raw @ A, dim=-1)
    base_pools = [z_db[y_db == b] for b in range(10)]

    cz_sp, cz_ob = {c: [] for c in range(1, 11)}, {c: [] for c in range(1, 11)}
    by_sc = {}
    for it in sp_obj["support"]:
        by_sc.setdefault(it["scene_id"], []).append(it)
    for sc, items in by_sc.items():
        zs_raw_t, vs_t = sp_cache[sc]
        sp_full = np.load(os.path.join(full_sp_dir, f"{sc}.npz"))["sp_ids"].astype(np.int32)
        raw_seg = np.load(os.path.join(get_scannet_raw_root(), "train", sc, "segment20.npy")).astype(np.int32)
        raw_inst = np.load(os.path.join(get_scannet_raw_root(), "train", sc, "instance.npy")).astype(np.int32)
        nsp = zs_raw_t.shape[0]
        zs_wh = F.normalize(F.normalize(zs_raw_t.float(), dim=-1).to(dev) @ A, dim=-1).cpu().numpy()
        tot = np.bincount(sp_full, minlength=nsp)
        for it in items:
            oid, iid = int(it["orig_class_id"]), int(it["instance_id"])
            ni = nov_lut[oid]
            m = (raw_seg == oid) & (raw_inst == iid)
            if not m.any(): continue
            bc = np.bincount(sp_full[m], minlength=nsp)
            sel = (vs_t.numpy() > 0) & (bc >= 5) & (bc >= 0.4 * np.maximum(tot, 1))
            if not sel.any(): sel = (vs_t.numpy() > 0) & (bc > 0)
            if sel.any(): cz_sp[ni].append(torch.from_numpy(zs_wh[sel].astype(np.float32)))
            step_s = max(1, int(m.sum()) // 5000)
            z_o = zs_wh[sp_full[m][::step_s]].mean(axis=0)
            z_o = z_o / max(np.linalg.norm(z_o), 1e-6)
            cz_ob[ni].append(torch.from_numpy(z_o.astype(np.float32)))
    sup_sp_pools = [torch.cat(cz_sp[c], 0).to(dev) for c in range(1, 11)]
    sup_ob_pools = [torch.stack(cz_ob[c], 0).to(dev) for c in range(1, 11)]
    sup_mixed = [
        torch.cat([sup_sp_pools[i], sup_ob_pools[i].repeat(max(1, sup_sp_pools[i].shape[0] // sup_ob_pools[i].shape[0]), 1)], 0)
        for i in range(10)
    ]

    rg_z_l, rg_val_l, rg_sc_l, rg_offs = [], [], [], [0]
    u_ridx_list, u_vgt_list = [], []
    for si, sc in enumerate(u_scenes):
        rs = reg_scenes[sc]
        it = u_map[sc]
        r_sp = rs["r_sp"]
        z_r = rs["z_r"].astype(np.float32)
        r_vox = rs["r_vox"]
        n_r = z_r.shape[0]
        rg_z_l.append(torch.from_numpy(z_r))
        rg_val_l.append(r_vox > 0)
        rg_sc_l.append(np.full(n_r, si, dtype=np.int32))
        rg_offs.append(rg_offs[-1] + n_r)
        u_ridx_list.append(r_sp[it["v_sp"]].astype(np.int32))
        u_vgt_list.append(it["v_gt"])

    Z_u = F.normalize(torch.cat(rg_z_l, 0).to(dev), dim=-1)
    val_np = np.concatenate(rg_val_l)
    val_t = torch.from_numpy(val_np).to(dev)
    sc_u = torch.from_numpy(np.concatenate(rg_sc_l)).to(dev)

    def audit(name: str, p_reg: np.ndarray, show_cls: bool = False):
        tp = fp = gn = bs_tot = bs_nov = 0
        ptp = np.zeros(10, np.int64)
        pfp = np.zeros(10, np.int64)
        pfn = np.zeros(10, np.int64)
        for i in range(len(u_scenes)):
            st, ed = rg_offs[i], rg_offs[i + 1]
            vp = p_reg[st:ed][u_ridx_list[i]]
            vgt = u_vgt_list[i]
            kn = vgt >= 0
            m_nv = vp > 0
            gn += int((vgt > 0).sum())
            bs_tot += int((vgt == 0).sum())
            bs_nov += int(((vgt == 0) & m_nv).sum())
            tp += int((m_nv & (vp == vgt)).sum())
            fp += int((m_nv & kn & (vp != vgt)).sum())
            for c in range(1, 11):
                mc = vp == c; gc = vgt == c
                ptp[c - 1] += int((mc & gc).sum())
                pfp[c - 1] += int((mc & kn & (~gc)).sum())
                pfn[c - 1] += int((~mc & gc).sum())
        pr = 100.0 * tp / max(tp + fp, 1)
        rc = 100.0 * tp / max(gn, 1)
        f1 = 2 * pr * rc / max(pr + rc, 1e-6)
        ious = [100.0 * ptp[c] / max(ptp[c] + pfp[c] + pfn[c], 1) for c in range(10)]
        miou = float(np.mean(ious))
        bs_r = 100.0 * bs_nov / max(bs_tot, 1)
        print(f"  F{fold}_{shot}s {name:26s} | mIoU_U={miou:5.2f}% | P={pr:4.1f} R={rc:4.1f} F1={f1:4.1f} | B->N={bs_r:4.1f}%", flush=True)
        if show_cls:
            s_cls = ", ".join([f"{nov_names[c]}:{ious[c]:.1f}" for c in range(10)])
            print(f"    [CLS F{fold}_{shot}s {name}] {s_cls}", flush=True)
        return miou

    S20, _, _, _ = build_cross_scene_mutual_knn(Z_u, sc_u, k=20, gamma=3.0)

    # Baseline M0 + Linear post-EM Mutual k-NN (A1)
    torch.manual_seed(42)
    W0, b0 = _fit_anchored_bn_discriminator(base_pools, sup_mixed, None, None, 10, 10, dev, br_frac=0.0, steps=180, bias_l2=0.20)
    W_em, b_em = W0.clone(), b0.clone()
    for _ in range(2):
        with torch.no_grad():
            lg = 12.0 * (Z_u @ W_em.T) + b_em
            qm = F.softmax(torch.cat([torch.logsumexp(lg[:, :10], 1, keepdim=True), lg[:, 10:]], 1), dim=1)
            cm = qm.argmax(1)
            bp, bw = [], []
            for c in range(1, 11):
                ii = torch.nonzero(val_t & (cm == c) & (qm[:, c] >= 0.50), as_tuple=False).squeeze(-1)
                if ii.numel() > 2048:
                    ii = ii[torch.argsort(qm[ii, c])[torch.linspace(0, ii.numel() - 1, 2048, device=dev).long()]]
                bp.append(Z_u[ii]); bw.append(qm[ii, c])
        W_em, b_em = _fit_anchored_bn_discriminator(base_pools, sup_mixed, bp, bw, 10, 10, dev, br_frac=0.5, steps=120, w_init=W_em, b_init=b_em, bias_l2=0.20)
    with torch.no_grad():
        lg_em = 12.0 * (Z_u @ W_em.T) + b_em
        P_em_11 = F.softmax(torch.cat([torch.logsumexp(lg_em[:, :10], 1, keepdim=True), lg_em[:, 10:]], 1), dim=1)
        P_em_20 = F.softmax(lg_em, dim=1)
        cb0 = P_em_11.argmax(1).cpu().numpy()
        audit("M0_DiscEM(base)", np.where(val_np & (cb0 > 0), cb0, -1))
        F20_m0 = diffuse(S20, P_em_20, alpha=0.80, iters=20)
        ps0, _ = p20_to_pred(F20_m0, "sum_bg")
        pa0, _ = p20_to_pred(F20_m0, "argmax20")
        audit("A1_LinEM_Mut20_sumBG", np.where(val_np & (ps0.cpu().numpy() > 0), ps0.cpu().numpy(), -1))
        audit("A1_LinEM_Mut20_arg20", np.where(val_np & (pa0.cpu().numpy() > 0), pa0.cpu().numpy(), -1))

    # Clean-Bridge Sub-Center Classifier (M=2, M=4) with clean sum_bg bridges & mild anchor reg!
    def run_subc(tag, n_sub, br_tau, anchor_l2, br_frac, diff_r1=True, show_cls=False):
        W_s, b_s = fit_subcenter_anchored(base_pools, sup_mixed, None, None, 10, 10, dev, n_sub=n_sub, br_frac=0.0, steps=180)
        W_anch = W_s.clone()
        for r_i in range(2):
            with torch.no_grad():
                P20 = F.softmax(eval_subcenter_logits(Z_u, W_s, b_s), dim=1)
                if r_i == 0 or not diff_r1:
                    F_cur = P20
                else:
                    F_cur = diffuse(S20, P20, alpha=0.75, iters=20)
                F_n = F_cur / F_cur.sum(dim=1, keepdim=True).clamp(min=1e-6)
                # CLEAN sum_bg bridge selection (eliminates 20% base leakage!)
                bg_c = F_n[:, :10].sum(dim=1, keepdim=True)
                F11 = torch.cat([bg_c, F_n[:, 10:]], dim=1)
                cm = F11.argmax(1)
                bp, bw = [], []
                for c in range(1, 11):
                    ii = torch.nonzero(val_t & (cm == c) & (F11[:, c] >= br_tau), as_tuple=False).squeeze(-1)
                    if ii.numel() > 2048:
                        ii = ii[torch.argsort(F11[ii, c])[torch.linspace(0, ii.numel() - 1, 2048, device=dev).long()]]
                    bp.append(Z_u[ii]); bw.append(F11[ii, c])
            W_s, b_s = fit_subcenter_anchored(
                base_pools, sup_mixed, bp, bw, 10, 10, dev, n_sub=n_sub,
                br_frac=br_frac, steps=130, w_init=W_s, b_init=b_s,
                w_anchor=W_anch, anchor_l2=anchor_l2,
            )
        with torch.no_grad():
            P20_f = F.softmax(eval_subcenter_logits(Z_u, W_s, b_s), dim=1)
            F20_f = diffuse(S20, P20_f, alpha=0.80, iters=20)
            ps, _ = p20_to_pred(F20_f, "sum_bg")
            pa, _ = p20_to_pred(F20_f, "argmax20")
            # Geometric middle-ground BG score: logsumexp(base) vs sum(base) -> already tested via power p=2 norm of base!
            F20n = F20_f / F20_f.sum(dim=1, keepdim=True).clamp(min=1e-6)
            bg_l2 = F20n[:, :10].pow(2).sum(dim=1, keepdim=True).sqrt()
            pm = torch.cat([bg_l2, F20n[:, 10:]], dim=1).argmax(1)
            audit(f"{tag}_sumBG", np.where(val_np & (ps.cpu().numpy() > 0), ps.cpu().numpy(), -1), show_cls=show_cls)
            audit(f"{tag}_l2BG", np.where(val_np & (pm.cpu().numpy() > 0), pm.cpu().numpy(), -1), show_cls=show_cls)
            audit(f"{tag}_arg20", np.where(val_np & (pa.cpu().numpy() > 0), pa.cpu().numpy(), -1))
        return P20_f

    P_s2 = run_subc("V1_SubC2_Clean50", n_sub=2, br_tau=0.50, anchor_l2=0.0, br_frac=0.50)
    P_s4 = run_subc("V2_SubC4_Clean50", n_sub=4, br_tau=0.50, anchor_l2=0.0, br_frac=0.50, show_cls=True)
    P_s4a = run_subc("V3_SubC4_Anc10_55", n_sub=4, br_tau=0.55, anchor_l2=0.10, br_frac=0.40, show_cls=True)
    P_s4b = run_subc("V4_SubC4_NoR1Diff", n_sub=4, br_tau=0.50, anchor_l2=0.05, br_frac=0.50, diff_r1=False)

    # Also test exact A1_LinEM + V3_SubC4 blend (20-way symmetric) -> unified multi-scale classifier!
    with torch.no_grad():
        for name, P_sc in [("Hyb_Lin+V2", P_s4), ("Hyb_Lin+V3", P_s4a)]:
            F20_h = diffuse(S20, 0.5 * P_em_20 + 0.5 * P_sc, alpha=0.80, iters=20)
            F20n = F20_h / F20_h.sum(dim=1, keepdim=True).clamp(min=1e-6)
            ps, _ = p20_to_pred(F20n, "sum_bg")
            bg_l2 = F20n[:, :10].pow(2).sum(dim=1, keepdim=True).sqrt()
            pm = torch.cat([bg_l2, F20n[:, 10:]], dim=1).argmax(1)
            audit(f"{name}_sumBG", np.where(val_np & (ps.cpu().numpy() > 0), ps.cpu().numpy(), -1))
            audit(f"{name}_l2BG", np.where(val_np & (pm.cpu().numpy() > 0), pm.cpu().numpy(), -1))

    print(f"[F{fold}_{shot}s MODULE 2 V3 DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
