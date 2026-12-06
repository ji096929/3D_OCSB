import os, sys, json, time, gc
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/data01/jh/code/3D_OCSB_v2")
sys.path.insert(0, "/tmp")
from probe_vlm_ocsb import (
    CACHE_PT, FULL_SP_DIR, PREP_DIR, SPLITS_DIR, DATA_DIR,
    build_regionplc_scannet20, vlm_forward_pts, eval_pred, dev,
)
from probe_vlm_ocsb_v3 import run_mm_ocsb_matched
from ws_ss_fs3d.ocsb_v2.export_mp_ablation import score_fg_attn_glob
from ws_ss_fs3d.ocsb_v1.ocsb_core import project_voxels, build_support_negative_controls_eq8
from ws_ss_fs3d.ocsb_v2.ablate_zero_train import load_adapt_scene
from ws_ss_fs3d.core.eval import map_raw_to_novel_labels


@torch.no_grad()
def run_gfsvl_faithful(z_vl, v_u, offs, T_base, T_nov, sup_vl_multi, ps_th=0.60, ai_th=0.90):
    """Strictly faithful GFS-VL (CVPR'25 train.py lines 1265-1485) adapted to unlabeled scenes U:
      - 20-class VLM prediction; base predictions (0..B-1) are LOCKED as BG and NEVER overwritten by AI!
      - PS: per-scene class mean vs support multi-prototypes (max cosine >= ps_th)
      - AI: per-scene updated prototypes (current room PS-kept mean if present, else support global mean),
            applied ONLY to PS-dropped uncertain superpoints (not VLM base predictions!).
    """
    R = z_vl.shape[0]
    B, N = T_base.shape[0], T_nov.shape[0]
    T_all = torch.cat([T_base, T_nov], dim=0)
    raw_pred = (z_vl @ T_all.T).argmax(dim=1)  # 0..B-1 base, B..B+N-1 novel
    p_glob_sup = torch.stack([F.normalize(m.mean(dim=0), dim=-1) for m in sup_vl_multi], dim=0)  # (N, 512)
    p_out = torch.full((R,), -1, dtype=torch.long, device=dev)

    for i in range(len(offs) - 1):
        st, ed = offs[i], offs[i + 1]
        vm = v_u[st:ed]
        rp = raw_pred[st:ed]
        zu = z_vl[st:ed]
        is_vlm_base = rp < B
        pred_u = torch.full_like(rp, -1)
        cur_protos = {}
        # PS: per-scene novel filtering
        for c in range(1, N + 1):
            m = vm & (rp == (B + c - 1))
            if not m.any():
                continue
            mu = F.normalize(zu[m].mean(dim=0), dim=-1)
            sim = float((mu.unsqueeze(0) @ sup_vl_multi[c - 1].T).max().item())
            if sim >= ps_th:
                pred_u[m] = c
                cur_protos[c] = mu
        # AI: per-scene updated prototypes, ONLY on PS-dropped uncertain superpoints (NOT VLM base!)
        upd = torch.stack([cur_protos[c] if c in cur_protos else p_glob_sup[c - 1] for c in range(1, N + 1)], dim=0)
        unc = vm & (pred_u < 0) & (~is_vlm_base)
        if unc.any():
            max_s, max_c = (zu[unc] @ upd.T).max(dim=1)
            keep = max_s >= ai_th
            if keep.any():
                idx_u = torch.nonzero(unc, as_tuple=False).squeeze(-1)[keep]
                pred_u[idx_u] = max_c[keep] + 1
        p_out[st:ed] = pred_u
    return p_out.cpu().numpy()


@torch.no_grad()
def run_mm_ocsb_variant(
    z_joint, z_vl, valid_sp,
    p_j_fg, sb_j, p_j_bg,
    T_bg, T_fg,
    neg_j, neg_vl,
    alpha_txt=0.6, tau_vis=0.15, bridge_space="joint", kappa=1.0,
    top_k_neg=32, top_k_bridge=16, max_bridges=2048, chunk_size=4096,
):
    """Tests bridge_space='vlm' vs 'joint' and higher kappa / stronger CSR on identical variance-matched s0."""
    R, N = z_joint.shape[0], p_j_fg.shape[0]
    B = p_j_bg.shape[0]
    sb_v_u = (z_joint @ p_j_bg.T) / tau_vis
    sf_v_u = score_fg_attn_glob(z_joint, p_j_fg, sb_j, tau=tau_vis, tau_p=tau_vis)
    sv_u = torch.cat([sb_v_u, sf_v_u], dim=1)
    st_u = torch.cat([z_vl @ T_bg.T, z_vl @ T_fg.T], dim=1)
    scale_t = float((sv_u - sv_u.mean(1, keepdim=True))[valid_sp].std().item() /
                    max(1e-6, (st_u - st_u.mean(1, keepdim=True))[valid_sp].std().item()))

    def score_20(zj, zv):
        sv = torch.cat([(zj @ p_j_bg.T) / tau_vis, score_fg_attn_glob(zj, p_j_fg, sb_j, tau=tau_vis, tau_p=tau_vis)], dim=1)
        st = torch.cat([zv @ T_bg.T, zv @ T_fg.T], dim=1)
        st_m = (st - st.mean(1, keepdim=True)) * scale_t + sv.mean(1, keepdim=True)
        s20 = (1.0 - alpha_txt) * sv + alpha_txt * st_m
        return s20[:, :B], s20[:, B:]

    s0_b20, s0_f = score_20(z_joint, z_vl)
    s0_bg = torch.logsumexp(s0_b20, dim=1)
    s0 = torch.cat([s0_bg.unsqueeze(1), s0_f], dim=1)
    q_R = F.softmax(s0, dim=1)
    c0_hat = q_R.argmax(dim=1)

    tau_b = torch.zeros((N,), dtype=z_joint.dtype, device=dev)
    for c in range(1, N + 1):
        zDj, zDv = neg_j[c], neg_vl[c]
        if zDj.shape[0] > 0:
            sbD, sfD = score_20(zDj, zDv)
            qDc = F.softmax(torch.cat([torch.logsumexp(sbD, dim=1, keepdim=True), sfD], dim=1), dim=1)[:, c]
            tau_b[c - 1] = torch.quantile(qDc, 0.999)
        else:
            tau_b[c - 1] = 0.50

    best_fg = (q_R[:, 1:] / tau_b.clamp_min(1e-4).unsqueeze(0)).argmax(dim=1)
    bridges = {}
    for c in range(1, N + 1):
        idx = torch.nonzero(valid_sp & (best_fg == (c - 1)) & (q_R[:, c] >= tau_b[c - 1]), as_tuple=False).squeeze(-1)
        if idx.numel() > max_bridges:
            ord_i = torch.argsort(q_R[idx, c])
            idx = idx[ord_i][torch.linspace(0, idx.numel() - 1, steps=max_bridges, device=dev).long()]
        bridges[c] = idx

    z_br = z_vl if bridge_space == "vlm" else z_joint
    neg_br = neg_vl if bridge_space == "vlm" else neg_j

    s_bar_cols = [s0[:, 0]]
    for c in range(1, N + 1):
        b_idx = bridges[c]
        Mb = b_idx.numel()
        if Mb == 0:
            s_bar_cols.append(s0[:, c])
            continue
        z_B = z_br[b_idx]
        q_B = q_R[b_idx, c].clamp_min(1e-6)
        log_qB, log_1pqB = torch.log(q_B), torch.log1p(q_B)
        zDj, zDv, zDb = neg_j[c], neg_vl[c], neg_br[c]
        Md = zDj.shape[0]
        if Md > 0:
            sbD, sfD = score_20(zDj, zDv)
            sD_all = torch.cat([torch.logsumexp(sbD, dim=1, keepdim=True), sfD], dim=1)
            m_nc = torch.ones((N + 1,), dtype=torch.bool, device=dev)
            m_nc[c] = False
            sD_neg = sD_all[:, m_nc].max(dim=1).values
            base_nll = F.softplus(sD_all[:, c] - sD_neg)
            k_eff = min(top_k_neg, Md)
            top_vals = None
            for dst in range(0, Md, chunk_size):
                ded = min(dst + chunk_size, Md)
                s0_Dc = sD_all[dst:ded, c]
                sim_BD = (z_B @ zDb[dst:ded].T) / tau_vis
                sB_Dc = torch.logaddexp(s0_Dc.unsqueeze(0), log_qB.unsqueeze(1) + sim_BD) - log_1pqB.unsqueeze(1)
                err = F.relu(F.softplus(sB_Dc - sD_neg[dst:ded].unsqueeze(0)) - base_nll[dst:ded].unsqueeze(0))
                ct = torch.topk(err, k=min(k_eff, ded - dst), dim=1).values
                top_vals = ct if top_vals is None else torch.topk(torch.cat([top_vals, ct], dim=1), k=k_eff, dim=1).values
            eta_B = top_vals.mean(dim=1)
        else:
            eta_B = torch.zeros((Mb,), dtype=z_joint.dtype, device=dev)

        sp_to_b = torch.full((R,), -1, dtype=torch.long, device=dev)
        sp_to_b[b_idx] = torch.arange(Mb, device=dev)
        s_bar_c = torch.empty((R,), dtype=z_joint.dtype, device=dev)
        for st in range(0, R, chunk_size):
            ed = min(st + chunk_size, R)
            s0_Cr = s0[st:ed, c]
            sim_BC = (z_B @ z_br[st:ed].T) / tau_vis
            dBC = (torch.logaddexp(s0_Cr.unsqueeze(0), log_qB.unsqueeze(1) + sim_BC) - log_1pqB.unsqueeze(1)) - s0_Cr.unsqueeze(0)
            V_pos = F.relu(dBC - eta_B.unsqueeze(1))
            b_loc = sp_to_b[st:ed]
            hs = b_loc >= 0
            if hs.any():
                cols = torch.nonzero(hs, as_tuple=False).squeeze(-1)
                V_pos[b_loc[cols], cols] = 0.0
            if Mb > top_k_bridge:
                tk_v, tk_i = torch.topk(V_pos, k=top_k_bridge, dim=0)
                tk_d = torch.gather(dBC, 0, tk_i)
                alp = tk_v / (kappa + tk_v.sum(dim=0, keepdim=True))
                s_bar_c[st:ed] = s0_Cr + (alp * tk_d).sum(dim=0)
            else:
                alp = V_pos / (kappa + V_pos.sum(dim=0, keepdim=True))
                s_bar_c[st:ed] = s0_Cr + (alp * dBC).sum(dim=0)
        s_bar_cols.append(s_bar_c)

    s_bar = torch.stack(s_bar_cols, dim=1)
    c_bar = s_bar.argmax(dim=1)
    # Also compute BG-protected bridging: only allow bridging to flip if s_bar_c - s0_c is supported, or compare raw
    p0 = torch.where(valid_sp & (c0_hat > 0), c0_hat, torch.full_like(c0_hat, -1)).cpu().numpy()
    p_bar = torch.where(valid_sp & (c_bar > 0), c_bar, torch.full_like(c_bar, -1)).cpu().numpy()
    return p0, p_bar


def main():
    t0 = time.time()
    payload = torch.load(CACHE_PT, map_location="cpu", weights_only=False)
    T20 = payload["T20"].to(dev)
    sp_vlm = payload["sp_vlm"]
    P_vl_base_map = payload["P_vl_base"]

    vlm_cfg, vlm_model, _ = build_regionplc_scannet20()
    sup_vlm_cache = {}
    def get_sup_vlm_pts(sc):
        if sc not in sup_vlm_cache:
            sc_dir = os.path.join(DATA_DIR, sc)
            coord = np.load(os.path.join(sc_dir, "coord.npy")).astype(np.float32)
            color = np.load(os.path.join(sc_dir, "color.npy")).astype(np.float32)
            sup_vlm_cache[sc] = vlm_forward_pts(vlm_model, vlm_cfg, coord, color).cpu()
        return sup_vlm_cache[sc]

    for fold in [0, 1]:
        ck = torch.load(f"{PREP_DIR}/prep_f{fold}_dec0_dec2.pt", map_location="cpu", weights_only=False)
        P3d_b = ck["P_base10"].to(dev)
        Pvl_b = P_vl_base_map[fold].to(dev)
        sp_cache, u_map = ck["sp_cache"], ck["u_light_map"]
        for shot in [1, 5]:
            cfg = json.load(open(f"{SPLITS_DIR}/scannet20_s1_f{fold}_k{shot}.json"))
            sp_obj = cfg["splits"][0]
            b_ids, n_ids, n_names = cfg["base_ids"], cfg["novel_ids"], cfg["novel_names"]
            N = len(n_ids)
            T_b, T_n = T20[b_ids], T20[n_ids]
            u_sc = sp_obj["unlabeled_all_scans"]
            sup_sc = sorted(set(it["scene_id"] for it in sp_obj["support"]))
            sup_mem = dict(load_adapt_scene((sc, f"{FULL_SP_DIR}/f{fold}", n_ids, "dec0_dec2")) for sc in sup_sc)
            by_sc = {}
            for it in sp_obj["support"]:
                by_sc.setdefault(it["scene_id"], []).append(it)

            sum_j = torch.zeros((N, 704), dtype=torch.float64, device=dev)
            cnt_fg = torch.zeros((N,), dtype=torch.float64, device=dev)
            cls_j_inst = {c: [] for c in range(1, N + 1)}
            cls_vl_inst = {c: [] for c in range(1, N + 1)}
            zvl_sl, zj_sl, y_sl, r_sl, vsp_sl, nsp_sl = [], [], [], [], [], []
            for sc in sup_sc:
                it_sc = sup_mem[sc]
                z3 = project_voxels(torch.from_numpy(it_sc["h_vox"].astype(np.float32)).to(dev), None)
                inv = np.load(f"{FULL_SP_DIR}/f{fold}/train/{sc}.npz")["inverse_idx"]
                fidx = np.zeros(z3.shape[0], dtype=np.int32)
                fidx[inv] = np.arange(inv.shape[0], dtype=np.int32)
                zvl = get_sup_vlm_pts(sc)[fidx].to(dev)
                zj = F.normalize(torch.cat([z3, zvl], dim=-1), dim=-1)
                vr, vi, vs = it_sc["v_raw"], it_sc["v_inst"], it_sc["v_sp"]
                vg = map_raw_to_novel_labels(vr, n_ids)
                sl = np.full(z3.shape[0], -1, np.int32)
                sl[vg == 0] = 0
                for s_it in by_sc[sc]:
                    cid, iid, ni = s_it["orig_class_id"], s_it["instance_id"], s_it["novel_idx"]
                    m = ((vr == cid) & (vi == iid)) if iid >= 0 else (vr == cid)
                    sl[m] = ni
                    if m.any():
                        mi = torch.from_numpy(np.nonzero(m)[0]).to(dev)
                        sum_j[ni - 1] += zj[mi].double().sum(dim=0)
                        cnt_fg[ni - 1] += float(mi.numel())
                        cls_j_inst[ni].append(F.normalize(zj[mi].mean(dim=0), dim=-1))
                        cls_vl_inst[ni].append(F.normalize(zvl[mi].mean(dim=0), dim=-1))
                zvl_sl.append(zvl); zj_sl.append(zj)
                y_sl.append(torch.from_numpy(sl).to(dev)); r_sl.append(torch.from_numpy(vr.astype(np.int32)).to(dev))
                vsp_sl.append(torch.from_numpy(vs.astype(np.int64)).to(dev)); nsp_sl.append(int(it_sc["n_sp"]))
                del z3

            pj_fg = F.normalize((sum_j / cnt_fg.clamp_min(1.0).unsqueeze(1)).float(), dim=-1)
            pj_bg = F.normalize(torch.cat([P3d_b, Pvl_b], dim=-1), dim=-1)
            sb_j = [torch.stack(cls_j_inst[c], dim=0) if (shot > 1 and len(cls_j_inst[c]) > 1) else pj_fg[c - 1].unsqueeze(0) for c in range(1, N + 1)]
            sup_vl_multi = [torch.stack(cls_vl_inst[c], dim=0) for c in range(1, N + 1)]
            neg_j = build_support_negative_controls_eq8(zj_sl, y_sl, r_sl, vsp_sl, nsp_sl, N)
            neg_vl = build_support_negative_controls_eq8(zvl_sl, y_sl, r_sl, vsp_sl, nsp_sl, N)
            del zvl_sl, zj_sl, y_sl, r_sl, vsp_sl, nsp_sl, sup_mem
            torch.cuda.empty_cache()

            z3_l, zvl_l, v_l, gt_l, offs = [], [], [], [], [0]
            for sc in u_sc:
                zs3, vs = sp_cache[sc]
                z3_l.append(zs3); zvl_l.append(sp_vlm[sc].float()); v_l.append(vs)
                gt_l.append(u_map[sc]["sp_gt"]); offs.append(offs[-1] + int(u_map[sc]["n_sp"]))
            z3_u = torch.cat(z3_l, 0).to(dev)
            zvl_u = torch.cat(zvl_l, 0).to(dev)
            zj_u = F.normalize(torch.cat([z3_u, zvl_u], dim=-1), dim=-1)
            v_u = torch.cat(v_l, 0).to(dev)
            gt = np.concatenate(gt_l, 0)
            del z3_l, zvl_l, z3_u

            pfx = f"SN F{fold}k{shot}"
            print(f"================ {pfx} ================", flush=True)
            p_gfs = run_gfsvl_faithful(zvl_u, v_u, offs, T_b, T_n, sup_vl_multi, ps_th=0.60, ai_th=0.90)
            eval_pred(f"{pfx} GFSVL_faithful", p_gfs, gt, N)

            p0, p_j1 = run_mm_ocsb_variant(zj_u, zvl_u, v_u, pj_fg, sb_j, pj_bg, T_b, T_n, neg_j, neg_vl, alpha_txt=0.6, bridge_space="joint", kappa=1.0)
            iou0 = eval_pred(f"{pfx} DualP0(at=0.6)", p0, gt, N)
            iou_j1 = eval_pred(f"{pfx} Bridge_joint_k1", p_j1, gt, N)

            _, p_v1 = run_mm_ocsb_variant(zj_u, zvl_u, v_u, pj_fg, sb_j, pj_bg, T_b, T_n, neg_j, neg_vl, alpha_txt=0.6, bridge_space="vlm", kappa=1.0)
            eval_pred(f"{pfx} Bridge_vlm_k1", p_v1, gt, N)

            _, p_v3 = run_mm_ocsb_variant(zj_u, zvl_u, v_u, pj_fg, sb_j, pj_bg, T_b, T_n, neg_j, neg_vl, alpha_txt=0.6, bridge_space="vlm", kappa=3.0)
            eval_pred(f"{pfx} Bridge_vlm_k3", p_v3, gt, N)

            diffs = " ".join(f"{n[:4]}:{a:.1f}->{b:.1f}" for n, a, b in zip(n_names, iou0, iou_j1))
            print(f"   [P0->BrJ1] {diffs}", flush=True)

            del zj_u, zvl_u, v_u, neg_j, neg_vl
            torch.cuda.empty_cache()
        del ck
        gc.collect()
    print(f"DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
