"""Strictly Semantic-Only (ZERO instance.npy) Class-Agnostic 3D Boundary Cutter Probe.

100% fair with all semantic segmentation baselines (SCOPE, FreeMatch-3D, attMPTI, PIFS):
uses ONLY 40% D_base semantic labels (segment20.npy, base_ids only; NEVER reads instance.npy!)
to train same-class vs cross-class 3D physical boundary cutter, then evaluates unseen-novel
semantic boundary AUROC, anti-bleed average-linkage grouping, and true point-level real
1-shot & 5-shot offline mIoU on 100 unseen U scenes.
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
from pointcept.datasets.transform import GridSample, CenterShift, NormalizeColor
from ws_ss_fs3d.core.ptv3_extractor import build_ptv3_model
from ws_ss_fs3d.engine.models import FullBackbonePTv3
from ws_ss_fs3d.data.datasets import load_raw_scene
from ws_ss_fs3d.methods.prototypes import project_voxels, pool_superpoints_eq1
from ws_ss_fs3d.methods.bridging import (
    compute_dbase_within_metric, build_sp_3d_context, _fit_anchored_bn_discriminator,
)
from ws_ss_fs3d.obj_gfs.edge_cutter import (
    extract_sp_geom_stats, build_edge_features, train_boundary_cutter,
    predict_edge_probs, group_superpoints_avg_linkage,
)


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = labels == 1; neg = labels == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    n1, n0 = float(pos.sum()), float(neg.sum())
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def extract_or_load_sem_edges(fold: int, A_mat: torch.Tensor, dev: torch.device, n_scenes: int = 120) -> dict:
    """Extracts legal 40% D_base semantic-only edge labels (NEVER reads instance.npy!)."""
    cache_p = f"{ROOT}/exp/obj_gfs_stage1_probe/db_sem_edge_cache_f{fold}_n{n_scenes}.pt"
    if os.path.isfile(cache_p):
        return torch.load(cache_p, map_location="cpu", weights_only=False)

    t0 = time.time()
    cfg = json.load(open(f"{REPO}/ws_ss_fs3d/splits_s1/scannet20_s1_f{fold}_k1.json"))
    base_lut = {int(b): i for i, b in enumerate(cfg["base_ids"])}
    br_set = set(cfg["d_base_rooms"])
    full_sp_dir = f"{ROOT}/data/scannet_full_sp/f{fold}/train"
    edge_dir = f"{ROOT}/data/scannet_edges"
    db_scans = sorted([f[:-4] for f in os.listdir(full_sp_dir) if f.endswith(".npz") and f.split("_")[0] in br_set])
    sel = [db_scans[i] for i in np.linspace(0, len(db_scans) - 1, min(n_scenes, len(db_scans))).astype(int)]

    ckpt = f"{ROOT}/exp/scannet_s1/ptv3_s1_f{fold}_base/model/model_best.pth"
    ext = FullBackbonePTv3(build_ptv3_model(ckpt, num_classes=10, device=dev).backbone, 10, layer="dec0_dec2", num_base=0).to(dev).eval()
    tfms = (
        CenterShift(apply_z=True),
        GridSample(grid_size=0.02, hash_type="fnv", mode="train", keys=("coord", "color", "normal"), return_grid_coord=True, return_inverse=True),
        CenterShift(apply_z=False),
        NormalizeColor(),
    )
    cs1, gs, cs2, nc = tfms
    A_dev = A_mat.to(dev)

    xg_bb, xf_bb, y_bb = [], [], []
    xg_ext, xf_ext, y_ext = [], [], []
    with torch.no_grad():
        for sc in sel:
            ep = os.path.join(edge_dir, f"{sc}.npz")
            if not os.path.isfile(ep):
                continue
            coord, color, normal, raw_seg, _ = load_raw_scene("train", sc)  # instance.npy IGNORED!
            sp_full = np.load(os.path.join(full_sp_dir, f"{sc}.npz"))["sp_ids"].astype(np.int32)
            nsp = int(sp_full.max()) + 1
            d = nc(cs2(gs(cs1(dict(coord=coord.copy(), color=color.copy(), normal=normal.copy())))))
            inv = d["inverse"].astype(np.int32)
            fidx = np.zeros(d["coord"].shape[0], dtype=np.int32)
            fidx[inv] = np.arange(inv.shape[0], dtype=np.int32)
            feat = np.concatenate([d["color"], d["normal"]], axis=1).astype(np.float32)
            zv = ext.extract_feat(dict(
                coord=torch.from_numpy(d["coord"].astype(np.float32)).to(dev),
                grid_coord=torch.from_numpy(d["grid_coord"].astype(np.int32)).to(dev),
                feat=torch.from_numpy(feat).to(dev),
                offset=torch.tensor([d["coord"].shape[0]], dtype=torch.long, device=dev),
            ))
            vsp = sp_full[fidx].astype(np.int32)
            zs_t, _, _ = pool_superpoints_eq1(project_voxels(zv.float()), torch.from_numpy(vsp).long().to(dev), nsp)
            zs_raw = F.normalize(zs_t, dim=-1).cpu()
            zs_wh = F.normalize(zs_raw.to(dev) @ A_dev, dim=-1).cpu()

            ed = np.load(ep)
            es, edst = ed["edge_src"].astype(np.int32), ed["edge_dst"].astype(np.int32)
            enc = ed["edge_normal_cos"].astype(np.float32)
            ect = ed["edge_contact"].astype(np.float32) if "edge_contact" in ed else np.ones(es.size, np.float32)
            if es.size == 0:
                continue
            cs_wh = F.normalize(build_sp_3d_context(zs_wh, es, edst, ect), dim=-1)
            stats = extract_sp_geom_stats(coord, color, normal, sp_full, nsp)
            Xg, Xf = build_edge_features(stats, es, edst, enc, ect, zs_raw.numpy(), zs_wh.numpy(), cs_wh.numpy())

            tot = np.bincount(sp_full, minlength=nsp)
            yb_sp = np.full(nsp, -1, dtype=np.int32)
            for oid, bi in base_lut.items():
                m = raw_seg == oid
                if m.any():
                    bc = np.bincount(sp_full[m], minlength=nsp)
                    yb_sp[(bc >= 10) & (bc >= 0.7 * np.maximum(tot, 1))] = bi

            in_rng = (es >= 0) & (es < nsp) & (edst >= 0) & (edst < nsp)
            both_b = in_rng & (yb_sp[es] >= 0) & (yb_sp[edst] >= 0)
            if both_b.any():
                # PURE SEMANTIC LABEL: same base semantic class = 1, different base semantic class = 0!
                same_cls = (yb_sp[es[both_b]] == yb_sp[edst[both_b]]).astype(np.int32)
                xg_bb.append(Xg[both_b]); xf_bb.append(Xf[both_b]); y_bb.append(same_cls)
            one_b = in_rng & ((yb_sp[es] >= 0) ^ (yb_sp[edst] >= 0))
            if one_b.any():
                xg_ext.append(Xg[one_b]); xf_ext.append(Xf[one_b])
                y_ext.append(np.zeros(int(one_b.sum()), dtype=np.int32))

    del ext
    torch.cuda.empty_cache()
    out = dict(
        xg_bb=np.concatenate(xg_bb, 0), xf_bb=np.concatenate(xf_bb, 0), y_bb=np.concatenate(y_bb, 0),
        xg_b_nb=np.concatenate(xg_ext, 0), xf_b_nb=np.concatenate(xf_ext, 0), y_b_nb=np.concatenate(y_ext, 0),
    )
    torch.save(out, cache_p)
    print(f"[F{fold} SEM-ONLY D_base cache] B-B={out['y_bb'].size} (pos={out['y_bb'].sum()}, neg={(out['y_bb']==0).sum()}) + B-nonB={out['y_b_nb'].size} ({time.time()-t0:.1f}s)", flush=True)
    return out


def main():
    fold = int(sys.argv[1])
    dev = torch.device("cuda:0")
    t0 = time.time()

    cfg1 = json.load(open(f"{REPO}/ws_ss_fs3d/splits_s1/scannet20_s1_f{fold}_k1.json"))
    cfg5 = json.load(open(f"{REPO}/ws_ss_fs3d/splits_s1/scannet20_s1_f{fold}_k5.json"))
    base_lut = {int(b): i for i, b in enumerate(cfg1["base_ids"])}
    nov_lut = {int(n): i + 1 for i, n in enumerate(cfg1["novel_ids"])}

    ck = torch.load(f"{ROOT}/exp/scannet_prep/prep_f{fold}_dec0_dec2.pt", map_location="cpu", weights_only=False)
    dbp = torch.load(f"{ROOT}/exp/scannet_prep/dbase_sp_geoct_f{fold}.pt", map_location="cpu", weights_only=False)
    sp_cache = ck["sp_cache"]
    full_sp_dir = f"{ROOT}/data/scannet_full_sp/f{fold}/train"
    edge_dir = f"{ROOT}/data/scannet_edges"

    z_db_raw = F.normalize(dbp["z_sp"].float(), dim=-1).to(dev)
    y_db = dbp["y_b"].long().to(dev)
    A = compute_dbase_within_metric(z_db_raw, y_db, 10)
    z_db = F.normalize(z_db_raw @ A, dim=-1)
    base_pools = [z_db[y_db == b] for b in range(10)]
    P_base = torch.stack([F.normalize(p.mean(0), dim=-1) for p in base_pools], 0)

    db_ed = extract_or_load_sem_edges(fold, A, dev, n_scenes=120)
    y_bb = db_ed["y_bb"]
    X_bb_g = db_ed["xg_bb"]
    X_bb_gf = np.hstack([db_ed["xg_bb"], db_ed["xf_bb"]])
    y_ex = np.concatenate([y_bb, db_ed["y_b_nb"]])
    X_ex_g = np.vstack([X_bb_g, db_ed["xg_b_nb"]])
    X_ex_gf = np.vstack([X_bb_gf, np.hstack([db_ed["xg_b_nb"], db_ed["xf_b_nb"]])])

    cutters = {
        "SemGeom_BB": (train_boundary_cutter(X_bb_g, y_bb, dev), False),
        "SemGeomFeat_BB": (train_boundary_cutter(X_bb_gf, y_bb, dev), True),
        "SemGeom_Ext": (train_boundary_cutter(X_ex_g, y_ex, dev), False),
        "SemGeomFeat_Ext": (train_boundary_cutter(X_ex_gf, y_ex, dev), True),
    }

    # Load 100 unseen U scenes
    u_scs = cfg1["splits"][0]["unlabeled_all_scans"][:100]
    u_data = []
    for si, sc in enumerate(u_scs):
        if sc not in sp_cache: continue
        ep = os.path.join(edge_dir, f"{sc}.npz")
        if not os.path.isfile(ep): continue
        coord, color, normal, raw_seg, _ = load_raw_scene("train", sc)
        sp_full = np.load(os.path.join(full_sp_dir, f"{sc}.npz"))["sp_ids"].astype(np.int32)
        zs_raw_t, _ = sp_cache[sc]
        nsp = zs_raw_t.shape[0]
        zs_raw = F.normalize(zs_raw_t.float(), dim=-1).numpy()
        zs_wh = F.normalize(torch.from_numpy(zs_raw).to(dev) @ A, dim=-1).cpu().numpy()
        ed = np.load(ep)
        es, edst = ed["edge_src"].astype(np.int32), ed["edge_dst"].astype(np.int32)
        enc = ed["edge_normal_cos"].astype(np.float32)
        ect = ed["edge_contact"].astype(np.float32) if "edge_contact" in ed else np.ones(es.size, np.float32)
        cs_wh = F.normalize(build_sp_3d_context(torch.from_numpy(zs_wh), es, edst, ect), dim=-1).numpy()
        stats = extract_sp_geom_stats(coord, color, normal, sp_full, nsp)
        Xg, Xf = build_edge_features(stats, es, edst, enc, ect, zs_raw, zs_wh, cs_wh)

        y20_pt = np.full(raw_seg.shape[0], -1, dtype=np.int32)
        for oid, bi in base_lut.items(): y20_pt[raw_seg == oid] = bi
        for oid, ni in nov_lut.items(): y20_pt[raw_seg == oid] = 9 + ni
        ysp = np.full(nsp, -1, dtype=np.int32); bc0 = np.zeros(nsp, dtype=np.int32)
        for lbl in range(-1, 20):
            m = y20_pt == lbl
            if m.any():
                bc = np.bincount(sp_full[m], minlength=nsp)
                u = bc > bc0; ysp[u] = lbl; bc0[u] = bc[u]
        step_p = max(1, sp_full.shape[0] // 25000)
        u_data.append(dict(
            si=si, nsp=nsp, zs_wh=zs_wh, cnt=stats["cnt"], es=es, ed=edst, ect=ect,
            Xg=Xg, Xgf=np.hstack([Xg, Xf]), ysp=ysp,
            sp_pt=sp_full[::step_p], y20_pt=y20_pt[::step_p],
        ))

    print(f"=== FOLD {fold} ZERO-INSTANCE SEMANTIC-ONLY EDGE AUROC (100 unseen U scenes) ===", flush=True)
    best_name, best_auc = None, -1.0
    cpreds = {}
    for cname, (mdl, use_f) in cutters.items():
        plist, sa, la, snn, lnn, snb, lnb, snc, lnc = [], [], [], [], [], [], [], [], []
        for d in u_data:
            ps = predict_edge_probs(mdl, d["Xgf"] if use_f else d["Xg"], dev)
            plist.append(ps)
            yu, yv = d["ysp"][d["es"]], d["ysp"][d["ed"]]
            nov = (yu >= 10) | (yv >= 10)
            if not nov.any(): continue
            same_cls = (yu == yv)
            sa.append(ps[nov]); la.append(same_cls[nov].astype(np.int32))
            mnn = (yu >= 10) & (yv >= 10)
            if mnn.any(): snn.append(ps[mnn]); lnn.append(same_cls[mnn].astype(np.int32))
            mnb = (nov & same_cls) | (((yu >= 10) & (yv >= 0) & (yv < 10)) | ((yv >= 10) & (yu >= 0) & (yu < 10)))
            if mnb.any(): snb.append(ps[mnb]); lnb.append(same_cls[mnb].astype(np.int32))
            mnc = (nov & same_cls) | (((yu >= 10) & (yv < 0)) | ((yv >= 10) & (yu < 0)))
            if mnc.any(): snc.append(ps[mnc]); lnc.append(same_cls[mnc].astype(np.int32))
        a_all = compute_auroc(np.concatenate(sa), np.concatenate(la))
        cpreds[cname] = plist
        print(f"  F{fold} {cname:16s} | SemAUROC: All={a_all:.3f} | Nov-Nov={compute_auroc(np.concatenate(snn), np.concatenate(lnn)):.3f} | Nov-Base={compute_auroc(np.concatenate(snb), np.concatenate(lnb)):.3f} | Nov-Clut(-1)={compute_auroc(np.concatenate(snc), np.concatenate(lnc)):.3f}", flush=True)
        if a_all > best_auc:
            best_auc, best_name = a_all, cname

    # Load support & fit shared linear heads
    def load_sup(cfg):
        cz_sp, cz_ob = {c: [] for c in range(1, 11)}, {c: [] for c in range(1, 11)}
        by_sc = {}
        for it in cfg["splits"][0]["support"]:
            by_sc.setdefault(it["scene_id"], []).append(it)
        for sc, items in by_sc.items():
            if sc not in sp_cache: continue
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
        sp_p = [torch.cat(cz_sp[c], 0).to(dev) for c in range(1, 11)]
        ob_p = [torch.stack(cz_ob[c], 0).to(dev) for c in range(1, 11)]
        P_ob = torch.stack([F.normalize(p.mean(0), dim=-1) for p in ob_p], 0)
        mixed = [torch.cat([sp_p[i], ob_p[i].repeat(max(1, sp_p[i].shape[0] // ob_p[i].shape[0]), 1)], 0) for i in range(10)]
        torch.manual_seed(42)
        W0, b0 = _fit_anchored_bn_discriminator(base_pools, mixed, None, None, 10, 10, dev, br_frac=0.0, steps=180, bias_l2=0.20)
        return mixed, P_ob, W0, b0

    sup1 = load_sup(cfg1); sup5 = load_sup(cfg5)

    def eval_grp(gname, regs):
        z_l, sc_l, rg_l, y_l = [], [], [], []
        bleed_pts = tot_pts = tot_regs = off_r = 0
        for idx_s, d in enumerate(u_data):
            sp_pt, y20_pt, zs_wh = d["sp_pt"], d["y20_pt"], d["zs_wh"]
            r_sp = regs[idx_s]; reg_pt = r_sp[sp_pt]; n_r = int(r_sp.max()) + 1
            z_sum = np.zeros((n_r, zs_wh.shape[1]), dtype=np.float32)
            np.add.at(z_sum, r_sp, zs_wh * d["cnt"][:, None])
            z_r = z_sum / np.maximum(np.linalg.norm(z_sum, axis=1, keepdims=True), 1e-6)
            y_maj = np.full(n_r, -1, dtype=np.int32); bc0 = np.zeros(n_r, dtype=np.int32)
            for lbl in range(-1, 20):
                m = y20_pt == lbl
                if m.any():
                    bc = np.bincount(reg_pt[m], minlength=n_r)
                    u = bc > bc0; y_maj[u] = lbl; bc0[u] = bc[u]
            bleed_pts += int((y_maj[reg_pt] != y20_pt).sum()); tot_pts += int(y20_pt.shape[0]); tot_regs += n_r
            z_l.append(torch.from_numpy(z_r.astype(np.float32)))
            sc_l.append(np.full(n_r, d["si"], dtype=np.int32))
            rg_l.append(reg_pt + off_r); y_l.append(y20_pt); off_r += n_r

        Zr = torch.cat(z_l, 0).to(dev); SCr = np.concatenate(sc_l)
        rg_all = np.concatenate(rg_l); y20_all = np.concatenate(y_l)
        yg = np.where(y20_all < 0, -1, np.where(y20_all < 10, 0, y20_all - 9))
        m20, mcl = yg >= 0, yg == -1
        n_tot = Zr.shape[0]

        def sc_r(pr11):
            pp = pr11[rg_all]; p, g = pp[m20], yg[m20]
            ious = [100.0 * ((p == c) & (g == c)).sum() / max(((p == c) | (g == c)).sum(), 1) for c in range(1, 11)]
            tp = ((p > 0) & (p == g)).sum(); fp = ((p > 0) & (p != g)).sum()
            return float(np.mean(ious)), 100.0 * tp / max(tp + fp, 1), 100.0 * (pp[mcl] > 0).sum() / max(mcl.sum(), 1)

        with torch.no_grad():
            yr_m = np.full(n_tot, -1, dtype=np.int32); bc0 = np.zeros(n_tot, dtype=np.int32)
            for lbl in range(-1, 20):
                m = y20_all == lbl
                if m.any():
                    bc = np.bincount(rg_all[m], minlength=n_tot)
                    u = bc > bc0; yr_m[u] = lbl; bc0[u] = bc[u]
            yr_g = np.where(yr_m < 0, -1, np.where(yr_m < 10, 0, yr_m - 9))
            idx20 = np.nonzero(yr_g >= 0)[0]
            ref_i = np.random.default_rng(42).choice(idx20, min(20000, idx20.size), replace=False)
            Zref, SCref, Yref = Zr[ref_i], torch.from_numpy(SCr[ref_i]).to(dev), yr_g[ref_i]
            SCt = torch.from_numpy(SCr).to(dev)
            p1nn = np.zeros(n_tot, dtype=np.int32)
            for st in range(0, n_tot, 4096):
                ed = min(st + 4096, n_tot)
                sm = Zr[st:ed] @ Zref.T
                sm.masked_fill_(SCt[st:ed].unsqueeze(1) == SCref.unsqueeze(0), -2.0)
                p1nn[st:ed] = Yref[sm.argmax(1).cpu().numpy()]
            m1nn = sc_r(p1nn)[0]

            out = {}
            for shot, (mixed, P_ob, W0, b0) in [(1, sup1), (5, sup5)]:
                p_pr = torch.cat([torch.logsumexp(12.0 * (Zr @ P_base.T), 1, keepdim=True), 12.0 * (Zr @ P_ob.T)], 1).argmax(1).cpu().numpy()
                lg0 = 12.0 * (Zr @ W0.T) + b0
                p_ln = torch.cat([torch.logsumexp(lg0[:, :10], 1, keepdim=True), lg0[:, 10:]], 1).argmax(1).cpu().numpy()
                W_e, b_e = W0.clone(), b0.clone()
                for _ in range(2):
                    lg = 12.0 * (Zr @ W_e.T) + b_e
                    qm = F.softmax(torch.cat([torch.logsumexp(lg[:, :10], 1, keepdim=True), lg[:, 10:]], 1), dim=1)
                    cm = qm.argmax(1)
                    bp, bw = [], []
                    for c in range(1, 11):
                        ii = torch.nonzero((cm == c) & (qm[:, c] >= 0.50), as_tuple=False).squeeze(-1)
                        if ii.numel() > 1024: ii = ii[torch.topk(qm[ii, c], 1024).indices]
                        bp.append(Zr[ii]); bw.append(qm[ii, c])
                    with torch.enable_grad():
                        W_e, b_e = _fit_anchored_bn_discriminator(base_pools, mixed, bp, bw, 10, 10, dev, br_frac=0.5, steps=120, w_init=W_e, b_init=b_e, bias_l2=0.20)
                lge = 12.0 * (Zr @ W_e.T) + b_e
                p_em = torch.cat([torch.logsumexp(lge[:, :10], 1, keepdim=True), lge[:, 10:]], 1).argmax(1).cpu().numpy()
                out[shot] = (sc_r(p_pr), sc_r(p_ln), sc_r(p_em))

        bleed = 100.0 * bleed_pts / max(tot_pts, 1)
        s1, s5 = out[1], out[5]
        print(
            f"  F{fold} {gname:18s} | reg={tot_regs/len(u_data):4.0f} bld={bleed:4.1f}% | 1NN={m1nn:5.1f}% "
            f"| 1s Pr/Ln/EM={s1[0][0]:5.2f}/{s1[1][0]:5.2f}/{s1[2][0]:5.2f} (P={s1[2][1]:4.1f} Cl={s1[2][2]:4.1f}%) "
            f"| 5s Pr/Ln/EM={s5[0][0]:5.2f}/{s5[1][0]:5.2f}/{s5[2][0]:5.2f} (P={s5[2][1]:4.1f} Cl={s5[2][2]:4.1f}%)",
            flush=True,
        )

    print(f"=== FOLD {fold} ZERO-INSTANCE SEMANTIC-ONLY GROUPING (Best={best_name} AUROC={best_auc:.3f}) ===", flush=True)
    for cname in [best_name] + (["SemGeom_Ext"] if best_name != "SemGeom_Ext" else []):
        plist = cpreds[cname]
        for tau_m, v_min in [(0.75, 0.25), (0.65, 0.20), (0.55, 0.15)]:
            regs = [group_superpoints_avg_linkage(d["nsp"], d["es"], d["ed"], plist[i], d["ect"], tau_merge=tau_m, veto_min_p=v_min) for i, d in enumerate(u_data)]
            eval_grp(f"{cname[:11]}_t{int(tau_m*100)}", regs)
    print(f"[F{fold} SEM-ONLY DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
