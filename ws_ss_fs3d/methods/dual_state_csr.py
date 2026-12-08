"""Dual-state OASB + parameter-free verifier weighting (CSR) for fine-tuning refresh."""

import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from ws_ss_fs3d.core.paths import setup_sys_path
setup_sys_path()
from pointcept.datasets.transform import GridSample, CenterShift, NormalizeColor
from ws_ss_fs3d.core.ptv3_extractor import build_ptv3_model
from ws_ss_fs3d.core.eval import map_raw_to_novel_labels
from ws_ss_fs3d.engine.models import FullBackbonePTv3
from ws_ss_fs3d.data.datasets import load_raw_scene, load_adapt_scene
from ws_ss_fs3d.methods.prototypes import project_voxels, pool_superpoints_eq1
from ws_ss_fs3d.methods.bridging import build_sp_3d_context, run_ocsb_v2_bridging


def _slice_layer(x: torch.Tensor, layer: str) -> torch.Tensor:
    if layer == "dec0":
        return F.normalize(x.float()[:, :64], dim=-1)
    if layer == "dec2":
        return F.normalize(x.float()[:, 64:], dim=-1)
    return F.normalize(x.float(), dim=-1)


def _extract_scene_frozen(sc: str, full_sp_dir: str, cache_dir: str, novel_ids: list, ext, dev: torch.device, tfms: tuple) -> dict:
    cs1, gs, cs2, nc = tfms
    coord, color, normal, raw_seg, raw_inst = load_raw_scene("train", sc)
    d = nc(cs2(gs(cs1(dict(coord=coord.copy(), color=color.copy(), normal=normal.copy())))))
    inv = d["inverse"].astype(np.int32)
    fidx = np.zeros(d["coord"].shape[0], dtype=np.int32)
    fidx[inv] = np.arange(inv.shape[0], dtype=np.int32)
    feat = np.concatenate([d["color"], d["normal"]], axis=1).astype(np.float32)
    with torch.no_grad():
        z_v = ext.extract_feat(dict(
            coord=torch.from_numpy(d["coord"].astype(np.float32)).to(dev),
            grid_coord=torch.from_numpy(d["grid_coord"].astype(np.int32)).to(dev),
            feat=torch.from_numpy(feat).to(dev),
            offset=torch.tensor([d["coord"].shape[0]], dtype=torch.long, device=dev),
        )).cpu().numpy().astype(np.float16)
    sp_full = np.load(os.path.join(full_sp_dir, "train", f"{sc}.npz"))["sp_ids"]
    n_sp = int(sp_full.max()) + 1
    v_sp = sp_full[fidx].astype(np.int32)
    full_gt = map_raw_to_novel_labels(raw_seg, novel_ids)
    v_raw, v_inst, v_gt = raw_seg[fidx].astype(np.int16), raw_inst[fidx].astype(np.int32), full_gt[fidx].astype(np.int16)
    inv_c_path = os.path.join(cache_dir, "train", f"{sc}.npz")
    if os.path.isfile(inv_c_path):
        inv_c = np.load(inv_c_path)["inverse_idx"]
        n_vc = int(inv_c.max()) + 1
        v_sp_save = np.zeros(n_vc, dtype=np.int32)
        v_sp_save[inv_c] = sp_full
        v_gt_save = np.zeros(n_vc, dtype=np.int16)
        v_gt_save[inv_c] = full_gt
    else:
        v_sp_save, v_gt_save = v_sp, v_gt
    return dict(
        scene_id=sc, n_vox=z_v.shape[0], n_sp=n_sp, h_vox=z_v,
        v_sp=v_sp, v_sp_save=v_sp_save, v_raw=v_raw, v_inst=v_inst, v_gt=v_gt, v_gt_save=v_gt_save,
    )


def build_frozen_oasb_bank(
    sp_obj: dict,
    novel_ids: list,
    num_base: int,
    layer: str,
    ckpt: str,
    prep_cache: str,
    dbase_sp_pt: str,
    full_sp_dir: str,
    cache_dir: str,
    edge_dir: str,
    alpha_ctx: float,
    device: torch.device,
) -> dict:
    """Builds frozen Stage-1 superpoint feature bank for Dual-State OASB + CSR refresh."""
    t0 = time.time()
    num_novel = len(novel_ids)
    u_scenes = sp_obj["unlabeled_all_scans"]
    ck = torch.load(prep_cache, map_location="cpu", weights_only=False)
    dbp = torch.load(dbase_sp_pt, map_location="cpu", weights_only=False)
    u_map, sp_cache = ck["u_light_map"], ck["sp_cache"]
    z_db = _slice_layer(dbp["z_sp"], layer)
    c_db = _slice_layer(dbp["c_sp"], layer) if alpha_ctx > 0.0 else None
    y_db = dbp["y_b"].long()

    tfms = (
        CenterShift(apply_z=True),
        GridSample(grid_size=0.02, hash_type="fnv", mode="train", keys=("coord", "color", "normal"), return_grid_coord=True, return_inverse=True),
        CenterShift(apply_z=False),
        NormalizeColor(),
    )
    missing_u = [sc for sc in u_scenes if sc not in sp_cache or sc not in u_map]
    by_sc = {}
    for it in sp_obj["support"]:
        by_sc.setdefault(it["scene_id"], []).append(it)
    sup_scs = sorted(by_sc.keys())
    sup_online = [sc for sc in sup_scs if not (os.path.isfile(os.path.join(full_sp_dir, "train", f"{sc}.npz")) and "voxel_dec0" in np.load(os.path.join(full_sp_dir, "train", f"{sc}.npz")).files)]

    ext_f = None
    if missing_u or sup_online:
        ext_f = FullBackbonePTv3(build_ptv3_model(ckpt, num_classes=num_base, device=device).backbone, num_novel, layer="dec0_dec2", num_base=0).to(device).eval()

    if missing_u:
        for sc in missing_u:
            itm = _extract_scene_frozen(sc, full_sp_dir, cache_dir, novel_ids, ext_f, device, tfms)
            zs, vs, _ = pool_superpoints_eq1(project_voxels(torch.from_numpy(itm["h_vox"].astype(np.float32)).to(device)), torch.from_numpy(itm["v_sp"]).long().to(device), int(itm["n_sp"]))
            sp_cache[sc] = (zs.cpu(), vs.cpu())
            u_map[sc] = dict(v_sp=itm["v_sp_save"], n_sp=int(itm["n_sp"]), v_gt=itm["v_gt_save"])

    z_u_l, c_u_l, v_u_l, u_l, edges_u, offs = [], [], [], [], [], [0]
    for sc in u_scenes:
        zs_raw, vs = sp_cache[sc]
        zs = _slice_layer(zs_raw, layer)
        it = u_map[sc]
        n_sp = int(it["n_sp"])
        z_u_l.append(zs)
        v_u_l.append(vs)
        u_l.append(dict(n_sp=n_sp, v_sp=it["v_sp"], v_gt=it["v_gt"]))
        offs.append(offs[-1] + n_sp)
        ep = os.path.join(edge_dir, f"{sc}.npz") if edge_dir else ""
        if ep and os.path.isfile(ep):
            ed = np.load(ep)
            es, edst, enc = ed["edge_src"].astype(np.int32), ed["edge_dst"].astype(np.int32), ed["edge_normal_cos"].astype(np.float32)
            edges_u.append((es, edst, enc))
            if alpha_ctx > 0.0:
                c_u_l.append(build_sp_3d_context(zs, es, edst, ed["edge_contact"] if "edge_contact" in ed else None))
        else:
            edges_u.append((np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32)))
            if alpha_ctx > 0.0:
                c_u_l.append(zs)

    sp_vox = np.concatenate([np.bincount(it["v_sp"], minlength=int(it["n_sp"])) for it in u_l], axis=0)

    sfg_z, sfg_c, sfg_y = [], [], []
    cz = {c: [] for c in range(1, num_novel + 1)}
    cc = {c: [] for c in range(1, num_novel + 1)}
    for sc in sup_scs:
        if sc in sup_online:
            it = _extract_scene_frozen(sc, full_sp_dir, cache_dir, novel_ids, ext_f, device, tfms)
            zv = _slice_layer(project_voxels(torch.from_numpy(it["h_vox"].astype(np.float32)).to(device)), layer)
        else:
            _, it = load_adapt_scene((sc, full_sp_dir, novel_ids, layer))
            zv = project_voxels(torch.from_numpy(it["h_vox"].astype(np.float32)).to(device))
        vr, vi, vsp, nsp = it["v_raw"], it["v_inst"], it["v_sp"], int(it["n_sp"])
        zsp, _, _ = pool_superpoints_eq1(zv, torch.from_numpy(vsp.astype(np.int64)).to(device), nsp)
        cspc = None
        if alpha_ctx > 0.0:
            ep = os.path.join(edge_dir, f"{sc}.npz") if edge_dir else ""
            if ep and os.path.isfile(ep):
                ed = np.load(ep)
                cspc = build_sp_3d_context(zsp.cpu(), ed["edge_src"], ed["edge_dst"], ed["edge_contact"] if "edge_contact" in ed else None)
            else:
                cspc = zsp.cpu()
        for sit in by_sc[sc]:
            cid, iid, nix = sit["orig_class_id"], sit["instance_id"], sit["novel_idx"]
            m = ((vr == cid) & (vi == iid)) if iid >= 0 else (vr == cid)
            if m.any():
                im = np.nonzero(m)[0]
                si = im[np.linspace(0, im.size - 1, min(512, im.size)).astype(int)]
                sfg_z.append(zv[torch.from_numpy(si).to(device)].cpu())
                sfg_y.append(torch.full((si.size,), nix, dtype=torch.long))
                cz[nix].append(F.normalize(zv[torch.from_numpy(im).to(device)].mean(0), dim=-1).cpu())
                if alpha_ctx > 0.0:
                    sfg_c.append(cspc[vsp[si]])
                    cc[nix].append(F.normalize(cspc[vsp[im]].mean(0), dim=-1))

    if ext_f is not None:
        del ext_f
        torch.cuda.empty_cache()

    D = z_u_l[0].shape[1]
    nz_empty = {c: torch.zeros((0, D), dtype=torch.float32) for c in range(1, num_novel + 1)}
    print(f"  [DUAL_BANK] Built frozen bank: U={len(u_scenes)} scenes ({offs[-1]} sp), D={D}, missing_u={len(missing_u)} ({time.time()-t0:.1f}s)", flush=True)
    return dict(
        u_scenes=u_scenes, u_l=u_l, offs=offs, sp_vox=sp_vox, edges_u=edges_u,
        z_u=torch.cat(z_u_l, 0), val_u=torch.cat(v_u_l, 0),
        c_u=(torch.cat(c_u_l, 0) if alpha_ctx > 0.0 else None),
        z_db=z_db, c_db=c_db, y_db=y_db,
        z_sfg=torch.cat(sfg_z, 0), y_sfg=torch.cat(sfg_y, 0),
        c_sfg=(torch.cat(sfg_c, 0) if alpha_ctx > 0.0 else None),
        sbs=[torch.stack(cz[c], 0) for c in range(1, num_novel + 1)],
        sbc=([torch.stack(cc[c], 0) for c in range(1, num_novel + 1)] if alpha_ctx > 0.0 else None),
        nz=nz_empty, nc=(nz_empty if alpha_ctx > 0.0 else None),
        full_sp_dir=full_sp_dir, num_base=num_base, num_novel=num_novel, alpha_ctx=alpha_ctx,
        tfms=tfms,
    )


@torch.no_grad()
def run_dual_state_refresh(
    model: FullBackbonePTv3,
    bank: dict,
    device: torch.device,
    dual_csr_mode: str = "p_soft",
    export_csr_mode: str = "p_mm",
    no_edges: bool = False,
    no_whiten: bool = False,
    no_bridge: bool = False,
    fg_damp: bool = True,
    dual_consensus: bool = False,
    dual_consensus_mode: str = "avg",
    seed: int = 42,
    step_tag: int = 0,
) -> tuple:
    """Runs fast inference with current fine-tuned model to verify frozen-space OASB bridges and export refreshed pseudo-labels."""
    t0 = time.time()
    was_train = model.training
    model.eval()
    cs1, gs, cs2, nc = bank["tfms"]
    full_sp_dir = bank["full_sp_dir"]

    p20_l, lg20_l = [], []
    for i, sc in enumerate(bank["u_scenes"]):
        n_s = int(bank["u_l"][i]["n_sp"])
        coord, color, normal, _, _ = load_raw_scene("train", sc)
        d = nc(cs2(gs(cs1(dict(coord=coord.copy(), color=color.copy(), normal=normal.copy())))))
        inv = d["inverse"].astype(np.int32)
        fidx = np.zeros(d["coord"].shape[0], dtype=np.int32)
        fidx[inv] = np.arange(inv.shape[0], dtype=np.int32)
        feat = np.concatenate([d["color"], d["normal"]], axis=1).astype(np.float32)
        inp = dict(
            coord=torch.from_numpy(d["coord"].astype(np.float32)).to(device),
            grid_coord=torch.from_numpy(d["grid_coord"].astype(np.int32)).to(device),
            feat=torch.from_numpy(feat).to(device),
            offset=torch.tensor([d["coord"].shape[0]], dtype=torch.long, device=device),
        )
        h_v = F.normalize(model.extract_feat(inp).float(), dim=-1)
        sp_full = np.load(os.path.join(full_sp_dir, "train", f"{sc}.npz"))["sp_ids"]
        n_sp = max(n_s, int(sp_full.max()) + 1)
        v_sp = sp_full[fidx].astype(np.int32)
        h_sp, _, _ = pool_superpoints_eq1(h_v, torch.from_numpy(v_sp).long().to(device), n_sp)
        lg_sp = model.head(h_sp)[:n_s]
        p_sp_20 = F.softmax(lg_sp, dim=1)
        lg20_l.append(lg_sp.cpu())
        p20_l.append(p_sp_20.cpu())

    p20_ad = torch.cat(p20_l, dim=0).to(device)
    lg20_ad = torch.cat(lg20_l, dim=0).to(device)
    t_inf = time.time() - t0

    p_sp, w_sp, _, _ = run_ocsb_v2_bridging(
        bank["z_u"].to(device), bank["val_u"].to(device),
        bank["z_db"].to(device), bank["y_db"].to(device),
        bank["z_sfg"].to(device), bank["y_sfg"].to(device),
        [sb.to(device) for sb in bank["sbs"]],
        {c: bank["nz"][c].to(device) for c in bank["nz"]},
        bank["num_base"], bank["num_novel"], bank["sp_vox"],
        edges_per_scene=(None if no_edges else bank["edges_u"]),
        offs=bank["offs"],
        n_em_rounds=(0 if no_bridge else 2),
        fg_damp=fg_damp,
        seed=seed,
        alpha_geo=0.0,
        c_u=(bank["c_u"].to(device) if bank["c_u"] is not None else None),
        c_db=(bank["c_db"].to(device) if bank["c_db"] is not None else None),
        c_sfg=(bank["c_sfg"].to(device) if bank["c_sfg"] is not None else None),
        sb_ctx=([sb.to(device) for sb in bank["sbc"]] if bank["sbc"] is not None else None),
        neg_ctx=({c: bank["nc"][c].to(device) for c in bank["nc"]} if bank["nc"] is not None else None),
        alpha_ctx=bank["alpha_ctx"],
        bias_l2=0.20,
        full_comp_csr=False,
        no_whiten=no_whiten,
        no_csr=(dual_csr_mode == "none"),
        verifier_probs=p20_ad,
        verifier_logits=lg20_ad,
        dual_csr_mode=dual_csr_mode,
        export_csr_mode=export_csr_mode,
        dual_consensus=dual_consensus,
        dual_consensus_mode=dual_consensus_mode,
    )

    tp = fp = gt_nv = 0
    wtp = wfp = 0.0
    act_c = set()
    pseudo_dict = {}
    for i, sc in enumerate(bank["u_scenes"]):
        st, ed = bank["offs"][i], bank["offs"][i + 1]
        it = bank["u_l"][i]
        vsp = it["v_sp"]
        vp = p_sp[st:ed][vsp]
        vw = w_sp[st:ed][vsp]
        vgt = it["v_gt"]
        kn = vgt >= 0
        gt_nv += int((vgt > 0).sum())
        m_tp = (vp > 0) & (vp == vgt)
        m_fp = (vp > 0) & kn & (vp != vgt)
        tp += int(m_tp.sum())
        fp += int(m_fp.sum())
        wtp += float(vw[m_tp].sum())
        wfp += float(vw[m_fp].sum())
        if (vp > 0).any():
            act_c.update(np.unique(vp[vp > 0]).tolist())
        pseudo_dict[f"{sc}__p"] = vp.astype(np.int8)
        pseudo_dict[f"{sc}__w"] = np.clip(vw, 0.0, 1.0).astype(np.float16)

    P = 100.0 * tp / max(tp + fp, 1)
    R = 100.0 * tp / max(gt_nv, 1)
    F1 = 2.0 * P * R / max(P + R, 1e-6)
    wP = 100.0 * wtp / max(wtp + wfp, 1e-6)
    diag = dict(step=step_tag, P=round(P, 2), R=round(R, 2), F1=round(F1, 2), wP=round(wP, 2), active_nv=len(act_c), sec=round(time.time() - t0, 1))
    print(f"  [DUAL_CSR step {step_tag}] mode={dual_csr_mode}+{export_csr_mode} cons={dual_consensus}({dual_consensus_mode}) | P={P:.1f}% R={R:.1f}% F1={F1:.1f}% wP={wP:.1f}% active={len(act_c)}/{bank['num_novel']} (inf={t_inf:.1f}s tot={time.time()-t0:.1f}s)", flush=True)

    del p20_ad, lg20_ad
    torch.cuda.empty_cache()
    if was_train:
        model.train()
    return pseudo_dict, diag
