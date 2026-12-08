"""Exports Step-0 Pure 3D-OCSB offline pseudo-labels (.npz) in exact train_full_ptv3_s1.py format.

Supports flexible single-variable ablations (alpha_geo, alpha_ctx, n_em_rounds, no_edges, no_whiten)
and multi-split online Stage-1 feature extraction fallback for splits 1, 2, ...
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ws_ss_fs3d.core.paths import setup_sys_path
setup_sys_path()
from pointcept.datasets.transform import GridSample, CenterShift, NormalizeColor
from ws_ss_fs3d.core.ptv3_extractor import build_ptv3_model
from ws_ss_fs3d.engine.models import FullBackbonePTv3
from ws_ss_fs3d.data.datasets import load_adapt_scene, load_raw_scene
from ws_ss_fs3d.methods.prototypes import project_voxels, pool_superpoints_eq1
from ws_ss_fs3d.methods.bridging import build_sp_3d_context, run_ocsb_v2_bridging, audit_pseudo_bank
from ws_ss_fs3d.core.eval import map_raw_to_novel_labels


def _slice_layer(x: torch.Tensor, layer: str) -> torch.Tensor:
    if layer == "dec0":
        return F.normalize(x.float()[:, :64], dim=-1)
    return F.normalize(x.float(), dim=-1)


def _load_or_extract_scenes(sc_list: list, root: str, fold: int, novel_ids: list, layer: str, dev: torch.device, cache_root: str = "/6TB/jh/ws_local/data/ws_ss_cache_s1") -> dict:
    full_dir = f"{root}/data/scannet_full_sp/f{fold}"
    cached, online = [], []
    for sc in sc_list:
        p = os.path.join(full_dir, "train", f"{sc}.npz")
        (cached if (os.path.isfile(p) and "voxel_dec0" in np.load(p).files) else online).append(sc)
    out = {}
    for sc in cached:
        _, item = load_adapt_scene((sc, full_dir, novel_ids, layer))
        out[sc] = item
    if online:
        ckpt = f"{root}/exp/scannet_s1/ptv3_s1_f{fold}_base/model/model_best.pth"
        ext = FullBackbonePTv3(build_ptv3_model(ckpt, num_classes=10, device=dev).backbone, len(novel_ids), layer=layer, num_base=0).to(dev).eval()
        cs1, gs, cs2, nc = CenterShift(apply_z=True), GridSample(grid_size=0.02, hash_type="fnv", mode="train", keys=("coord", "color", "normal"), return_grid_coord=True, return_inverse=True), CenterShift(apply_z=False), NormalizeColor()
        with torch.no_grad():
            for sc in online:
                coord, color, normal, raw_seg, raw_inst = load_raw_scene("train", sc)
                d = nc(cs2(gs(cs1(dict(coord=coord.copy(), color=color.copy(), normal=normal.copy())))))
                inv = d["inverse"].astype(np.int32)
                fidx = np.zeros(d["coord"].shape[0], dtype=np.int32)
                fidx[inv] = np.arange(inv.shape[0], dtype=np.int32)
                feat = np.concatenate([d["color"], d["normal"]], axis=1).astype(np.float32)
                z_v = ext.extract_feat(dict(
                    coord=torch.from_numpy(d["coord"].astype(np.float32)).to(dev),
                    grid_coord=torch.from_numpy(d["grid_coord"].astype(np.int32)).to(dev),
                    feat=torch.from_numpy(feat).to(dev),
                    offset=torch.tensor([d["coord"].shape[0]], dtype=torch.long, device=dev),
                )).cpu().numpy().astype(np.float16)
                sp_full = np.load(os.path.join(full_dir, "train", f"{sc}.npz"))["sp_ids"]
                n_sp = int(sp_full.max()) + 1
                v_sp = sp_full[fidx].astype(np.int32)
                full_gt = map_raw_to_novel_labels(raw_seg, novel_ids)
                v_raw, v_inst, v_gt = raw_seg[fidx].astype(np.int16), raw_inst[fidx].astype(np.int32), full_gt[fidx].astype(np.int16)
                inv_c_path = os.path.join(cache_root, f"f{fold}", "train", f"{sc}.npz")
                if os.path.isfile(inv_c_path):
                    inv_c = np.load(inv_c_path)["inverse_idx"]
                    n_vc = int(inv_c.max()) + 1
                    v_sp_save = np.zeros(n_vc, dtype=np.int32)
                    v_sp_save[inv_c] = sp_full
                    v_gt_save = np.zeros(n_vc, dtype=np.int16)
                    v_gt_save[inv_c] = full_gt
                else:
                    v_sp_save, v_gt_save = v_sp, v_gt
                sp_gt = np.full(n_sp, -1, dtype=np.int16)
                vg = v_gt >= 0
                if vg.any():
                    cnts = np.zeros((n_sp, len(novel_ids) + 1), dtype=np.int32)
                    np.add.at(cnts, (v_sp[vg], v_gt[vg]), 1)
                    has = cnts.sum(axis=1) > 0
                    sp_gt[has] = cnts[has].argmax(axis=1).astype(np.int16)
                out[sc] = dict(scene_id=sc, n_vox=z_v.shape[0], n_sp=n_sp, h_vox=z_v, v_sp=v_sp, v_sp_save=v_sp_save, v_raw=v_raw, v_inst=v_inst, v_gt=v_gt, v_gt_save=v_gt_save, sp_gt=sp_gt)
        del ext
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/6TB/jh/s3dis_local")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="ocsb_clean")
    ap.add_argument("--layers", nargs="+", default=["dec0_dec2"])
    ap.add_argument("--splits", type=int, nargs="+", default=[0])
    ap.add_argument("--alpha-geo", type=float, default=0.30)
    ap.add_argument("--alpha-ctx", type=float, default=0.40)
    ap.add_argument("--n-em-rounds", type=int, default=2)
    ap.add_argument("--no-edges", action="store_true")
    ap.add_argument("--no-whiten", action="store_true")
    ap.add_argument("--no-csr", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    sp_geo_all = torch.load(f"{args.root}/exp/scannet_prep/sp_geo_sn20.pt", map_location="cpu", weights_only=False) if args.alpha_geo > 0.0 else None

    for layer in args.layers:
        for fold in (0, 1):
            ck = torch.load(f"{args.root}/exp/scannet_prep/prep_f{fold}_dec0_dec2.pt", map_location="cpu", weights_only=False)
            dbp = torch.load(f"{args.root}/exp/scannet_prep/dbase_sp_geoct_f{fold}.pt", map_location="cpu", weights_only=False)
            u_map, sp_cache = ck["u_light_map"], ck["sp_cache"]
            z_db = _slice_layer(dbp["z_sp"], layer)
            c_db = _slice_layer(dbp["c_sp"], layer) if args.alpha_ctx > 0.0 else None
            g_db = dbp["g_sp"].float() if args.alpha_geo > 0.0 else None
            y_db = dbp["y_b"].long()

            for shot in (1, 5):
                cfg = json.load(open(f"{_REPO_ROOT}/ws_ss_fs3d/splits_s1/scannet20_s1_f{fold}_k{shot}.json", "r", encoding="utf-8"))
                novel_ids = cfg["novel_ids"]
                for split_id in args.splits:
                    sp_obj = cfg["splits"][split_id]
                    u_scenes = sp_obj["unlabeled_all_scans"]
                    missing_u = [sc for sc in u_scenes if sc not in sp_cache or sc not in u_map]
                    if missing_u:
                        mm = _load_or_extract_scenes(missing_u, args.root, fold, novel_ids, "dec0_dec2", dev)
                        for sc in missing_u:
                            itm = mm[sc]
                            zs, vs, _ = pool_superpoints_eq1(project_voxels(torch.from_numpy(itm["h_vox"].astype(np.float32)).to(dev)), torch.from_numpy(itm["v_sp"]).to(dev), int(itm["n_sp"]))
                            sp_cache[sc] = (zs.cpu(), vs.cpu())
                            u_map[sc] = dict(v_sp=itm.get("v_sp_save", itm["v_sp"]), n_sp=int(itm["n_sp"]), sp_gt=itm["sp_gt"], v_gt=itm.get("v_gt_save", itm["v_gt"]))

                    by_sc = {}
                    for it in sp_obj["support"]:
                        by_sc.setdefault(it["scene_id"], []).append(it)
                    sup_scs = sorted(by_sc.keys())
                    sup_mem = _load_or_extract_scenes(sup_scs, args.root, fold, novel_ids, layer, dev)

                    z_u_l, c_u_l, g_u_l, v_u_l, gt_l, u_l, edges_u, offs = [], [], [], [], [], [], [], [0]
                    for sc in u_scenes:
                        zs_raw, vs = sp_cache[sc]
                        zs = _slice_layer(zs_raw, layer)
                        it = u_map[sc]
                        n_sp = int(it["n_sp"])
                        z_u_l.append(zs); v_u_l.append(vs); gt_l.append(it["sp_gt"]); u_l.append(it); offs.append(offs[-1] + n_sp)
                        ep = f"{args.root}/data/scannet_edges/{sc}.npz"
                        if os.path.isfile(ep):
                            ed = np.load(ep)
                            es, edst, enc = ed["edge_src"].astype(np.int32), ed["edge_dst"].astype(np.int32), ed["edge_normal_cos"].astype(np.float32)
                            edges_u.append((es, edst, enc))
                            if args.alpha_ctx > 0.0:
                                c_u_l.append(build_sp_3d_context(zs, es, edst, ed["edge_contact"] if "edge_contact" in ed else None))
                        else:
                            edges_u.append((np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32)))
                            if args.alpha_ctx > 0.0:
                                c_u_l.append(zs)
                        if args.alpha_geo > 0.0:
                            g_u_l.append(sp_geo_all[sc][:n_sp].float())

                    z_u = torch.cat(z_u_l, 0).to(dev)
                    val_u = torch.cat(v_u_l, 0).to(dev)
                    sp_gt = np.concatenate(gt_l, 0)
                    sp_vox = np.concatenate([np.bincount(it["v_sp"], minlength=int(it["n_sp"])) for it in u_l], 0)

                    sfg_z, sfg_c, sfg_g, sfg_y = [], [], [], []
                    cz, cc, cg = {c: [] for c in range(1, 11)}, {c: [] for c in range(1, 11)}, {c: [] for c in range(1, 11)}
                    spack = []
                    for sc in sup_scs:
                        it = sup_mem[sc]
                        zv = project_voxels(torch.from_numpy(it["h_vox"].astype(np.float32)).to(dev))
                        vr, vi, vsp, nsp = it["v_raw"], it["v_inst"], it["v_sp"], int(it["n_sp"])
                        sl = np.full(zv.shape[0], -1, np.int32)
                        sl[map_raw_to_novel_labels(vr, novel_ids) == 0] = 0
                        zsp, vok, _ = pool_superpoints_eq1(zv, torch.from_numpy(vsp.astype(np.int64)).to(dev), nsp)
                        zspc, vokn = zsp.cpu(), vok.cpu().numpy()
                        cspc = None
                        if args.alpha_ctx > 0.0:
                            ep = f"{args.root}/data/scannet_edges/{sc}.npz"
                            if os.path.isfile(ep):
                                ed = np.load(ep)
                                cspc = build_sp_3d_context(zspc, ed["edge_src"], ed["edge_dst"], ed["edge_contact"] if "edge_contact" in ed else None)
                            else:
                                cspc = zspc
                        gsc = sp_geo_all[sc][:nsp].float() if args.alpha_geo > 0.0 else None
                        for sit in by_sc[sc]:
                            cid, iid, nix = sit["orig_class_id"], sit["instance_id"], sit["novel_idx"]
                            m = ((vr == cid) & (vi == iid)) if iid >= 0 else (vr == cid)
                            sl[m] = nix
                            if m.any():
                                im = np.nonzero(m)[0]
                                si = im[np.linspace(0, im.size - 1, min(512, im.size)).astype(int)]
                                sfg_z.append(zv[torch.from_numpy(si).to(dev)])
                                sfg_y.append(torch.full((si.size,), nix, dtype=torch.long, device=dev))
                                cz[nix].append(F.normalize(zv[torch.from_numpy(im).to(dev)].mean(0), dim=-1))
                                if args.alpha_ctx > 0.0:
                                    sfg_c.append(cspc[vsp[si]])
                                    cc[nix].append(F.normalize(cspc[vsp[im]].mean(0), dim=-1))
                                if args.alpha_geo > 0.0:
                                    sfg_g.append(gsc[vsp[si]])
                                    cg[nix].append(gsc[vsp[im]].mean(0))
                        spack.append((sc, zspc, cspc, gsc, vokn, sl, vsp))

                    D = z_u.shape[1]
                    sbs = [torch.stack(cz[c], 0) for c in range(1, 11)]
                    sbc = [torch.stack(cc[c], 0) for c in range(1, 11)] if args.alpha_ctx > 0.0 else None
                    sbg = [torch.stack(cg[c], 0) for c in range(1, 11)] if args.alpha_geo > 0.0 else None
                    nz, nc, ng = {}, ({} if args.alpha_ctx > 0.0 else None), ({} if args.alpha_geo > 0.0 else None)
                    for c in range(1, 11):
                        zl, cl, gl = [], [], []
                        for sc, zsc, csc, gsc, vokn, sl, vsp in spack:
                            if any(s["novel_idx"] == c for s in by_sc[sc]):
                                bg = np.unique(vsp[sl == 0]); bg = bg[vokn[bg]]
                                if bg.size > 0:
                                    zl.append(zsc[bg])
                                    if args.alpha_ctx > 0.0: cl.append(csc[bg])
                                    if args.alpha_geo > 0.0: gl.append(gsc[bg])
                        nz[c] = torch.cat(zl, 0).to(dev) if zl else torch.zeros((0, D), device=dev)
                        if args.alpha_ctx > 0.0: nc[c] = torch.cat(cl, 0) if cl else torch.zeros((0, D))
                        if args.alpha_geo > 0.0: ng[c] = torch.cat(gl, 0) if gl else torch.zeros((0, 12))

                    p_sp, w_sp, _, out = run_ocsb_v2_bridging(
                        z_u, val_u, z_db, y_db, torch.cat(sfg_z, 0), torch.cat(sfg_y, 0),
                        sbs, nz, 10, 10, sp_vox,
                        edges_per_scene=(None if args.no_edges else edges_u), offs=offs,
                        n_em_rounds=args.n_em_rounds, fg_damp=True, seed=42 + fold * 10 + shot + split_id,
                        g_u=(torch.cat(g_u_l, 0) if args.alpha_geo > 0.0 else None), g_db=g_db,
                        g_sfg=(torch.cat(sfg_g, 0) if args.alpha_geo > 0.0 else None), sb_geo=sbg, neg_geo=ng, alpha_geo=args.alpha_geo,
                        c_u=(torch.cat(c_u_l, 0) if args.alpha_ctx > 0.0 else None), c_db=c_db,
                        c_sfg=(torch.cat(sfg_c, 0) if args.alpha_ctx > 0.0 else None), sb_ctx=sbc, neg_ctx=nc, alpha_ctx=args.alpha_ctx,
                        bias_l2=0.20, full_comp_csr=True, no_whiten=args.no_whiten, no_csr=args.no_csr,
                    )
                    aud = audit_pseudo_bank(out, p_sp, sp_gt, u_l, offs, 10)
                    print(f"[EXPORT {args.tag} {layer} F{fold} k{shot} sp{split_id}] P={aud['all_prec']:.1f} R={aud['all_rec']:.1f} F1={aud['all_f1']:.1f} active={aud['active_nv']}/10", flush=True)

                    save_d = {}
                    for i, sc in enumerate(u_scenes):
                        st, ed = offs[i], offs[i + 1]
                        vsp_sc = u_l[i]["v_sp"]
                        save_d[f"{sc}__p"] = p_sp[st:ed][vsp_sc].astype(np.int8)
                        save_d[f"{sc}__w"] = np.clip(np.round(w_sp[st:ed][vsp_sc] * 255.0), 0, 255).astype(np.uint8)
                    sub = os.path.join(args.out_dir, layer, f"f{fold}_k{shot}", f"sp{split_id}")
                    os.makedirs(sub, exist_ok=True)
                    np.savez(os.path.join(sub, f"{args.tag}.npz"), **save_d)


if __name__ == "__main__":
    main()
