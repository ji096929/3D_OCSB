"""Exports Step-0 Pure 3D-OCSB offline pseudo-labels (dec0 & dec0_dec2) in exact train_full_ptv3_s1.py .npz format."""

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

from ws_ss_fs3d.data.datasets import load_adapt_scene
from ws_ss_fs3d.methods.prototypes import project_voxels, pool_superpoints_eq1
from ws_ss_fs3d.methods.bridging import build_sp_3d_context, run_ocsb_v2_bridging, audit_pseudo_bank
from ws_ss_fs3d.core.eval import map_raw_to_novel_labels


def _slice_layer(x: torch.Tensor, layer: str) -> torch.Tensor:
    if layer == "dec0":
        return F.normalize(x.float()[:, :64], dim=-1)
    return F.normalize(x.float(), dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/6TB/jh/s3dis_local")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    sp_geo_all = torch.load(f"{args.root}/exp/scannet_prep/sp_geo_sn20.pt", map_location="cpu", weights_only=False)

    for layer in ("dec0", "dec0_dec2"):
        for fold in (0, 1):
            ck = torch.load(f"{args.root}/exp/scannet_prep/prep_f{fold}_dec0_dec2.pt", map_location="cpu", weights_only=False)
            dbp = torch.load(f"{args.root}/exp/scannet_prep/dbase_sp_geoct_f{fold}.pt", map_location="cpu", weights_only=False)
            u_map, sp_cache = ck["u_light_map"], ck["sp_cache"]
            z_db = _slice_layer(dbp["z_sp"], layer)
            c_db = _slice_layer(dbp["c_sp"], layer)
            g_db = dbp["g_sp"].float()
            y_db = dbp["y_b"].long()

            for shot in (1, 5):
                cfg = json.load(open(f"{_REPO_ROOT}/ws_ss_fs3d/splits_s1/scannet20_s1_f{fold}_k{shot}.json", "r", encoding="utf-8"))
                sp_obj = cfg["splits"][0]
                novel_ids = cfg["novel_ids"]
                u_scenes = sp_obj["unlabeled_all_scans"]
                by_sc = {}
                for it in sp_obj["support"]:
                    by_sc.setdefault(it["scene_id"], []).append(it)
                sup_scs = sorted(by_sc.keys())
                sup_mem = dict(load_adapt_scene((sc, f"{args.root}/data/scannet_full_sp/f{fold}", novel_ids, layer)) for sc in sup_scs)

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
                        c_u_l.append(build_sp_3d_context(zs, es, edst, ed["edge_contact"] if "edge_contact" in ed else None))
                    else:
                        edges_u.append((np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32)))
                        c_u_l.append(zs)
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
                    ep = f"{args.root}/data/scannet_edges/{sc}.npz"
                    if os.path.isfile(ep):
                        ed = np.load(ep)
                        cspc = build_sp_3d_context(zspc, ed["edge_src"], ed["edge_dst"], ed["edge_contact"] if "edge_contact" in ed else None)
                    else:
                        cspc = zspc
                    gsc = sp_geo_all[sc][:nsp].float()
                    for sit in by_sc[sc]:
                        cid, iid, nix = sit["orig_class_id"], sit["instance_id"], sit["novel_idx"]
                        m = ((vr == cid) & (vi == iid)) if iid >= 0 else (vr == cid)
                        sl[m] = nix
                        if m.any():
                            im = np.nonzero(m)[0]
                            si = im[np.linspace(0, im.size - 1, min(512, im.size)).astype(int)]
                            sfg_z.append(zv[torch.from_numpy(si).to(dev)])
                            sfg_y.append(torch.full((si.size,), nix, dtype=torch.long, device=dev))
                            sfg_c.append(cspc[vsp[si]])
                            sfg_g.append(gsc[vsp[si]])
                            cz[nix].append(F.normalize(zv[torch.from_numpy(im).to(dev)].mean(0), dim=-1))
                            cc[nix].append(F.normalize(cspc[vsp[im]].mean(0), dim=-1))
                            cg[nix].append(gsc[vsp[im]].mean(0))
                    spack.append((sc, zspc, cspc, gsc, vokn, sl, vsp))

                D = z_u.shape[1]
                sbs = [torch.stack(cz[c], 0) for c in range(1, 11)]
                sbc = [torch.stack(cc[c], 0) for c in range(1, 11)]
                sbg = [torch.stack(cg[c], 0) for c in range(1, 11)]
                nz, nc, ng = {}, {}, {}
                for c in range(1, 11):
                    zl, cl, gl = [], [], []
                    for sc, zsc, csc, gsc, vokn, sl, vsp in spack:
                        if any(s["novel_idx"] == c for s in by_sc[sc]):
                            bg = np.unique(vsp[sl == 0]); bg = bg[vokn[bg]]
                            if bg.size > 0:
                                zl.append(zsc[bg]); cl.append(csc[bg]); gl.append(gsc[bg])
                    nz[c] = torch.cat(zl, 0).to(dev) if zl else torch.zeros((0, D), device=dev)
                    nc[c] = torch.cat(cl, 0) if cl else torch.zeros((0, D))
                    ng[c] = torch.cat(gl, 0) if gl else torch.zeros((0, 12))

                p_sp, w_sp, _, out = run_ocsb_v2_bridging(
                    z_u, val_u, z_db, y_db, torch.cat(sfg_z, 0), torch.cat(sfg_y, 0),
                    sbs, nz, 10, 10, sp_vox, edges_per_scene=edges_u, offs=offs, n_em_rounds=2, fg_damp=True,
                    seed=42 + fold * 10 + shot,
                    g_u=torch.cat(g_u_l, 0), g_db=g_db, g_sfg=torch.cat(sfg_g, 0), sb_geo=sbg, neg_geo=ng, alpha_geo=0.30,
                    c_u=torch.cat(c_u_l, 0), c_db=c_db, c_sfg=torch.cat(sfg_c, 0), sb_ctx=sbc, neg_ctx=nc, alpha_ctx=0.40,
                    bias_l2=0.20, full_comp_csr=True,
                )
                aud = audit_pseudo_bank(out, p_sp, sp_gt, u_l, offs, 10)
                print(f"[EXPORT {layer:9s} F{fold} k{shot}] P={aud['all_prec']:.1f} R={aud['all_rec']:.1f} F1={aud['all_f1']:.1f} active={aud['active_nv']}/10", flush=True)

                save_d = {}
                for i, sc in enumerate(u_scenes):
                    st, ed = offs[i], offs[i + 1]
                    vsp_sc = u_l[i]["v_sp"]
                    save_d[f"{sc}__p"] = p_sp[st:ed][vsp_sc].astype(np.int8)
                    save_d[f"{sc}__w"] = np.clip(np.round(w_sp[st:ed][vsp_sc] * 255.0), 0, 255).astype(np.uint8)
                sub = os.path.join(args.out_dir, layer, f"f{fold}_k{shot}", "sp0")
                os.makedirs(sub, exist_ok=True)
                np.savez(os.path.join(sub, "ocsb_clean.npz"), **save_d)


if __name__ == "__main__":
    main()
