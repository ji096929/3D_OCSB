import os, sys, json, time, gc
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/data01/jh/code/3D_OCSB_v2")
from ws_ss_fs3d.scripts.vlm.extract_vlm_scannet import (
    CACHE_PT, FULL_SP_DIR, PREP_DIR, SPLITS_DIR, DATA_DIR,
    build_regionplc_scannet20, vlm_forward_pts, eval_pred, dev,
)
from ws_ss_fs3d.scripts.vlm.gfsvl_faithful_ref import run_gfsvl_faithful
from ws_ss_fs3d.methods.prototypes import project_voxels, build_support_negative_controls_eq8
from ws_ss_fs3d.data.datasets import load_adapt_scene
from ws_ss_fs3d.core.eval import map_raw_to_novel_labels

OUT_PACK = "/data01/jh/exp/vlm_probe/scannet20_vlm_s0_pack.pt"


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

    sup_inst_vl = {}
    sup_glob_vl = {}
    sup_neg_vl = {}
    gfsvl_banks = {}

    for fold in [0, 1]:
        ck = torch.load(f"{PREP_DIR}/prep_f{fold}_dec0_dec2.pt", map_location="cpu", weights_only=False)
        sp_cache, u_map = ck["sp_cache"], ck["u_light_map"]
        for shot in [1, 5]:
            cfg = json.load(open(f"{SPLITS_DIR}/scannet20_s1_f{fold}_k{shot}.json"))
            sp_obj = cfg["splits"][0]
            b_ids, n_ids = cfg["base_ids"], cfg["novel_ids"]
            N = len(n_ids)
            T_b, T_n = T20[b_ids], T20[n_ids]
            u_sc = sp_obj["unlabeled_all_scans"]
            sup_sc = sorted(set(it["scene_id"] for it in sp_obj["support"]))
            sup_mem = dict(load_adapt_scene((sc, f"{FULL_SP_DIR}/f{fold}", n_ids, "dec0_dec2")) for sc in sup_sc)
            by_sc = {}
            for it in sp_obj["support"]:
                by_sc.setdefault(it["scene_id"], []).append(it)

            sum_vl = torch.zeros((N, 512), dtype=torch.float64, device=dev)
            cnt_fg = torch.zeros((N,), dtype=torch.float64, device=dev)
            cls_vl_inst = {c: [] for c in range(1, N + 1)}
            zvl_sl, y_sl, r_sl, vsp_sl, nsp_sl = [], [], [], [], []
            for sc in sup_sc:
                it_sc = sup_mem[sc]
                z3_n = it_sc["h_vox"].shape[0]
                inv = np.load(f"{FULL_SP_DIR}/f{fold}/train/{sc}.npz")["inverse_idx"]
                fidx = np.zeros(z3_n, dtype=np.int32)
                fidx[inv] = np.arange(inv.shape[0], dtype=np.int32)
                zvl = get_sup_vlm_pts(sc)[fidx].to(dev)
                vr, vi, vs = it_sc["v_raw"], it_sc["v_inst"], it_sc["v_sp"]
                vg = map_raw_to_novel_labels(vr, n_ids)
                sl = np.full(z3_n, -1, np.int32)
                sl[vg == 0] = 0
                for s_it in by_sc[sc]:
                    cid, iid, ni = s_it["orig_class_id"], s_it["instance_id"], s_it["novel_idx"]
                    m = ((vr == cid) & (vi == iid)) if iid >= 0 else (vr == cid)
                    sl[m] = ni
                    if m.any():
                        mi = torch.from_numpy(np.nonzero(m)[0]).to(dev)
                        sum_vl[ni - 1] += zvl[mi].double().sum(dim=0)
                        cnt_fg[ni - 1] += float(mi.numel())
                        cls_vl_inst[ni].append(F.normalize(zvl[mi].mean(dim=0), dim=-1).cpu())
                zvl_sl.append(zvl)
                y_sl.append(torch.from_numpy(sl).to(dev))
                r_sl.append(torch.from_numpy(vr.astype(np.int32)).to(dev))
                vsp_sl.append(torch.from_numpy(vs.astype(np.int64)).to(dev))
                nsp_sl.append(int(it_sc["n_sp"]))

            p_glob = F.normalize((sum_vl / cnt_fg.clamp_min(1.0).unsqueeze(1)).float(), dim=-1).cpu()
            neg_vl = build_support_negative_controls_eq8(zvl_sl, y_sl, r_sl, vsp_sl, nsp_sl, N)
            sup_glob_vl[(fold, shot)] = p_glob
            sup_inst_vl[(fold, shot)] = [torch.stack(cls_vl_inst[c], dim=0) for c in range(1, N + 1)]
            sup_neg_vl[(fold, shot)] = {c: v.half().cpu() for c, v in neg_vl.items()}
            del zvl_sl, y_sl, r_sl, vsp_sl, nsp_sl, sup_mem, neg_vl
            torch.cuda.empty_cache()

            # Precompute strictly faithful GFS-VL per-scene sp pseudo-labels (verified against probe!)
            zvl_l, v_l, gt_l, offs = [], [], [], [0]
            for sc in u_sc:
                _, vs = sp_cache[sc]
                zvl_l.append(sp_vlm[sc].float())
                v_l.append(vs)
                gt_l.append(u_map[sc]["sp_gt"])
                offs.append(offs[-1] + int(u_map[sc]["n_sp"]))
            zvl_u = torch.cat(zvl_l, 0).to(dev)
            v_u = torch.cat(v_l, 0).to(dev)
            gt = np.concatenate(gt_l, 0)
            sup_multi_gpu = [t.to(dev) for t in sup_inst_vl[(fold, shot)]]
            p_gfs = run_gfsvl_faithful(zvl_u, v_u, offs, T_b, T_n, sup_multi_gpu, ps_th=0.60, ai_th=0.90)
            eval_pred(f"PACK F{fold}k{shot} GFSVL", p_gfs, gt, N)

            # Store per-scene (p_sp int8) for exact GFS-VL bank
            bank_sc = {}
            for i, sc in enumerate(u_sc):
                bank_sc[sc] = p_gfs[offs[i]:offs[i + 1]].astype(np.int8)
            gfsvl_banks[(fold, shot)] = bank_sc
            del zvl_l, zvl_u, v_u, sup_multi_gpu
            torch.cuda.empty_cache()
        del ck
        gc.collect()

    pack = dict(
        T20=payload["T20"],
        P_vl_base=P_vl_base_map,
        sp_vlm=sp_vlm,
        sup_glob_vl=sup_glob_vl,
        sup_inst_vl=sup_inst_vl,
        sup_neg_vl=sup_neg_vl,
        gfsvl_banks=gfsvl_banks,
    )
    torch.save(pack, OUT_PACK)
    sz_mb = os.path.getsize(OUT_PACK) / (1024 * 1024)
    print(f"[PACK_DONE] {OUT_PACK} ({sz_mb:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
