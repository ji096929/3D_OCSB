"""Fast In-Memory Batch Offline Pseudo-Label Miner for dec0 Baselines (All 5 Splits per Fold).

Loads the 709 D_adapt scenes' dec0 features (voxel_dec0 float16, sp_dec0, v_sp_ids, inverse_idx,
and raw labels) ONCE per fold (~8 GB RAM) via parallel workers instead of re-opening compressed
.npz files 30x from HDD. Runs exact identical attmpti_3d, fixed gfsvl_3d, and scope_adapted logic
on GPU across both 1-shot and 5-shot x 5 splits = 10 splits per fold in minutes.
"""

import os
import sys
import json
import time
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F

_BASE = os.environ.get("WS_BASE_DIR", "/data01/jh")
sys.path.insert(0, os.path.join(_BASE, "code/3D_OCSB_v2"))

from ws_ss_fs3d.core.eval import map_raw_to_novel_labels
from ws_ss_fs3d.bridging.run_bridging_eval import load_raw_labels, train_balanced_head
from ws_ss_fs3d.baselines.run_feat_baselines import fast_kmeans
from ws_ss_fs3d.baselines.mine_u_pseudo_s1 import (
    mine_attmpti_3d,
    mine_scope_adapted,
    audit_voxel_bank,
    save_bank,
)


def _norm_f32(x: np.ndarray) -> np.ndarray:
    f = x.astype(np.float32)
    n = np.sqrt((f * f).sum(axis=1, keepdims=True))
    return f / np.maximum(n, 1e-6)


def preload_fold_adapt_cache(cache_dir: str, scene_ids: list, novel_ids: list, workers: int = 8):
    def _load_one(sc: str):
        npz = np.load(os.path.join(cache_dir, "train", f"{sc}.npz"))
        v_dec0 = npz["voxel_dec0"]  # keep float16 in RAM (~8 GB for 709 scans)
        sp_dec0 = _norm_f32(npz["sp_dec0"])
        sp_sizes = npz["sp_sizes"].astype(np.int32)
        edge_src = npz["edge_src"].astype(np.int32)
        edge_dst = npz["edge_dst"].astype(np.int32)
        inv = npz["inverse_idx"].astype(np.int32)
        sp_ids = npz["sp_ids"].astype(np.int32)
        n_vox = int(v_dec0.shape[0])
        first_idx = np.zeros(n_vox, dtype=np.int32)
        first_idx[inv] = np.arange(inv.shape[0], dtype=np.int32)
        v_sp_ids = sp_ids[first_idx]

        raw_seg, raw_inst = load_raw_labels("scannet20", "train", sc)
        full_gt = map_raw_to_novel_labels(raw_seg, novel_ids)
        v_gt = full_gt[first_idx].astype(np.int16)
        return sc, dict(
            v_dec0=v_dec0,
            sp_feat=sp_dec0,
            sp_sizes=sp_sizes,
            edge_src=edge_src,
            edge_dst=edge_dst,
            inv=inv,
            v_sp_ids=v_sp_ids,
            n_vox=n_vox,
            raw_seg=raw_seg.astype(np.int16),
            raw_inst=raw_inst.astype(np.int32),
            full_gt=full_gt.astype(np.int8),
            v_gt=v_gt,
        )

    t0 = time.time()
    out = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (sc, rec) in enumerate(ex.map(_load_one, scene_ids), 1):
            out[sc] = rec
            if i % 150 == 0 or i == len(scene_ids):
                print(f"  [preload] {i}/{len(scene_ids)} scenes ({time.time()-t0:.1f}s)", flush=True)
    return out


def build_support_from_mem(mem: dict, split_obj: dict, device: torch.device):
    by_scene = {}
    for item in split_obj["support"]:
        by_scene.setdefault(item["scene_id"], []).append(item)
    xs, ys = [], []
    for sc, items in by_scene.items():
        rec = mem[sc]
        inv = rec["inv"]
        raw_seg = rec["raw_seg"]
        raw_inst = rec["raw_inst"]
        full_gt = rec["full_gt"]

        sup_full = np.full(raw_seg.shape[0], -1, dtype=np.int32)
        sup_full[full_gt == 0] = 0
        for it in items:
            cid, iid, n_idx = it["orig_class_id"], it["instance_id"], it["novel_idx"]
            m = ((raw_seg == cid) & (raw_inst == iid)) if iid >= 0 else (raw_seg == cid)
            sup_full[m] = n_idx

        v_lbl = np.full(rec["n_vox"], -1, dtype=np.int32)
        bg_m = sup_full == 0
        v_lbl[inv[bg_m]] = 0
        nv_m = sup_full > 0
        v_lbl[inv[nv_m]] = sup_full[nv_m]

        idx_nv = np.nonzero(v_lbl > 0)[0]
        idx_bg = np.nonzero(v_lbl == 0)[0]
        if idx_bg.size > 4000:
            idx_bg = np.random.default_rng(42).choice(idx_bg, 4000, replace=False)
        keep = np.concatenate([idx_nv, idx_bg])
        sub_t = torch.from_numpy(rec["v_dec0"][keep]).to(device=device, dtype=torch.float32)
        sub_n = F.normalize(sub_t, dim=-1).cpu().numpy()
        xs.append(sub_n)
        ys.append(v_lbl[keep])
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


@torch.no_grad()
def mine_gfsvl_3d_mem(s_x, s_y, mem: dict, u_items: list, num_novel: int, device, ps_q: float = 0.15, ai_cos: float = 0.55):
    nv_protos = np.zeros((num_novel, s_x.shape[1]), dtype=np.float32)
    for c in range(1, num_novel + 1):
        m = s_y == c
        if m.any():
            p = s_x[m].mean(axis=0)
            nv_protos[c - 1] = p / max(float(np.sqrt((p * p).sum())), 1e-6)
    bg_pts = s_x[s_y == 0]
    if bg_pts.shape[0] > 4000:
        bg_pts = bg_pts[np.random.default_rng(0).choice(bg_pts.shape[0], 4000, replace=False)]
    bg_protos = fast_kmeans(bg_pts, min(16, bg_pts.shape[0]), seed=0)

    P_nv = torch.from_numpy(nv_protos).to(device)
    P_bg = torch.from_numpy(bg_protos).to(device)

    refined_sum = torch.zeros_like(P_nv)
    refined_cnt = torch.zeros(num_novel, dtype=torch.long, device=device)
    for it in u_items:
        sc = it["scene_id"]
        V = F.normalize(torch.from_numpy(mem[sc]["v_dec0"]).to(device=device, dtype=torch.float32), dim=-1)
        s_nv = V @ P_nv.T
        s_bg = (V @ P_bg.T).max(dim=1).values
        best_v, best_c = s_nv.max(dim=1)
        ps_mask = ((best_v - s_bg) > 0.05) & (best_v > 0.55)
        for c in range(num_novel):
            mc = ps_mask & (best_c == c)
            if mc.any():
                vals = best_v[mc]
                k_top = max(1, int(np.ceil(vals.numel() * ps_q)))
                thr = torch.topk(vals, k_top).values[-1]
                m_top = mc & (best_v >= thr)
                refined_sum[c] += V[m_top].sum(dim=0)
                refined_cnt[c] += int(m_top.sum().item())

    P_ref = P_nv.clone()
    for c in range(num_novel):
        if refined_cnt[c] > 0:
            u_p = F.normalize(refined_sum[c] / refined_cnt[c].float(), dim=-1)
            P_ref[c] = F.normalize(0.5 * P_nv[c] + 0.5 * u_p, dim=-1)

    preds = {}
    for it in u_items:
        sc = it["scene_id"]
        V = F.normalize(torch.from_numpy(mem[sc]["v_dec0"]).to(device=device, dtype=torch.float32), dim=-1)
        s_nv1 = V @ P_nv.T
        s_bg = (V @ P_bg.T).max(dim=1).values
        best_v1, best_c1 = s_nv1.max(dim=1)
        best_c1 = best_c1 + 1
        ps_mask = ((best_v1 - s_bg) > 0.05) & (best_v1 > 0.55)

        s_nv2 = V @ P_ref.T
        best_v2, best_c2 = s_nv2.max(dim=1)
        best_c2 = best_c2 + 1
        margin2 = best_v2 - s_bg

        m_ai = (~ps_mask) & (margin2 > 0.02) & (best_v2 >= ai_cos)
        m_nv = ps_mask | m_ai
        m_bg = (~m_nv) & (s_bg >= 0.72) & (margin2 < -0.15)

        out_p = torch.full((V.shape[0],), -1, dtype=torch.int8, device=device)
        out_w = torch.zeros(V.shape[0], dtype=torch.float32, device=device)
        out_p[m_ai] = best_c2[m_ai].to(torch.int8)
        out_w[m_ai] = 0.6
        out_p[ps_mask] = best_c1[ps_mask].to(torch.int8)
        out_w[ps_mask] = 1.0
        out_p[m_bg] = 0
        out_w[m_bg] = 0.8
        preds[sc] = (out_p.cpu().numpy(), out_w.cpu().numpy())
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, choices=[0, 1])
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 5])
    ap.add_argument("--splits", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out-root", default="/nas_data/jh_ws_ss/data/ws_ss_pseudo_s1_dec0")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    split_dir = os.path.join(_BASE, "code/3D_OCSB_v2/ws_ss_fs3d/splits_s1")
    cache_dir = os.path.join(_BASE, f"data/ws_ss_cache_s1/f{args.fold}")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    cfgs = {k: json.load(open(os.path.join(split_dir, f"scannet20_s1_f{args.fold}_k{k}.json"))) for k in args.shots}
    novel_ids = cfgs[args.shots[0]]["novel_ids"]
    num_novel = len(novel_ids)

    all_adapt_scans = set()
    for k, cfg in cfgs.items():
        for sp_id in args.splits:
            sp_obj = cfg["splits"][sp_id]
            all_adapt_scans.update(sp_obj["unlabeled_all_scans"])
            for it in sp_obj["support"]:
                all_adapt_scans.add(it["scene_id"])
    all_adapt_scans = sorted(all_adapt_scans)
    print(f"[FAST_MINE] fold={args.fold} device={device} unique_adapt_scans={len(all_adapt_scans)}", flush=True)
    mem = preload_fold_adapt_cache(cache_dir, all_adapt_scans, novel_ids, workers=args.workers)

    for k in args.shots:
        cfg = cfgs[k]
        out_dir = os.path.join(args.out_root, f"f{args.fold}_k{k}")
        os.makedirs(out_dir, exist_ok=True)
        audit_all = {}
        for sp_id in args.splits:
            t_sp = time.time()
            sp_obj = cfg["splits"][sp_id]
            u_scenes = sp_obj["unlabeled_all_scans"]
            s_x, s_y = build_support_from_mem(mem, sp_obj, device)
            u_items = [
                dict(
                    scene_id=sc,
                    n_vox=mem[sc]["n_vox"],
                    sp_feat=mem[sc]["sp_feat"],
                    sp_sizes=mem[sc]["sp_sizes"],
                    edge_src=mem[sc]["edge_src"],
                    edge_dst=mem[sc]["edge_dst"],
                    v_sp_ids=mem[sc]["v_sp_ids"],
                    v_gt=mem[sc]["v_gt"],
                )
                for sc in u_scenes
            ]
            s_protos = np.zeros((num_novel + 1, s_x.shape[1]), dtype=np.float32)
            for c in range(num_novel + 1):
                m = s_y == c
                if m.any():
                    p = s_x[m].mean(axis=0)
                    s_protos[c] = p / max(np.linalg.norm(p), 1e-6)

            head_s = train_balanced_head(s_x, s_y, num_novel, device, seed=42 + sp_id)
            banks = dict(
                attmpti_3d=mine_attmpti_3d(s_x, s_y, u_items, num_novel, device),
                gfsvl_3d=mine_gfsvl_3d_mem(s_x, s_y, mem, u_items, num_novel, device),
                scope_adapted=mine_scope_adapted(head_s, s_protos, u_items, num_novel, device),
            )
            sp_dir = os.path.join(out_dir, f"sp{sp_id}")
            os.makedirs(sp_dir, exist_ok=True)
            sp_audit = {}
            for mname, preds in banks.items():
                a = audit_voxel_bank(u_items, preds)
                sp_audit[mname] = a
                save_bank(os.path.join(sp_dir, f"{mname}.npz"), preds)
                print(
                    f"  [f{args.fold}_k{k} sp{sp_id}] {mname:14s}: Prec={a['prec']:5.2f}% Rec={a['rec']:5.2f}% "
                    f"BgPrec={a['bg_prec']:5.2f}% ActCls={a['active_cls']:2d}/10 NvPts={a['nv_pts']//1000:5d}k",
                    flush=True,
                )
            audit_all[f"sp{sp_id}"] = sp_audit
            print(f"  [DONE f{args.fold}_k{k} sp{sp_id} in {time.time()-t_sp:.1f}s]", flush=True)
        with open(os.path.join(out_dir, "check2a_audit_dec0.json"), "w", encoding="utf-8") as f:
            json.dump(audit_all, f, indent=2)
    print(f"[FOLD_{args.fold}_COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
