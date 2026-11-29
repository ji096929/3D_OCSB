"""Verify zero-leakage, physical-room disjointness, and blind U hit rates for all frozen splits."""

import os
import glob
import json
import numpy as np


def prefix(sc: str, ds: str) -> str:
    return sc.split("_")[0] if ds == "scannet20" else sc


def verify_one(path: str):
    data = json.load(open(path, "r", encoding="utf-8"))
    ds = data["dataset"]
    nids = data["novel_ids"]
    k = data["k_shot"]
    q_scenes = data["query_val_scenes"]
    q_pref = {prefix(s, ds) for s in q_scenes}

    expected_q = 312 if ds == "scannet20" else 50
    assert len(q_scenes) == expected_q, f"{path}: Q={len(q_scenes)} != {expected_q}"
    assert len(data["splits"]) == 5

    data_root = "/data01/jh/data/scannet200_gfs/train" if ds == "scannet20" else "/data01/jh/data/ScanNetpp/train"
    hit_rates = []

    for sp in data["splits"]:
        sup = sp["support"]
        assert len(sup) == len(nids) * k
        s_pref = {prefix(x["scene_id"], ds) for x in sup}
        u_all = sp["unlabeled_scenes_nested"]
        u_pref = {prefix(s, ds) for s in u_all}
        assert len(u_pref) == len(u_all), "Duplicate physical rooms in U!"
        assert s_pref.isdisjoint(u_pref), "LEAKAGE: S and U share physical room!"
        assert s_pref.isdisjoint(q_pref), "LEAKAGE: S and Q share physical room!"
        assert u_pref.isdisjoint(q_pref), "LEAKAGE: U and Q share physical room!"

        # Check blind hit rate at default M=20
        u20 = u_all[:20]
        present = set()
        for sc in u20:
            if ds == "scannet20":
                seg = np.load(os.path.join(data_root, sc, "segment20.npy")).reshape(-1)
            else:
                seg = np.load(os.path.join(data_root, sc, "segment.npy"))
                if seg.ndim == 2:
                    seg = seg[:, 0]
            present |= set(np.unique(seg).tolist())
        hit = sum(1 for cid in nids if cid in present) / len(nids)
        hit_rates.append(hit)

    print(
        f"[PASS] {os.path.basename(path):24s} | Q={len(q_scenes)} | "
        f"5-split blind U(M=20) hit={np.mean(hit_rates)*100:.1f}% (min={np.min(hit_rates)*100:.1f}%)"
    )


if __name__ == "__main__":
    for p in sorted(glob.glob("/data01/jh/code/3D_OCSB_v2/ws_ss_fs3d/splits/*.json")):
        verify_one(p)
    print("ALL FROZEN SPLITS VERIFIED ZERO-LEAKAGE.")
