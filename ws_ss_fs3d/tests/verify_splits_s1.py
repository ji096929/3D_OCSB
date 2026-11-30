"""Strict 4-way zero-leakage verification for Scheme-1 40:60 splits."""

import os
import glob
import json
import numpy as np


def room_prefix(sc: str) -> str:
    return sc.split("_")[0]


def verify_all(splits_dir: str, data_root: str):
    master = json.load(open(os.path.join(splits_dir, "d_base_rooms_s1.json"), "r", encoding="utf-8"))
    d_base = set(master["d_base_rooms"])
    d_adapt = set(master["d_adapt_rooms"])
    q_scenes = master["val_scenes"]
    q_rooms = {room_prefix(s) for s in q_scenes}

    assert len(q_scenes) == 312, f"Expected 312 val scans, got {len(q_scenes)}"
    assert d_base.isdisjoint(d_adapt), "D_base and D_adapt overlap!"
    assert d_base.isdisjoint(q_rooms), "D_base and Q overlap!"
    assert d_adapt.isdisjoint(q_rooms), "D_adapt and Q overlap!"
    ratio = len(d_base) / (len(d_base) + len(d_adapt))
    assert 0.39 <= ratio <= 0.41, f"Unexpected base ratio {ratio:.4f}"
    print(f"[PASS] Master partition: D_base={len(d_base)} ({ratio:.1%}), D_adapt={len(d_adapt)}, Q={len(q_scenes)} scans")

    files = sorted(glob.glob(os.path.join(splits_dir, "scannet20_s1_f*.json")))
    assert len(files) == 4, f"Expected 4 split JSONs, found {len(files)}"

    for fp in files:
        cfg = json.load(open(fp, "r", encoding="utf-8"))
        assert set(cfg["d_base_rooms"]) == d_base
        assert set(cfg["d_adapt_rooms"]) == d_adapt
        assert len(cfg["query_val_scenes"]) == 312
        novel_ids = cfg["novel_ids"]
        k_shot = cfg["k_shot"]

        hit_rates = []
        for sp in cfg["splits"]:
            s_rooms = {room_prefix(x["scene_id"]) for x in sp["support"]}
            u_rooms_1 = {room_prefix(s) for s in sp["unlabeled_scenes_nested"]}
            u_rooms_all = {room_prefix(s) for s in sp["unlabeled_all_scans"]}
            assert u_rooms_1 == u_rooms_all == set(sp["unlabeled_rooms_nested"])

            # Hard 4-way physical-room disjointness
            assert d_base.isdisjoint(s_rooms), f"D_base cap S != empty in {fp}"
            assert d_base.isdisjoint(u_rooms_all), f"D_base cap U != empty in {fp}"
            assert s_rooms.isdisjoint(u_rooms_all), f"S cap U != empty in {fp}"
            assert (d_base | s_rooms | u_rooms_all).isdisjoint(q_rooms), f"Train cap Q != empty in {fp}"
            assert (s_rooms | u_rooms_all) == d_adapt, "S union U must equal full D_adapt!"

            # Check exact K-shot counts
            assert len(sp["support"]) == len(novel_ids) * k_shot
            for item in sp["support"]:
                assert item["n_pts"] >= 50
                assert item["orig_class_id"] in novel_ids

            # Spot-check U class coverage on split 0
            if sp["split_id"] == 0:
                present = set()
                for sc in sp["unlabeled_scenes_nested"]:
                    seg = np.load(os.path.join(data_root, "train", sc, "segment20.npy")).reshape(-1)
                    u_c = set(np.unique(seg).tolist())
                    for nid in novel_ids:
                        if nid in u_c:
                            present.add(nid)
                hit_rates.append(len(present) / len(novel_ids) * 100.0)

        print(
            f"[PASS] {os.path.basename(fp)}: 4-way 0 overlap | 5 splits | "
            f"U(sp0)={cfg['splits'][0]['num_u_rooms']} rooms ({cfg['splits'][0]['num_u_scans']} scans) | "
            f"U novel-class coverage={hit_rates[0]:.1f}%"
        )

    print("ALL SCHEME-1 4-WAY SPLIT TESTS PASSED.")


if __name__ == "__main__":
    verify_all("/data01/jh/code/3D_OCSB_v2/ws_ss_fs3d/splits_s1", "/data01/jh/data/scannet200_gfs")
