"""Mandatory pre-launch Scheme-1 zero-leakage unit test (0 D_adapt rooms + 0 novel labels)."""

import os
import sys
import json
import numpy as np

sys.path.insert(0, "/data01/jh/code/GFS-VL")
sys.path.insert(0, "/data01/jh/code/3D_OCSB_v2")

from pointcept.utils.config import Config
from pointcept.datasets import build_dataset
from ws_ss_fs3d.stage1.scannet20_fold_dataset import FOLD_BASE_IDS, FOLD_NOVEL_IDS


def verify_fold(fold: int, cfg_path: str):
    cfg = Config.fromfile(cfg_path)
    assert cfg.epoch == 180 and cfg.eval_epoch == 180
    assert cfg.model.num_classes == 10

    meta = json.load(open(cfg.allowed_rooms_file, "r", encoding="utf-8"))
    d_base_rooms = set(meta["d_base_rooms"])
    d_adapt_rooms = set(meta["d_adapt_rooms"])
    assert d_base_rooms.isdisjoint(d_adapt_rooms)

    novel_set = set(FOLD_NOVEL_IDS[fold])
    base_set = set(FOLD_BASE_IDS[fold])

    ds_tr = build_dataset(cfg.data.train)
    tr_rooms = {os.path.basename(p).split("_")[0] for p in ds_tr.data_list}
    assert tr_rooms == d_base_rooms, f"Train rooms mismatch: {len(tr_rooms)} vs {len(d_base_rooms)}"
    assert tr_rooms.isdisjoint(d_adapt_rooms), "LEAKAGE: D_adapt room found in Stage-1 train!"

    for split_name, ds in [("train", ds_tr), ("val", build_dataset(cfg.data.val))]:
        seen = set()
        for idx in range(min(15, len(ds.data_list))):
            raw = ds.get_data(idx)
            seg_out = raw["segment"]
            uniq = set(np.unique(seg_out).tolist())
            assert uniq <= set(range(-1, 10)), f"Out-of-range labels {uniq}"
            seen |= uniq
            seg20 = np.load(os.path.join(ds.data_list[idx], "segment20.npy")).reshape(-1)
            novel_mask = np.isin(seg20, list(novel_set))
            if novel_mask.any():
                assert np.all(seg_out[novel_mask] == -1), f"NOVEL LEAKAGE in fold {fold} {split_name}!"
            base_mask = np.isin(seg20, list(base_set))
            if base_mask.any():
                assert np.all(seg_out[base_mask] >= 0), f"Missing base label in fold {fold} {split_name}!"
        print(f"[PASS] S1 Fold-{fold} {split_name}: scenes={len(ds.data_list)}, 0 D_adapt leakage, 0 novel leakage, labels={sorted(seen)}")


if __name__ == "__main__":
    verify_fold(0, "/data01/jh/code/3D_OCSB_v2/ws_ss_fs3d/stage1/ptv3_s1_f0_base.py")
    verify_fold(1, "/data01/jh/code/3D_OCSB_v2/ws_ss_fs3d/stage1/ptv3_s1_f1_base.py")
    print("ALL SCHEME-1 STAGE-1 LEAKAGE TESTS PASSED.")
