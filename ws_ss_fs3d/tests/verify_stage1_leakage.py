"""Mandatory pre-launch zero-leakage unit test for ScanNet-20 Fold-0/1 Stage-1 PTv3."""

import os
import sys
import numpy as np

sys.path.insert(0, "/data01/jh/code/GFS-VL")
sys.path.insert(0, "/data01/jh/code/3D_OCSB_v2")

from pointcept.utils.config import Config
from pointcept.datasets import build_dataset
from ws_ss_fs3d.stage1.scannet20_fold_dataset import FOLD_BASE_IDS, FOLD_NOVEL_IDS


def verify_fold(fold: int, cfg_path: str):
    cfg = Config.fromfile(cfg_path)
    assert cfg.epoch == 100 and cfg.eval_epoch == 100, f"Bad epoch={cfg.epoch}/{cfg.eval_epoch}"
    assert cfg.model.num_classes == 10, f"Bad num_classes={cfg.model.num_classes}"

    novel_set = set(FOLD_NOVEL_IDS[fold])
    base_set = set(FOLD_BASE_IDS[fold])
    assert novel_set.isdisjoint(base_set) and len(novel_set | base_set) == 20

    for split in ("train", "val"):
        ds = build_dataset(cfg.data[split])
        seen = set()
        for idx in range(min(10, len(ds.data_list))):
            raw = ds.get_data(idx)
            seg_out = raw["segment"]
            uniq = set(np.unique(seg_out).tolist())
            assert uniq <= set(range(-1, 10)), f"Out-of-range labels {uniq}"
            seen |= uniq

            # Cross-check directly against raw segment20.npy
            seg20 = np.load(os.path.join(ds.data_list[idx], "segment20.npy")).reshape(-1)
            novel_mask = np.isin(seg20, list(novel_set))
            if novel_mask.any():
                assert np.all(seg_out[novel_mask] == -1), f"LEAKAGE in fold {fold} {split} idx={idx}!"
            base_mask = np.isin(seg20, list(base_set))
            if base_mask.any():
                assert np.all(seg_out[base_mask] >= 0), f"Missing base label in fold {fold} {split}"
        print(f"[PASS] Fold-{fold} {split}: 0 novel leakage, seen_labels={sorted(seen)}")


if __name__ == "__main__":
    verify_fold(0, "/data01/jh/code/3D_OCSB_v2/ws_ss_fs3d/stage1/ptv3_s20_f0_base.py")
    verify_fold(1, "/data01/jh/code/3D_OCSB_v2/ws_ss_fs3d/stage1/ptv3_s20_f1_base.py")
    print("ALL STAGE-1 LEAKAGE TESTS PASSED.")
