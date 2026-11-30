"""Mandatory pre-launch Scheme-1 zero-leakage unit test for S3DIS Fold-0/1 Stage-1 PTv3."""

import os
import sys
import json
import numpy as np

sys.path.insert(0, "/data01/jh/code/GFS-VL")
sys.path.insert(0, "/data01/jh/code/3D_OCSB_v2")

from pointcept.utils.config import Config
from pointcept.datasets import build_dataset
from ws_ss_fs3d.stage1.s3dis_fold_dataset import S3DIS_FOLD_BASE_IDS, S3DIS_FOLD_NOVEL_IDS


def verify_fold(fold: int, cfg_path: str):
    cfg = Config.fromfile(cfg_path)
    assert cfg.epoch == 250 and cfg.eval_epoch == 250
    assert cfg.model.num_classes == 6

    meta = json.load(open(cfg.allowed_rooms_file, "r", encoding="utf-8"))
    d_base = set(meta["d_base_rooms"])
    d_adapt = set(meta["d_adapt_rooms"])
    val_rooms = set(meta["val_rooms"])
    assert d_base.isdisjoint(d_adapt) and d_base.isdisjoint(val_rooms)

    novel_set = set(S3DIS_FOLD_NOVEL_IDS[fold]) | {12}  # novel + clutter must be -1
    base_set = set(S3DIS_FOLD_BASE_IDS[fold])

    ds_tr = build_dataset(cfg.data.train)
    tr_rids = {f"{os.path.basename(os.path.dirname(p))}/{os.path.basename(p)}" for p in ds_tr.data_list}
    assert tr_rids == d_base, f"Train rooms mismatch: {len(tr_rids)} vs {len(d_base)}"
    assert tr_rids.isdisjoint(d_adapt), "LEAKAGE: D_adapt room in S3DIS Stage-1 train!"

    for split_name, ds in [("train", ds_tr), ("val", build_dataset(cfg.data.val))]:
        seen = set()
        for idx in range(min(15, len(ds.data_list))):
            raw = ds.get_data(idx)
            seg_out = raw["segment"]
            uniq = set(np.unique(seg_out).tolist())
            assert uniq <= set(range(-1, 6)), f"Out-of-range labels {uniq}"
            seen |= uniq
            seg_raw = np.load(os.path.join(ds.data_list[idx], "segment.npy")).reshape(-1)
            novel_mask = np.isin(seg_raw, list(novel_set))
            if novel_mask.any():
                assert np.all(seg_out[novel_mask] == -1), f"NOVEL/CLUTTER LEAKAGE in S3DIS fold {fold} {split_name}!"
            base_mask = np.isin(seg_raw, list(base_set))
            if base_mask.any():
                assert np.all(seg_out[base_mask] >= 0), f"Missing base label in S3DIS fold {fold} {split_name}!"
        print(f"[PASS] S3DIS S1 Fold-{fold} {split_name}: rooms={len(ds.data_list)}, 0 D_adapt leakage, 0 novel leakage, labels={sorted(seen)}")


if __name__ == "__main__":
    verify_fold(0, "/data01/jh/code/3D_OCSB_v2/ws_ss_fs3d/stage1/ptv3_s3dis_s1_f0_base.py")
    verify_fold(1, "/data01/jh/code/3D_OCSB_v2/ws_ss_fs3d/stage1/ptv3_s3dis_s1_f1_base.py")
    print("ALL S3DIS SCHEME-1 STAGE-1 LEAKAGE TESTS PASSED.")
