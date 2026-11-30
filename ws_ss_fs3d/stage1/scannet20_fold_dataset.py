"""Leak-free ScanNet-20 2-fold Base-only dataset for PTv3 Stage-1 pretraining."""

import os
import json
import numpy as np
from pointcept.datasets.builder import DATASETS
from pointcept.datasets.scannet import ScanNetDataset

# Exact verified segment20.npy class order (0..19, ignore=-1)
SCANNET20_NAMES = (
    "wall", "floor", "cabinet", "bed", "chair",
    "sofa", "table", "door", "window", "bookshelf",
    "picture", "counter", "desk", "curtain", "refrigerator",
    "shower curtain", "toilet", "sink", "bathtub", "otherfurniture",
)

# Exact COSeg / attMPTI 2-fold split mapped to segment20.npy IDs
FOLD_NOVEL_IDS = {
    0: [1, 2, 3, 4, 7, 9, 11, 12, 13, 18],
    1: [0, 5, 6, 8, 10, 14, 15, 16, 17, 19],
}
FOLD_BASE_IDS = {
    0: [0, 5, 6, 8, 10, 14, 15, 16, 17, 19],
    1: [1, 2, 3, 4, 7, 9, 11, 12, 13, 18],
}


@DATASETS.register_module()
class ScanNet20FoldBaseDataset(ScanNetDataset):
    """Loads scannet200_gfs/{train,val}/scene* with segment20.npy.

    Strictly keeps ONLY the 10 Base classes for the given cvfold (remapped to 0..9)
    and sets ALL 10 Novel classes + ignore (-1) to ignore_index (-1).
    """

    def __init__(self, cvfold=0, allowed_rooms_file=None, allowed_rooms_key="d_base_rooms", **kwargs):
        assert cvfold in (0, 1), f"Invalid cvfold={cvfold}"
        self.cvfold = int(cvfold)
        self.base_ids = FOLD_BASE_IDS[self.cvfold]
        self.novel_ids = FOLD_NOVEL_IDS[self.cvfold]
        self.lookup = np.full(20, -1, dtype=np.int32)
        for new_idx, orig_id in enumerate(self.base_ids):
            self.lookup[orig_id] = new_idx
        self.allowed_rooms_file = allowed_rooms_file
        self.allowed_rooms_key = allowed_rooms_key
        super().__init__(**kwargs)

    def get_data_list(self):
        data_list = super().get_data_list()
        if self.allowed_rooms_file is not None:
            with open(self.allowed_rooms_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
            allowed = set(meta[self.allowed_rooms_key])
            orig_n = len(data_list)
            data_list = [
                p for p in data_list
                if os.path.basename(p).split("_")[0] in allowed
            ]
            assert len(data_list) > 0, f"Filter left 0 scenes from {orig_n}!"
        return data_list

    def get_data(self, idx):
        data_path = self.data_list[idx % len(self.data_list)]
        name = self.get_data_name(idx)
        coord = np.load(os.path.join(data_path, "coord.npy")).astype(np.float32)
        color = np.load(os.path.join(data_path, "color.npy")).astype(np.float32)
        normal = np.load(os.path.join(data_path, "normal.npy")).astype(np.float32)
        seg20 = np.load(os.path.join(data_path, "segment20.npy")).reshape(-1).astype(np.int32)

        segment = np.full_like(seg20, -1, dtype=np.int32)
        valid = (seg20 >= 0) & (seg20 < 20)
        segment[valid] = self.lookup[seg20[valid]]

        return dict(
            coord=coord,
            color=color,
            normal=normal,
            segment=segment,
            name=name,
            split=self.split,
        )
