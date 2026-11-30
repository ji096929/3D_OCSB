"""Leak-free S3DIS 2-fold Base-only dataset for Scheme-1 PTv3 Stage-1 pretraining."""

import os
import json
import glob
import numpy as np
from pointcept.datasets.builder import DATASETS
from pointcept.datasets.defaults import DefaultDataset

# Exact verified S3DIS 13-class order (0..12; 12=clutter ignored in 2-fold FS3D)
S3DIS_NAMES = (
    "ceiling", "floor", "wall", "beam", "column",
    "window", "door", "table", "chair", "sofa",
    "bookcase", "board", "clutter",
)

# Exact COSeg / attMPTI S3DIS 2-fold split (6 novel / 6 base; clutter=12 -> -1)
S3DIS_FOLD_NOVEL_IDS = {
    0: [0, 3, 4, 8, 10, 11],  # ceiling, beam, column, chair, bookcase, board
    1: [1, 2, 5, 6, 7, 9],    # floor, wall, window, door, table, sofa
}
S3DIS_FOLD_BASE_IDS = {
    0: [1, 2, 5, 6, 7, 9],
    1: [0, 3, 4, 8, 10, 11],
}


@DATASETS.register_module()
class S3DISFoldBaseDataset(DefaultDataset):
    """Loads /data01/jh/data/s3dis/{Area_*}/{room} with strict Base-only remapping (0..5).

    Strictly keeps ONLY the 6 Base classes for cvfold (remapped to 0..5) and sets
    ALL 6 Novel classes + clutter (12) to ignore_index (-1).
    When allowed_rooms_file is provided, restricts data_list strictly to d_base_rooms (40%).
    """

    def __init__(self, cvfold=0, allowed_rooms_file=None, allowed_rooms_key="d_base_rooms", **kwargs):
        assert cvfold in (0, 1), f"Invalid cvfold={cvfold}"
        self.cvfold = int(cvfold)
        self.base_ids = S3DIS_FOLD_BASE_IDS[self.cvfold]
        self.novel_ids = S3DIS_FOLD_NOVEL_IDS[self.cvfold]
        self.lookup = np.full(13, -1, dtype=np.int32)
        for new_idx, orig_id in enumerate(self.base_ids):
            self.lookup[orig_id] = new_idx
        self.allowed_rooms_file = allowed_rooms_file
        self.allowed_rooms_key = allowed_rooms_key
        super().__init__(**kwargs)

    def get_data_list(self):
        if isinstance(self.split, str):
            areas = [self.split]
        else:
            areas = list(self.split)
        data_list = []
        for area in areas:
            area_dir = os.path.join(self.data_root, area)
            for room in sorted(os.listdir(area_dir)):
                rp = os.path.join(area_dir, room)
                if os.path.isdir(rp):
                    data_list.append(rp)
        if self.allowed_rooms_file is not None:
            with open(self.allowed_rooms_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
            allowed = set(meta[self.allowed_rooms_key])
            data_list = [
                p for p in data_list
                if f"{os.path.basename(os.path.dirname(p))}/{os.path.basename(p)}" in allowed
            ]
            assert len(data_list) > 0, "S3DIS allowed_rooms filter left 0 rooms!"
        return data_list

    def get_data_name(self, idx):
        p = self.data_list[idx % len(self.data_list)]
        return f"{os.path.basename(os.path.dirname(p))}_{os.path.basename(p)}"

    def get_data(self, idx):
        data_path = self.data_list[idx % len(self.data_list)]
        name = self.get_data_name(idx)
        coord = np.load(os.path.join(data_path, "coord.npy")).astype(np.float32)
        color = np.load(os.path.join(data_path, "color.npy")).astype(np.float32)
        normal = np.load(os.path.join(data_path, "normal.npy")).astype(np.float32)
        seg = np.load(os.path.join(data_path, "segment.npy")).reshape(-1).astype(np.int32)

        segment = np.full_like(seg, -1, dtype=np.int32)
        valid = (seg >= 0) & (seg < 13)
        segment[valid] = self.lookup[seg[valid]]

        return dict(
            coord=coord,
            color=color,
            normal=normal,
            segment=segment,
            name=name,
            split="train" if isinstance(self.split, (list, tuple)) else str(self.split),
        )
