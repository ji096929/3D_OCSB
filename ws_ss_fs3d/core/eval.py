"""Unified full-resolution official val evaluator for WS-SS-FS3D.

Label convention everywhere in ws_ss_fs3d:
    0       = Background (non-novel classes + unannotated)
    1 .. N  = Novel classes (in exact order of split JSON `novel_ids`)
    -1      = Ignore (optional; by default evaluated over all valid points)
"""

import numpy as np


class FullResCumulEvaluator:
    """Accumulates exact TP, FP, FN across 100% full-resolution official val scenes."""

    def __init__(self, novel_names: list):
        self.novel_names = list(novel_names)
        self.num_novel = len(novel_names)
        self.tp = np.zeros(self.num_novel, dtype=np.int64)
        self.fp = np.zeros(self.num_novel, dtype=np.int64)
        self.fn = np.zeros(self.num_novel, dtype=np.int64)
        self.num_scenes = 0
        self.num_points = 0

    def update(self, pred: np.ndarray, gt: np.ndarray, valid_mask: np.ndarray = None):
        """Update with 1D integer arrays pred, gt in {0..N} (0=Bg, 1..N=Novel)."""
        pred = pred.reshape(-1)
        gt = gt.reshape(-1)
        assert pred.shape == gt.shape, f"Shape mismatch {pred.shape} vs {gt.shape}"
        if valid_mask is not None:
            m = valid_mask.reshape(-1).astype(bool)
            pred = pred[m]
            gt = gt[m]
        self.num_scenes += 1
        self.num_points += int(gt.size)

        for c in range(1, self.num_novel + 1):
            p_c = pred == c
            g_c = gt == c
            tp = int(np.logical_and(p_c, g_c).sum())
            fp = int(np.logical_and(p_c, ~g_c).sum())
            fn = int(np.logical_and(~p_c, g_c).sum())
            self.tp[c - 1] += tp
            self.fp[c - 1] += fp
            self.fn[c - 1] += fn

    def summary(self) -> dict:
        denom = self.tp + self.fp + self.fn
        iou = np.where(denom > 0, self.tp / np.maximum(denom, 1), 0.0)
        tot_tp = int(self.tp.sum())
        tot_fp = int(self.fp.sum())
        tot_fn = int(self.fn.sum())
        prec = tot_tp / max(tot_tp + tot_fp, 1)
        rec = tot_tp / max(tot_tp + tot_fn, 1)
        fp_tp = tot_fp / max(tot_tp, 1)
        return dict(
            mIoU=float(iou.mean() * 100.0),
            prec=float(prec * 100.0),
            rec=float(rec * 100.0),
            fp_div_tp=float(fp_tp),
            per_class_iou={n: float(v * 100.0) for n, v in zip(self.novel_names, iou)},
            num_scenes=self.num_scenes,
            num_points=self.num_points,
        )


def map_raw_to_novel_labels(raw_seg: np.ndarray, novel_ids: list) -> np.ndarray:
    """Maps raw segment IDs -> 0 (Bg) and 1..N (Novel)."""
    out = np.zeros(raw_seg.shape[0], dtype=np.int32)
    for idx, cid in enumerate(novel_ids, start=1):
        out[raw_seg == cid] = idx
    return out


def aggregate_splits(results: list) -> dict:
    mious = [r["mIoU"] for r in results]
    precs = [r["prec"] for r in results]
    recs = [r["rec"] for r in results]
    fptps = [r["fp_div_tp"] for r in results]
    return dict(
        n_splits=len(results),
        mIoU_mean=float(np.mean(mious)),
        mIoU_std=float(np.std(mious)),
        prec_mean=float(np.mean(precs)),
        rec_mean=float(np.mean(recs)),
        fp_div_tp_mean=float(np.mean(fptps)),
        per_split_mIoU=[round(x, 2) for x in mious],
    )
