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


SCANNET20_CLASS_NAMES = {
    0: "wall", 1: "floor", 2: "cabinet", 3: "bed", 4: "chair",
    5: "sofa", 6: "table", 7: "door", 8: "window", 9: "bookshelf",
    10: "picture", 11: "counter", 12: "desk", 13: "curtain", 14: "refrigerator",
    15: "shower curtain", 16: "toilet", 17: "sink", 18: "bathtub", 19: "otherfurniture",
}

S3DIS13_CLASS_NAMES = {
    0: "ceiling", 1: "floor", 2: "wall", 3: "beam", 4: "column",
    5: "window", 6: "door", 7: "table", 8: "chair", 9: "sofa",
    10: "bookcase", 11: "board", 12: "clutter",
}


def resolve_class_names(class_ids: list, dataset: str) -> list:
    lut = SCANNET20_CLASS_NAMES if dataset == "scannet20" else S3DIS13_CLASS_NAMES
    return [lut.get(int(cid), f"cls_{int(cid)}") for cid in class_ids]


class FullResGeneralizedEvaluator:
    """Accumulates exact full-resolution confusion matrix over (B + N) classes for GFS-PCS metrics."""

    def __init__(self, base_names: list, novel_names: list):
        self.base_names = list(base_names)
        self.novel_names = list(novel_names)
        self.num_base = len(self.base_names)
        self.num_novel = len(self.novel_names)
        self.num_classes = self.num_base + self.num_novel
        self.conf_mat = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self.num_scenes = 0
        self.num_points = 0

    def update(self, pred: np.ndarray, gt: np.ndarray, valid_mask: np.ndarray = None):
        """Update with 1D integer arrays pred in {0..B+N-1}, gt in {-1, 0..B+N-1} (-1 ignored)."""
        pred = pred.reshape(-1)
        gt = gt.reshape(-1)
        assert pred.shape == gt.shape, f"Shape mismatch {pred.shape} vs {gt.shape}"
        m = (gt >= 0) & (gt < self.num_classes)
        if valid_mask is not None:
            m = m & valid_mask.reshape(-1).astype(bool)
        self.num_scenes += 1
        if not np.any(m):
            return
        g = gt[m].astype(np.int64)
        p = np.clip(pred[m].astype(np.int64), 0, self.num_classes - 1)
        self.num_points += int(g.size)
        c = self.num_classes
        self.conf_mat += np.bincount(g * c + p, minlength=c * c).reshape(c, c)

    def summary(self) -> dict:
        tp = np.diag(self.conf_mat)
        fp = self.conf_mat.sum(axis=0) - tp
        fn = self.conf_mat.sum(axis=1) - tp
        denom = tp + fp + fn
        iou = np.where(denom > 0, tp / np.maximum(denom, 1), 0.0) * 100.0
        b = self.num_base
        miou_b = float(iou[:b].mean()) if b > 0 else 0.0
        miou_n = float(iou[b:].mean()) if self.num_novel > 0 else 0.0
        miou_a = float(iou.mean()) if self.num_classes > 0 else 0.0
        hm = float(2.0 * miou_b * miou_n / max(miou_b + miou_n, 1e-12)) if (miou_b > 0.0 and miou_n > 0.0) else 0.0
        tot_tp_n = int(tp[b:].sum())
        tot_fp_n = int(fp[b:].sum())
        tot_fn_n = int(fn[b:].sum())
        prec_n = float(tot_tp_n / max(tot_tp_n + tot_fp_n, 1) * 100.0)
        rec_n = float(tot_tp_n / max(tot_tp_n + tot_fn_n, 1) * 100.0)
        fp_tp_n = float(tot_fp_n / max(tot_tp_n, 1))
        return dict(
            mIoU_B=miou_b,
            mIoU_N=miou_n,
            mIoU_A=miou_a,
            HM=hm,
            prec_N=prec_n,
            rec_N=rec_n,
            fp_div_tp_N=fp_tp_n,
            per_class_base_iou={n: float(v) for n, v in zip(self.base_names, iou[:b])},
            per_class_novel_iou={n: float(v) for n, v in zip(self.novel_names, iou[b:])},
            num_scenes=self.num_scenes,
            num_points=self.num_points,
        )


def map_raw_to_novel_labels(raw_seg: np.ndarray, novel_ids: list) -> np.ndarray:
    """Maps raw segment IDs -> 0 (Bg) and 1..N (Novel)."""
    out = np.zeros(raw_seg.shape[0], dtype=np.int32)
    for idx, cid in enumerate(novel_ids, start=1):
        out[raw_seg == cid] = idx
    return out


def map_raw_to_generalized_labels(raw_seg: np.ndarray, base_ids: list, novel_ids: list) -> np.ndarray:
    """Maps raw segment IDs -> 0..B-1 (Base), B..B+N-1 (Novel), -1 (unannotated / clutter ignored)."""
    out = np.full(raw_seg.shape[0], -1, dtype=np.int32)
    for idx, cid in enumerate(base_ids):
        out[raw_seg == cid] = idx
    offset = len(base_ids)
    for idx, cid in enumerate(novel_ids):
        out[raw_seg == cid] = offset + idx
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
