"""Generate & freeze paper-grade 5-split zero-leakage JSON splits for WS-SS-FS3D.

Guarantees:
1. Q = 100% official full-resolution val set (312 ScanNet scans / 50 ScanNet++ rooms).
2. S and blind U sampled strictly from official train set.
3. Physical-room prefix disjointness: prefix(S) cap prefix(U) == empty.
4. Zero label peeking during blind U sampling; U stores nested M=50 (or 30) room list.
"""

import os
import sys
import json
import glob
from collections import defaultdict
import numpy as np

sys.path.insert(0, "/data01/jh/code/GFS-VL")
sys.path.insert(0, "/data01/jh/code/3D_OCSB_v2")

from ws_ss_fs3d.stage1.scannet20_fold_dataset import (
    SCANNET20_NAMES,
    FOLD_NOVEL_IDS,
    FOLD_BASE_IDS,
)

NUM_SPLITS = 5
MIN_INST_PTS = 50


def room_prefix(scene_id: str, dataset: str) -> str:
    return scene_id.split("_")[0] if dataset == "scannet20" else scene_id


def collect_scannet20_instances(data_root: str):
    train_dirs = sorted(glob.glob(os.path.join(data_root, "train", "scene*")))
    val_dirs = sorted(glob.glob(os.path.join(data_root, "val", "scene*")))
    val_scenes = [os.path.basename(d) for d in val_dirs]

    # Map class_id -> list of (scene_id, instance_id, n_pts)
    cls_to_insts = defaultdict(list)
    room_to_scans = defaultdict(list)

    for d in train_dirs:
        sc = os.path.basename(d)
        room_to_scans[room_prefix(sc, "scannet20")].append(sc)
        seg20 = np.load(os.path.join(d, "segment20.npy")).reshape(-1)
        inst = np.load(os.path.join(d, "instance.npy"))
        if inst.ndim == 2:
            inst = inst[:, 0]
        inst = inst.reshape(-1)
        valid = (seg20 >= 0) & (seg20 < 20) & (inst >= 0)
        if not valid.any():
            continue
        # Group by (inst_id) -> majority class
        u_insts, inv, counts = np.unique(inst[valid], return_inverse=True, return_counts=True)
        seg_v = seg20[valid]
        for idx_i, (iid, cnt) in enumerate(zip(u_insts, counts)):
            if cnt < MIN_INST_PTS:
                continue
            pts_cls = seg_v[inv == idx_i]
            vals, c_cnts = np.unique(pts_cls, return_counts=True)
            maj_c = int(vals[c_cnts.argmax()])
            maj_cnt = int(c_cnts.max())
            if maj_cnt >= MIN_INST_PTS:
                cls_to_insts[maj_c].append((sc, int(iid), maj_cnt))

    # Also handle stuff classes like floor/wall that may have inst == -1
    for d in train_dirs:
        sc = os.path.basename(d)
        seg20 = np.load(os.path.join(d, "segment20.npy")).reshape(-1)
        inst = np.load(os.path.join(d, "instance.npy"))
        if inst.ndim == 2:
            inst = inst[:, 0]
        inst = inst.reshape(-1)
        for c in (0, 1):  # wall, floor
            m = (seg20 == c)
            if m.sum() >= MIN_INST_PTS:
                # Only add if not already represented via valid instance IDs
                if not any(x[0] == sc for x in cls_to_insts[c]):
                    cls_to_insts[c].append((sc, -1, int(m.sum())))

    return cls_to_insts, room_to_scans, val_scenes


def collect_scannetpp_instances(data_root: str):
    from pointcept.datasets.preprocessing.scannetpp.metadata.semantic_benchmark.top100 import (
        CLASS_LABELS_100,
        CLASS_LABELS_BASE,
        CLASS_LABELS_BASE_NOVEL,
    )
    lbl2id = {n: i for i, n in enumerate(CLASS_LABELS_100)}
    base_names = list(CLASS_LABELS_BASE)
    novel_names = [n for n in CLASS_LABELS_BASE_NOVEL if n not in CLASS_LABELS_BASE]
    base_ids = [lbl2id[n] for n in base_names]
    novel_ids = [lbl2id[n] for n in novel_names]
    novel_set = set(novel_ids)

    train_dirs = sorted([d for d in glob.glob(os.path.join(data_root, "train", "*")) if os.path.isdir(d)])
    val_dirs = sorted([d for d in glob.glob(os.path.join(data_root, "val", "*")) if os.path.isdir(d)])
    val_scenes = [os.path.basename(d) for d in val_dirs]

    cls_to_insts = defaultdict(list)
    room_to_scans = {}
    for d in train_dirs:
        sc = os.path.basename(d)
        room_to_scans[sc] = [sc]
        seg = np.load(os.path.join(d, "segment.npy"))
        if seg.ndim == 2:
            seg = seg[:, 0]
        seg = seg.reshape(-1)
        inst = np.load(os.path.join(d, "instance.npy"))
        if inst.ndim == 2:
            inst = inst[:, 0]
        inst = inst.reshape(-1)
        valid = np.isin(seg, novel_ids) & (inst >= 0)
        if not valid.any():
            continue
        u_insts, inv, counts = np.unique(inst[valid], return_inverse=True, return_counts=True)
        seg_v = seg[valid]
        for idx_i, (iid, cnt) in enumerate(zip(u_insts, counts)):
            if cnt < MIN_INST_PTS:
                continue
            pts_cls = seg_v[inv == idx_i]
            vals, c_cnts = np.unique(pts_cls, return_counts=True)
            maj_c = int(vals[c_cnts.argmax()])
            maj_cnt = int(c_cnts.max())
            if maj_c in novel_set and maj_cnt >= MIN_INST_PTS:
                cls_to_insts[maj_c].append((sc, int(iid), maj_cnt))

    return cls_to_insts, room_to_scans, val_scenes, base_ids, novel_ids, novel_names


def build_json_splits(
    dataset: str,
    fold: int,
    novel_ids: list,
    novel_names: list,
    base_ids: list,
    cls_to_insts: dict,
    room_to_scans: dict,
    val_scenes: list,
    k_shot: int,
    m_max: int,
    out_path: str,
):
    splits = []
    all_rooms = sorted(room_to_scans.keys())

    for sp in range(NUM_SPLITS):
        rng = np.random.default_rng(2026 + sp * 100 + fold * 10 + k_shot)
        support = []
        used_support_rooms = set()

        for c_idx, cid in enumerate(novel_ids):
            cands = sorted(cls_to_insts[cid])
            assert len(cands) >= k_shot, f"{dataset} fold={fold} cls={cid} only {len(cands)} < {k_shot}"
            # Prefer instances from distinct rooms when possible
            by_room = defaultdict(list)
            for sc, iid, cnt in cands:
                by_room[room_prefix(sc, dataset)].append((sc, iid, cnt))
            cand_rooms = sorted(by_room.keys())
            if len(cand_rooms) >= k_shot:
                chosen_rooms = rng.choice(cand_rooms, size=k_shot, replace=False)
                chosen = []
                for r in chosen_rooms:
                    opts = by_room[r]
                    pick = opts[int(rng.integers(0, len(opts)))]
                    chosen.append(pick)
            else:
                idxs = rng.choice(len(cands), size=k_shot, replace=False)
                chosen = [cands[int(i)] for i in idxs]

            for sc, iid, cnt in chosen:
                used_support_rooms.add(room_prefix(sc, dataset))
                support.append(dict(
                    novel_idx=c_idx + 1,  # 1..N (0 reserved for Bg)
                    orig_class_id=int(cid),
                    class_name=novel_names[c_idx],
                    scene_id=sc,
                    instance_id=int(iid),
                    n_pts=int(cnt),
                ))

        # Blindly sample U from remaining physical rooms WITHOUT peeking at any labels
        rem_rooms = [r for r in all_rooms if r not in used_support_rooms]
        assert len(rem_rooms) >= m_max, f"Not enough remaining rooms: {len(rem_rooms)} < {m_max}"
        u_rooms = rng.choice(rem_rooms, size=m_max, replace=False).tolist()
        # Deterministic 1 scan per physical room
        u_scenes = [sorted(room_to_scans[r])[0] for r in u_rooms]

        splits.append(dict(
            split_id=sp,
            seed=int(2026 + sp * 100 + fold * 10 + k_shot),
            support=support,
            support_scenes=sorted(list({x["scene_id"] for x in support})),
            unlabeled_scenes_nested=u_scenes,
            default_M=20,
        ))

    payload = dict(
        dataset=dataset,
        fold=fold,
        k_shot=k_shot,
        m_max=m_max,
        default_M=20,
        num_splits=NUM_SPLITS,
        novel_ids=novel_ids,
        novel_names=novel_names,
        base_ids=base_ids,
        query_val_scenes=val_scenes,
        splits=splits,
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[SAVED] {out_path} ({NUM_SPLITS} splits, Q={len(val_scenes)}, U_nested={m_max})")


def main():
    out_dir = "/data01/jh/code/3D_OCSB_v2/ws_ss_fs3d/splits"
    print("Scanning ScanNet-20 train instances...")
    sc_insts, sc_rooms, sc_val = collect_scannet20_instances("/data01/jh/data/scannet200_gfs")
    for fold in (0, 1):
        nids = FOLD_NOVEL_IDS[fold]
        nnames = [SCANNET20_NAMES[i] for i in nids]
        bids = FOLD_BASE_IDS[fold]
        for k in (1, 5):
            build_json_splits(
                "scannet20", fold, nids, nnames, bids,
                sc_insts, sc_rooms, sc_val, k, 50,
                os.path.join(out_dir, f"scannet20_f{fold}_k{k}.json"),
            )

    print("Scanning ScanNet++ train instances...")
    pp_insts, pp_rooms, pp_val, pp_bids, pp_nids, pp_nnames = collect_scannetpp_instances("/data01/jh/data/ScanNetpp")
    for k in (1, 5):
        build_json_splits(
            "scannetpp", 0, pp_nids, pp_nnames, pp_bids,
            pp_insts, pp_rooms, pp_val, k, 30,
            os.path.join(out_dir, f"scannetpp_18nv_k{k}.json"),
        )


if __name__ == "__main__":
    main()
