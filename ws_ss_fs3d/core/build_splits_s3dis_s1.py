"""Generate & freeze Scheme-1 40:60 strict 4-way room-disjoint 5-split JSONs for S3DIS (Area_5 val)."""

import os
import sys
import json
from collections import defaultdict
import numpy as np

sys.path.insert(0, "/data01/jh/code/GFS-VL")
sys.path.insert(0, "/data01/jh/code/3D_OCSB_v2")

from ws_ss_fs3d.stage1.s3dis_fold_dataset import (
    S3DIS_NAMES,
    S3DIS_FOLD_NOVEL_IDS,
    S3DIS_FOLD_BASE_IDS,
)

TRAIN_AREAS = ["Area_1", "Area_2", "Area_3", "Area_4", "Area_6"]
VAL_AREA = "Area_5"
NUM_SPLITS = 5
MIN_INST_PTS = 50
BASE_RATIO = 0.40
PARTITION_SEED = 42


def verify_s3dis_label_order(data_root: str):
    """Sanity-check that class 0 is ceiling (high Z) and class 1 is floor (low Z)."""
    p = os.path.join(data_root, "Area_1", "conferenceRoom_1")
    coord = np.load(os.path.join(p, "coord.npy"))
    seg = np.load(os.path.join(p, "segment.npy")).reshape(-1)
    z_ceil = float(coord[seg == 0, 2].mean())
    z_floor = float(coord[seg == 1, 2].mean())
    assert z_ceil > z_floor + 1.5, f"Unexpected Z order: ceiling={z_ceil:.2f}, floor={z_floor:.2f}"
    print(f"[LABEL_ORDER_OK] Area_1/conferenceRoom_1: cls0(ceiling) z={z_ceil:.2f}m > cls1(floor) z={z_floor:.2f}m")


def list_area_rooms(data_root: str, areas: list):
    rooms = []
    for a in areas:
        ad = os.path.join(data_root, a)
        for r in sorted(os.listdir(ad)):
            if os.path.isdir(os.path.join(ad, r)):
                rooms.append(f"{a}/{r}")
    return sorted(rooms)


def collect_instances(data_root: str, rooms: list):
    cls_to_insts = defaultdict(list)
    for rid in rooms:
        d = os.path.join(data_root, rid)
        seg = np.load(os.path.join(d, "segment.npy")).reshape(-1)
        inst = np.load(os.path.join(d, "instance.npy")).reshape(-1)
        valid = (seg >= 0) & (seg < 12) & (inst >= 0)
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
            if maj_c < 12 and maj_cnt >= MIN_INST_PTS:
                cls_to_insts[maj_c].append((rid, int(iid), maj_cnt))
    return cls_to_insts


def build_fold_json(fold: int, k_shot: int, d_base: list, d_adapt: list, cls_to_insts: dict, val_rooms: list, out_path: str):
    novel_ids = S3DIS_FOLD_NOVEL_IDS[fold]
    base_ids = S3DIS_FOLD_BASE_IDS[fold]
    novel_names = [S3DIS_NAMES[i] for i in novel_ids]
    d_adapt_set = set(d_adapt)
    d_base_set = set(d_base)

    splits = []
    for sp in range(NUM_SPLITS):
        rng = np.random.default_rng(4026 + sp * 100 + fold * 10 + k_shot)
        support = []
        used_rooms = set()

        for c_idx, cid in enumerate(novel_ids):
            cands = sorted(cls_to_insts[cid])
            assert len(cands) >= k_shot, f"S3DIS fold={fold} cls={cid} only {len(cands)} < {k_shot}"
            by_room = defaultdict(list)
            for rid, iid, cnt in cands:
                assert rid in d_adapt_set and rid not in d_base_set
                by_room[rid].append((rid, iid, cnt))
            cand_rooms = sorted(by_room.keys())
            if len(cand_rooms) >= k_shot:
                chosen_rooms = rng.choice(cand_rooms, size=k_shot, replace=False)
                chosen = [by_room[r][int(rng.integers(0, len(by_room[r])))] for r in chosen_rooms]
            else:
                idxs = rng.choice(len(cands), size=k_shot, replace=False)
                chosen = [cands[int(i)] for i in idxs]

            for rid, iid, cnt in chosen:
                used_rooms.add(rid)
                support.append(dict(
                    novel_idx=c_idx + 1,
                    orig_class_id=int(cid),
                    class_name=novel_names[c_idx],
                    scene_id=rid,
                    instance_id=int(iid),
                    n_pts=int(cnt),
                ))

        rem_rooms = [r for r in d_adapt if r not in used_rooms]
        u_rooms = rng.permutation(rem_rooms).tolist()
        splits.append(dict(
            split_id=sp,
            seed=int(4026 + sp * 100 + fold * 10 + k_shot),
            support=support,
            support_scenes=sorted(list(used_rooms)),
            support_rooms=sorted(list(used_rooms)),
            unlabeled_rooms_nested=u_rooms,
            unlabeled_scenes_nested=u_rooms,
            unlabeled_all_scans=u_rooms,
            num_u_rooms=len(u_rooms),
            num_u_scans=len(u_rooms),
        ))

    payload = dict(
        protocol="scheme1_40_60_4way_disjoint",
        dataset="s3dis",
        fold=fold,
        k_shot=k_shot,
        base_ratio=BASE_RATIO,
        partition_seed=PARTITION_SEED,
        num_splits=NUM_SPLITS,
        novel_ids=novel_ids,
        novel_names=novel_names,
        base_ids=base_ids,
        d_base_rooms=d_base,
        d_adapt_rooms=d_adapt,
        query_val_scenes=val_rooms,
        splits=splits,
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[SAVED] {os.path.basename(out_path)} | D_base={len(d_base)} | D_adapt={len(d_adapt)} | S(sp0)={len(splits[0]['support_rooms'])} | U(sp0)={splits[0]['num_u_rooms']} | Q={len(val_rooms)}")


def main():
    data_root = "/data01/jh/data/s3dis"
    out_dir = "/data01/jh/code/3D_OCSB_v2/ws_ss_fs3d/splits_s1"
    os.makedirs(out_dir, exist_ok=True)

    verify_s3dis_label_order(data_root)
    train_rooms = list_area_rooms(data_root, TRAIN_AREAS)
    val_rooms = list_area_rooms(data_root, [VAL_AREA])
    rng = np.random.default_rng(PARTITION_SEED)
    perm = rng.permutation(len(train_rooms))
    n_base = int(round(len(train_rooms) * BASE_RATIO))
    d_base = sorted([train_rooms[i] for i in perm[:n_base]])
    d_adapt = sorted([train_rooms[i] for i in perm[n_base:]])

    assert set(d_base).isdisjoint(set(d_adapt))
    assert (set(d_base) | set(d_adapt)).isdisjoint(set(val_rooms))
    print(f"S3DIS train={len(train_rooms)} | D_base(40%)={len(d_base)} | D_adapt(60%)={len(d_adapt)} | Q(Area_5)={len(val_rooms)}")

    master_path = os.path.join(out_dir, "s3dis_d_base_rooms_s1.json")
    with open(master_path, "w", encoding="utf-8") as f:
        json.dump(dict(
            protocol="scheme1_40_60_4way_disjoint",
            dataset="s3dis",
            partition_seed=PARTITION_SEED,
            base_ratio=BASE_RATIO,
            d_base_rooms=d_base,
            d_adapt_rooms=d_adapt,
            val_rooms=val_rooms,
        ), f, indent=2)

    cls_to_insts = collect_instances(data_root, d_adapt)
    for c in range(12):
        print(f"  cls {c:2d} ({S3DIS_NAMES[c]:10s}): {len(cls_to_insts[c]):4d} insts in D_adapt")

    for fold in (0, 1):
        for k in (1, 5):
            build_fold_json(fold, k, d_base, d_adapt, cls_to_insts, val_rooms, os.path.join(out_dir, f"s3dis_s1_f{fold}_k{k}.json"))


if __name__ == "__main__":
    main()
