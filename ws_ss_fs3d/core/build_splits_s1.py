"""Generate & freeze Scheme-1 40:60 strict 4-way physical-room disjoint 5-split JSONs.

Protocol (Ren et al. ICLR'18 40/60 + LST/ICI unseen meta-test S/U -> 3D physical-room level):
1. All ScanNet train physical rooms are partitioned BEFORE Stage-1 (seed=42) into:
   - D_base  (40% physical rooms, ~222 rooms / ~480 scans): ONLY for Stage-1 Base-only PTv3.
   - D_adapt (60% physical rooms, ~332 rooms / ~720 scans): 100% UNSEEN in Stage-1!
2. For each fold in {0, 1}, k_shot in {1, 5}, and split in {0..4}:
   - S: K-shot exact (scene_id, instance_id) (>=50 pts) sampled strictly from D_adapt.
   - U: ALL remaining physical rooms in D_adapt excluding physical rooms used by S
        (all Base+Novel labels stripped; stores both 1-scan-per-room nested list for M scaling
         and all-scans list for full U=ALL training).
3. Q = 100% official full-resolution val set (312 ScanNet scans).
4. Hard invariant: prefix(D_base), prefix(S), prefix(U), prefix(Q) are pairwise disjoint!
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
BASE_RATIO = 0.40
PARTITION_SEED = 42


def room_prefix(scene_id: str) -> str:
    return scene_id.split("_")[0]


def partition_scannet_rooms(data_root: str):
    train_dirs = sorted(glob.glob(os.path.join(data_root, "train", "scene*")))
    val_dirs = sorted(glob.glob(os.path.join(data_root, "val", "scene*")))
    val_scenes = [os.path.basename(d) for d in val_dirs]

    room_to_scans = defaultdict(list)
    for d in train_dirs:
        sc = os.path.basename(d)
        room_to_scans[room_prefix(sc)].append(sc)
    for r in room_to_scans:
        room_to_scans[r] = sorted(room_to_scans[r])

    all_rooms = sorted(room_to_scans.keys())
    rng = np.random.default_rng(PARTITION_SEED)
    perm = rng.permutation(len(all_rooms))
    n_base = int(round(len(all_rooms) * BASE_RATIO))
    d_base_rooms = sorted([all_rooms[i] for i in perm[:n_base]])
    d_adapt_rooms = sorted([all_rooms[i] for i in perm[n_base:]])

    assert set(d_base_rooms).isdisjoint(set(d_adapt_rooms))
    val_prefixes = {room_prefix(s) for s in val_scenes}
    assert set(d_base_rooms).isdisjoint(val_prefixes)
    assert set(d_adapt_rooms).isdisjoint(val_prefixes)

    d_base_scenes = sorted([sc for r in d_base_rooms for sc in room_to_scans[r]])
    d_adapt_scenes = sorted([sc for r in d_adapt_rooms for sc in room_to_scans[r]])

    return room_to_scans, d_base_rooms, d_adapt_rooms, d_base_scenes, d_adapt_scenes, val_scenes


def collect_instances_in_scenes(data_root: str, allowed_scenes: list):
    cls_to_insts = defaultdict(list)
    for sc in allowed_scenes:
        d = os.path.join(data_root, "train", sc)
        seg20 = np.load(os.path.join(d, "segment20.npy")).reshape(-1)
        inst = np.load(os.path.join(d, "instance.npy"))
        if inst.ndim == 2:
            inst = inst[:, 0]
        inst = inst.reshape(-1)

        valid = (seg20 >= 0) & (seg20 < 20) & (inst >= 0)
        if valid.any():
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

        # Stuff classes wall(0) / floor(1) may have inst == -1
        for c in (0, 1):
            m = (seg20 == c)
            if m.sum() >= MIN_INST_PTS and not any(x[0] == sc for x in cls_to_insts[c]):
                cls_to_insts[c].append((sc, -1, int(m.sum())))
    return cls_to_insts


def build_fold_json(
    fold: int,
    k_shot: int,
    d_base_rooms: list,
    d_adapt_rooms: list,
    room_to_scans: dict,
    cls_to_insts: dict,
    val_scenes: list,
    out_path: str,
):
    novel_ids = FOLD_NOVEL_IDS[fold]
    base_ids = FOLD_BASE_IDS[fold]
    novel_names = [SCANNET20_NAMES[i] for i in novel_ids]
    d_adapt_set = set(d_adapt_rooms)
    d_base_set = set(d_base_rooms)

    splits = []
    for sp in range(NUM_SPLITS):
        rng = np.random.default_rng(3026 + sp * 100 + fold * 10 + k_shot)
        support = []
        used_support_rooms = set()

        for c_idx, cid in enumerate(novel_ids):
            cands = sorted(cls_to_insts[cid])
            assert len(cands) >= k_shot, f"fold={fold} cls={cid} only {len(cands)} < {k_shot}"
            by_room = defaultdict(list)
            for sc, iid, cnt in cands:
                rp = room_prefix(sc)
                assert rp in d_adapt_set and rp not in d_base_set
                by_room[rp].append((sc, iid, cnt))
            cand_rooms = sorted(by_room.keys())
            if len(cand_rooms) >= k_shot:
                chosen_rooms = rng.choice(cand_rooms, size=k_shot, replace=False)
                chosen = []
                for r in chosen_rooms:
                    opts = by_room[r]
                    chosen.append(opts[int(rng.integers(0, len(opts)))])
            else:
                idxs = rng.choice(len(cands), size=k_shot, replace=False)
                chosen = [cands[int(i)] for i in idxs]

            for sc, iid, cnt in chosen:
                used_support_rooms.add(room_prefix(sc))
                support.append(dict(
                    novel_idx=c_idx + 1,  # 1..10 (0=Bg)
                    orig_class_id=int(cid),
                    class_name=novel_names[c_idx],
                    scene_id=sc,
                    instance_id=int(iid),
                    n_pts=int(cnt),
                ))

        # ALL remaining physical rooms in D_adapt (blind, zero label peeking!)
        rem_rooms = [r for r in d_adapt_rooms if r not in used_support_rooms]
        u_rooms_nested = rng.permutation(rem_rooms).tolist()
        u_scenes_1per_room = [room_to_scans[r][0] for r in u_rooms_nested]
        u_all_scans = [sc for r in u_rooms_nested for sc in room_to_scans[r]]

        splits.append(dict(
            split_id=sp,
            seed=int(3026 + sp * 100 + fold * 10 + k_shot),
            support=support,
            support_scenes=sorted(list({x["scene_id"] for x in support})),
            support_rooms=sorted(list(used_support_rooms)),
            unlabeled_rooms_nested=u_rooms_nested,
            unlabeled_scenes_nested=u_scenes_1per_room,
            unlabeled_all_scans=u_all_scans,
            num_u_rooms=len(u_rooms_nested),
            num_u_scans=len(u_all_scans),
        ))

    payload = dict(
        protocol="scheme1_40_60_4way_disjoint",
        dataset="scannet20",
        fold=fold,
        k_shot=k_shot,
        base_ratio=BASE_RATIO,
        partition_seed=PARTITION_SEED,
        num_splits=NUM_SPLITS,
        novel_ids=novel_ids,
        novel_names=novel_names,
        base_ids=base_ids,
        d_base_rooms=d_base_rooms,
        d_adapt_rooms=d_adapt_rooms,
        query_val_scenes=val_scenes,
        splits=splits,
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(
        f"[SAVED] {os.path.basename(out_path)} | D_base={len(d_base_rooms)} rooms | "
        f"D_adapt={len(d_adapt_rooms)} rooms | S_rooms(sp0)={len(splits[0]['support_rooms'])} | "
        f"U(sp0)={splits[0]['num_u_rooms']} rooms ({splits[0]['num_u_scans']} scans) | Q={len(val_scenes)}"
    )


def main():
    data_root = "/data01/jh/data/scannet200_gfs"
    out_dir = "/data01/jh/code/3D_OCSB_v2/ws_ss_fs3d/splits_s1"
    os.makedirs(out_dir, exist_ok=True)

    room_to_scans, d_base_rooms, d_adapt_rooms, d_base_scenes, d_adapt_scenes, val_scenes = (
        partition_scannet_rooms(data_root)
    )
    print(
        f"Total train physical rooms={len(room_to_scans)} | "
        f"D_base (40%)={len(d_base_rooms)} rooms ({len(d_base_scenes)} scans) | "
        f"D_adapt (60%)={len(d_adapt_rooms)} rooms ({len(d_adapt_scenes)} scans) | "
        f"Q (val)={len(val_scenes)} scans"
    )

    master_path = os.path.join(out_dir, "d_base_rooms_s1.json")
    with open(master_path, "w", encoding="utf-8") as f:
        json.dump(
            dict(
                protocol="scheme1_40_60_4way_disjoint",
                partition_seed=PARTITION_SEED,
                base_ratio=BASE_RATIO,
                d_base_rooms=d_base_rooms,
                d_base_scenes=d_base_scenes,
                d_adapt_rooms=d_adapt_rooms,
                d_adapt_scenes=d_adapt_scenes,
                val_scenes=val_scenes,
            ),
            f,
            indent=2,
        )
    print(f"[SAVED] {master_path}")

    print("Collecting candidate novel instances strictly inside D_adapt (60%)...")
    cls_to_insts = collect_instances_in_scenes(data_root, d_adapt_scenes)
    for c in range(20):
        print(f"  cls {c:2d} ({SCANNET20_NAMES[c]:15s}): {len(cls_to_insts[c]):4d} insts in D_adapt")

    for fold in (0, 1):
        for k in (1, 5):
            build_fold_json(
                fold, k, d_base_rooms, d_adapt_rooms, room_to_scans, cls_to_insts, val_scenes,
                os.path.join(out_dir, f"scannet20_s1_f{fold}_k{k}.json"),
            )


if __name__ == "__main__":
    main()
