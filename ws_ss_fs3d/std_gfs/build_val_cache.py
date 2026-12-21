"""Offline lossless validation fragment cache builder for ScanNet200 & ScanNet++.

Eliminates repeated CPU GridSample/voxelization across evaluations under high host CPU load.
Lossless compact format:
  - coord / feat : float32 (exact)
  - grid_coord   : int32   (restored to int64 on load; ScanNet coordinates are < 1000)
  - index        : int32   (restored to int64 on load; scene points < 2e9)
  - color omitted when bit-exact equal to feat[:, :3] (restored on load)
  - segment / origin_segment / inverse preserved verbatim
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from ws_ss_fs3d.core.paths import setup_sys_path

setup_sys_path()

from pointcept.datasets.scannet import ScanNet200Dataset_TEST  # noqa: E402
from pointcept.datasets.scannetpp import ScanNetPPDataset_TEST  # noqa: E402
from pointcept.utils.config import ConfigDict  # noqa: E402


def _pack_fragment(fr: dict) -> dict:
    out = {}
    has_feat = "feat" in fr
    feat = fr["feat"] if has_feat else None
    for k, v in fr.items():
        if k == "color" and has_feat and torch.is_tensor(v) and torch.is_tensor(feat):
            if v.shape == feat[:, :3].shape and torch.equal(v, feat[:, :3]):
                continue
        if k in ("grid_coord", "index") and torch.is_tensor(v):
            out[k] = v.to(torch.int32).contiguous()
        elif torch.is_tensor(v):
            out[k] = v.contiguous()
        else:
            out[k] = v
    return out


def unpack_cached_scene(data: dict) -> dict:
    """Restores exact dtypes and omitted color view from a cached validation scene."""
    frags = []
    for fr in data["fragment_list"]:
        d = {}
        for k, v in fr.items():
            if k in ("grid_coord", "index") and torch.is_tensor(v) and v.dtype != torch.int64:
                d[k] = v.long()
            else:
                d[k] = v
        if "color" not in d and "feat" in d:
            d["color"] = d["feat"][:, :3]
        frags.append(d)
    out = dict(fragment_list=frags, segment=data["segment"])
    if "origin_segment" in data:
        out["origin_segment"] = data["origin_segment"]
    if "inverse" in data:
        out["inverse"] = data["inverse"].astype(np.int64) if isinstance(data["inverse"], np.ndarray) else data["inverse"]
    if "name" in data:
        out["name"] = data["name"]
    return out


class CachedValDataset:
    """Drop-in read-only cached replacement for ScanNet200Dataset_TEST / ScanNetPPDataset_TEST."""

    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        meta_path = os.path.join(cache_dir, "meta.json")
        if not os.path.isfile(meta_path):
            raise FileNotFoundError(f"Missing cache metadata: {meta_path}")
        with open(meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.num_scenes = int(self.meta["num_scenes"])

    def __len__(self) -> int:
        return self.num_scenes

    def __getitem__(self, idx: int) -> dict:
        p = os.path.join(self.cache_dir, f"scene_{idx:04d}.pt")
        data = torch.load(p, map_location="cpu", weights_only=False)
        return unpack_cached_scene(data)


def build_cache(dataset_name: str, data_root: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    if dataset_name == "scannet200":
        from ws_ss_fs3d.std_gfs.train_scannet200_std import build_sc200_test_cfg

        cfg = build_sc200_test_cfg()
        ds = ScanNet200Dataset_TEST(
            split="val",
            data_root=data_root,
            transform=cfg["transform"],
            test_mode=True,
            test_cfg=ConfigDict(cfg["test_cfg"]),
        )
    elif dataset_name == "scannetpp":
        from ws_ss_fs3d.std_gfs.train_scannetpp_std import build_official_test_cfg

        cfg = build_official_test_cfg()
        ds = ScanNetPPDataset_TEST(
            split="val",
            data_root=data_root,
            transform=cfg["transform"],
            test_mode=True,
            test_cfg=ConfigDict(cfg["test_cfg"]),
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    t0 = time.time()
    n_tot = len(ds)
    tot_bytes = 0
    tot_frags = 0
    for idx in range(n_tot):
        d = ds[idx]
        packed_frags = [_pack_fragment(fr) for fr in d["fragment_list"]]
        tot_frags += len(packed_frags)
        item = dict(
            fragment_list=packed_frags,
            segment=d["segment"],
            name=d.get("name", f"scene_{idx:04d}"),
        )
        if "origin_segment" in d:
            item["origin_segment"] = d["origin_segment"]
        if "inverse" in d:
            inv = d["inverse"]
            if isinstance(inv, np.ndarray) and inv.dtype == np.int64:
                inv = inv.astype(np.int32)
            item["inverse"] = inv
        dst = os.path.join(out_dir, f"scene_{idx:04d}.pt")
        tmp = dst + ".tmp"
        torch.save(item, tmp)
        os.replace(tmp, dst)
        tot_bytes += os.path.getsize(dst)
        if (idx + 1) % 50 == 0 or (idx + 1) == n_tot:
            print(
                f"[{dataset_name}_CACHE] {idx+1}/{n_tot} scenes | frags={tot_frags} | "
                f"size={tot_bytes/(1024**3):.2f}GB | elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    meta = dict(
        dataset=dataset_name,
        data_root=data_root,
        num_scenes=n_tot,
        total_fragments=tot_frags,
        total_bytes=tot_bytes,
        built_sec=round(time.time() - t0, 1),
    )
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[CACHE_DONE] {out_dir} | {json.dumps(meta)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["scannet200", "scannetpp"])
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    build_cache(args.dataset, args.data_root, args.out_dir)


if __name__ == "__main__":
    main()
