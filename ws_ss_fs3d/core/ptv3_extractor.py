"""Full-resolution PTv3 feature (dec0 64d + upsampled dec2 128d) & superpoint cache extractor.

Stores compact lossless voxel-level features + exact inverse index to 100% full-resolution points:
    voxel_dec0: float16 (M, 64)
    voxel_dec2: float16 (M, 128)
    inverse_idx: int32 (N,)   -> voxel_dec0[inverse_idx] reconstructs exact (N, 64) full-res!
    sp_ids: int32 (N,)        -> superpoint ID per full-res point
    sp_dec0: float16 (S, 64)  -> mean L2-unnormalized dec0 per superpoint
    sp_dec2: float16 (S, 128) -> mean L2-unnormalized dec2 per superpoint
    sp_sizes, sp_normals, sp_centroids, edge_src, edge_dst, edge_contact, edge_normal_cos
"""

import os
import sys
import argparse
import glob
import time
import numpy as np
import torch

_BASE = os.environ.get("WS_BASE_DIR", "/data01/jh")
sys.path.insert(0, os.path.join(_BASE, "code/3D_OCSB_v2"))
sys.path.insert(0, os.path.join(_BASE, "code/GFS-VL"))
sys.path.insert(0, os.path.join(_BASE, "code/GFS-VL/pointcept/models/PLA"))

from pointcept.models import build_model
from pointcept.datasets.transform import GridSample, CenterShift, NormalizeColor
from ws_ss_fs3d.core.superpoints import (
    load_scannet_superpoints,
    build_geometric_superpoints,
    build_spatial_adjacency,
)


def build_ptv3_model(ckpt_path: str, num_classes: int, device: torch.device):
    model_cfg = dict(
        type="DefaultSegmentorV2",
        num_classes=num_classes,
        backbone_out_channels=64,
        backbone=dict(
            type="PT-v3m1",
            in_channels=6,
            order=["z", "z-trans", "hilbert", "hilbert-trans"],
            stride=(2, 2, 2, 2),
            enc_depths=(2, 2, 2, 6, 2),
            enc_channels=(32, 64, 128, 256, 512),
            enc_num_head=(2, 4, 8, 16, 32),
            enc_patch_size=(1024, 1024, 1024, 1024, 1024),
            dec_depths=(2, 2, 2, 2),
            dec_channels=(64, 64, 128, 256),
            dec_num_head=(4, 4, 8, 16),
            dec_patch_size=(1024, 1024, 1024, 1024),
            mlp_ratio=4,
            qkv_bias=True,
            qk_scale=None,
            attn_drop=0.0,
            proj_drop=0.0,
            drop_path=0.0,
            shuffle_orders=False,
            pre_norm=True,
            enable_rpe=False,
            enable_flash=False,
            upcast_attention=False,
            upcast_softmax=False,
            cls_mode=False,
            pdnorm_bn=False,
            pdnorm_ln=False,
            pdnorm_decouple=True,
            pdnorm_adaptive=False,
            pdnorm_affine=True,
            pdnorm_conditions=("ScanNet", "S3DIS", "Structured3D"),
        ),
    )
    model = build_model(model_cfg)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck)
    clean_sd = {}
    for k, v in sd.items():
        nk = k[7:] if k.startswith("module.") else k
        if nk in model.state_dict() and model.state_dict()[nk].shape == v.shape:
            clean_sd[nk] = v
    missing, unexpected = model.load_state_dict(clean_sd, strict=False)
    print(f"[PTv3] Loaded {len(clean_sd)} keys (missing={len(missing)}, unexpected={len(unexpected)}) from {ckpt_path}")
    model.to(device).eval()
    return model


class PTv3FeatureHooks:
    """Captures dec2 (128d) and dec0 (64d) + exact unpooling inverses from PT-v3m1."""

    def __init__(self, backbone):
        self.buf = {}
        self.handles = [
            backbone.dec.dec2.register_forward_hook(self._hook("dec2")),
            backbone.dec.dec1.register_forward_hook(self._hook("dec1")),
            backbone.dec.dec0.register_forward_hook(self._hook("dec0")),
        ]

    def _hook(self, name):
        def fn(module, inp, out):
            # Capture feat AND pooling_inverse before the next stage pops it
            self.buf[name + "_feat"] = out.feat.detach()
            if "pooling_inverse" in out.keys():
                self.buf[name + "_inv"] = out["pooling_inverse"].detach()
        return fn

    def get_dec0_dec2(self):
        dec0 = self.buf["dec0_feat"]  # (M, 64)
        dec2 = self.buf["dec2_feat"]  # (M2, 128)
        dec2_up1 = dec2[self.buf["dec2_inv"]]
        dec2_up0 = dec2_up1[self.buf["dec1_inv"]]  # (M, 128)
        assert dec2_up0.shape[0] == dec0.shape[0], f"{dec2_up0.shape} vs {dec0.shape}"
        self.buf.clear()
        return dec0, dec2_up0

    def close(self):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def extract_scene(model, hooks, scene_dir: str, dataset: str, grid_size: float, device: torch.device):
    coord = np.load(os.path.join(scene_dir, "coord.npy")).astype(np.float32)
    color = np.load(os.path.join(scene_dir, "color.npy")).astype(np.float32)
    normal = np.load(os.path.join(scene_dir, "normal.npy")).astype(np.float32)
    n_full = coord.shape[0]
    scene_id = os.path.basename(scene_dir)

    # Preprocess identically to Pointcept val/test
    cs1 = CenterShift(apply_z=True)
    gs_train = GridSample(
        grid_size=grid_size, hash_type="fnv", mode="train",
        keys=("coord", "color", "normal"),
        return_grid_coord=True, return_inverse=True,
    )
    cs2 = CenterShift(apply_z=False)
    nc = NormalizeColor()

    d = dict(coord=coord.copy(), color=color.copy(), normal=normal.copy())
    d = cs1(d)
    d = gs_train(d)
    inverse_idx = d["inverse"].astype(np.int32)
    d = cs2(d)
    d = nc(d)

    feat = np.concatenate([d["color"], d["normal"]], axis=1).astype(np.float32)
    batch = dict(
        coord=torch.from_numpy(d["coord"]).to(device),
        grid_coord=torch.from_numpy(d["grid_coord"]).to(device),
        feat=torch.from_numpy(feat).to(device),
        offset=torch.tensor([d["coord"].shape[0]], dtype=torch.long, device=device),
    )

    _ = model.backbone(batch)
    dec0_v, dec2_v = hooks.get_dec0_dec2()
    dec0_np = dec0_v.float().cpu().numpy().astype(np.float16)
    dec2_np = dec2_v.float().cpu().numpy().astype(np.float16)

    # Superpoints & 3D spatial adjacency
    if dataset == "scannet20":
        sp_ids = load_scannet_superpoints(scene_id, expected_n=n_full)
    else:
        sp_ids = build_geometric_superpoints(coord, normal, voxel_size=0.08, normal_cos_thresh=0.85)

    adj = build_spatial_adjacency(coord, normal, sp_ids, radius=0.05, sub_voxel=0.03)
    num_sp = adj["num_sp"]

    # Superpoint-pooled mean features (computed cleanly via voxel -> full-res sp counts)
    sp_dec0 = np.zeros((num_sp, dec0_np.shape[1]), dtype=np.float32)
    sp_dec2 = np.zeros((num_sp, dec2_np.shape[1]), dtype=np.float32)
    # Fast accumulation: scatter voxel features weighted by (sp, voxel) count or direct bincount on chunks
    chunk = 500000
    for st in range(0, n_full, chunk):
        ed = min(st + chunk, n_full)
        inv_c = inverse_idx[st:ed]
        sp_c = sp_ids[st:ed]
        np.add.at(sp_dec0, sp_c, dec0_np[inv_c].astype(np.float32))
        np.add.at(sp_dec2, sp_c, dec2_np[inv_c].astype(np.float32))
    denom = np.maximum(adj["sp_sizes"][:, None].astype(np.float32), 1.0)
    sp_dec0 = (sp_dec0 / denom).astype(np.float16)
    sp_dec2 = (sp_dec2 / denom).astype(np.float16)

    return dict(
        voxel_dec0=dec0_np,
        voxel_dec2=dec2_np,
        inverse_idx=inverse_idx,
        sp_ids=sp_ids,
        sp_dec0=sp_dec0,
        sp_dec2=sp_dec2,
        sp_sizes=adj["sp_sizes"],
        sp_normals=adj["sp_normals"].astype(np.float16),
        sp_centroids=adj["sp_centroids"].astype(np.float32),
        edge_src=adj["edge_src"],
        edge_dst=adj["edge_dst"],
        edge_contact=adj["edge_contact"],
        edge_normal_cos=adj["edge_normal_cos"].astype(np.float16),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["scannet20", "scannetpp"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--num-classes", type=int, default=12)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--grid-size", type=float, default=0.02)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    args = ap.parse_args()

    data_root = "/data01/jh/data/scannet200_gfs" if args.dataset == "scannet20" else "/data01/jh/data/ScanNetpp"
    device = torch.device("cuda:0")
    model = build_ptv3_model(args.ckpt, args.num_classes, device)
    hooks = PTv3FeatureHooks(model.backbone)

    scenes = []
    for sp in args.splits:
        pat = "scene*" if args.dataset == "scannet20" else "*"
        for d in sorted(glob.glob(os.path.join(data_root, sp, pat))):
            if os.path.isdir(d):
                scenes.append((sp, d))

    my_scenes = [x for i, x in enumerate(scenes) if i % args.num_shards == args.shard]
    t0 = time.time()
    done = 0
    for idx, (sp, d) in enumerate(my_scenes, 1):
        sc = os.path.basename(d)
        out_p = os.path.join(args.out_dir, sp, f"{sc}.npz")
        if os.path.exists(out_p):
            done += 1
            continue
        os.makedirs(os.path.dirname(out_p), exist_ok=True)
        res = extract_scene(model, hooks, d, args.dataset, args.grid_size, device)
        np.savez(out_p, **res)
        done += 1
        if idx % 20 == 0 or idx == len(my_scenes):
            dt = time.time() - t0
            print(f"[shard {args.shard}/{args.num_shards}] {idx}/{len(my_scenes)} ({sc}) elapsed={dt:.1f}s", flush=True)

    hooks.close()
    print(f"[shard {args.shard}] DONE {done} scenes in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
