"""Step-1 deterministic RegionPLC (sparseunet32_636) feature & all-K CLIP score extractor + official PS+AI exporter.

Zero modifications to external GFS-VL files:
  - Injects a pure-PyTorch GPU drop-in for softgroup_ops voxelization_idx / voxelization (mode=4 exact mean pooling)
    so RegionPLC runs natively on Python 3.11 + RTX 6000D (sm_120) without C++ extension builds.
  - Builds exact official CLIP ViT-B/32 lseg-template text embeddings T_clip (K, 512) over ALL K = N_B + N_N classes
    (NEVER masks out the 12 Base classes) from local ViT-B-32.pt.
  - Runs one deterministic pass per training scene (ScanNet200 1,201 scenes / ScanNet++ 712 chunks) to produce:
      1. Region-level raw 512d features v_r_raw (N_r, 512) aligned 1-to-1 with our M1 pack (v_sp / r_sp / inverse_idx)
      2. Native all-K CLIP cosine scores lg_clip = norm(v_r_raw) @ norm(T_clip).T (N_r, K)
      3. Pure target-point 1-shot support VLM features (official vlm_novel_proto + cropped-SP pools aligned with mpos)
      4. Official reference voxel-level .pt pseudo-labels: VLM_raw_K & GFSVL_PS_AI (SC200: 0.6/0.90; SCPP: 0.6/0.95)
         plus full-resolution point-level baseline metrics (PLmIoU, P_all, P_in, Rec, FP_bg, act%, dead).
"""

import argparse
import gzip
import html
import importlib.machinery
import json
import logging
import os
import re
import runpy
import sys
import time
import types
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ws_ss_fs3d.core.paths import setup_sys_path

setup_sys_path()


def _load_dataset_meta(ds: str, gfs_root: Path):
    """Lightweight dataset constants & regis loader (avoids heavy pointcept.datasets/scipy/open3d imports)."""
    if ds == "sc200":
        c = runpy.run_path(str(gfs_root / "pointcept/datasets/preprocessing/scannet/meta_data/scannet200_constants.py"))
        full_labels = list(c["CLASS_LABELS_200"])
        base_names = list(c["CLASS_LABELS_BASE"])
        novel_names = [x for x in c["CLASS_LABELS_BASE_NOVEL"] if x not in base_names]
        reg_prefix = "sc200_regis"
    else:
        c = runpy.run_path(str(gfs_root / "pointcept/datasets/preprocessing/scannetpp/metadata/semantic_benchmark/top100.py"))
        full_labels = list(c["CLASS_LABELS_100"])
        base_names = list(c["CLASS_LABELS_BASE"])
        novel_names = [x for x in c["CLASS_LABELS_BASE_NOVEL"] if x not in base_names]
        reg_prefix = "scpp_regis"

    b2i = {n: i for i, n in enumerate(base_names)}
    n2i = {n: i for i, n in enumerate(novel_names)}
    base_lut = np.full(len(full_labels), -1, dtype=np.int32)
    novel_lut = np.full(len(full_labels), -1, dtype=np.int32)
    orig2nov = {}
    for i, name in enumerate(full_labels):
        if name in b2i:
            base_lut[i] = b2i[name]
        elif name in n2i:
            novel_lut[i] = n2i[name]
            orig2nov[i] = n2i[name]

    def map_raw(seg_1d: np.ndarray, lut: np.ndarray) -> np.ndarray:
        out = np.full(seg_1d.shape, -1, dtype=np.int32)
        m = (seg_1d >= 0) & (seg_1d < lut.shape[0])
        out[m] = lut[seg_1d[m]]
        return out

    def load_regis(data_root: str, k_shot: int, seed: int) -> dict:
        reg_file = os.path.join(data_root, f"{reg_prefix}_{k_shot}_{seed}.txt")
        cls2scans = defaultdict(list)
        with open(reg_file, "r", encoding="utf-8") as f:
            for line in f.read().splitlines():
                if not line.strip():
                    continue
                cid_s, rel_scan = line.split("\t")
                orig_id = int(cid_s)
                sc_name = os.path.basename(rel_scan.strip())
                cls2scans[orig2nov[orig_id]].append((orig_id, sc_name))
        assert len(cls2scans) == len(novel_names), f"Expected {len(novel_names)} novel classes, got {len(cls2scans)}"
        return cls2scans

    return dict(
        base_names=base_names,
        novel_names=novel_names,
        base_lut=base_lut,
        novel_lut=novel_lut,
        map_raw=map_raw,
        load_regis=load_regis,
        room_fn=lambda name: name.split("_")[0],
    )


def _install_regionplc_shims(gfs_root: Path):
    """Installs pure-PyTorch GPU IndoorVFE voxelization shim and lightweight stubs for unused PLA modules."""
    pla = gfs_root / "pointcept/models/PLA"
    if str(pla) not in sys.path:
        sys.path.insert(0, str(pla))

    # 1. Pure-PyTorch GPU drop-in for softgroup_ops.ops.functions (voxelization_idx + voxelization mode=4 mean)
    sg_fn_mod = types.ModuleType("pcseg.external_libs.softgroup_ops.ops.functions")

    def voxelization_idx(coords: torch.Tensor, batchsize: int, mode: int = 4):
        # coords: (N, 4) int64 [batch_idx, x, y, z]
        assert mode == 4, f"Pure-PyTorch shim expects mode=4 (mean), got {mode}"
        c_gpu = coords.cuda() if not coords.is_cuda else coords
        uniq, inv = torch.unique(c_gpu, dim=0, return_inverse=True)
        # Pack inv + M inside p2v_map tuple-free tensor? IndoorVFE immediately calls .cuda() on all 3 outputs.
        # Return uniq (M,4) long, v2p_map=inv (N,) int32, p2v_map=inv (N,) int32 (plus M encoded via uniq.shape[0]).
        # Store M via a 1-element offset or simply return (uniq, inv.int(), inv.int()) and infer M = inv.max()+1.
        return uniq.long(), inv.int(), inv.int()

    def voxelization(feats: torch.Tensor, p2v_map: torch.Tensor, mode: int = 4):
        assert mode == 4, f"Pure-PyTorch shim expects mode=4 (mean), got {mode}"
        inv = p2v_map.long()
        m = int(inv.max().item()) + 1 if inv.numel() > 0 else 0
        cnt = torch.zeros(m, device=feats.device, dtype=feats.dtype)
        cnt.index_add_(0, inv, torch.ones(feats.shape[0], device=feats.device, dtype=feats.dtype))
        out = torch.zeros((m, feats.shape[1]), device=feats.device, dtype=feats.dtype)
        out.index_add_(0, inv, feats)
        return out / cnt.clamp_min(1.0).unsqueeze(1)

    sg_fn_mod.voxelization_idx = voxelization_idx
    sg_fn_mod.voxelization = voxelization
    sys.modules["pcseg.external_libs.softgroup_ops.ops.functions"] = sg_fn_mod

    # Also register parent namespace packages so relative imports resolve cleanly without compiling softgroup_ops
    sg_ops_stub = types.ModuleType("softgroup_ops")
    sys.modules.setdefault("softgroup_ops", sg_ops_stub)
    pool_stub = types.ModuleType("pcseg.ops.pool_by_idx.pool_by_idx")
    sys.modules.setdefault("pcseg.ops.pool_by_idx.pool_by_idx", pool_stub)
    if "clip" not in sys.modules:
        clip_stub = types.ModuleType("clip")
        clip_stub.clip = types.ModuleType("clip.clip")
        sys.modules["clip"] = clip_stub
        sys.modules["clip.clip"] = clip_stub.clip

    if "pcseg.version" not in sys.modules:
        ver = types.ModuleType("pcseg.version")
        ver.__version__ = "0.2.0+local"
        sys.modules["pcseg.version"] = ver

    if "sklearn" not in sys.modules:
        sk = types.ModuleType("sklearn")
        sk.__path__ = []
        sk.__spec__ = importlib.machinery.ModuleSpec("sklearn", None)
        sk_cl = types.ModuleType("sklearn.cluster")
        sk_cl.__path__ = []
        sk_cl.__spec__ = importlib.machinery.ModuleSpec("sklearn.cluster", None)
        sk_cl.AgglomerativeClustering = lambda *a, **k: (_ for _ in ()).throw(NotImplementedError("unused"))
        sk.cluster = sk_cl
        sys.modules["sklearn"] = sk
        sys.modules["sklearn.cluster"] = sk_cl


def _ascii_clip_tokenize(texts: list, bpe_gz_path: str, context_length: int = 77) -> torch.Tensor:
    """Exact OpenAI CLIP BPE tokenizer for ASCII class prompts (matches clip.tokenize bit-for-bit without regex ext)."""
    # Exact byte_to_unicode table from clip/simple_tokenizer.py
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_enc = dict(zip(bs, [chr(c) for c in cs]))

    with gzip.open(bpe_gz_path, "rt", encoding="utf-8") as f:
        merges_raw = f.read().split("\n")[1 : 49152 - 256 - 2 + 1]
    merges = [tuple(m.split()) for m in merges_raw]
    vocab = list(byte_enc.values()) + [v + "</w>" for v in byte_enc.values()]
    for m in merges:
        vocab.append("".join(m))
    vocab.extend(["<|startoftext|>", "<|endoftext|>"])
    encoder = dict(zip(vocab, range(len(vocab))))
    bpe_ranks = dict(zip(merges, range(len(merges))))
    sot = encoder["<|startoftext|>"]
    eot = encoder["<|endoftext|>"]

    # Equivalent ASCII regex pattern to CLIP's SimpleTokenizer (all ScanNet/SCPP class names are lowercase ASCII)
    pat = re.compile(
        r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[a-zA-Z]+|[0-9]|[^\s a-zA-Z0-9]+""",
        re.IGNORECASE,
    )

    @lru_cache(maxsize=4096)
    def bpe(token: str) -> str:
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
        if not pairs:
            return token + "</w>"
        while True:
            bigram = min(pairs, key=lambda p: bpe_ranks.get(p, float("inf")))
            if bigram not in bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except ValueError:
                    new_word.extend(word[i:])
                    break
                if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
        return " ".join(word)

    result = torch.zeros((len(texts), context_length), dtype=torch.long)
    for i, text in enumerate(texts):
        assert all(ord(ch) < 128 for ch in text), f"Non-ASCII class prompt not supported: {text}"
        clean = re.sub(r"\s+", " ", html.unescape(html.unescape(text))).strip().lower()
        bpe_toks = []
        for tok in re.findall(pat, clean):
            enc_tok = "".join(byte_enc[b] for b in tok.encode("utf-8"))
            bpe_toks.extend(encoder[bt] for bt in bpe(enc_tok).split(" "))
        seq = [sot] + bpe_toks[: context_length - 2] + [eot]
        result[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return result


@torch.no_grad()
def build_clip_lseg_embeddings(class_names: list, vit_pt: str, bpe_gz: str, device: torch.device) -> torch.Tensor:
    """Computes exact normalized CLIP ViT-B/32 lseg-template text embeddings (K, 512) on GPU."""
    is_bg = lambda c: c.lower() in ("wall", "floor", "ceiling", "otherfurniture")
    prompts = [c if is_bg(c) else f"a {c} in a scene" for c in class_names]
    tokens = _ascii_clip_tokenize(prompts, bpe_gz).to(device)

    # Load clip/model.py directly without importing clip/__init__.py (avoids optional regex/ftfy deps)
    import importlib.util

    clip_model_py = str(Path(vit_pt).resolve().parent / "clip" / "model.py")
    spec = importlib.util.spec_from_file_location("clip_model_direct", clip_model_py)
    clip_model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(clip_model)

    scripted = torch.jit.load(vit_pt, map_location="cpu").eval()
    model = clip_model.build_model(scripted.state_dict()).to(device).eval()
    emb = model.encode_text(tokens).float()
    emb = F.normalize(emb, dim=-1)
    del scripted, model
    torch.cuda.empty_cache()
    return emb


def build_regionplc_model(
    gfs_root: Path,
    ckpt_path: Path,
    class_names: list,
    text_embed: torch.Tensor,
    device: torch.device,
):
    """Builds official RegionPLC SparseUNetTextSeg with all-K CLIP text embeddings."""
    _install_regionplc_shims(gfs_root)
    pla = gfs_root / "pointcept/models/PLA"
    vlm_cfg = pla / "tools/cfgs/scannet200_models/zs/spconv_clip_caption_openscene.yaml"

    from pcseg.config import cfg, cfg_from_yaml_file  # noqa: E402
    from pcseg.models import build_vision_network  # noqa: E402

    prev_cwd = os.getcwd()
    os.chdir(gfs_root)
    try:
        cfg_from_yaml_file(str(vlm_cfg), cfg)
    finally:
        os.chdir(prev_cwd)

    cfg.TAG = vlm_cfg.stem
    cfg.ROOT_DIR = str(pla)
    cfg.DATA_CONFIG.DATA_PATH = str(pla)
    cfg.CLASS_NAMES = list(class_names)
    cfg.MODEL.TASK_HEAD.TEXT_EMBED.CHANNEL = int(text_embed.shape[1])
    cfg.MODEL.TASK_HEAD.TEXT_EMBED.NUM_CLASS = int(text_embed.shape[0])
    cfg.MODEL.TASK_HEAD.TEXT_EMBED.NORM = True
    cfg.MODEL.ADAPTER.TEXT_DIM = int(text_embed.shape[1])

    dataset_cfg = cfg.DATA_CONFIG
    dataset_cfg.setdefault("NUM_POINT_FEATURES", 6)

    model = build_vision_network(model_cfg=cfg.MODEL, num_class=class_names, dataset=dataset_cfg)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state = ckpt.get("model_state", ckpt)
    state = {k.replace("module.", ""): v for k, v in state.items()}
    state = {k: v for k, v in state.items() if not k.startswith("task_head.cls_head.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad_miss = [k for k in missing if not k.startswith("task_head.cls_head.")]
    assert len(bad_miss) == 0, f"Unexpected missing keys in RegionPLC load: {bad_miss}"
    model.task_head.set_cls_head_with_text_embed(text_embed.cpu())
    model = model.to(device).eval()
    print(
        f"[REGIONPLC] Loaded {ckpt_path.name} (K={len(class_names)}, missing={len(missing)}, unexpected={len(unexpected)})",
        flush=True,
    )
    return cfg, model


@torch.no_grad()
def regionplc_forward_scene(model, cfg, coord: np.ndarray, color: np.ndarray, device: torch.device):
    """Exact deterministic GFS-VL RegionPLC forward on raw scene points -> (all_feats [N,512], seg_preds [N])."""
    xyz = torch.as_tensor(coord, dtype=torch.float32, device=device)
    col = torch.as_tensor(color, dtype=torch.float32, device=device)
    if float(col.max().item()) <= 1.5:
        rgb = col * 2.0 - 1.0
    else:
        rgb = col / 127.5 - 1.0

    voxel_scale = float(cfg.DATA_CONFIG.DATA_PROCESSOR.voxel_scale)
    xyz_vox = xyz * voxel_scale
    xyz_vox = xyz_vox - xyz_vox.min(dim=0).values
    indexed = torch.cat(
        [torch.zeros((xyz_vox.shape[0], 1), dtype=torch.float32, device=device), xyz_vox], dim=-1
    ).to(torch.int64)

    data = dict(
        points_xyz=xyz,
        rgb=rgb,
        feats=torch.cat([rgb, xyz], dim=1),
        points_xyz_voxel_scale=indexed,
        batch_idxs=indexed[:, 0].to(torch.int32),
        batch_size=1,
        offsets=torch.tensor([0, indexed.shape[0]], dtype=torch.int32),
        spatial_shape=torch.clamp(indexed.max(dim=0).values[1:] + 1, min=cfg.DATA_CONFIG.MIN_SPATIAL_SCALE),
        seg_labels=torch.full((xyz.shape[0],), -1, dtype=torch.int64, device=device),
    )
    out = model(data)
    return out["all_feats"].float(), out["seg_preds"].long()


@torch.no_grad()
def run_ps_ai_single_scene(
    all_feats: torch.Tensor,
    raw_preds: torch.Tensor,
    base_gt_mask: torch.Tensor,
    vlm_novel_proto: torch.Tensor,
    nb: int,
    nn_: int,
    ps_thresh: float,
    ai_thresh: float,
) -> torch.Tensor:
    """Exact official GFS-VL PS + AI on a single scene (matches pointcept/engines/train.py & dump_online_pl_1shot_cmp.py)."""
    dev = all_feats.device
    pred = raw_preds.clone()
    # 1. Pseudo-label Selection (PS)
    for cid in torch.unique(pred).tolist():
        cid = int(cid)
        m = pred == cid
        if cid < nb:
            pred[m] = -1
        else:
            proto = all_feats[m].mean(dim=0)
            sim = float(F.cosine_similarity(proto.unsqueeze(0), vlm_novel_proto[cid - nb].unsqueeze(0), dim=-1).item())
            if sim < ps_thresh:
                pred[m] = -1

    # 2. Adaptive Infilling (AI) on unlabeled points (cur_label == -1)
    unlab = ~base_gt_mask
    bg_pred = pred[unlab]
    bg_feat = all_feats[unlab]
    cur_protos = {}
    for cid in torch.unique(bg_pred).tolist():
        cid = int(cid)
        if cid < 0:
            continue
        cur_protos[cid] = bg_feat[bg_pred == cid].mean(dim=0)

    upd_protos = torch.stack(
        [cur_protos[nb + ni] if (nb + ni) in cur_protos else vlm_novel_proto[ni] for ni in range(nn_)], dim=0
    )
    upd_protos_n = F.normalize(upd_protos, dim=-1)

    mask_neg = (pred == -1) & unlab
    if mask_neg.any():
        f_neg = F.normalize(all_feats[mask_neg], dim=-1)
        max_sim = torch.empty((f_neg.shape[0],), device=dev, dtype=torch.float32)
        max_cls = torch.empty((f_neg.shape[0],), device=dev, dtype=torch.long)
        chunk = 32768
        for s in range(0, f_neg.shape[0], chunk):
            e = min(s + chunk, f_neg.shape[0])
            sims = f_neg[s:e] @ upd_protos_n.T
            mv, mi = sims.max(dim=1)
            max_sim[s:e] = mv
            max_cls[s:e] = mi
        pred[mask_neg] = torch.where(max_sim >= ai_thresh, nb + max_cls, torch.full_like(max_cls, -1))
    return pred


def eval_point_pl_stats(tp, fp_in, fp_bg, gt_nov, unlab_tot_pts, pred_tot_pts) -> dict:
    """Computes exact Step-2 metrics: PLmIoU (excl -1), PLmIoU_all, P_all, P_in, Rec, FP_bg(M), act%, dead."""
    iou_excl = np.where((tp + fp_in + (gt_nov - tp)) > 0, tp / np.maximum(gt_nov + fp_in, 1.0), 0.0) * 100.0
    iou_incl = np.where((tp + fp_in + fp_bg + (gt_nov - tp)) > 0, tp / np.maximum(gt_nov + fp_in + fp_bg, 1.0), 0.0) * 100.0
    rec_c = np.where(gt_nov > 0, tp / np.maximum(gt_nov, 1.0), 0.0) * 100.0
    tp_s, fpi_s, fpb_s = float(tp.sum()), float(fp_in.sum()), float(fp_bg.sum())
    return dict(
        pl_miou=round(float(iou_excl.mean()), 2),
        pl_miou_all=round(float(iou_incl.mean()), 2),
        p_all=round(100.0 * tp_s / max(tp_s + fpi_s + fpb_s, 1.0), 2),
        p_in=round(100.0 * tp_s / max(tp_s + fpi_s, 1.0), 2),
        rec=round(float(rec_c.mean()), 2),
        fp_bg_m=round(fpb_s / 1e6, 2),
        act_pct=round(100.0 * float(pred_tot_pts) / max(float(unlab_tot_pts), 1.0), 2),
        dead=int((tp <= 0).sum()),
    )


def extract_dataset(args, device: torch.device):
    t0 = time.time()
    ds = args.dataset
    gfs_root = Path(args.gfs_root)
    meta = _load_dataset_meta(ds, gfs_root)
    base_names, novel_names = meta["base_names"], meta["novel_names"]
    base_lut, novel_lut = meta["base_lut"], meta["novel_lut"]
    map_raw_fn = meta["map_raw"]
    room_fn = meta["room_fn"]
    if ds == "sc200":
        data_root = args.data_root or "/data/jinhan/data/scannet200_gfs"
        split_root = os.path.join(data_root, "train")
        cache_dir = args.cache_dir or "/data/jinhan/sc200_cache"
        pack_path = args.pack_path or "/data/jinhan/sc200_packs/sc200_semgeom_t65.pt"
        ps_thresh, ai_thresh = 0.6, 0.90
    else:
        data_root = args.data_root or "/data/jinhan/data/ScanNetpp"
        split_root = os.path.join(data_root, "train_grid1mm_chunk6x6_stride3x3")
        cache_dir = args.cache_dir or "/data/jinhan/exp/20261213_gfs_std_scpp/cache"
        pack_path = args.pack_path or "/data/jinhan/exp/20261213_gfs_std_scpp/packs/scpp_semgeom_t65.pt"
        ps_thresh, ai_thresh = 0.6, 0.95
    cls2scans = meta["load_regis"](data_root, k_shot=1, seed=args.regis_seed)

    nb, nn_ = len(base_names), len(novel_names)
    K = nb + nn_
    class_names = base_names + novel_names

    pack = torch.load(pack_path, map_location="cpu", weights_only=False)
    scenes = sorted(pack["scenes"].keys())
    room_to_id = {}
    for sc in scenes:
        rm = room_fn(sc)
        if rm not in room_to_id:
            room_to_id[rm] = len(room_to_id)

    # 1. Build CLIP text embeddings + RegionPLC model
    ckpt_path = Path(args.vlm_ckpt)
    bpe_gz = str(Path(args.vit_pt).resolve().parent / "clip" / "bpe_simple_vocab_16e6.txt.gz")
    T_clip = build_clip_lseg_embeddings(class_names, args.vit_pt, bpe_gz, device)
    cfg, model = build_regionplc_model(gfs_root, ckpt_path, class_names, T_clip, device)
    T_clip_norm = F.normalize(model.task_head.cls_head.weight.detach().float(), dim=-1)  # (K, 512)

    # 2. Pass A: 1-shot support scans ONLY -> official vlm_novel_proto (N_N, 512) + pure cropped-SP VLM pools
    scan_to_targets = {}
    for ni in range(nn_):
        for oid, scn in cls2scans[ni]:
            scan_to_targets.setdefault(scn, []).append((ni, int(oid)))
    unique_sup_scans = sorted(scan_to_targets.keys())

    proto_sum = torch.zeros((nn_, 512), device=device, dtype=torch.float32)
    proto_cnt = torch.zeros((nn_,), device=device, dtype=torch.float32)
    sup_crop_pools = [[] for _ in range(nn_)]
    sup_crop_rooms = [[] for _ in range(nn_)]
    sup_inst_pools = [[] for _ in range(nn_)]
    min_sp_pos = 5

    t_sup = time.time()
    for scn in unique_sup_scans:
        d = os.path.join(split_root, scn)
        coord = np.load(os.path.join(d, "coord.npy")).astype(np.float32)
        color = np.load(os.path.join(d, "color.npy")).astype(np.float32)
        raw_seg = (
            np.load(os.path.join(d, "segment.npy"))[:, 0].astype(np.int32)
            if ds == "scpp"
            else np.load(os.path.join(d, "segment200.npy")).reshape(-1).astype(np.int32)
        )
        all_feats, _ = regionplc_forward_scene(model, cfg, coord, color, device)

        sc_p = pack["scenes"][scn]
        inv = np.load(os.path.join(cache_dir, f"{scn}.npz"))["inverse_idx"].astype(np.int32)
        sp_full = torch.from_numpy(sc_p["v_sp"][inv]).long().to(device)
        n_sp = int(sc_p["sp_sizes"].shape[0])
        rm_id = room_to_id.get(room_fn(scn), -1)

        for ni, oid in scan_to_targets[scn]:
            m_pos = torch.from_numpy(raw_seg == oid).to(device)
            n_pos = int(m_pos.sum().item())
            if n_pos == 0:
                continue
            f_pos = all_feats[m_pos]
            proto_sum[ni] += f_pos.sum(dim=0)
            proto_cnt[ni] += float(n_pos)
            mu_inst = f_pos.mean(dim=0, keepdim=True).cpu()
            sup_inst_pools[ni].append(mu_inst)

            # Pure target-only cropped SPs aligned to cached v_sp
            sp_pos_cnt = torch.zeros((n_sp,), device=device, dtype=torch.float32)
            sp_pos_cnt.index_add_(0, sp_full[m_pos], torch.ones((n_pos,), device=device, dtype=torch.float32))
            keep_sp = torch.nonzero(sp_pos_cnt >= float(min_sp_pos), as_tuple=False).squeeze(-1)
            if keep_sp.numel() > 0:
                sp_f_sum = torch.zeros((n_sp, 512), device=device, dtype=torch.float32)
                sp_f_sum.index_add_(0, sp_full[m_pos], f_pos)
                sp_f = (sp_f_sum[keep_sp] / sp_pos_cnt[keep_sp].unsqueeze(1).clamp_min(1.0)).cpu()
                sup_crop_pools[ni].append(sp_f)
                sup_crop_rooms[ni].append(np.full((int(keep_sp.numel()),), rm_id, dtype=np.int64))
            else:
                sup_crop_pools[ni].append(mu_inst)
                sup_crop_rooms[ni].append(np.full((1,), rm_id, dtype=np.int64))

    assert (proto_cnt > 0).all(), f"Empty novel support class! zero={torch.nonzero(proto_cnt == 0).squeeze().tolist()}"
    vlm_novel_proto = proto_sum / proto_cnt.unsqueeze(1)  # (N_N, 512) raw mean, exact official GFS-VL
    sup_crop_pools_out = [torch.cat(v, dim=0) for v in sup_crop_pools]
    sup_crop_rooms_out = [np.concatenate(v, axis=0).astype(np.int64) for v in sup_crop_rooms]
    sup_inst_pools_out = [torch.cat(v, dim=0) for v in sup_inst_pools]
    print(
        f"[SUP_VLM {ds.upper()} 1s r{args.regis_seed}] {len(unique_sup_scans)} scans in {time.time()-t_sup:.1f}s "
        f"(tot_crop_sp={sum(p.shape[0] for p in sup_crop_pools_out)})",
        flush=True,
    )

    # Build exact support-scan target mask per scene so we know which points are support vs unlabeled
    sup_scene_oids = {}
    for ni in range(nn_):
        for oid, scn in cls2scans[ni]:
            sup_scene_oids.setdefault(scn, set()).add(int(oid))

    # 3. Pass B: All training scenes -> M1-region v_r_raw + lg_clip + voxel-level VLM_raw_K & GFSVL_PS_AI .pt
    v_r_list = []
    lg_clip_list = []
    raw_k_pt = {}
    ps_ai_pt = {}

    # Full-res point-level official benchmark accumulators (evaluated on Y_b == -1, excluding support points)
    st_raw = dict(tp=np.zeros(nn_), fp_in=np.zeros(nn_), fp_bg=np.zeros(nn_), gt=np.zeros(nn_), unlab=0, pred=0)
    st_psai = dict(tp=np.zeros(nn_), fp_in=np.zeros(nn_), fp_bg=np.zeros(nn_), gt=np.zeros(nn_), unlab=0, pred=0)

    def _accum(acc, pred_np, b_gt, n_gt, eval_mask):
        acc["unlab"] += int(eval_mask.sum())
        # GT novel counts on eval_mask
        m_gtn = eval_mask & (n_gt >= 0)
        if m_gtn.any():
            acc["gt"] += np.bincount(n_gt[m_gtn], minlength=nn_)
        m_act = eval_mask & (pred_np >= nb) & (pred_np < K)
        if not m_act.any():
            return
        acc["pred"] += int(m_act.sum())
        pc = pred_np[m_act] - nb
        bg = b_gt[m_act]
        ng = n_gt[m_act]
        is_tp = ng == pc
        is_reg = (bg >= 0) | (ng >= 0)
        is_fpin = (~is_tp) & is_reg
        is_fpbg = ~is_reg
        if is_tp.any():
            acc["tp"] += np.bincount(pc[is_tp], minlength=nn_)
        if is_fpin.any():
            acc["fp_in"] += np.bincount(pc[is_fpin], minlength=nn_)
        if is_fpbg.any():
            acc["fp_bg"] += np.bincount(pc[is_fpbg], minlength=nn_)

    t_all = time.time()
    for idx, sc in enumerate(scenes, 1):
        d = os.path.join(split_root, sc)
        coord = np.load(os.path.join(d, "coord.npy")).astype(np.float32)
        color = np.load(os.path.join(d, "color.npy")).astype(np.float32)
        if ds == "scpp":
            raw_seg = np.load(os.path.join(d, "segment.npy"))[:, 0].astype(np.int32)
        else:
            raw_seg = np.load(os.path.join(d, "segment200.npy")).reshape(-1).astype(np.int32)
        b_gt = map_raw_fn(raw_seg, base_lut)
        n_gt = map_raw_fn(raw_seg, novel_lut)

        all_feats, raw_preds = regionplc_forward_scene(model, cfg, coord, color, device)
        base_gt_mask_t = torch.from_numpy(b_gt >= 0).to(device)
        psai_preds = run_ps_ai_single_scene(
            all_feats, raw_preds, base_gt_mask_t, vlm_novel_proto, nb, nn_, ps_thresh, ai_thresh
        )

        # Evaluate full-res point-level official benchmarks on unlabeled non-support points
        sup_pt_m = np.zeros(raw_seg.shape[0], dtype=bool)
        if sc in sup_scene_oids:
            for oid in sup_scene_oids[sc]:
                sup_pt_m |= (raw_seg == oid)
        eval_mask = (b_gt < 0) & (~sup_pt_m)

        raw_np = raw_preds.cpu().numpy().astype(np.int32)
        psai_np = psai_preds.cpu().numpy().astype(np.int32)
        _accum(st_raw, raw_np, b_gt, n_gt, eval_mask)
        _accum(st_psai, psai_np, b_gt, n_gt, eval_mask)

        # Map exact raw points -> pack's 2cm voxels & M1 regions
        sc_p = pack["scenes"][sc]
        inv = np.load(os.path.join(cache_dir, f"{sc}.npz"))["inverse_idx"].astype(np.int32)
        v_sp = sc_p["v_sp"]
        r_sp = sc_p["r_sp"]
        n_vox = int(v_sp.shape[0])
        n_r = int(sc_p["z_r"].shape[0])

        # Region-level mean 512d feature & native all-K CLIP cosine similarity
        rg_pt = torch.from_numpy(r_sp[v_sp][inv]).long().to(device)
        rg_cnt = torch.zeros((n_r,), device=device, dtype=torch.float32)
        rg_cnt.index_add_(0, rg_pt, torch.ones((rg_pt.shape[0],), device=device, dtype=torch.float32))
        rg_sum = torch.zeros((n_r, 512), device=device, dtype=torch.float32)
        rg_sum.index_add_(0, rg_pt, all_feats)
        v_r = rg_sum / rg_cnt.clamp_min(1.0).unsqueeze(1)
        lg_r = F.normalize(v_r, dim=-1) @ T_clip_norm.T  # (N_r, K)

        v_r_list.append(v_r.cpu().half())
        lg_clip_list.append(lg_r.cpu().half())

        # Voxel-level compact .pt export for VLM_raw_K and GFSVL_PS_AI (unweighted w=1.0 on novel preds)
        # Take exact first-point representative per 2cm voxel (all points in same 2cm voxel share RegionPLC voxel feat!)
        first_pt = np.empty(n_vox, dtype=np.int32)
        first_pt[inv] = np.arange(inv.shape[0], dtype=np.int32)
        raw_v = raw_np[first_pt]
        psai_v = psai_np[first_pt]
        unlab_v = eval_mask[first_pt]

        vp_raw = np.where(unlab_v & (raw_v >= nb) & (raw_v < K), raw_v, -1).astype(np.int8)
        vw_raw = np.where(vp_raw >= nb, 1.0, 0.0).astype(np.float16)
        raw_k_pt[sc] = (vp_raw, vw_raw)

        vp_psai = np.where(unlab_v & (psai_v >= nb) & (psai_v < K), psai_v, -1).astype(np.int8)
        vw_psai = np.where(vp_psai >= nb, 1.0, 0.0).astype(np.float16)
        ps_ai_pt[sc] = (vp_psai, vw_psai)

        if idx % 200 == 0 or idx == len(scenes):
            dt = time.time() - t_all
            print(f"  [EXTRACT_VLM {ds.upper()} {idx:4d}/{len(scenes)}] ({dt:.1f}s, {dt/idx:.3f}s/sc)", flush=True)

    v_r_raw = torch.cat(v_r_list, dim=0)     # (N_r_tot, 512) float16
    lg_clip = torch.cat(lg_clip_list, dim=0) # (N_r_tot, K) float16

    # Diagnostics on lg_clip distribution (verify scale vs whitened visual cosine)
    lg_f = lg_clip.float()
    top2 = torch.topk(lg_f, k=2, dim=1).values
    lg_stats = dict(
        min=round(float(lg_f.min().item()), 4),
        max=round(float(lg_f.max().item()), 4),
        mean=round(float(lg_f.mean().item()), 4),
        std=round(float(lg_f.std().item()), 4),
        top1_mean=round(float(top2[:, 0].mean().item()), 4),
        margin_top1_top2_mean=round(float((top2[:, 0] - top2[:, 1]).mean().item()), 4),
    )
    m_raw = eval_point_pl_stats(st_raw["tp"], st_raw["fp_in"], st_raw["fp_bg"], st_raw["gt"], st_raw["unlab"], st_raw["pred"])
    m_psai = eval_point_pl_stats(st_psai["tp"], st_psai["fp_in"], st_psai["fp_bg"], st_psai["gt"], st_psai["unlab"], st_psai["pred"])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_path = out_dir / f"regionplc_{ds}_1s_r{args.regis_seed}.pt"
    raw_pt_path = out_dir / f"vlm_raw_k_{ds}_1s_r{args.regis_seed}.pt"
    psai_pt_path = out_dir / f"gfsvl_ps_ai_{ds}_1s_r{args.regis_seed}.pt"
    summary_path = out_dir / f"extract_summary_{ds}_1s_r{args.regis_seed}.json"

    torch.save(
        dict(
            dataset=ds,
            regis_seed=args.regis_seed,
            scenes=scenes,
            class_names=class_names,
            num_base=nb,
            num_novel=nn_,
            T_clip=T_clip_norm.cpu(),
            v_r_raw=v_r_raw,
            lg_clip=lg_clip,
            vlm_novel_proto=vlm_novel_proto.cpu(),
            sup_crop_pools=sup_crop_pools_out,
            sup_crop_rooms=sup_crop_rooms_out,
            sup_inst_pools=sup_inst_pools_out,
            lg_stats=lg_stats,
            point_bench=dict(VLM_raw_K=m_raw, GFSVL_PS_AI=m_psai),
        ),
        feat_path,
    )
    torch.save(raw_k_pt, raw_pt_path)
    torch.save(ps_ai_pt, psai_pt_path)

    summary = dict(
        dataset=ds,
        regis_seed=args.regis_seed,
        ps_thresh=ps_thresh,
        ai_thresh=ai_thresh,
        total_sec=round(time.time() - t0, 1),
        feat_mb=round(os.path.getsize(feat_path) / 1048576.0, 1),
        lg_stats=lg_stats,
        point_bench=dict(VLM_raw_K=m_raw, GFSVL_PS_AI=m_psai),
    )
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[DONE {ds.upper()}] saved {feat_path} ({summary['feat_mb']} MB) in {summary['total_sec']}s", flush=True)
    print(f"  lg_clip stats : {lg_stats}", flush=True)
    print(f"  VLM_raw_K     : {m_raw}", flush=True)
    print(f"  GFSVL_PS_AI   : {m_psai}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["sc200", "scpp"])
    ap.add_argument("--regis-seed", type=int, default=10)
    ap.add_argument("--gfs-root", default="/data/jinhan/code/GFS-VL")
    ap.add_argument("--vlm-ckpt", default="/data/jinhan/code/GFS-VL/pretrain_weights/sparseunet32_636.pth")
    ap.add_argument("--vit-pt", default="/data/jinhan/vlm_cache/ViT-B-32.pt")
    ap.add_argument("--data-root", default="")
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--pack-path", default="")
    ap.add_argument("--out-dir", default="/data/jinhan/vlm_cache")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    extract_dataset(args, device)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
