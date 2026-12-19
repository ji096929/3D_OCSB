"""Clean single-variable decoupling runner for GFS-VL fullent30_pp on jh170.

Runs exact GFS_VL_Trainer from /6TB/jh/s3dis_local/code/GFS-VL with controlled overrides:
  - --entropy-keep-rho (e.g. 0.3)
  - --prior-preserve-novel (0 or 1)
  - --cross-mode (m5 or sym)
  - --batch-size (default 6 to fit safely on shared 24GB 3090 with ~22GB free)
Emits [FIRST_STEP_OK] after first optimizer step and writes a clean summary JSON.
"""

import argparse
import json
import os
import re
import sys
import time
import types

import torch


def _replace_str_recursive(obj, old_s: str, new_s: str):
    if isinstance(obj, dict):
        for k, v in list(obj.items()):
            obj[k] = _replace_str_recursive(v, old_s, new_s)
        return obj
    if isinstance(obj, list):
        return [_replace_str_recursive(x, old_s, new_s) for x in obj]
    if isinstance(obj, str) and old_s in obj:
        return obj.replace(old_s, new_s)
    return obj


def _parse_final_metrics(log_file: str) -> dict:
    if not os.path.exists(log_file):
        return {}
    txt = open(log_file, encoding="utf-8", errors="ignore").read()
    # Look for final precise evaluator / GFSSemSegTester summary lines
    out = {}
    for pat, key in [
        (r"Base\s*mIoU[:=\s]+([0-9.]+)", "mIoU_B"),
        (r"Novel\s*mIoU[:=\s]+([0-9.]+)", "mIoU_N"),
        (r"mIoU_Base[:=\s]+([0-9.]+)", "mIoU_B"),
        (r"mIoU_Novel[:=\s]+([0-9.]+)", "mIoU_N"),
        (r"Val result:.*?mIoU/mAcc/allAcc\s+([0-9.]+)", "mIoU_A"),
        (r"HM[:=\s]+([0-9.]+)", "HM"),
        (r"Harmonic\s*Mean[:=\s]+([0-9.]+)", "HM"),
    ]:
        ms = re.findall(pat, txt, flags=re.IGNORECASE)
        if ms:
            out[key] = float(ms[-1])
    lines = [ln.strip() for ln in txt.splitlines() if any(k in ln for k in ("HM", "Novel", "Base", "Val result", "Test result", "PriorPreserve", "mIoU"))]
    out["tail_metrics_lines"] = lines[-15:]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gfsvl-root", default="/6TB/jh/s3dis_local/code/GFS-VL")
    ap.add_argument(
        "--config-file",
        default="/6TB/jh/s3dis_local/code/GFS-VL/configs/scannet200/semseg-pt-v3m1-0-gfsregistrain_k1_m5_psai_fullent30_pp.py",
    )
    ap.add_argument("--data-root", default="/tmp/jh_ssd/data/scannet200_gfs")
    ap.add_argument("--backbone-weight", default="/6TB/jh/ws_local/weights/scannet200_ptv3_bk/model_best.pth")
    ap.add_argument("--vlm-weight", default="/6TB/jh/s3dis_local/code/GFS-VL/pretrain_weights/sparseunet32_636.pth")
    ap.add_argument("--save-path", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--entropy-keep-rho", type=float, default=0.3)
    ap.add_argument("--prior-preserve-novel", type=int, choices=[0, 1], required=True)
    ap.add_argument("--cross-mode", default="m5", choices=["m5", "sym"])
    ap.add_argument("--mid-eval-interval", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    os.chdir(args.gfsvl_root)
    if args.gfsvl_root not in sys.path:
        sys.path.insert(0, args.gfsvl_root)

    # Guard against GLIBC_2.32 mismatch in unused pointops/pointops2 imports inside InsSegEvaluator
    for mod_name in ("pointops", "pointops2", "pointops2.pointops"):
        try:
            __import__(mod_name)
        except Exception:
            if mod_name not in sys.modules:
                sys.modules[mod_name] = types.ModuleType(mod_name)
            if mod_name == "pointops2.pointops":
                sys.modules["pointops2"].pointops = sys.modules[mod_name]

    from pointcept.engines.defaults import default_config_parser, default_setup  # noqa: E402
    from pointcept.engines.train import TRAINERS  # noqa: E402

    cfg = default_config_parser(args.config_file, None)
    _replace_str_recursive(cfg, "/data01/jh/data/scannet200_gfs", args.data_root)
    cfg.data_root = args.data_root
    cfg.backbone_weight = args.backbone_weight
    cfg.vlm_3d_weight = args.vlm_weight
    cfg.save_path = args.save_path
    cfg.seed = int(args.seed)
    cfg.batch_size = int(args.batch_size)
    cfg.entropy_keep_rho = float(args.entropy_keep_rho)
    cfg.prior_preserve_novel = bool(args.prior_preserve_novel)
    cfg.mid_eval_interval = int(args.mid_eval_interval)
    if args.cross_mode == "sym":
        cfg.model.base_cross = True
        cfg.model.cross_layers = (1, 2)
        cfg.model.cross_dims = (64, 128)
        cfg.model.cross_zero_head = False
    else:
        cfg.model.base_cross = True
        cfg.model.cross_layers = (2,)
        cfg.model.cross_dims = (128,)
        cfg.model.cross_zero_head = True

    os.makedirs(args.save_path, exist_ok=True)
    cfg = default_setup(cfg)
    print(
        f"[START_GFSVL_DECOUPLE] cross={args.cross_mode} rho={args.entropy_keep_rho} "
        f"pp={bool(args.prior_preserve_novel)} bs={args.batch_size} seed={args.seed}",
        flush=True,
    )
    trainer = TRAINERS.build(dict(type=cfg.train.type, cfg=cfg))

    orig_run_step = trainer.run_step
    state = {"logged": False, "t_step": time.time()}

    def wrapped_run_step(*a, **kw):
        res = orig_run_step(*a, **kw)
        if not state["logged"]:
            state["logged"] = True
            mem_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
            print(
                f"[FIRST_STEP_OK] mem_gb={mem_gb:.2f} step_sec={time.time()-state['t_step']:.1f}",
                flush=True,
            )
        return res

    trainer.run_step = wrapped_run_step
    trainer.train()

    train_log = os.path.join(args.save_path, "train.log")
    parsed = _parse_final_metrics(train_log)
    out = dict(
        args=vars(args),
        elapsed_sec=round(time.time() - t0, 1),
        train_log=train_log,
        parsed=parsed,
    )
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[SAVED] {args.out_json} ({out['elapsed_sec']}s) parsed={parsed}", flush=True)


if __name__ == "__main__":
    main()
