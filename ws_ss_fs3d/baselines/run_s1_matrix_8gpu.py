"""Stage 3B: Dynamic Multi-GPU Job Queue Runner for Full-Backbone Baseline Matrix.

Launches queued jobs across specified GPUs (CUDA_DEVICE_ORDER=PCI_BUS_ID), skipping
busy GPUs (> 1000 MiB) and already-completed outputs for safe resume.
"""

import os
import sys
import json
import time
import argparse
import subprocess
from collections import deque

_BASE = os.environ.get("WS_BASE_DIR", "/data01/jh")
PY = os.environ.get("WS_PYTHON", sys.executable)
TR = os.path.join(_BASE, "code/3D_OCSB_v2/ws_ss_fs3d/baselines/train_full_ptv3_s1.py")
SPLIT_DIR = os.path.join(_BASE, "code/3D_OCSB_v2/ws_ss_fs3d/splits_s1")
CACHE_ROOT = os.path.join(_BASE, "data/ws_ss_cache_s1")
CKPT_ROOT = os.path.join(_BASE, "exp/ws_ss_fs3d_s1")

METHODS = [
    "s_only",
    "fixmatch_3d",
    "freematch_3d",
    "attmpti_3d",
    "gfsvl_3d",
    "scope_adapted",
    "oracle",
]
OFFLINE_METHODS = {"point_conf", "attmpti_3d", "gfsvl_3d", "scope_adapted", "dual_bridge", "spat_bridge"}


def build_jobs(args):
    try:
        active_ps = subprocess.check_output(["ps", "-eo", "args"], text=True)
    except Exception:
        active_ps = ""
    jobs = []
    # Order: split 0 across all 4 configs first (so full Table 1 preview appears quickly!), then sp1, sp2
    for sp_id in args.splits:
        for fold in args.folds:
            for k in args.shots:
                tag = f"f{fold}_k{k}"
                split_json = os.path.join(SPLIT_DIR, f"scannet20_s1_{tag}.json")
                ckpt = os.path.join(CKPT_ROOT, f"ptv3_s1_f{fold}_base", "model", "model_best.pth")
                cache_dir = os.path.join(CACHE_ROOT, f"f{fold}")
                for m in args.methods:
                    out_json = os.path.join(args.out_root, tag, f"sp{sp_id}_{m}.json")
                    log_path = os.path.join(args.out_root, tag, f"sp{sp_id}_{m}.log")
                    if os.path.isfile(out_json) or (out_json in active_ps):
                        continue
                    if m == "oracle":
                        m_steps = args.oracle_steps
                        m_lr_enc, m_lr_dec, m_lr_head = args.oracle_lr_enc, args.oracle_lr_dec, args.oracle_lr_head
                    else:
                        m_steps = args.steps
                        m_lr_enc, m_lr_dec, m_lr_head = args.lr_enc, args.lr_dec, args.lr_head
                    cmd = [
                        PY, TR,
                        "--split-json", split_json,
                        "--ckpt", ckpt,
                        "--cache-dir", cache_dir,
                        "--method", m,
                        "--layer", args.layer,
                        "--split-id", str(sp_id),
                        "--steps", str(m_steps),
                        "--grad-accum", str(args.grad_accum),
                        "--lr-enc", str(m_lr_enc),
                        "--lr-dec", str(m_lr_dec),
                        "--lr-head", str(m_lr_head),
                        "--u-weight", str(args.u_weight),
                        "--u-loss-mode", args.u_loss_mode,
                        "--lovasz-w", str(args.lovasz_w),
                        "--pseudo-lovasz-w", str(args.pseudo_lovasz_w),
                        "--tau", str(args.tau),
                        "--burnin-steps", str(args.burnin_steps),
                        "--rampup-steps", str(args.rampup_steps),
                        "--out-json", out_json,
                    ]
                    p_npz = None
                    if m in OFFLINE_METHODS:
                        p_npz = os.path.join(args.pseudo_root, tag, f"sp{sp_id}", f"{m}.npz")
                        cmd += ["--pseudo-npz", p_npz]
                    jobs.append(dict(name=f"{tag}/sp{sp_id}/{m}", cmd=cmd, log=log_path, out_json=out_json, req_file=p_npz))
    return jobs


def gpu_mem_used_mb(gpu_idx: int) -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu_idx), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return 99999


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 5])
    ap.add_argument("--splits", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--layer", default="dec0", choices=["dec0", "dec2", "dec0_dec2"])
    ap.add_argument("--u-loss-mode", default="pointwise", choices=["pointwise", "balanced"])
    ap.add_argument("--pseudo-root", default=os.path.join(_BASE, "data/ws_ss_pseudo_s1_dec0"))
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr-enc", type=float, default=1e-4)
    ap.add_argument("--lr-dec", type=float, default=3e-4)
    ap.add_argument("--lr-head", type=float, default=3e-3)
    ap.add_argument("--u-weight", type=float, default=0.5)
    ap.add_argument("--lovasz-w", type=float, default=0.5)
    ap.add_argument("--pseudo-lovasz-w", type=float, default=0.0)
    ap.add_argument("--tau", type=float, default=0.85)
    ap.add_argument("--burnin-steps", type=int, default=200)
    ap.add_argument("--rampup-steps", type=int, default=200)
    ap.add_argument("--oracle-steps", type=int, default=2000)
    ap.add_argument("--oracle-lr-enc", type=float, default=3e-4)
    ap.add_argument("--oracle-lr-dec", type=float, default=1e-3)
    ap.add_argument("--oracle-lr-head", type=float, default=5e-3)
    ap.add_argument("--out-root", default=os.path.join(_BASE, "exp/ws_ss_fs3d_s1/baselines_dec0_v1"))
    args = ap.parse_args()

    os.makedirs(args.out_root, exist_ok=True)
    queue = deque(build_jobs(args))
    total = len(queue)
    print(f"[MATRIX] Queued {total} jobs across GPUs {args.gpus} -> {args.out_root}", flush=True)
    if total == 0:
        print("[MATRIX] Nothing to run (all outputs already exist).")
        return

    running = {}  # gpu -> (job, popen, fh, t_start)
    done_ok = 0
    done_fail = []
    t0 = time.time()

    while queue or running:
        # Launch on any free GPU (also skip GPUs still running an orphaned sp0 job until it exits)
        for g in args.gpus:
            if g not in running and queue:
                if gpu_mem_used_mb(g) > 1000:
                    continue
                # Pick first ready job (if offline pseudo-label .npz is still being mined, defer it safely)
                picked = None
                for _ in range(len(queue)):
                    cand = queue.popleft()
                    if os.path.isfile(cand["out_json"]):
                        continue
                    req = cand.get("req_file")
                    if req and not os.path.isfile(req):
                        queue.append(cand)
                        continue
                    picked = cand
                    break
                if picked is None:
                    break
                job = picked
                os.makedirs(os.path.dirname(job["log"]), exist_ok=True)
                env = os.environ.copy()
                env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                env["CUDA_VISIBLE_DEVICES"] = str(g)
                fh = open(job["log"], "w", encoding="utf-8")
                p = subprocess.Popen(job["cmd"], stdout=fh, stderr=subprocess.STDOUT, env=env)
                running[g] = (job, p, fh, time.time())
                print(f"[LAUNCH gpu={g}] {job['name']} (left={len(queue)})", flush=True)
                time.sleep(1.5)

        # Poll active jobs
        time.sleep(5.0)
        for g in list(running.keys()):
            job, p, fh, ts = running[g]
            rc = p.poll()
            if rc is not None:
                fh.close()
                del running[g]
                dt = time.time() - ts
                if rc == 0 and os.path.isfile(job["out_json"]):
                    done_ok += 1
                    miou = json.load(open(job["out_json"]))["result"]["mIoU"]
                    print(f"[DONE gpu={g}] {job['name']} -> mIoU={miou:.2f}% ({dt:.0f}s) | progress={done_ok}/{total} elapsed={(time.time()-t0)/60:.1f}m", flush=True)
                else:
                    done_fail.append((job["name"], rc))
                    print(f"[FAIL gpu={g}] {job['name']} rc={rc} ({dt:.0f}s) see {job['log']}", flush=True)

    print(f"\n[MATRIX_COMPLETE] ok={done_ok}/{total} fail={len(done_fail)} total_time={(time.time()-t0)/60:.1f}m", flush=True)
    if done_fail:
        print("FAILED_JOBS:", done_fail, flush=True)


if __name__ == "__main__":
    main()
