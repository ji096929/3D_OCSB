#!/usr/bin/env python3
"""One-command experiment dashboard for WS-SS-FS3D (runs locally via SSH or directly on jh170).

Usage:
  On Windows (queries jh170 over SSH):
    python ws_ss_fs3d/scripts/summarize_exp.py --remote jh170
    python ws_ss_fs3d/scripts/summarize_exp.py --remote jh170 --all   # include _archive_probes
  Directly on jh170:
    python3 ws_ss_fs3d/scripts/summarize_exp.py
"""

import os
import sys
import json
import glob
import argparse
import subprocess


REMOTE_SCRIPT = r'''
import os, json, glob, subprocess

root = os.environ.get("EXP_ROOT", "/6TB/jh/s3dis_local/exp")
inc_all = os.environ.get("INC_ALL", "0") == "1"

print("### 1. GPU & Running Processes")
try:
    gpus = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()
    for g in gpus:
        print(f"  GPU {g}")
except Exception as e:
    print(f"  (nvidia-smi unavailable: {e})")

try:
    ps = subprocess.check_output("ps -u $USER -o pid,etime,args | grep -E 'train_ocsb|train_s3dis|train_full' | grep -v grep || true", shell=True, text=True).strip()
    print("  Active training procs:", 0 if not ps else len(ps.splitlines()))
    for line in ps.splitlines()[:10]:
        print("   ", line[:120])
except Exception:
    pass

print("\n### 2. Completed Experiment Results")
groups = sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d))
if inc_all:
    groups += sorted(d for d in glob.glob(os.path.join(root, "_archive_probes", "*")) if os.path.isdir(d))

for gdir in groups:
    bname = os.path.basename(gdir)
    if bname.startswith("_") and not inc_all:
        continue
    jsons = sorted(glob.glob(os.path.join(gdir, "*.json")))
    if not jsons:
        continue
    rel = os.path.relpath(gdir, root)
    print(f"\n#### `{rel}` ({len(jsons)} runs)")
    print("| Tag | Fold/Shot | Mode | Steps | EMA mIoU | P / R | Student |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for jp in jsons:
        try:
            d = json.load(open(jp))
            r = d.get("result", d.get("ema_result", {}))
            if not isinstance(r, dict) or ("mIoU" not in r and "miou" not in r):
                continue
            a = d.get("args", {})
            s = d.get("student_result", {})
            nm = os.path.basename(jp)[:-5]
            fk = f"F{a.get('fold', '?')} {a.get('shot', '?')}s"
            mode = a.get("vlm_mode", a.get("method", "pure3d"))
            if mode == "none":
                mode = "pure3d"
            st = a.get("steps", "?")
            miou = r.get("mIoU", r.get("miou", 0.0))
            pr, rc = r.get("prec", 0.0), r.get("rec", 0.0)
            sm = s.get("mIoU", s.get("miou", None))
            sm_s = f"{sm:.2f}" if isinstance(sm, (int, float)) else "-"
            print(f"| `{nm}` | {fk} | `{mode}` | {st} | **{miou:.2f}%** | {pr:.1f} / {rc:.1f} | {sm_s} |")
        except Exception as e:
            print(f"| `{os.path.basename(jp)}` | ERR | - | - | - | {e} | - |")
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--remote", default="", help="SSH host alias (e.g. jh170); empty = run locally")
    ap.add_argument("--exp-root", default="/6TB/jh/s3dis_local/exp")
    ap.add_argument("--all", action="store_true", help="Include _archive_probes")
    args = ap.parse_args()

    inc = "1" if args.all else "0"
    if args.remote:
        cmd = [
            "ssh", "-o", "BatchMode=yes", args.remote,
            f"EXP_ROOT={args.exp_root} INC_ALL={inc} python3 -",
        ]
        p = subprocess.run(cmd, input=REMOTE_SCRIPT, text=True)
        sys.exit(p.returncode)
    else:
        os.environ["EXP_ROOT"] = args.exp_root
        os.environ["INC_ALL"] = inc
        exec(compile(REMOTE_SCRIPT, "<summarize_exp>", "exec"), {})


if __name__ == "__main__":
    main()
