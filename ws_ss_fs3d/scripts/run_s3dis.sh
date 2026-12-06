#!/usr/bin/env bash
# Standard single-run launcher on jh170 for S3DIS (6-way 1/5-shot).
# Usage: bash run_s3dis.sh <gpu> <fold:0|1> <shot:1|5> <split_id:0..4> <method> <out_dir> [extra_args...]
# Methods: s_only | fixmatch_3d | freematch_3d | attmpti_3d | gfsvl_3d | scope_adapted | oracle | ocsb_v3
set -euo pipefail
GPU=$1; FOLD=$2; SHOT=$3; SPLIT=$4; METHOD=$5; OUT=$6
shift 6

ROOT=/6TB/jh/s3dis_local
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
export WS_BASE_DIR=$ROOT
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib $ROOT/cudnn9_lib /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT"
TAG="s3dis_f${FOLD}k${SHOT}_sp${SPLIT}_${METHOD}"
CUDA_VISIBLE_DEVICES=$GPU $PY -u -W ignore "$ROOT/code/3D_OCSB_v2/ws_ss_fs3d/s3dis/train_s3dis_all.py" \
  --fold "$FOLD" --shot "$SHOT" --split-id "$SPLIT" --method "$METHOD" \
  --s3dis-root "$ROOT/data/s3dis" \
  --cache-dir "$ROOT/data/s3dis_cache/f${FOLD}" \
  --pseudo-dir "$ROOT/data/s3dis_pseudo_dec0" \
  --prep-pt "$ROOT/exp/s3dis_prep/prep_s3dis_f${FOLD}_dec0_dec2.pt" \
  --split-json "$ROOT/code/3D_OCSB_v2/ws_ss_fs3d/splits_s1/s3dis_s1_f${FOLD}_k${SHOT}.json" \
  --ckpt "$ROOT/exp/ptv3_s3dis_s1_f${FOLD}_base/model/model_best.pth" \
  --steps 1000 --grad-accum 2 \
  "$@" \
  --out-json "$OUT/${TAG}.json"
