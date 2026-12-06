#!/usr/bin/env bash
# Standard single-run launcher on jh170 for Pure-3D 3D-OCSB (Focal 0.50 + ELR 1.0 + Orth 0.2).
# Usage: bash run_scannet_pure3d.sh <gpu> <fold:0|1> <shot:1|5> <split_id:0..4> <out_dir> [extra_args...]
set -euo pipefail
GPU=$1; FOLD=$2; SHOT=$3; SPLIT=$4; OUT=$5
shift 5

ROOT=/6TB/jh/s3dis_local
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
export WS_BASE_DIR=$ROOT
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib $ROOT/cudnn9_lib /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT"
TAG="sn_f${FOLD}k${SHOT}_sp${SPLIT}_pure3d"
CUDA_VISIBLE_DEVICES=$GPU $PY -u -W ignore "$ROOT/code/3D_OCSB_v2/ws_ss_fs3d/ocsb_v2/train_ocsb_single_stage.py" \
  --fold "$FOLD" --shot "$SHOT" --split-id "$SPLIT" --layer dec0_dec2 \
  --split-json "$ROOT/code/3D_OCSB_v2/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
  --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
  --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
  --full-cache-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
  --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
  --steps 1000 --grad-accum 2 --u-weight 0.25 --sel-weight 0.0 \
  --bg-ratio-init 0.0 --bg-ratio-refresh 0.0 --use-mp --abs-prob-weight --decoupled-u-ce \
  --base-replay 0.5 --focal-base-replay --elr-weight 1.0 --orth-head 0.2 --refresh-steps 350 \
  "$@" \
  --out-json "$OUT/${TAG}.json"
