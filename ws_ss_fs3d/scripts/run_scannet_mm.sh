#!/usr/bin/env bash
# Standard single-run launcher on jh170 for Multimodal GFS-VL / MM-3D-OCSB.
# Usage: bash run_scannet_mm.sh <gpu> <fold:0|1> <shot:1|5> <mode:gfsvl|mm_ocsb> <out_dir> [extra_args...]
set -euo pipefail
GPU=$1; FOLD=$2; SHOT=$3; MODE=$4; OUT=$5
shift 5

ROOT=/6TB/jh/s3dis_local
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
export WS_BASE_DIR=$ROOT
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib $ROOT/cudnn9_lib /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT"
TAG="sn_f${FOLD}k${SHOT}_${MODE}"
MODE_ARGS=()
if [ "$MODE" = "gfsvl" ]; then
  MODE_ARGS=(--vlm-mode gfsvl --refresh-steps)
else
  MODE_ARGS=(--vlm-mode mm_ocsb --vlm-alpha-txt 0.6 --elr-weight 1.0 --orth-head 0.2 --refresh-steps 350)
fi

CUDA_VISIBLE_DEVICES=$GPU $PY -u -W ignore "$ROOT/code/3D_OCSB_v2/ws_ss_fs3d/ocsb_v2/train_ocsb_single_stage.py" \
  --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0_dec2 \
  --split-json "$ROOT/code/3D_OCSB_v2/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
  --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
  --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
  --full-cache-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
  --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
  --steps 1000 --grad-accum 2 --u-weight 1.0 --u-balanced-ce --u-lovasz-w 0.5 \
  --sel-weight 0.0 --bg-ratio-init 1.0 --bg-ratio-refresh 1.0 \
  --use-mp --abs-prob-weight --base-replay 0.5 --focal-base-replay \
  --vlm-pack "$ROOT/exp/vlm_probe/scannet20_vlm_s0_pack.pt" \
  "${MODE_ARGS[@]}" \
  "$@" \
  --out-json "$OUT/${TAG}.json"
