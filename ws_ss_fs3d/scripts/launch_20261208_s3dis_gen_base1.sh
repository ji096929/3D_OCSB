#!/usr/bin/env bash
# S3DIS Generalized Baselines Wave 1 (8 GPUs): S-only (GPU 0-3) + PIFS (GPU 4-7)
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_SO="$ROOT/exp/20261208_base_s3dis_sonly_gen"
OUT_PI="$ROOT/exp/20261208_base_s3dis_pifs_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_SO" "$OUT_PI"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta('$OUT_SO', title='S3DIS 广义 S-only 下界', purpose='测量 S3DIS 不使用 U、仅支持集与 D_base 监督的广义下界。', changes=['仅支持集S', '统一(B+N)联合头', '40% D_base交叉熵(0.5)'])
write_exp_meta('$OUT_PI', title='S3DIS 广义 PIFS 基线（CVPR21 原型蒸馏）', purpose='复现 S3DIS 广义 PIFS 基线。', changes=['PIFS基类原型知识蒸馏(KL)', '统一(B+N)联合头', '40% D_base交叉熵(0.5)'])
"

PIDS=()
run_s () {
  local GPU=$1 FOLD=$2 SHOT=$3 METHOD=$4 OUTD=$5 NAME=$6
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/s3dis/train_s3dis_all.py" \
    --method "$METHOD" --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0 --joint-head \
    --s3dis-root "$ROOT/data/s3dis" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/s3dis_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/ptv3_s3dis_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "$ROOT/data/s3dis_cache/f${FOLD}" \
    --steps 1000 --grad-accum 2 --grid-size 0.04 \
    --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --base-replay 0.5 --elr-weight 0.0 --orth-head 0.0 \
    --log-every 50 --eval-every 500 --out-json "$OUTD/${NAME}.json" \
    > "$OUTD/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_s 0 0 1 s_only "$OUT_SO" s3dis_f0_1s_s0_sonly_gen
run_s 1 1 1 s_only "$OUT_SO" s3dis_f1_1s_s0_sonly_gen
run_s 2 0 5 s_only "$OUT_SO" s3dis_f0_5s_s0_sonly_gen
run_s 3 1 5 s_only "$OUT_SO" s3dis_f1_5s_s0_sonly_gen

run_s 4 0 1 pifs "$OUT_PI" s3dis_f0_1s_s0_pifs_gen
run_s 5 1 1 pifs "$OUT_PI" s3dis_f1_1s_s0_pifs_gen
run_s 6 0 5 pifs "$OUT_PI" s3dis_f0_5s_s0_pifs_gen
run_s 7 1 5 pifs "$OUT_PI" s3dis_f1_5s_s0_pifs_gen

echo "LAUNCHED S3DIS_GEN_BASE1 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do wait "$pid" || FAIL=$((FAIL + 1)); done
echo "ALL_S3DIS_GEN_BASE1_8_DONE fail=$FAIL"
exit $FAIL
