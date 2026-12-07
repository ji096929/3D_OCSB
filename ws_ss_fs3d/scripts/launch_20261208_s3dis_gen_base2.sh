#!/usr/bin/env bash
# S3DIS Generalized Baselines Wave 2 (8 GPUs): POP-3D (GPU 0-3) + attMPTI-3D (GPU 4-7)
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_PO="$ROOT/exp/20261208_base_s3dis_pop3d_gen"
OUT_AT="$ROOT/exp/20261208_base_s3dis_attmpti_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_PO" "$OUT_AT"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta('$OUT_PO', title='S3DIS 广义 POP-3D 基线（CVPR23 正交原型约束）', purpose='复现 S3DIS 广义 POP-3D 基线。', changes=['POP-3D正交原型约束', '统一(B+N)联合头', '40% D_base交叉熵(0.5)'])
write_exp_meta('$OUT_AT', title='S3DIS 广义 attMPTI-3D 基线（CVPR21 多原型图传播）', purpose='评测 S3DIS 广义 attMPTI-3D 基线。', changes=['attMPTI-3D伪标签(dec0)', '统一(B+N)联合头', '40% D_base交叉熵(0.5)'])
"

PIDS=()
run_pop () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/s3dis/train_s3dis_all.py" \
    --method pop_3d --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0 --joint-head \
    --s3dis-root "$ROOT/data/s3dis" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/s3dis_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/ptv3_s3dis_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "$ROOT/data/s3dis_cache/f${FOLD}" \
    --steps 1000 --grad-accum 2 --grid-size 0.04 \
    --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --base-replay 0.5 --elr-weight 0.0 --orth-head 0.0 \
    --log-every 50 --eval-every 500 --out-json "$OUT_PO/${NAME}.json" \
    > "$OUT_PO/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_att () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/s3dis/train_s3dis_all.py" \
    --method attmpti_3d --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0 --joint-head \
    --s3dis-root "$ROOT/data/s3dis" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/s3dis_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/ptv3_s3dis_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "$ROOT/data/s3dis_cache/f${FOLD}" \
    --pseudo-dir "$ROOT/data/s3dis_pseudo_dec0" \
    --steps 1000 --grad-accum 2 --grid-size 0.04 \
    --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --u-weight 0.5 --base-replay 0.5 --elr-weight 0.0 --orth-head 0.0 \
    --log-every 50 --eval-every 500 --out-json "$OUT_AT/${NAME}.json" \
    > "$OUT_AT/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_pop 0 0 1 s3dis_f0_1s_s0_pop3d_gen
run_pop 1 1 1 s3dis_f1_1s_s0_pop3d_gen
run_pop 2 0 5 s3dis_f0_5s_s0_pop3d_gen
run_pop 3 1 5 s3dis_f1_5s_s0_pop3d_gen

run_att 4 0 1 s3dis_f0_1s_s0_attmpti_gen
run_att 5 1 1 s3dis_f1_1s_s0_attmpti_gen
run_att 6 0 5 s3dis_f0_5s_s0_attmpti_gen
run_att 7 1 5 s3dis_f1_5s_s0_attmpti_gen

echo "LAUNCHED S3DIS_GEN_BASE2 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do wait "$pid" || FAIL=$((FAIL + 1)); done
echo "ALL_S3DIS_GEN_BASE2_8_DONE fail=$FAIL"
exit $FAIL
