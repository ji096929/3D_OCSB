#!/usr/bin/env bash
# 20261207_main_s3dis_ctb3d: Full 8-GPU S3DIS Multimodal Main Matrix (Strict-Parity GFS-VL vs CTB-3D, ALL 4 cells!)
# GPUs 0-3: Strict-parity GFS-VL (F0/F1 x 1s/5s, identical PTv3 backbone, 1,000 steps, lr=2e-4/6e-4/3e-3)
# GPUs 4-7: Frozen CTB-3D (EXACT same hyperparameters as ScanNet-20 — ZERO S3DIS-specific retuning!)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT="$ROOT/exp/20261207_main_s3dis_ctb3d"
VLM="$ROOT/exp/vlm_probe/s3dis_vlm_s0_pack.pt"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT',
    title='S3DIS 跨数据集主表严格对照：GFS-VL vs CTB-3D（全 4 格零调参迁移）',
    purpose='在 S3DIS 两折 1-shot/5-shot 全 4 格上，使用与 ScanNet-20 完全冻结一致的 CTB-3D 超参和同一 PTv3 骨干与训练预算（1,000步、lr=2e-4/6e-4/3e-3），严格对决同口径 GFS-VL 基线（测试期 100% 纯 3D PTv3）。',
    changes=['跨数据集零调参迁移', '严格同骨干/同步数/同学习率', '全4格(F0/F1 x 1s/5s)并排对决'],
)
"

PIDS=()
run_one () {
  local GPU=$1 FOLD=$2 SHOT=$3 METHOD=$4 NAME=$5
  shift 5
  CUDA_VISIBLE_DEVICES=$GPU $PY -u "$REPO/ws_ss_fs3d/s3dis/train_s3dis_all.py" \
    --method "$METHOD" --fold "$FOLD" --shot "$SHOT" --split-id 0 \
    --s3dis-root "$ROOT/data/s3dis" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/s3dis_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/ptv3_s3dis_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "$ROOT/data/s3dis_cache/f${FOLD}" \
    --prep-pt "$ROOT/exp/s3dis_prep/prep_s3dis_f${FOLD}_dec0_dec2.pt" \
    --vlm-pack "$VLM" \
    --steps 1000 --grad-accum 2 --grid-size 0.04 \
    --lr-enc 2e-4 --lr-dec 6e-4 --lr-head 3e-3 \
    --u-weight 1.0 --u-lovasz-w 0.5 --elr-weight 0.0 --orth-head 0.0 \
    --log-every 25 --eval-every 500 \
    --out-json "$OUT/${NAME}.json" \
    "$@" > "$OUT/${NAME}.log" 2>&1 &
  PIDS+=($!)
}

# GPUs 0-3: Strict-parity GFS-VL across all 4 S3DIS cells
run_one 0 0 1 gfsvl s3dis_f0_1s_s0_gfsvl --u-balanced-ce --bg-ratio 1.0 --base-replay 0.5 --focal-base-replay --refresh-steps
run_one 1 1 1 gfsvl s3dis_f1_1s_s0_gfsvl --u-balanced-ce --bg-ratio 1.0 --base-replay 0.5 --focal-base-replay --refresh-steps
run_one 2 0 5 gfsvl s3dis_f0_5s_s0_gfsvl --u-balanced-ce --bg-ratio 1.0 --base-replay 0.5 --focal-base-replay --refresh-steps
run_one 3 1 5 gfsvl s3dis_f1_5s_s0_gfsvl --u-balanced-ce --bg-ratio 1.0 --base-replay 0.5 --focal-base-replay --refresh-steps

# GPUs 4-7: Frozen CTB-3D across all 4 S3DIS cells (ZERO S3DIS-specific retuning!)
run_one 4 0 1 ctb3d s3dis_f0_1s_s0_ctb3d --joint-head --vlm-align 2.0 --sup-weight 0.5 --base-replay 0.3 --cb-u-sample --refresh-steps 400
run_one 5 1 1 ctb3d s3dis_f1_1s_s0_ctb3d --joint-head --vlm-align 2.0 --sup-weight 0.5 --base-replay 0.3 --cb-u-sample --refresh-steps 400
run_one 6 0 5 ctb3d s3dis_f0_5s_s0_ctb3d --joint-head --vlm-align 2.0 --sup-weight 0.5 --base-replay 0.3 --cb-u-sample --refresh-steps 400
run_one 7 1 5 ctb3d s3dis_f1_5s_s0_ctb3d --joint-head --vlm-align 2.0 --sup-weight 0.5 --base-replay 0.3 --cb-u-sample --refresh-steps 400

echo "LAUNCHED 8 S3DIS MAIN CTB-3D PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_S3DIS_MAIN_8_DONE fail=$FAIL"
exit $FAIL
