#!/usr/bin/env bash
# Wave 4 (8-GPU):
# GPUs 0-3: S3DIS CTB-3D v3 across ALL 4 cells (F0/F1 x 1s/5s, ZERO S3DIS-specific retuning, exact same hyperparameters as ScanNet-20!)
# GPUs 4-7: ScanNet-20 F1 5s Component Attribution Ablations (-VLM_Align, -SoftDistill, -IntraDiff, -Refresh)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_S3="$ROOT/exp/20261207_main_s3dis_ctb3d"
OUT_ABL="$ROOT/exp/20261207_abl_ctb3d_components"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_S3" "$OUT_ABL"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_ABL',
    title='CTB-3D 核心模块逐项剥离消融（ScanNet-20 F1 5-shot）',
    purpose='严格单变量逐项剔除 CTB-3D 的核心组件（去中心化跨模态对齐、软后验蒸馏、场景内流形传播、EMA迭代刷新），定量检验每个模块的真实下游净增益。',
    changes=['-去跨模态特征对齐(vlm_align=0)', '-改硬标签训练(去软蒸馏)', '-去场景内流形传播', '-去EMA中途刷新'],
)
"

PIDS=()
run_s3_ctb () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/s3dis/train_s3dis_all.py" \
    --method ctb3d --fold "$FOLD" --shot "$SHOT" --split-id 0 \
    --s3dis-root "$ROOT/data/s3dis" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/s3dis_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/ptv3_s3dis_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "$ROOT/data/s3dis_cache/f${FOLD}" \
    --prep-pt "$ROOT/exp/s3dis_prep/prep_s3dis_f${FOLD}_dec0_dec2.pt" \
    --vlm-pack "$ROOT/exp/vlm_probe/s3dis_vlm_s0_pack.pt" \
    --joint-head --vlm-align 2.0 --sup-weight 0.5 --base-replay 0.3 --cb-u-sample \
    --steps 1000 --grad-accum 2 --grid-size 0.04 \
    --lr-enc 2e-4 --lr-dec 6e-4 --lr-head 3e-3 \
    --u-weight 1.0 --u-lovasz-w 0.5 --elr-weight 0.0 --orth-head 0.0 \
    --refresh-steps 350 700 --log-every 25 --eval-every 500 \
    --out-json "$OUT_S3/${NAME}.json" \
    > "$OUT_S3/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_abl () {
  local GPU=$1 NAME=$2
  shift 2
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/engine/trainer.py" \
    --fold 1 --shot 5 --split-id 0 --layer dec0_dec2 \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f1_k5.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f1_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f1" \
    --full-cache-dir "$ROOT/data/scannet_full_sp/f1" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f1_dec0_dec2.pt" \
    --vlm-pack "$ROOT/exp/vlm_probe/scannet20_vlm_s0_pack.pt" \
    --vlm-mode ctb3d --joint-head --sup-weight 0.5 --base-replay 0.3 --cb-u-sample \
    --steps 1000 --grad-accum 2 --lr-enc 2e-4 --lr-dec 6e-4 --lr-head 3e-3 \
    --u-weight 1.0 --u-lovasz-w 0.5 --elr-weight 0.0 --orth-head 0.0 \
    --log-every 25 --eval-every 500 \
    --out-json "$OUT_ABL/${NAME}.json" \
    "$@" > "$OUT_ABL/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_s3_ctb 0 0 1 s3dis_f0_1s_s0_ctb3d
run_s3_ctb 1 1 1 s3dis_f1_1s_s0_ctb3d
run_s3_ctb 2 0 5 s3dis_f0_5s_s0_ctb3d
run_s3_ctb 3 1 5 s3dis_f1_5s_s0_ctb3d

run_abl 4 sn20_f1_5s_s0_ctb3d__no_align   --vlm-align 0.0 --refresh-steps 350 700
run_abl 5 sn20_f1_5s_s0_ctb3d__hard_lbl   --vlm-align 2.0 --ctb-hard-labels --u-balanced-ce --refresh-steps 350 700
run_abl 6 sn20_f1_5s_s0_ctb3d__no_diff    --vlm-align 2.0 --ctb-no-diff --refresh-steps 350 700
run_abl 7 sn20_f1_5s_s0_ctb3d__no_refresh --vlm-align 2.0 --refresh-steps

echo "LAUNCHED WAVE4 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_WAVE4_8_DONE fail=$FAIL"
exit $FAIL
