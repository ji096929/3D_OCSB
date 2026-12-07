#!/usr/bin/env bash
# Wave 7 (DualHead++ Unified CTB-3D across BOTH ScanNet-20 & S3DIS — ALL 8 CELLS, ZERO dataset-specific retuning):
#   1) DualHead++: dec3 (256d) zero-init room-context residual into vlm_proj (100% Pure-3D test-time input)
#   2) Centered direction + Class-Axis Semantic Logit KL alignment (L_dir + 0.5 * L_kl_sem, zero extra params)
#   3) Support-to-Transductive cosine annealing (sup_weight: 0.5 -> 0.08) + clean high-precision q_bg + ema_decay=0.98
#   4) Bayesian shot-adaptive text prior + exact 1-shot colliding text rescue
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_SN="$ROOT/exp/20261207_main_sn20_ctb3d_dualpp"
OUT_S3="$ROOT/exp/20261207_main_s3dis_ctb3d_dualpp"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_SN" "$OUT_S3"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_SN',
    title='ScanNet-20 主方法 CTB-3D（DualHead++ 整房上下文残差 + 类轴语义 KL 对齐 + 支持退火）',
    purpose='在 ScanNet-20 两折 1/5-shot 全 4 格上，以 100% 纯 3D 测试输入验证 DualHead++（dec3 零初始化房间上下文残差 + 类轴语义 KL 蒸馏 + 支持退火 0.5->0.08），冲击双设定全面超过严格 GFS-VL 基线 +6 以上。',
    changes=['+dec3(256d)零初始化整房上下文残差', '+类轴语义KL对齐(L_dir+0.5*L_kl)', '+支持-直推余弦退火(0.5->0.08)', '+EMA衰减0.98与高精度q_bg', '100%纯3D测试输入'],
)
write_exp_meta(
    '$OUT_S3',
    title='S3DIS 主方法 CTB-3D（DualHead++ 零跨库调参全 4 格严格对照）',
    purpose='与 ScanNet-20 完全一致的超参在 S3DIS 两折 1/5-shot 全 4 格严格同口径验证 DualHead++ 跨数据集泛化，冲击双设定超越严格 GFS-VL 基线 +6 以上。',
    changes=['100%零跨数据集调参', '+dec3(256d)零初始化整房上下文残差', '+类轴语义KL对齐', '+支持-直推余弦退火(0.5->0.08)'],
)
"

PIDS=()
run_sn () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/engine/trainer.py" \
    --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0_dec2 \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --full-cache-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --vlm-pack "$ROOT/exp/vlm_probe/scannet20_vlm_s0_pack.pt" \
    --vlm-mode ctb3d --joint-head --dual-head --vlm-align 2.0 --sup-weight 0.5 --sup-weight-end 0.08 --base-replay 0.3 --cb-u-sample \
    --steps 1000 --grad-accum 2 --lr-enc 2e-4 --lr-dec 6e-4 --lr-head 3e-3 --ema-decay 0.98 \
    --u-weight 1.0 --u-lovasz-w 0.5 --elr-weight 0.0 --orth-head 0.0 \
    --refresh-steps 400 --log-every 25 --eval-every 500 \
    --out-json "$OUT_SN/${NAME}.json" \
    > "$OUT_SN/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_s3 () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/s3dis/train_s3dis_all.py" \
    --method ctb3d --fold "$FOLD" --shot "$SHOT" --split-id 0 \
    --s3dis-root "$ROOT/data/s3dis" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/s3dis_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/ptv3_s3dis_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "$ROOT/data/s3dis_cache/f${FOLD}" \
    --prep-pt "$ROOT/exp/s3dis_prep/prep_s3dis_f${FOLD}_dec0_dec2.pt" \
    --vlm-pack "$ROOT/exp/vlm_probe/s3dis_vlm_s0_pack.pt" \
    --joint-head --dual-head --vlm-align 2.0 --sup-weight 0.5 --sup-weight-end 0.08 --base-replay 0.3 --cb-u-sample \
    --steps 1000 --grad-accum 2 --grid-size 0.04 --ema-decay 0.98 \
    --lr-enc 2e-4 --lr-dec 6e-4 --lr-head 3e-3 \
    --u-weight 1.0 --u-lovasz-w 0.5 --elr-weight 0.0 --orth-head 0.0 \
    --refresh-steps 400 --log-every 25 --eval-every 500 \
    --out-json "$OUT_S3/${NAME}.json" \
    > "$OUT_S3/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_sn 0 0 1 sn20_f0_1s_s0_ctb3d
run_sn 1 1 1 sn20_f1_1s_s0_ctb3d
run_sn 2 0 5 sn20_f0_5s_s0_ctb3d
run_sn 3 1 5 sn20_f1_5s_s0_ctb3d

run_s3 4 0 1 s3dis_f0_1s_s0_ctb3d
run_s3 5 1 1 s3dis_f1_1s_s0_ctb3d
run_s3 6 0 5 s3dis_f0_5s_s0_ctb3d
run_s3 7 1 5 s3dis_f1_5s_s0_ctb3d

echo "LAUNCHED WAVE7_DUALPP 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_WAVE7_DUALPP_8_DONE fail=$FAIL"
exit $FAIL
