#!/usr/bin/env bash
# Wave 9 (Unified 3-Pillar CTB-3D across BOTH ScanNet-20 & S3DIS — ALL 8 CELLS, ZERO dataset-specific retuning):
#   Pillar 1: Counterfactual Transductive Bridging (CTB, alpha_txt=0.70, targeted 1-shot guard)
#   Pillar 2: Multi-Scale Dual-Space Mirror Head (DualHead++ with dec3 room-context residual + centered L_align)
#   Pillar 3: Progressive Multimodal-to-3D Voxel EMA Self-Distillation (ema_distill: 0->0.5 after step 250)
#             + Support-to-Transductive Annealing (0.35 -> 0.15)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_SN="$ROOT/exp/20261207_main_sn20_ctb3d_unified"
OUT_S3="$ROOT/exp/20261207_main_s3dis_ctb3d_unified"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_SN" "$OUT_S3"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_SN',
    title='ScanNet-20 统一三支柱主方法 CTB-3D（反事实直推桥接 + DualHead++ + 渐进体素 EMA 自蒸馏）',
    purpose='在 ScanNet-20 两折 1/5-shot 全 4 格上，以 100% 纯 3D 测试输入验证完整三支柱统一架构（反事实桥接 + 多尺度双空间镜像头 + 渐进式多模态到 3D 体素自蒸馏），冲刺 1/5-shot 双双超过严格 GFS-VL +6 以上。',
    changes=['+渐进体素EMA自蒸馏(ema_distill=0.5, 突破超点过合并与VLM盲区上限)', '+DualHead++(dec3零初始化房间上下文残差+纯去中心化方向对齐)', '+支持-直推温和退火(0.35->0.15)', '100%纯3D测试输入与双库完全统一超参'],
)
write_exp_meta(
    '$OUT_S3',
    title='S3DIS 统一三支柱主方法 CTB-3D（与 ScanNet-20 100% 同超参零调参迁移）',
    purpose='与 ScanNet-20 完全一致的三支柱统一架构与超参在 S3DIS 两折 1/5-shot 全 4 格严格同口径验证，借助体素级 EMA 自蒸馏打破 F0 board/column VLM 盲区压制。',
    changes=['100%零跨数据集调参', '+渐进体素EMA自蒸馏(ema_distill=0.5)', '+DualHead++(纯去中心化方向对齐)', '+支持-直推温和退火(0.35->0.15)'],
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
    --vlm-mode ctb3d --vlm-alpha-txt 0.70 --joint-head --dual-head --vlm-align 2.0 \
    --sup-weight 0.35 --sup-weight-end 0.15 --base-replay 0.3 --cb-u-sample \
    --ema-distill 0.5 --ema-decay 0.985 \
    --steps 1000 --grad-accum 2 --lr-enc 2e-4 --lr-dec 6e-4 --lr-head 3e-3 \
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
    --vlm-alpha-txt 0.70 --joint-head --dual-head --vlm-align 2.0 \
    --sup-weight 0.35 --sup-weight-end 0.15 --base-replay 0.3 --cb-u-sample \
    --ema-distill 0.5 --ema-decay 0.985 \
    --steps 1000 --grad-accum 2 --grid-size 0.04 \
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

echo "LAUNCHED WAVE9_UNIFIED 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_WAVE9_UNIFIED_8_DONE fail=$FAIL"
exit $FAIL
