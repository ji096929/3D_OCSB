#!/usr/bin/env bash
# Wave 13 (8-GPU Dual-Purpose Mission):
#   GPUs 0-1: ScanNet-20 5-shot BOTH folds — Pure 3D-OCSB v4 (fg-only gamma=1.5 + blind-class BG protect + sup 0.45->0.30)
#   GPUs 2-5: S3DIS ALL 4 cells (1s & 5s)  — Exact SAME Pure 3D-OCSB v4 (100% unified hyperparams, zero retuning!)
#   GPUs 6-7: ScanNet-20 1-shot BOTH folds — Exact Wave-12 Leave-One-Out Control NoBridge (无 A 仅 B+C, bit-for-bit matched to 35.70%!)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_SN="$ROOT/exp/20261207_main_sn20_ocsb_v4"
OUT_S3="$ROOT/exp/20261207_main_s3dis_ocsb_v4"
OUT_LOO="$ROOT/exp/20261207_abl_sn20_1s_nobridge_v3"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_SN" "$OUT_S3" "$OUT_LOO"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_SN',
    title='ScanNet-20 5-shot 纯 3D-OCSB v4（仅前景锐化 gamma=1.5 + 盲区背景保护 + 支持监督 0.45->0.30）',
    purpose='解决 Wave 12 5-shot 精确率下滑（gamma=2.0 过猛）与支持监督衰减过低（0.10 浪费 50 个真值实例）问题，冲刺 5-shot 均值 >= 39.23%。',
    changes=['仅前景单调锐化(gamma_fg=1.5, gamma_bg=1.0)', '无标注背景屏蔽VLM盲区类误压制(otherfurniture)', '支持监督权重恢复至0.45->0.30', '零MLP纯OCSB'],
)
write_exp_meta(
    '$OUT_S3',
    title='S3DIS 全 4 格纯 3D-OCSB v4（与 ScanNet-20 100% 同超参）',
    purpose='保住 ceiling/floor（取消背景硬化），并屏蔽无标注背景对 VLM 盲区类（board/column）的误压制配合 0.45->0.30 支持监督，拉升 S3DIS 1s/5s 整体均值。',
    changes=['100%与ScanNet-20同超参', '仅前景单调锐化(gamma_fg=1.5, gamma_bg=1.0)', '盲区类背景保护(beam/column/board)', '支持监督权重0.45->0.30'],
)
write_exp_meta(
    '$OUT_LOO',
    title='ScanNet-20 1-shot 两折严格留一对照（无 A 仅 B+C，与 Wave 12 35.70% 逐项对齐）',
    purpose='严格量化在 Wave 12 同配置（B+C）下，关掉模块 A（3D-OCSB）后 1-shot 两折整体均值下降多少，实证 A 与 B 的互补关系。',
    changes=['vlm-mode=nobridge_soft(关闭OCSB)', '其余全部超参与Wave 12 35.70% 100%一致'],
)
"

PIDS=()
run_sn_v4 () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/engine/trainer.py" \
    --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0_dec2 \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --full-cache-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --vlm-pack "$ROOT/exp/vlm_probe/scannet20_vlm_s0_pack.pt" \
    --vlm-mode ocsb_soft --vlm-alpha-txt 0.70 --joint-head --dual-head --vlm-align 2.0 \
    --ocsb-gamma 1.5 --protect-blind-bg \
    --sup-weight 0.45 --sup-weight-end 0.30 --base-replay 0.3 --cb-u-sample \
    --ema-distill 0.0 --ema-decay 0.985 \
    --steps 1000 --grad-accum 2 --lr-enc 2e-4 --lr-dec 6e-4 --lr-head 3e-3 \
    --u-weight 1.0 --u-lovasz-w 0.5 --elr-weight 0.0 --orth-head 0.0 \
    --refresh-steps 400 --log-every 25 --eval-every 500 \
    --out-json "$OUT_SN/${NAME}.json" \
    > "$OUT_SN/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_s3_v4 () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/s3dis/train_s3dis_all.py" \
    --method ocsb_soft --fold "$FOLD" --shot "$SHOT" --split-id 0 \
    --s3dis-root "$ROOT/data/s3dis" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/s3dis_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/ptv3_s3dis_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "$ROOT/data/s3dis_cache/f${FOLD}" \
    --prep-pt "$ROOT/exp/s3dis_prep/prep_s3dis_f${FOLD}_dec0_dec2.pt" \
    --vlm-pack "$ROOT/exp/vlm_probe/s3dis_vlm_s0_pack.pt" \
    --vlm-alpha-txt 0.70 --joint-head --dual-head --vlm-align 2.0 \
    --ocsb-gamma 1.5 --protect-blind-bg \
    --sup-weight 0.45 --sup-weight-end 0.30 --base-replay 0.3 --cb-u-sample \
    --ema-distill 0.0 --ema-decay 0.985 \
    --steps 1000 --grad-accum 2 --grid-size 0.04 \
    --lr-enc 2e-4 --lr-dec 6e-4 --lr-head 3e-3 \
    --u-weight 1.0 --u-lovasz-w 0.5 --elr-weight 0.0 --orth-head 0.0 \
    --refresh-steps 400 --log-every 25 --eval-every 500 \
    --out-json "$OUT_S3/${NAME}.json" \
    > "$OUT_S3/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_sn_loo_v3 () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/engine/trainer.py" \
    --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0_dec2 \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --full-cache-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --vlm-pack "$ROOT/exp/vlm_probe/scannet20_vlm_s0_pack.pt" \
    --vlm-mode nobridge_soft --vlm-alpha-txt 0.70 --joint-head --dual-head --vlm-align 2.0 \
    --ocsb-gamma 2.0 --ocsb-sharpen-all \
    --sup-weight 0.25 --sup-weight-end 0.10 --base-replay 0.3 --cb-u-sample \
    --ema-distill 0.0 --ema-decay 0.985 \
    --steps 1000 --grad-accum 2 --lr-enc 2e-4 --lr-dec 6e-4 --lr-head 3e-3 \
    --u-weight 1.0 --u-lovasz-w 0.5 --elr-weight 0.0 --orth-head 0.0 \
    --refresh-steps 400 --log-every 25 --eval-every 500 \
    --out-json "$OUT_LOO/${NAME}.json" \
    > "$OUT_LOO/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_sn_loo_v3 0 0 1 sn20_f0_1s_s0_nobridge_v3
run_sn_v4 1 1 5 sn20_f1_5s_s0_ocsb_v4

run_s3_v4 2 0 1 s3dis_f0_1s_s0_ocsb_v4
run_s3_v4 3 1 1 s3dis_f1_1s_s0_ocsb_v4
run_s3_v4 4 0 5 s3dis_f0_5s_s0_ocsb_v4
run_s3_v4 5 1 5 s3dis_f1_5s_s0_ocsb_v4

run_sn_v4 6 0 5 sn20_f0_5s_s0_ocsb_v4
run_sn_loo_v3 7 1 1 sn20_f1_1s_s0_nobridge_v3

echo "LAUNCHED WAVE13_V4_LOO 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_WAVE13_V4_LOO_8_DONE fail=$FAIL"
exit $FAIL
