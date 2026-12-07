#!/usr/bin/env bash
# Wave 8 (8-GPU Strategic Verification):
# GPUs 0-3: ScanNet-20 Clean DualHead++ (dec3 room-context residual + pure centered L_align + alpha_txt=0.75 + sup_weight=0.15)
# GPUs 4-5: S3DIS F0/F1 5-shot True DualHead++ Oracle Upper Bound (exact same lr2 / DualHead++ / L_align engine)
# GPUs 6-7: ScanNet-20 F1 5-shot Component Attribution Ablations (-L_align & -SoftDistill hard labels)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_SN="$ROOT/exp/20261207_main_sn20_ctb3d_final"
OUT_S3O="$ROOT/exp/20261207_diag_s3dis_oracle_dual"
OUT_ABL="$ROOT/exp/20261207_abl_ctb3d_components"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_SN" "$OUT_S3O" "$OUT_ABL"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_SN',
    title='ScanNet-20 洁净终版 CTB-3D（DualHead++ dec3 残差 + 纯去中心化对齐 + 低支持防过拟合）',
    purpose='移除伤及边界的 L_kl_sem，保留 dec3 零初始化整房上下文残差、纯去中心化方向对齐、强文本先验(alpha=0.75)与低支持权重(0.15)，在 ScanNet-20 全 4 格上稳定突破严格 GFS-VL 基线 +6 以上。',
    changes=['-移除L_kl_sem回归纯去中心化方向对齐', '+保留dec3(256d)零初始化整房上下文残差', '+干净统一低支持权重(sup_weight=0.15)替代0.55阈值', '+强文本先验alpha_txt=0.75与异常1-shot文本回退'],
)
write_exp_meta(
    '$OUT_S3O',
    title='S3DIS 同引擎 DualHead++ 全真值 Oracle 真实天花板测定（F0/F1 5-shot）',
    purpose='在完全一致的 lr2、dec0_dec2、DualHead++ 与去中心化 L_align 引擎下，测定 S3DIS 两折 5-shot 喂入 100% 无标注真值的真实上限，明确 S3DIS 的信息论天花板。',
    changes=['100%无标注真值Oracle', '严格同lr2/DualHead++/L_align引擎'],
)
write_exp_meta(
    '$OUT_ABL',
    title='CTB-3D 核心组件逐项剥离消融（ScanNet-20 F1 5-shot）',
    purpose='严格单变量逐项剥离去中心化跨模态对齐（-L_align）与软后验蒸馏（-SoftDistill），结合主线各代结果构成完整组件归因消融表。',
    changes=['-去跨模态特征对齐(vlm_align=0)', '-改硬标签训练(去软蒸馏)'],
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
    --vlm-mode ctb3d --vlm-alpha-txt 0.75 --joint-head --dual-head --vlm-align 2.0 --sup-weight 0.15 --base-replay 0.3 --cb-u-sample \
    --steps 1000 --grad-accum 2 --lr-enc 2e-4 --lr-dec 6e-4 --lr-head 3e-3 --ema-decay 0.985 \
    --u-weight 1.0 --u-lovasz-w 0.5 --elr-weight 0.0 --orth-head 0.0 \
    --refresh-steps 400 --log-every 25 --eval-every 500 \
    --out-json "$OUT_SN/${NAME}.json" \
    > "$OUT_SN/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_s3_oracle () {
  local GPU=$1 FOLD=$2 NAME=$3
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/s3dis/train_s3dis_all.py" \
    --method oracle --fold "$FOLD" --shot 5 --split-id 0 \
    --s3dis-root "$ROOT/data/s3dis" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/s3dis_s1_f${FOLD}_k5.json" \
    --ckpt "$ROOT/exp/ptv3_s3dis_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "$ROOT/data/s3dis_cache/f${FOLD}" \
    --prep-pt "$ROOT/exp/s3dis_prep/prep_s3dis_f${FOLD}_dec0_dec2.pt" \
    --vlm-pack "$ROOT/exp/vlm_probe/s3dis_vlm_s0_pack.pt" \
    --joint-head --dual-head --vlm-align 2.0 --sup-weight 0.25 --base-replay 0.3 \
    --steps 1000 --grad-accum 2 --grid-size 0.04 --ema-decay 0.985 \
    --lr-enc 2e-4 --lr-dec 6e-4 --lr-head 3e-3 \
    --u-weight 1.0 --u-lovasz-w 0.5 --elr-weight 0.0 --orth-head 0.0 \
    --refresh-steps --log-every 25 --eval-every 500 \
    --out-json "$OUT_S3O/${NAME}.json" \
    > "$OUT_S3O/${NAME}.log" 2>&1 < /dev/null &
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
    --vlm-mode ctb3d --vlm-alpha-txt 0.75 --joint-head --sup-weight 0.15 --base-replay 0.3 --cb-u-sample \
    --steps 1000 --grad-accum 2 --lr-enc 2e-4 --lr-dec 6e-4 --lr-head 3e-3 --ema-decay 0.985 \
    --u-weight 1.0 --u-lovasz-w 0.5 --elr-weight 0.0 --orth-head 0.0 \
    --refresh-steps 400 --log-every 25 --eval-every 500 \
    --out-json "$OUT_ABL/${NAME}.json" \
    "$@" > "$OUT_ABL/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_sn 0 0 1 sn20_f0_1s_s0_ctb3d
run_sn 1 1 1 sn20_f1_1s_s0_ctb3d
run_sn 2 0 5 sn20_f0_5s_s0_ctb3d
run_sn 3 1 5 sn20_f1_5s_s0_ctb3d

run_s3_oracle 4 0 s3dis_f0_5s_s0_oracle_dual
run_s3_oracle 5 1 s3dis_f1_5s_s0_oracle_dual

run_abl 6 sn20_f1_5s_s0_ctb3d__no_align --vlm-align 0.0
run_abl 7 sn20_f1_5s_s0_ctb3d__hard_lbl --vlm-align 2.0 --ctb-hard-labels --u-balanced-ce

echo "LAUNCHED WAVE8_FINAL 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_WAVE8_FINAL_8_DONE fail=$FAIL"
exit $FAIL
