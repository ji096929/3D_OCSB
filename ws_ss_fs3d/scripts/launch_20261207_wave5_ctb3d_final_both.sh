#!/usr/bin/env bash
# Wave 5 (Unified Final CTB-3D across BOTH ScanNet-20 and S3DIS — ALL 8 CELLS, ZERO dataset-specific retuning):
# GPUs 0-3: ScanNet-20 CTB-3D (Bayesian CTB + DualHead + Centered L_align + CTB-Mix, sup_weight=1.0)
# GPUs 4-7: S3DIS      CTB-3D (EXACT SAME hyperparameters + legal 7th BG clutter subspace in D_base)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_SN="$ROOT/exp/20261207_main_sn20_ctb3d_final"
OUT_S3="$ROOT/exp/20261207_main_s3dis_ctb3d_final"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_SN" "$OUT_S3"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_SN',
    title='ScanNet-20 终版主方法 CTB-3D（贝叶斯直推桥接 + 纯3D双空间镜像头 + CTB-Mix）',
    purpose='统一完整版 CTB-3D 在 ScanNet-20 两折 1/5-shot 全 4 格的严格同口径验收实验（1,000步、同学习率、100% 纯 3D 测试输入）。',
    changes=['+贝叶斯样本自适应文本权重(1s:0.80/5s:0.44)', '+移除全类误伤0.55阈值并恢复sup_weight=1.0', '+纯3D双空间幻觉语义镜像头(模态可靠度初始化)', '+CTB-Mix紧凑物体跨场景混合'],
)
write_exp_meta(
    '$OUT_S3',
    title='S3DIS 终版主方法 CTB-3D（零跨库调参 + 合法 clutter 第7背景槽 + CTB-Mix）',
    purpose='与 ScanNet-20 完全一致的超参在 S3DIS 两折 1/5-shot 全 4 格严格同口径验收（补齐 D_base 合法 clutter 背景槽，对比严格 GFS-VL 基线）。',
    changes=['零跨库调参迁移', '+D_base合法第7背景槽clutter(12)', '+贝叶斯文本先验与纯3D双空间镜像头', '+CTB-Mix紧凑物体跨场景混合'],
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
    --vlm-mode ctb3d --joint-head --dual-head --mix-sup --vlm-align 2.0 --sup-weight 1.0 --base-replay 0.3 --cb-u-sample \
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
    --joint-head --dual-head --mix-sup --vlm-align 2.0 --sup-weight 1.0 --base-replay 0.3 --cb-u-sample \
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

echo "LAUNCHED WAVE5_FINAL 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_WAVE5_FINAL_8_DONE fail=$FAIL"
exit $FAIL
