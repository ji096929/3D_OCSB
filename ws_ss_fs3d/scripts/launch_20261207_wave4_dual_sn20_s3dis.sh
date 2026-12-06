#!/usr/bin/env bash
# Wave 4 (Dual-Dataset Full 8-Cell Parity Showdown):
# GPUs 0-3: ScanNet-20 CTB-3D (Dual-Space Mirror Head, 100% Pure-3D test-time input) — F0/F1 x 1s/5s
# GPUs 4-7: S3DIS      CTB-3D (Dual-Space Mirror Head, ZERO dataset-specific retuning) — F0/F1 x 1s/5s
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_SN="$ROOT/exp/20261207_main_sn20_ctb3d_dual"
OUT_S3="$ROOT/exp/20261207_main_s3dis_ctb3d"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_SN" "$OUT_S3"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_SN',
    title='ScanNet-20 主方法 CTB-3D（双空间幻觉语义镜像头 · 100% 纯3D测试输入）',
    purpose='将去中心化跨模态对齐投影与居中 CLIP 文本残差语义头合并为双空间镜像头（测试期 100% 纯 3D 点云输入、零 VLM 依赖），配合自然校准 T=1.0 软蒸馏与跨刷新固定 Stage-1 碰撞门控，在 ScanNet-20 全 4 格上冲击超越严格 GFS-VL 基线 6 个点以上。',
    changes=['+双空间幻觉语义镜像头(DualHead, +0.37M参数, 100%纯3D测试)', '+第0步无监督1.5秒vlm_proj预热', '+去中心化2层跨模态对齐(U+D_base)', '+跨刷新固定Stage-1碰撞门控', '-移除伤及F1精度的T=0.75锐化'],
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
    --vlm-mode ctb3d --joint-head --dual-head --vlm-align 2.0 --sup-weight 0.5 --base-replay 0.3 --cb-u-sample \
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
    --joint-head --dual-head --vlm-align 2.0 --sup-weight 0.5 --base-replay 0.3 --cb-u-sample \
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

echo "LAUNCHED WAVE4_DUAL 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_WAVE4_DUAL_8_DONE fail=$FAIL"
exit $FAIL
