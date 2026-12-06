#!/usr/bin/env bash
# 20261207_abl_ctb_distill_screen: 8-GPU Screen of CTB-3D + Unlocked Oracle + Strict LR-Matched GFS-VL
# Follows unified naming standard (YYYYMMDD_<type>_<topic>/ + meta.json + <ds>_f<f>_<k>s_s<sp>_<method>[__<mods>]).
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT="$ROOT/exp/20261207_abl_ctb_distill_screen"
VLM="$ROOT/exp/vlm_probe/scannet20_vlm_s0_pack.pt"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT',
    title='CTB-3D 反事实直推桥接与跨模态软蒸馏首轮全4格验证',
    purpose='验证核心新方法 CTB-3D（704维反事实直推桥接+场景内流形传播+统一20类语义头软后验蒸馏+训练期跨模态特征对齐），同步测定解锁引擎后的真 Oracle 上限与同学习率严格口径 GFS-VL 基线。',
    changes=['+统一20类(Base+Novel)语义头', '+CTB-704反事实直推桥接', '+20类软后验均衡蒸馏', '+训练期跨模态特征对齐', '+稀有类均衡场景采样', '-移除4倍过强ELR与辅助头', '统一lr=2e-4/6e-4/3e-3(1k步)'],
    tags=['ScanNet-20', '多模态', 'CTB-3D', '软蒸馏', '主线突破'],
)
"

run_one () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  shift 4
  CUDA_VISIBLE_DEVICES=$GPU $PY -u "$REPO/ws_ss_fs3d/engine/trainer.py" \
    --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0_dec2 \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --full-cache-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --vlm-pack "$VLM" \
    --steps 1000 --grad-accum 2 --lr-enc 2e-4 --lr-dec 6e-4 --lr-head 3e-3 \
    --u-weight 1.0 --u-lovasz-w 0.5 --base-replay 0.5 --elr-weight 0.0 --orth-head 0.0 \
    --log-every 25 --eval-every 500 \
    --out-json "$OUT/${NAME}.json" \
    "$@" > "$OUT/${NAME}.log" 2>&1 &
  echo $!
}

PIDS=()
# GPUs 0-1: Unlocked Oracle-Full with unified 20-class head + no ELR + CB sampling + lr2 (true ceiling!)
PIDS+=($(run_one 0 0 5 sn20_f0_5s_s0_oracle__u20_lr2   --vlm-mode mm_nobridge --oracle-mode oracle_full --joint-head --sup-weight 0.5 --u-balanced-ce --cb-u-sample --refresh-steps))
PIDS+=($(run_one 1 1 5 sn20_f1_5s_s0_oracle__u20_lr2   --vlm-mode mm_nobridge --oracle-mode oracle_full --joint-head --sup-weight 0.5 --u-balanced-ce --cb-u-sample --refresh-steps))

# GPUs 2-3: Strict-parity GFS-VL under EXACT same lr=2e-4/6e-4/3e-3 (airtight baseline parity!)
PIDS+=($(run_one 2 0 5 sn20_f0_5s_s0_gfsvl__lr2        --vlm-mode gfsvl --u-balanced-ce --bg-ratio-init 1.0 --bg-ratio-refresh 1.0 --focal-base-replay --refresh-steps))
PIDS+=($(run_one 3 1 5 sn20_f1_5s_s0_gfsvl__lr2        --vlm-mode gfsvl --u-balanced-ce --bg-ratio-init 1.0 --bg-ratio-refresh 1.0 --focal-base-replay --refresh-steps))

# GPUs 4-7: Full CTB-3D across ALL 4 ScanNet-20 cells (F0/F1 x 1s/5s) — 100% Pure-3D PTv3 at test time!
PIDS+=($(run_one 4 0 5 sn20_f0_5s_s0_ctb3d             --vlm-mode ctb3d --joint-head --vlm-align 1.0 --sup-weight 0.5 --cb-u-sample --refresh-steps 400))
PIDS+=($(run_one 5 1 5 sn20_f1_5s_s0_ctb3d             --vlm-mode ctb3d --joint-head --vlm-align 1.0 --sup-weight 0.5 --cb-u-sample --refresh-steps 400))
PIDS+=($(run_one 6 0 1 sn20_f0_1s_s0_ctb3d             --vlm-mode ctb3d --joint-head --vlm-align 1.0 --sup-weight 0.5 --cb-u-sample --refresh-steps 400))
PIDS+=($(run_one 7 1 1 sn20_f1_1s_s0_ctb3d             --vlm-mode ctb3d --joint-head --vlm-align 1.0 --sup-weight 0.5 --cb-u-sample --refresh-steps 400))

echo "LAUNCHED 8 CTB-3D SCREEN PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_CTB_SCREEN_8_DONE fail=$FAIL"
exit $FAIL
