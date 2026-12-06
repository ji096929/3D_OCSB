#!/usr/bin/env bash
# 20261207_main_sn20_ctb3d: Full 8-GPU ScanNet-20 Main Breakthrough + Strict-Parity Baselines (lr=2e-4/6e-4/3e-3, 1k steps)
# GPUs 0-1: Strict GFS-VL 1-shot (completes 4-cell lr2 GFS-VL baseline alongside Wave 1 F0/F1 5s!)
# GPUs 2-3: Strict GFS-VL+ 5-shot (same lr2!)
# GPUs 4-7: Clean CTB-3D v2 (fixed pure_bg + fixed BG-tail soft distill + Stage-1 collision gate + vlm_align=2.0 + base_replay=0.3)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT="$ROOT/exp/20261207_main_sn20_ctb3d"
VLM="$ROOT/exp/vlm_probe/scannet20_vlm_s0_pack.pt"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT',
    title='ScanNet-20 主方法 CTB-3D (全 4 格) 与同学习率严格 GFS-VL / GFS-VL+ 主表验证',
    purpose='在修复支持集负对照纯净度与软蒸馏背景长尾稀释两处漏洞、并加入 Stage-1 碰撞自适应文本门控后，于全 4 格验证 CTB-3D 突破严格口径 GFS-VL 6 个点以上的目标，同时补齐同学习率 GFS-VL 1-shot 与 GFS-VL+ 5-shot 严格对照。',
    changes=['+修复支持集负对照排除忽略体素', '+修复软蒸馏背景长尾稀释(零新增超参)', '+Stage-1基类碰撞自适应文本门控', '+跨模态对齐权重提升至2.0', '基类约束调至0.30释放召回', '统一lr=2e-4/6e-4/3e-3(1k步)'],
)
"

PIDS=()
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
    --u-weight 1.0 --u-lovasz-w 0.5 --elr-weight 0.0 --orth-head 0.0 \
    --log-every 25 --eval-every 500 \
    --out-json "$OUT/${NAME}.json" \
    "$@" > "$OUT/${NAME}.log" 2>&1 &
  PIDS+=($!)
}

# GPUs 0-1: Strict-parity GFS-VL 1-shot (exact same lr2, 1k steps!)
run_one 0 0 1 sn20_f0_1s_s0_gfsvl__lr2       --vlm-mode gfsvl --u-balanced-ce --bg-ratio-init 1.0 --bg-ratio-refresh 1.0 --base-replay 0.5 --focal-base-replay --refresh-steps
run_one 1 1 1 sn20_f1_1s_s0_gfsvl__lr2       --vlm-mode gfsvl --u-balanced-ce --bg-ratio-init 1.0 --bg-ratio-refresh 1.0 --base-replay 0.5 --focal-base-replay --refresh-steps

# GPUs 2-3: Strict-parity GFS-VL+ 5-shot (exact same lr2, 1k steps!)
run_one 2 0 5 sn20_f0_5s_s0_gfsvl_plus__lr2  --vlm-mode gfsvl_plus --u-balanced-ce --bg-ratio-init 1.0 --bg-ratio-refresh 1.0 --base-replay 0.5 --focal-base-replay --orth-head 0.2 --refresh-steps
run_one 3 1 5 sn20_f1_5s_s0_gfsvl_plus__lr2  --vlm-mode gfsvl_plus --u-balanced-ce --bg-ratio-init 1.0 --bg-ratio-refresh 1.0 --base-replay 0.5 --focal-base-replay --orth-head 0.2 --refresh-steps

# GPUs 4-7: Full Clean CTB-3D across ALL 4 ScanNet-20 cells (100% Pure-3D PTv3 at test time!)
run_one 4 0 5 sn20_f0_5s_s0_ctb3d            --vlm-mode ctb3d --joint-head --vlm-align 2.0 --sup-weight 0.5 --base-replay 0.3 --cb-u-sample --refresh-steps 400
run_one 5 1 5 sn20_f1_5s_s0_ctb3d            --vlm-mode ctb3d --joint-head --vlm-align 2.0 --sup-weight 0.5 --base-replay 0.3 --cb-u-sample --refresh-steps 400
run_one 6 0 1 sn20_f0_1s_s0_ctb3d            --vlm-mode ctb3d --joint-head --vlm-align 2.0 --sup-weight 0.5 --base-replay 0.3 --cb-u-sample --refresh-steps 400
run_one 7 1 1 sn20_f1_1s_s0_ctb3d            --vlm-mode ctb3d --joint-head --vlm-align 2.0 --sup-weight 0.5 --base-replay 0.3 --cb-u-sample --refresh-steps 400

echo "LAUNCHED 8 SCANNET-20 MAIN CTB-3D PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_MAIN_8_DONE fail=$FAIL"
exit $FAIL
