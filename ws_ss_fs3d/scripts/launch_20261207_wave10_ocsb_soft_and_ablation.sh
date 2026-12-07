#!/usr/bin/env bash
# Wave 10 (Return to Core OCSB + Leave-One-Out Synergy Ablation + GFS-VL D_base Fairness Check):
#   GPU 0-3: ScanNet-20 ALL 4 cells with Pure Centered OCSB (A, zero MLP) + Soft Distill (B) + DualHead++ (C)
#   GPU 4-5: Strict Leave-One-Out Control "No A (B+C only)" on SN20 F1 1s & F0 5s (bit-for-bit identical B+C)
#   GPU 6-7: Strict Fairness Check "GFS-VL (lr2) + identical D_base supervision (--base-replay 0.3)" on SN20 5s
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_MAIN="$ROOT/exp/20261207_main_sn20_ocsb_soft"
OUT_ABL="$ROOT/exp/20261207_abl_ocsb_loo_fair"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_MAIN" "$OUT_ABL"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_MAIN',
    title='ScanNet-20 回归原版核心 3D-OCSB（去中心化反事实桥接软概率 + 软蒸馏 + 纯 3D 双分支头）',
    purpose='彻底移除直推 MLP 与在线 EMA 混合，回归原版 OCSB 式 (8)-(10) 反事实桥接机制（仅加零超参去中心化），端到端验证 ScanNet-20 两折 1/5-shot 全 4 格成绩。',
    changes=['A=原版OCSB式(8)-(10)+零超参去中心化(零MLP)', 'B=保留完整(B+N)软概率P_bar按类均衡蒸馏', 'C=纯3D测试期双分支头+去中心化语义对齐', '移除直推MLP与在线EMA混合'],
)
write_exp_meta(
    '$OUT_ABL',
    title='OCSB 留一法协同消融（无 A 仅 B+C）与 GFS-VL 加同等 D_base 基类监督公平对照',
    purpose='① 在完全一致的 B+C 条件下实测去掉 OCSB（nobridge_soft）的成绩，精确量化 OCSB 自身的端到端边际增益；② 实测给 GFS-VL 同样加上 D_base 基类监督后的严格公平基线。',
    changes=['GPU4-5: nobridge_soft (无A仅B+C留一对照)', 'GPU6-7: GFS-VL (lr2) + 同等 D_base 基类监督 (0.3)'],
)
"

PIDS=()
run_ocsb () {
  local GPU=$1 FOLD=$2 SHOT=$3 MODE=$4 OUTDIR=$5 NAME=$6
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/engine/trainer.py" \
    --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0_dec2 \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --full-cache-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --vlm-pack "$ROOT/exp/vlm_probe/scannet20_vlm_s0_pack.pt" \
    --vlm-mode "$MODE" --vlm-alpha-txt 0.70 --joint-head --dual-head --vlm-align 2.0 \
    --sup-weight 0.25 --sup-weight-end 0.10 --base-replay 0.3 --focal-base-replay --cb-u-sample \
    --ema-distill 0.0 --ema-decay 0.985 \
    --steps 1000 --grad-accum 2 --lr-enc 2e-4 --lr-dec 6e-4 --lr-head 3e-3 \
    --u-weight 1.0 --u-lovasz-w 0.5 --elr-weight 0.0 --orth-head 0.0 \
    --refresh-steps 400 --log-every 25 --eval-every 500 \
    --out-json "$OUTDIR/${NAME}.json" \
    > "$OUTDIR/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_gfsvl_dbase () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/engine/trainer.py" \
    --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0_dec2 \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --full-cache-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --vlm-pack "$ROOT/exp/vlm_probe/scannet20_vlm_s0_pack.pt" \
    --vlm-mode gfsvl --u-balanced-ce --u-lovasz-w 0.5 --bg-ratio-init 1.0 --bg-ratio-refresh 1.0 \
    --base-replay 0.3 --focal-base-replay \
    --steps 1000 --grad-accum 2 --lr-enc 2e-4 --lr-dec 6e-4 --lr-head 3e-3 \
    --u-weight 1.0 --elr-weight 0.0 --orth-head 0.0 \
    --refresh-steps --log-every 25 --eval-every 500 \
    --out-json "$OUT_ABL/${NAME}.json" \
    > "$OUT_ABL/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

# GPUs 0-3: Pure Centered OCSB (A) + Soft Distill (B) + DualHead++ (C)
run_ocsb 0 0 1 ocsb_soft     "$OUT_MAIN" sn20_f0_1s_s0_ocsb_soft
run_ocsb 1 1 1 ocsb_soft     "$OUT_MAIN" sn20_f1_1s_s0_ocsb_soft
run_ocsb 2 0 5 ocsb_soft     "$OUT_MAIN" sn20_f0_5s_s0_ocsb_soft
run_ocsb 3 1 5 ocsb_soft     "$OUT_MAIN" sn20_f1_5s_s0_ocsb_soft

# GPUs 4-5: Leave-One-Out Synergy Control (No A, B+C only)
run_ocsb 4 1 1 nobridge_soft "$OUT_ABL"  sn20_f1_1s_s0_nobridge_soft
run_ocsb 5 0 5 nobridge_soft "$OUT_ABL"  sn20_f0_5s_s0_nobridge_soft

# GPUs 6-7: Fairness Check (GFS-VL lr2 + identical D_base base-replay 0.3)
run_gfsvl_dbase 6 0 5 sn20_f0_5s_s0_gfsvl__lr2_dbase
run_gfsvl_dbase 7 1 5 sn20_f1_5s_s0_gfsvl__lr2_dbase

echo "LAUNCHED WAVE10_OCSB_SOFT 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_WAVE10_OCSB_SOFT_8_DONE fail=$FAIL"
exit $FAIL
