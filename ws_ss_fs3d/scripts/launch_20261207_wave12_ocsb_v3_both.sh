#!/usr/bin/env bash
# Wave 12 (Full Dual-Dataset 8-Cell Showdown of Upgraded Pure 3D-OCSB v3, ZERO dataset-specific retuning):
#   1. Decoupled 3D + VLM multi-prototype initial scoring (fixes silent 5-shot multi-proto drop bug)
#   2. Clean Probability-Space Counterfactual 3D-OCSB (Prob_k050, adaptive top-2% real negs, NO fake D_base 3D, ZERO MLP)
#   3. Exact Monotonic Marginalized Power Sharpening (gamma=2.0, 0.00% argmax flip, removes T=1.0 BG tail drag)
#   4. Zero-Drift Step-400 Refresh (bridge-anchored adapted novel 3D prototypes + unsupervised base-novel 3D gap alignment)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_SN="$ROOT/exp/20261207_main_sn20_ocsb_v3"
OUT_S3="$ROOT/exp/20261207_main_s3dis_ocsb_v3"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_SN" "$OUT_S3"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_SN',
    title='ScanNet-20 纯 3D-OCSB v3（解耦多原型 + 干净概率反事实 + 单调幂锐化 + 零漂移刷新）',
    purpose='修复 5-shot 多原型丢弃漏洞、软蒸馏背景尾拖累与第 400 步刷新背景膨胀后，在 ScanNet-20 全 4 格验证 1/5-shot 双双超过严格 GFS-VL +6。',
    changes=['修复3D/VLM多原型静默丢弃漏洞', 'A=干净概率反事实OCSB(Prob_k050,无假造D_base3D,零MLP)', 'B=零边界偏移单调幂锐化(gamma=2.0)+对称Lovasz', '零漂移第400步刷新(跨房桥梁原型+无监督基新偏移对齐)'],
)
write_exp_meta(
    '$OUT_S3',
    title='S3DIS 纯 3D-OCSB v3（与 ScanNet-20 100% 同超参零调参迁移）',
    purpose='修复 S3DIS 软蒸馏背景拖累（table 崩塌）与第 400 步刷新背景膨胀（Bg 157%）后，在 S3DIS 全 4 格验证 1/5-shot 双双超过严格 GFS-VL +6。',
    changes=['100%零跨库调参', '修复3D/VLM多原型丢弃', 'A=干净概率反事实OCSB(Prob_k050)', 'B=单调幂锐化(gamma=2.0)', '零漂移第400步刷新'],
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
    --vlm-mode ocsb_soft --vlm-alpha-txt 0.70 --joint-head --dual-head --vlm-align 2.0 \
    --sup-weight 0.25 --sup-weight-end 0.10 --base-replay 0.3 --cb-u-sample \
    --ema-distill 0.0 --ema-decay 0.985 \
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
    --method ocsb_soft --fold "$FOLD" --shot "$SHOT" --split-id 0 \
    --s3dis-root "$ROOT/data/s3dis" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/s3dis_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/ptv3_s3dis_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "$ROOT/data/s3dis_cache/f${FOLD}" \
    --prep-pt "$ROOT/exp/s3dis_prep/prep_s3dis_f${FOLD}_dec0_dec2.pt" \
    --vlm-pack "$ROOT/exp/vlm_probe/s3dis_vlm_s0_pack.pt" \
    --vlm-alpha-txt 0.70 --joint-head --dual-head --vlm-align 2.0 \
    --sup-weight 0.25 --sup-weight-end 0.10 --base-replay 0.3 --cb-u-sample \
    --ema-distill 0.0 --ema-decay 0.985 \
    --steps 1000 --grad-accum 2 --grid-size 0.04 \
    --lr-enc 2e-4 --lr-dec 6e-4 --lr-head 3e-3 \
    --u-weight 1.0 --u-lovasz-w 0.5 --elr-weight 0.0 --orth-head 0.0 \
    --refresh-steps 400 --log-every 25 --eval-every 500 \
    --out-json "$OUT_S3/${NAME}.json" \
    > "$OUT_S3/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_sn 0 0 1 sn20_f0_1s_s0_ocsb_v3
run_sn 1 1 1 sn20_f1_1s_s0_ocsb_v3
run_sn 2 0 5 sn20_f0_5s_s0_ocsb_v3
run_sn 3 1 5 sn20_f1_5s_s0_ocsb_v3

run_s3 4 0 1 s3dis_f0_1s_s0_ocsb_v3
run_s3 5 1 1 s3dis_f1_1s_s0_ocsb_v3
run_s3 6 0 5 s3dis_f0_5s_s0_ocsb_v3
run_s3 7 1 5 s3dis_f1_5s_s0_ocsb_v3

echo "LAUNCHED WAVE12_OCSB_V3 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_WAVE12_OCSB_V3_8_DONE fail=$FAIL"
exit $FAIL
