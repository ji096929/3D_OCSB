#!/usr/bin/env bash
# Wave 11 (Full Dual-Dataset 8-Cell Showdown of Pure Problem-2-Solved OCSB, ZERO dataset-specific retuning):
#   A: Centered Affine-Matched Probability-Space Counterfactual OCSB (AffP+Db8, exact -log(1+q_B), ZERO MLP!)
#   B: Natural T=1.0 Soft Joint Distillation + Symmetric MAP-Margin u_lovasz (fixes 38.9% FG drop bug!)
#   C: Pure-3D Multi-Scale Dual-Branch Semantic Head (DualHead++, centered L_align, NO L_kl_sem, NO ema_distill)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_SN="$ROOT/exp/20261207_main_sn20_ocsb_v2"
OUT_S3="$ROOT/exp/20261207_main_s3dis_ocsb_v2"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_SN" "$OUT_S3"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_SN',
    title='ScanNet-20 完整版概率反事实 3D-OCSB（解决 2a+2b + 对称 Lovasz + 纯 3D 双分支头）',
    purpose='用零 MLP、严守原公式 -log(1+q_B) 且解决深背景悖论(2a)与去中心化偏移(2b)的概率反事实 OCSB，配合修复后的对称 MAP 边际 Lovasz，在 ScanNet-20 全 4 格冲刺双双超过严格 GFS-VL +6。',
    changes=['A=概率空间反事实OCSB(AffP+Db8, 解决2a+2b, 零MLP)', 'B=自然T=1.0软蒸馏+修复u_lovasz对称边际(解决38.9%前景被丢问题)', 'C=纯3D双分支头(无L_kl_sem, 无ema_distill)', '双库100%统一超参'],
)
write_exp_meta(
    '$OUT_S3',
    title='S3DIS 完整版概率反事实 3D-OCSB（与 ScanNet-20 100% 同超参零调参迁移）',
    purpose='首次在 S3DIS 全 4 格运行零 MLP、无在线 EMA 偏置的概率空间反事实 3D-OCSB + 纯 3D 双分支头，严格同口径验证 1/5-shot 双双超过严格 GFS-VL +6。',
    changes=['100%零跨库调参', 'A=概率空间反事实OCSB(AffP+Db8, 零MLP)', 'B=修复u_lovasz对称边际', 'C=纯3D双分支头(无L_kl_sem, 无ema_distill)'],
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

run_sn 0 0 1 sn20_f0_1s_s0_ocsb_v2
run_sn 1 1 1 sn20_f1_1s_s0_ocsb_v2
run_sn 2 0 5 sn20_f0_5s_s0_ocsb_v2
run_sn 3 1 5 sn20_f1_5s_s0_ocsb_v2

run_s3 4 0 1 s3dis_f0_1s_s0_ocsb_v2
run_s3 5 1 1 s3dis_f1_1s_s0_ocsb_v2
run_s3 6 0 5 s3dis_f0_5s_s0_ocsb_v2
run_s3 7 1 5 s3dis_f1_5s_s0_ocsb_v2

echo "LAUNCHED WAVE11_OCSB_V2 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_WAVE11_OCSB_V2_8_DONE fail=$FAIL"
exit $FAIL
