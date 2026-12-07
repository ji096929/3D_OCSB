#!/usr/bin/env bash
# Pure-3D Generalized 3D-OCSB (8 GPUs: ScanNet-20 ALL 4 cells + S3DIS ALL 4 cells, 100% unified hyperparams):
#   - Unified (B + N)-class cosine head (--joint-head) initialized from P_base + Support S
#   - Zero 2D/VLM, zero auxiliary base head, zero orth_head
#   - Internalized reliability-adaptive anti-memorization L_omit (--risk-elr)
#   - Clean 40% D_base decomposed Focal+Base supervision (0.5) + Step-350 single-stage EMA refresh
#   - Full-resolution Generalized evaluation (mIoU-B, mIoU-N, mIoU-A, HM) + marginalized Novel mIoU
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_SN="$ROOT/exp/20261207_main_sn20_pure3d_gen"
OUT_S3="$ROOT/exp/20261207_main_s3dis_pure3d_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_SN" "$OUT_S3"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_SN',
    title='ScanNet-20 纯 3D 广义评测版 3D-OCSB（统一 B+N 联合分类头）',
    purpose='启用统一 (B+N) 联合余弦分类头并同步评测全分辨率广义指标 (mIoU-B / mIoU-N / mIoU-A / HM) 与原有边缘化新类 mIoU，核验纯 3D 精简版 3D-OCSB 的基类保持率与广义综合表现。',
    changes=['100%纯3D零VLM', '统一(B+N)联合余弦头(--joint-head)去掉辅助基类头', 'D_base条件分解Focal+基类分类损失(0.5)', '同步输出Step0/500/1000广义指标(mIoU-B/N/A/HM)'],
)
write_exp_meta(
    '$OUT_S3',
    title='S3DIS 纯 3D 广义评测版 3D-OCSB（与 ScanNet-20 100% 同超参）',
    purpose='同步在 S3DIS 全 4 格启用统一 (B+N) 联合分类头并实测全分辨率 12 类广义指标 (mIoU-B / mIoU-N / mIoU-A / HM)。',
    changes=['100%纯3D零VLM', '与ScanNet-20完全同超参', '统一(B+N)联合余弦头(--joint-head)', '同步输出Step0/500/1000广义指标(mIoU-B/N/A/HM)'],
)
"

PIDS=()
run_sn () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/engine/trainer.py" \
    --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0_dec2 --joint-head \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --full-cache-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --u-weight 0.25 --bg-ratio-init 0.0 --bg-ratio-refresh 0.0 \
    --abs-prob-weight --decoupled-u-ce \
    --base-replay 0.5 --focal-base-replay \
    --elr-weight 1.0 --risk-elr --orth-head 0.0 \
    --refresh-steps 350 --log-every 25 --eval-every 500 \
    --out-json "$OUT_SN/${NAME}.json" \
    > "$OUT_SN/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_s3 () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/s3dis/train_s3dis_all.py" \
    --method ocsb_v3 --fold "$FOLD" --shot "$SHOT" --split-id 0 --joint-head \
    --s3dis-root "$ROOT/data/s3dis" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/s3dis_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/ptv3_s3dis_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "$ROOT/data/s3dis_cache/f${FOLD}" \
    --prep-pt "$ROOT/exp/s3dis_prep/prep_s3dis_f${FOLD}_dec0_dec2.pt" \
    --steps 1000 --grad-accum 2 --grid-size 0.04 \
    --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --u-weight 0.25 --bg-ratio 0.0 \
    --base-replay 0.5 --focal-base-replay \
    --elr-weight 1.0 --risk-elr --orth-head 0.0 \
    --refresh-steps 350 --log-every 25 --eval-every 500 \
    --out-json "$OUT_S3/${NAME}.json" \
    > "$OUT_S3/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_sn 0 0 1 sn20_f0_1s_s0_pure3d_gen
run_sn 1 1 1 sn20_f1_1s_s0_pure3d_gen
run_sn 2 0 5 sn20_f0_5s_s0_pure3d_gen
run_sn 3 1 5 sn20_f1_5s_s0_pure3d_gen

run_s3 4 0 1 s3dis_f0_1s_s0_pure3d_gen
run_s3 5 1 1 s3dis_f1_1s_s0_pure3d_gen
run_s3 6 0 5 s3dis_f0_5s_s0_pure3d_gen
run_s3 7 1 5 s3dis_f1_5s_s0_pure3d_gen

echo "LAUNCHED PURE3D_GEN_BOTH 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_PURE3D_GEN_BOTH_8_DONE fail=$FAIL"
exit $FAIL
