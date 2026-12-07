#!/usr/bin/env bash
# S3DIS Generalized Controls (8 GPUs on jh170):
#   - GPU 0-3: Generalized SCOPE (dec0 default layer, Stage-1 seg_head init, D_base CE 0.5)
#   - GPU 4-7: Pure-3D Generalized Leave-One-Out No-OCSB Control (--no-bridge, 100% identical to s3dis pure3d_gen except OASB+CSR OFF)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_SC="$ROOT/exp/20261208_base_s3dis_scope_gen"
OUT_NB="$ROOT/exp/20261208_abla_s3dis_pure3d_gen_nobridge"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_SC" "$OUT_NB"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_SC',
    title='S3DIS 广义 SCOPE 基线（dec0 默认层 + 联合头 + D_base 保基类）',
    purpose='在完全相同的 40:60 广义协议与 1000 步预算下，评测 S3DIS 广义 SCOPE 基线的 mIoU-B / mIoU-N / mIoU-A / HM。',
    changes=['SCOPE伪标签(dec0)', '统一(B+N)联合头', 'Stage-1 seg_head初始化', '40% D_base交叉熵保基类(0.5)'],
)
write_exp_meta(
    '$OUT_NB',
    title='S3DIS 纯 3D 广义无 OCSB 留一对照（--no-bridge）',
    purpose='与 S3DIS pure3d_gen 完全同配置，仅关闭 OASB+CSR 桥接，度量 OCSB 在 S3DIS 广义口径下的留一净贡献。',
    changes=['关闭OASB+CSR桥接(--no-bridge)', '其余与S3DIS pure3d_gen完全一致'],
)
"

PIDS=()
run_scope () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/s3dis/train_s3dis_all.py" \
    --method scope_adapted --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0 --joint-head \
    --s3dis-root "$ROOT/data/s3dis" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/s3dis_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/ptv3_s3dis_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "$ROOT/data/s3dis_cache/f${FOLD}" \
    --pseudo-dir "$ROOT/data/s3dis_pseudo_dec0" \
    --steps 1000 --grad-accum 2 --grid-size 0.04 \
    --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --u-weight 0.5 --base-replay 0.5 --elr-weight 0.0 --orth-head 0.0 \
    --log-every 50 --eval-every 500 \
    --out-json "$OUT_SC/${NAME}.json" \
    > "$OUT_SC/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_nobridge () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/s3dis/train_s3dis_all.py" \
    --method ocsb_v3 --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0_dec2 --joint-head --no-bridge \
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
    --out-json "$OUT_NB/${NAME}.json" \
    > "$OUT_NB/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_scope 0 0 1 s3dis_f0_1s_s0_scope_gen
run_scope 1 1 1 s3dis_f1_1s_s0_scope_gen
run_scope 2 0 5 s3dis_f0_5s_s0_scope_gen
run_scope 3 1 5 s3dis_f1_5s_s0_scope_gen

run_nobridge 4 0 1 s3dis_f0_1s_s0_pure3d_gen_nobridge
run_nobridge 5 1 1 s3dis_f1_1s_s0_pure3d_gen_nobridge
run_nobridge 6 0 5 s3dis_f0_5s_s0_pure3d_gen_nobridge
run_nobridge 7 1 5 s3dis_f1_5s_s0_pure3d_gen_nobridge

echo "LAUNCHED S3DIS_GEN_CONTROLS 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_S3DIS_GEN_CONTROLS_8_DONE fail=$FAIL"
exit $FAIL
