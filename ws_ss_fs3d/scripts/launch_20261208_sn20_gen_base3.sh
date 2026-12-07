#!/usr/bin/env bash
# ScanNet-20 Generalized Baselines Wave 3 (8 GPUs): FreeMatch-3D (ICLR'23, GPU 0-3) + Oracle Upper Bound (GPU 4-7)
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_FM="$ROOT/exp/20261208_base_sn20_freematch_gen"
OUT_OR="$ROOT/exp/20261208_base_sn20_oracle_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_FM" "$OUT_OR"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta('$OUT_FM', title='ScanNet-20 广义 FreeMatch-3D 基线（ICLR23 在线半监督）', purpose='评测在线自适应阈值半监督基线 FreeMatch-3D 在广义口径下的表现。', changes=['FreeMatch-3D在线强弱一致性', '统一(B+N)联合头', '40% D_base交叉熵(0.5)'])
write_exp_meta('$OUT_OR', title='ScanNet-20 广义 Oracle 上限（U 全真值微调）', purpose='测量 40:60 广义协议下 U 全部新类真值可见时的全骨干微调上限。', changes=['Oracle U全真值', '统一(B+N)联合头', '40% D_base交叉熵(0.5)'])
"

PIDS=()
run_m () {
  local GPU=$1 FOLD=$2 SHOT=$3 METHOD=$4 OUTD=$5 NAME=$6
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/baselines/train_full_ptv3_s1.py" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --method "$METHOD" --layer dec0 --split-id 0 --joint-head --base-replay 0.5 \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --u-weight 0.5 --u-loss-mode pointwise --eval-every 500 \
    --out-json "$OUTD/${NAME}.json" \
    > "$OUTD/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_m 0 0 1 freematch_3d "$OUT_FM" sn20_f0_1s_s0_freematch_gen
run_m 1 1 1 freematch_3d "$OUT_FM" sn20_f1_1s_s0_freematch_gen
run_m 2 0 5 freematch_3d "$OUT_FM" sn20_f0_5s_s0_freematch_gen
run_m 3 1 5 freematch_3d "$OUT_FM" sn20_f1_5s_s0_freematch_gen

run_m 4 0 1 oracle "$OUT_OR" sn20_f0_1s_s0_oracle_gen
run_m 5 1 1 oracle "$OUT_OR" sn20_f1_1s_s0_oracle_gen
run_m 6 0 5 oracle "$OUT_OR" sn20_f0_5s_s0_oracle_gen
run_m 7 1 5 oracle "$OUT_OR" sn20_f1_5s_s0_oracle_gen

echo "LAUNCHED SN20_GEN_BASE3 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do wait "$pid" || FAIL=$((FAIL + 1)); done
echo "ALL_SN20_GEN_BASE3_8_DONE fail=$FAIL"
exit $FAIL
