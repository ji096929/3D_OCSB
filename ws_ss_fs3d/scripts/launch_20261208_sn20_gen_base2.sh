#!/usr/bin/env bash
# ScanNet-20 Generalized Baselines Wave 2 (8 GPUs): POP-3D (CVPR'23 Orthogonal Prototypes, GPU 0-3) + attMPTI-3D (GPU 4-7)
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
PSEUDO_ROOT="$ROOT/data/scannet_pseudo_dec0"
OUT_PO="$ROOT/exp/20261208_base_sn20_pop3d_gen"
OUT_AT="$ROOT/exp/20261208_base_sn20_attmpti_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_PO" "$OUT_AT"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta('$OUT_PO', title='ScanNet-20 广义 POP-3D 基线（CVPR23 正交原型约束）', purpose='复现广义小样本正交原型约束基线 POP-3D（基类-新类正交与新类互正交），完善广义主表对比。', changes=['POP-3D正交原型约束', '统一(B+N)联合头', '40% D_base交叉熵(0.5)'])
write_exp_meta('$OUT_AT', title='ScanNet-20 广义 attMPTI-3D 基线（CVPR21 多原型图传播）', purpose='在 40:60 广义设定下评测经典点云小样本基线 attMPTI-3D（全量 U 图标签传播 + 联合头保基类）。', changes=['attMPTI-3D伪标签(dec0)', '统一(B+N)联合头', '40% D_base交叉熵(0.5)'])
"

PIDS=()
run_pop () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/baselines/train_full_ptv3_s1.py" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --method pop_3d --layer dec0 --split-id 0 --joint-head --base-replay 0.5 \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --eval-every 500 --out-json "$OUT_PO/${NAME}.json" \
    > "$OUT_PO/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_att () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/baselines/train_full_ptv3_s1.py" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --method attmpti_3d --layer dec0 --split-id 0 \
    --pseudo-npz "$PSEUDO_ROOT/f${FOLD}_k${SHOT}/sp0/attmpti_3d.npz" \
    --joint-head --base-replay 0.5 \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --u-weight 0.5 --u-loss-mode pointwise --eval-every 500 \
    --out-json "$OUT_AT/${NAME}.json" \
    > "$OUT_AT/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_pop 0 0 1 sn20_f0_1s_s0_pop3d_gen
run_pop 1 1 1 sn20_f1_1s_s0_pop3d_gen
run_pop 2 0 5 sn20_f0_5s_s0_pop3d_gen
run_pop 3 1 5 sn20_f1_5s_s0_pop3d_gen

run_att 4 0 1 sn20_f0_1s_s0_attmpti_gen
run_att 5 1 1 sn20_f1_1s_s0_attmpti_gen
run_att 6 0 5 sn20_f0_5s_s0_attmpti_gen
run_att 7 1 5 sn20_f1_5s_s0_attmpti_gen

echo "LAUNCHED SN20_GEN_BASE2 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do wait "$pid" || FAIL=$((FAIL + 1)); done
echo "ALL_SN20_GEN_BASE2_8_DONE fail=$FAIL"
exit $FAIL
