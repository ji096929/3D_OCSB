#!/usr/bin/env bash
# ScanNet-20 Generalized Baselines & Leave-One-Out Controls (8 GPUs on jh170):
#   - GPU 0-3: Generalized SCOPE (dec0 default layer, unified B+N head initialized from Stage-1 seg_head, D_base CE 0.5)
#   - GPU 4-7: Pure-3D Generalized Leave-One-Out No-OCSB Control (--no-bridge, 100% identical to pure3d_gen except OASB+CSR OFF)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
PSEUDO_ROOT="$ROOT/data/scannet_pseudo_dec0"
OUT_SC="$ROOT/exp/20261207_base_sn20_scope_gen"
OUT_NB="$ROOT/exp/20261207_abla_sn20_pure3d_gen_nobridge"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_SC" "$OUT_NB" "$PSEUDO_ROOT"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_SC',
    title='ScanNet-20 广义 SCOPE 基线（dec0 默认层 + 联合分类头 + D_base 保基类）',
    purpose='在完全相同的 40:60 广义协议与 1000 步预算下，评测公平保基类的广义 SCOPE 基线（Stage-1 线性基类头初始化 + 0.5 D_base 交叉熵）的 mIoU-B / mIoU-N / mIoU-A / HM。',
    changes=['SCOPE伪标签(dec0)', '统一(B+N)联合分类头', 'Stage-1 seg_head基类初始化', '40% D_base交叉熵保基类(0.5)'],
)
write_exp_meta(
    '$OUT_NB',
    title='ScanNet-20 纯 3D 广义无 OCSB 留一对照（--no-bridge）',
    purpose='与 pure3d_gen 保持 100% 相同配置（dec0_dec2、P10、联合头、D_base分解Focal、自适应抗噪、350步刷新），仅关闭 OASB+CSR 桥接，精确度量 OCSB 在广义口径下的留一净增益。',
    changes=['关闭OASB+CSR桥接(--no-bridge)', '直接使用初始(B+N)原型预测作U前景伪标签', '其余配置与pure3d_gen完全一致'],
)
"

# Step 0: Mine local dec0 SCOPE pseudo-labels (split 0) in parallel if not already present locally
MINE_PIDS=()
mine_if_needed () {
  local GPU=$1 FOLD=$2 SHOT=$3
  local ODIR="$PSEUDO_ROOT/f${FOLD}_k${SHOT}"
  if [ ! -f "$ODIR/sp0/scope_adapted.npz" ]; then
    CUDA_VISIBLE_DEVICES=$GPU $PY -u "$REPO/ws_ss_fs3d/baselines/mine_u_pseudo_s1.py" \
      --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
      --cache-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
      --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
      --edge-dir "$ROOT/data/scannet_edges" \
      --out-dir "$ODIR" --layer dec0 --splits 0 --only-scope \
      > "$OUT_SC/mine_f${FOLD}_k${SHOT}.log" 2>&1 &
    MINE_PIDS+=($!)
  fi
}
mine_if_needed 0 0 1
mine_if_needed 1 1 1
mine_if_needed 2 0 5
mine_if_needed 3 1 5
if [ ${#MINE_PIDS[@]} -gt 0 ]; then
  echo "MINING LOCAL SCANNET PSEUDO BANKS (4 parallel): ${MINE_PIDS[*]}"
  for pid in "${MINE_PIDS[@]}"; do
    wait "$pid"
  done
  echo "MINING DONE"
fi

PIDS=()
run_scope () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/baselines/train_full_ptv3_s1.py" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --method scope_adapted --layer dec0 --split-id 0 \
    --pseudo-npz "$PSEUDO_ROOT/f${FOLD}_k${SHOT}/sp0/scope_adapted.npz" \
    --joint-head --base-replay 0.5 \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --u-weight 0.5 --u-loss-mode pointwise --eval-every 500 \
    --out-json "$OUT_SC/${NAME}.json" \
    > "$OUT_SC/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_nobridge () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/engine/trainer.py" \
    --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0_dec2 --joint-head --no-bridge \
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
    --out-json "$OUT_NB/${NAME}.json" \
    > "$OUT_NB/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_scope 0 0 1 sn20_f0_1s_s0_scope_gen
run_scope 1 1 1 sn20_f1_1s_s0_scope_gen
run_scope 2 0 5 sn20_f0_5s_s0_scope_gen
run_scope 3 1 5 sn20_f1_5s_s0_scope_gen

run_nobridge 4 0 1 sn20_f0_1s_s0_pure3d_gen_nobridge
run_nobridge 5 1 1 sn20_f1_1s_s0_pure3d_gen_nobridge
run_nobridge 6 0 5 sn20_f0_5s_s0_pure3d_gen_nobridge
run_nobridge 7 1 5 sn20_f1_5s_s0_pure3d_gen_nobridge

echo "LAUNCHED SN20_GEN_CONTROLS 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_GEN_CONTROLS_8_DONE fail=$FAIL"
exit $FAIL
