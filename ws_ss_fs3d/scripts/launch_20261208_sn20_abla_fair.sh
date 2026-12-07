#!/usr/bin/env bash
# ScanNet-20 Same-Layer Fairness & Component Ablation Wave A1 (8 GPUs):
#   - GPU 0-3: Same-layer SCOPE (dec0_dec2) with unified (B+N) head + 40% D_base CE (0.5)
#   - GPU 4-7: Leave-One-Out 3D-OCSB v2 without Counterfactual Bridge EM & 3D Edges (--ocsb-v2 --no-bridge)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_SC="$ROOT/exp/20261208_base_sn20_scope_dec02_gen"
OUT_NE="$ROOT/exp/20261208_abla_sn20_ocsb_v2_noem_gen"
PSEUDO_ROOT="$ROOT/data/scannet_pseudo_dec0_dec2"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_SC" "$OUT_NE"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta('$OUT_SC', title='ScanNet-20 广义同层 SCOPE 基线（dec0_dec2 公平特征层对照）', purpose='将 SCOPE 同样置于 dec0_dec2 特征层并配统一 (B+N) 头与 D_base 监督，透明剥离特征层因素、单独度量 OCSB 净增益。', changes=['同层dec0_dec2特征', 'SCOPE伪标签(dec0_dec2)', '统一(B+N)联合头', '40% D_base交叉熵(0.5)'])
write_exp_meta('$OUT_NE', title='ScanNet-20 消融：3D-OCSB v2 去除反事实桥接 EM 与 3D 邻接（--no-bridge）', purpose='保留类内协方差度量、广义判别器与基类类均衡监督，仅关闭反事实桥接 EM 与单向 3D 邻接恢复，验证桥接 EM 主模块的独立贡献。', changes=['保留类内协方差度量+判别器', '关闭反事实桥接EM(n_em_rounds=0)与3D邻接'])
"

PIDS=()
run_scope02 () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/baselines/train_full_ptv3_s1.py" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --pseudo-npz "$PSEUDO_ROOT/f${FOLD}_k${SHOT}/sp0/scope_adapted.npz" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --method scope_adapted --layer dec0_dec2 --split-id 0 --joint-head --base-replay 0.5 \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --eval-every 500 --out-json "$OUT_SC/${NAME}.json" \
    > "$OUT_SC/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_noem () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/engine/trainer.py" \
    --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0_dec2 --joint-head \
    --ocsb-v2 --no-bridge --dbase-sp-pt "$ROOT/exp/scannet_prep/dbase_sp_f${FOLD}.pt" \
    --edge-dir "$ROOT/data/scannet_edges" --balanced-base \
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
    --out-json "$OUT_NE/${NAME}.json" \
    > "$OUT_NE/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_scope02 0 0 1 sn20_f0_1s_s0_scope_dec02_gen
run_scope02 1 1 1 sn20_f1_1s_s0_scope_dec02_gen
run_scope02 2 0 5 sn20_f0_5s_s0_scope_dec02_gen
run_scope02 3 1 5 sn20_f1_5s_s0_scope_dec02_gen

run_noem 4 0 1 sn20_f0_1s_s0_ocsb_v2_noem_gen
run_noem 5 1 1 sn20_f1_1s_s0_ocsb_v2_noem_gen
run_noem 6 0 5 sn20_f0_5s_s0_ocsb_v2_noem_gen
run_noem 7 1 5 sn20_f1_5s_s0_ocsb_v2_noem_gen

echo "LAUNCHED SN20_ABLA_FAIR 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_ABLA_FAIR_8_DONE fail=$FAIL"
exit $FAIL
