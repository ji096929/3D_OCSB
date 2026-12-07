#!/usr/bin/env bash
# ScanNet-20 Pure-3D Generalized 3D-OCSB v5-B Multi-Split Verification Wave R1 (8 GPUs):
#   - GPU 0-3: Split 1 (F0/F1 x 1s/5s) of frozen 3D-OCSB v5-B
#   - GPU 4-7: Split 2 (F0/F1 x 1s/5s) of frozen 3D-OCSB v5-B
# Combined with Split 0 (20261208_main_sn20_ocsb_v5b_gen), provides full 3-split mean +/- std!
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_S1="$ROOT/exp/20261208_main_sn20_ocsb_v5b_sp1_gen"
OUT_S2="$ROOT/exp/20261208_main_sn20_ocsb_v5b_sp2_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_S1" "$OUT_S2"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta('$OUT_S1', title='ScanNet-20 纯 3D 广义 3D-OCSB v5-B（Split 1 多划分稳定性复核）', purpose='使用与 Split 0 完全冻结一致的 3D-OCSB v5-B 配置验证 Split 1，补齐 3-split 均值与标准差。', changes=['完全冻结3D-OCSB v5-B配置', 'split_id=1'])
write_exp_meta('$OUT_S2', title='ScanNet-20 纯 3D 广义 3D-OCSB v5-B（Split 2 多划分稳定性复核）', purpose='使用与 Split 0 完全冻结一致的 3D-OCSB v5-B 配置验证 Split 2，补齐 3-split 均值与标准差。', changes=['完全冻结3D-OCSB v5-B配置', 'split_id=2'])
"

PIDS=()
run_sp () {
  local GPU=$1 FOLD=$2 SHOT=$3 SPID=$4 OUTD=$5 NAME=$6
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/engine/trainer.py" \
    --fold "$FOLD" --shot "$SHOT" --split-id "$SPID" --layer dec0_dec2 --joint-head \
    --ocsb-v2 --temporal-refresh --dbase-mix-sup --dbase-mix-prob 0.35 --dbase-mix-n 1 --dbase-mix-weight 0.20 --base-kd 0.50 \
    --dbase-sp-pt "$ROOT/exp/scannet_prep/dbase_sp_f${FOLD}.pt" \
    --edge-dir "$ROOT/data/scannet_edges" --balanced-base \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --full-cache-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --u-weight 0.25 --bg-ratio-init 0.0 --bg-ratio-refresh 0.0 \
    --abs-prob-weight --decoupled-u-ce --base-replay 0.5 --focal-base-replay \
    --elr-weight 1.0 --risk-elr --orth-head 0.0 \
    --refresh-steps 350 --log-every 25 --eval-every 500 \
    --out-json "$OUTD/${NAME}.json" \
    > "$OUTD/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_sp 0 0 1 1 "$OUT_S1" sn20_f0_1s_s1_ocsb_v5b_gen
run_sp 1 1 1 1 "$OUT_S1" sn20_f1_1s_s1_ocsb_v5b_gen
run_sp 2 0 5 1 "$OUT_S1" sn20_f0_5s_s1_ocsb_v5b_gen
run_sp 3 1 5 1 "$OUT_S1" sn20_f1_5s_s1_ocsb_v5b_gen

run_sp 4 0 1 2 "$OUT_S2" sn20_f0_1s_s2_ocsb_v5b_gen
run_sp 5 1 1 2 "$OUT_S2" sn20_f1_1s_s2_ocsb_v5b_gen
run_sp 6 0 5 2 "$OUT_S2" sn20_f0_5s_s2_ocsb_v5b_gen
run_sp 7 1 5 2 "$OUT_S2" sn20_f1_5s_s2_ocsb_v5b_gen

echo "LAUNCHED SN20_OCSB_V5B_MULTISPLIT 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_OCSB_V5B_MULTISPLIT_8_DONE fail=$FAIL"
exit $FAIL
