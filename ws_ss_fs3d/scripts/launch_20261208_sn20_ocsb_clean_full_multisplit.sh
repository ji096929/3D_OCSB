#!/usr/bin/env bash
# ScanNet-20 Frozen Clean Full Pure 3D-OCSB Multi-Split Stability Verification (8 GPUs: Split 1 on GPU 0-3, Split 2 on GPU 4-7):
#   100% identical to Split-0 frozen Clean Full Pure 3D-OCSB (ZERO Mix, ZERO Base-KD, ZERO extra knobs).
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUTD="$ROOT/exp/20261208_main_sn20_ocsb_clean_full_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUTD"
PIDS=()
run_sp () {
  local GPU=$1 FOLD=$2 SHOT=$3 SPLIT=$4
  local NAME="sn20_f${FOLD}_${SHOT}s_s${SPLIT}_ocsb_clean_full_gen"
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/engine/trainer.py" \
    --fold "$FOLD" --shot "$SHOT" --split-id "$SPLIT" --layer dec0_dec2 --joint-head \
    --ocsb-v2 --temporal-refresh \
    --ocsb-alpha-geo 0.30 --ocsb-alpha-ctx 0.40 --ocsb-bias-l2 0.20 --ocsb-full-csr --ocsb-proto-init \
    --sp-geo-pt "$ROOT/exp/scannet_prep/sp_geo_sn20.pt" \
    --dbase-sp-pt "$ROOT/exp/scannet_prep/dbase_sp_geoct_f${FOLD}.pt" \
    --edge-dir "$ROOT/data/scannet_edges" --balanced-base \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --full-cache-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --u-weight 0.55 --sup-weight-end 0.30 --refresh-steps 300 650 \
    --bg-ratio-init 0.0 --bg-ratio-refresh 0.0 \
    --abs-prob-weight --decoupled-u-ce --base-replay 0.5 --focal-base-replay \
    --elr-weight 1.0 --risk-elr --orth-head 0.0 \
    --log-every 25 --eval-every 500 \
    --out-json "$OUTD/${NAME}.json" \
    > "$OUTD/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_sp 0 0 1 1
run_sp 1 1 1 1
run_sp 2 0 5 1
run_sp 3 1 5 1

run_sp 4 0 1 2
run_sp 5 1 1 2
run_sp 6 0 5 2
run_sp 7 1 5 2

echo "LAUNCHED SN20_CLEAN_FULL_MULTISPLIT 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_CLEAN_FULL_MULTISPLIT_8_DONE fail=$FAIL"
exit $FAIL
