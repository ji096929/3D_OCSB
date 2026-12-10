#!/usr/bin/env bash
# Isolated 3D_ObjGFS Stage-1 Fine-Tuning Conversion Check (8 GPUs, strict 1,000 steps, dec0_dec2):
#   - ZERO instance.npy, ZERO 2D, ZERO ELR/EMA/Focal, ZERO 12d geo, ZERO 0.72/0.40 hardcoded edges
#   - GPU 0-3 (Arm A): Exact Same-Code FineSP Whitened 2-Round EM Control (finesp_em)
#   - GPU 4-7 (Arm B): Zero-Instance Pure-3D SemGeom_Ext_t65 Region-Level 2-Round EM (semgeom_t65_em)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_ObjGFS"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
PSEUDO="$ROOT/exp/obj_gfs_stage1_probe/pseudo_npz"
OUT_A="$ROOT/exp/obj_gfs_ft_finesp_ctrl"
OUT_B="$ROOT/exp/obj_gfs_ft_semgeom_t65"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$PSEUDO" "$OUT_A" "$OUT_B"

# Step 1: Export all 4 Split-0 settings in parallel across GPU 1-4 (~60s)
EPIDS=()
for cfg in "1 0 1" "2 1 1" "3 0 5" "4 1 5"; do
  set -- $cfg
  G=$1; F=$2; K=$3
  if [ ! -f "$PSEUDO/semgeom_t65_em_f${F}_k${K}.npz" ]; then
    CUDA_VISIBLE_DEVICES=$G $PY -u "$REPO/ws_ss_fs3d/obj_gfs/export_sem_region_pseudo.py" "$F" "$K" "$PSEUDO" \
      > "$PSEUDO/export_f${F}_k${K}.log" 2>&1 &
    EPIDS+=($!)
  fi
done
for p in "${EPIDS[@]}"; do wait "$p"; done
grep -h "^\[EXPORT" "$PSEUDO"/export_f*.log || true

# Step 2: 8-GPU strict 1,000-step PTv3 fine-tuning (GPU 0-3 Arm A FineSP, GPU 4-7 Arm B SemGeom_t65)
PIDS=()
run_arm () {
  local GPU=$1 FOLD=$2 SHOT=$3 TAG=$4 ODIR=$5
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/baselines/train_full_ptv3_s1.py" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --pseudo-npz "$PSEUDO/${TAG}_f${FOLD}_k${SHOT}.npz" \
    --method ocsb_v1 --layer dec0_dec2 --split-id 0 --joint-head --base-replay 0.5 \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --eval-every 500 --out-json "$ODIR/sn20_f${FOLD}_${SHOT}s_s0_${TAG}.json" \
    > "$ODIR/sn20_f${FOLD}_${SHOT}s_s0_${TAG}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_arm 0 0 1 finesp_em "$OUT_A"
run_arm 1 1 1 finesp_em "$OUT_A"
run_arm 2 0 5 finesp_em "$OUT_A"
run_arm 3 1 5 finesp_em "$OUT_A"

run_arm 4 0 1 semgeom_t65_em "$OUT_B"
run_arm 5 1 1 semgeom_t65_em "$OUT_B"
run_arm 6 0 5 semgeom_t65_em "$OUT_B"
run_arm 7 1 5 semgeom_t65_em "$OUT_B"

echo "LAUNCHED_OBJ_GFS_8GPU_PIDS: ${PIDS[*]}"
FAIL=0
for p in "${PIDS[@]}"; do
  wait "$p" || FAIL=$((FAIL + 1))
done
echo "ALL_OBJ_GFS_8GPU_DONE fail=$FAIL"
exit $FAIL
