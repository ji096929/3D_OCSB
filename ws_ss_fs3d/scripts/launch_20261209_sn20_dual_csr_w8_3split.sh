#!/usr/bin/env bash
# ScanNet-20 3-Split Stability Closure Wave D8 (8 GPUs, strict 1,000 steps, frozen W4_PURE winner on Split 1 & Split 2):
#   - GPU 0-3: Frozen W4_PURE (150-step clean warmup + Step 150 & 550 p_soft+p_mm CSR) on Split 1
#   - GPU 4-7: Frozen W4_PURE (150-step clean warmup + Step 150 & 550 p_soft+p_mm CSR) on Split 2
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_S1="$ROOT/exp/20261209_main_sn20_dual_csr_w4_pure_sp1_gen"
OUT_S2="$ROOT/exp/20261209_main_sn20_dual_csr_w4_pure_sp2_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_S1" "$OUT_S2"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_S1',
    title='ScanNet-20 三划分稳定性验证：定型主线 W4_PURE（Split 1）',
    purpose='冻结 W4_PURE 全部超参与流程，在 Split 1 上复现 1-shot 与 5-shot 表现，与 Split 0/2 共同计算三划分均值与标准差。',
    changes=['冻结W4_PURE主线(150步热身+第150/550步p_soft+p_mm无阈值加权)', 'split_id=1'],
)
write_exp_meta(
    '$OUT_S2',
    title='ScanNet-20 三划分稳定性验证：定型主线 W4_PURE（Split 2）',
    purpose='冻结 W4_PURE 全部超参与流程，在 Split 2 上复现 1-shot 与 5-shot 表现，与 Split 0/1 共同计算三划分均值与标准差。',
    changes=['冻结W4_PURE主线(150步热身+第150/550步p_soft+p_mm无阈值加权)', 'split_id=2'],
)
"

PIDS=()
run_sp () {
  local GPU=$1 FOLD=$2 SHOT=$3 SP=$4 OUTD=$5 NAME=$6
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/baselines/train_full_ptv3_s1.py" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --dbase-sp-pt "$ROOT/exp/scannet_prep/dbase_sp_geoct_f${FOLD}.pt" \
    --full-sp-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --edge-dir "$ROOT/data/scannet_edges" \
    --method ocsb_v1 --layer dec0_dec2 --split-id "$SP" --joint-head --base-replay 0.5 \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --clean-warmup-steps 150 --u-ramp-steps 50 \
    --dual-csr-steps 150 550 --dual-csr-mode p_soft --export-csr-mode p_mm --dual-alpha-ctx 0.40 \
    --eval-every 500 --out-json "$OUTD/${NAME}.json" \
    > "$OUTD/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_sp 0 0 1 1 "$OUT_S1" sn20_f0_1s_s1_dual_csr_w4_pure_gen
run_sp 1 1 1 1 "$OUT_S1" sn20_f1_1s_s1_dual_csr_w4_pure_gen
run_sp 2 0 5 1 "$OUT_S1" sn20_f0_5s_s1_dual_csr_w4_pure_gen
run_sp 3 1 5 1 "$OUT_S1" sn20_f1_5s_s1_dual_csr_w4_pure_gen

run_sp 4 0 1 2 "$OUT_S2" sn20_f0_1s_s2_dual_csr_w4_pure_gen
run_sp 5 1 1 2 "$OUT_S2" sn20_f1_1s_s2_dual_csr_w4_pure_gen
run_sp 6 0 5 2 "$OUT_S2" sn20_f0_5s_s2_dual_csr_w4_pure_gen
run_sp 7 1 5 2 "$OUT_S2" sn20_f1_5s_s2_dual_csr_w4_pure_gen

echo "LAUNCHED SN20_DUAL_CSR_W8_3SPLIT 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_DUAL_CSR_W8_3SPLIT_8_DONE fail=$FAIL"
exit $FAIL
