#!/usr/bin/env bash
# ScanNet-20 Single-Refresh Pruning & Warmup Sensitivity Wave D9 (8 GPUs, strict 1,000 steps, dec0_dec2, ZERO ELR/EMA/Focal/12d-geo):
#   - GPU 0-3: Single refresh at Step 150 ONLY (drops Step 550 completely! Compare directly to W4_PURE 150+550)
#   - GPU 4-7: Single refresh at Step 100 ONLY (warmup sensitivity: 100 vs 150 vs 300, single refresh only)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_150="$ROOT/exp/20261209_abla_sn20_dual_csr_w9_only150_gen"
OUT_100="$ROOT/exp/20261209_abla_sn20_dual_csr_w9_only100_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_150" "$OUT_100"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_150',
    title='ScanNet-20 精简验证：仅第 150 步单次桥梁核验（去除第 550 步二次刷新）',
    purpose='与 W4_PURE（150+550）完全保持一致，仅去除第 550 步二次刷新，检验单次核验能否在进一步减少超参与耗时下保持性能。',
    changes=['同W4_PURE主线', '去除第550步刷新，仅在第150步做一次无阈值桥梁加权核验'],
)
write_exp_meta(
    '$OUT_100',
    title='ScanNet-20 敏感性验证：仅第 100 步单次桥梁核验（热身步数 100 vs 150）',
    purpose='在单次桥梁核验配置下将热身步数缩至 100 步，检验性能对单一热身步数的敏感性。',
    changes=['前100步干净热身+50步平滑爬坡', '仅在第100步做一次无阈值桥梁加权核验'],
)
"

PIDS=()
run_one () {
  local GPU=$1 FOLD=$2 SHOT=$3 WSTEP=$4 OUTD=$5 NAME=$6
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/baselines/train_full_ptv3_s1.py" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --dbase-sp-pt "$ROOT/exp/scannet_prep/dbase_sp_geoct_f${FOLD}.pt" \
    --full-sp-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --edge-dir "$ROOT/data/scannet_edges" \
    --method ocsb_v1 --layer dec0_dec2 --split-id 0 --joint-head --base-replay 0.5 \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --clean-warmup-steps "$WSTEP" --u-ramp-steps 50 \
    --dual-csr-steps "$WSTEP" --dual-csr-mode p_soft --export-csr-mode p_mm --dual-alpha-ctx 0.40 \
    --eval-every 500 --out-json "$OUTD/${NAME}.json" \
    > "$OUTD/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_one 0 0 1 150 "$OUT_150" sn20_f0_1s_s0_dual_csr_w9_only150_gen
run_one 1 1 1 150 "$OUT_150" sn20_f1_1s_s0_dual_csr_w9_only150_gen
run_one 2 0 5 150 "$OUT_150" sn20_f0_5s_s0_dual_csr_w9_only150_gen
run_one 3 1 5 150 "$OUT_150" sn20_f1_5s_s0_dual_csr_w9_only150_gen

run_one 4 0 1 100 "$OUT_100" sn20_f0_1s_s0_dual_csr_w9_only100_gen
run_one 5 1 1 100 "$OUT_100" sn20_f1_1s_s0_dual_csr_w9_only100_gen
run_one 6 0 5 100 "$OUT_100" sn20_f0_5s_s0_dual_csr_w9_only100_gen
run_one 7 1 5 100 "$OUT_100" sn20_f1_5s_s0_dual_csr_w9_only100_gen

echo "LAUNCHED SN20_DUAL_CSR_W9 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_DUAL_CSR_W9_8_DONE fail=$FAIL"
exit $FAIL
