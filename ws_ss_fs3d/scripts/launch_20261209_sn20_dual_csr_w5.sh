#!/usr/bin/env bash
# ScanNet-20 Dual-Space OASB + Parameter-Free CSR Wave D5 (8 GPUs, strict 1,000 steps, standard pointwise CE, ZERO ELR/EMA/Focal/12d-geo):
#   - GPU 0-3 (dec0_dec2): 200-step clean warmup + Step 200 Frozen OASB+CSR (p_soft+p_mm) + Step 550 Dual-Space OASB+CSR (0.5*P_frz_csr + 0.5*P_ad_csr)
#   - GPU 4-7 (standard dec0 64-dim): Identical method on PTv3 default single-layer dec0 (64-dim), directly comparable to all 7 standard baselines!
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_02="$ROOT/exp/20261209_main_sn20_dual_space_csr_dec02_gen"
OUT_00="$ROOT/exp/20261209_main_sn20_dual_space_csr_dec0_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_02" "$OUT_00"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_02',
    title='ScanNet-20 双空间 OASB+无阈值 CSR（dec0_dec2，200步热身+第550步双空间白化桥接融合）',
    purpose='第200步在冻结特征空间用热身模型做无阈值加权桥接防1-shot过拟合；第550步在微调特征空间重跑白化桥接加权并与冻结桥接后验等权融合，突破5-shot线性上限。',
    changes=['零手工几何/零ELR/零EMA/零Focal', '前200步干净热身+50步平滑爬坡', '第200步冻结空间OASB+p_soft+p_mm', '第550步双空间OASB+p_soft+p_mm等权融合'],
)
write_exp_meta(
    '$OUT_00',
    title='ScanNet-20 双空间 OASB+无阈值 CSR（标准单层 dec0 64维公平主表对照）',
    purpose='将完全相同的双空间 OASB+CSR 置于 PTv3 默认末层 dec0（64维），与全部 7 个标准单层基线直接对齐比较。',
    changes=['标准单层dec0(64维)', '零手工几何/零ELR/零EMA/零Focal', '同200步热身+第200/550步双空间OASB+CSR'],
)
"

PIDS=()
run_job () {
  local GPU=$1 FOLD=$2 SHOT=$3 LAYER=$4 OUTD=$5 NAME=$6
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/baselines/train_full_ptv3_s1.py" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --dbase-sp-pt "$ROOT/exp/scannet_prep/dbase_sp_geoct_f${FOLD}.pt" \
    --full-sp-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --edge-dir "$ROOT/data/scannet_edges" \
    --method ocsb_v1 --layer "$LAYER" --split-id 0 --joint-head --base-replay 0.5 \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --clean-warmup-steps 200 --u-ramp-steps 50 \
    --dual-csr-steps 200 550 --dual-csr-mode p_soft --export-csr-mode p_mm --dual-alpha-ctx 0.40 \
    --dual-adapt-oasb-from-step 550 \
    --eval-every 500 --out-json "$OUTD/${NAME}.json" \
    > "$OUTD/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_job 0 0 1 dec0_dec2 "$OUT_02" sn20_f0_1s_s0_dual_space_csr_dec02_gen
run_job 1 1 1 dec0_dec2 "$OUT_02" sn20_f1_1s_s0_dual_space_csr_dec02_gen
run_job 2 0 5 dec0_dec2 "$OUT_02" sn20_f0_5s_s0_dual_space_csr_dec02_gen
run_job 3 1 5 dec0_dec2 "$OUT_02" sn20_f1_5s_s0_dual_space_csr_dec02_gen

run_job 4 0 1 dec0 "$OUT_00" sn20_f0_1s_s0_dual_space_csr_dec0_gen
run_job 5 1 1 dec0 "$OUT_00" sn20_f1_1s_s0_dual_space_csr_dec0_gen
run_job 6 0 5 dec0 "$OUT_00" sn20_f0_5s_s0_dual_space_csr_dec0_gen
run_job 7 1 5 dec0 "$OUT_00" sn20_f1_5s_s0_dual_space_csr_dec0_gen

echo "LAUNCHED SN20_DUAL_SPACE_W5 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_DUAL_SPACE_W5_8_DONE fail=$FAIL"
exit $FAIL
