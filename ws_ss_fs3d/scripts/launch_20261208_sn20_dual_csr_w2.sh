#!/usr/bin/env bash
# ScanNet-20 Dual-State OASB + Parameter-Free CSR Wave D2 (8 GPUs, strict 1,000 steps, ZERO ELR/EMA/Focal/12d-geo/fg_damp):
#   - GPU 0-3 (Arm A): 150-step clean warmup + Step 150 CSR (p_soft+p_mm) + Step 550 CSR with Dual-State Posterior Consensus (0.5*P_oasb + 0.5*P_ad), NO fg_damp
#   - GPU 4-7 (Arm B): 150-step clean warmup + Step 150 & 550 CSR (p_soft+p_mm) WITHOUT Step-550 P_ad consensus, NO fg_damp (clean A/B ablation)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_A="$ROOT/exp/20261208_main_sn20_dual_csr_w2_cons_gen"
OUT_B="$ROOT/exp/20261208_abla_sn20_dual_csr_w2_nocons_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_A" "$OUT_B"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_A',
    title='ScanNet-20 精简双状态 OASB+CSR（150步热身+第550步双状态后验融合，去fg_damp）',
    purpose='缩短干净热身至150步、移除体积衰减启发项fg_damp，并在第550步二次重评估引入无超参双状态后验均值融合，同时提升1-shot与5-shot性能。',
    changes=['零手工几何/零ELR/零EMA/零Focal/去fg_damp', '前150步干净热身+50步平滑爬坡', '第150步p_soft+p_mm重评估', '第550步p_soft+p_mm叠加双状态后验融合(0.5*P_oasb+0.5*P_ad)'],
)
write_exp_meta(
    '$OUT_B',
    title='ScanNet-20 对照：150步热身+去fg_damp（无第550步双状态后验融合）',
    purpose='与带后验融合版本保持完全一致的150步热身与去fg_damp设置，单独检验第550步双状态后验融合的净贡献。',
    changes=['同150步热身+去fg_damp', '第150和550步仅使用冻结特征OASB+p_soft+p_mm', '不启用第550步P_ad后验融合'],
)
"

PIDS=()
run_arm () {
  local GPU=$1 FOLD=$2 SHOT=$3 OUTD=$4 NAME=$5 CONS_STEP=$6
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
    --clean-warmup-steps 150 --u-ramp-steps 50 \
    --dual-csr-steps 150 550 --dual-csr-mode p_soft --export-csr-mode p_mm --dual-alpha-ctx 0.40 \
    --dual-no-fg-damp --dual-consensus-from-step "$CONS_STEP" \
    --eval-every 500 --out-json "$OUTD/${NAME}.json" \
    > "$OUTD/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_arm 0 0 1 "$OUT_A" sn20_f0_1s_s0_dual_csr_w2_cons_gen   550
run_arm 1 1 1 "$OUT_A" sn20_f1_1s_s0_dual_csr_w2_cons_gen   550
run_arm 2 0 5 "$OUT_A" sn20_f0_5s_s0_dual_csr_w2_cons_gen   550
run_arm 3 1 5 "$OUT_A" sn20_f1_5s_s0_dual_csr_w2_cons_gen   550

run_arm 4 0 1 "$OUT_B" sn20_f0_1s_s0_dual_csr_w2_nocons_gen 0
run_arm 5 1 1 "$OUT_B" sn20_f1_1s_s0_dual_csr_w2_nocons_gen 0
run_arm 6 0 5 "$OUT_B" sn20_f0_5s_s0_dual_csr_w2_nocons_gen 0
run_arm 7 1 5 "$OUT_B" sn20_f1_5s_s0_dual_csr_w2_nocons_gen 0

echo "LAUNCHED SN20_DUAL_CSR_W2 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_DUAL_CSR_W2_8_DONE fail=$FAIL"
exit $FAIL
