#!/usr/bin/env bash
# ScanNet-20 Dual-State OASB + Parameter-Free CSR Wave D3 (8 GPUs, strict 1,000 steps, ZERO ELR/EMA/Focal/12d-geo/fg_damp):
#   - GPU 0-3 (Arm A): 150-step warmup + Step 150 CSR (p_soft+p_mm) + Step 550 Geometric Dual-State Consensus (sqrt(P_oasb*P_ad)) + conf_balanced CE (ZERO fg_damp!)
#   - GPU 4-7 (Arm B): Same conf_balanced CE + Step 150 & 550 CSR (p_soft+p_mm) WITHOUT Step-550 consensus (clean A/B test!)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_A="$ROOT/exp/20261209_main_sn20_dual_csr_w3_cb_geom_gen"
OUT_B="$ROOT/exp/20261209_abla_sn20_dual_csr_w3_cb_nocons_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_A" "$OUT_B"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_A',
    title='ScanNet-20 无超参双状态 OASB+CSR（置信度类均衡损失+第550步几何均值共识，零fg_damp）',
    purpose='使用无超参置信度加权类均衡交叉熵替代fg_damp消除floor/wall体积挤压，并在第550步采用几何均值双状态后验共识，兼顾1-shot与5-shot纯度和召回。',
    changes=['零手工几何/零ELR/零EMA/零Focal/零fg_damp', '无超参置信度类均衡损失(conf_balanced)', '前150步干净热身+第150/550步p_soft+p_mm', '第550步几何均值双状态共识(sqrt(P_oasb*P_ad))'],
)
write_exp_meta(
    '$OUT_B',
    title='ScanNet-20 对照：置信度类均衡损失+双状态CSR（无第550步几何共识，零fg_damp）',
    purpose='保持完全一致的150步热身与conf_balanced损失，关闭第550步几何共识，单独验证几何共识在1-shot与5-shot上的净增益。',
    changes=['同150步热身+conf_balanced+零fg_damp', '第150/550步仅使用冻结特征OASB+p_soft+p_mm'],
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
    --u-loss-mode conf_balanced \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --clean-warmup-steps 150 --u-ramp-steps 50 \
    --dual-csr-steps 150 550 --dual-csr-mode p_soft --export-csr-mode p_mm --dual-alpha-ctx 0.40 \
    --dual-no-fg-damp --dual-consensus-from-step "$CONS_STEP" --dual-consensus-mode geom \
    --eval-every 500 --out-json "$OUTD/${NAME}.json" \
    > "$OUTD/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_arm 0 0 1 "$OUT_A" sn20_f0_1s_s0_dual_csr_w3_cb_geom_gen   550
run_arm 1 1 1 "$OUT_A" sn20_f1_1s_s0_dual_csr_w3_cb_geom_gen   550
run_arm 2 0 5 "$OUT_A" sn20_f0_5s_s0_dual_csr_w3_cb_geom_gen   550
run_arm 3 1 5 "$OUT_A" sn20_f1_5s_s0_dual_csr_w3_cb_geom_gen   550

run_arm 4 0 1 "$OUT_B" sn20_f0_1s_s0_dual_csr_w3_cb_nocons_gen 0
run_arm 5 1 1 "$OUT_B" sn20_f1_1s_s0_dual_csr_w3_cb_nocons_gen 0
run_arm 6 0 5 "$OUT_B" sn20_f0_5s_s0_dual_csr_w3_cb_nocons_gen 0
run_arm 7 1 5 "$OUT_B" sn20_f1_5s_s0_dual_csr_w3_cb_nocons_gen 0

echo "LAUNCHED SN20_DUAL_CSR_W3 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_DUAL_CSR_W3_8_DONE fail=$FAIL"
exit $FAIL
