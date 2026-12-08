#!/usr/bin/env bash
# ScanNet-20 Reviewer-Proof Warmup Baseline & Hyperparameter Pruning Wave D6 (8 GPUs, strict 1,000 steps, dec0_dec2):
#   - GPU 0-3: SCOPE (dec0_dec2) + Identical 150-step Clean Warmup (proves gains do NOT come from warmup alone!)
#   - GPU 4-7: W4_PURE with alpha_ctx=0.0 (end-to-end test of pruning the 1-hop context weight hyperparameter!)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
PSEUDO_SCOPE="$ROOT/data/scannet_pseudo_dec0_dec2"
OUT_SC="$ROOT/exp/20261209_base_sn20_scope_dec02_warm150_gen"
OUT_C0="$ROOT/exp/20261209_abla_sn20_dual_csr_w6_noctx_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_SC" "$OUT_C0"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_SC',
    title='ScanNet-20 公平对照：同层 SCOPE + 150步干净热身（dec0_dec2）',
    purpose='给最强基线 SCOPE 施加完全一致的 150 步干净热身与 50 步爬坡调度，验证增益来自双状态桥接与加权机制而非单纯热身调度。',
    changes=['同层dec0_dec2特征', 'SCOPE伪标签', '完全一致的150步干净热身+50步爬坡', '总计严格1000步'],
)
write_exp_meta(
    '$OUT_C0',
    title='ScanNet-20 精简验证：双状态 OASB+CSR 去除一阶邻域聚合超参（alpha_ctx=0.0）',
    purpose='在完全一致的 150 步热身双状态 OASB+CSR 主线上彻底去掉邻域特征拼接超参 alpha_ctx，检验能否在进一步精简超参的同时保持性能。',
    changes=['零手工几何/零ELR/零EMA/零Focal', '去除alpha_ctx(设为0.0)', '150步干净热身+第150/550步p_soft+p_mm无阈值加权'],
)
"

PIDS=()
run_scope () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/baselines/train_full_ptv3_s1.py" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --pseudo-npz "$PSEUDO_SCOPE/f${FOLD}_k${SHOT}/sp0/scope_adapted.npz" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --method scope_adapted --layer dec0_dec2 --split-id 0 --joint-head --base-replay 0.5 \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --clean-warmup-steps 150 --u-ramp-steps 50 \
    --eval-every 500 --out-json "$OUT_SC/${NAME}.json" \
    > "$OUT_SC/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_noctx () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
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
    --dual-csr-steps 150 550 --dual-csr-mode p_soft --export-csr-mode p_mm --dual-alpha-ctx 0.0 \
    --eval-every 500 --out-json "$OUT_C0/${NAME}.json" \
    > "$OUT_C0/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_scope 0 0 1 sn20_f0_1s_s0_scope_dec02_warm150_gen
run_scope 1 1 1 sn20_f1_1s_s0_scope_dec02_warm150_gen
run_scope 2 0 5 sn20_f0_5s_s0_scope_dec02_warm150_gen
run_scope 3 1 5 sn20_f1_5s_s0_scope_dec02_warm150_gen

run_noctx 4 0 1 sn20_f0_1s_s0_dual_csr_w6_noctx_gen
run_noctx 5 1 1 sn20_f1_1s_s0_dual_csr_w6_noctx_gen
run_noctx 6 0 5 sn20_f0_5s_s0_dual_csr_w6_noctx_gen
run_noctx 7 1 5 sn20_f1_5s_s0_dual_csr_w6_noctx_gen

echo "LAUNCHED SN20_DUAL_CSR_W6 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_DUAL_CSR_W6_8_DONE fail=$FAIL"
exit $FAIL
