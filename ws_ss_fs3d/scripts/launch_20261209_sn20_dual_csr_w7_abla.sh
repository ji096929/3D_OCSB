#!/usr/bin/env bash
# ScanNet-20 Clean Single-Variable Ablations on Frozen W4_PURE Winner Wave D7 (8 GPUs, strict 1,000 steps, dec0_dec2):
#   - GPU 0-3: W4_PURE w/o 3D Physical Adjacency (--dual-no-edges)
#   - GPU 4-7: Exact 150-step Warmup Pure OASB Control (No CSR, ocsb_nocsr_nogeo.npz + clean-warmup 150 + u-ramp 50)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
PSEUDO_CLEAN="$ROOT/data/scannet_pseudo_ocsb_clean/dec0_dec2"
OUT_NE="$ROOT/exp/20261209_abla_sn20_dual_csr_w7_noedges_gen"
OUT_NC="$ROOT/exp/20261209_abla_sn20_warm150_nocsr_w7_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_NE" "$OUT_NC"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_NE',
    title='ScanNet-20 消融：双状态 OASB+CSR 去除三维超点物理邻接（--dual-no-edges）',
    purpose='在完全一致的 W4_PURE 主线上仅关闭三维超点物理邻接恢复，单独度量三维物理邻接的净贡献。',
    changes=['同W4_PURE主线(150步热身+第150/550步p_soft+p_mm)', '仅关闭三维超点物理邻接(--dual-no-edges)'],
)
write_exp_meta(
    '$OUT_NC',
    title='ScanNet-20 对照：同 150 步热身纯 OASB（关闭 CSR，与 W4_PURE 精确配对）',
    purpose='采用与 W4_PURE 完全一致的 150 步干净热身与 50 步爬坡调度，仅关闭双状态无阈值 CSR，精确度量 CSR 净增益。',
    changes=['同150步热身+50步爬坡', '无CSR冻结OASB伪标签(ocsb_nocsr_nogeo.npz)', '总计严格1000步'],
)
"

PIDS=()
run_noedges () {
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
    --dual-csr-steps 150 550 --dual-csr-mode p_soft --export-csr-mode p_mm --dual-alpha-ctx 0.40 \
    --dual-no-edges \
    --eval-every 500 --out-json "$OUT_NE/${NAME}.json" \
    > "$OUT_NE/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_nocsr () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/baselines/train_full_ptv3_s1.py" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --pseudo-npz "$PSEUDO_CLEAN/f${FOLD}_k${SHOT}/sp0/ocsb_nocsr_nogeo.npz" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --method ocsb_v1 --layer dec0_dec2 --split-id 0 --joint-head --base-replay 0.5 \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --clean-warmup-steps 150 --u-ramp-steps 50 \
    --eval-every 500 --out-json "$OUT_NC/${NAME}.json" \
    > "$OUT_NC/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_noedges 0 0 1 sn20_f0_1s_s0_dual_csr_w7_noedges_gen
run_noedges 1 1 1 sn20_f1_1s_s0_dual_csr_w7_noedges_gen
run_noedges 2 0 5 sn20_f0_5s_s0_dual_csr_w7_noedges_gen
run_noedges 3 1 5 sn20_f1_5s_s0_dual_csr_w7_noedges_gen

run_nocsr 4 0 1 sn20_f0_1s_s0_warm150_nocsr_w7_gen
run_nocsr 5 1 1 sn20_f1_1s_s0_warm150_nocsr_w7_gen
run_nocsr 6 0 5 sn20_f0_5s_s0_warm150_nocsr_w7_gen
run_nocsr 7 1 5 sn20_f1_5s_s0_warm150_nocsr_w7_gen

echo "LAUNCHED SN20_DUAL_CSR_W7 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_DUAL_CSR_W7_8_DONE fail=$FAIL"
exit $FAIL
