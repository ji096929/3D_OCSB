#!/usr/bin/env bash
# ScanNet-20 Dual-State OASB + Parameter-Free CSR Wave D1 (8 GPUs, strict 1,000 steps, ZERO ELR/EMA/Focal/12d-geo):
#   - GPU 0-3: Dual-State OASB + Parameter-Free CSR (300 clean warmup + Step 300 & 650 p_soft + p_mm refresh)
#   - GPU 4-7: Identical 300+700 Clean Warmup Pure OASB Control (NO CSR, frozen ocsb_nocsr_nogeo.npz)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
PSEUDO_CLEAN="$ROOT/data/scannet_pseudo_ocsb_clean/dec0_dec2"
OUT_CSR="$ROOT/exp/20261208_main_sn20_dual_csr_w1_gen"
OUT_CTL="$ROOT/exp/20261208_abla_sn20_warm300_nocsr_w1_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_CSR" "$OUT_CTL"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_CSR',
    title='ScanNet-20 双状态 OASB+无阈值置信度加权 CSR（300步热身+第300/650步重评估，零手工几何）',
    purpose='在严格相同的 1000 步微调预算下，先用干净标注热身 300 步，再用热身模型以无阈值相对权重对冻结特征 OASB 候选桥梁加权并重训，验证 CSR 净增益。',
    changes=['零手工几何/零ELR/零EMA/零Focal', '前300步干净S+D_base热身', '第300和650步执行冻结空间OASB与无阈值置信度加权(p_soft+p_mm)', '总计严格1000步'],
)
write_exp_meta(
    '$OUT_CTL',
    title='ScanNet-20 对照：同300步热身纯 OASB（关闭 CSR，零手工几何）',
    purpose='与双状态 CSR 保持完全一致的 300+700 步微调调度与超参，仅关闭 CSR 加权与重评估，单独度量 CSR 的净提升。',
    changes=['同300步干净热身+700步无标注微调', '使用无CSR的冻结OASB伪标签(ocsb_nocsr_nogeo.npz)', '总计严格1000步'],
)
"

PIDS=()
run_csr () {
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
    --clean-warmup-steps 300 --u-ramp-steps 100 \
    --dual-csr-steps 300 650 --dual-csr-mode p_soft --export-csr-mode p_mm --dual-alpha-ctx 0.40 \
    --eval-every 300 --out-json "$OUT_CSR/${NAME}.json" \
    > "$OUT_CSR/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_ctl () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/baselines/train_full_ptv3_s1.py" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --pseudo-npz "$PSEUDO_CLEAN/f${FOLD}_k${SHOT}/sp0/ocsb_nocsr_nogeo.npz" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --method ocsb_v1 --layer dec0_dec2 --split-id 0 --joint-head --base-replay 0.5 \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --clean-warmup-steps 300 --u-ramp-steps 100 \
    --eval-every 300 --out-json "$OUT_CTL/${NAME}.json" \
    > "$OUT_CTL/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_csr 0 0 1 sn20_f0_1s_s0_dual_csr_w1_gen
run_csr 1 1 1 sn20_f1_1s_s0_dual_csr_w1_gen
run_csr 2 0 5 sn20_f0_5s_s0_dual_csr_w1_gen
run_csr 3 1 5 sn20_f1_5s_s0_dual_csr_w1_gen

run_ctl 4 0 1 sn20_f0_1s_s0_warm300_nocsr_w1_gen
run_ctl 5 1 1 sn20_f1_1s_s0_warm300_nocsr_w1_gen
run_ctl 6 0 5 sn20_f0_5s_s0_warm300_nocsr_w1_gen
run_ctl 7 1 5 sn20_f1_5s_s0_warm300_nocsr_w1_gen

echo "LAUNCHED SN20_DUAL_CSR_W1 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_DUAL_CSR_W1_8_DONE fail=$FAIL"
exit $FAIL
