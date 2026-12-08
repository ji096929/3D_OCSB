#!/usr/bin/env bash
# ScanNet-20 Clean Single-Pass Option-A Ablation Wave 2 (8 GPUs, alpha_geo=0.0, 100% identical train_full_ptv3_s1.py):
#   - GPU 0-3: Zero-Geo + No-Whitening (--no-whiten, isolates D_base within-class covariance whitening)
#   - GPU 4-7: Zero-Geo + OASB Only (--no-csr, keeps EM + 3D adjacency + positive-only mask, turns off CSR risk filter)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
PSEUDO_OUT="$ROOT/data/scannet_pseudo_ocsb_clean"
OUT_NW="$ROOT/exp/20261208_abla_sn20_s1_nowhiten_nogeo_gen"
OUT_NC="$ROOT/exp/20261208_abla_sn20_s1_oasb_nocsr_nogeo_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_NW" "$OUT_NC" "$PSEUDO_OUT"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta('$OUT_NW', title='ScanNet-20 单阶段零几何去白化消融（No-Whitening，dec0_dec2）', purpose='在零手工几何与单阶段统一训练引擎下关闭基类类内协方差白化，检验去掉白化后的真实微调影响。', changes=['单阶段统一底座(无ELR/无EMA刷新/无调度)', '零12维手工几何(alpha_geo=0)', '关闭基类类内协方差白化(--no-whiten)', '保留OASB桥接EM+3D邻接+CSR竞争风险'])
write_exp_meta('$OUT_NC', title='ScanNet-20 单阶段零几何去CSR消融（仅保留OASB，dec0_dec2）', purpose='在零手工几何与单阶段统一训练引擎下保留OASB桥接EM、三维物理邻接与正样本掩码，仅关闭CSR全竞类选桥风险过滤与加权，量化先OASB后CSR的逐步净增。', changes=['单阶段统一底座(无ELR/无EMA刷新/无调度)', '零12维手工几何(alpha_geo=0)', '保留OASB桥接EM+3D邻接+正样本掩码', '关闭CSR风险截断与加权(--no-csr)'])
"

echo "=== Exporting Single-Pass No-Whiten & OASB-NoCSR (Zero-Geo) .npz on GPU 1 ==="
CUDA_VISIBLE_DEVICES=1 $PY -u "$REPO/ws_ss_fs3d/scripts/export_ocsb_clean_npz.py" --root "$ROOT" --out-dir "$PSEUDO_OUT" --tag ocsb_nowhiten_nogeo --layers dec0_dec2 --splits 0 --alpha-geo 0.0 --alpha-ctx 0.40 --n-em-rounds 2 --no-whiten
CUDA_VISIBLE_DEVICES=1 $PY -u "$REPO/ws_ss_fs3d/scripts/export_ocsb_clean_npz.py" --root "$ROOT" --out-dir "$PSEUDO_OUT" --tag ocsb_nocsr_nogeo    --layers dec0_dec2 --splits 0 --alpha-geo 0.0 --alpha-ctx 0.40 --n-em-rounds 2 --no-csr

PIDS=()
run_s1 () {
  local GPU=$1 FOLD=$2 SHOT=$3 TAG=$4 OUTD=$5 NAME=$6
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/baselines/train_full_ptv3_s1.py" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --pseudo-npz "$PSEUDO_OUT/dec0_dec2/f${FOLD}_k${SHOT}/sp0/${TAG}.npz" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --method ocsb_v1 --layer dec0_dec2 --split-id 0 --joint-head --base-replay 0.5 \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --eval-every 500 --out-json "$OUTD/${NAME}.json" \
    > "$OUTD/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_s1 0 0 1 ocsb_nowhiten_nogeo "$OUT_NW" sn20_f0_1s_s0_s1_nowhiten_nogeo_gen
run_s1 1 1 1 ocsb_nowhiten_nogeo "$OUT_NW" sn20_f1_1s_s0_s1_nowhiten_nogeo_gen
run_s1 2 0 5 ocsb_nowhiten_nogeo "$OUT_NW" sn20_f0_5s_s0_s1_nowhiten_nogeo_gen
run_s1 3 1 5 ocsb_nowhiten_nogeo "$OUT_NW" sn20_f1_5s_s0_s1_nowhiten_nogeo_gen

run_s1 4 0 1 ocsb_nocsr_nogeo "$OUT_NC" sn20_f0_1s_s0_s1_oasb_nocsr_nogeo_gen
run_s1 5 1 1 ocsb_nocsr_nogeo "$OUT_NC" sn20_f1_1s_s0_s1_oasb_nocsr_nogeo_gen
run_s1 6 0 5 ocsb_nocsr_nogeo "$OUT_NC" sn20_f0_5s_s0_s1_oasb_nocsr_nogeo_gen
run_s1 7 1 5 ocsb_nocsr_nogeo "$OUT_NC" sn20_f1_5s_s0_s1_oasb_nocsr_nogeo_gen

echo "LAUNCHED SN20_S1_WAVE2 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_S1_WAVE2_8_DONE fail=$FAIL"
exit $FAIL
