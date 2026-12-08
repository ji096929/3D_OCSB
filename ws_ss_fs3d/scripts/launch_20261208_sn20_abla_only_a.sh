#!/usr/bin/env bash
# ScanNet-20 "Only +A (3D-OCSB)" Pure Single-Pass Ablation (8 GPUs, 100% identical train_full_ptv3_s1.py pipeline as SCOPE):
#   - GPU 0-3: Base + A  (dec0 layer ONLY, ZERO dec2, ZERO ELR, ZERO EMA refresh, ZERO schedule tweaks — vs SCOPE dec0: 23.33 / 34.34)
#   - GPU 4-7: Base + B + A (dec0_dec2 layer, ZERO ELR, ZERO EMA refresh, ZERO schedule tweaks — vs SCOPE dec0_dec2: 26.52 / 35.83)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
PSEUDO_OUT="$ROOT/data/scannet_pseudo_ocsb_clean"
OUT_A="$ROOT/exp/20261208_abla_sn20_base_plus_a_dec0_gen"
OUT_BA="$ROOT/exp/20261208_abla_sn20_base_plus_ba_dec02_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_A" "$OUT_BA" "$PSEUDO_OUT"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta('$OUT_A', title='ScanNet-20 只加 A 消融：Base + 3D-OCSB（单层 dec0，无刷新无 ELR）', purpose='与默认 SCOPE (dec0) 使用完全相同的单阶段训练脚本 train_full_ptv3_s1.py，仅将伪标签替换为纯 3D-OCSB，量化只加 A 的独立净增量。', changes=['单层dec0(无B)', '无ELR/无刷新/无调度改动(无C)', '仅替换为纯3D-OCSB离线伪标签(仅+A)'])
write_exp_meta('$OUT_BA', title='ScanNet-20 固定跨层只加 A 消融：Base + B + 3D-OCSB（dec0_dec2，无刷新无 ELR）', purpose='与同层 SCOPE (dec0_dec2) 使用完全相同的单阶段训练脚本 train_full_ptv3_s1.py，仅将伪标签替换为纯 3D-OCSB，量化固定特征层后只加 A 的独立净增量。', changes=['同层dec0_dec2(+B)', '无ELR/无刷新/无调度改动(无C)', '仅替换为纯3D-OCSB离线伪标签(+A)'])
"

echo "=== Exporting Step-0 Pure 3D-OCSB .npz for dec0 & dec0_dec2 on GPU 1 ==="
CUDA_VISIBLE_DEVICES=1 $PY -u "$REPO/ws_ss_fs3d/scripts/export_ocsb_clean_npz.py" --root "$ROOT" --out-dir "$PSEUDO_OUT"

PIDS=()
run_dec0 () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/baselines/train_full_ptv3_s1.py" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --pseudo-npz "$PSEUDO_OUT/dec0/f${FOLD}_k${SHOT}/sp0/ocsb_clean.npz" \
    --method ocsb_v1 --layer dec0 --split-id 0 --joint-head --base-replay 0.5 \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --eval-every 500 --out-json "$OUT_A/${NAME}.json" \
    > "$OUT_A/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_dec02 () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/baselines/train_full_ptv3_s1.py" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --pseudo-npz "$PSEUDO_OUT/dec0_dec2/f${FOLD}_k${SHOT}/sp0/ocsb_clean.npz" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --method ocsb_v1 --layer dec0_dec2 --split-id 0 --joint-head --base-replay 0.5 \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --eval-every 500 --out-json "$OUT_BA/${NAME}.json" \
    > "$OUT_BA/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_dec0  0 0 1 sn20_f0_1s_s0_base_plus_a_dec0_gen
run_dec0  1 1 1 sn20_f1_1s_s0_base_plus_a_dec0_gen
run_dec0  2 0 5 sn20_f0_5s_s0_base_plus_a_dec0_gen
run_dec0  3 1 5 sn20_f1_5s_s0_base_plus_a_dec0_gen

run_dec02 4 0 1 sn20_f0_1s_s0_base_plus_ba_dec02_gen
run_dec02 5 1 1 sn20_f1_1s_s0_base_plus_ba_dec02_gen
run_dec02 6 0 5 sn20_f0_5s_s0_base_plus_ba_dec02_gen
run_dec02 7 1 5 sn20_f1_5s_s0_base_plus_ba_dec02_gen

echo "LAUNCHED SN20_ABLA_ONLY_A 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_ABLA_ONLY_A_8_DONE fail=$FAIL"
exit $FAIL
