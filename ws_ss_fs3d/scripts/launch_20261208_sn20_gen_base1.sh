#!/usr/bin/env bash
# ScanNet-20 Generalized Baselines Wave 1 (8 GPUs): S-only (GPU 0-3) + PIFS (GPU 4-7)
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_SO="$ROOT/exp/20261208_base_sn20_sonly_gen"
OUT_PI="$ROOT/exp/20261208_base_sn20_pifs_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_SO" "$OUT_PI"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta('$OUT_SO', title='ScanNet-20 广义 S-only 下界（无 U，D_base 保基类）', purpose='测量不使用无标注池 U、仅靠支持集与 D_base 基类监督时的广义下界指标。', changes=['仅支持集S', '统一(B+N)联合头', '40% D_base交叉熵保基类(0.5)'])
write_exp_meta('$OUT_PI', title='ScanNet-20 广义 PIFS 基线（CVPR21 原型蒸馏）', purpose='复现经典广义小样本分割基线 PIFS（余弦联合头 + 冻结第一阶段教师基类知识蒸馏），建立广义主表对比。', changes=['PIFS基类原型知识蒸馏(KL)', '统一(B+N)余弦联合头', '40% D_base交叉熵(0.5)'])
"

PIDS=()
run_b () {
  local GPU=$1 FOLD=$2 SHOT=$3 METHOD=$4 OUTD=$5 NAME=$6
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/baselines/train_full_ptv3_s1.py" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --method "$METHOD" --layer dec0 --split-id 0 --joint-head --base-replay 0.5 \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --eval-every 500 --out-json "$OUTD/${NAME}.json" \
    > "$OUTD/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_b 0 0 1 s_only "$OUT_SO" sn20_f0_1s_s0_sonly_gen
run_b 1 1 1 s_only "$OUT_SO" sn20_f1_1s_s0_sonly_gen
run_b 2 0 5 s_only "$OUT_SO" sn20_f0_5s_s0_sonly_gen
run_b 3 1 5 s_only "$OUT_SO" sn20_f1_5s_s0_sonly_gen

run_b 4 0 1 pifs "$OUT_PI" sn20_f0_1s_s0_pifs_gen
run_b 5 1 1 pifs "$OUT_PI" sn20_f1_1s_s0_pifs_gen
run_b 6 0 5 pifs "$OUT_PI" sn20_f0_5s_s0_pifs_gen
run_b 7 1 5 pifs "$OUT_PI" sn20_f1_5s_s0_pifs_gen

echo "LAUNCHED SN20_GEN_BASE1 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do wait "$pid" || FAIL=$((FAIL + 1)); done
echo "ALL_SN20_GEN_BASE1_8_DONE fail=$FAIL"
exit $FAIL
