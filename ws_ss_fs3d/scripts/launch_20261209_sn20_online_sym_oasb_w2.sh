#!/usr/bin/env bash
# ScanNet-20 Pure Online Queue 20-Class Symmetric Original OASB v2 vs Exact No-Bridge Control:
#   - Strict 1,000 steps, dec0_dec2, ZERO offline .npz, ZERO 150/550 restarts, ZERO 0.72/0.40 thresholds, ZERO whitening/EM, ZERO ELR/EMA/Focal
#   - Two parameter-free fixes over v1:
#       (1) Symmetric q_B = q20 across all 20 classes (D_base / S / U) + Eq.(3)-(4) Omission-Aware lock on confident novel bridges
#       (2) Parameter-free online inverse-sqrt class volume damping sqrt(med/vol_c) applied IDENTICALLY to BOTH Arm A and Arm B
#   - GPU 0-3 (Arm A): --method online_sym_oasb --online-fg-damp
#   - GPU 4-7 (Arm B): --method online_selftrain --online-fg-damp (100% identical except Eq. 6-7 bridging turned off)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_SYM="$ROOT/exp/20261209_main_sn20_online_sym_oasb_v2_gen"
OUT_ST="$ROOT/exp/20261209_abla_sn20_online_selftrain_v2_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_SYM" "$OUT_ST"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_SYM',
    title='ScanNet-20 纯在线队列 20 类对称原版 OASB v2（全20类对称q20 + 遗漏锁定 + 在线体积均衡）',
    purpose='修复首轮 D_base 满权重 q_B=1.0 压制已学新类以及 Fold 0 地板体素挤占梯度两处问题，检验在零离线预处理、零固定阈值与零通用去噪技巧下 1-shot 与 5-shot 能否双双显著正增并逼近 30+/40+。',
    changes=['全20类（D_base/S/U）统一使用模型 q20 作为 q_B', '遵循式(3)-(4)保留已确认高置信新类桥梁不反悔', '无超参在线逆平方根类体积均衡 sqrt(med/vol_c)', '零离线 .npz / 零 0.72_0.40 阈值 / 零 150_550 停训 / 零 ELR_EMA'],
)
write_exp_meta(
    '$OUT_ST',
    title='ScanNet-20 严格对照 v2：纯在线无桥接超点自训练 + 同款在线类体积均衡',
    purpose='与在线 20 类对称原版 OASB v2 施加完全一致的在线类体积均衡与热身调度，仅关闭式(6)-(7)桥接，公平核验原版 OASB 在 1-shot 与 5-shot 上的净增益。',
    changes=['同款无超参在线逆平方根类体积均衡 sqrt(med/vol_c)', '仅关闭全20类对称原版 OASB 式(6)-(7)桥接'],
)
"

PIDS=()
run_arm () {
  local GPU=$1 FOLD=$2 SHOT=$3 METHOD=$4 OUTD=$5 NAME=$6
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/baselines/train_full_ptv3_s1.py" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --full-sp-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --method "$METHOD" --layer dec0_dec2 --split-id 0 --joint-head --base-replay 0.5 \
    --clean-warmup-steps 150 --u-ramp-steps 100 --online-fg-damp \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --eval-every 500 --out-json "$OUTD/${NAME}.json" \
    > "$OUTD/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_arm 0 0 1 online_sym_oasb  "$OUT_SYM" sn20_f0_1s_s0_online_sym_oasb_v2_gen
run_arm 1 1 1 online_sym_oasb  "$OUT_SYM" sn20_f1_1s_s0_online_sym_oasb_v2_gen
run_arm 2 0 5 online_sym_oasb  "$OUT_SYM" sn20_f0_5s_s0_online_sym_oasb_v2_gen
run_arm 3 1 5 online_sym_oasb  "$OUT_SYM" sn20_f1_5s_s0_online_sym_oasb_v2_gen

run_arm 4 0 1 online_selftrain "$OUT_ST"  sn20_f0_1s_s0_online_selftrain_v2_gen
run_arm 5 1 1 online_selftrain "$OUT_ST"  sn20_f1_1s_s0_online_selftrain_v2_gen
run_arm 6 0 5 online_selftrain "$OUT_ST"  sn20_f0_5s_s0_online_selftrain_v2_gen
run_arm 7 1 5 online_selftrain "$OUT_ST"  sn20_f1_5s_s0_online_selftrain_v2_gen

echo "LAUNCHED SN20_ONLINE_SYM_OASB_W2 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_ONLINE_SYM_OASB_W2_8_DONE fail=$FAIL"
exit $FAIL
