#!/usr/bin/env bash
# ScanNet-20 Pure Online Queue 20-Class Symmetric Original OASB (Eq. 6-7) vs Exact No-Bridge Online Self-Training Control:
#   - Strict 1,000 steps, dec0_dec2, ZERO offline .npz, ZERO 150/550 restarts, ZERO 0.72/0.40 thresholds, ZERO whitening/EM, ZERO ELR/EMA/Focal
#   - GPU 0-3 (Arm A): --method online_sym_oasb (Clean D_base + S + U FIFO queue, 20-class symmetric Eq. 6-7)
#   - GPU 4-7 (Arm B): --method online_selftrain (100% identical warmup/ramp/superpoint/novel-only mask, ONLY Eq. 6-7 bridging turned off)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_SYM="$ROOT/exp/20261209_main_sn20_online_sym_oasb_gen"
OUT_ST="$ROOT/exp/20261209_abla_sn20_online_selftrain_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_SYM" "$OUT_ST"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_SYM',
    title='ScanNet-20 纯在线队列 20 类对称原版 OASB（式 6–7，零离线预处理与零固定阈值）',
    purpose='检验在完全去除离线白化、0.72/0.40 邻接阈值、两轮离线 EM、150/550 停训重刷及 ELR/EMA 的条件下，纯在线队列 20 类对称原版 OASB（干净 D_base 对称反桥接）在 1-shot 与 5-shot 上的真实广义表现与净增量。',
    changes=['零离线 .npz / 零白化 / 零 0.72_0.40 邻接 / 零 150_550 停训 / 零 ELR_EMA_Focal', '150 步干净热身 + 100 步爬坡', '每类对称 256 槽在线 FIFO 超点特征队列（基类仅干净 D_base，新类 64 干净 S + 192 高置信 U）', '全 20 类对称原版 OASB 式 (6)-(7) + 仅监督新类掩码'],
)
write_exp_meta(
    '$OUT_ST',
    title='ScanNet-20 严格对照：纯在线无桥接超点自训练（仅关闭式 6–7 桥接）',
    purpose='与在线 20 类对称原版 OASB 保持 100% 相同的 150 步热身、100 步爬坡、超点池化与仅监督新类掩码，仅关闭式 (6)-(7) 桥接，精确测出原版 OASB 式 (6)-(7) 自身的净增益。',
    changes=['100% 同调度、同超点池化、同仅监督新类掩码', '仅关闭全 20 类对称原版 OASB 式 (6)-(7) 桥接'],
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
    --clean-warmup-steps 150 --u-ramp-steps 100 \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --eval-every 500 --out-json "$OUTD/${NAME}.json" \
    > "$OUTD/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_arm 0 0 1 online_sym_oasb  "$OUT_SYM" sn20_f0_1s_s0_online_sym_oasb_gen
run_arm 1 1 1 online_sym_oasb  "$OUT_SYM" sn20_f1_1s_s0_online_sym_oasb_gen
run_arm 2 0 5 online_sym_oasb  "$OUT_SYM" sn20_f0_5s_s0_online_sym_oasb_gen
run_arm 3 1 5 online_sym_oasb  "$OUT_SYM" sn20_f1_5s_s0_online_sym_oasb_gen

run_arm 4 0 1 online_selftrain "$OUT_ST"  sn20_f0_1s_s0_online_selftrain_gen
run_arm 5 1 1 online_selftrain "$OUT_ST"  sn20_f1_1s_s0_online_selftrain_gen
run_arm 6 0 5 online_selftrain "$OUT_ST"  sn20_f0_5s_s0_online_selftrain_gen
run_arm 7 1 5 online_selftrain "$OUT_ST"  sn20_f1_5s_s0_online_selftrain_gen

echo "LAUNCHED SN20_ONLINE_SYM_OASB_W1 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_ONLINE_SYM_OASB_W1_8_DONE fail=$FAIL"
exit $FAIL
