#!/usr/bin/env bash
# ScanNet-20 Pure-3D Generalized 3D-OCSB v5 A/B Wave (8 GPUs):
#   - GPU 0-3: 3D-OCSB v5-A (v2 + Temporal Refresh + Gentle Base-Novel Mix: prob=0.35, n=1, weight=0.20)
#   - GPU 4-7: 3D-OCSB v5-B (v5-A + Stage-1 Frozen Base Feature & Inter-Base KL Retention: --base-kd 0.50)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_A="$ROOT/exp/20261208_main_sn20_ocsb_v5a_gen"
OUT_B="$ROOT/exp/20261208_main_sn20_ocsb_v5b_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_A" "$OUT_B"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_A',
    title='ScanNet-20 纯 3D 广义 3D-OCSB v5-A（v2 + 时序后验稳定 + 温和 D_base 基类新类混合）',
    purpose='将 D_base 复合场景混合调至温和强度（prob=0.35, n=1, weight=0.20），既保留 v4-A 在 F1-1s/F0-5s 与 mIoU-B 上的显著增益，又避免高强度跨房间粘贴破坏语境依赖类。',
    changes=['100%纯3D零VLM', '3D-OCSB v2核心桥接', 'Step-350时序后验稳定', '温和D_base复合场景混合(prob=0.35, n=1, w=0.20)'],
)
write_exp_meta(
    '$OUT_B',
    title='ScanNet-20 纯 3D 广义 3D-OCSB v5-B（v5-A + Stage-1 基类特征流形与类间关系保真蒸馏）',
    purpose='在 v5-A 基础上叠加 Stage-1 冻结基类教师的特征余弦与类间 KL 保真项（--base-kd 0.50），进一步防止基类微漂移并同步抬升 mIoU-B 与 HM。',
    changes=['继承v5-A全部机制', 'Stage-1冻结基类特征余弦+类间KL保真蒸馏(--base-kd 0.50)'],
)
"

PIDS=()
run_v5 () {
  local GPU=$1 FOLD=$2 SHOT=$3 OUTD=$4 NAME=$5 EXTRA=$6
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/engine/trainer.py" \
    --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0_dec2 --joint-head \
    --ocsb-v2 --temporal-refresh --dbase-mix-sup --dbase-mix-prob 0.35 --dbase-mix-n 1 --dbase-mix-weight 0.20 \
    --dbase-sp-pt "$ROOT/exp/scannet_prep/dbase_sp_f${FOLD}.pt" \
    --edge-dir "$ROOT/data/scannet_edges" --balanced-base \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --full-cache-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --u-weight 0.25 --bg-ratio-init 0.0 --bg-ratio-refresh 0.0 \
    --abs-prob-weight --decoupled-u-ce --base-replay 0.5 --focal-base-replay \
    --elr-weight 1.0 --risk-elr --orth-head 0.0 \
    --refresh-steps 350 --log-every 25 --eval-every 500 \
    $EXTRA \
    --out-json "$OUTD/${NAME}.json" \
    > "$OUTD/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_v5 0 0 1 "$OUT_A" sn20_f0_1s_s0_ocsb_v5a_gen ""
run_v5 1 1 1 "$OUT_A" sn20_f1_1s_s0_ocsb_v5a_gen ""
run_v5 2 0 5 "$OUT_A" sn20_f0_5s_s0_ocsb_v5a_gen ""
run_v5 3 1 5 "$OUT_A" sn20_f1_5s_s0_ocsb_v5a_gen ""

run_v5 4 0 1 "$OUT_B" sn20_f0_1s_s0_ocsb_v5b_gen "--base-kd 0.50"
run_v5 5 1 1 "$OUT_B" sn20_f1_1s_s0_ocsb_v5b_gen "--base-kd 0.50"
run_v5 6 0 5 "$OUT_B" sn20_f0_5s_s0_ocsb_v5b_gen "--base-kd 0.50"
run_v5 7 1 5 "$OUT_B" sn20_f1_5s_s0_ocsb_v5b_gen "--base-kd 0.50"

echo "LAUNCHED SN20_OCSB_V5_AB 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_OCSB_V5_AB_8_DONE fail=$FAIL"
exit $FAIL
