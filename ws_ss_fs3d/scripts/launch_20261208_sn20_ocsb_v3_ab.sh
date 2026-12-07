#!/usr/bin/env bash
# ScanNet-20 Pure-3D Generalized 3D-OCSB v3 A/B Wave (8 GPUs):
#   - GPU 0-3: 3D-OCSB v3-A (Tri-Zone (B+N) Soft-Posterior Distillation + Temporal Posterior Stabilization + Class-Balanced U + U-Lovasz)
#   - GPU 4-7: 3D-OCSB v3-B (v3-A + D_base Lovasz 0.25 + EMA Joint Self-Distillation 0.25)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_A="$ROOT/exp/20261208_main_sn20_ocsb_v3a_gen"
OUT_B="$ROOT/exp/20261208_main_sn20_ocsb_v3b_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_A" "$OUT_B"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_A',
    title='ScanNet-20 纯 3D 广义 3D-OCSB v3-A（三区软后验蒸馏 + 时序后验稳定 + 类均衡 U 采样与 Lovasz）',
    purpose='将 3D-OCSB v2 的完整 (B+N) 校准后验按三区划分（核验新类 / 基类流形认证安全基类 / 遗漏留白区）接入类均衡软蒸馏，并用 0.5 Q_0 + 0.5 Q_350 稳定教师刷新。',
    changes=['100%纯3D零VLM', '无标注超点三区划分(Zone I/II/III)', '(B+N)类均衡软后验蒸馏+U-Lovasz(0.25)', 'Step-350时序后验稳定(0.5 Q0 + 0.5 Q350)', '类均衡U场景采样(--cb-u-sample)'],
)
write_exp_meta(
    '$OUT_B',
    title='ScanNet-20 纯 3D 广义 3D-OCSB v3-B（v3-A + D_base Lovasz 0.25 + EMA 联合自蒸馏 0.25）',
    purpose='在 v3-A 三区软后验主干上叠加合法 40% D_base Lovasz 损失与 Step-250 后 EMA 联合自蒸馏，检验对基类尾部 IoU 与新类稳定性的进一步增益。',
    changes=['继承v3-A全部机制', 'D_base Lovasz(0.25)强化稀疏基类IoU', 'Step-250后EMA联合自蒸馏(0.25)'],
)
"

PIDS=()
run_v3 () {
  local GPU=$1 FOLD=$2 SHOT=$3 OUTD=$4 NAME=$5 EXTRA=$6
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/engine/trainer.py" \
    --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0_dec2 --joint-head \
    --ocsb-v2 --ocsb-trizone --trizone-z2-conf 0.90 \
    --dbase-sp-pt "$ROOT/exp/scannet_prep/dbase_sp_f${FOLD}.pt" \
    --edge-dir "$ROOT/data/scannet_edges" --balanced-base \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --full-cache-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --u-weight 0.40 --u-lovasz-w 0.25 --cb-u-sample \
    --bg-ratio-init 0.0 --bg-ratio-refresh 0.0 \
    --base-replay 0.5 --focal-base-replay \
    --elr-weight 1.0 --risk-elr --orth-head 0.0 \
    --refresh-steps 350 --log-every 25 --eval-every 500 \
    $EXTRA \
    --out-json "$OUTD/${NAME}.json" \
    > "$OUTD/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_v3 0 0 1 "$OUT_A" sn20_f0_1s_s0_ocsb_v3a_gen ""
run_v3 1 1 1 "$OUT_A" sn20_f1_1s_s0_ocsb_v3a_gen ""
run_v3 2 0 5 "$OUT_A" sn20_f0_5s_s0_ocsb_v3a_gen ""
run_v3 3 1 5 "$OUT_A" sn20_f1_5s_s0_ocsb_v3a_gen ""

run_v3 4 0 1 "$OUT_B" sn20_f0_1s_s0_ocsb_v3b_gen "--base-lovasz 0.25 --ema-distill 0.25"
run_v3 5 1 1 "$OUT_B" sn20_f1_1s_s0_ocsb_v3b_gen "--base-lovasz 0.25 --ema-distill 0.25"
run_v3 6 0 5 "$OUT_B" sn20_f0_5s_s0_ocsb_v3b_gen "--base-lovasz 0.25 --ema-distill 0.25"
run_v3 7 1 5 "$OUT_B" sn20_f1_5s_s0_ocsb_v3b_gen "--base-lovasz 0.25 --ema-distill 0.25"

echo "LAUNCHED SN20_OCSB_V3_AB 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_OCSB_V3_AB_8_DONE fail=$FAIL"
exit $FAIL
