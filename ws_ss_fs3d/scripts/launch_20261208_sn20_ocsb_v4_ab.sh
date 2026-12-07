#!/usr/bin/env bash
# ScanNet-20 Pure-3D Generalized 3D-OCSB v4 A/B Wave (8 GPUs):
#   - GPU 0-3: 3D-OCSB v4-A (v2 clean novel-only U + Temporal Refresh 0.5*P0+0.5*P350 + 3D Omission-Free Base-Novel Composition in D_base)
#   - GPU 4-7: 3D-OCSB v4-B (v4-A + Class-Balanced Novel-Only U CE + Class-Balanced U Scene Sampling + U-Lovasz 0.25)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_A="$ROOT/exp/20261208_main_sn20_ocsb_v4a_gen"
OUT_B="$ROOT/exp/20261208_main_sn20_ocsb_v4b_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_A" "$OUT_B"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_A',
    title='ScanNet-20 纯 3D 广义 3D-OCSB v4-A（v2 干净新类 U + 时序后验稳定 + D_base 无遗漏基类新类复合场景）',
    purpose='保留 v2 无基类召回压制的仅新类 U 监督，叠加已验证有效的 Step-350 时序后验稳定与合法 D_base 复合场景混合（100% 干净 GT 基类 + 高度对齐支持集新类实例）。',
    changes=['100%纯3D零VLM', 'v2类内协方差度量+反事实桥接EM+单向3D邻接', 'Step-350时序后验稳定(0.5 P0+0.5 P350)', '40% D_base无遗漏基类-新类复合场景混合(--dbase-mix-sup)'],
)
write_exp_meta(
    '$OUT_B',
    title='ScanNet-20 纯 3D 广义 3D-OCSB v4-B（v4-A + 类均衡仅新类 U 监督 + 类均衡 U 采样 + U-Lovasz）',
    purpose='在 v4-A 基础上进一步将 U 监督升级为类均衡仅新类 CE、类均衡 U 采样与 U-Lovasz(0.25)，缓解大类掩盖尾部小新类问题。',
    changes=['继承v4-A全部机制', 'U分支类均衡仅新类CE(--u-balanced-ce)', '类均衡U场景采样(--cb-u-sample)', 'U-Lovasz(0.25)'],
)
"

PIDS=()
run_v4 () {
  local GPU=$1 FOLD=$2 SHOT=$3 OUTD=$4 NAME=$5 EXTRA=$6
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/engine/trainer.py" \
    --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0_dec2 --joint-head \
    --ocsb-v2 --temporal-refresh --dbase-mix-sup --dbase-mix-prob 0.75 --dbase-mix-weight 0.5 \
    --dbase-sp-pt "$ROOT/exp/scannet_prep/dbase_sp_f${FOLD}.pt" \
    --edge-dir "$ROOT/data/scannet_edges" --balanced-base \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --full-cache-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --u-weight 0.25 --bg-ratio-init 0.0 --bg-ratio-refresh 0.0 \
    --abs-prob-weight --base-replay 0.5 --focal-base-replay \
    --elr-weight 1.0 --risk-elr --orth-head 0.0 \
    --refresh-steps 350 --log-every 25 --eval-every 500 \
    $EXTRA \
    --out-json "$OUTD/${NAME}.json" \
    > "$OUTD/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_v4 0 0 1 "$OUT_A" sn20_f0_1s_s0_ocsb_v4a_gen "--decoupled-u-ce"
run_v4 1 1 1 "$OUT_A" sn20_f1_1s_s0_ocsb_v4a_gen "--decoupled-u-ce"
run_v4 2 0 5 "$OUT_A" sn20_f0_5s_s0_ocsb_v4a_gen "--decoupled-u-ce"
run_v4 3 1 5 "$OUT_A" sn20_f1_5s_s0_ocsb_v4a_gen "--decoupled-u-ce"

run_v4 4 0 1 "$OUT_B" sn20_f0_1s_s0_ocsb_v4b_gen "--u-balanced-ce --cb-u-sample --u-lovasz-w 0.25"
run_v4 5 1 1 "$OUT_B" sn20_f1_1s_s0_ocsb_v4b_gen "--u-balanced-ce --cb-u-sample --u-lovasz-w 0.25"
run_v4 6 0 5 "$OUT_B" sn20_f0_5s_s0_ocsb_v4b_gen "--u-balanced-ce --cb-u-sample --u-lovasz-w 0.25"
run_v4 7 1 5 "$OUT_B" sn20_f1_5s_s0_ocsb_v4b_gen "--u-balanced-ce --cb-u-sample --u-lovasz-w 0.25"

echo "LAUNCHED SN20_OCSB_V4_AB 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_OCSB_V4_AB_8_DONE fail=$FAIL"
exit $FAIL
