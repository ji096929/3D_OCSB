#!/usr/bin/env bash
# ScanNet-20 100% Pure-3D Generalized Context-Geo 3D-OCSB v6 Wave (8 GPUs, ZERO Mix, ZERO Base-KD!):
#   - GPU 0-3: Pure 3D-OCSB v6-S (Exact v2 training schedule u=0.25, refresh=350; ONLY upgrading bridging to Context-Geo-OCSB + BiasL2 + FullCSR + Temporal Refresh)
#   - GPU 4-7: Pure 3D-OCSB v6-U (Same Pure Context-Geo-OCSB + Unleashed U schedule: u=0.55, sup_end=0.30, 2-round temporal refresh [300, 650])
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_S="$ROOT/exp/20261208_main_sn20_pure_ocsb_v6s_gen"
OUT_U="$ROOT/exp/20261208_main_sn20_pure_ocsb_v6u_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_S" "$OUT_U"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_S',
    title='ScanNet-20 纯主线 Context-Geo 3D-OCSB v6-S（零Mix、零Base-KD，同v2保守调度）',
    purpose='100% 回归纯 OCSB 主线，在 v2 基础上升级 3D 物理几何与 1 跳邻域语境感知反事实桥接（Context-Geo-OCSB + BiasL2 + FullCSR + 时序刷新），检验相对 v2 与无 OCSB 的纯桥接净增。',
    changes=['100%纯OCSB主线(零Mix/零Base-KD)', '12维3D物理超点几何(alpha_geo=0.30)', '1跳3D物理邻域语境(alpha_ctx=0.40)', '判别器偏置正则(0.20)+全竞类反事实筛桥', 'Step-350时序后验稳定刷新'],
)
write_exp_meta(
    '$OUT_U',
    title='ScanNet-20 纯主线 Context-Geo 3D-OCSB v6-U（零Mix、零Base-KD，释放U权重与双轮刷新）',
    purpose='在完全相同的纯 Context-Geo-OCSB 桥接下提高 U 分支权重(0.55)、衰减支持集过拟合(1.0->0.30)并做 [300, 650] 双轮时序刷新，打通离线高质量伪标签向全骨干权重的转化。',
    changes=['100%纯OCSB主线(零Mix/零Base-KD)', 'Context-Geo-OCSB+BiasL2+FullCSR', 'u_weight=0.55+sup_weight_end=0.30', '双轮时序稳定刷新[300, 650]'],
)
"

PIDS=()
run_v6 () {
  local GPU=$1 FOLD=$2 SHOT=$3 OUTD=$4 NAME=$5 EXTRA=$6
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/engine/trainer.py" \
    --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0_dec2 --joint-head \
    --ocsb-v2 --temporal-refresh \
    --ocsb-alpha-geo 0.30 --ocsb-alpha-ctx 0.40 --ocsb-bias-l2 0.20 --ocsb-full-csr \
    --sp-geo-pt "$ROOT/exp/scannet_prep/sp_geo_sn20.pt" \
    --dbase-sp-pt "$ROOT/exp/scannet_prep/dbase_sp_geoct_f${FOLD}.pt" \
    --edge-dir "$ROOT/data/scannet_edges" --balanced-base \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --full-cache-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --bg-ratio-init 0.0 --bg-ratio-refresh 0.0 \
    --abs-prob-weight --decoupled-u-ce --base-replay 0.5 --focal-base-replay \
    --elr-weight 1.0 --risk-elr --orth-head 0.0 \
    --log-every 25 --eval-every 500 \
    $EXTRA \
    --out-json "$OUTD/${NAME}.json" \
    > "$OUTD/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_v6 0 0 1 "$OUT_S" sn20_f0_1s_s0_pure_ocsb_v6s_gen "--u-weight 0.25 --refresh-steps 350"
run_v6 1 1 1 "$OUT_S" sn20_f1_1s_s0_pure_ocsb_v6s_gen "--u-weight 0.25 --refresh-steps 350"
run_v6 2 0 5 "$OUT_S" sn20_f0_5s_s0_pure_ocsb_v6s_gen "--u-weight 0.25 --refresh-steps 350"
run_v6 3 1 5 "$OUT_S" sn20_f1_5s_s0_pure_ocsb_v6s_gen "--u-weight 0.25 --refresh-steps 350"

run_v6 4 0 1 "$OUT_U" sn20_f0_1s_s0_pure_ocsb_v6u_gen "--u-weight 0.55 --sup-weight-end 0.30 --refresh-steps 300 650"
run_v6 5 1 1 "$OUT_U" sn20_f1_1s_s0_pure_ocsb_v6u_gen "--u-weight 0.55 --sup-weight-end 0.30 --refresh-steps 300 650"
run_v6 6 0 5 "$OUT_U" sn20_f0_5s_s0_pure_ocsb_v6u_gen "--u-weight 0.55 --sup-weight-end 0.30 --refresh-steps 300 650"
run_v6 7 1 5 "$OUT_U" sn20_f1_5s_s0_pure_ocsb_v6u_gen "--u-weight 0.55 --sup-weight-end 0.30 --refresh-steps 300 650"

echo "LAUNCHED SN20_PURE_OCSB_V6 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_PURE_OCSB_V6_8_DONE fail=$FAIL"
exit $FAIL
