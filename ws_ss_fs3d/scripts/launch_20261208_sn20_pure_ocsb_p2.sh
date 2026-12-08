#!/usr/bin/env bash
# ScanNet-20 Wave P2 (8 GPUs, 100% Pure-3D OCSB Mainline & Strict Same-Schedule Leave-One-Out Ablation):
#   - GPU 0-3: Strict Leave-One-Out No-OCSB on EXACT v6-U schedule (u=0.55, sup_end=0.30, refresh=[300, 650], --no-bridge)
#   - GPU 4-7: Pure Context-Geo 3D-OCSB v7 (ZERO Mix, ZERO Base-KD: +w_pow=1.5 +proto_init +sp_consist=0.25 +cb_u_sample +u=0.65 +sup_end=0.50)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_NO="$ROOT/exp/20261208_abla_sn20_no_ocsb_v6u_gen"
OUT_V7="$ROOT/exp/20261208_main_sn20_pure_ocsb_v7_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_NO" "$OUT_V7"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_NO',
    title='ScanNet-20 严格同调度去 OCSB 留一消融（No-OCSB on v6-U 调度）',
    purpose='在与纯 OCSB v6-U 完全一致的训练调度（u=0.55, sup_end=0.30, refresh=[300, 650], 同层 dec0_dec2, Risk-ELR, balanced-base）下彻底关闭 3D-OCSB，量化纯 OCSB 主线的真实净贡献。',
    changes=['严格留一消融(--no-bridge)', '与v6-U完全相同训练调度(u=0.55, sup_end=0.30, refresh=[300, 650])'],
)
write_exp_meta(
    '$OUT_V7',
    title='ScanNet-20 纯主线 Context-Geo 3D-OCSB v7（零Mix/零Base-KD，置信度锐化+桥接原型初始化+超点特征一致性）',
    purpose='在纯 Context-Geo-OCSB v6-U 基础上，针对 F1 稀有小类梯度被大类淹没的问题，加入 50/50 桥接引导稀疏类采样(--cb-u-sample)、适度置信度锐化(w_pow=1.5)、步0核验桥接原型初始化与超点特征一致性，同时保持 sup_end=0.50 兼顾小类与大类。',
    changes=['100%纯OCSB主线(零Mix/零Base-KD)', 'Context-Geo-OCSB+BiasL2+FullCSR', '置信度幂次锐化(w_pow=1.5)', '核验桥接原型分类头初始化(--ocsb-proto-init)', '超点特征一致性(--ocsb-sp-consist 0.25)', '50/50桥接引导稀疏类房间采样(--cb-u-sample)', 'u_weight=0.65+sup_weight_end=0.50+双轮刷新[300,650]'],
)
"

PIDS=()
run_no_ocsb () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/engine/trainer.py" \
    --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0_dec2 --joint-head \
    --no-bridge --balanced-base \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --full-cache-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --u-weight 0.55 --sup-weight-end 0.30 --refresh-steps 300 650 \
    --bg-ratio-init 0.0 --bg-ratio-refresh 0.0 \
    --abs-prob-weight --decoupled-u-ce --base-replay 0.5 --focal-base-replay \
    --elr-weight 1.0 --risk-elr --orth-head 0.0 \
    --log-every 25 --eval-every 500 \
    --out-json "$OUT_NO/${NAME}.json" \
    > "$OUT_NO/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_v7 () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/engine/trainer.py" \
    --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0_dec2 --joint-head \
    --ocsb-v2 --temporal-refresh \
    --ocsb-alpha-geo 0.30 --ocsb-alpha-ctx 0.40 --ocsb-bias-l2 0.20 --ocsb-full-csr \
    --ocsb-w-pow 1.5 --ocsb-proto-init --ocsb-sp-consist 0.25 --cb-u-sample \
    --sp-geo-pt "$ROOT/exp/scannet_prep/sp_geo_sn20.pt" \
    --dbase-sp-pt "$ROOT/exp/scannet_prep/dbase_sp_geoct_f${FOLD}.pt" \
    --edge-dir "$ROOT/data/scannet_edges" --balanced-base \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --full-cache-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --u-weight 0.65 --sup-weight-end 0.50 --refresh-steps 300 650 \
    --bg-ratio-init 0.0 --bg-ratio-refresh 0.0 \
    --abs-prob-weight --decoupled-u-ce --base-replay 0.5 --focal-base-replay \
    --elr-weight 1.0 --risk-elr --orth-head 0.0 \
    --log-every 25 --eval-every 500 \
    --out-json "$OUT_V7/${NAME}.json" \
    > "$OUT_V7/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_no_ocsb 0 0 1 sn20_f0_1s_s0_no_ocsb_v6u_gen
run_no_ocsb 1 1 1 sn20_f1_1s_s0_no_ocsb_v6u_gen
run_no_ocsb 2 0 5 sn20_f0_5s_s0_no_ocsb_v6u_gen
run_no_ocsb 3 1 5 sn20_f1_5s_s0_no_ocsb_v6u_gen

run_v7 4 0 1 sn20_f0_1s_s0_pure_ocsb_v7_gen
run_v7 5 1 1 sn20_f1_1s_s0_pure_ocsb_v7_gen
run_v7 6 0 5 sn20_f0_5s_s0_pure_ocsb_v7_gen
run_v7 7 1 5 sn20_f1_5s_s0_pure_ocsb_v7_gen

echo "LAUNCHED SN20_PURE_OCSB_P2 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_PURE_OCSB_P2_8_DONE fail=$FAIL"
exit $FAIL
