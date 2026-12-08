#!/usr/bin/env bash
# ScanNet-20 Clean Minimal Pure-3D 3D-OCSB Wave (8 GPUs, ZERO Handcrafted Geometry, ZERO Mix, ZERO Base-KD, ZERO extra knobs):
#   - GPU 0-3: Minimal Pure-PTv3 3D-OCSB (raw PTv3 features only: Within-Class Covariance Whitening + Full-Competitor Counterfactual Bridge EM + 1-Way 3D Adjacency Recovery + Step-0 Bridged Prototype Init + Single Step-350 Temporal Stabilized Refresh + Progressive u_weight 0.25->0.55)
#   - GPU 4-7: Minimal Graph-Aggregated 3D-OCSB (same clean setup + 1-hop superpoint graph feature aggregation, ZERO handcrafted geometry!)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_RAW="$ROOT/exp/20261208_main_sn20_clean_ocsb_raw_gen"
OUT_GRP="$ROOT/exp/20261208_main_sn20_clean_ocsb_graph_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_RAW" "$OUT_GRP"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_RAW',
    title='ScanNet-20 极简纯主线 3D-OCSB（零手工几何、零邻域拼接，仅PTv3特征）',
    purpose='彻底移除12维手工几何及所有试探性冗余超参，验证仅依靠PTv3特征、基类类内协方差白化、全竞类反事实桥接EM、单向超点邻接恢复、步0桥接原型初始化与单轮渐进刷新所能达到的纯OCSB净贡献。',
    changes=['零手工几何/零Mix/零Base-KD/零冗余超参', '基类类内协方差白化+全竞类反事实桥接EM+单向超点邻接恢复', '步0桥接原型初始化+第350步单轮时序稳定刷新', '前严后宽渐进无标注权重(0.25->0.55)+sup_end=0.50'],
)
write_exp_meta(
    '$OUT_GRP',
    title='ScanNet-20 极简纯主线 3D-OCSB（零手工几何 + 超点图一阶邻域特征聚合）',
    purpose='在完全不使用手工几何的前提下，沿OCSB既有超点邻接图做一阶邻域特征聚合，与纯PTv3特征版正面对比，确定最简洁稳健的定型主方法。',
    changes=['零手工几何/零Mix/零Base-KD/零冗余超参', '超点图一阶邻域特征聚合(alpha_ctx=0.40)', '基类类内协方差白化+全竞类反事实桥接EM+单向超点邻接恢复', '步0桥接原型初始化+第350步单轮时序稳定刷新+渐进无标注权重(0.25->0.55)'],
)
"

PIDS=()
run_clean () {
  local GPU=$1 FOLD=$2 SHOT=$3 OUTD=$4 NAME=$5 EXTRA=$6
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/engine/trainer.py" \
    --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0_dec2 --joint-head \
    --ocsb-v2 --temporal-refresh \
    --ocsb-bias-l2 0.20 --ocsb-full-csr --ocsb-proto-init \
    --dbase-sp-pt "$ROOT/exp/scannet_prep/dbase_sp_geoct_f${FOLD}.pt" \
    --edge-dir "$ROOT/data/scannet_edges" --balanced-base \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --full-cache-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --u-weight 0.25 --u-weight-after-refresh 0.55 --sup-weight-end 0.50 --refresh-steps 350 \
    --bg-ratio-init 0.0 --bg-ratio-refresh 0.0 \
    --abs-prob-weight --decoupled-u-ce --base-replay 0.5 --focal-base-replay \
    --elr-weight 1.0 --risk-elr --orth-head 0.0 \
    --log-every 25 --eval-every 500 \
    $EXTRA \
    --out-json "$OUTD/${NAME}.json" \
    > "$OUTD/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_clean 0 0 1 "$OUT_RAW" sn20_f0_1s_s0_clean_ocsb_raw_gen   "--ocsb-alpha-geo 0.0 --ocsb-alpha-ctx 0.0"
run_clean 1 1 1 "$OUT_RAW" sn20_f1_1s_s0_clean_ocsb_raw_gen   "--ocsb-alpha-geo 0.0 --ocsb-alpha-ctx 0.0"
run_clean 2 0 5 "$OUT_RAW" sn20_f0_5s_s0_clean_ocsb_raw_gen   "--ocsb-alpha-geo 0.0 --ocsb-alpha-ctx 0.0"
run_clean 3 1 5 "$OUT_RAW" sn20_f1_5s_s0_clean_ocsb_raw_gen   "--ocsb-alpha-geo 0.0 --ocsb-alpha-ctx 0.0"

run_clean 4 0 1 "$OUT_GRP" sn20_f0_1s_s0_clean_ocsb_graph_gen "--ocsb-alpha-geo 0.0 --ocsb-alpha-ctx 0.40"
run_clean 5 1 1 "$OUT_GRP" sn20_f1_1s_s0_clean_ocsb_graph_gen "--ocsb-alpha-geo 0.0 --ocsb-alpha-ctx 0.40"
run_clean 6 0 5 "$OUT_GRP" sn20_f0_5s_s0_clean_ocsb_graph_gen "--ocsb-alpha-geo 0.0 --ocsb-alpha-ctx 0.40"
run_clean 7 1 5 "$OUT_GRP" sn20_f1_5s_s0_clean_ocsb_graph_gen "--ocsb-alpha-geo 0.0 --ocsb-alpha-ctx 0.40"

echo "LAUNCHED SN20_CLEAN_OCSB_P4 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_CLEAN_OCSB_P4_8_DONE fail=$FAIL"
exit $FAIL
