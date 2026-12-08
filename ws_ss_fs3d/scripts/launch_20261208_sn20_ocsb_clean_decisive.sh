#!/usr/bin/env bash
# ScanNet-20 Clean Decisive Pure 3D-OCSB Wave (8 GPUs, EXACT same schedule as No-OCSB & No-EM ablations: u=0.55, sup_end=0.30, refresh=[300, 650]):
#   - ZERO Mix, ZERO Base-KD, ZERO w_pow, ZERO sp_consist, ZERO cb_u_sample, ZERO cf_gate!
#   - GPU 0-3: Clean Full 3D-OCSB (Superpoint Geometric Descriptors + 1-Hop Superpoint Graph Aggregation + Within-Class Covariance Whitening + Full-Competitor Counterfactual Bridge EM + 1-Way 3D Adjacency Recovery + Zero-Hyperparam Step-0 Bridged Prototype Init)
#   - GPU 4-7: Clean Zero-Geometry Graph 3D-OCSB (100% identical except alpha_geo=0.0, isolating superpoint geometric descriptors strictly under the exact same schedule)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_FULL="$ROOT/exp/20261208_main_sn20_ocsb_clean_full_gen"
OUT_NOGEO="$ROOT/exp/20261208_main_sn20_ocsb_clean_nogeo_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_FULL" "$OUT_NOGEO"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_FULL',
    title='ScanNet-20 精简定型纯主线 3D-OCSB（标准超点几何+超点图一阶邻域+反事实桥接EM+步0桥接原型初始化）',
    purpose='彻底移除 Mix、Base-KD 及全部试探性冗余超参，在与无桥接/去EM消融完全一致的调度下，以最精简纯主线冲击最高 1s/5s 广义 HM 与最大纯 OCSB 净贡献。',
    changes=['零Mix/零Base-KD/零冗余小件', '标准超点几何+超点图一阶邻域+基类类内协方差白化', '全竞类反事实桥接EM+单向3D邻接恢复+零超参步0桥接原型初始化', '与无桥接/去EM完全同调度(u=0.55, sup_end=0.30, refresh=[300,650])'],
)
write_exp_meta(
    '$OUT_NOGEO',
    title='ScanNet-20 精简纯主线 3D-OCSB 零几何对照（仅超点图一阶邻域+反事实桥接EM+步0桥接原型初始化）',
    purpose='在与完整精简版和无桥接消融完全一致的训练调度下仅关闭12维超点几何描述子(alpha_geo=0)，无混杂拆解超点几何描述子的真实独立增量。',
    changes=['零手工几何(alpha_geo=0)', '超点图一阶邻域(alpha_ctx=0.40)+反事实桥接EM+步0桥接原型初始化', '完全同调度(u=0.55, sup_end=0.30, refresh=[300,650])'],
)
"

PIDS=()
run_decisive () {
  local GPU=$1 FOLD=$2 SHOT=$3 OUTD=$4 NAME=$5 EXTRA=$6
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/engine/trainer.py" \
    --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0_dec2 --joint-head \
    --ocsb-v2 --temporal-refresh \
    --ocsb-alpha-ctx 0.40 --ocsb-bias-l2 0.20 --ocsb-full-csr --ocsb-proto-init \
    --sp-geo-pt "$ROOT/exp/scannet_prep/sp_geo_sn20.pt" \
    --dbase-sp-pt "$ROOT/exp/scannet_prep/dbase_sp_geoct_f${FOLD}.pt" \
    --edge-dir "$ROOT/data/scannet_edges" --balanced-base \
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
    $EXTRA \
    --out-json "$OUTD/${NAME}.json" \
    > "$OUTD/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_decisive 0 0 1 "$OUT_FULL"  sn20_f0_1s_s0_ocsb_clean_full_gen  "--ocsb-alpha-geo 0.30"
run_decisive 1 1 1 "$OUT_FULL"  sn20_f1_1s_s0_ocsb_clean_full_gen  "--ocsb-alpha-geo 0.30"
run_decisive 2 0 5 "$OUT_FULL"  sn20_f0_5s_s0_ocsb_clean_full_gen  "--ocsb-alpha-geo 0.30"
run_decisive 3 1 5 "$OUT_FULL"  sn20_f1_5s_s0_ocsb_clean_full_gen  "--ocsb-alpha-geo 0.30"

run_decisive 4 0 1 "$OUT_NOGEO" sn20_f0_1s_s0_ocsb_clean_nogeo_gen "--ocsb-alpha-geo 0.0"
run_decisive 5 1 1 "$OUT_NOGEO" sn20_f1_1s_s0_ocsb_clean_nogeo_gen "--ocsb-alpha-geo 0.0"
run_decisive 6 0 5 "$OUT_NOGEO" sn20_f0_5s_s0_ocsb_clean_nogeo_gen "--ocsb-alpha-geo 0.0"
run_decisive 7 1 5 "$OUT_NOGEO" sn20_f1_5s_s0_ocsb_clean_nogeo_gen "--ocsb-alpha-geo 0.0"

echo "LAUNCHED SN20_CLEAN_DECISIVE 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_CLEAN_DECISIVE_8_DONE fail=$FAIL"
exit $FAIL
