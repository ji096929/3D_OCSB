#!/usr/bin/env bash
# ScanNet-20 Wave P3 (8 GPUs, 100% Pure-3D OCSB Mainline):
#   - GPU 0-3: Pure Context-Geo 3D-OCSB v8 (ZERO Mix, ZERO Base-KD: unified unsupervised CF-reliability gate across export/Risk-ELR, proto-init, and cb-u-sample!)
#   - GPU 4-7: Strict Same-Schedule Component Ablation Rung 2: Context-Geo + Within-LDA + BiasL2 WITHOUT Bridge EM/Edges (--no-bridge on exact v6-U schedule!)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_V8="$ROOT/exp/20261208_main_sn20_pure_ocsb_v8_gen"
OUT_NE="$ROOT/exp/20261208_abla_sn20_ctxgeo_noem_v6u_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_V8" "$OUT_NE"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_V8',
    title='ScanNet-20 纯主线 Context-Geo 3D-OCSB v8（零Mix/零Base-KD，无监督反事实可靠度统一门控）',
    purpose='在纯 Context-Geo-OCSB v7 基础上引入单一无监督反事实清洁率 cf_rel_c = P(cf_risk < 0 | c)，统一门控导出权重与 Risk-ELR、步0桥接原型融合比例与稀疏类房间采样概率，兼顾 F1 1s 去噪与 F1 5s 小类提升。',
    changes=['100%纯OCSB主线(零Mix/零Base-KD)', 'Context-Geo-OCSB+BiasL2+FullCSR', '无监督反事实清洁率统一门控(--ocsb-cf-gate)', '置信度锐化(w_pow=1.5)+桥接原型初始化+超点一致性(0.25)', 'u_weight=0.65+sup_weight_end=0.45+双轮刷新[300,650]'],
)
write_exp_meta(
    '$OUT_NE',
    title='ScanNet-20 严格同调度消融二阶：仅 Context-Geo 度量与判别器（关闭反事实桥接 EM 与 3D 邻接恢复）',
    purpose='在完全相同的 v6-U 训练调度下保留 Context-Geo 特征、D_base 类内协方差度量与 BiasL2 判别器，仅关闭反事实桥接 EM 与单向 3D 邻接恢复(--no-bridge)，拆分 OCSB 内部各组件独立净贡献。',
    changes=['严格同调度消融(u=0.55, sup_end=0.30, refresh=[300,650])', '保留Context-Geo+Within-LDA+BiasL2', '关闭反事实桥接EM与3D物理邻接(--no-bridge)'],
)
"

PIDS=()
run_v8 () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/engine/trainer.py" \
    --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0_dec2 --joint-head \
    --ocsb-v2 --temporal-refresh \
    --ocsb-alpha-geo 0.30 --ocsb-alpha-ctx 0.40 --ocsb-bias-l2 0.20 --ocsb-full-csr \
    --ocsb-w-pow 1.5 --ocsb-proto-init --ocsb-sp-consist 0.25 --ocsb-cf-gate --cb-u-sample \
    --sp-geo-pt "$ROOT/exp/scannet_prep/sp_geo_sn20.pt" \
    --dbase-sp-pt "$ROOT/exp/scannet_prep/dbase_sp_geoct_f${FOLD}.pt" \
    --edge-dir "$ROOT/data/scannet_edges" --balanced-base \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --full-cache-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --u-weight 0.65 --sup-weight-end 0.45 --refresh-steps 300 650 \
    --bg-ratio-init 0.0 --bg-ratio-refresh 0.0 \
    --abs-prob-weight --decoupled-u-ce --base-replay 0.5 --focal-base-replay \
    --elr-weight 1.0 --risk-elr --orth-head 0.0 \
    --log-every 25 --eval-every 500 \
    --out-json "$OUT_V8/${NAME}.json" \
    > "$OUT_V8/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_noem () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/engine/trainer.py" \
    --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0_dec2 --joint-head \
    --ocsb-v2 --no-bridge --temporal-refresh \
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
    --u-weight 0.55 --sup-weight-end 0.30 --refresh-steps 300 650 \
    --bg-ratio-init 0.0 --bg-ratio-refresh 0.0 \
    --abs-prob-weight --decoupled-u-ce --base-replay 0.5 --focal-base-replay \
    --elr-weight 1.0 --risk-elr --orth-head 0.0 \
    --log-every 25 --eval-every 500 \
    --out-json "$OUT_NE/${NAME}.json" \
    > "$OUT_NE/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_v8   0 0 1 sn20_f0_1s_s0_pure_ocsb_v8_gen
run_v8   1 1 1 sn20_f1_1s_s0_pure_ocsb_v8_gen
run_v8   2 0 5 sn20_f0_5s_s0_pure_ocsb_v8_gen
run_v8   3 1 5 sn20_f1_5s_s0_pure_ocsb_v8_gen

run_noem 4 0 1 sn20_f0_1s_s0_ctxgeo_noem_v6u_gen
run_noem 5 1 1 sn20_f1_1s_s0_ctxgeo_noem_v6u_gen
run_noem 6 0 5 sn20_f0_5s_s0_ctxgeo_noem_v6u_gen
run_noem 7 1 5 sn20_f1_5s_s0_ctxgeo_noem_v6u_gen

echo "LAUNCHED SN20_PURE_OCSB_P3 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_PURE_OCSB_P3_8_DONE fail=$FAIL"
exit $FAIL
