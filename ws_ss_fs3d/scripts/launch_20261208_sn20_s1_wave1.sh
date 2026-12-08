#!/usr/bin/env bash
# ScanNet-20 Clean Single-Pass Option-A Ablation Wave 1 (8 GPUs, 100% identical train_full_ptv3_s1.py pipeline as SCOPE):
#   - GPU 0-3: Single-Pass Zero-Handcrafted-Geometry 3D-OCSB (alpha_geo=0.0, 1-hop graph + whitening + CSR+OASB + positive-only mask)
#   - GPU 4-7: Single-Pass Leave-One-Out No-EM (n_em_rounds=0, no 3D edges: isolates exact single-pass net gain of CSR + OASB!)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
PSEUDO_OUT="$ROOT/data/scannet_pseudo_ocsb_clean"
OUT_NG="$ROOT/exp/20261208_abla_sn20_s1_nogeo_dec02_gen"
OUT_NE="$ROOT/exp/20261208_abla_sn20_s1_noem_dec02_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_NG" "$OUT_NE" "$PSEUDO_OUT"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta('$OUT_NG', title='ScanNet-20 单阶段极简 3D-OCSB（零手工几何，dec0_dec2）', purpose='在与 SCOPE 完全一致的单阶段训练脚本下彻底去除 12 维手工几何描述子，检验零手工几何纯超点图 3D-OCSB 的性能。', changes=['单阶段统一底座(无ELR/无EMA刷新/无调度)', '零12维手工几何(alpha_geo=0)', '超点图一阶邻域+白化度量+CSR选桥EM+OASB三维邻接+正样本掩码'])
write_exp_meta('$OUT_NE', title='ScanNet-20 单阶段留一消融：关闭 CSR+OASB 桥接（仅保留白化判别器与正样本掩码）', purpose='在单阶段统一底座下锁死特征、白化度量与正样本掩码，仅关闭 2 轮选桥 EM 与三维超点邻接恢复，量化纯 CSR+OASB 在 1-shot 和 5-shot 上的无饱和净增。', changes=['单阶段统一底座(无ELR/无EMA刷新/无调度)', '保留特征+白化度量+正样本掩码', '关闭CSR选桥EM(n_em_rounds=0)与OASB三维邻接恢复'])
"

echo "=== Exporting Single-Pass Zero-Geo & No-EM .npz on GPU 1 ==="
CUDA_VISIBLE_DEVICES=1 $PY -u "$REPO/ws_ss_fs3d/scripts/export_ocsb_clean_npz.py" --root "$ROOT" --out-dir "$PSEUDO_OUT" --tag ocsb_nogeo --layers dec0_dec2 --splits 0 --alpha-geo 0.0 --alpha-ctx 0.40 --n-em-rounds 2
CUDA_VISIBLE_DEVICES=1 $PY -u "$REPO/ws_ss_fs3d/scripts/export_ocsb_clean_npz.py" --root "$ROOT" --out-dir "$PSEUDO_OUT" --tag ocsb_noem  --layers dec0_dec2 --splits 0 --alpha-geo 0.30 --alpha-ctx 0.40 --n-em-rounds 0 --no-edges

PIDS=()
run_s1 () {
  local GPU=$1 FOLD=$2 SHOT=$3 TAG=$4 OUTD=$5 NAME=$6
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/baselines/train_full_ptv3_s1.py" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --pseudo-npz "$PSEUDO_OUT/dec0_dec2/f${FOLD}_k${SHOT}/sp0/${TAG}.npz" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --method ocsb_v1 --layer dec0_dec2 --split-id 0 --joint-head --base-replay 0.5 \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --eval-every 500 --out-json "$OUTD/${NAME}.json" \
    > "$OUTD/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_s1 0 0 1 ocsb_nogeo "$OUT_NG" sn20_f0_1s_s0_s1_nogeo_dec02_gen
run_s1 1 1 1 ocsb_nogeo "$OUT_NG" sn20_f1_1s_s0_s1_nogeo_dec02_gen
run_s1 2 0 5 ocsb_nogeo "$OUT_NG" sn20_f0_5s_s0_s1_nogeo_dec02_gen
run_s1 3 1 5 ocsb_nogeo "$OUT_NG" sn20_f1_5s_s0_s1_nogeo_dec02_gen

run_s1 4 0 1 ocsb_noem  "$OUT_NE" sn20_f0_1s_s0_s1_noem_dec02_gen
run_s1 5 1 1 ocsb_noem  "$OUT_NE" sn20_f1_1s_s0_s1_noem_dec02_gen
run_s1 6 0 5 ocsb_noem  "$OUT_NE" sn20_f0_5s_s0_s1_noem_dec02_gen
run_s1 7 1 5 ocsb_noem  "$OUT_NE" sn20_f1_5s_s0_s1_noem_dec02_gen

echo "LAUNCHED SN20_S1_WAVE1 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_S1_WAVE1_8_DONE fail=$FAIL"
exit $FAIL
