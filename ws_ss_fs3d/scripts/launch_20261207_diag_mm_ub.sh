#!/usr/bin/env bash
# 8-GPU Downstream Upper-Bound Diagnosis + Strict 1-shot GFS-VL Baseline on jh170
# Unified naming: 20261207_diag_mm_upper_bound/<ds>_f<fold>_<k>s_s0_<method>[__<mods>].json
set -euo pipefail

ROOT=/6TB/jh/s3dis_local
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
TR=$ROOT/code/3D_OCSB_v2/ws_ss_fs3d/engine/trainer.py
OUT=$ROOT/exp/20261207_diag_mm_upper_bound
mkdir -p "$OUT"

export WS_BASE_DIR=$ROOT
export PYTHONPATH=$ROOT/code/3D_OCSB_v2:${PYTHONPATH:-}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib $ROOT/cudnn9_lib /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

# Auto-write meta.json for dashboard
cat > "$OUT/meta.json" << 'EOF'
{
  "title": "下游三档上限诊断与 1-shot 标准 GFS-VL 补齐",
  "purpose": "在完全相同的 dec0_dec2+u=1.0+均衡CE+Lov0.5+bg=1.0+Focal+ELR+正交 引擎下，测定 F0/F1 5-shot 全真值上界、仅完美补漏上界与仅完美去误报上界，同时补齐标准 GFS-VL 的 1-shot 两折基线。",
  "changes": [
    "+ 测定同引擎全真值上界（oracle_full）以明确下游总天花板",
    "+ 拆测仅完美补漏（oracle_add_c）与仅完美去误报（oracle_prune_fp）的下游各自增益空间",
    "+ 补齐标准 GFS-VL（无基类原型）在解锁引擎下的 1-shot 两折基线",
    "+ 首次启用 25 步分项 Loss 日志、metrics.jsonl 与第 500 步中段验证"
  ]
}
EOF

VLM=$ROOT/exp/vlm_probe/scannet20_vlm_s0_pack.pt
COMMON="--split-id 0 --layer dec0_dec2 --steps 1000 --grad-accum 2 --u-weight 1.0 --u-balanced-ce --u-lovasz-w 0.5 --bg-ratio-init 1.0 --bg-ratio-refresh 1.0 --abs-prob-weight --base-replay 0.5 --focal-base-replay --vlm-pack $VLM --vlm-alpha-txt 0.6 --log-every 25 --eval-every 500"

run_one () {
  local GPU=$1 FOLD=$2 SHOT=$3 TAG=$4 EXTRA=$5
  CUDA_VISIBLE_DEVICES=$GPU $PY -u -W ignore "$TR" \
    --fold "$FOLD" --shot "$SHOT" \
    --split-json "$ROOT/code/3D_OCSB_v2/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --full-cache-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    $COMMON $EXTRA \
    --out-json "$OUT/${TAG}.json" > "$OUT/${TAG}.log" 2>&1 &
}

# GPU 0-1: Full-GT Oracle (F0/F1 5s)
run_one 0 0 5 sn20_f0_5s_s0_oracle_full "--vlm-mode mm_nobridge --oracle-mode oracle_full --elr-weight 1.0 --orth-head 0.2 --refresh-steps"
run_one 1 1 5 sn20_f1_5s_s0_oracle_full "--vlm-mode mm_nobridge --oracle-mode oracle_full --elr-weight 1.0 --orth-head 0.2 --refresh-steps"

# GPU 2-3: Perfect Add-C Only Oracle (F0/F1 5s)
run_one 2 0 5 sn20_f0_5s_s0_oracle_add_c "--vlm-mode mm_nobridge --oracle-mode oracle_add_c --elr-weight 1.0 --orth-head 0.2 --refresh-steps"
run_one 3 1 5 sn20_f1_5s_s0_oracle_add_c "--vlm-mode mm_nobridge --oracle-mode oracle_add_c --elr-weight 1.0 --orth-head 0.2 --refresh-steps"

# GPU 4-5: Perfect Prune-FP Only Oracle (F0/F1 5s)
run_one 4 0 5 sn20_f0_5s_s0_oracle_prune_fp "--vlm-mode mm_nobridge --oracle-mode oracle_prune_fp --elr-weight 1.0 --orth-head 0.2 --refresh-steps"
run_one 5 1 5 sn20_f1_5s_s0_oracle_prune_fp "--vlm-mode mm_nobridge --oracle-mode oracle_prune_fp --elr-weight 1.0 --orth-head 0.2 --refresh-steps"

# GPU 6-7: Standard GFS-VL 1-shot (unlocked u=1.0+bal+Lov0.5 + bg=1.0)
run_one 6 0 1 sn20_f0_1s_s0_gfsvl__u1_bg1 "--vlm-mode gfsvl --elr-weight 0.0 --orth-head 0.0 --refresh-steps"
run_one 7 1 1 sn20_f1_1s_s0_gfsvl__u1_bg1 "--vlm-mode gfsvl --elr-weight 0.0 --orth-head 0.0 --refresh-steps"

PIDS=$(jobs -p)
echo "LAUNCHED 8 UB+BASE PIDS: $PIDS"
FAIL=0
for p in $PIDS; do
  wait "$p" || FAIL=$((FAIL+1))
done
echo "ALL_UB_8_DONE fail=$FAIL"
exit $FAIL
