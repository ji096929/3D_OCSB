#!/usr/bin/env bash
# 8-GPU Strict Fairness & Bridging Attribution Showdown on jh170:
#   GPU 0-3: GFS-VL+ (given identical 10 dual-space base prototypes + bg_ratio=1.0 + ELR 1.0 + Orth 0.2) across all 4 cells
#   GPU 4-5: MM-NoBridge (704d dual-space 10-base + Step-350 EMA refresh + ELR + Orth, NO counterfactual bridging) on 5-shot
#   GPU 6-7: MM-3D-OCSB (704d + Eq.8 counterfactual bridging + Step-350 EMA refresh + ELR + Orth) on 1-shot (completes 4/4 bg=1.0)
set -u
ROOT=/6TB/jh/s3dis_local
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
export WS_BASE_DIR=$ROOT
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib $ROOT/cudnn9_lib /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

OUT=$ROOT/exp/mm_fair_attr_8gpu
mkdir -p "$OUT"
SN_TRAIN=$ROOT/code/3D_OCSB_v2/ws_ss_fs3d/ocsb_v2/train_ocsb_single_stage.py
PACK=$ROOT/exp/vlm_probe/scannet20_vlm_s0_pack.pt

run_sn() {
  local gpu=$1 fold=$2 shot=$3 tag=$4
  shift 4
  CUDA_VISIBLE_DEVICES=$gpu $PY -u -W ignore "$SN_TRAIN" \
    --fold "$fold" --shot "$shot" --split-id 0 --layer dec0_dec2 \
    --split-json "$ROOT/code/3D_OCSB_v2/ws_ss_fs3d/splits_s1/scannet20_s1_f${fold}_k${shot}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${fold}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${fold}" \
    --full-cache-dir "$ROOT/data/scannet_full_sp/f${fold}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${fold}_dec0_dec2.pt" \
    --steps 1000 --grad-accum 2 --u-weight 1.0 --u-balanced-ce --u-lovasz-w 0.5 \
    --sel-weight 0.0 --bg-ratio-init 1.0 --bg-ratio-refresh 1.0 \
    --use-mp --abs-prob-weight --base-replay 0.5 --focal-base-replay \
    --elr-weight 1.0 --orth-head 0.2 --vlm-alpha-txt 0.6 --vlm-pack "$PACK" \
    "$@" \
    --out-json "$OUT/${tag}.json" > "$OUT/${tag}.log" 2>&1 &
}

PIDS=()
# GPU 0-3: Strictly Fair GFS-VL+ (with identical 10 base prototypes + ELR + Orth)
run_sn 0 0 5 sn_f0k5_gfsvl_plus   --vlm-mode gfsvl_plus  --refresh-steps;      PIDS+=($!)
run_sn 1 1 5 sn_f1k5_gfsvl_plus   --vlm-mode gfsvl_plus  --refresh-steps;      PIDS+=($!)
run_sn 2 0 1 sn_f0k1_gfsvl_plus   --vlm-mode gfsvl_plus  --refresh-steps;      PIDS+=($!)
run_sn 3 1 1 sn_f1k1_gfsvl_plus   --vlm-mode gfsvl_plus  --refresh-steps;      PIDS+=($!)

# GPU 4-5: MM-NoBridge (pure 10-base dual-modal + Step-350 refresh, NO bridging)
run_sn 4 0 5 sn_f0k5_mm_nobridge  --vlm-mode mm_nobridge --refresh-steps 350;  PIDS+=($!)
run_sn 5 1 5 sn_f1k5_mm_nobridge  --vlm-mode mm_nobridge --refresh-steps 350;  PIDS+=($!)

# GPU 6-7: MM-3D-OCSB 1-shot (bg=1.0, completes 4/4 alongside mm_bg_fix_6gpu 5-shot)
run_sn 6 0 1 sn_f0k1_mm_bg1       --vlm-mode mm_ocsb     --refresh-steps 350;  PIDS+=($!)
run_sn 7 1 1 sn_f1k1_mm_bg1       --vlm-mode mm_ocsb     --refresh-steps 350;  PIDS+=($!)

echo "LAUNCHED 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_FAIR_8_DONE fail=$FAIL"
exit $FAIL
