#!/usr/bin/env bash
# Wave 3 (Dual-Dataset Parallel 8-GPU):
# GPUs 0-3: ScanNet-20 CTB-3D v3 (Centered 2-layer VLM alignment on U+D_base + full collision gate + T=0.75 soft distill + [350,700] refresh)
# GPUs 4-7: S3DIS Strict-Parity GFS-VL across all 4 cells (F0/F1 x 1s/5s, identical 1k steps lr2 budget!)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
OUT_SN="$ROOT/exp/20261207_main_sn20_ctb3d_v3"
OUT_S3="$ROOT/exp/20261207_main_s3dis_ctb3d"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_SN" "$OUT_S3"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_SN',
    title='ScanNet-20 主方法 CTB-3D v3（去中心化跨模态对齐 + 全碰撞门控 + 双轮刷新）',
    purpose='消除 CLIP 均值锥各向异性（||mu||=0.711），以 2 层去中心化特征对齐覆盖 U 与 D_base，配合完整基类碰撞门控、T=0.75 软后验锐化与 [350,700] 双轮刷新，向同学习率严格 GFS-VL 推进 +6 以上差距。',
    changes=['+去中心化2层跨模态特征对齐(U+D_base)', '+完整Stage-1碰撞支持降权', '+软后验T=0.75边界锐化', '+[350,700]双轮刷新', '测试期100%纯3D PTv3零额外参数'],
)
write_exp_meta(
    '$OUT_S3',
    title='S3DIS 跨数据集主表严格对照：GFS-VL vs CTB-3D（全 4 格零调参迁移）',
    purpose='在 S3DIS 两折 1-shot/5-shot 全 4 格上，严格同骨干、同步数（1,000步）、同学习率（2e-4/6e-4/3e-3）对决 GFS-VL 基线与零调参 CTB-3D 主方法。',
    changes=['跨数据集零调参迁移', '严格同骨干/同步数/同学习率', '全4格(F0/F1 x 1s/5s)并排对决'],
)
"

PIDS=()
run_sn () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/engine/trainer.py" \
    --fold "$FOLD" --shot "$SHOT" --split-id 0 --layer dec0_dec2 \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --full-cache-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --vlm-pack "$ROOT/exp/vlm_probe/scannet20_vlm_s0_pack.pt" \
    --vlm-mode ctb3d --joint-head --vlm-align 2.0 --sup-weight 0.5 --base-replay 0.3 --cb-u-sample \
    --steps 1000 --grad-accum 2 --lr-enc 2e-4 --lr-dec 6e-4 --lr-head 3e-3 \
    --u-weight 1.0 --u-lovasz-w 0.5 --elr-weight 0.0 --orth-head 0.0 \
    --refresh-steps 350 700 --log-every 25 --eval-every 500 \
    --out-json "$OUT_SN/${NAME}.json" \
    > "$OUT_SN/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_s3 () {
  local GPU=$1 FOLD=$2 SHOT=$3 NAME=$4
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/s3dis/train_s3dis_all.py" \
    --method gfsvl --fold "$FOLD" --shot "$SHOT" --split-id 0 \
    --s3dis-root "$ROOT/data/s3dis" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/s3dis_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/ptv3_s3dis_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "$ROOT/data/s3dis_cache/f${FOLD}" \
    --prep-pt "$ROOT/exp/s3dis_prep/prep_s3dis_f${FOLD}_dec0_dec2.pt" \
    --vlm-pack "$ROOT/exp/vlm_probe/s3dis_vlm_s0_pack.pt" \
    --steps 1000 --grad-accum 2 --grid-size 0.04 \
    --lr-enc 2e-4 --lr-dec 6e-4 --lr-head 3e-3 \
    --u-weight 1.0 --u-balanced-ce --u-lovasz-w 0.5 --bg-ratio 1.0 \
    --base-replay 0.5 --focal-base-replay --elr-weight 0.0 --orth-head 0.0 \
    --refresh-steps --log-every 25 --eval-every 500 \
    --out-json "$OUT_S3/${NAME}.json" \
    > "$OUT_S3/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_sn 0 0 1 sn20_f0_1s_s0_ctb3d
run_sn 1 1 1 sn20_f1_1s_s0_ctb3d
run_sn 2 0 5 sn20_f0_5s_s0_ctb3d
run_sn 3 1 5 sn20_f1_5s_s0_ctb3d

run_s3 4 0 1 s3dis_f0_1s_s0_gfsvl
run_s3 5 1 1 s3dis_f1_1s_s0_gfsvl
run_s3 6 0 5 s3dis_f0_5s_s0_gfsvl
run_s3 7 1 5 s3dis_f1_5s_s0_gfsvl

echo "LAUNCHED WAVE3 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_WAVE3_8_DONE fail=$FAIL"
exit $FAIL
