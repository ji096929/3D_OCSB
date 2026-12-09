#!/usr/bin/env bash
# ScanNet-20 Continuous Online Clean-Head Verification & Recovery Wave O1 (8 GPUs, strict 1,000 steps, ZERO 150/550 restarts, ZERO ELR/EMA/Focal/12d-geo):
#   - GPU 0-3 (Arm A): Online Clean-Head False-Bridge Reweighting + Dual-Head Agreement Recovery on Step-0 ocsb_nocsr_nogeo.npz
#   - GPU 4-7 (Arm B): Online Clean-Head False-Bridge Reweighting ONLY (no recovery) on Step-0 ocsb_nocsr_nogeo.npz
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
PSEUDO_CLEAN="$ROOT/data/scannet_pseudo_ocsb_clean/dec0_dec2"
OUT_VR="$ROOT/exp/20261209_main_sn20_online_clean_vr_gen"
OUT_VO="$ROOT/exp/20261209_abla_sn20_online_clean_vo_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_VR" "$OUT_VO"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_VR',
    title='ScanNet-20 在线干净参考头核验与遗漏补全（零停训重刷、零手工几何）',
    purpose='OASB仅在训练前运行一次；微调全程利用现成干净S+D_base维护独立干净参考头，连续在线完成假桥降权与双头一致遗漏补全，检验1-shot与5-shot同步增益。',
    changes=['零中途停训重刷/零150_550/零ELR/零EMA/零Focal/零手工几何', '独立干净参考头(仅由S+D_base更新)', '在线超点相对置信度假桥降权', '在线双头一致遗漏超点补全'],
)
write_exp_meta(
    '$OUT_VO',
    title='ScanNet-20 对照：仅在线干净参考头假桥降权（关闭遗漏补全）',
    purpose='仅启用在线干净参考头假桥降权、关闭遗漏补全，单独检验假桥降权与遗漏补全各自的净贡献。',
    changes=['同独立干净参考头', '仅在线假桥降权，关闭双头一致遗漏补全'],
)
"

PIDS=()
run_arm () {
  local GPU=$1 FOLD=$2 SHOT=$3 OUTD=$4 NAME=$5 EXTRA=$6
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/baselines/train_full_ptv3_s1.py" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --pseudo-npz "$PSEUDO_CLEAN/f${FOLD}_k${SHOT}/sp0/ocsb_nocsr_nogeo.npz" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --full-sp-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --method ocsb_v1 --layer dec0_dec2 --split-id 0 --joint-head --base-replay 0.5 \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --online-clean-verify $EXTRA \
    --eval-every 500 --out-json "$OUTD/${NAME}.json" \
    > "$OUTD/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_arm 0 0 1 "$OUT_VR" sn20_f0_1s_s0_online_clean_vr_gen "--online-clean-recover"
run_arm 1 1 1 "$OUT_VR" sn20_f1_1s_s0_online_clean_vr_gen "--online-clean-recover"
run_arm 2 0 5 "$OUT_VR" sn20_f0_5s_s0_online_clean_vr_gen "--online-clean-recover"
run_arm 3 1 5 "$OUT_VR" sn20_f1_5s_s0_online_clean_vr_gen "--online-clean-recover"

run_arm 4 0 1 "$OUT_VO" sn20_f0_1s_s0_online_clean_vo_gen ""
run_arm 5 1 1 "$OUT_VO" sn20_f1_1s_s0_online_clean_vo_gen ""
run_arm 6 0 5 "$OUT_VO" sn20_f0_5s_s0_online_clean_vo_gen ""
run_arm 7 1 5 "$OUT_VO" sn20_f1_5s_s0_online_clean_vo_gen ""

echo "LAUNCHED SN20_ONLINE_CLEAN_W1 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_ONLINE_CLEAN_W1_8_DONE fail=$FAIL"
exit $FAIL
