#!/usr/bin/env bash
# ScanNet-20 Continuous Online Clean Verification Wave O2 (8 GPUs, strict 1,000 steps, ZERO 150/550 restarts, ZERO ELR/EMA/Focal/12d-geo):
#   - GPU 0-3 (Arm A - head_v2): Clean-only CE auxiliary head + FIXED denominator w_u.sum() + v = clamp(pc/pm, 0, 1)
#   - GPU 4-7 (Arm B - proto_v2): ZERO-PARAM clean EMA prototype bank (S + D_base) + FIXED denominator w_u.sum() + v = clamp(pc/pm, 0, 1)
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

ROOT=/6TB/jh/s3dis_local
REPO="$ROOT/code/3D_OCSB_v2"
PY=/6TB/jh/conda_envs/gfs_vl/bin/python
PSEUDO_CLEAN="$ROOT/data/scannet_pseudo_ocsb_clean/dec0_dec2"
OUT_HV2="$ROOT/exp/20261209_main_sn20_online_head_v2_gen"
OUT_PV2="$ROOT/exp/20261209_main_sn20_online_proto_v2_gen"
export WS_BASE_DIR="$ROOT"
export LD_LIBRARY_PATH=$(ls -d /6TB/jh/conda_envs/gfs_vl/lib/python3.10/site-packages/nvidia/*/lib /6TB/jh/conda_envs/gfs_vl/lib "$ROOT/cudnn9_lib" /usr/local/cuda*/lib64 2>/dev/null | paste -sd:)

mkdir -p "$OUT_HV2" "$OUT_PV2"
$PY -c "
import sys; sys.path.insert(0, '$REPO')
from ws_ss_fs3d.core.exp_meta import write_exp_meta
write_exp_meta(
    '$OUT_HV2',
    title='ScanNet-20 在线干净参考头核验 v2（修复分母抵消+去Lovasz防过拟合+真桥满权重）',
    purpose='保持分母为原始w_u.sum()真正拦截纯假阳性场景，采用min(1, pc/pm)保留真桥满权重并去掉参考头Lovasz，检验1-shot与5-shot能否同步提升。',
    changes=['零中途停训重刷/零ELR/零EMA/零Focal/零手工几何', '修复分母抵消(sum(ce*w*v)/sum(w))', '无阈值权重v=clamp(pc/pm,0,1)', '干净参考头仅用标准交叉熵防过拟合'],
)
write_exp_meta(
    '$OUT_PV2',
    title='ScanNet-20 在线零参数干净原型核验 v2（S+D_base滑动原型+修复分母抵消）',
    purpose='不引入任何额外可训练参数，直接用每步干净S+D_base特征滑动维护干净原型库，在相同修复分母与v=clamp(pc/pm,0,1)下对比参考头方案。',
    changes=['零额外可训练参数/零中途停训重刷', '干净S+D_base滑动原型(EMA=0.95)', '修复分母抵消+v=clamp(pc/pm,0,1)'],
)
"

PIDS=()
run_arm () {
  local GPU=$1 FOLD=$2 SHOT=$3 MODE=$4 OUTD=$5 NAME=$6
  CUDA_VISIBLE_DEVICES=$GPU nohup $PY -u "$REPO/ws_ss_fs3d/baselines/train_full_ptv3_s1.py" \
    --split-json "$REPO/ws_ss_fs3d/splits_s1/scannet20_s1_f${FOLD}_k${SHOT}.json" \
    --ckpt "$ROOT/exp/scannet_s1/ptv3_s1_f${FOLD}_base/model/model_best.pth" \
    --cache-dir "/6TB/jh/ws_local/data/ws_ss_cache_s1/f${FOLD}" \
    --pseudo-npz "$PSEUDO_CLEAN/f${FOLD}_k${SHOT}/sp0/ocsb_nocsr_nogeo.npz" \
    --prep-cache "$ROOT/exp/scannet_prep/prep_f${FOLD}_dec0_dec2.pt" \
    --full-sp-dir "$ROOT/data/scannet_full_sp/f${FOLD}" \
    --method ocsb_v1 --layer dec0_dec2 --split-id 0 --joint-head --base-replay 0.5 \
    --steps 1000 --grad-accum 2 --lr-enc 1e-4 --lr-dec 3e-4 --lr-head 3e-3 \
    --online-clean-verify --online-clean-mode "$MODE" \
    --eval-every 500 --out-json "$OUTD/${NAME}.json" \
    > "$OUTD/${NAME}.log" 2>&1 < /dev/null &
  PIDS+=($!)
}

run_arm 0 0 1 head_v2  "$OUT_HV2" sn20_f0_1s_s0_online_head_v2_gen
run_arm 1 1 1 head_v2  "$OUT_HV2" sn20_f1_1s_s0_online_head_v2_gen
run_arm 2 0 5 head_v2  "$OUT_HV2" sn20_f0_5s_s0_online_head_v2_gen
run_arm 3 1 5 head_v2  "$OUT_HV2" sn20_f1_5s_s0_online_head_v2_gen

run_arm 4 0 1 proto_v2 "$OUT_PV2" sn20_f0_1s_s0_online_proto_v2_gen
run_arm 5 1 1 proto_v2 "$OUT_PV2" sn20_f1_1s_s0_online_proto_v2_gen
run_arm 6 0 5 proto_v2 "$OUT_PV2" sn20_f0_5s_s0_online_proto_v2_gen
run_arm 7 1 5 proto_v2 "$OUT_PV2" sn20_f1_5s_s0_online_proto_v2_gen

echo "LAUNCHED SN20_ONLINE_CLEAN_W2 8 PIDS: ${PIDS[*]}"
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=$((FAIL + 1))
done
echo "ALL_SN20_ONLINE_CLEAN_W2_8_DONE fail=$FAIL"
exit $FAIL
