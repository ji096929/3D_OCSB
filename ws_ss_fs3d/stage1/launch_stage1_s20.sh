#!/bin/bash
set -e
cd /data01/jh/code/GFS-VL
export PYTHONPATH=/data01/jh/code/3D_OCSB_v2:/data01/jh/code/GFS-VL:/data01/jh/code/GFS-VL/pointcept/models/PLA
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=/data01/jh/conda_envs/gfs_vl/bin/python
NC=/data01/jh/tools/numactl/usr/bin/numactl

mkdir -p /data01/jh/exp/ws_ss_fs3d/ptv3_s20_f0_base /data01/jh/exp/ws_ss_fs3d/ptv3_s20_f1_base

TRAIN=/data01/jh/code/3D_OCSB_v2/ws_ss_fs3d/stage1/train_stage1.py

# Fold-0 Base-only PTv3 on A6000 pair (0, 1)
CUDA_VISIBLE_DEVICES=GPU-8ea65afc-1652-0af2-8dbd-dac776e9cf08,GPU-db4b5085-e4a2-0c20-1c46-20273faf4592 \
nohup $NC --cpunodebind=0 $PY $TRAIN \
  --config-file /data01/jh/code/3D_OCSB_v2/ws_ss_fs3d/stage1/ptv3_s20_f0_base.py \
  --num-gpus 2 --dist-url tcp://127.0.0.1:29601 \
  --options save_path=/data01/jh/exp/ws_ss_fs3d/ptv3_s20_f0_base seed=42 \
  </dev/null > /data01/jh/exp/ws_ss_fs3d/ptv3_s20_f0_base/launch.log 2>&1 &

sleep 6

# Fold-1 Base-only PTv3 on A6000 pair (4, 5)
CUDA_VISIBLE_DEVICES=GPU-880bb2b3-1a85-c20b-56be-3589d20f3064,GPU-39317709-7096-1d39-3d4e-31f84f9776ba \
nohup $NC --cpunodebind=1 $PY $TRAIN \
  --config-file /data01/jh/code/3D_OCSB_v2/ws_ss_fs3d/stage1/ptv3_s20_f1_base.py \
  --num-gpus 2 --dist-url tcp://127.0.0.1:29602 \
  --options save_path=/data01/jh/exp/ws_ss_fs3d/ptv3_s20_f1_base seed=42 \
  </dev/null > /data01/jh/exp/ws_ss_fs3d/ptv3_s20_f1_base/launch.log 2>&1 &

sleep 3
pgrep -af "ptv3_s20_f[01]_base" | cut -c1-140
