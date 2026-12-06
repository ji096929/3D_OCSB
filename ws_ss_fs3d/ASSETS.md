# 数据、缓存与模型权重资产清单（Git 跟踪路径索引，大二进制文件不入库）

> **原则**：所有代码与启动/汇总脚本全部纳入 `3D_OCSB` Git 管理；几十 GB 级原始数据、预提取特征缓存和模型权重只在此表登记**精确路径、占用空间与重建命令**。

---

## 一、主力训练机 `jh170`（8×RTX 3090）

### 1. 第一阶段 40% 基类预训练权重（`Point Transformer V3`，零泄露）
| 资产 | 精确路径 | 体积 | 对应构建脚本 |
| :--- | :--- | :---: | :--- |
| ScanNet-20 Fold-0 基类权重 | `/6TB/jh/s3dis_local/exp/scannet_s1/ptv3_s1_f0_base/model/model_best.pth` | ~550 MB | `ws_ss_fs3d/stage1/` |
| ScanNet-20 Fold-1 基类权重 | `/6TB/jh/s3dis_local/exp/scannet_s1/ptv3_s1_f1_base/model/model_best.pth` | ~550 MB | `ws_ss_fs3d/stage1/` |
| S3DIS Fold-0 基类权重 | `/6TB/jh/s3dis_local/exp/ptv3_s3dis_s1_f0_base/model/model_best.pth` | ~1.1 GB | `ws_ss_fs3d/s3dis/` |
| S3DIS Fold-1 基类权重 | `/6TB/jh/s3dis_local/exp/ptv3_s3dis_s1_f1_base/model/model_best.pth` | ~1.1 GB | `ws_ss_fs3d/s3dis/` |

### 2. 数据集与预提取超点/多模态缓存
| 资产 | 精确路径 | 体积 | 说明与重建脚本 |
| :--- | :--- | :---: | :--- |
| ScanNet-20 原始处理数据 | `/6TB/jh/ws_local/data/scannet200_gfs/` | 12 GB | 1,201 训练 + 312 验证原始场景 |
| ScanNet-20 体素/逆映射缓存 | `/6TB/jh/ws_local/data/ws_ss_cache_s1/f{0,1}/` | 1.4 GB | 供微调快速读体素逆索引 |
| ScanNet-20 全超点 `dec0_dec2` 缓存 | `/6TB/jh/s3dis_local/data/scannet_full_sp/f{0,1}/` | 5.6 GB | 供 Step-0 / 刷新读超点索引 |
| ScanNet-20 Step-0 `.pt` 打包缓存 | `/6TB/jh/s3dis_local/exp/scannet_prep/prep_f{0,1}_dec0_dec2.pt` | 2.1 GB | 秒级启动 Step-0 桥接 |
| ScanNet-20 RegionPLC 多模态包 | `/6TB/jh/s3dis_local/exp/vlm_probe/scannet20_vlm_s0_pack.pt` | 1.5 GB | 由 `ws_ss_fs3d/scripts/vlm/pack_vlm_for_jh170.py` 生成 |
| S3DIS RegionPLC 多模态包 | `/6TB/jh/s3dis_local/exp/vlm_probe/s3dis_vlm_s0_pack.pt` | 146 MB | 由 `ws_ss_fs3d/scripts/vlm/extract_vlm_s3dis.py` 生成 |
| RegionPLC 与 CLIP 离线权重 | `/6TB/jh/s3dis_local/code/GFS-VL/pretrain_weights/sparseunet32_636.pth`、`/home/jh/.cache/clip/ViT-B-32.pt` | 454 MB | 供 `jh170` 原生提取多模态特征 |
| S3DIS 原始数据与缓存 | `/6TB/jh/s3dis_local/data/{s3dis, s3dis_cache, s3dis_pseudo_dec0}` | 26.8 GB | S3DIS 全 6-way 1/5-shot 数据与伪标签 |
| S3DIS Step-0 `.pt` 打包缓存 | `/6TB/jh/s3dis_local/exp/s3dis_prep/prep_s3dis_f{0,1}_dec0_dec2.pt` | 159 MB | 秒级启动 S3DIS `ocsb_v3` |
| Python 环境与 cuDNN | `/6TB/jh/conda_envs/gfs_vl/` + `/6TB/jh/s3dis_local/cudnn9_lib/` | — | 精确包清单已入 Git：`ws_ss_fs3d/env_jh170.txt` |

### 3. 有效主实验结果目录（历史探针已归入 `exp/_archive_probes/`）
- `/6TB/jh/s3dis_local/exp/cross_domain_s1_8gpu/`、`/6TB/jh/s3dis_local/exp/prune_s1_7gpu/`：纯 3D 主线与减法消融
- `/6TB/jh/s3dis_local/exp/mm_showdown_8gpu/`：多模态初轮 `u=0.25` 对决
- `/6TB/jh/s3dis_local/exp/mm_unlocked_8gpu/`：多模态解锁引擎 `u=1.0` 1k / 2k 步对决
- `/6TB/jh/s3dis_local/exp/mm_bg_fix_6gpu/`：多模态背景配比修正 6 路对照
- `/6TB/jh/s3dis_local/exp/mm_fair_attr_8gpu/`：严格公平归因 8 路对决（`GFS-VL+` vs `MM 无桥` vs `MM 含桥`）
- `/6TB/jh/s3dis_local/exp/s3dis_main_5split/`：S3DIS 5 划分基线结果

---

## 二、共享大显存训练机 `jh`（6×A6000 + 2×6000 Ada，48GB）

> **定位**：有空闲显卡时可直接用于并行训练与评测（如大显存任务或多组并发），同时承担 `RegionPLC` 多模态特征提取。启动任务前须先检查 `nvidia-smi` 选空卡并设置 `export CUDA_DEVICE_ORDER=PCI_BUS_ID`。

| 资产 | 精确路径 | 说明 |
| :--- | :--- | :--- |
| Python 训练环境 | `/data01/jh/conda_envs/gfs_vl/bin/python` | 可直接运行纯 3D 与多模态训练脚本 |
| ScanNet-20 原始处理数据与体素缓存 | `/data01/jh/data/scannet200_gfs/`、`/data01/jh/data/ws_ss_cache_s1/` | 支持直接微调训练（超点/打包缓存见 `jh170` 或 `/nas_data/jh_ws_ss/`） |
| S3DIS 原始处理数据 | `/data01/jh/data/s3dis/` | 支持 S3DIS 缓存提取与微调 |
| 4 套基类预训练权重 | `/data01/jh/exp/ws_ss_fs3d_s1/ptv3_*_base/` | 与 `jh170` 同源 |
| `RegionPLC` 预训练权重 | `/data01/jh/code/GFS-VL/pretrain_weights/sparseunet32_636.pth` | `GFS-VL` 同款 3D-VLM 权重 |
| 离线 `CLIP ViT-B/32` 权重 | `/home/jh/.cache/clip/ViT-B-32.pt` | 20 类文本编码 |
| ScanNet 1,201 场景原始 VLM 缓存 | `/data01/jh/exp/vlm_probe/scannet20_regionplc_sp.pt` | 由 `ws_ss_fs3d/scripts/vlm/extract_vlm_scannet.py` 生成 |
| ScanNet 打包 VLM 缓存 | `/data01/jh/exp/vlm_probe/scannet20_vlm_s0_pack.pt` | 与 `jh170` 同源 |
| 早期广义少样本历史权重（只留档） | `/data01/jh/code/GFS-VL/exp/`（379 GB） | 早期历史归档，当前课题不使用 |
