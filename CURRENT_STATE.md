# WS-SS-FS3D 当前状态与唯一操作入口

> **更新日期**：2026-12-07 | **唯一开发仓库**：`E:\files\matser_stage\experiment\3D_OCSB`（分支 **`feat/ws-ss-fs3d`**）
> 本页只保留“离开对话框后 1 分钟内自主同步、跑实验、看全部结果”所需的全部核心信息。
> **必读长期台账（有效机制 + 已证伪失败教训，防止压缩后重复踩坑）**：`ws_ss_fs3d/docs/EXPERIMENTS_AND_LESSONS.md`

---

## 一、三端唯一路径地图

| 位置 | 角色 | 代码路径 | 数据 / 权重 / 实验目录 |
| :--- | :--- | :--- | :--- |
| **本地 Windows** | 唯一编辑与 Git 源头 | `E:\files\matser_stage\experiment\3D_OCSB` (`feat/ws-ss-fs3d`) | 外部参考：`..\third_party\`；只读依赖：`..\GFS-VL\`；历史归档：`.\legacy\`、`..\_legacy_diag\` |
| **主力训练机 `jh170`**<br>*(8×RTX 3090)* | 常规微调与评测 | `/6TB/jh/s3dis_local/code/3D_OCSB_v2` *(纯 Git `updateInstead` + 自动编译钩子)* | 权重与实验：`/6TB/jh/s3dis_local/exp/`<br>数据：`/6TB/jh/s3dis_local/data/` + `/6TB/jh/ws_local/data/`<br>Python：`/6TB/jh/conda_envs/gfs_vl/bin/python` (`env_jh170.txt`) |
| **共享大显存训练机 `jh`**<br>*(6×A6000 + 2×6000 Ada，48GB)* | 空闲卡并行训练、评测与 VLM 特征提取 | `/data01/jh/code/3D_OCSB_v2` *(纯 Git `updateInstead` 同步)* | 数据与实验：`/data01/jh/data/`、`/data01/jh/exp/`<br>Python：`/data01/jh/conda_envs/gfs_vl/bin/python`<br>`RegionPLC` 权重与 VLM 缓存：`/data01/jh/code/GFS-VL/pretrain_weights/`、`/data01/jh/exp/vlm_probe/`<br>*(注：共享机启动训练前须先查 `nvidia-smi` 选空卡并设置 `export CUDA_DEVICE_ORDER=PCI_BUS_ID`)* |

---

## 二、常用 3 条标准命令（离开对话框直接用）

### 1. 纯 Git 同步本地代码到服务器（彻底告别手动 `scp`）
```powershell
cd E:\files\matser_stage\experiment\3D_OCSB
git add -A && git commit -m "你的提交说明"
.\ws_ss_fs3d\scripts\sync_to_server.ps1 -Remote jh170   # 同步到 jh170（自动检出 + py_compile）
.\ws_ss_fs3d\scripts\sync_to_server.ps1 -Remote jh      # 需要时同步到 jh
```

### 2. 一键查看 `jh170` / `jh` 显卡占用 + 全部实验总表
```powershell
python ws_ss_fs3d/scripts/summarize_exp.py --remote jh170        # 查看 jh170 活跃主实验
python ws_ss_fs3d/scripts/summarize_exp.py --remote jh           # 查看 jh 显卡与实验目录
python ws_ss_fs3d/scripts/summarize_exp.py --remote jh170 --all  # 包含历史归档 _archive_probes
# 或使用本地可视化网页监控台：cd ..\exp_dashboard && .\start.ps1
```

### 3. 在 `jh170` 或 `jh` 空闲卡上启动标准实验（脚本自动识别本机路径）
```bash
# 纯 3D 主线（ScanNet-20，GPU 2，Fold 0，5-shot，split 0）
bash ws_ss_fs3d/scripts/run_scannet_pure3d.sh 2 0 5 0 <out_dir>

# 多模态路线（ScanNet-20，mode = gfsvl / gfsvl_plus / mm_nobridge / mm_ocsb）
bash ws_ss_fs3d/scripts/run_scannet_mm.sh 2 0 5 mm_ocsb <out_dir>

# S3DIS（method = s_only / scope_adapted / oracle / ocsb_v3 等）
bash ws_ss_fs3d/scripts/run_s3dis.sh 2 0 5 0 ocsb_v3 <out_dir>
```

---

## 三、重构后的清晰代码分层（`ws_ss_fs3d/` 内零废弃死代码，历史均在 `legacy/`）

```text
ws_ss_fs3d/
├── core/        # 公共底层：paths.py(统一路径)、losses.py(全部损失)、ptv3_extractor.py、aug3d.py、eval.py、superpoints.py
├── data/        # 统一数据层：datasets.py(ScanNet-20 读取、体素裁剪、支持集与全分辨率验证集加载)
├── methods/     # 纯算法层：prototypes.py(原型与负对照)、bridging.py(纯 3D 桥接)、multimodal.py(MM-3D-OCSB / GFS-VL / GFS-VL+)
├── engine/      # 训练引擎层：models.py(FullBackbonePTv3 与余弦头)、trainer.py(唯一精简单阶段训练器，~350 行)
├── baselines/   # 方案 1 有效基线（train_full_ptv3_s1.py、baseline_utils.py、mine_u_pseudo_s1.py、mine_dec0_fast.py）
├── s3dis/       # S3DIS 缓存提取与全 8 行统一训练脚本（train_s3dis_all.py，已复用公共层并接入 ELR+正交）
├── stage1/      # 方案 1 四套 40% 基类预训练配置与脚本
├── splits_s1/   # 冻结的 40:60 零泄露划分 JSON（ScanNet-20 与 S3DIS）
├── scripts/     # 全部标准运行、纯 Git 同步、一键总表（summarize_exp.py）与 VLM 打包（scripts/vlm/）
├── tests/       # 方案 1 零泄露单元测试
├── docs/        # 5 份核心有效报告（历史阶段日志已收拢至 docs/archive/）
├── ASSETS.md    # 服务器数据、缓存与模型权重精确路径清单
└── env_jh170.txt
```

---

## 四、当前已核验核心主表（`ScanNet-20`，官方 312 场景全分辨率新类 `mIoU %`，`split 0`）

| 路线与方法 | F0 1s | F1 1s | **1s 均值** | F0 5s | F1 5s | **5s 均值** | 所在目录（`jh170:exp/`） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 纯 3D 最强基线 `SCOPE` (CVPR'26) | `17.97` | `7.93` | `12.95` | `26.10` | `20.00` | `23.05` | 见 `ws_ss_fs3d/docs/` 5-split 主表 |
| **纯 3D `3D-OCSB`** (`Focal 0.50 + ELR + 正交`) | `23.99` | `10.58` | **`17.29`** (`+4.34`) | `31.82` | `22.95` | **`27.39`** (`+4.34`) | `cross_domain_s1_8gpu/`, `prune_s1_7gpu/` |
| 多模态 `GFS-VL` (`u=0.25`, `Focal 0.50`) | `28.59` | `19.26` | `23.93` | `31.09` | `27.99` | `29.54` | `mm_showdown_8gpu/` |
| 多模态 `MM-3D-OCSB` (`u=0.25`, `Focal 0.50`) | `31.43` | `25.87` | **`28.65`** (`+4.73`) | `32.58` | `28.82` | **`30.70`** (`+1.16`) | `mm_showdown_8gpu/` |
| 多模态解锁引擎 `GFS-VL` (`u=1.0+均衡+Lov0.5`, 1k 步) | — | — | — | `36.34` | `25.20` | `30.77` | `mm_unlocked_8gpu/` |
| 多模态解锁引擎 `MM-3D-OCSB` (`u=1.0+均衡+Lov0.5`, 1k/2k 步) | `35.55` | `24.87` | `30.21` | `39.40` (`2k: 41.33`) | `26.88` (`2k: 30.41`) | `33.14` (`2k: 35.87`) | `mm_unlocked_8gpu/` |
| 多模态背景修正 `GFS-VL` (`u=1.0+均衡+Lov0.5`, `bg=1.0`, 1k 步) | — | — | — | `37.50` (`P64.6/R70.9`) | `26.47` (`P49.8/R62.8`) | `31.99` | `mm_bg_fix_6gpu/` |
| 多模态背景修正 `MM-3D-OCSB` (`u=1.0+均衡+Lov0.5`, `bg=1.0`, 1k 步) | `34.24` (`P72.3/R67.7`) | **`26.18`** (`P51.1/R66.2`) | **`30.21`** | `38.97` (`bce05: 39.30`) | **`28.02`** (`bce05: 27.53`) | **`33.50`** | `mm_bg_fix_6gpu/`, `mm_fair_attr_8gpu/` |
| 严格公平对照 `GFS-VL+` *(配 10 双空间基类原型+ELR+正交, `bg=1.0`)* | `34.76` (`P71.7/R67.0`) | `20.53` (`P51.4/R62.2`) | `27.65` | `39.26` (`P68.5/R70.7`) | `27.52` (`P53.4/R65.7`) | `33.39` | `mm_fair_attr_8gpu/` |
| 去桥接消融 `MM-NoBridge` *(双空间 10 基类+350 刷新，无桥接)* | — | — | — | `39.25` (`P71.1/R70.1`) | `27.54` (`P53.1/R63.7`) | `33.40` | `mm_fair_attr_8gpu/` |

---

## 五、下一步精简待办（做完即收口写论文）

1. **基于 `mm_fair_attr_8gpu/` 公平归因结论定稿叙事方向**（纯 3D 1s/5s 稳定领先 `SCOPE` `+4.34`；多模态 1s 领先加强版 `GFS-VL+` `+2.57`，但 5s 两者打平 `33.50% vs 33.39%`，说明多模态 5s 增益主要来自 10 基类视觉原型过滤而非桥接）；
2. **先画核心逻辑框架图做减法**，再补齐 `ScanNet-20` 多划分均值 ± 标准差与第二个数据集 **`S3DIS`**；
3. **补 1 张核心消融表 + 3–4 组点云可视化对比图**，进入英文初稿写作。
