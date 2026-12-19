# 纯三维广义少样本点云语义分割（Pure-3D GFS-PCS）当前状态与唯一操作入口

> **更新日期**：2026-12-19 | **唯一开发仓库**：`E:\files\matser_stage\experiment\3D_OCSB`（分支 **`main`**，代码基线 `1e2d10d`，方法冻结版本 `33e1bb9`）  
> 本页仅保留跨端同步、启动实验、查看结果及定位核心文档所需的全部信息。

---

## 一、三端唯一路径地图

| 位置 | 角色 | 代码路径 | 数据 / 权重 / 实验目录 |
| :--- | :--- | :--- | :--- |
| **本地 Windows** | 唯一编辑与 Git 源头 | `E:\files\matser_stage\experiment\3D_OCSB`（`main`） | 外部参考：`..\third_party\`；冻结依赖：`..\GFS-VL\`；结果 JSON 归档：`..\_goal_reviews\`；历史归档：`.\legacy\`、`..\_legacy_diag\` |
| **主力训练机 `jh170`**<br>*(8×RTX 3090)* | 常规微调、消融与评测 | `/6TB/jh/s3dis_local/code/3D_OCSB_v2`（`main`，纯 Git `updateInstead` + 自动编译钩子） | 权重与实验：`/6TB/jh/s3dis_local/exp/` *(注意 `/6TB` 已用 97%，剩余 275G)*<br>高速盘缓存：`/var/tmp/jh_ssd/` *(剩余 228G，重启不清空)*；共享归档：`/nas_data/jh_ws_ss/` *(剩余 57T)*<br>数据：`/6TB/jh/s3dis_local/data/` + `/6TB/jh/ws_local/data/`；Python：`/6TB/jh/conda_envs/gfs_vl/bin/python` |
| **共享大显存训练机 `jh`**<br>*(6×A6000 + 2×6000 Ada，48GB)* | 空闲卡并行训练与 `RegionPLC` 对照 | `/data01/jh/code/3D_OCSB_v2`（`main`，纯 Git `updateInstead` + 自动编译钩子） | 数据与实验：`/data01/jh/data/`、`/data01/jh/exp/`；Python：`/data01/jh/conda_envs/gfs_vl/bin/python`<br>`GFS-VL` 冻结仓：`/data01/jh/code/GFS-VL`（`cut2-sym-readout @ d8bc7a6`，12 月未合入实验归档于 `archive/jh-exp-202612 @ 396db73`）<br>`RegionPLC` 权重：`/data01/jh/code/GFS-VL/pretrain_weights/sparseunet32_636.pth`<br>*(启动前先查 `nvidia-smi` 选空卡并设置 `export CUDA_DEVICE_ORDER=PCI_BUS_ID`)* |

*(本地原 `3D_ObjGFS`、`3D_ObjGFS_exp`、`3D_ObjGFS_std` 三个 worktree 已在确认全部改动归档后移除，分支历史已完整快进合入 `main`。)*

---

## 二、标准同步与监控命令

### 1. 纯 Git 同步本地代码至远端
```powershell
cd E:\files\matser_stage\experiment\3D_OCSB
git add -A && git commit -m "你的提交说明"
.\ws_ss_fs3d\scripts\sync_to_server.ps1 -Remote jh170   # 同步到 jh170（自动检出 + py_compile）
.\ws_ss_fs3d\scripts\sync_to_server.ps1 -Remote jh      # 同步到 jh
```

### 2. 远端任务启动与四维早停监控
所有远端后台训练必须使用单卡隔离（`CUDA_VISIBLE_DEVICES=<健康逻辑索引>`、进程内固定 `--gpu 0`、`OMP_NUM_THREADS=2`），启动前清理同名旧 `.json / .log / .exit`，并生成 `$OUT/batch_manifest.tsv`：
```bash
# 经包装脚本启动（自动记录真实退出码到 <name>.exit）
bash ws_ss_fs3d/scripts/launch_job.sh <name> <log_path> <exit_path> <cmd...>

# 先确认全部任务打印 [FIRST_STEP_OK]（首步前反向更新健康检查）
bash ws_ss_fs3d/scripts/watch_batch.sh --gate <batch_manifest.tsv> 300

# 转入后台事件等待（退出码 0=全过 / 10=异常退出 / 11=运行报错 / 12=日志卡死）
bash ws_ss_fs3d/scripts/watch_batch.sh <batch_manifest.tsv>
```

### 3. 本地实验总表查看
```powershell
python ws_ss_fs3d/scripts/summarize_exp.py --remote jh170
# 或启动本地监控面板：cd ..\exp_dashboard && .\start.ps1
```

---

## 三、当前冻结基准结果摘要（提交 `33e1bb9` / `1e2d10d`）

协议严格对齐 `GFS-VL`（CVPR 2025）公开设定：100% 纯三维输入（零二维图像、零文本/CLIP 先验、零外部视觉语言模型），阶段二沿用官方 `PTv3` 骨干、阶段一线性分类头、共用官方 `NB-Mix` 支持集贴块与标准加权交叉熵（`epochs=20`，有效批大小 `12`，`pl_weight_scale=1.0`，`pl_const_weight=-1.0`）。`1e2d10d` 仅在 `33e1bb9` 之上新增 `--level sp` 与 `--no-whiten` 消融导出开关，默认行为完全一致。

| 数据集（基类/新类） | 方法 | 模态 / 外部先验 | 评测折次 | `mIoU-B` (%) | `mIoU-N` (%) | `HM` (%) |
| :--- | :--- | :--- | :--- |---:|---:|---:|
| **ScanNet++** (12/18，未见域) | `GW`（CVPR 2025 论文） | 100% 纯三维 | 官方 5 折 | — | — | 18.15 |
| | `GFS-VL`（CVPR 2025 论文） | 3D + VLM (`RegionPLC`) | 官方 5 折 | — | — | 31.82 |
| | 同底座 `support_only` | 100% 纯三维 | `r10` 3 种子 | 61.58 ± 0.89 | 21.30 ± 0.69 | 31.65 ± 0.87 |
| | **当前冻结版 `Full (33e1bb9)`** | **100% 纯三维** | **官方 5 折** | **63.70 ± 0.84** | **25.83 ± 3.59** | **36.65 ± 3.72** |
| **ScanNet200** (12/45，同域) | `GW`（CVPR 2025 论文） | 100% 纯三维 | 官方 5 折 | — | — | 14.55 |
| | `GFS-VL`（CVPR 2025 论文） | 3D + 同域 VLM (`RegionPLC`) | 官方 5 折 | — | — | 43.12 |
| | 同底座 `support_only` | 100% 纯三维 | `r10` 单折 | 65.86 | 14.68 | 24.01 |
| | **当前冻结版 `Full (33e1bb9)`** | **100% 纯三维** | **官方 5 折** | **67.61 ± 1.02** | **21.18 ± 1.86** | **32.21 ± 2.11** |

- `ScanNet++ 5-shot` 全部 5 折均超过含外部三维视觉语言模型的 `GFS-VL` 官方五折均值（`+4.83% HM`），领先纯三维 `GW` `+18.50% HM`。
- `ScanNet200 5-shot` 领先纯三维 `GW` `+17.66% HM`，较同底座 `support_only` 提升 `+8.20% HM`。
- 完整四项设定（`ScanNet++ / ScanNet200 × 5-shot / 1-shot`）四步消融、多种子统计与三轮独立审查记录见 [PURE3D_GFS_STD_SUMMARY.md](ws_ss_fs3d/docs/PURE3D_GFS_STD_SUMMARY.md)。

---

## 四、代码目录与核心文档索引

```text
ws_ss_fs3d/
├── std_gfs/     # 当前冻结基准主力代码：unified_bridge_clean.py、train_scannetpp_std.py、train_scannet200_std.py、gpu_augment.py
├── obj_gfs/     # 前期物体级区域合并与图桥接模块（cache_semgeom_regions.py、edge_cutter.py 等，供模块 A 复用）
├── core/        # 公共底层：paths.py、losses.py、ptv3_extractor.py、aug3d.py、eval.py、superpoints.py
├── data/        # ScanNet-20 数据读取与验证加载
├── methods/     # 早期方法原型与对照实现
├── engine/      # 早期训练引擎
├── baselines/   # 方案 1 早期基线脚本
├── s3dis/       # S3DIS 缓存提取与训练脚本
├── scripts/     # sync_to_server.ps1、launch_job.sh、watch_batch.sh、summarize_exp.py 等
└── docs/        # 规范有效文档（历史阶段性报告统一收拢在 docs/archive/）
```

| 规范文档 | 用途说明 |
| :--- | :--- |
| [PURE3D_GFS_STD_SUMMARY.md](ws_ss_fs3d/docs/PURE3D_GFS_STD_SUMMARY.md) | 当前冻结基准（`33e1bb9`）完整方法说明、官方五折主表、四步消融与三轮独立审查结论 |
| [FALSIFICATION_LEDGER.md](ws_ss_fs3d/docs/FALSIFICATION_LEDGER.md) | 全项目已证伪方案与失败记录总台账（提出新改法前必查，禁止重复尝试） |
| [RESEARCH_BACKLOG.md](ws_ss_fs3d/docs/RESEARCH_BACKLOG.md) | 待补验证实验、流程精简项与结合证伪库/文献查重后更新的下一阶段研究方向 |
| [EXPERIMENTS_AND_LESSONS.md](ws_ss_fs3d/docs/EXPERIMENTS_AND_LESSONS.md) | 早期 `ScanNet-20 / S3DIS` `F1–F18` 失败记录原表（保留供交叉核查） |
| [LITERATURE_SURVEY_2024_2026.md](ws_ss_fs3d/docs/LITERATURE_SURVEY_2024_2026.md) | 2024–2026 相关顶会文献调研笔记 |
| [ASSETS.md](ws_ss_fs3d/ASSETS.md) | 服务器数据、特征缓存与预训练权重路径清单 |
| `ws_ss_fs3d/docs/archive/` | 过渡期与早期阶段报告归档（含 `PURE3D_OCSB_ATTRIBUTION_RECORD.md`、`OBJGFS_OASB_CSR_FINAL_REPORT.md`、`GENERALIZED_PURE3D_OCSB_REPORT.md`、`OCSB_V3_CROSS_DOMAIN_STAGE1_RESULTS.md`、`SCANNET20_DEC0_5SPLIT_BASELINES.md`、`SPLIT_BALANCE_AUDIT.md` 等） |
| `legacy/` | 早期 `COSeg` / `GFS-VL` 结论与未合入历史脚本（含 `legacy/GFS_VL_CONCLUSION.md`、`legacy/docs/ocsb_legacy/FINAL_VERDICT.md`、`legacy/ms_eq614_sr.py`） |
