# 纯三维广义少样本点云语义分割（Pure-3D GFS-PCS）当前状态与唯一操作入口

> **更新日期**：2026-12-23 | **唯一开发仓库**：`E:\files\matser_stage\experiment\3D_OCSB`（分支 **`main`**，重构与清理前完整快照标签 `archive/pre-cleanup-15a1989`）  
> 本页仅保留跨端同步、启动实验、查看结果及定位核心代码与文档所需的全部信息。

---

## 一、多端路径地图

| 位置 | 角色 | 代码路径 | 数据 / 权重 / 实验目录 |
| :--- | :--- | :--- | :--- |
| **本地 Windows** | 唯一编辑与 Git 源头 | `E:\files\matser_stage\experiment\3D_OCSB`（`main`） | 冻结依赖：`..\GFS-VL\`；结果 JSON 归档：`..\_goal_reviews\`；清理前快照：`git show archive/pre-cleanup-15a1989:<path>`（更早历史删改用 `git log --all --full-history -- <path>`） |
| **主力大显存机 `jh120` / `jh190`**<br>*(4×RTX 6000D, 84GB)* | 主力微调、离线导出与 5 折出表 | `/data/jinhan/code/3D_OCSB_v2`（`main`，工作树 `/data/jinhan/code/3D_ObjGFS_unified-ocsb-v2`） | 数据：`/data/jinhan/data/`（`ScanNetpp`、`ScanNetpp_1cm`、`scannet200_gfs`）<br>权重与缓存：`/data/jinhan/weights/`、`/data/jinhan/sc200_cache/`、`/data/jinhan/exp/`<br>Python：`/data/jinhan/conda_envs/gfs_sm120/bin/python` |
| **常规训练机 `jh170`**<br>*(8×RTX 3090)* | 补充微调与消融 | `/6TB/jh/s3dis_local/code/3D_OCSB_v2`（`main`） | 数据：`/6TB/jh/s3dis_local/data/`；缓存：`/var/tmp/jh_ssd/`；Python：`/6TB/jh/conda_envs/gfs_vl/bin/python` |
| **共享大显存机 `jh`**<br>*(6×A6000 + 2×6000 Ada, 48GB)* | `RegionPLC` 扩展对照 | `/data01/jh/code/3D_OCSB_v2`（`main`） | 数据与实验：`/data01/jh/data/`、`/data01/jh/exp/`；Python：`/data01/jh/conda_envs/gfs_vl/bin/python` |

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
├── core/        # 公共底层（5 文件）：paths.py、ptv3_extractor.py、superpoints.py、edge_cutter.py、graph_utils.py
├── std_gfs/     # 定型纯三维主流程（11 文件）：
│                #   数据与特征缓存：scannetpp_probe.py、scannet200_probe.py、mpos_support.py、bridge_state.py
│                #   阶段一离线桥接：unified_bridge_clean.py（无魔数 W2_Phi_c0.5_std1.0_br8 + vsup 虚拟支持图）
│                #   阶段二微调评测：stage2_decoupled.py（裸 M5）、gpu_augment.py、ptv3_fast_attn.py、build_val_cache.py、
│                #                   train_scannetpp_std.py、train_scannet200_std.py
├── scripts/     # 运维与监控脚本（4 文件）：launch_job.sh、watch_batch.sh、sync_to_server.ps1、summarize_exp.py
└── docs/        # 有效文档与历史报告归档（docs/archive/，含 GFS_VL_CONCLUSION.md 与 COSEG_FINAL_VERDICT.md）
```

*(历史 `legacy/` 目录、早期 `ScanNet-20 / S3DIS / obj_gfs` 探索代码、8 个近期探针脚本及重构前旧版代码均已从工作树移除，完整快照保存在 Git 标签 `archive/pre-cleanup-15a1989`；更早提交中删除的文件可通过 `git log --all --full-history -- <path>` 找回。)*

| 规范文档 | 用途说明 |
| :--- | :--- |
| [PURE3D_GFS_STD_SUMMARY.md](ws_ss_fs3d/docs/PURE3D_GFS_STD_SUMMARY.md) | 当前冻结基准（`33e1bb9`）完整方法说明、官方五折主表、四步消融与三轮独立审查结论 |
| [FALSIFICATION_LEDGER.md](ws_ss_fs3d/docs/FALSIFICATION_LEDGER.md) | 全项目已证伪方案与失败记录总台账（提出新改法前必查，禁止重复尝试） |
| [RESEARCH_BACKLOG.md](ws_ss_fs3d/docs/RESEARCH_BACKLOG.md) | 待补验证实验、流程精简项与结合证伪库/文献查重后更新的下一阶段研究方向 |
| [EXPERIMENTS_AND_LESSONS.md](ws_ss_fs3d/docs/EXPERIMENTS_AND_LESSONS.md) | 早期 `ScanNet-20 / S3DIS` `F1–F18` 失败记录原表（保留供交叉核查） |
| [LITERATURE_SURVEY_2024_2026.md](ws_ss_fs3d/docs/LITERATURE_SURVEY_2024_2026.md) | 2024–2026 相关顶会文献调研笔记 |
| [ASSETS.md](ws_ss_fs3d/ASSETS.md) | 服务器数据、特征缓存与预训练权重路径清单 |
| `ws_ss_fs3d/docs/archive/` | 过渡期与早期阶段报告归档（含 `COSEG_FINAL_VERDICT.md`、`GFS_VL_CONCLUSION.md`、`PURE3D_OCSB_ATTRIBUTION_RECORD.md`、`OBJGFS_OASB_CSR_FINAL_REPORT.md` 等）；重构与清理前完整代码快照见 Git 标签 `archive/pre-cleanup-15a1989` |
