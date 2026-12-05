# 纯 3D 整场景半监督小样本点云语义分割（WS-SS-FS3D / 3D-OCSB）项目导引

> **最后更新**：2026-12-05（Git 分支：`feat/ws-ss-fs3d`）  
> **用途**：供研究者与后续接手的 Agent 在 2 分钟内摸清当前实验协议、已完成结果、核心文献沉淀、服务器/共享盘路径及下一步路线图，避免重复查盘、重复跑实验或重读原始 PDF。

---

## 一、快速导航（核心文档索引）

| 文档 | 内容摘要 | 什么时候读 |
| :--- | :--- | :--- |
| [SCANNET20_DEC0_5SPLIT_BASELINES.md](docs/SCANNET20_DEC0_5SPLIT_BASELINES.md) | ScanNet-20 全部 **140 组标准 `dec0` 基线主表**（2 折 × 5 组划分 × 7 行，含均值 ± 标准差） | 对齐主表对比口径时必读 |
| [SPLIT_BALANCE_AUDIT.md](docs/SPLIT_BALANCE_AUDIT.md) | `40% : 60%` 四集合场景互斥切分及 ScanNet-20 / S3DIS 逐类均衡性核查 | 核查数据划分与协议细节时读 |
| [FAITHFUL_3D_OCSB_V1_PLAN.md](docs/FAITHFUL_3D_OCSB_V1_PLAN.md) | `3D-OCSB` 第一版（式 1–19）精确实现说明与独立审查修订项 | 核对 `ocsb_v1` 公式与代码细节时读 |
| [FAITHFUL_3D_OCSB_V1_RESULTS.md](docs/FAITHFUL_3D_OCSB_V1_RESULTS.md) | `3D-OCSB` 第一版在 ScanNet-20 `dec0` 与跨层 `dec0_dec2` 全部 4 设定的实测对照与排查结论 | 了解第一版基线锚点、跨层结果与短板时必读 |
| [LITERATURE_SURVEY_2024_2026.md](docs/LITERATURE_SURVEY_2024_2026.md) | **2023–2026 顶会文献与导师本地文献系统综述**（13 篇核心论文公式、优缺点及本地 PDF 路径） | 设计方法、写 Related Work 或避免重复调研时必读 |
| [OCSB_V2_INNOVATION_ROADMAP.md](docs/OCSB_V2_INNOVATION_ROADMAP.md) | **LME 稀释数学成因 + 精简定稿版 4 部件改进方案与按成功把握排序的验证路线图** | 开展 `3D-OCSB v2` 模块设计与实验时必读 |
| [OCSB_V2_ZERO_TRAIN_ABLATION.md](docs/OCSB_V2_ZERO_TRAIN_ABLATION.md) | **`3D-OCSB v2` 零训练逐项消融实测表（`dec0` & `dec0_dec2`）与尺度校准结论** | 回溯零训练消融与 `.pt` 缓存时读 |
| [OCSB_V2_STAGE1_RESULTS.md](docs/OCSB_V2_STAGE1_RESULTS.md) | **`3D-OCSB v2` 全骨干微调实测报告（`dec0` & `dec0_dec2` 完整对照与消融）** | 查看当前 `v2` 下游实测结果时必读 |
| [OCSB_V3_SINGLE_STAGE_DESIGN.md](docs/OCSB_V3_SINGLE_STAGE_DESIGN.md) | **`W_phi` 特征锥形收缩诊断、单阶段渐进训练与前景多原型重构方案** | 了解下一阶段设计机理时必读 |
| [OCSB_V3_SINGLE_STAGE_RESULTS.md](docs/OCSB_V3_SINGLE_STAGE_RESULTS.md) | **单阶段 1,000 步端到端 `3D-OCSB` 实测、双数据集 5 组划分主表与消融报告** | 查看 ScanNet-20（`16.25 / 23.70`）与 S3DIS（`23.23 / 36.09`）完整 5 组均值主表与消融归因时必读 |
| [RESEARCH_DIARY_2026_1130_1204.md](docs/RESEARCH_DIARY_2026_1130_1204.md) | **2026-11-30 至 2026-12-04 研究日记** | 快速回溯从重启纯 3D 整场景设定至今的完整演进脉络时读 |

---

## 二、当前冻结协议与核心锚点（严禁随意改动）

1. **任务定义**：纯 3D（不依赖 2D 视觉语言模型）整场景标准半监督小样本语义分割（ScanNet-20 `10-way 1/5-shot`，S3DIS `6-way 1/5-shot`）。
2. **四集合场景级严格互斥（`40% : 60%`）**：
   - `D_base`（40% 训练物理场景）：仅用于第一阶段基类 `Point Transformer V3` 预训练（新类全置 `-1`）及 `W_phi` 基类元训练；
   - `S`（支持集，从余下 60% 中抽样）：每新类严格 $K \in \{1, 5\}$ 个完整实例，同场景未选中新类置 `-1`、非新类作背景 `0`；
   - `U`（无标注场景池，余下 60% 其余全部场景）：全量抹除标签用于半监督挖掘；
   - `Q`（官方全分辨率验证集，ScanNet-20 全部 312 个场景）：仅用于最终累积新类 mIoU 评测。
3. **统一第二阶段微调引擎**：`baselines/train_full_ptv3_s1.py`（解冻全骨干 `PTv3`，1,000 步、等效批大小 2、有标注分支按类均衡 CE + 0.5 Lovász、无标注分支逐点置信度加权 CE、`u-weight=0.5`）。
4. **第 0 组划分核心实测锚点（`dec0` 默认末层，312 验证场景 mIoU %）**：
   - 仅支持集微调：`F0 1s 12.41 / F0 5s 19.87 / F1 1s 4.14 / F1 5s 16.12`（两折均值 `8.28 / 18.00`）；
   - `SCOPE` 适配版（最强基线）：`F0 1s 17.97 / F0 5s 26.10 / F1 1s 7.93 / F1 5s 20.00`（两折均值 `12.95 / 23.05`）；
   - `3D-OCSB` 第一版（式 1–19 含 $W_\phi$）：`F0 1s 16.16 / F0 5s 25.03 / F1 1s 7.59 / F1 5s 16.27`（两折均值 `11.88 / 20.65`）；
   - `3D-OCSB v2` 两轮渐进式迭代（免阈值背景等量采样，无跨层消融）：`F0 1s 19.38 / F0 5s 27.42 / F1 1s 7.27 / F1 5s 19.02`（两折均值 **`13.33 / 23.22`**，在 1-shot 与 5-shot 两折均值上均已超过 `SCOPE`）；
   - `3D-OCSB v2` 两轮渐进式迭代（免阈值背景等量采样，跨层 `dec0_dec2`）：`F0 1s 21.12 / F1 1s 10.42`（1-shot 均值 `15.77`）、`F0 5s 28.66 / F1 5s 18.49`（5-shot 均值 `23.58`）；
   - **单阶段端到端 `3D-OCSB`（仅 1,000 步，第 350 步 EMA 在线刷新 + $\mathcal{L}_{\text{omit}}$ + $\mathcal{L}_{\text{select}}$ + 支持集多原型 + 补齐漏区 + 按类中位截断配额，跨层 `dec0_dec2`）**：`F0 1s 21.10 / F1 1s 9.95`（1-shot 均值 **`15.53`**，`+2.58` vs `SCOPE`）、`F0 5s 30.72 / F1 5s 20.50`（5-shot 均值 **`25.61`**，`+2.56` vs `SCOPE`），全部 4 组设定均高于 `SCOPE`（详见 [OCSB_V3_SINGLE_STAGE_RESULTS.md](docs/OCSB_V3_SINGLE_STAGE_RESULTS.md)）。

---

## 三、代码目录结构

```text
ws_ss_fs3d/
├── core/            # 划分构建、PTv3 特征/超点缓存提取、全分辨率评测器、3D 强弱增强
├── stage1/          # 第一阶段 40% D_base 仅基类预训练脚本
├── baselines/       # 140 组标准基线挖掘与统一全骨干 PTv3 微调引擎 (train_full_ptv3_s1.py)
├── ocsb_v1/         # 3D-OCSB 第一版完整式 (1)-(19) 实现 (ocsb_core.py, train_wphi_base.py, export_ocsb_banks.py)
├── ocsb_v2/         # 3D-OCSB v2/v3 核心算法、单阶段端到端训练与多原型消融 (train_ocsb_single_stage.py 等)
├── s3dis/           # S3DIS 缓存提取、dec0 基线挖掘与 8 行主表统一训练脚本 (train_s3dis_all.py 等)
├── splits_s1/       # 冻结的 40:60 划分 JSON (ScanNet-20 & S3DIS)
└── docs/            # 全部方案、实测报告、文献综述与 v2 路线图
```

---

## 四、计算节点与共享存储速查

- **主力训练节点 `jh170`（8× RTX 3090 24 GB）**：
  - Python 环境：`/6TB/jh/conda_envs/gfs_vl/bin/python`（运行前需在 `LD_LIBRARY_PATH` 中补全 `site-packages/nvidia/*/lib`、`gfs_vl/lib`、`/nas_data/jh_ws_ss/cudnn9_lib` 与 `/usr/local/cuda*/lib64`）；
  - 环境变量：`WS_BASE_DIR=/6TB/jh/ws_local`（代码目录软链至共享盘，`/6TB` 空间接近满载，大文件一律写入 `/nas_data`）。
- **跨节点共享盘 `/nas_data/jh_ws_ss/`（68 TB 空闲，`jh` 与 `jh170` 互通）**：
  - 代码同步目录：`/nas_data/jh_ws_ss/code/3D_OCSB_v2/ws_ss_fs3d/`；
  - 完整 92 GB 体素级特征与超点缓存（`f0` 与 `f1` 各 1,201 个场景）：`/nas_data/jh_ws_ss/data/ws_ss_cache_s1_full/`；
  - **2 秒级超点预计算 `.pt` 缓存（固定特征零训练筛选直接复用）**：`/nas_data/jh_ws_ss/exp/ocsb_v2_ablate/prep_f{0,1}_{dec0,dec0_dec2}.pt`（`dec0` 约 `630 MB`，`dec0_dec2` 约 `1.1 GB`）；
  - `3D-OCSB` 导出的伪标签库：`/nas_data/jh_ws_ss/data/ws_ss_pseudo_ocsb_v1/`；
  - 基类元训练权重 $W_\phi$：`/nas_data/jh_ws_ss/exp/ocsb_v1_wphi/{f0,f1}/`；
  - 第一版训练结果：`dec0` 位于 `/nas_data/jh_ws_ss/exp/ocsb_v1_train/`，`dec0_dec2` 位于 `/nas_data/jh_ws_ss/exp/ocsb_v1_train_d2/`；
  - 第二版伪标签库与训练结果：`/nas_data/jh_ws_ss/data/ws_ss_pseudo_ocsb_v2_r2eq/`、`/nas_data/jh_ws_ss/exp/ocsb_v2_round2eq_train/`（两轮基线）；`/nas_data/jh_ws_ss/exp/ocsb_v3_single_stage/`、`ocsb_v3_ss_r350/`、`ocsb_v3_ss_ablate/`、`ocsb_v3_ss_both/`（单阶段端到端、组件消融与多原型联合结果）；`/nas_data/jh_ws_ss/exp/ocsb_mp_ablate/`（多原型与无桥接归因对照）。
  - 第二版零训练消融 JSON：`/nas_data/jh_ws_ss/exp/ocsb_v2_ablate/ablate_f{0,1}_{dec0,dec0_dec2}.json`。

---

## 五、本地文献库位置

- 导师原推荐文献（含 `COSeg`、`SCOPE`、`Reliability-aware Conflict Calibration`、`Geometric Words`、`GFS-VL` 等）：`E:\files\matser_stage\老师建议读的文献\少样本_零样本点云分割\`
- 2024–2026 补充前沿论文（含 `CSL`、`CPG`、`CDMAD`、`SEVAL`、`POT`、`PAHNet`、`VIP-Seg`、`Decoupling 3D SSL` 等）：`E:\files\matser_stage\老师建议读的文献\半监督小样本_前沿补充_2024_2026\`
- 统一文献索引入口：`E:\files\matser_stage\老师建议读的文献\README_文献索引.md` 与 [docs/LITERATURE_SURVEY_2024_2026.md](docs/LITERATURE_SURVEY_2024_2026.md)
