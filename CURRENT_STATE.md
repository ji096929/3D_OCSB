# WS-SS-FS3D 当前状态与唯一操作入口

> **更新日期**：2026-12-07 | **唯一开发仓库**：`E:\files\matser_stage\experiment\3D_OCSB`（分支 **`feat/ws-ss-fs3d`**）
> 本页只保留“离开对话框后 1 分钟内自主同步、跑实验、看全部结果”所需的全部核心信息。

---

## 一、三端唯一路径地图

| 位置 | 角色 | 代码路径 | 数据 / 权重 / 实验目录 |
| :--- | :--- | :--- | :--- |
| **本地 Windows** | 唯一编辑与 Git 源头 | `E:\files\matser_stage\experiment\3D_OCSB` (`feat/ws-ss-fs3d`) | 外部参考：`..\third_party\`；只读依赖：`..\GFS-VL\`；历史归档：`.\legacy\`、`..\_legacy_diag\` |
| **主力训练机 `jh170`**<br>*(8×RTX 3090)* | 全部微调与评测 | `/6TB/jh/s3dis_local/code/3D_OCSB_v2` *(由私有裸仓 `3D_OCSB.git` 自动检出)* | 权重与实验：`/6TB/jh/s3dis_local/exp/`<br>数据：`/6TB/jh/s3dis_local/data/` + `/6TB/jh/ws_local/data/`<br>Python：`/6TB/jh/conda_envs/gfs_vl/bin/python` (`env_jh170.txt`) |
| **VLM 特征机 `jh`**<br>*(8×48GB，共享机)* | 仅提 VLM 特征缓存 | `/data01/jh/code/3D_OCSB_v2` *(由私有裸仓 `3D_OCSB.git` 自动检出)* | `RegionPLC` 权重：`/data01/jh/code/GFS-VL/pretrain_weights/sparseunet32_636.pth`<br>VLM 缓存：`/data01/jh/exp/vlm_probe/`<br>*(注：`jh` 必须 `export CUDA_DEVICE_ORDER=PCI_BUS_ID` 并先查 `nvidia-smi` 选空卡)* |

---

## 二、常用 3 条标准命令（离开对话框直接用）

### 1. 纯 Git 同步本地代码到服务器（彻底告别手动 `scp`）
```powershell
cd E:\files\matser_stage\experiment\3D_OCSB
git add -A && git commit -m "你的提交说明"
.\ws_ss_fs3d\scripts\sync_to_server.ps1 -Remote jh170   # 同步到 jh170（自动检出 + py_compile）
.\ws_ss_fs3d\scripts\sync_to_server.ps1 -Remote jh      # 需要时同步到 jh
```

### 2. 一键查看 `jh170` 显卡占用 + 全部实验总表
```powershell
python ws_ss_fs3d/scripts/summarize_exp.py --remote jh170        # 只看活跃主实验
python ws_ss_fs3d/scripts/summarize_exp.py --remote jh170 --all  # 包含历史归档 _archive_probes
```

### 3. 在 `jh170` 上启动标准实验（示例）
```bash
# 纯 3D 主线（ScanNet-20，GPU 2，Fold 0，5-shot，split 0）
bash /6TB/jh/s3dis_local/code/3D_OCSB_v2/ws_ss_fs3d/scripts/run_scannet_pure3d.sh 2 0 5 0 /6TB/jh/s3dis_local/exp/my_run

# 多模态路线（ScanNet-20，mode = gfsvl 或 mm_ocsb）
bash /6TB/jh/s3dis_local/code/3D_OCSB_v2/ws_ss_fs3d/scripts/run_scannet_mm.sh 2 0 5 mm_ocsb /6TB/jh/s3dis_local/exp/my_mm_run

# S3DIS（method = s_only / scope_adapted / oracle / ocsb_v3 等）
bash /6TB/jh/s3dis_local/code/3D_OCSB_v2/ws_ss_fs3d/scripts/run_s3dis.sh 2 0 5 0 ocsb_v3 /6TB/jh/s3dis_local/exp/my_s3dis
```

---

## 三、核心代码模块导引（只看 `ws_ss_fs3d/`，其余历史目录均已归入 `legacy/`）

- `ws_ss_fs3d/ocsb_v2/train_ocsb_single_stage.py`：**唯一主力训练入口**（支持纯 3D 与 `--vlm-mode gfsvl / mm_ocsb`）
- `ws_ss_fs3d/ocsb_v2/export_mp_ablation.py`：多原型与反事实桥接核心实现（纯 3D `run_ocsb_nodz_atg` + 多模态 `run_mm_ocsb_raw_eq8_export`）
- `ws_ss_fs3d/s3dis/train_s3dis_all.py`：S3DIS 全 8 行统一训练脚本
- `ws_ss_fs3d/splits_s1/`：冻结的 40:60 零泄露场景互斥划分 JSON（ScanNet-20 与 S3DIS）
- `ws_ss_fs3d/scripts/`：全部标准启动、纯 Git 同步、VLM 打包（`scripts/vlm/`）与总表汇总脚本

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
| 多模态背景修正 `MM-3D-OCSB` (`u=1.0+均衡+Lov0.5`, `bg=1.0`, 1k 步) | — | — | — | `38.97` (`bce05: 39.30`) | `28.02` (`bce05: 27.53`) | **`33.50`** (`+1.51` vs `GFS-VL`) | `mm_bg_fix_6gpu/` |

---

## 五、下一步精简待办（做完即收口写论文）

1. **收回 `mm_bg_fix_6gpu/` 结果并冻结最终配比**，同时补跑 1 分钟严格对照：**“给 `GFS-VL` 也配上同样 10 个基类原型（`GFS-VL+`）vs `MM-3D-OCSB`（含/不含反事实桥接）”**，核清反事实桥接在多模态下的真实净增益；
2. **先画核心逻辑框架图做减法**，再补齐 `ScanNet-20` 多划分均值 ± 标准差与第二个数据集 **`S3DIS`**；
3. **补 1 张核心消融表 + 3–4 组点云可视化对比图**，进入英文初稿写作。
