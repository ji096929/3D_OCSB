# 2023–2026 相关文献系统调研与方法对照（纯 3D 整场景半监督小样本分割）

> **整理日期**：2026-12-02  
> **用途**：沉淀本地导师文献与近三年顶会（CVPR / ICCV / ECCV / NeurIPS / ICLR / PR）代表性工作的精确方法、公式与局限，供方法设计与后续论文 Related Work 复用。后续接手 Agent 无需重新解析原始 PDF。

---

## 一、本地导师文献库精读（位于 `E:\files\matser_stage\老师建议读的文献\少样本_零样本点云分割\`）

| 论文 | 会议/年份 | 本地文件 | 核心机制与关键公式 | 对 `3D-OCSB` 的直接参考价值 |
| :--- | :--- | :--- | :--- | :--- |
| **COSeg**（Zhaochong An 等） | CVPR 2024 | `An_Rethinking_Few-shot_3D_Point_Cloud_Semantic_Segmentation_CVPR_2024_paper.pdf` | 提出类特定多原型相关性（CMC）、超相关增强（HCA）与**基类原型校准（BPC，Sec. 4.3, Eq. 9–12）**：在基类阶段为每个基类维护动量原型 $\mathbf{p}_b \leftarrow \mu \mathbf{p}_b + (1-\mu)\mathbf{p}_b'$；新类推理时，用查询点与全部基类原型的最大余弦 $C_{\text{guide}} = \max_b \cos(\mathbf{f}_q, \mathbf{p}_b)$ 显式校准背景得分。 | **核心启发（背景侧）**：第一阶段 `40% D_base` 已有 10 个基类完整真值，可零泄露构建结构化多原型背景库 $\mathcal{P}_0$，取代单背景均值原型 $\mathbf{p}_0^s$。 |
| **Reliability-aware Conflict Calibration**（He Wang & Guofeng Zhang） | 2026 预印本（浙大） | `Reliability-aware Conflict Calibration for Generalized Few-shot Point Cloud Segmentation.pdf`（已有纯文本 `_reliability_conflict.txt`） | 提出**分层原型可靠性估计（PRE）**与**局部冲突校准（SC）**：每类构建 1 全局原型 $\mathbf{p}_g^c$ + $M$ 局部部件原型 $\mathbf{p}_l^{c,m}$，按跨样本一致性与基类分离度估计可靠性 $r_g^c = \sigma(\alpha_1 u_{\text{cls-shot}}^c - \alpha_2 u_{\text{base}}^c)$；只对空间连通的高冲突局部区域 $R_t$（按主导类对一致性 $\gamma_t$ 筛选）做选择性校准。 | **双重启发**：① 印证错误集中在少数局部基类–新类冲突区域，呼应我们将式 (8) 负对照从全集上万超点收缩到 Top-$K$ 局部困难冲突超点；② 支持“全局 + 局部”分层原型表示。 |
| **SCOPE**（Vishal Thengane, Na Zhao 等） | CVPR 2026 | `SCOPE_Scene-Contextualized Incremental Few-Shot 3D Segmentation.pdf` | 从无标注背景提取类别无关伪实例构成**实例原型库（IPB）**，新类到来时检索融合扩充原型。 | **实测对比基线**：大面积/多形状类召回高，但因缺乏显式反事实负对照，在 ScanNet-20 Fold-1 5-shot 全部 4 个稀有小类上均发生明显负迁移。 |
| **Geometric Words**（Yating Xu, Na Zhao, Gim Hee Lee） | ICCV 2023 | `Generalized Few-Shot Point Cloud Segmentation Via Geometric Words.pdf`（已有纯文本 `_geowords_u8_clean.txt`） | 将 3D 几何分解为基类与新类共享的几何词原型，结合几何先验辅助泛化。 | 提供了跨基类/新类共享几何局部原型的对照视角。 |

---

## 二、2024–2026 顶会前沿补充调研（已下载 PDF 位于 `E:\files\matser_stage\老师建议读的文献\半监督小样本_前沿补充_2024_2026\`）

### 2.1 多原型建模与保守/激进平衡

| 论文 | 会议/年份 | 本地状态 | 核心机制与关键公式 | 优缺点与适配评估 |
| :--- | :--- | :--- | :--- | :--- |
| **PAHNet**（Tianyu Zou 等） | ICCV 2025 | 已下载 `PAHNet_ICCV2025_Balancing_Conservatism_and_Aggressiveness.pdf`（11p） | 指出**原型匹配天然偏保守、亲和度传播天然偏激进**，通过原型引导特征增强（PFE）与注意力分数校准（ASC）折中二者。 | 精准刻画 `3D-OCSB` 第一版（保守低召回 `12.4%`）与 `SCOPE`（激进易负迁移）的核心矛盾；局部 Top-$K_b$ 桥梁聚合正是在二者间建立显式平衡。 |
| **POT**（Jian Wang 等） | CVPR 2025 | 开放获取（CVF 2025，暂未落盘） | 用多聚类原型 + 相似度感知最优传输 $\min_{\mathbf{T}\in\Pi(\mu,\nu)}\sum_{i,j}\mathbf{T}_{i,j}\mathbf{M}_{i,j}$ 避免匹配塌缩到单一判别区域。 | **不建议照搬**：标准均衡最优传输的边缘容量假设与 ScanNet-20 的 113 倍长尾分布冲突；少量去冗余子原型直接用 `max` / `LogSumExp` 更简洁稳妥。 |
| **VIP-Seg**（Changshuo Wang 等） | NeurIPS 2025 | 开放获取（OpenReview，暂未落盘） | 面向 3D 点云小样本分割，交替运行原型增强模块（PEM）与原型差异模块（PDM）进行多步推理缩窄支持–查询域差。 | 验证了多步原型精炼对 3D 类内形状差异的价值。 |
| **CoGaMiD** | NeurIPS 2025 | 仅摘要调研 | 用动态高斯混合模型 $p(\mathbf{f}\mid c)=\sum_k \pi_{c,k}\mathcal{N}(\mathbf{f};\boldsymbol{\mu}_{c,k},\boldsymbol{\Sigma}_{c,k})$ 刻画类内多模态。 | 1-shot 仅有单实例无法直接拟合多模态协方差，需靠跨场景安全桥梁生长子原型。 |

### 2.2 自适应阈值、过自信分离与长尾去偏

| 论文 | 会议/年份 | 本地状态 | 核心机制与关键公式 | 优缺点与适配评估 |
| :--- | :--- | :--- | :--- | :--- |
| **SEVAL** | ICLR 2024 / TMLR | 已下载 `SEVAL_ICLR2024_Label_Refinement_and_Thresholds.pdf`（37p） | 利用干净校准集联合学习逐类 Logit 偏移 $\Delta_c$（PLR）与逐类阈值 $\tau_c$（THA）：$q_c(x) \propto \exp(z_c(x)/\tau + \Delta_c)$，$\max_c q_c(x)\ge \tau_{\hat{c}}$。 | **高价值启发**：在我们的设定中，支持集干净负对照 $\mathcal{N}_c$ 天然充当逐类无参数标定尺，可用高分位数实现固定假阳率（FPR）控制的自适应选桥。 |
| **CSL**（Pan Liu & Jinshi Liu） | ICCV 2025 | 已下载 `CSL_ICCV2025_When_Confidence_Fails.pdf`（16p） | 实证表明一维最大置信度在过自信区失效，结合最大概率 $p_n(k')$ 与非最大类残差离散度 $v_n$ 构造二维特征并用谱优化 $\max\operatorname{Tr}(\mathbf{S})$ 分离可靠预测。 | 印证单靠一维置信阈值（如 `FreeMatch`）治标不治本，佐证引入独立反事实风险 $\eta_c^{\text{hard}}(B)$ 的必要性。 |
| **CPG**（Yaxin Hou, Bo Han, Junhui Hou 等） | NeurIPS 2024 | 已下载 `CPG_NeurIPS2024_Keep_It_on_a_Leash.pdf`（arXiv:2510.03993） | 针对无标注集分布未知的长尾半监督，提出动态可控过滤 + 贝叶斯最优 Logit 调整 + 迭代自增强循环 + 尾部增强。 | 强行预设频率上限在开放 3D 场景假设过重，但其“早期严筛唤醒模型、迭代提纯放量”的闭环思想值得吸收。 |
| **CDMAD**（Hyuck Lee & Heeyoung Kim） | CVPR 2024 | arXiv:2403.10391（暂未落盘） | 用无语义中性输入 $x_{\text{null}}$ 测出固有偏置 $\mathbf{z}_{\text{null}} = f_\theta(x_{\text{null}})$ 并减偏 $\tilde{\mathbf{z}}(u)=f_\theta(u)-\mathbf{z}_{\text{null}}$。 | 若已采用支持集负对照分位标定（或减分位中心化），类别基线偏移已被自动吸收，无需再叠独立去偏模块。 |

### 2.3 大场景 3D 点云长尾半监督与两轮迭代

| 论文 | 期刊/会议 | 本地状态 | 核心机制 | 适配评估 |
| :--- | :--- | :--- | :--- | :--- |
| **Decoupling Optimization for Imbalanced 3D Point Cloud SSL**（Mengtian Li 等） | Pattern Recognition 2024 | 已下载 `Decoupling_PR2024_Imbalanced_3D_PointCloud_SSL.pdf`（31p） | 提出面向大场景长尾 3D 点云的**两轮伪标签生成**（第一轮高阈值保纯度、第二轮按不平衡率自举阈值救尾类）+ **特征与分类头解耦优化**。 | 与“早期准、后期多”思路高度一致，适合作为我们桥接框架的两轮表征唤醒演化范式。 |
