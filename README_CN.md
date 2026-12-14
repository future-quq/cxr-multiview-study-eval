# 胸片多视图检查级分类与患者级统计审计框架

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.10](https://img.shields.io/badge/PyTorch-2.10%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[English README](README.md) | [NIH 公开数据局部裁剪对照报告](docs/nih_crop_ablation_report.md) | [实证消融总览](docs/empirical_findings_summary.md) | [竞赛深度复盘与反思](docs/competition_postmortem.md)

一个面向**检查级（Study-level）多视图、多标签胸部 X 光片分类**的 PyTorch 工程框架与**患者级统计审计工具集**，按真实边缘部署约束设计（推理权重总计 `≤ 500 MB`，NVIDIA T4 端到端单图延迟 `≤ 100 ms`）。

本项目源于个人**首次接触视觉深度学习**时参加的 2026 全国高校人工智能胸片分类挑战赛（4 周冲刺），并在赛后沉淀为可复现的工程框架与实证研究——包括在公开 **NIH ChestX-ray14** 数据集上完成的 **3 种子等算力局部裁剪消融复验**，以及一份坦诚、有数据支撑的竞赛技术复盘。

> **数据合规与隐私说明**：本公开仓库**不包含**任何竞赛私有影像、标注标签、真实患者 ID 或大型权重文件。核心框架内置合成多视图数据自检与 165+ 项自动化测试，克隆后可直接运行；NIH 公开复验提供完整脚本与官方数据署名指引。

---

## 系统架构

```mermaid
flowchart LR
    subgraph Input["检查级多视图输入（每次检查 1..N 张）"]
        V1["正位（AP / PA）"]
        V2["侧位 / 其余视图"]
    end

    subgraph Encoder["分块共享视觉骨干"]
        E["ConvNeXt / EfficientNetV2 / DenseNet / EVA"]
        SP["空间汇聚（Avg / Max / LSE）"]
    end

    subgraph StudyPool["置换不变检查级汇聚"]
        GA["逐类别门控注意力<br/>（打分层零初始化 -> 等权起步）"]
        MP["Mean / Max Logit 汇聚"]
    end

    subgraph Audit["第 0 层统计审计（evaluation/）"]
        S["零泄漏患者划分完整性校验"]
        M["Hanley-McNeil + 患者聚簇 MDE 效能分析"]
        B["患者聚簇配对 Bootstrap<br/>预注册判定：adopt / weak_positive / no_evidence / reject"]
    end

    V1 --> E
    V2 --> E
    E --> SP --> GA --> Audit
    SP --> MP --> Audit
```

---

## 核心亮点

### 1. 工程级检查级多视图 PyTorch 框架（`src/`、`scripts/`、`tests/`）
- **无填充污染的多视图汇聚**：[`src/model.py`](src/model.py) 对不定长多视图检查按真实图像打包编码（避免零填充污染 BatchNorm 统计量），支持均值、最大池化以及**逐类别门控注意力汇聚**（注意力打分层零初始化，训练初期自动退化为平滑等权平均）。
- **低显存分块推理与严密复现保护**：支持 `--view-batch-size` 分块上卡、AMP + EMA 预热、训练/验证清单 SHA-256 指纹防错续训、以及检查点类别顺序强校验。
- **离线蒸馏与部署卡口**：支持离线教师特征/软目标缓存蒸馏（[`src/distillation.py`](src/distillation.py)）、包体 `≤ 500 MB` 校验及端到端延迟压测（`scripts/benchmark_latency.py`）。
- **228 项自动化测试**：覆盖数据零泄漏校验、多视图梯度回传、ASL 与上游数值对齐、断点续训一致、蒸馏闭环、部署校验及患者级统计审计。

### 2. 第 0 层患者级统计审计工具集（`evaluation/`）
- **划分完整性校验（[`evaluation/check_split.py`](evaluation/check_split.py)）**：强校验患者不跨组、检查不跨患者、同检查多图标签一致，并记录 SHA-256。
- **最小可测效应 MDE（[`evaluation/mde.py`](evaluation/mde.py)）**：基于 Hanley & McNeil (1982) 解析标准误叠加患者聚簇设计效应（Design Effect）与配对相关性 `rho`，在实验开始前量化“多大的 AUC 提升才在统计上可分辨”。
- **预注册配对评估（[`evaluation/evaluate.py`](evaluation/evaluate.py)）**：按完整患者有放回重采样，自动区分单视图/多视图分层，输出 `adopt` / `weak_positive` / `no_evidence` / `reject` 客观判定。

### 3. 核心实证发现（严格患者隔离与配对对照）

| 研究问题 | 评测队列 | 关键对照 | 实测结果（95% 患者配对区间） | 核心结论 |
|---|---|---|---|---|
| **固定局部裁剪是否优于等算力多全图？** | **公开 NIH ChestX-ray14**（1,100 测试患者，**3 种子**） | `1全图+2局部` vs `单全图`<br/>`1全图+2局部` vs **`3×全图`**（等编码次数） | `+0.0230` `[+0.0162, +0.0296]`<br/>**`-0.0072` `[-0.0115, -0.0031]`**（统一全图读出） | 只和单全图比会产生 `+2.3%` 的局部裁剪提分假象；控制编码次数后 `3×全图` 在全部 3 个种子上均更优（详见[报告](docs/nih_crop_ablation_report.md)）。 |
| **多视图十类胸片中的等算力局部裁剪对照** | 内部患者划分 `C` 组（2,948 患者 / 4,942 检查） | `ConvNeXt-Tiny` `1全图+2局部` vs `3×全图` | `-0.0049` `[-0.0070, -0.0029]` | 多视图十类任务上复现完全一致的反转结论（`0.7711` vs `0.7761`）。 |
| **全参微调 vs LoRA vs 仅训头与强增强** | 内部 `C` 组（4,942 检查） | `EVA02-B` 完整增强 vs 原配方；LoRA；仅训头 | 完整增强 **`+0.0067`** `[+0.0027, +0.0106]`<br/>LoRA `-0.0186`；仅训头 `-0.0585` | 完整增强 + 全参微调收益最明确；折外蒸馏相对简单类别先验平滑未见可分辨优势。 |
| **多模态大模型“先观察再回答（CoT）”是否提升排序？** | 内部 `C` 语言面板（512 患者 / 891 检查） | 直接 Yes/No logit 差 vs 先生成观察再回答 | Qwen3.5：**`-0.0393`** `[-0.0557, -0.0220]`<br/>适配后 Janus-Pro：`-0.0217` | 无临床观察文本监督时，自由生成观察再回答会显著拉低校准排序 AUROC。 |
| **冻结通用多模态视觉骨干迁移能力** | 内部 `C` 组（4,942 检查） | 冻结 `Qwen3.5-0.8B` / `Janus-Pro` / `EVA02-B` 线性探针 | `0.7828` vs `0.7430` vs `0.7269` | 冻结 Qwen3.5 视觉表征单体极强，但与已充分微调的 EVA 直接固定融合未带来增量收益。 |

---

## 快速开始（无需私有数据，开箱可跑）

```bash
# 1. 克隆仓库并准备 Python 3.12 环境
git clone https://github.com/OWNER/cxr-multiview-study-eval.git
cd cxr-multiview-study-eval
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate

# 2. 安装核心依赖
pip install -r requirements.txt

# 3. 环境检查与全量自动化测试（228 项测试）
python scripts/doctor.py
python -m pytest tests -v

# 4. 运行端到端合成多视图训练 -> 验证 -> 推理 -> 提交格式校验闭环
python scripts/selftest.py --device cpu
```

---

## 坦诚的工程复盘：为什么竞赛打榜成绩不理想？

本项目虽然搭建了扎实的工程与统计审计底座，但在原始竞赛排行榜上并未拿到高名次。我在 [`docs/competition_postmortem.md`](docs/competition_postmortem.md) 中对当时的 **5 个核心打榜盲区**做了完整的量化复盘：

1. **丢弃了结构化临床元数据与成像物理先验**：忽略 `ViewPosition`（AP/PA/侧位）、`PatientOrientation`（站立/卧位）和尺寸信息——实际上仅凭单检查合规元数据（**零像素**）朴素贝叶斯即可达到 **0.6598 Macro-AUC**，且 AP 床旁片自带心影/纵隔放大伪影，正侧位盲目等权均值损失了视角信息。
2. **重访危重患者的测试集分布偏移**：训练集人均 `1.67` 次检查（单图 46.0%），而隐藏测试集仅 `136` 位患者却包含 `1,414` 次检查（人均 **`10.40` 次**、单图 AP 占比 54.8%），单图 AP 的排序难度比多图 PA 低约 11 个 AUC 点。
3. **论文式 Holdout 思维替代了全量 K-Fold OOF**：大量算力消耗在半量数据的单折消融上，未能对 `train + val` 全量数据跑 5 折患者分组交叉验证，缺少覆盖全量的无泄漏 OOF 预测作为二阶底座。
4. **未做校准对齐、跨标签二阶 Stacking 与逐类时序平滑**：不同 Loss（BCE / 加权 BCE / `ASL clip=0.05`）的概率直接线性相加存在尺度畸变，也未利用 `No Finding` 严格互斥与多病种共现结构，更未按“慢性/急性”病种特性区分患者时序平滑权重。
5. **未用“重教师超级集成 → FP16 紧凑学生蒸馏”反推部署架构**：赛规允许离线通用教师不计入 `500 MB / 100 ms` 限制，而项目在最后阶段才意识到高分辨率大集成蒸馏才是合规冲榜的最优路径。

这份复盘也是我从“第一次接触深度学习”迈向“完整工程与竞赛方法论”最重要的一步沉淀。

---

## 贡献者

- **future-quq**
- **sky**

---

## 许可与致谢

- 本仓库原创代码基于 [MIT License](LICENSE) 开源。
- 公开 NIH ChestX-ray14 影像与弱标签归属 NIH Clinical Center（Wang et al., CVPR 2017, DOI: `10.1109/CVPR.2017.369`）。
- 第三方 EVA-X 适配代码与原始许可保留于 [`third_party/eva_x/LICENSE.txt`](third_party/eva_x/LICENSE.txt)。
