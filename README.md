# CXR Multi-View Study Classifier & Patient-Level Statistical Audit

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.10](https://img.shields.io/badge/PyTorch-2.10%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/OWNER/cxr-multiview-study-eval/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

[中文文档 (README_CN.md)](README_CN.md) | [NIH Crop Ablation Report](docs/nih_crop_ablation_report.md) | [Empirical Findings](docs/empirical_findings_summary.md) | [Engineering Post-Mortem](docs/competition_postmortem.md)

A PyTorch **study-level, multi-view, multi-label chest X-ray (CXR) classification** and **patient-level statistical auditing** repository built under real edge-deployment constraints (`≤ 500 MB` model footprint, `≤ 100 ms/image` end-to-end latency on NVIDIA T4).

Originally developed during a 4-week national medical AI competition (first hands-on foray into deep learning for medical vision) and subsequently expanded into a **reproducible empirical evaluation suite**—including a **3-seed replication on public NIH ChestX-ray14** demonstrating how ignoring equal-compute controls produces false positive attribution for local-crop heuristics.

> **Data Governance Note**: No private or competition images, labels, patient identifiers, or large binary checkpoints are included in this repository. All core pipelines run end-to-end out of the box on built-in synthetic multi-view data, and the public NIH study provides exact scripts and data attribution for independent reproduction.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Input["Study Input (1..N Views per Study)"]
        V1["Frontal / AP / PA"]
        V2["Lateral / Additional Views"]
    end

    subgraph Encoder["Chunked Shared Vision Backbone"]
        E["ConvNeXt / EfficientNetV2 / DenseNet / EVA"]
        SP["Spatial Pool (Avg / Max / LSE)"]
    end

    subgraph StudyPool["Permutation-Invariant Study Aggregation"]
        GA["Class-Specific Gated Attention<br/>(Zero-Init -> Equal Pooling Start)"]
        MP["Mean / Max Logit Pooling"]
    end

    subgraph Audit["Layer-0 Statistical Audit (evaluation/)"]
        S["Zero-Leakage Patient Split Check"]
        M["Hanley-McNeil + Clustering MDE"]
        B["Patient-Clustered Paired Bootstrap<br/>Verdict: adopt / weak_positive / no_evidence / reject"]
    end

    V1 --> E
    V2 --> E
    E --> SP --> GA --> Audit
    SP --> MP --> Audit
```

---

## Key Highlights

### 1. Production-Minded Study-Level PyTorch Framework (`src/`, `scripts/`, `tests/`)
- **Permutation-Invariant Multi-View Pooling**: [`src/model.py`](src/model.py) packs variable-length multi-view studies without dummy padding (preventing BatchNorm contamination) and supports mean, max, and **class-specific gated attention** (zero-initialized scoring head so training starts smoothly at uniform view averaging).
- **Memory-Bounded Inference & Training**: Chunked view encoding (`--view-batch-size`), AMP + EMA warmup, strict checkpoint schema/class-order verification, and manifest SHA-256 resume guards.
- **Offline Knowledge Distillation & Deployment Guards**: Supports offline teacher feature/target caching ([`src/distillation.py`](src/distillation.py)), single-model/ensemble size verification (`≤ 500 MB`), and end-to-end latency benchmarking (`scripts/benchmark_latency.py`).
- **228 Automated Tests**: Covers data leakage checks, multi-view gradient flow, ASL upstream numerical parity, deterministic resume, distillation round-trips, deployment constraints, and Layer-0 statistical auditing.

### 2. Layer-0 Patient-Level Statistical Audit Toolkit (`evaluation/`)
- **Leakage Verification ([`evaluation/check_split.py`](evaluation/check_split.py))**: Enforces strict patient isolation, single-patient study ownership, intra-study label consistency, and SHA-256 manifest hashing.
- **Power Analysis / MDE ([`evaluation/mde.py`](evaluation/mde.py))**: Computes closed-form Hanley & McNeil (1982) AUROC standard errors adjusted for patient-clustering design effect and paired correlation—quantifying the minimum AUROC gain resolvable before running experiments.
- **Pre-Registered Paired Evaluation ([`evaluation/evaluate.py`](evaluation/evaluate.py))**: Resamples whole patients (preserving all repeat studies) and outputs structured verdicts (`adopt`, `weak_positive`, `no_evidence`, `reject`) plus single-view vs. multi-view strata.

### 3. Headline Empirical Findings (Controlled, Patient-Isolated Ablations)

| Research Question | Cohort / Dataset | Key Controlled Comparison | Observed Effect (95% Patient Bootstrap CI) | Takeaway |
|---|---|---|---|---|
| **Do fixed local crops beat equal-compute full views?** | **Public NIH ChestX-ray14** (1,100 test patients, **3 seeds**) | `full + 2 local` vs `single_full`<br/>`full + 2 local` vs **`3× full`** (equal compute) | `+0.0230` `[+0.0162, +0.0296]`<br/>**`-0.0072` `[-0.0115, -0.0031]`** (common full) | Comparing only against `single_full` creates a false `+2.3%` crop illusion; equal-compute `3× full` wins across all 3 seeds ([report](docs/nih_crop_ablation_report.md)). |
| **Do local crops beat equal-compute full views (multi-view CXR)?** | Internal patient split `C` (2,948 patients / 4,942 studies) | `ConvNeXt-Tiny` `1 full + 2 local` vs `3× full` | `-0.0049` `[-0.0070, -0.0029]` | Same reversal on multi-view 10-class CXR (`0.7711` vs `0.7761`). |
| **Full FT vs LoRA vs Head-Only & Augmentation** | Internal patient split `C` (4,942 studies) | `EVA02-B` full aug vs baseline; LoRA; Head-only | Full aug **`+0.0067`** `[+0.0027, +0.0106]`<br/>LoRA `-0.0186`; Head-only `-0.0585` | Strong augmentation + full-backbone adaptation dominates; OOF distillation vs prior smoothing showed no resolvable gap. |
| **Does VLM "Observe-Then-Answer" (CoT) help CXR AUROC?** | Internal `C` language panel (512 patients / 891 studies) | Direct Yes/No logit diff vs Observe-then-Answer | Qwen3.5: **`-0.0393`** `[-0.0557, -0.0220]`<br/>Adapted Janus-Pro: `-0.0217` | Free-form generated visual observations consistently degraded calibrated ranking AUROC without clinical observation supervision. |
| **Frozen General VLM Visual Probing** | Internal `C` (4,942 studies) | Linear probe on frozen `Qwen3.5-0.8B`, `Janus-Pro`, `EVA02-B` | `0.7828` vs `0.7430` vs `0.7269` | Frozen Qwen3.5 vision representations transfer remarkably well, yet naive fixed blending with fine-tuned EVA did not beat EVA (`0.7920`). |

---

## Quickstart (Runs Out of the Box Without Private Data)

```bash
# 1. Clone and create a Python 3.12 virtual environment
git clone https://github.com/OWNER/cxr-multiview-study-eval.git
cd cxr-multiview-study-eval
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate

# 2. Install core dependencies
pip install -r requirements.txt

# 3. Verify environment & run full automated test suite (228 tests)
python scripts/doctor.py
python -m pytest tests -v

# 4. Run end-to-end synthetic multi-view train -> validate -> infer -> submission check
python scripts/selftest.py --device cpu
```

For GPU training on your own multi-view chest X-ray manifest:

```bash
# Profile memory & throughput first
python scripts/profile_training.py --config configs/efficientnet_v2_s.json --device cuda

# Train study-level EfficientNetV2-S with class-specific gated attention
python -m src.train --config configs/efficientnet_v2_s.json

# Predict with optional horizontal-flip TTA and model ensembling
python -m src.predict --ckpt outputs/efficientnet_v2_s/best.pth --tta
```

---

## Repository Structure

```text
cxr-multiview-study-eval/
├── src/                         # Core study-level multi-view PyTorch package (model, train, predict, losses, distillation, deployment)
├── configs/                     # Baseline & E0–E6 ablation recipes (pooling, ASL vs BCE, LSE, resolution)
├── evaluation/                  # Layer-0 patient-level split check, Hanley-McNeil MDE calculator, paired clustered bootstrap evaluator
├── experiments/
│   └── nih_crop_ablation/       # Portable 3-arm x 3-seed public NIH ChestX-ray14 replication scripts & verified results JSON
├── scripts/                     # CLI utilities: doctor, selftest, data prep, GPU/latency profiling, run comparison, offline teachers
├── third_party/eva_x/           # Isolated EVA-X upstream model adapter & license attribution (no vendored site-packages)
├── tests/                       # 24 test modules covering pipeline correctness, deployment guards, and statistical evaluation
└── docs/
    ├── nih_crop_ablation_report.md     # Complete 3-seed NIH ChestX-ray14 per-label & bootstrap analysis
    ├── empirical_findings_summary.md   # Consolidated controlled ablation findings across backbones & VLMs
    └── competition_postmortem.md       # Honest technical retrospective: covariate shift, metadata signals, & K-Fold stacking roadmap
```

---

## Honest Engineering Retrospective

While this project established strong engineering discipline and reproducible empirical findings, the original competition leaderboard score fell short of top placements. In [`docs/competition_postmortem.md`](docs/competition_postmortem.md), I document a candid, quantitative post-mortem of **five concrete gaps** discovered after archiving:

1. **Ignoring Structured Clinical Metadata & Radiographic Physics**: Discarding `ViewPosition` (AP/PA/Lateral), `PatientOrientation` (Erect/Recumbent), image dimensions, and view counts left a **0.6598 Macro-AUROC** non-pixel baseline untapped and ignored AP cardiac magnification artifacts.
2. **Severe Repeat-Visit Covariate Shift**: Train averaged `1.67` studies/patient (`46%` single-view), whereas hidden test contained only `136` patients averaging **`10.40` studies/patient** (`54.8%` single-view AP), where single-view AP AUC sits ~11 points below multi-view PA AUC.
3. **Holdout Research Splits vs. Full-Data K-Fold OOF**: Running single-split ablations on half the data instead of full `train + val` 5-fold patient-grouped CV prevented systematic Level-2 stacking.
4. **Raw Probability Averaging vs. Cross-Label Meta-Learning**: Averaging uncalibrated probabilities across BCE, weighted-BCE, and ASL (`clip=0.05`) without logit standardization, cross-label modeling (`No Finding` mutual exclusion), or pathology-specific temporal smoothing left major AUC on the table.
5. **Under-Leveraging Heavy-Teacher → Compact-FP16-Student Distillation**: Rules excluded offline teachers from the `500 MB / 100 ms` deployment cap—an architectural lever that should have driven the entire high-resolution training budget.

---

## Contributors

- **future-quq**
- **sky**

---

## Acknowledgments & Licensing

- Repository code is released under the [MIT License](LICENSE).
- Public NIH ChestX-ray14 dataset attribution: Wang et al., *ChestX-ray8: Hospital-Scale Chest X-Ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases*, CVPR 2017 (`10.1109/CVPR.2017.369`), provided by the NIH Clinical Center.
- Upstream third-party model adapter licenses are preserved under [`third_party/eva_x/LICENSE.txt`](third_party/eva_x/LICENSE.txt).
