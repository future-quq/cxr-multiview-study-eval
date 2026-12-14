# Engineering Post-Mortem: Lessons from a First Deep Learning Competition

This retrospective documents **why strong engineering hygiene alone did not translate into a top competition leaderboard rank**, backed by quantitative post-archive diagnostics. Writing down concrete technical blind spots—not just successes—is the fastest way to turn a first project into lasting intuition.

---

## 1. Timeline & External Shock

- **Week 1–2 (Fast Iteration)**: Built the study-level multi-view PyTorch baseline, caught a threshold-truncation submission bug (`54.58 → 75.03`), and reached **78.94** on the official leaderboard using medical-pretrained lineage (`EVA-X` + `RAD-DINO` distillation + 3-fold `RAD` heads; `0.8305` on the 859-study dev set).
- **Mid-Competition Rule Reset**: Official supplementary rules prohibited all medical-domain pretrained weights *and* medical-pretrained teachers for offline distillation. Rebuilding strictly on generic ImageNet/VLM pretraining dropped the compliant route to **76.66** (`ConvNeXt-B 22K + Tiny384 flip-TTA + generic EVA KD`).
- **Week 3–4 (Audit & Research Pivot)**: Rather than locking a full-data 5-fold pipeline and FP16 distillation deployment early, most remaining GPU budget went into rigorous single-split scientific ablations and VLM probes—leaving major leaderboard levers unfinished before the deadline.

---

## 2. Five Concrete Technical Gaps Identified in Post-Mortem

### Gap 1: Discarding Structured Clinical Metadata & Radiographic Physics

The dataset provided per-image clinical metadata in both training and test manifests (`ViewPosition`: `AP`/`PA`/`LATERAL`/`LL`; `PatientOrientation`: `Erect`/`Recumbent`; `Rows`, `Columns`; study view count; `Subject_id` and sequential `Study_id`).

- **Zero-Pixel Signal Check**: A 10-line Naive Bayes model using **only strictly single-study metadata** (`ViewPosition`, `PatientOrientation`, view count, image-size bucket—zero pixels, zero cross-patient test statistics) achieved **`0.6598` Macro-AUROC** on the 859-study validation set (`No Finding` `0.740`, `Pneumothorax` `0.723`, `Edema` `0.702`, `Cardiomegaly` `0.673`).
- **Missed Physical Priors**:
  - **AP Magnification Artifact**: Bedside AP projections geometrically magnify the cardiac silhouette and mediastinum due to beam divergence—directly impacting two of the lowest-scoring classes (`Enlarged Cardiomediastinum` and `Cardiomegaly`).
  - **View-Blind Aggregation**: Feeding `LATERAL` and `AP/PA` radiographs through identical weights and averaging their logits ignores the distinct diagnostic roles of frontal vs. lateral views. A **view-conditioned fusion head** (concatenating learned `ViewPosition` / `PatientOrientation` embeddings prior to cross-view Transformer/attention pooling) is strictly better aligned with radiology.

### Gap 2: Unaddressed Repeat-Visit Covariate Shift in the Hidden Test Set

Post-hoc inspection of aggregate split demographics revealed a severe structural shift between `train`, `val`, and `test`:

| Split | Studies | Unique Patients | Mean Studies / Patient | Median Studies / Patient | Single-View Study Share |
|---|---:|---:|---:|---:|---:|
| `train` | 18,513 | 11,055 | **1.67** | 1 | 46.0% |
| `val` | 859 | 228 | **3.77** | 1 | 45.5% |
| `test` | 1,414 | **136** | **10.40** | **6** (90th pct: **24**, max: **62**) | **54.8%** |

Two immediate consequences were missed during development:
1. **Why test scores sat 4–5 points below local dev**: Repeat-visit patients are disproportionately inpatient/ICU portable-AP cases, where model AUROC drops by **~10–11 points** compared to outpatient PA multi-view studies (`0.735` AP vs. `0.846` PA). Furthermore, with only `136` independent patients in `test`, patient-clustered leaderboard variance is wider than study-level CI estimates (`±1.58` points).
2. **Temporal persistence along `Study_id` order**: Within multi-study training patients, adjacent studies (`lag = 1`) show far stronger pathology persistence than distant studies (`lag >= 4`)—e.g., `Pneumothorax` conditional positive rate jumps **8.71×** (`42.3%` vs. `4.9%`), `No Finding` **2.60×**, `Edema` **2.41×**, and `Enlarged Cardiomediastinum` **2.28×** (`→ 1.27×` at `lag >= 4`).
   - Deterministic same-patient aggregation was explicitly permitted by competition rules, yet we only tested uniform global patient smoothing (`λ = 0.25` for all classes) one day before deadline. Even on `C` (only `1.68` studies/patient), smoothing yielded **`+0.0031`** (`95% CI [+0.0017, +0.0045]`). Replaying on `ConvNeXt-B` showed clear pathology divergence: **chronic/follow-up findings** gained sharply (`Pneumothorax +0.0147`, `Cardiomegaly +0.0076`, `Pleural Effusion +0.0042`), while **acute/transient findings** dropped (`Consolidation -0.0064`, `Edema -0.0033`), proving smoothing weights must be **pathology-specific**.

### Gap 3: Holdout Research Splits Instead of Full-Data K-Fold OOF

Using fixed `A+B / C / D` splits worked well for controlled scientific hypotheses, but for leaderboard optimization:
- Many core models trained on only ~50% of available data (`AB = 9,871` studies), and the permitted `val` set (`859` studies—closer to test's repeat-visit distribution) was never folded into final training.
- Without **full `train + val` (19,372 studies) patient-grouped 5-fold CV**, there were no leak-free full-dataset Out-Of-Fold (OOF) predictions to train a Level-2 meta-learner.

### Gap 4: Raw Probability Averaging vs. Calibrated Cross-Label Stacking & AUC Loss

- **Uncalibrated Probability Blending**: Linearly averaging raw sigmoid probabilities across heterogeneous losses (`BCE`, `sqrt(neg/pos)` weighted BCE, and `ASL(gamma_neg=4, clip=0.05)`) distorts rank order because ASL shifts and clips low-probability tails. Ensembling for Macro-AUROC requires **logit z-score / rank normalization** and **per-class weight optimization**.
- **Unused Cross-Label Constraints**: `No Finding` was strictly mutually exclusive with all 9 findings (`0` co-occurrences), and thoracic pathologies exhibit strong clinical co-occurrence. A lightweight **Level-2 GBDT / MLP stacker** taking `[all base models' 10-class OOF logits + clinical metadata + pathology-specific temporal neighbor features]` exploits all three signals at `< 1 ms` inference cost.
- **Loss–Metric Mismatch**: `ASL(clip=0.05)` zeroes gradients on low-score negatives—hurting rare-class AUROC tail ranking—whereas **BCE warmup → Pairwise Ranking / Deep AUC Margin Loss** directly optimizes AUROC.

### Gap 5: Resolution, Regularization, and Deployment-Driven Distillation Architecture

- Early backbones (`ConvNeXt-B @ 320` with no flip/crop/rotation; `EVA02-B @ 336`) were severely under-resolved for `~2500×3000` radiographs and under-augmented.
- Competition rules **excluded offline generic-pretrained teachers from the `500 MB / 100 ms` deployment cap**. The highest-ROI competition architecture should have been designed backwards from that rule:

```mermaid
flowchart TB
    A["Stage 1: Full-Data 5-Fold Patient-Grouped CV<br/>(train + val = 19,372 studies)"] --> B["Diverse High-Res Compliant Teachers (512–768px)<br/>EVA02-Large + ConvNeXt-Large + Swin-Large + Qwen-Vision<br/>View-Conditioned Pooling + Strong Aug + AUC Margin Fine-Tuning"]
    B --> C["Full OOF Predictions + Level-2 Stacker<br/>(Cross-Label Logits + View/Orientation Metadata + Per-Class Temporal Features)"]
    C --> D["Generate High-Quality OOF Soft Targets<br/>(Offline Teacher Excluded from 500MB / 100ms Cap)"]
    D --> E["Stage 2: Distill into 2–3 Diverse Compact FP16 Students<br/>(Total <= 450MB, T4 Batch=1 <= 75ms/img)"]
    E --> F["Lightweight Level-2 GBDT / MLP + Per-Class Patient Temporal Smoother<br/>(< 5MB, < 1ms, 100% Deterministic & Compliant)"]
```

---

## 3. Summary Takeaway

For a first project in deep learning for medical vision, the biggest win was building **engineering discipline and statistical skepticism** early (automated tests, zero-leakage audits, MDE power analysis, and equal-compute controls). Combining that rigor with the **systematic competitive ML playbook** above—deep metadata/distribution EDA, full-data K-Fold OOF, Level-2 cross-label stacking, and teacher-to-FP16-student distillation—closes the gap between clean research code and top leaderboard performance.
