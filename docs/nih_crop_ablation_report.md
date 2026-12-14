# Do Fixed Local Crops Improve Chest X-Ray Multi-Label Classification? A Compute-Matched, Patient-Isolated Ablation on NIH ChestX-ray14

> **TL;DR**: Adding two fixed local crop windows (`full_two_local`) outperforms a single full-image baseline (`single_full`) by **`+0.0230` Macro-AUROC** (`95% CI [+0.0162, +0.0296]`) across 3 random seeds on 1,100 locked NIH test patients. However, when compared against an **equal-compute control** that encodes three augmented copies of the full image (`three_full`), local crops **underperform across all 3 seeds**: **`-0.0036`** under assigned-view inference and **`-0.0072`** (`95% CI [-0.0115, -0.0031]`) under a unified single-full readout.

---

## 1. Research Question

Global + local multi-crop pipelines are widely used in medical imaging to capture subtle focal findings. Yet adding $K$ local crops simultaneously increases the number of encoder forward passes per training step and per inference call by $(1 + K)\times$. Comparing `global + local` solely against a `1× global` baseline confounds **spatial crop geometry** with **extra compute / multi-view regularization**.

To isolate the true effect of fixed local crops, we compare three arms under identical patient splits, initialization, optimizer, batch size, and synchronized slot-level random augmentation seeds:

1. **`single_full`**: 1 full-image encoding per sample (`slot [0]`).
2. **`three_full`** *(equal-compute control)*: 3 independently augmented encodings of the full image (`slots [0, 0, 0]`).
3. **`full_two_local`**: 1 full image + 2 fixed vertically centered square windows at `x = 0.30` and `x = 0.70`, side length `0.75 × min(W, H)` (`slots [0, 1, 2]`).

All reproducible scripts live in [`experiments/nih_crop_ablation/`](../experiments/nih_crop_ablation/), and raw locked test metrics are stored in [`results_summary.json`](../experiments/nih_crop_ablation/results_summary.json).

---

## 2. Dataset & Frozen Protocol

- **Source**: Public NIH ChestX-ray14 original `1024×1024` PNGs (NIH Clinical Center; Wang et al., CVPR 2017).
- **Patient Isolation**: Strictly **1 image per patient**, zero patient overlap and verified zero processed-pixel SHA-256 overlap across splits:
  - Train: `2,200` patients (`>= 95` positives/class)
  - Dev: `550` patients (`>= 30` positives/class)
  - Locked Test: `1,100` patients (`>= 60` positives/class)
  - Targets: 7 thoracic findings (`Atelectasis`, `Cardiomegaly`, `Consolidation`, `Edema`, `Effusion`, `Pneumonia`, `Pneumothorax`).
- **Backbone & Budget**: ImageNet-22K→1K `ConvNeXt-Tiny` (`384×384`), `AdamW` (`trunk lr = 2e-5`, `head lr = 2e-4`, `wd = 0.01`), cosine decay with warmup, BCE loss, `4` epochs, `batch = 16`, fixed last-epoch evaluation (no test-driven checkpoint selection).
- **Dual Readout Design**:
  - **Assigned views**: Each arm is evaluated with its own view slots (`1× full`, `3× full`, or `1× full + 2× local`).
  - **Common single-full readout**: All trained models are evaluated on a single full image (`slot [0]`) to separate **training-time representation quality** from **inference-time view ensembling**.
- **Uncertainty**: 2,000 paired patient bootstrap resamples averaged across all 3 seeds (`20261107`, `20261108`, `20261109`).

---

## 3. Results on Locked 1,100-Patient Test Set

### 3.1 Macro-AUROC Across All 3 Seeds

| Evaluation Mode | Seed | `single_full` | `three_full` (Equal-Compute) | `full_two_local` | `local − single` | `local − three_full` |
|---|---|---:|---:|---:|---:|---:|
| **Assigned Views** | 20261107 | 0.7417 | **0.7681** | 0.7637 | `+0.0219` | `-0.0044` |
| | 20261108 | 0.7328 | **0.7640** | 0.7581 | `+0.0254` | `-0.0058` |
| | 20261109 | 0.7349 | **0.7574** | 0.7567 | `+0.0218` | `-0.0007` |
| | **3-Seed Mean (95% CI)** | **0.7365** | **0.7631** | **0.7595** | **`+0.0230`** `[+0.0162, +0.0296]` | **`-0.0036`** `[-0.0086, +0.0012]` |
| **Common Single-Full** | 20261107 | 0.7417 | **0.7680** | 0.7588 | `+0.0170` | `-0.0093` |
| | 20261108 | 0.7328 | **0.7639** | 0.7554 | `+0.0227` | `-0.0085` |
| | 20261109 | 0.7349 | **0.7574** | 0.7535 | `+0.0186` | `-0.0039` |
| | **3-Seed Mean (95% CI)** | **0.7365** | **0.7631** | **0.7559** | **`+0.0194`** `[+0.0131, +0.0258]` | **`-0.0072`** **`[-0.0115, -0.0031]`** |

### 3.2 Per-Pathology Breakdown (3-Seed Mean AUROC)

| Pathology | `single_full` | `three_full` (Assigned) | `full_two_local` (Assigned) | `local − three_full` (Assigned) | `local − three_full` (Common Full) |
|---|---:|---:|---:|---:|---:|
| Atelectasis | 0.7314 | **0.7553** | 0.7470 | `-0.0083` | `-0.0076` |
| Cardiomegaly | 0.6903 | 0.7130 | **0.7248** | `+0.0118` | `-0.0023` |
| Consolidation | 0.7422 | **0.7583** | 0.7481 | `-0.0102` | `-0.0080` |
| Edema | 0.8142 | **0.8278** | 0.8187 | `-0.0091` | `-0.0149` |
| Effusion | 0.7391 | **0.7795** | 0.7709 | `-0.0086` | `-0.0138` |
| Pneumonia | 0.7172 | 0.7338 | **0.7365** | `+0.0027` | `+0.0040` |
| Pneumothorax | 0.7210 | **0.7743** | 0.7706 | `-0.0038` | `-0.0081` |

---

## 4. Key Takeaways & Limitations

1. **The Compute-Attribution Trap**: Had we only compared `full_two_local` against `single_full`, we would have claimed a statistically significant **`+2.30` AUROC point** gain from adding local crops. Matching the number of encoder passes (`three_full`) exposes that the entire gain came from repeated multi-view regularization—and replacing two full views with fixed crops actually **degraded 5 of 7 pathologies** at assigned-view inference and **6 of 7 pathologies** (`-0.0072`, 95% CI entirely below zero) under common single-full evaluation.
2. **External Consistency**: This mirrors the exact same reversal observed on a separate multi-view 10-class CXR cohort (`ConvNeXt-Tiny`, 2,948 patients / 4,942 studies): `single_full = 0.7621`, `full_two_local = 0.7711` (`+0.0091`), `three_full = 0.7761` (`local − three_full = -0.0049`, 95% CI `[-0.0070, -0.0029]`).
3. **Scope & Limitations**:
   - Results apply specifically to **fixed geometric crop windows** at `384×384` under a `4`-epoch budget, not to learned lesion-proposal / attention-zoom mechanisms or high-resolution `1024×1024` native encoding.
   - NIH ChestX-ray14 labels are NLP-extracted weak labels and the cohort was label-enriched for evaluability, so prevalence differs from unenriched hospital cohorts.
   - Notably, `Cardiomegaly` was the one pathology showing a `+0.0118` point gain under assigned-view crops—likely because the overlapping horizontal windows (`x = 0.30, 0.70`) repeatedly frame the central cardiac silhouette—yet that gain vanished under single-full readout (`-0.0023`).
