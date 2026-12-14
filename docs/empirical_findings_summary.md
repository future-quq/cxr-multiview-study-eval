# Controlled Empirical Findings Summary

This document consolidates the patient-isolated, paired-bootstrap ablation findings conducted across CNNs, Vision Transformers, and general-purpose Vision-Language Models (VLMs) on multi-view, 10-class chest X-ray classification.

> **Evaluation Discipline**: All comparisons below were evaluated on identical patient-isolated splits (`A+B` train → `C` dev: `2,948` patients / `4,942` studies / `8,092` images, or pre-registered subsets of `C`), with 95% confidence intervals constructed by paired patient-clustered bootstrap (`1,000–2,000` resamples). A separate holdout group `D` (`2,211` patients / `3,700` studies) was kept sealed throughout development.

---

## 1. Backbone Adaptation & Training Recipe (`EVA02-B @ 336`, Split `C`)

| Arm | C-Set Macro-AUROC | Clean Train AUROC | Paired Δ vs Reference (95% CI) |
|---|---:|---:|---|
| `eva_baseline` (light aug, full FT) | 0.7847 | 0.9152 | Reference |
| **`eva_combo`** (full geo/photo aug + Mixup + DropPath 0.2, full FT) | **0.7914** | 0.8313 | **`+0.0067` `[+0.0027, +0.0106]`** |
| `eva_head` (full aug, classifier + pooling head only) | 0.7330 | 0.7531 | `-0.0585` `[-0.0651, -0.0520]` vs `eva_combo` |
| `eva_lora` (full aug, Q/V LoRA `r=8, alpha=16`) | 0.7728 | 0.7975 | `-0.0186` `[-0.0221, -0.0152]` vs `eva_combo` |
| `eva_prior_smooth` (full aug + class-prior label smoothing) | 0.7919 | 0.8349 | `+0.0005` `[-0.0005, +0.0015]` vs `eva_combo` |
| `eva_oof` (full aug + 20% out-of-fold A/B teacher soft targets) | 0.7920 | 0.8298 | `+0.0005` `[-0.0002, +0.0012]` vs `eva_combo` |

**Takeaways**:
- **Regularization & Augmentation First**: Full geometric + photometric augmentation + Mixup + DropPath cut the train–dev overfitting gap drastically (`0.915 → 0.831` train AUROC) while raising dev Macro-AUROC by **`+0.67` points** across 9 of 10 classes.
- **Full Fine-Tuning Dominates Parameter-Efficient Adaptation**: Under identical strong augmentation, Q/V LoRA trailed full fine-tuning by `-1.86` points and head-only tuning trailed by `-5.85` points—confirming that transferring natural-image ViT features to radiographic textures requires full-backbone adaptation.
- **Same-Architecture OOF KD ≈ Prior Smoothing**: Self-distillation with 20% out-of-fold soft targets (`0.7920`) was statistically indistinguishable from zero-cost class-prior label smoothing (`0.7919`, difference `+0.00003`, CI crossing zero).

---

## 2. Study-Level vs. Image-Level Asymmetric Loss (`ConvNeXt-Tiny @ 384`, Split `C`)

Holding total optimization steps identical (`8,638` updates per arm):

| Aggregation Strategy | Overall `C` (4,942 studies) | Single-View (2,292) | Multi-View (2,650) | AP Frontal (2,927) | PA Frontal (1,817) |
|---|---:|---:|---:|---:|---:|
| **Image-level ASL** (`Arm A`) | **0.7902** | 0.7239 | **0.8272** | 0.7354 | **0.8460** |
| **Study-mean-prob ASL** (`Arm B`) | 0.7875 | 0.7241 | 0.8201 | 0.7340 | 0.8387 |
| **Paired Δ (`B − A`)** | `-0.0026` `[-0.0056, +0.0001]` | `+0.0002` | **`-0.0071`** | `-0.0014` | `-0.0072` |

**Takeaways**:
- Computing ASL after averaging study probabilities degraded multi-view studies (`-0.0071`), showing that aggressive negative clipping (`clip=0.05`) interacts poorly with probability-space study averaging.
- **Critical Diagnostic Discovery**: Regardless of loss, there is an **~11-point AUROC cliff** between PA frontal studies (`0.846`) and bedside AP frontal studies (`0.735`), and a **~10-point cliff** between multi-view (`0.827`) and single-view (`0.724`) studies.

---

## 3. Frozen General VLM Vision Probing & Ensembling (`Split C`)

Fitting regularized L2 logistic probes (`C=0.01`) on frozen visual features (A+B train → C dev):

| Frozen Visual Backbone / Blend | Macro-AUROC | Enlarged Cardiomediastinum | Lung Opacity |
|---|---:|---:|---:|
| Frozen `EVA02-B` (336×336) | 0.7269 | 0.6351 | 0.6658 |
| Frozen `Janus-Pro-1B` vision tower (384×384) | 0.7430 | 0.6510 | 0.6782 |
| **Frozen `Qwen3.5-0.8B` vision tower (384×384 direct resize)** | **0.7828** | **0.6917** | **0.7187** |
| Frozen `Qwen3.5-0.8B` (384×384 aspect-preserving letterbox) | 0.7802 | — | — (`-0.0026`, CI `[-0.0049, -0.0003]`) |
| Equal-weight blend of all 3 frozen branches | 0.7737 | 0.6817 | 0.7115 |
| Fine-tuned `EVA` reference (`eva_oof`) | **0.7920** | **0.7043** | **0.7293** |
| Fine-tuned `EVA` + 50% frozen VLM specialist mix (2 hard classes) | 0.7917 | 0.7033 | 0.7281 (`-0.0002`, CI `[-0.0017, +0.0013]`) |

**Takeaways**:
- Modern multimodal vision encoders (`Qwen3.5` vision tower) carry surprisingly strong out-of-the-box medical radiographic representations (`0.7828` frozen vs. `0.7269` frozen `EVA02-B`).
- Full fine-tuning of `Qwen3.5` vision on full `A+B` further reached `0.7913` on `C` (and `0.8050` on the 859-study dev set).
- **Strong linear-probe score ≠ automatic ensemble gain**: Mixing a weaker frozen model into an already strong fine-tuned reference did not improve the reference; ensembling requires **comparable single-model strength + calibrated logit/stacking fusion**.

---

## 4. VLM Language Reasoning ("Observe-Then-Answer" CoT) Degrades Calibrated AUROC

Evaluated on a pre-selected 512-patient (`891`-study) subset of `C`, scoring per-pathology `Yes / No` logit differences averaged across views:

| Model & Adaptation | Direct Yes/No AUROC | Observe-Then-Answer AUROC | Δ (`Observe − Direct`) |
|---|---:|---:|---:|
| `Qwen3.5` Instruct (zero-shot) | **0.7420** | 0.7027 | **`-0.0393`** `[-0.0557, -0.0220]` |
| `Janus-Pro-1B` (initial single-vision) | 0.5716 | 0.5819 | `+0.0103` |
| `Janus-Pro-1B` (LoRA-adapted single-vision) | **0.7166** | 0.6948 | **`-0.0217`** |
| `Janus-Pro-1B` (LoRA-adapted dual-vision + EVA) | **0.7218** | 0.7050 | **`-0.0169`** |

**Takeaway**: Without supervised clinical report/observation training, asking a VLM to generate intermediate free-text radiographic observations introduces hallucination/anchoring noise that **consistently collapses Yes/No logit calibration** and hurts Macro-AUROC by `1.7–3.9` points.

---

## 5. Warm-Start Classifier Initialization (`Qwen3.8` Short-Budget Controlled Comparison)

On `1,380` training studies (`174` optimizer updates, identical backbone, augmentation, and sample order), initializing the linear classification head from a pre-fit `A+B` linear probe instead of random weights improved `C`-subset Macro-AUROC from `0.7111` to **`0.7318`** (**`+0.0208`**, 95% CI `[+0.0056, +0.0365]`), with gains concentrated on single-view studies (`+0.0472`).
