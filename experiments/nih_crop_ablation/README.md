# Public NIH ChestX-ray14 Replication: Equal-Compute Local-Crop Ablation

This experiment tests a subtle methodological question in chest X-ray classification:

> **When adding local crops to a global chest X-ray classifier improves AUROC over a single full-image baseline, is the gain actually coming from local crop geometry—or merely from extra encoder forward passes?**

## Protocol Summary

- **Dataset**: Public NIH ChestX-ray14 original PNGs (NIH Clinical Center, Wang et al., CVPR 2017). Raw images are **not** bundled in this repository.
- **Patient-Isolated Cohort**: 1 image per patient — `2,200` train / `550` dev / `1,100` locked test patients (`7` thoracic findings, label-enriched to guarantee evaluable minimum positives per split).
- **Backbone**: ImageNet-22K→1K `ConvNeXt-Tiny` (`384×384`), identical optimizer (`AdamW`), schedule, BCE loss, and per-slot synchronized augmentation seeds across all 3 arms.
- **3 Arms × 3 Random Seeds** (`20261107`, `20261108`, `20261109`):
  1. `single_full`: 1 full-image encoding
  2. `three_full`: 3 full-image encodings (**equal-compute control**)
  3. `full_two_local`: 1 full image + 2 fixed square local windows (`x = 0.30, 0.70`, vertically centered, side `0.75 × min(W, H)`)

## Key Results (Locked 1,100-Patient Test Set, Mean over 3 Seeds)

Full per-seed and per-label metrics are recorded in [`results_summary.json`](results_summary.json) and analyzed in [`../../docs/nih_crop_ablation_report.md`](../../docs/nih_crop_ablation_report.md).

| Evaluation Readout | `single_full` | `three_full` (Equal-Compute) | `full_two_local` | `local − single` (95% CI) | `local − three_full` (95% CI) |
|---|---:|---:|---:|---:|---:|
| Assigned views | 0.7365 | **0.7631** | 0.7595 | `+0.0230` `[+0.0162, +0.0296]` | `-0.0036` `[-0.0086, +0.0012]` |
| Common single-full readout | 0.7365 | **0.7631** | 0.7559 | `+0.0194` `[+0.0131, +0.0258]` | **`-0.0072` `[-0.0115, -0.0031]`** |

Comparing only against `single_full` creates a false `+0.0230` AUROC attribution to local crops; controlling for identical encoder forward passes (`three_full`) reverses the conclusion.

## Reproduction

1. Obtain NIH ChestX-ray14 from the [NIH Clinical Center Box repository](https://nihcc.app.box.com/v/ChestXray-NIHCC) and download `convnext_tiny_22k_1k_384.pth` from the official [ConvNeXt release](https://github.com/facebookresearch/ConvNeXt).
2. Set environment variables and run:

```bash
export NIH_DATA_DIR=/path/to/nih_data
export NIH_META_CSV=/path/to/Data_Entry_2017_v2020.csv
export NIH_WEIGHTS_PATH=/path/to/convnext_tiny_22k_1k_384.pth
export NIH_OUT_DIR=./outputs/nih_crop_ablation

python experiments/nih_crop_ablation/cohort.py
python experiments/nih_crop_ablation/cache.py
python experiments/nih_crop_ablation/train.py --preflight
python experiments/nih_crop_ablation/train.py
```

## Data Attribution

- Images and weak labels: NIH Clinical Center ChestX-ray14 dataset.
- Wang X, Peng Y, Lu L, Lu Z, Bagheri M, Summers RM. *ChestX-ray8: Hospital-Scale Chest X-Ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases*. CVPR 2017. DOI: `10.1109/CVPR.2017.369`.
