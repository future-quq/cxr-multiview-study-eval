# Layer-0 Patient-Level Statistical Audit & Evaluation Toolkit

Before comparing model architectures or hyperparameters on multi-view medical imaging cohorts, evaluation itself must be leak-free and statistically calibrated.

This toolkit implements three decoupled steps:

1. **Split Integrity Check (`check_split.py`)**: Verifies exact subject coverage, guarantees no `Study_id` spans multiple patients, ensures view-level label consistency inside every study, and emits SHA-256 fingerprints.
2. **Minimum Detectable Effect (`mde.py`)**: Uses the Hanley & McNeil (1982) closed-form AUROC standard error scaled by a patient-clustering design effect (`design_effect`) and paired correlation (`rho`) to calculate how large an AUROC gain must be to be statistically resolvable at a given `alpha` and `power`.
3. **Patient-Clustered Paired Bootstrap (`evaluate.py`)**: Resamples whole patients (preserving all studies of each sampled patient), evaluates single-view vs. multi-view strata, and issues a pre-registered verdict:
   - `adopt`: 95% CI excludes `0` **and** `delta >= macro_mde`
   - `weak_positive`: 95% CI excludes `0`, **but** `delta < macro_mde` (record only; avoid hill-climbing noise)
   - `no_evidence`: 95% CI crosses `0` (not statistically resolvable; do **not** claim "zero effect")
   - `reject`: 95% CI lies entirely below `0`

## Quick Usage

```bash
# 1. Verify patient-level split integrity
python -m evaluation.check_split \
  --manifest data/manifest.csv \
  --split data/patient_split.csv \
  --out outputs/split_check.json

# 2. Compute Hanley-McNeil + clustering MDE before running experiments
python -m evaluation.mde \
  --manifest data/manifest.csv \
  --split data/patient_split.csv \
  --group C \
  --design-effect 1.30 \
  --rho 0.85 \
  --out outputs/mde_C_samearch.json

# 3. Evaluate candidate vs control on identical patients
python -m evaluation.evaluate \
  --manifest data/manifest.csv \
  --split data/patient_split.csv \
  --group C \
  --pred outputs/candidate_pred.csv \
  --control outputs/control_pred.csv \
  --mde-file outputs/mde_C_samearch.json \
  --n-boot 2000 \
  --out outputs/eval_C.json
```
