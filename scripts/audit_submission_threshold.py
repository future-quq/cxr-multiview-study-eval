"""Measure AUC information lost by threshold export, without changing a model."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from src.comparison import align_probabilities
from src.data import load_manifest,study_table
from src.io_utils import write_json
from src.labels import CLASS_NAMES
from src.metrics import calculate_metrics


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--out',default='outputs/submission_score_audit_20261016')
    args=p.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    studies=study_table(load_manifest(ROOT/'data/official_zip/val.csv'))
    truth=studies[CLASS_NAMES].to_numpy(np.float32)
    sources={
        'old_kd':ROOT/'outputs/student_kd_screen_v2/kd/val_probabilities.csv',
        'teacher':ROOT/'outputs/official_teacher_v1/head/val_probabilities.csv',
        'pretrained_control':ROOT/'outputs/pretrained_kd_v1/control/val_probabilities.csv',
        'pretrained_kd':ROOT/'outputs/pretrained_kd_v1/kd/val_probabilities.csv'}
    results={};rows=[]
    for name,path in sources.items():
        if not path.exists():continue
        probabilities=align_probabilities(path,studies)
        metrics={}
        variants=dict(full_probabilities=probabilities,
                      threshold_point5_missing_zero=np.where(probabilities>=.5,probabilities,0.),
                      binary_point5=(probabilities>=.5).astype(float))
        for mode,value in variants.items():metrics[mode]=calculate_metrics(truth,value)
        results[name]=dict(source=str(path),variants=metrics,
                          studies_without_positive=int((probabilities<.5).all(1).sum()),
                          retained_probability_fraction=float((probabilities>=.5).mean()))
        for c in CLASS_NAMES:
            original=metrics['full_probabilities']['per_class_auc'][c]
            truncated=metrics['threshold_point5_missing_zero']['per_class_auc'][c]
            rows.append(dict(model=name,category=c,positives=int(studies[c].sum()),
                             full_auc=original,threshold_missing_zero_auc=truncated,
                             auc_drop=None if original is None else original-truncated))
    write_json(out/'threshold_audit.json',dict(studies=len(studies),models=results,
        reported_official_score=54.58,reported_submission_local_time='2026-10-16 17:26:32',
        submitted_csv_variant='not yet confirmed by user',
        interpretation='Validation-only simulation; official handling of omitted probabilities, score scaling and test generalization are not confirmed. Numerical proximity is evidence for investigation, not proof.'))
    pd.DataFrame(rows).to_csv(out/'per_class_auc_loss.csv',index=False,encoding='utf-8-sig')
    print('Validation threshold audit saved; no GPU inference, model changes or official submission')


if __name__=='__main__':main()
