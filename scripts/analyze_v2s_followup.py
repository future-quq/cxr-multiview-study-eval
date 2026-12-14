"""Fixed, exploratory validation diagnostic; no fitting or test-label access."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.comparison import load_run, paired_patient_bootstrap, file_sha256
from src.data import load_manifest, study_table
from src.io_utils import write_json
from src.labels import CLASS_NAMES
from src.metrics import calculate_metrics


def main():
    out = ROOT / 'outputs/v2s_followup_diagnostic_20261017'
    if (out / 'diagnostic.json').exists():
        raise FileExistsError('Preserve the completed diagnostic')
    out.mkdir(parents=True, exist_ok=True)
    studies = study_table(load_manifest(ROOT / 'data/official_zip/val.csv'))
    y = studies[CLASS_NAMES].to_numpy()
    runs = {'baseline': 'pretrained_kd_v1/kd',
            'google_b0': 'medsiglip_kd_v1/student',
            'google_v2s': 'v2s_screen_v1/kd'}
    probabilities, provenance = {}, {}
    for name, directory in runs.items():
        probabilities[name], record = load_run(ROOT / 'outputs' / directory, studies)
        provenance[name] = dict(run=record['run'], files=record['files'],
                                cached_metrics_checked=record['cached_metrics_checked'])
    # One fixed global average, specified before looking at its result.
    probabilities['fixed_half_baseline_half_v2s'] = (
        probabilities['baseline'] + probabilities['google_v2s']) / 2
    metrics = {name: calculate_metrics(y, p) for name, p in probabilities.items()}
    assert all(m['auc_defined_classes'] == 10 for m in metrics.values())
    patients = studies.Subject_id.to_numpy()
    bootstrap = paired_patient_bootstrap(
        y, probabilities['baseline'], probabilities['fixed_half_baseline_half_v2s'],
        patients, repetitions=1000, seed=42)
    # Descriptive stability check only: these patients already influenced checkpoint selection.
    unique = np.unique(patients)
    np.random.default_rng(20261017).shuffle(unique)
    first_half = set(unique[:len(unique)//2])
    mask = np.array([p in first_half for p in patients])
    halves = []
    for name, selected in [('first_half', mask), ('second_half', ~mask)]:
        halves.append(dict(name=name, studies=int(selected.sum()),
            patients=int(len(np.unique(patients[selected]))),
            metrics={k: calculate_metrics(y[selected], p[selected])
                     for k, p in probabilities.items()}))
    rows = []
    for i, name in enumerate(CLASS_NAMES):
        row = dict(class_name=name, positives=int(y[:, i].sum()), negatives=int((1-y[:, i]).sum()))
        for model, values in metrics.items():
            row[model+'_auc'] = values['per_class_auc'][name]
        row['fixed_blend_gain'] = row['fixed_half_baseline_half_v2s_auc']-row['baseline_auc']
        rows.append(row)
    pd.DataFrame(rows).to_csv(out/'per_class.csv', index=False, encoding='utf-8-sig')
    result = dict(studies=len(studies), patients=len(unique), models=metrics,
        provenance=provenance, validation_sha256=file_sha256(ROOT/'data/official_zip/val.csv'),
        fixed_blend_weights={'baseline': 0.5, 'google_v2s': 0.5},
        fixed_blend_gain=metrics['fixed_half_baseline_half_v2s']['mean_auc']-metrics['baseline']['mean_auc'],
        bootstrap=bootstrap, patient_halves=halves,
        limitations=['Exploratory repeated use of validation selected checkpoints; no independent holdout.',
                     'Fixed patient halves are descriptive, not independent validation.',
                     'No combined-model latency check, no test inference, no official submission.'])
    write_json(out/'diagnostic.json', result)
    print(json.dumps(dict(auc={k:m['mean_auc'] for k,m in metrics.items()},
        fixed_blend_gain=result['fixed_blend_gain'],
        ci95=bootstrap['delta_percentile_interval'],
        halves=[dict(name=h['name'], auc={k:m['mean_auc'] for k,m in h['metrics'].items()})
                for h in halves]), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
