"""Frozen-protocol patient holdout replication, with fresh pretrained starts."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.comparison import align_probabilities, file_sha256, paired_patient_bootstrap
from src.data import load_manifest, study_table
from src.io_utils import write_json
from src.labels import CLASS_NAMES
from src.metrics import calculate_metrics


def verify_patient_partition(original, training, holdout, selection):
    patients = [set(f.Subject_id) for f in (training, holdout, selection)]
    if any(patients[i] & patients[j] for i in range(3) for j in range(i+1, 3)):
        raise ValueError('Patient overlap between training, holdout or checkpoint selection')
    if patients[0] | patients[1] != set(original.Subject_id):
        raise ValueError('Training/holdout patients do not reconstruct original training set')
    combined = training.set_index('image').combine_first(holdout.set_index('image')).sort_index()
    expected = original.set_index('image').sort_index()
    if not combined.equals(expected):
        raise ValueError('Partition changed original image identities, labels or study membership')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--out', default='outputs/eva_x_patient_check_v1')
    args = parser.parse_args()
    os.chdir(ROOT)
    out = Path(args.out).resolve()
    if (out/'progress.json').exists():
        raise FileExistsError('Preserve prior patient check; do not launch twice')
    protocol = json.loads((out/'protocol.json').read_text(encoding='utf-8'))
    training, holdout = [load_manifest(out/(name+'.csv')) for name in ('train', 'holdout')]
    verify_patient_partition(load_manifest('data/official_zip/train.csv'), training, holdout,
                             load_manifest('data/official_zip/val.csv'))
    recipes = {name:json.loads((out/(name+'_recipe.json')).read_text(encoding='utf-8'))
               for name in ('eva_x', 'b0_supervised')}
    for name, recipe in recipes.items():
        if (recipe['train_csv'] != str(out/'train.csv') or recipe['val_csv'] != str(ROOT/'data/official_zip/val.csv')
                or recipe['epochs'] != 6 or recipe['seed'] != 42 or recipe['resume']
                or recipe['distill_alpha'] != 0 or not recipe['pretrained']
                or recipe['batch_size'] * recipe['accum_steps'] != 16
                or not recipe['deterministic_training']):
            raise ValueError('Patient check must use fresh fixed recipes and selection-only validation')
    protected = ['src/train.py', 'src/model.py', 'src/data.py', 'src/engine.py', 'src/deployment.py',
                 'src/ema.py', 'src/eva_x_adapter.py', 'src/transforms.py', 'src/training_pixel_cache.py',
                 'scripts/train_eva_x.py', 'scripts/train_with_pixel_cache.py', 'scripts/infer_eva_x.py',
                 'scripts/infer_studies.py', 'scripts/run_eva_x_patient_check.py']
    protected_paths = [ROOT/name for name in protected] + [out/name for name in (
        'protocol.json', 'train.csv', 'holdout.csv', 'eva_x_recipe.json', 'b0_supervised_recipe.json')]
    hashes = {str(path):file_sha256(path) for path in protected_paths}
    write_json(out/'protected_sources.json', hashes)
    for name in protected:
        target = out/'source'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/name, target)
    status = dict(status='running', pid=os.getpid(), started_local=time.strftime('%Y-%m-%d %H:%M:%S'),
                  experiment=protocol['purpose'], checkpoint_selection='official validation only',
                  holdout_patients=holdout.Subject_id.nunique(), holdout_studies=len(study_table(holdout)),
                  online_submission_performed=False)
    def progress(**values):
        status.update(values)
        write_json(out/'progress.pending.json', status)
        (out/'progress.pending.json').replace(out/'progress.json')
        print(json.dumps(status, ensure_ascii=False), flush=True)
    environment = {**os.environ, 'CHEST_PIXEL_CACHE':str(ROOT/'outputs/training_optimization_v1/pixel_cache'),
                   'CHEST_CPU_THREADS':'4', 'CHEST_EVA_CHECKPOINTING':'0', 'PYTHONIOENCODING':'utf-8',
                   'TORCH_HOME':str(ROOT/'outputs/pretrained_kd_v1/pretrained_sources')}
    def run(command, logfile):
        if any(file_sha256(path) != digest for path,digest in hashes.items()):
            raise RuntimeError('Frozen source, partition or recipe changed')
        with (out/logfile).open('a', encoding='utf-8') as stream:
            child = subprocess.Popen([sys.executable, '-u', *command], cwd=ROOT, env=environment,
                stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            progress(child_pid=child.pid)
            if child.wait():
                raise RuntimeError(f'Patient check failed; inspect {logfile}')
    try:
        for name, launcher in [('eva_x', 'scripts/train_eva_x.py'),
                               ('b0_supervised', 'scripts/train_with_pixel_cache.py')]:
            progress(stage='training_'+name, active_progress=str(out/name/'progress.json'))
            run([launcher, '--config', str(out/(name+'_recipe.json'))], name+'.stdout.log')
            history = json.loads((out/name/'history.json').read_text(encoding='utf-8'))
            updates = math.ceil(len(study_table(training))/16)
            if len(history) != 6 or any(row['train_studies'] != len(study_table(training))
                    or row['train_images'] != len(training) or row['optimizer_updates'] != updates for row in history):
                raise RuntimeError('Fixed six-epoch training budget was not completed')
            write_json(out/(name+'_deployment.json'), dict(kind='student', checkpoint=name+'/best.pth',
                       native_gray_resize=True, warmup_view_shapes=[1, 2, 3, 4, 5, 6]))
        # Both runs/checkpoints are finished before opening held-out labels for metrics.
        predictions = {}
        studies = study_table(holdout)
        truth = studies[CLASS_NAMES].to_numpy()
        for name, launcher in [('eva_x', 'scripts/infer_eva_x.py'),
                               ('b0_supervised', 'scripts/infer_studies.py')]:
            progress(stage='holdout_'+name, active_progress=str(out/(name+'_holdout')/'progress.json'))
            run([launcher, '--spec', str(out/(name+'_deployment.json')), '--manifest', str(out/'holdout.csv'),
                 '--evaluate', '--out', str(out/(name+'_holdout'))], name+'_holdout.stdout.log')
            predictions[name] = align_probabilities(out/(name+'_holdout')/'predictions/probabilities.csv', studies)
        progress(stage='comparison', active_progress='')
        metrics = {name:calculate_metrics(truth,p) for name,p in predictions.items()}
        bootstrap = paired_patient_bootstrap(truth, predictions['b0_supervised'], predictions['eva_x'],
                                              studies.Subject_id.to_numpy(), repetitions=1000, seed=42)
        result = dict(metrics=metrics, delta_auc=metrics['eva_x']['mean_auc']-metrics['b0_supervised']['mean_auc'],
                      bootstrap=bootstrap, protocol=protocol, official_score=None,
                      limitation='One independent patient split; no new hyperparameters chosen on holdout; this compares supervised B0, not the previous KD baseline; not an official-test score estimate')
        write_json(out/'result.json', result)
        (out/'结果说明.md').write_text(
            '# 独立患者复核\n\n本轮两种模型均从原始预训练权重重新训练，未见留出患者。'
            f'\n\nEVA-X AUC {metrics["eva_x"]["mean_auc"]:.6f}；B0监督对照AUC '
            f'{metrics["b0_supervised"]["mean_auc"]:.6f}；差值{result["delta_auc"]:+.6f}。'
            '\n\n按原官方验证集选检查点，留出集只在两组训练完后评价。'
            '这是与B0监督训练配方的比较，不能冒充与旧KD模型的同配方复验，也不是官方预测。\n', encoding='utf-8')
        progress(status='complete', stage='finished', child_pid=None, delta_auc=result['delta_auc'],
                 auc={name:m['mean_auc'] for name,m in metrics.items()},
                 ci95=bootstrap['delta_percentile_interval'], completed_local=time.strftime('%Y-%m-%d %H:%M:%S'))
    except BaseException as error:
        progress(status='failed', error=f'{type(error).__name__}: {error}')
        raise


if __name__ == '__main__':
    main()
