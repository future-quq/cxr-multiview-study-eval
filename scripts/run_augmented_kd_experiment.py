"""One continuous six-epoch mild-augmentation KD run; preserve all existing baselines."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.comparison import file_sha256
from src.io_utils import write_json
from src.training_pixel_cache import file_digest


def validated_history(directory):
    path = Path(directory)/'history.json'
    rows = json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    if len(rows) > 6 or any(r['epoch'] != i+1 or r['optimizer_updates'] != 1158
            or r['train_studies'] != 18513 or r['train_images'] != 30344 for i, r in enumerate(rows)):
        raise ValueError('Full image/study/update budget mismatch')
    return rows


def validate_recipe(recipe):
    fixed = dict(student_augmentation='mild', epochs=6, arch='efficientnet_b0',
        pooling='mean', batch_size=4, accum_steps=4, distill_alpha=.3, distill_temperature=2,
        deterministic_training=True, strict_updates=True, amp_dtype='bfloat16', img_size=320,
        resize_mode='letterbox', seed=42, pretrained=True, num_workers=2, lr=8e-5, head_lr_mult=5.)
    if any(recipe.get(k) != value for k, value in fixed.items()) or recipe.get('stop_after_epoch', 0) != 0:
        raise ValueError('Unexpected formal augmentation recipe')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--out', default='outputs/b0_augmented_kd_v1')
    args = parser.parse_args()
    os.chdir(ROOT)
    out = Path(args.out).resolve()
    recipe = json.loads((out/'recipe.json').read_text(encoding='utf-8'))
    validate_recipe(recipe)
    if not json.loads((out/'launch_verification.json').read_text(encoding='utf-8'))['ready_to_train']:
        raise ValueError('Prelaunch verification missing')
    for name, steps, updates in [('profile_largest.json', 16, 4), ('profile_random.json', 128, 32)]:
        probe = json.loads((out/name).read_text(encoding='utf-8'))
        if (probe['measured_micro_batches'] != steps or probe['measured_optimizer_updates'] != updates
                or probe['student_augmentation'] != 'mild' or not probe['strict_updates']):
            raise ValueError('Actual augmentation capacity/update gate failed')
    protected = ['src/train.py', 'src/model.py', 'src/transforms.py', 'src/data.py', 'src/engine.py',
        'src/distillation.py', 'src/ema.py', 'src/training_pixel_cache.py', 'src/augmented_pixel_cache.py',
        'scripts/train_augmented_cached.py', 'scripts/run_augmented_kd_experiment.py',
        'data/official_zip/train.csv', 'data/official_zip/val.csv']
    snapshot = {name: file_sha256(ROOT/name) for name in protected}
    snapshot['recipe.json'] = file_sha256(out/'recipe.json')
    prior = out/'protected_sources.json'
    if prior.exists() and json.loads(prior.read_text(encoding='utf-8')) != snapshot:
        raise ValueError('Sources or recipe changed since launch')
    write_json(prior, snapshot)
    source = json.loads((ROOT/'outputs/pretrained_kd_v1/pretrained_source.json').read_text(encoding='utf-8'))
    if file_sha256(source['path']) != source['sha256']:
        raise ValueError('ImageNet initialization source changed')
    cache = ROOT/'outputs/training_optimization_v1/pixel_cache'
    metadata = json.loads((cache/'metadata.json').read_text(encoding='utf-8'))
    if metadata['status'] != 'complete' or file_digest(cache/'pixels.npy') != metadata['pixels_sha256']:
        raise ValueError('Pixel cache integrity gate failed')
    for name in protected:
        path = out/'source'/name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((ROOT/name).read_bytes())
    lock = out/'running.lock'
    handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(handle, str(os.getpid()).encode()); os.close(handle)
    state = dict(status='running', pid=os.getpid(), epochs=6, started_local=time.strftime('%Y-%m-%d %H:%M:%S'),
        experiment='B0/RAD-DINO KD with mild student augmentation', official_baseline_preserved=75.03,
        local_single_baseline_auc=.7960490213270355, local_ensemble_baseline_auc=.8036961579901453,
        online_submission_performed=False)
    def progress(**values):
        state.update(values)
        write_json(out/'progress.pending.json', state)
        (out/'progress.pending.json').replace(out/'progress.json')
        print(json.dumps(state, ensure_ascii=False), flush=True)
    environment = {**os.environ, 'TORCH_HOME': str(ROOT/'outputs/pretrained_kd_v1/pretrained_sources'),
        'CHEST_PIXEL_CACHE': str(cache), 'CHEST_CPU_THREADS': '4', 'PYTHONIOENCODING': 'utf-8'}
    def run(command, logfile):
        with (out/logfile).open('a', encoding='utf-8') as log:
            child = subprocess.Popen([sys.executable, '-u', *command], cwd=ROOT, env=environment,
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            progress(child_pid=child.pid)
            if child.wait():
                raise RuntimeError(f'Child failed; inspect {logfile}')
    try:
        student = out/'student'
        history = validated_history(student)
        if len(history) < 6:
            command = ['scripts/train_augmented_cached.py', '--config', str(out/'recipe.json')]
            if (student/'last.pth').exists():
                command += ['--resume', str(student/'last.pth')]
            elif history or (student/'best.pth').exists():
                raise ValueError('Partial save without last checkpoint requires inspection')
            progress(stage='training', active_progress=str(student/'progress.json'))
            run(command, 'training_stdout.log')
        history = validated_history(student)
        if len(history) != 6:
            raise ValueError('Training did not finish six epochs')
        if any(file_sha256(ROOT/name) != snapshot[name] for name in protected):
            raise ValueError('Training source changed while running')
        if file_sha256(out/'recipe.json') != snapshot['recipe.json']:
            raise ValueError('Recipe changed while running')
        progress(stage='comparison')
        from scripts.compare_runs import main as compare
        result = compare(['--reference', str(ROOT/'outputs/pretrained_kd_v1/kd'), '--candidate', str(student),
            '--val-csv', str(ROOT/'data/official_zip/val.csv'), '--out', str(out/'against_baseline')])
        write_json(out/'student_spec.json', dict(kind='student', checkpoint=str(student/'best.pth'),
            native_gray_resize=True, warmup_view_shapes=[1,2,3,4,5]))
        progress(stage='original_validation')
        run(['scripts/infer_studies.py', '--spec', str(out/'student_spec.json'),
            '--manifest', str(ROOT/'data/official_zip/val.csv'), '--evaluate',
            '--reference-probabilities', str(student/'val_probabilities.csv'), '--benchmark', '60',
            '--out', str(out/'original_validation')], 'validation_stdout.log')
        reload = json.loads((out/'original_validation/report.json').read_text(encoding='utf-8'))
        if abs(reload['reload_macro_auc_difference']) > 1e-5 or reload['reload_probability_max_abs_difference'] > 2e-5:
            raise ValueError('Original-image reload did not reproduce training results')
        score = result['candidate']['metrics']['mean_auc']
        candidate_prepared = False
        if score > state['local_single_baseline_auc'] and reload['latency']['local_sample_budget_pass']:
            progress(stage='unlabeled_test_candidate')
            run(['scripts/infer_studies.py', '--spec', str(out/'student_spec.json'),
                '--manifest', str(ROOT/'data/official_zip/test.csv'), '--out', str(out/'unlabeled_test')],
                'test_stdout.log')
            import shutil
            import pandas as pd
            from src.data import load_manifest, study_table
            from src.labels import ID_COLUMNS
            from src.predict import validate_submission
            source_csv = out/'unlabeled_test/predictions/all_classes.csv'
            frame = pd.read_csv(source_csv, dtype={c: str for c in ID_COLUMNS})
            expected = list(map(tuple, study_table(load_manifest(ROOT/'data/official_zip/test.csv', labeled=False),
                labeled=False)[ID_COLUMNS].to_numpy()))
            checked = validate_submission(frame, expected, 'all')
            candidate = out/'candidate'; candidate.mkdir(exist_ok=False)
            shutil.copy2(source_csv, candidate/'submission.csv')
            write_json(candidate/'audit.json', dict(**checked, csv_sha256=file_sha256(source_csv),
                checkpoint_sha256=file_sha256(student/'best.pth'), local_validation_auc=score,
                official_T4_verified=False, online_submission_performed=False,
                local_ensemble_baseline_auc=state['local_ensemble_baseline_auc']))
            candidate_prepared = True
        progress(status='complete', stage='finished', completed_local=time.strftime('%Y-%m-%d %H:%M:%S'),
            best_auc=score, delta_vs_single=score-state['local_single_baseline_auc'],
            delta_vs_ensemble=score-state['local_ensemble_baseline_auc'], candidate_prepared=candidate_prepared,
            limitation='Single seed; validation-selected checkpoints; clean teacher to augmented student consistency KD')
    except BaseException as error:
        progress(status='failed', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
