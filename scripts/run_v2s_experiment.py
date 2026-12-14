"""Isolated V2-S control/Google-KD screen with paired fixed training budgets."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def validated_history(directory):
    path = Path(directory)/'history.json'
    history = json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    if len(history) > 6 or any(row['optimizer_updates'] != 1158 or row['train_studies'] != 18513
                              or row['train_images'] != 30344 for row in history):
        raise ValueError('Fixed full-study/image/update budget failed')
    return history


def validate_recipes(recipes):
    excluded = {'out', 'distill_cache', 'distill_alpha'}
    first, second = recipes['control'], recipes['kd']
    if {k:v for k,v in first.items() if k not in excluded} != {k:v for k,v in second.items() if k not in excluded}:
        raise ValueError('Control/KD must share initialization and all non-teacher settings')
    if (first['arch'] != 'efficientnet_v2_s' or first['epochs'] != 6
            or first['batch_size'] * first['accum_steps'] != 16
            or not first['deterministic_training'] or not first['pretrained']
            or first['img_size'] != 320 or first['pooling'] != 'mean'
            or first['distill_alpha'] != 0 or second['distill_alpha'] != .3
            or not first['expected_initial_state'] or not second['distill_cache']):
        raise ValueError('Unexpected V2-S fixed screen recipe')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--out', default='outputs/v2s_screen_v1')
    args = parser.parse_args()
    os.chdir(ROOT)
    out = Path(args.out).resolve()
    from src.distillation import sha256_file
    from src.io_utils import write_json
    recipes = {arm: json.loads((out/f'{arm}_recipe.json').read_text(encoding='utf-8')) for arm in ('control','kd')}
    validate_recipes(recipes)
    prerequisites = ['profile_largest.json', 'profile_random.json', 'profile_latency.json', 'launch_verification.json']
    for name in prerequisites:
        if not (out/name).is_file():
            raise FileNotFoundError(f'Capacity/runtime gate missing: {name}')
    if not json.loads((out/'launch_verification.json').read_text(encoding='utf-8'))['ready_to_train']:
        raise ValueError('Prelaunch checks did not pass')
    cache = ROOT/'outputs/training_optimization_v1/pixel_cache'
    metadata = json.loads((cache/'metadata.json').read_text(encoding='utf-8'))
    if metadata['status'] != 'complete' or sha256_file(cache/'pixels.npy') != metadata['pixels_sha256']:
        raise ValueError('Training pixel cache integrity gate failed')
    initialization = json.loads((out/'initialization.json').read_text(encoding='utf-8'))
    if sha256_file(Path(initialization['pretrained_path'])) != initialization['pretrained_sha256']:
        raise ValueError('Pretrained source changed')
    protected = ['src/train.py','src/model.py','src/data.py','src/engine.py','src/transforms.py',
                 'src/distillation.py','src/ema.py','src/training_pixel_cache.py','scripts/train_with_pixel_cache.py',
                 'data/official_zip/train.csv','data/official_zip/val.csv','scripts/run_v2s_experiment.py']
    snapshot = {name: sha256_file(ROOT/name) for name in protected}
    snapshot.update({f'{arm}_recipe.json': sha256_file(out/f'{arm}_recipe.json') for arm in recipes})
    previous = out/'protected_sources.json'
    if previous.exists() and json.loads(previous.read_text(encoding='utf-8')) != snapshot:
        raise ValueError('Source or recipe changed since launch')
    write_json(previous, snapshot)
    lock = out/'running.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    status = dict(status='running', pid=os.getpid(), started_local=time.strftime('%Y-%m-%d %H:%M:%S'),
                  experiment='V2-S mean320 control vs Google MedSigLIP KD', online_submission_performed=False,
                  official_baseline_preserved=75.03)

    def progress(**values):
        status.update(values)
        pending = out/'progress.pending.json'
        write_json(pending, status); pending.replace(out/'progress.json')
        print(json.dumps(status, ensure_ascii=False), flush=True)

    environment = {**os.environ, 'TORCH_HOME': str(out/'pretrained_sources'),
                   'CHEST_PIXEL_CACHE': str(cache), 'CHEST_CPU_THREADS': '4', 'PYTHONIOENCODING': 'utf-8'}

    def run(command, logfile):
        with (out/logfile).open('a', encoding='utf-8') as log:
            child = subprocess.Popen([sys.executable, '-u', *command], cwd=ROOT, env=environment,
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            progress(child_pid=child.pid)
            if child.wait():
                raise RuntimeError(f'Child stage failed; inspect {logfile}')

    try:
        progress(stage='starting')
        for epoch in range(1, 7):
            for arm in ('control', 'kd'):
                if len(validated_history(out/arm)) >= epoch:
                    continue
                for name in protected:
                    if sha256_file(ROOT/name) != snapshot[name]:
                        raise ValueError(f'Protected source changed: {name}')
                for name in recipes:
                    if sha256_file(out/f'{name}_recipe.json') != snapshot[f'{name}_recipe.json']:
                        raise ValueError(f'Protected recipe changed: {name}')
                progress(stage='training', arm=arm, epoch=epoch, epochs_per_arm=6)
                command = ['scripts/train_with_pixel_cache.py', '--config', str(out/f'{arm}_recipe.json'),
                           '--stop-after-epoch', str(epoch)]
                if (out/arm/'last.pth').exists():
                    command += ['--resume', str(out/arm/'last.pth')]
                elif (out/arm/'best.pth').exists():
                    raise ValueError('Partial checkpoint save requires inspection')
                run(command, f'{arm}_stdout.log')
                if len(validated_history(out/arm)) != epoch:
                    raise ValueError('Completed epoch did not match fixed budget')
        progress(stage='comparison')
        from scripts.compare_runs import main as compare
        paired = compare(['--reference', str(out/'control'), '--candidate', str(out/'kd'),
                          '--val-csv', str(ROOT/'data/official_zip/val.csv'), '--out', str(out/'kd_comparison')])
        for arm in ('control', 'kd'):
            compare(['--reference', str(ROOT/'outputs/pretrained_kd_v1/kd'), '--candidate', str(out/arm),
                     '--val-csv', str(ROOT/'data/official_zip/val.csv'), '--out', str(out/f'{arm}_against_current')])
        scores = {arm: json.loads((out/arm/'val_metrics.json').read_text(encoding='utf-8'))['mean_auc'] for arm in recipes}
        selected = max(scores, key=scores.get)
        progress(stage='validation_reload', selected_arm=selected)
        write_json(out/'selected_spec.json', dict(kind='student', checkpoint=str(out/selected/'best.pth'),
                   native_gray_resize=True, warmup_view_shapes=[1,2,3,4,5]))
        run(['scripts/infer_studies.py', '--spec', str(out/'selected_spec.json'),
             '--manifest', str(ROOT/'data/official_zip/val.csv'), '--evaluate',
             '--reference-probabilities', str(out/selected/'val_probabilities.csv'),
             '--benchmark', '60', '--out', str(out/'selected_reload')], 'selected_reload.log')
        reload = json.loads((out/'selected_reload/report.json').read_text(encoding='utf-8'))
        if abs(reload['reload_macro_auc_difference']) > 1e-5 or reload['reload_probability_max_abs_difference'] > 2e-5:
            raise ValueError('Selected model reload diverged; inspect deployment before creating a submission')
        candidate_prepared = False
        if scores[selected] > .7960490213270355 and reload['latency']['local_sample_budget_pass']:
            progress(stage='unlabeled_test_candidate')
            run(['scripts/infer_studies.py', '--spec', str(out/'selected_spec.json'),
                 '--manifest', str(ROOT/'data/official_zip/test.csv'),
                 '--out', str(out/'selected_test')], 'selected_test.log')
            import pandas as pd
            import shutil
            from src.predict import validate_submission
            from src.data import load_manifest, study_table
            from src.labels import ID_COLUMNS
            source = out/'selected_test/predictions/all_classes.csv'
            frame = pd.read_csv(source, dtype={column:str for column in ID_COLUMNS})
            expected = list(map(tuple, study_table(load_manifest(ROOT/'data/official_zip/test.csv', labeled=False),
                                                  labeled=False)[ID_COLUMNS].to_numpy()))
            audit = validate_submission(frame, expected, 'all')
            candidate = out/'candidate'
            candidate.mkdir(exist_ok=False)
            shutil.copy2(source, candidate/'submission.csv')
            write_json(candidate/'audit.json', dict(**audit, selected_arm=selected,
                       local_validation_auc=scores[selected], csv_sha256=sha256_file(candidate/'submission.csv'),
                       checkpoint_sha256=sha256_file(out/selected/'best.pth'),
                       official_baseline_score=75.03, official_T4_verified=False, online_submission_performed=False,
                       interpretation='Local candidate only; local gain is not an official score prediction'))
            candidate_prepared = True
        progress(status='complete', stage='finished', selected_arm=selected,
                 control_auc=scores['control'], kd_auc=scores['kd'],
                 delta_vs_existing_local=scores[selected]-.7960490213270355,
                 candidate_prepared=candidate_prepared,
                 completed_local=time.strftime('%Y-%m-%d %H:%M:%S'),
                 limitation='Single seed; local validation only; different backbone and KD teacher from prior RAD-DINO B0; no online upload')
    except BaseException as error:
        progress(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
