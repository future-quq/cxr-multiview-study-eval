"""Google teacher screening -> gated six-epoch KD, preserving prior experiments."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EXPECTED_SHA = '3e1722b8100cca8b87cfe16e42140737aa6d312854e9e6bc24dff6db70e21d72'
EXPECTED_BYTES = 3513309984


def teacher_gate(student, teacher, blend, minimum_gain=.003):
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in (student, teacher, blend)):
        raise ValueError('AUC values must be finite within [0,1]')
    return dict(continue_student=bool(max(teacher, blend) - student >= minimum_gain),
                student_auc=student, teacher_auc=teacher, fixed_blend_auc=blend,
                minimum_exploratory_gain=minimum_gain,
                interpretation='Heuristic resource gate on the existing validation set, not significance or an independent estimate')


def profile_images(manifest):
    import numpy as np
    import pandas as pd
    names = pd.read_csv(manifest, dtype=str).image.tolist()
    indices = np.random.default_rng(42).permutation(len(names))[:128]
    return [names[i] for i in indices]


def profile(model, out):
    import numpy as np
    import torch
    from scripts.medical_teacher import load_encoder, encode_one
    from src.data import resolve_image_root
    from src.image_store import ImageStore
    from src.io_utils import configure_runtime, write_json
    configure_runtime()
    encoder, processor, identity = load_encoder(SimpleNamespace(
        model='medsiglip', local_model=str(model), hf_auth=False, device='cuda'))
    names = profile_images(ROOT/'data/official_zip/train.csv')
    store = ImageStore(resolve_image_root(ROOT/'data/official_zip/train.csv'))
    times = []
    torch.cuda.reset_peak_memory_stats()
    try:
        for index, name in enumerate(names):
            torch.cuda.synchronize()
            started = time.perf_counter()
            with store.open(name) as image:
                feature, shape = encode_one(encoder, processor, image.convert('RGB'), torch.device('cuda'), 'medsiglip')
            torch.cuda.synchronize()
            times.append(time.perf_counter()-started)
            if index in (0, 31, 63, 95, 127):
                print(json.dumps(dict(stage='real_image_profile', images=index+1, total=len(names))), flush=True)
    finally:
        store.close()
    report = dict(images=len(names), source='seed42 sample of original training images; no validation or test labels',
                  encoder=identity, input_shape=shape, feature_dim=len(feature),
                  seconds_per_image_warm=float(np.mean(times[4:])), first_image_seconds=times[0],
                  peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                  estimated_train_val_encoder_seconds=float(np.mean(times[4:])*31766),
                  estimate_scope='Short-sample forward/read estimate, excludes download, head training, student training and shard overhead')
    write_json(out/'real_image_profile.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--model-directory', default='outputs/medsiglip_source_v1')
    parser.add_argument('--out', default='outputs/medsiglip_kd_v1')
    parser.add_argument('--wait-for-download', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    model, out = Path(args.model_directory).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = out/'running.lock'
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode()); os.close(descriptor)
    from src.io_utils import write_json
    from src.distillation import sha256_file
    status = dict(status='running', pid=os.getpid(), teacher='google/medsiglip-448',
                  started_local=time.strftime('%Y-%m-%d %H:%M:%S'), training_started=False,
                  online_submission_performed=False, existing_model_preserved=True)

    def progress(**values):
        status.update(values)
        temporary = out/'progress.pending.json'
        write_json(temporary, status); temporary.replace(out/'progress.json')
        print(json.dumps(status, ensure_ascii=False), flush=True)

    environment = {**os.environ, 'PYTHONIOENCODING': 'utf-8',
                   'TORCH_HOME': str(ROOT/'outputs/pretrained_kd_v1/pretrained_sources'),
                   'CHEST_PIXEL_CACHE': str(ROOT/'outputs/training_optimization_v1/pixel_cache'),
                   'CHEST_CPU_THREADS': '4', 'HF_HUB_OFFLINE': '1'}

    def run(command, log):
        with (out/log).open('a', encoding='utf-8') as stream:
            child = subprocess.Popen([sys.executable, '-u', *command], cwd=ROOT,
                stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=environment,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            progress(child_pid=child.pid)
            if child.wait():
                raise RuntimeError(f'Stage failed: inspect {log}')

    try:
        progress(stage='waiting_for_weight_download')
        began = time.monotonic()
        while not (model/'model.safetensors').is_file():
            if not args.wait_for_download or time.monotonic()-began > 4*3600:
                raise FileNotFoundError('Verified source weight not downloaded; training has not started')
            time.sleep(10)
        if (model/'model.safetensors').stat().st_size != EXPECTED_BYTES or sha256_file(model/'model.safetensors') != EXPECTED_SHA:
            raise ValueError('Google source weight size/SHA256 mismatch')
        write_json(model/'source_verification.json', dict(model='google/medsiglip-448',
                   revision='9cea28a1a1195f665105faa6e8544c112fd960a4', bytes=EXPECTED_BYTES,
                   sha256=EXPECTED_SHA, hash_matches_official_lfs=True, token_logged=False))
        progress(stage='cuda_engineering_smoke')
        if not (out/'smoke.json').is_file():
            run(['scripts/medical_teacher.py', 'smoke', '--model', 'medsiglip', '--local-model', str(model),
                 '--device', 'cuda', '--out', str(out/'smoke.json')], 'smoke.log')
        if not json.loads((out/'smoke.json').read_text(encoding='utf-8'))['passed']:
            raise ValueError('Prior engineering smoke did not pass')
        progress(stage='real_image_profile')
        if not (out/'real_image_profile.json').is_file():
            report = profile(model, out)
            progress(estimated_teacher_encoder_seconds=report['estimated_train_val_encoder_seconds'])
        # Release the frozen encoder before the independently resumable extraction child.
        import torch
        torch.cuda.empty_cache()
        teacher = ROOT/'outputs/medsiglip_teacher_v1'
        complete = teacher/'head/head_training.json'
        if not complete.is_file():
            progress(stage='teacher_feature_extraction_and_head_training', training_started=True)
            run(['scripts/run_official_teacher.py', '--model', 'medsiglip', '--local-model', str(model),
                 '--data', str(ROOT/'data/official_zip'), '--out', str(teacher)], 'teacher.log')
        progress(stage='teacher_quality_gate')
        import numpy as np
        from src.data import load_manifest, study_table
        from src.comparison import align_probabilities
        from src.labels import CLASS_NAMES
        from src.metrics import calculate_metrics
        table = study_table(load_manifest(ROOT/'data/official_zip/val.csv'))
        truth = table[CLASS_NAMES].to_numpy(np.float32)
        student_probs = align_probabilities(ROOT/'outputs/pretrained_kd_v1/kd/val_probabilities.csv', table)
        teacher_probs = align_probabilities(teacher/'head/val_probabilities.csv', table)
        scores = [calculate_metrics(truth, values) for values in
                  (student_probs, teacher_probs, .75*student_probs+.25*teacher_probs)]
        gate = teacher_gate(*(score['mean_auc'] for score in scores))
        gate.update(student_metrics=scores[0], teacher_metrics=scores[1], fixed_blend_metrics=scores[2],
                    blend_weights={'existing_student': .75, 'google_teacher': .25},
                    student_probability_sha256=sha256_file(ROOT/'outputs/pretrained_kd_v1/kd/val_probabilities.csv'),
                    teacher_probability_sha256=sha256_file(teacher/'head/val_probabilities.csv'))
        write_json(out/'teacher_screen.json', gate)
        if not gate['continue_student']:
            progress(status='complete', stage='teacher_screen_no_student_run', student_training_started=False,
                     teacher_auc=gate['teacher_auc'], fixed_blend_auc=gate['fixed_blend_auc'],
                     reason='Teacher and fixed blend failed the preregistered exploratory gain gate')
            return
        progress(stage='student_distillation', student_training_started=True, teacher_auc=gate['teacher_auc'])
        recipe = out/'student_recipe.json'
        command = ['scripts/train_with_pixel_cache.py', '--config', str(recipe)]
        if (out/'student/last.pth').exists():
            command += ['--resume', str(out/'student/last.pth')]
        run(command, 'student.log')
        progress(stage='comparison')
        for name, reference in [('against_supervised', 'control'), ('against_rad_dino_kd', 'kd')]:
            run(['scripts/compare_runs.py', '--reference', str(ROOT/f'outputs/pretrained_kd_v1/{reference}'),
                 '--candidate', str(out/'student'), '--val-csv', str(ROOT/'data/official_zip/val.csv'),
                 '--out', str(out/name)], f'{name}.log')
        progress(status='complete', stage='finished', finished_local=time.strftime('%Y-%m-%d %H:%M:%S'))
    except BaseException as error:
        progress(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
