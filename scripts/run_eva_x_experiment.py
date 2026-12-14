"""Fixed six-epoch direct finetune, original-image reload, conditional export."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.distillation import sha256_file
from src.io_utils import write_json
from src.eva_x_adapter import SOURCE, SOURCE_SHA256


def validate_launch(out):
    recipe = json.loads((out / 'recipe.json').read_text(encoding='utf-8'))
    expected = dict(arch='eva_x_small_320', pooling='mean', img_size=320, epochs=6,
                    batch_size=4, accum_steps=4, pretrained=True, deterministic_training=True,
                    student_augmentation='none', distill_alpha=0.0, strict_updates=True,
                    amp_dtype='bfloat16', hflip=0.0, seed=42, early_stop=0)
    if any(recipe.get(k) != v for k, v in expected.items()):
        raise ValueError('EVA-X fixed recipe changed')
    initial = json.loads((out / 'initialization.json').read_text(encoding='utf-8'))
    if recipe['expected_initial_state'] != initial['initial_state_sha256']:
        raise ValueError('Initial state differs from recipe')
    for name in ('profile_largest_without_recompute.json', 'profile_random.json'):
        record = json.loads((out / name).read_text(encoding='utf-8'))
        if (not record['backbone_finetuning_verified'] or record['max_training_views'] != 0
                or record['initial_state_sha256'] != recipe['expected_initial_state']
                or record['peak_cuda_allocated_mib'] >= .85 * record['gpu_total_mib']
                or record['loss'] <= 0 or record['measured_optimizer_updates'] < 1):
            raise ValueError('Real-image training profile gate failed')
    if sha256_file(SOURCE) != SOURCE_SHA256:
        raise ValueError('Pretrained source integrity gate failed')
    return recipe


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--out', default='outputs/eva_x_finetune_v1')
    args = parser.parse_args()
    os.chdir(ROOT)
    out = Path(args.out).resolve()
    recipe = validate_launch(out)
    lock = out / 'running.lock'
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode()); os.close(descriptor)
    status = dict(status='running', pid=os.getpid(), started_local=time.strftime('%Y-%m-%d %H:%M:%S'),
                  experiment='EVA-X-S direct full-encoder finetuning, no distillation',
                  epochs=6, official_baseline_preserved=75.03,
                  local_single_baseline_auc=0.7960490213270355,
                  local_ensemble_baseline_auc=0.8036961579901453,
                  online_submission_performed=False)
    def progress(**values):
        status.update(values)
        write_json(out / 'progress.pending.json', status)
        (out / 'progress.pending.json').replace(out / 'progress.json')
        print(json.dumps(status, ensure_ascii=False), flush=True)
    environment = {**os.environ, 'CHEST_PIXEL_CACHE': str(ROOT / 'outputs/training_optimization_v1/pixel_cache'),
                   'CHEST_CPU_THREADS': '4', 'CHEST_EVA_CHECKPOINTING': '0', 'PYTHONIOENCODING': 'utf-8'}
    protected = ['src/train.py', 'src/model.py', 'src/data.py', 'src/transforms.py', 'src/engine.py',
                 'src/ema.py', 'src/training_pixel_cache.py', 'src/eva_x_adapter.py',
                 'scripts/train_eva_x.py', 'scripts/infer_eva_x.py', 'scripts/run_eva_x_experiment.py',
                 'third_party/eva_x/eva_x.py', 'third_party/eva_x/provenance.json',
                 'data/official_zip/train.csv', 'data/official_zip/val.csv', 'data/official_zip/test.csv']
    snapshot = {name: sha256_file(ROOT / name) for name in protected}
    snapshot['recipe.json'] = sha256_file(out / 'recipe.json')
    write_json(out / 'protected_sources.json', snapshot)
    for name in protected:
        destination = out / 'source' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, destination)
    def unchanged():
        if any(sha256_file(ROOT / name) != snapshot[name] for name in protected):
            raise RuntimeError('Protected experiment source changed')
        if sha256_file(out / 'recipe.json') != snapshot['recipe.json']:
            raise RuntimeError('Recipe changed during training')
    def run(command, logfile):
        unchanged()
        with (out / logfile).open('a', encoding='utf-8') as log:
            child = subprocess.Popen([sys.executable, '-u', *command], cwd=ROOT, env=environment,
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            progress(child_pid=child.pid)
            if child.wait():
                raise RuntimeError(f'Stage failed; inspect {logfile}')
        unchanged()
    try:
        progress(stage='training', active_progress=str(out / 'student/progress.json'))
        run(['scripts/train_eva_x.py', '--config', str(out / 'recipe.json')], 'training.stdout.log')
        history = json.loads((out / 'student/history.json').read_text(encoding='utf-8'))
        if len(history) != 6 or any(r['optimizer_updates'] != 1158 or r['train_studies'] != 18513
                                  or r['train_images'] != 30344 for r in history):
            raise RuntimeError('Incomplete all-view/full-study training budget')
        spec = dict(kind='student', checkpoint='student/best.pth', native_gray_resize=True,
                    warmup_view_shapes=[1, 2, 3, 4, 5, 6])
        write_json(out / 'deployment.json', spec)
        progress(stage='original_image_validation', active_progress=str(out / 'original_validation/progress.json'))
        run(['scripts/infer_eva_x.py', '--spec', str(out / 'deployment.json'), '--manifest',
             'data/official_zip/val.csv', '--evaluate', '--reference-probabilities',
             str(out / 'student/val_probabilities.csv'), '--benchmark', '60', '--out',
             str(out / 'original_validation')], 'validation.stdout.log')
        report = json.loads((out / 'original_validation/report.json').read_text(encoding='utf-8'))
        if (abs(report['reload_macro_auc_difference']) > 1e-10
                or report['reload_probability_max_abs_difference'] > 1e-5):
            raise RuntimeError('Original-image reloaded predictions differ from training validation')
        score = report['validation']['mean_auc']
        candidate = score > status['local_ensemble_baseline_auc'] and report['latency']['local_sample_budget_pass']
        summary = dict(mean_auc=score, delta_vs_single=score-status['local_single_baseline_auc'],
                       delta_vs_ensemble=score-status['local_ensemble_baseline_auc'],
                       candidate_prepared=False, official_score=None,
                       official_T4_verified=False, online_submission_performed=False,
                       limitation='One recipe/seed, validation-selected; independent-patient retraining not yet performed')
        if candidate:
            progress(stage='unlabeled_test_inference', active_progress=str(out / 'unlabeled_test/progress.json'))
            run(['scripts/infer_eva_x.py', '--spec', str(out / 'deployment.json'), '--manifest',
                 'data/official_zip/test.csv', '--out', str(out / 'unlabeled_test')], 'test.stdout.log')
            delivery = ROOT.parent / 'x胸片的模型学习/下一次提交_EVA_X微调_20261017'
            delivery.mkdir(exist_ok=False)
            shutil.copy2(out / 'unlabeled_test/predictions/all_classes.csv', delivery / 'submission.csv')
            summary.update(candidate_prepared=True, delivery=str(delivery),
                           csv_sha256=sha256_file(delivery / 'submission.csv'))
            write_json(delivery / '文件核验.json', summary)
            (delivery / '先看说明.md').write_text(
                f'# EVA-X直接微调候选\n\n本地验证Macro-AUC：{score:.6f}，这不是官方分数。'
                '\n\n完整10类概率提交；未在线上传。原75.03模型和融合候选均保留。'
                '\n\n已做原图重载及本机延迟抽测，尚未实测官方T4，也未完成独立患者重新训练验证。\n', encoding='utf-8')
        write_json(out / 'result.json', summary)
        (out / '本轮结果.md').write_text(
            f'# EVA-X直接微调结果\n\n本地Macro-AUC：{score:.6f}。'
            f'相对原单模型：{summary["delta_vs_single"]:+.6f}；相对已有融合：{summary["delta_vs_ensemble"]:+.6f}。'
            f'\n\n新候选已准备：{summary["candidate_prepared"]}。没有官方新分数。'
            '\n\n原图重载一致性已核验；独立患者复核尚未实施，不能将验证集选优当作独立泛化证据。\n', encoding='utf-8')
        progress(status='complete', stage='finished', completed_local=time.strftime('%Y-%m-%d %H:%M:%S'), **summary)
    except BaseException as error:
        progress(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
