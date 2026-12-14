"""Run a fixed-budget supervised/KD screen sequentially on one local GPU."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import ctypes

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.io_utils import write_json


def configurations(out, data, cache, num_workers=0, batch_size=4):
    if batch_size not in (4,8):
        raise ValueError('Screen supports batch4/accum4 or batch8/accum2 only')
    common = dict(arch='efficientnet_b0', pooling='mean', img_size=320, resize_mode='letterbox',
                  batch_size=batch_size, accum_steps=16//batch_size, max_views=2, epochs=2, warmup_epochs=.5,
                  loss='bce', pretrained=False, seed=42, num_workers=num_workers, device='cuda',
                  deterministic_training=True, early_stop=0, train_csv=str(data/'train.csv'),
                  val_csv=str(data/'val.csv'), distill_temperature=2.0)
    return {
        'control': dict(common, out=str(out/'control'), distill_alpha=0., distill_cache=''),
        'kd': dict(common, out=str(out/'kd'), distill_alpha=.3, distill_cache=str(cache)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--data', default='data/official_zip')
    parser.add_argument('--cache', default='outputs/official_teacher_v1/head/train_logits.csv')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--batch-size',type=int,choices=[4,8],default=4)
    args = parser.parse_args(argv)
    if args.num_workers < 0:
        parser.error('num-workers must be nonnegative')
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    lock = out/'running.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    status = dict(status='running', pid=os.getpid(), started_local=time.strftime('%Y-%m-%d %H:%M:%S'),
                  console_window=int(ctypes.windll.kernel32.GetConsoleWindow()) if os.name=='nt' else None,
                  scope='2 epochs each, official train/val; single-seed screening, not convergence or final KD benefit')
    def progress(**values):
        status.update(values)
        temp = out/'progress.pending.json'
        write_json(temp, status); temp.replace(out/'progress.json')
        print(json.dumps(status, ensure_ascii=False), flush=True)
    try:
        for name, config in configurations(out, Path(args.data).resolve(), Path(args.cache).resolve(),
                                           args.num_workers,args.batch_size).items():
            config_path = out/f'{name}_recipe.json'
            if config_path.exists():
                if json.loads(config_path.read_text(encoding='utf-8')) != config:
                    raise ValueError('Refusing changed recipe in an existing experiment')
            else:
                write_json(config_path, config)
            executable = Path(sys.executable)
            if os.name == 'nt':
                executable = executable.with_name('pythonw.exe')
                if not executable.is_file():
                    raise FileNotFoundError('The virtualenv pythonw.exe is required for console-free Windows jobs')
            command = [str(executable), '-u', '-m', 'src.train', '--config', str(config_path)]
            checkpoint = Path(config['out'])/'last.pth'
            if checkpoint.exists():
                command += ['--resume',str(checkpoint)]
            elif (Path(config['out'])/'best.pth').exists():
                raise ValueError('Partial epoch save without last.pth; preserve and inspect before restarting')
            progress(stage=name, active_run=config['out'], epochs_per_run=config['epochs'])
            with (out/f'{name}_stdout.log').open('a', encoding='utf-8') as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                         creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0,
                                         env={**os.environ,'PYTHONIOENCODING':'utf-8'})
                progress(child_pid=child.pid)
                result = child.wait()
            if result:
                raise RuntimeError(f'{name} exited with code {result}; inspect {name}_stdout.log')
        first = json.loads((out/'control/config.json').read_text(encoding='utf-8'))
        second = json.loads((out/'kd/config.json').read_text(encoding='utf-8'))
        if first.get('initial_state_sha256') != second.get('initial_state_sha256'):
            raise ValueError('Student initial states differ; comparison is not fair')
        histories = [json.loads((out/name/'history.json').read_text(encoding='utf-8')) for name in ('control','kd')]
        if any(len(h) != 2 for h in histories):
            raise ValueError('Both arms must complete the same two-epoch budget')
        if ([r['train_images'] for r in histories[0]] != [r['train_images'] for r in histories[1]]
                or [r['optimizer_updates'] for r in histories[0]] != [r['optimizer_updates'] for r in histories[1]]):
            raise ValueError('Image or optimizer-update budgets differ; inspect AMP skipped steps')
        progress(stage='comparing')
        from scripts.compare_runs import main as compare
        report = compare(['--reference',str(out/'control'),'--candidate',str(out/'kd'),
                          '--val-csv',str(Path(args.data)/'val.csv'),'--out',str(out/'comparison')])
        progress(status='complete', stage='finished', control_auc=report['reference']['metrics']['mean_auc'],
                 kd_auc=report['candidate']['metrics']['mean_auc'], delta_auc=report['delta_macro_auc'],
                 finished_local=time.strftime('%Y-%m-%d %H:%M:%S'))
    except BaseException as error:
        progress(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
