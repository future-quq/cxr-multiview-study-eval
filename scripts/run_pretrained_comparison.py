"""Fixed six-epoch ImageNet B0 supervised/KD comparison with strict updates."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.io_utils import write_json
from scripts.run_student_comparison import configurations as original_configurations


def configurations(out,data,cache,initial_state):
    recipes=original_configurations(out,data,cache)
    for config in recipes.values():
        config.update(pretrained=True,epochs=6,warmup_epochs=1.0,amp_dtype='bfloat16',strict_updates=True,
                      lr=8e-5,head_lr_mult=5.0,expected_initial_state=initial_state)
    return recipes


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validated_history(directory):
    path=Path(directory)/'history.json'
    history=json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    if len(history)>6 or any(r['optimizer_updates']!=1158 or r['train_studies']!=18513 or r['train_images']!=30344 for r in history):
        raise ValueError('Strict official image/study/update budget failed')
    return history


def pending_jobs(out,recipes):
    completed={name:len(validated_history(Path(out)/name)) for name in recipes}
    return [(epoch,name,recipe) for epoch in range(1,7) for name,recipe in recipes.items() if completed[name]<epoch]


def main(argv=None):
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--out',default='outputs/pretrained_kd_v1')
    args=parser.parse_args(argv)
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    lock=out/'running.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    status=dict(status='running',pid=os.getpid(),epochs_per_arm=6,started_local=time.strftime('%Y-%m-%d %H:%M:%S'),
                console_window=int(ctypes.windll.kernel32.GetConsoleWindow()) if os.name=='nt' else None)
    def progress(**values):
        status.update(values);pending=out/'progress.pending.json'
        write_json(pending,status);pending.replace(out/'progress.json')
        print(json.dumps(status,ensure_ascii=False),flush=True)
    try:
        source=json.loads((out/'pretrained_source.json').read_text(encoding='utf-8'))
        initial=json.loads((out/'initialization.json').read_text(encoding='utf-8'))['initial_state_sha256']
        sources={name:digest(ROOT/name) for name in ('src/train.py','src/model.py','src/data.py','src/transforms.py',
                    'src/engine.py','src/distillation.py','src/ema.py','scripts/run_pretrained_comparison.py')}
        snapshot=out/'training_sources.json'
        if snapshot.exists() and json.loads(snapshot.read_text(encoding='utf-8'))!=sources:
            raise ValueError('Training source changed since launch; preserve and review before resuming')
        write_json(snapshot,sources)
        for name in sources:
            target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():target.write_bytes((ROOT/name).read_bytes())
        environment={**os.environ,'PYTHONIOENCODING':'utf-8','TORCH_HOME':str(out/'pretrained_sources')}
        executable=Path(sys.executable)
        if os.name=='nt':executable=executable.with_name('pythonw.exe')
        if not executable.is_file():raise FileNotFoundError(executable)
        recipes=configurations(out,ROOT/'data/official_zip',ROOT/'outputs/official_teacher_v1/head/train_logits.csv',initial)
        for name,recipe in recipes.items():
            path=out/f'{name}_recipe.json'
            if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=recipe:raise ValueError('Refusing a changed recipe')
            write_json(path,recipe)
        for epoch,name,recipe in pending_jobs(out,recipes):
            if digest(source['path'])!=source['sha256']:raise ValueError('Pretrained weight digest changed')
            if {p:digest(ROOT/p) for p in sources}!=sources:raise ValueError('Source changed between training arms')
            path=out/f'{name}_recipe.json'
            command=[str(executable),'-u','-m','src.train','--config',str(path),'--stop-after-epoch',str(epoch)]
            checkpoint=out/name/'last.pth'
            if checkpoint.exists():command+=['--resume',str(checkpoint)]
            elif (out/name/'best.pth').exists():raise ValueError('Partial save without last.pth requires inspection')
            progress(stage=name,round=epoch,active_run=str(out/name))
            with (out/f'{name}_stdout.log').open('a',encoding='utf-8') as log:
                child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                                       env=environment,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                progress(child_pid=child.pid)
                code=child.wait()
            if code:raise RuntimeError(f'{name} exited {code}; inspect {name}_stdout.log')
            config=json.loads((out/name/'config.json').read_text(encoding='utf-8'))
            if config['initial_state_sha256']!=initial:raise ValueError('Initial state mismatch')
            if len(validated_history(out/name))!=epoch:raise ValueError('Epoch boundary did not match the planned round')
        from scripts.compare_runs import main as compare
        progress(stage='comparison')
        report=compare(['--reference',str(out/'control'),'--candidate',str(out/'kd'),
                        '--val-csv',str(ROOT/'data/official_zip/val.csv'),'--out',str(out/'comparison')])
        progress(status='complete',stage='finished',control_auc=report['reference']['metrics']['mean_auc'],
                 kd_auc=report['candidate']['metrics']['mean_auc'],delta_auc=report['delta_macro_auc'],
                 limitation='single seed; validation-selected models; does not establish final KD benefit',
                 completed_local=time.strftime('%Y-%m-%d %H:%M:%S'))
    except BaseException as error:
        progress(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
        raise
    finally:lock.unlink(missing_ok=True)


if __name__=='__main__':main()
