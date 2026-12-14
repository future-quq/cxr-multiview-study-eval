"""Sequential, offline raw-image acceptance of the existing frozen models."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.io_utils import write_json


def main():
    out = ROOT/'outputs/inference_acceptance_v1'
    if out.exists():
        raise FileExistsError('Preserve prior acceptance evidence; choose a new output root')
    out.mkdir(parents=True)
    specs = {
        'teacher':dict(kind='teacher',encoder_directory='../../local_20261015/rad_dino_fixed',
                       head_checkpoint='../../official_teacher_v1/head/teacher_head.pth'),
        'control':dict(kind='student',checkpoint='../../student_kd_screen_v2/control/best.pth'),
        'kd':dict(kind='student',checkpoint='../../student_kd_screen_v2/kd/best.pth')}
    for name, spec in specs.items():write_json(out/'specs'/f'{name}.json',spec)
    jobs = [('val',name) for name in specs] + [('test',name) for name in ('teacher','kd')]
    finished=[]
    environment={**os.environ,'PYTHONIOENCODING':'utf-8','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
    try:
        for split,name in jobs:
            job=f'{split}_{name}'
            argv=[sys.executable,'-u',str(ROOT/'scripts/infer_studies.py'),
                  '--spec',str(out/'specs'/f'{name}.json'),
                  '--manifest',str(ROOT/'data/official_zip'/f'{split}.csv'),
                  '--out',str(out/job),'--device','cuda']
            if split=='val':
                reference=(ROOT/'outputs/official_teacher_v1/head/val_probabilities.csv' if name=='teacher'
                           else ROOT/'outputs/student_kd_screen_v2'/name/'val_probabilities.csv')
                argv+=['--evaluate','--reference-probabilities',str(reference),'--benchmark','60']
            with (out/f'{job}.log').open('w',encoding='utf-8') as log:
                child=subprocess.Popen(argv,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL,env=environment,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                write_json(out/'progress.json',dict(status='running',job=job,pid=child.pid,finished=finished))
                code=child.wait()
            if code:raise RuntimeError(f'{job} failed with exit code {code}; inspect its log')
            finished.append(job)
        write_json(out/'progress.json',dict(status='complete',finished=finished,completed_at=time.strftime('%Y-%m-%d %H:%M:%S')))
    except BaseException as error:
        write_json(out/'progress.json',dict(status='failed',finished=finished,error=str(error)))
        raise


if __name__=='__main__':main()
