"""Verify lossless inference with startup warmup limited to real study sizes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.io_utils import write_json


def main():
    parent=ROOT/'outputs/inference_optimization_v1'
    if json.loads((parent/'progress.json').read_text(encoding='utf-8'))['status']!='complete':
        raise RuntimeError('Finish the first experiment before starting another GPU job')
    out=parent/'targeted'
    if out.exists():raise FileExistsError('Preserve earlier output')
    out.mkdir()
    spec=dict(kind='student',checkpoint='../../../student_kd_screen_v2/kd/best.pth',
              native_gray_resize=True,warmup_view_shapes=[1,2,3,4,5])
    write_json(out/'specs/fast.json',spec)
    env={**os.environ,'PYTHONIOENCODING':'utf-8','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
    finished=[]
    try:
        for split in ('val','test'):
            argv=[sys.executable,'-u',str(ROOT/'scripts/infer_studies.py'),'--spec',str(out/'specs/fast.json'),
                  '--manifest',str(ROOT/'data/official_zip'/f'{split}.csv'),'--out',str(out/split),'--device','cuda']
            if split=='val':argv+=['--evaluate','--reference-probabilities',str(ROOT/'outputs/student_kd_screen_v2/kd/val_probabilities.csv'),
                                  '--benchmark','60','--warmup','0']
            with (out/f'{split}.log').open('w',encoding='utf-8') as log:
                child=subprocess.Popen(argv,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                                       env=env,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                write_json(out/'progress.json',dict(status='running',stage=split,pid=child.pid))
                code=child.wait()
            if code:raise RuntimeError(f'{split} failed with exit code {code}')
            finished.append(split)
        write_json(out/'progress.json',dict(status='complete',finished=finished,completed_at=time.strftime('%Y-%m-%d %H:%M:%S')))
    except BaseException as error:
        write_json(out/'progress.json',dict(status='failed',error=str(error)))
        raise


if __name__=='__main__':main()
