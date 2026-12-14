"""Lossless student preprocessing audit, full validation, paired timing and test export."""
import collections
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from src.data import load_manifest,resolve_image_root
from src.deployment import StudyPredictor
from src.image_store import ImageStore
from src.io_utils import configure_runtime,write_json
from src.labels import ID_COLUMNS
from src.transforms import build_transforms
from scripts.infer_studies import benchmark


def main():
    out=ROOT/'outputs/inference_optimization_v1'
    if (out/'progress.json').exists():raise FileExistsError('Preserve previous run evidence')
    out.mkdir(exist_ok=True)
    env={**os.environ,'PYTHONIOENCODING':'utf-8','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
    configure_runtime()
    def progress(stage,**kwargs):write_json(out/'progress.json',dict(status='running',stage=stage,**kwargs))
    def infer(split):
        job=f'fast_{split}'
        argv=[sys.executable,'-u',str(ROOT/'scripts/infer_studies.py'),'--spec',str(out/'specs/fast.json'),
              '--manifest',str(ROOT/'data/official_zip'/f'{split}.csv'),'--out',str(out/job),'--device','cuda']
        if split=='val':argv+=['--evaluate','--reference-probabilities',str(ROOT/'outputs/student_kd_screen_v2/kd/val_probabilities.csv')]
        with (out/f'{job}.log').open('w',encoding='utf-8') as log:
            child=subprocess.Popen(argv,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                                   env=env,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            progress(job,pid=child.pid)
            code=child.wait()
        if code:raise RuntimeError(f'{job} failed with exit code {code}')
    try:
        specs={name:dict(kind='student',checkpoint='../../student_kd_screen_v2/kd/best.pth',
                         native_gray_resize=name=='fast',warmup_view_shapes=True) for name in ('baseline','fast')}
        for name,spec in specs.items():write_json(out/'specs'/f'{name}.json',spec)
        manifest=ROOT/'data/official_zip/val.csv'
        frame=load_manifest(manifest,labeled=False);store=ImageStore(resolve_image_root(manifest,None))
        transform=build_transforms(img_size=320,resize_mode='letterbox',normalization='gray')
        hashes=[hashlib.sha256(),hashlib.sha256()];modes=collections.Counter();mismatches=[]
        progress('all_validation_input_parity',images_done=0,images_total=len(frame))
        for index,path in enumerate(frame.image):
            with store.open(path) as image:
                modes[image.mode]+=1
                baseline=transform(image.convert('RGB'))
                fast=transform(image if image.mode=='L' else image.convert('RGB'))
                if not torch.equal(baseline,fast):mismatches.append(path)
                for digest,value in zip(hashes,(baseline,fast)):
                    digest.update(path.encode());digest.update(value.numpy().tobytes())
            if (index+1)%200==0:progress('all_validation_input_parity',images_done=index+1,images_total=len(frame))
        store.close()
        parity=dict(images=len(frame),modes=dict(modes),mismatches=mismatches,
                    baseline_tensor_stream_sha256=hashes[0].hexdigest(),fast_tensor_stream_sha256=hashes[1].hexdigest())
        write_json(out/'input_parity.json',parity)
        if mismatches or hashes[0].hexdigest()!=hashes[1].hexdigest():raise ValueError('Input parity failed')
        infer('val')
        validation=json.loads((out/'fast_val/report.json').read_text(encoding='utf-8'))
        if validation['reload_macro_auc_difference']!=0 or validation['reload_probability_max_abs_difference']>2e-6:
            raise ValueError('Validation parity failed')
        entries=[(key,g.image.tolist()) for key,g in frame.groupby(ID_COLUMNS,sort=False)]
        predictors={name:StudyPredictor(out/'specs'/f'{name}.json',resolve_image_root(manifest,None),torch.device('cuda')) for name in specs}
        progress('paired_timing')
        timings=[]
        try:
            for index,name in enumerate(('baseline','fast','fast','baseline')):
                progress('paired_timing',round=index,variant=name)
                timings.append(dict(variant=name,report=benchmark(predictors[name],entries,out/f'timing_{index}_{name}',60,5)))
        finally:
            for predictor in predictors.values():predictor.close()
            del predictor,predictors
            torch.cuda.empty_cache()
        write_json(out/'paired_timing.json',dict(order='baseline,fast,fast,baseline',
                   purpose='Two repetitions of identical 61-study sample, both model shapes prewarmed, unchanged weights',runs=timings))
        infer('test')
        progress('audit')
        fingerprints={}
        for name in ('src/deployment.py','src/transforms.py','scripts/infer_studies.py','scripts/run_inference_optimization.py','outputs/student_kd_screen_v2/kd/best.pth'):
            path=ROOT/name;fingerprints[name]=dict(bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        write_json(out/'artifact_fingerprints.json',fingerprints)
        write_json(out/'progress.json',dict(status='complete',completed_at=time.strftime('%Y-%m-%d %H:%M:%S')))
    except BaseException as error:
        write_json(out/'progress.json',dict(status='failed',error=f'{type(error).__name__}: {error}'))
        raise


if __name__=='__main__':main()
