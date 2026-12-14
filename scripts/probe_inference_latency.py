"""Profile the observed student latency spike; retain the first sample benchmark."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import src.deployment as deployment
from scripts.infer_studies import benchmark
from src.data import load_manifest,resolve_image_root
from src.io_utils import configure_runtime,write_json
from src.labels import ID_COLUMNS
from src.predict import make_submission


def main():
    root=Path(__file__).resolve().parents[1]
    out=root/'outputs/inference_acceptance_v1'
    state=json.loads((out/'progress.json').read_text(encoding='utf-8'))
    if state['status']!='complete':raise RuntimeError('Wait for the GPU acceptance jobs to finish')
    target=out/'latency_probe'
    if target.exists():raise FileExistsError('Preserve prior probe evidence')
    target.mkdir()
    configure_runtime();device=torch.device('cuda')
    manifest=root/'data/official_zip/val.csv'
    frame=load_manifest(manifest,labeled=False)
    entries=[(key,g.image.tolist()) for key,g in frame.groupby(ID_COLUMNS,sort=False)]
    by_key=dict(entries)
    old=json.loads((out/'val_control/benchmark/latency.json').read_text(encoding='utf-8'))
    spike=max(old['records'],key=lambda r:r['study_ms_per_image'])
    key=tuple(spike[c] for c in ID_COLUMNS);paths=by_key[key]
    predictor=deployment.StudyPredictor(out/'specs/control.json',resolve_image_root(manifest,None),device)
    original_open=predictor.store.open;original_transform=predictor.transform
    original_forward=deployment.forward_studies
    stages={}
    @contextmanager
    def profiled_open(path):
        began=time.perf_counter()
        with original_open(path) as image:
            stages['zip_read_and_open_ms']+=(time.perf_counter()-began)*1000
            original_convert=image.convert
            def convert(*args,**kwargs):
                began=time.perf_counter();result=original_convert(*args,**kwargs)
                stages['decode_and_rgb_ms']+=(time.perf_counter()-began)*1000
                return result
            image.convert=convert
            yield image
    def transform(image):
        began=time.perf_counter();result=original_transform(image)
        stages['resize_normalize_ms']+=(time.perf_counter()-began)*1000
        return result
    def forward(*args,**kwargs):
        torch.cuda.synchronize();began=time.perf_counter()
        result=original_forward(*args,**kwargs);torch.cuda.synchronize()
        stages['gpu_forward_and_pool_ms']+=(time.perf_counter()-began)*1000
        return result
    predictor.store.open=profiled_open;predictor.transform=transform
    deployment.forward_studies=forward
    records=[]
    try:
        # Reproduce the original warmup's 1- and 2-view shapes before the first
        # 3-view batch. Keep the first measurement; do not discard the spike.
        for count in (1,2):
            for _ in range(2):
                stages.update({k:0.0 for k in ('zip_read_and_open_ms','decode_and_rgb_ms','resize_normalize_ms','gpu_forward_and_pool_ms')})
                predictor.predict([(key,paths[:count])])
        for repeat in range(5):
            stages.update({k:0.0 for k in stages})
            torch.cuda.synchronize();began=time.perf_counter()
            probability=predictor.predict([(key,paths)])
            make_submission([key],probability,'all').to_csv(target/'probe_result.csv',index=False,float_format='%.9g')
            torch.cuda.synchronize()
            records.append(dict(repeat=repeat,views=len(paths),total_ms=(time.perf_counter()-began)*1000,**stages))
    finally:
        predictor.store.open=original_open;predictor.transform=original_transform
        deployment.forward_studies=original_forward;predictor.close()
    write_json(target/'stages.json',dict(original_spike=spike,measurements=records,
               interpretation='Instrumentation adds synchronization; first 3-view batch follows warmup of only 1/2-view shapes. Repeats preserve identical images/model.'))
    del predictor;torch.cuda.empty_cache()
    # Additional steady-state comparison: warm every selected study once,
    # covering every measured view-count shape. Original reports stay intact.
    for name in ('control','kd'):
        predictor=deployment.StudyPredictor(out/'specs'/f'{name}.json',resolve_image_root(manifest,None),device)
        try:benchmark(predictor,entries,target/f'{name}_all_sample_warmup',n=60,warmup=61)
        finally:predictor.close()
        del predictor;torch.cuda.empty_cache()
    print(json.dumps(dict(status='complete',output=str(target)),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
