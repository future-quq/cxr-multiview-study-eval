"""Offline model reload -> original images -> study probabilities/CSV/latency."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from src.data import load_manifest,resolve_image_root,study_table
from src.deployment import StudyPredictor,export_predictions
from src.io_utils import configure_runtime,get_device,env_info,write_json
from src.labels import ID_COLUMNS,CLASS_NAMES
from src.metrics import calculate_metrics
from src.predict import make_submission


def statistics(values):
    return dict(mean_ms=float(np.mean(values)),median_ms=float(np.median(values)),
                p95_ms=float(np.percentile(values,95)),max_ms=float(np.max(values)))


def benchmark(predictor,entries,directory,n=60,warmup=5):
    if n<1 or warmup<0:
        raise ValueError('n must be positive and warmup nonnegative')
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    indices=np.random.default_rng(42).permutation(len(entries))[:n].tolist()
    largest=max(range(len(entries)),key=lambda i:len(entries[i][1]))
    if largest not in indices:indices.append(largest)
    selected=[entries[i] for i in indices]
    def sync():
        if predictor.device.type=='cuda':torch.cuda.synchronize()
    def run(key,paths):
        probability=predictor.predict([(key,paths)])
        # Include actual buffered disk write, not just an in-memory DataFrame.
        make_submission([key],probability,'all').to_csv(directory/'last_timed_result.csv',
                                                       index=False,encoding='utf-8',float_format='%.9g')
    for i in range(warmup):
        key,paths=selected[i%len(selected)];run(key,paths)
    records=[]
    for key,paths in selected:
        pair={}
        for name,subset in [('single',paths[:1]),('study',paths)]:
            sync();began=time.perf_counter();run(key,subset);sync()
            pair[name]=(time.perf_counter()-began)*1000
        records.append(dict(Subject_id=key[0],Study_id=key[1],views=len(paths),
                            single_ms=pair['single'],study_ms=pair['study'],
                            study_ms_per_image=pair['study']/len(paths)))
    single=[r['single_ms'] for r in records];whole=[r['study_ms'] for r in records]
    per_image=[r['study_ms_per_image'] for r in records]
    result=dict(environment=env_info(),device=str(predictor.device),kind=predictor.kind,
                studies=len(records),warmup=warmup,sampling='seed42 random studies plus maximum-view study',
                single_image=statistics(single),whole_study=statistics(whole),study_ms_per_image=statistics(per_image),
                weight_files_mb=predictor.weight_bytes/1e6,
                local_sample_budget_pass=bool(max(single)<=100 and max(per_image)<=100),
                official_T4_verified=False,
                scope='ZIP read/decompress + JPEG/PNG decode + preprocessing + H2D + encoder/head/study pooling + D2H + four-column CSV buffered disk write; excludes startup/model loading/indexing; warm OS cache, no fsync',
                limitations='Single 4060 sample run, not a T4 certification or cold-storage/worst-case bound',records=records)
    write_json(directory/'latency.json',result)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--spec',required=True)
    p.add_argument('--manifest',required=True)
    p.add_argument('--img-root',default=None)
    p.add_argument('--evaluate',action='store_true')
    p.add_argument('--reference-probabilities',default='')
    p.add_argument('--out',required=True)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--benchmark',type=int,default=0)
    p.add_argument('--warmup',type=int,default=5)
    args=p.parse_args(argv)
    if args.batch_size<1 or args.benchmark<0 or args.warmup<0:p.error('Invalid batch/benchmark/warmup')
    out=Path(args.out)
    if out.exists():raise FileExistsError('Use a new inference output directory')
    out.mkdir(parents=True)
    configure_runtime();device=get_device(args.device)
    frame=load_manifest(args.manifest,labeled=args.evaluate)
    entries=[(key,group.image.tolist()) for key,group in frame.groupby(ID_COLUMNS,sort=False)]
    started=time.perf_counter()
    predictor=StudyPredictor(args.spec,resolve_image_root(args.manifest,args.img_root),device)
    load_seconds=time.perf_counter()-started
    began=time.perf_counter();predictions=[]
    def progress(**values):
        write_json(out/'progress.pending.json',values)
        (out/'progress.pending.json').replace(out/'progress.json')
    try:
        for start in range(0,len(entries),args.batch_size):
            part=entries[start:start+args.batch_size]
            predictions.append(predictor.predict(part))
            if start==0 or (start//args.batch_size+1)%25==0 or start+len(part)==len(entries):
                record=dict(status='running',stage='inference',studies_done=start+len(part),studies_total=len(entries),
                            elapsed_seconds=time.perf_counter()-began)
                progress(**record);print(json.dumps(record),flush=True)
        probabilities=np.concatenate(predictions)
        keys=[key for key,paths in entries]
        exported=export_predictions(out/'predictions',keys,probabilities)
        report=dict(kind=predictor.kind,environment=env_info(),studies=len(keys),images=len(frame),
                    weight_files_mb=predictor.weight_bytes/1e6,model_load_seconds=load_seconds,
                    full_inference_and_export_seconds=time.perf_counter()-began,
                    exports=exported,classes=CLASS_NAMES,preprocess=predictor.preprocess,
                    runtime_options=predictor.runtime_options,
                    label_usage='metrics only after inference; never passed to predictor' if args.evaluate else 'unlabeled inference')
        if args.evaluate:
            truth=study_table(frame).set_index(ID_COLUMNS).loc[keys,CLASS_NAMES].to_numpy(np.float32)
            report['validation']=calculate_metrics(truth,probabilities)
        if args.reference_probabilities:
            from src.comparison import align_probabilities
            table=pd.DataFrame(keys,columns=ID_COLUMNS)
            reference=align_probabilities(args.reference_probabilities,table)
            report['reload_probability_max_abs_difference']=float(np.max(np.abs(reference-probabilities)))
            if args.evaluate:
                before=calculate_metrics(truth,reference)
                report['reload_macro_auc_difference']=report['validation']['mean_auc']-before['mean_auc']
        if args.benchmark:
            progress(status='running',stage='benchmark',studies_done=len(entries),studies_total=len(entries))
            report['latency']=benchmark(predictor,entries,out/'benchmark',args.benchmark,args.warmup)
        write_json(out/'report.json',report)
        progress(status='complete',stage='finished',studies_done=len(entries),studies_total=len(entries))
        print(json.dumps({'kind':report['kind'],'report':str(out/'report.json'),
                          'auc':report.get('validation',{}).get('mean_auc')},ensure_ascii=False),flush=True)
        return report
    except BaseException as error:
        progress(status='failed',error=f'{type(error).__name__}: {error}')
        raise
    finally:
        predictor.close()


if __name__=='__main__':
    main()
