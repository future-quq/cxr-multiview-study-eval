"""Synthetic closed-loop KD, fair control, portable student and resume rejection.

No official CXR data or externally pretrained medical accuracy is measured here.
"""
import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from scripts.make_synthetic import make_dataset
from scripts.prepare_data import main as prepare
from scripts.export_teacher_targets import main as export
from src.distillation import sha256_file
from src.io_utils import load_checkpoint,write_json
from src.predict import main as predict
from src.train import main as train


def close_logs():
    logger=logging.getLogger('chestxray')
    for handler in logger.handlers[:]:
        handler.close(); logger.removeHandler(handler)


def main(argv=None):
    p=argparse.ArgumentParser('离线蒸馏完整工程自检')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--out',default='outputs/distill_selftest')
    args=p.parse_args(argv); out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='chest-kd-selftest-') as temporary:
        root=Path(temporary); raw=root/'raw'; manifests=root/'manifest'
        image_root=make_dataset(raw,n_train=20,n_val=20,n_test=12)
        prepare(['--images',str(image_root),'--train-csv',str(raw/'train.csv'),
                 '--val-csv',str(raw/'val.csv'),'--test-csv',str(raw/'test.csv'),
                 '--out',str(manifests)])
        shared=['--train-csv',str(manifests/'train.csv'),'--val-csv',str(manifests/'val.csv'),
                '--img-root',str(image_root),'--img-size','64','--epochs','2','--batch-size','4',
                '--accum-steps','2','--warmup-epochs','.5','--device',args.device,
                '--seed','42','--pooling','mean','--dropout','0','--deterministic-training']
        teacher=root/'teacher'; control=root/'control'; student=root/'student'; cache=root/'teacher_logits.csv'
        print('[1/5] 合成数据教师短训练',flush=True)
        train(shared+['--arch','resnet18','--out',str(teacher)])
        print('[2/5] 全训练检查教师raw logits导出',flush=True)
        metadata=export(['--train-csv',str(manifests/'train.csv'),'--img-root',str(image_root),
                         '--ckpt',str(teacher/'best.pth'),'--device',args.device,'--out',str(cache)])
        student_options=shared+['--arch','efficientnet_b0']
        print('[3/5] 同预算监督对照与KD学生短训练',flush=True)
        train(student_options+['--out',str(control)])
        kd_options=student_options+['--distill-cache',str(cache),'--distill-alpha','.3',
                                    '--distill-temperature','2','--out',str(student)]
        train(kd_options)
        student_ckpt=load_checkpoint(student/'best.pth')
        weights_bytes=sum(v.numel()*v.element_size() for v in student_ckpt['state_dict'].values())
        assert weights_bytes<500_000_000
        assert not any('teacher' in key for key in student_ckpt['state_dict'])
        print('[4/5] 仅学生重载、10类CSV及无操作续训',flush=True)
        predict(['--test-csv',str(manifests/'test.csv'),'--img-root',str(image_root),
                 '--ckpt',str(student/'best.pth'),'--submission-mode','all','--device',args.device,
                 '--out',str(out/'submission.csv')])
        submission=pd.read_csv(out/'submission.csv',dtype=str)
        assert len(submission)==120 and submission.Study_id.str.startswith('0').all()
        before=sha256_file(student/'best.pth')
        train(kd_options+['--resume',str(student/'last.pth')])
        assert sha256_file(student/'best.pth')==before
        print('[5/5] 温度/缓存变更拒绝；原config保留',flush=True)
        original_config=(student/'config.json').read_bytes()
        rejects=[]
        changed=kd_options.copy(); changed[changed.index('--distill-temperature')+1]='3'
        try:
            train(changed+['--resume',str(student/'last.pth')])
        except ValueError as error:
            assert 'distill_temperature' in str(error); rejects.append('temperature_changed')
        else:
            raise AssertionError('温度改变却允许续训')
        close_logs()
        assert (student/'config.json').read_bytes()==original_config
        table=pd.read_csv(cache,dtype={'Subject_id':str,'Study_id':str})
        column=table.columns[2]; table[column]=pd.to_numeric(table[column])+.01
        table.to_csv(cache,index=False)
        meta=json.loads(cache.with_suffix('.json').read_text()); meta['targets_sha256']=sha256_file(cache)
        write_json(cache.with_suffix('.json'),meta)
        try:
            train(kd_options+['--resume',str(student/'last.pth')])
        except ValueError as error:
            assert 'distillation_fingerprint' in str(error); rejects.append('cache_changed')
        else:
            raise AssertionError('缓存改变却允许续训')
        close_logs()
        assert (student/'config.json').read_bytes()==original_config
        baseline=json.loads((control/'history.json').read_text())
        distill=json.loads((student/'history.json').read_text())
        assert [x['train_images'] for x in baseline]==[x['train_images'] for x in distill]
        assert [x['optimizer_updates'] for x in baseline]==[x['optimizer_updates'] for x in distill]
        result={'passed':True,'environment':student_ckpt['training']['environment'],
                'data':'synthetic engineering data; no clinical or official competition score',
                'teacher_arch':'resnet18','student_arch':'efficientnet_b0',
                'student_state_tensor_bytes':weights_bytes,'student_checkpoint_file_bytes':(student/'best.pth').stat().st_size,
                'teacher_in_student_weights':False,'submission_rows':len(submission),
                'leading_zero_ids_preserved':True,'temperature':2,'alpha':.3,
                'control_and_kd_policy':'all views / deterministic preprocessing',
                'optimizer_updates_per_epoch':[x['optimizer_updates'] for x in distill],
                'images_per_epoch':[x['train_images'] for x in distill],
                'resume_rejected':rejects,'rejected_resume_preserved_config':True,
                'manifest_and_cache_fingerprints':True,
                'limits':['No foundation teacher here; see separate RAD-DINO pretrained smoke',
                          'Two synthetic epochs do not establish medical improvement',
                          'Unchanged completed-run resume checked; exact interrupted KD resume not tested',
                          'All-view GPU capacity and T4 100ms compliance remain unmeasured']}
        write_json(out/'summary.json',result)
        print('离线蒸馏工程闭环通过',flush=True)
        return result


if __name__=='__main__':
    main()
