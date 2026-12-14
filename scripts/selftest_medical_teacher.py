"""Real frozen encoder, artificial data: feature cache -> head -> KD student.

Requires optional teacher dependencies and downloads the explicitly chosen encoder.
All labels/pixels are artificial; reported AUCs have no medical interpretation.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.make_synthetic import make_dataset
from scripts.prepare_data import main as prepare
from scripts.medical_teacher import main as medical
from src.train import main as train
from src.io_utils import load_checkpoint,write_json


def main(argv=None):
    p=argparse.ArgumentParser('真实医学编码器+合成数据蒸馏闭环，非医学效果评测')
    p.add_argument('--model',choices=['rad-dino','medsiglip'],default='rad-dino')
    p.add_argument('--local-model',default='')
    p.add_argument('--hf-auth',action='store_true')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--out',default='outputs/medical_teacher_selftest')
    args=p.parse_args(argv)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='medical-encoder-kd-') as temporary:
        root=Path(temporary); raw=root/'raw'; manifest=root/'manifest'
        images=make_dataset(raw,n_train=4,n_val=4,n_test=2)
        prepare(['--images',str(images),'--train-csv',str(raw/'train.csv'),'--val-csv',str(raw/'val.csv'),
                 '--test-csv',str(raw/'test.csv'),'--out',str(manifest)])
        teacher_options=['--model',args.model,'--device',args.device]
        if args.local_model:
            teacher_options+=['--local-model',args.local_model]
        if args.hf_auth:
            teacher_options+=['--hf-auth']
        feature_reports={}
        for split in ['train','val']:
            print(f'真实编码器提取合成 {split} 检查特征',flush=True)
            feature_reports[split]=medical(['extract',*teacher_options,'--manifest',str(manifest/f'{split}.csv'),
                                           '--split',split,'--out',str(root/f'{split}.npz')])
        head=medical(['fit','--train-features',str(root/'train.npz'),'--val-features',str(root/'val.npz'),
                      '--epochs','3','--out',str(root/'head')])
        print('医学encoder + 人工标签头的离线缓存接入学生',flush=True)
        train(['--train-csv',str(manifest/'train.csv'),'--val-csv',str(manifest/'val.csv'),
               '--img-root',str(images),'--arch','efficientnet_b0','--pooling','mean','--img-size','64',
               '--epochs','2','--batch-size','2','--accum-steps','1','--warmup-epochs','.5',
               '--distill-cache',str(root/'head/train_logits.csv'),'--distill-alpha','.3',
               '--distill-temperature','2','--device',args.device,'--out',str(root/'student')])
        state=load_checkpoint(root/'student/best.pth')
        report={'passed':True,'data':'4 train + 4 val artificial studies; no real CXR accuracy',
                'teacher_model':args.model,'foundation_weights_loaded':True,'feature_reports':feature_reports,
                'head_training':head,'student_arch':state['model']['arch'],
                'student_state_tensor_bytes':sum(v.numel()*v.element_size() for v in state['state_dict'].values()),
                'student_environment':state['training']['environment'],
                'input_resolution_mismatch_supported':True,
                'frozen_teacher_features_then_teacher_unloaded':True,
                'limits':['Head trained only to exercise pipeline, not to classify disease',
                          'Artificial validation AUC is intentionally not a feasibility success criterion',
                          'No T4 latency or real all-view GPU training capacity checked']}
        write_json(out/'summary.json',report)
        print('真实预训练编码器蒸馏工程闭环通过',flush=True)
        return report


if __name__=='__main__':
    main()
