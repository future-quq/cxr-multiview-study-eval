"""Cache protocol, independently generated feature fixtures, train-only head."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scripts.medical_teacher import main,read_features
from src.distillation import TeacherTargets,sha256_file
from src.labels import CLASS_NAMES,CLASS_IDS


def feature_fixture(root,split):
    rng=np.random.default_rng(40 if split=='train' else 41)
    x=rng.normal(size=(20,8)).astype(np.float32)
    y=np.stack([x[:,i%8]>0 for i in range(10)],axis=1).astype(np.float32)
    ids=np.asarray([[f'{100 if split=="train" else 200+i:06d}',f'{i:08d}'] for i in range(20)])
    # Make distinct patient IDs independent from the encoded signal.
    ids[:,0]=[f'{1000+i if split=="train" else 2000+i:06d}' for i in range(20)]
    manifest=root/(split+'.csv')
    table=pd.DataFrame(ids,columns=['Subject_id','Study_id']); table['image']='fixture.png'; table[CLASS_NAMES]=y
    table.to_csv(manifest,index=False)
    path=root/(split+'.npz')
    np.savez_compressed(path,features=x,keys=ids,labels=y)
    metadata={'format_version':1,'split':split,'manifest_sha256':sha256_file(manifest),
              'features_sha256':sha256_file(path),'classes':CLASS_NAMES,'class_ids':CLASS_IDS,
              'encoder':{'source':'fixture_not_a_medical_model','weights_sha256':'1'*64,
                         'revision':'fixture','preprocess':{'img_size':518}},
              'view_policy':'all_manifest_images','augmentation':'deterministic_eval',
              'pooling':'mean_view_features','image_paths_and_bytes_sha256':'2'*64}
    path.with_suffix('.json').write_text(json.dumps(metadata))
    return path,manifest,table


def test_frozen_features_head_to_student_cache(tmp_path):
    train,manifest,frame=feature_fixture(tmp_path,'train')
    val,_,_=feature_fixture(tmp_path,'val')
    output=tmp_path/'head'
    report=main(['fit','--train-features',str(train),'--val-features',str(val),
                 '--epochs','3','--out',str(output)])
    assert report['encoder_frozen'] and report['patient_overlap']==0
    cache=TeacherTargets.load(output/'train_logits.csv',manifest,frame,{'img_size':64})
    assert cache.batch([('001000','00000000')],'cpu').shape==(1,10)
    assert cache.fingerprint()['teacher_preprocess']!={'img_size':64}


@pytest.mark.parametrize('field,value',[('class_ids',list(range(10))),('augmentation','random'),
                                      ('view_policy','sample_two'),('pooling','max')])
def test_feature_protocol_rejected(tmp_path,field,value):
    path,_,_=feature_fixture(tmp_path,'train')
    meta=json.loads(path.with_suffix('.json').read_text()); meta[field]=value
    path.with_suffix('.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        read_features(path,'train')


def test_held_out_features_cannot_be_train(tmp_path):
    path,_,_=feature_fixture(tmp_path,'val')
    with pytest.raises(ValueError):
        read_features(path,'train')


def test_encoder_identity_difference_rejected(tmp_path):
    train,_,_=feature_fixture(tmp_path,'train'); val,_,_=feature_fixture(tmp_path,'val')
    meta=json.loads(val.with_suffix('.json').read_text()); meta['encoder']['weights_sha256']='3'*64
    val.with_suffix('.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        main(['fit','--train-features',str(train),'--val-features',str(val),'--out',str(tmp_path/'bad')])
