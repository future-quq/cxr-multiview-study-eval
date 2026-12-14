import json
import zipfile

import numpy as np
import pytest
import torch


@pytest.mark.parametrize('kind', ['rad-dino', 'medsiglip'])
def test_feature_shards_resume_without_reencoding_and_reject_changed_source(tmp_path, monkeypatch, kind):
    from scripts.make_synthetic import make_dataset
    from scripts.prepare_data import main as prepare
    from scripts import medical_teacher as teacher
    from scripts.run_official_teacher import extract_split
    raw = tmp_path / 'raw'
    images = make_dataset(raw, n_train=3, n_val=2, n_test=1)
    archive = tmp_path/'images.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        for path in images.rglob('*.png'):
            z.write(path, path.relative_to(images).as_posix())
    data = tmp_path/'data'
    prepare(['--images',str(archive),'--train-csv',str(raw/'train.csv'),
             '--val-csv',str(raw/'val.csv'),'--test-csv',str(raw/'test.csv'),'--out',str(data)])
    calls = []
    monkeypatch.setattr(teacher, 'get_device', lambda _: torch.device('cpu'))
    def encode(*args):
        assert args[-1] == kind
        calls.append(1)
        return np.arange(8, dtype=np.float32), [1,3,64,64]
    monkeypatch.setattr(teacher, 'encode_one', encode)
    progress = []
    destination = tmp_path/'features'
    output = extract_split(data/'train.csv','train',destination,(None,None,{'mock':True}),2,
                           lambda **values: progress.append(values), model=kind)
    original = output.read_bytes()
    assert len(calls) == 6 and progress[-1]['studies_done'] == 3
    x,k,y,metadata = teacher.read_features(output,'train')
    assert x.shape == (3,8) and y.shape == (3,10) and metadata['images'] == 6
    assert metadata['manifest_sha256'] == teacher.sha256_file(data/'train.csv')
    calls.clear()
    extract_split(data/'train.csv','train',destination,(None,None,{'mock':True}),2,lambda **_:None, model=kind)
    assert calls == [] and output.read_bytes() == original
    block = destination/'block_00000.npz'
    block.write_bytes(block.read_bytes()+b'corruption')
    with pytest.raises(ValueError, match='指纹'):
        extract_split(data/'train.csv','train',destination,(None,None,{'mock':True}),2,lambda **_:None, model=kind)
    with zipfile.ZipFile(archive,'a') as z:
        z.writestr('changed.txt','changed')
    with pytest.raises(ValueError, match='Resume rejected'):
        extract_split(data/'train.csv','train',destination,(None,None,{'mock':True}),2,lambda **_:None, model=kind)
