import copy
import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from src.data import StudyDataset, collate_studies
from src.deployment import StudyPredictor, export_predictions, load_teacher_head
from src.engine import infer_loader
from src.io_utils import checkpoint_payload, configure_runtime
from src.labels import CLASS_NAMES, ID_COLUMNS
from src.model import build_model
from src.transforms import build_transforms


def test_teacher_head_checks_encoder_and_standardization(tmp_path):
    identity = dict(source='synthetic', revision='1', weights_sha256='a'*64,
                    feature='CLS', preprocess={'size':64})
    state = dict(format='medical_linear_head_v1', classes=CLASS_NAMES, encoder=identity,
                 mean=torch.arange(3).float(), std=torch.ones(3), state_dict=nn.Linear(3,10).state_dict())
    path = tmp_path/'head.pth'
    torch.save(state, path)
    head, mean, std = load_teacher_head(path, identity)
    assert head.weight.shape == (10,3) and not head.training
    with pytest.raises(ValueError, match='encoder mismatch'):
        load_teacher_head(path, {**identity, 'weights_sha256':'b'*64})
    broken = copy.deepcopy(state); broken['std'][0] = 0
    torch.save(broken, path)
    with pytest.raises(ValueError, match='standardization'):
        load_teacher_head(path, identity)


@pytest.mark.parametrize('native_gray_resize',[False,True])
def test_student_reload_matches_shared_validation_all_views(tmp_path,native_gray_resize):
    configure_runtime(); torch.manual_seed(9)
    rows = []
    for i, (subject, study) in enumerate([('0001','0009'), ('0001','0009'), ('0002','0008')]):
        image = f'{i}.png'
        shape=(80,64) if i<2 else (80,64,3)
        Image.fromarray(np.random.default_rng(i).integers(0,256,shape,dtype=np.uint8)).save(tmp_path/image)
        rows.append(dict(Subject_id=subject, Study_id=study, image=image))
    frame = pd.DataFrame(rows)
    model = build_model('resnet18','mean',0.0).eval()
    preprocess = dict(img_size=64,resize_mode='letterbox',normalization='gray')
    torch.save(checkpoint_payload(model,preprocess,{}), tmp_path/'model.pth')
    (tmp_path/'spec.json').write_text(json.dumps(dict(kind='student',checkpoint='model.pth',
                                                   native_gray_resize=native_gray_resize)))
    loader = DataLoader(StudyDataset(frame,tmp_path,build_transforms(**preprocess),labeled=False),
                        batch_size=2,collate_fn=collate_studies)
    expected, _, keys = infer_loader(model,loader,torch.device('cpu'),amp=False)
    predictor = StudyPredictor(tmp_path/'spec.json',tmp_path,torch.device('cpu'))
    try:
        entries = [(key,group.image.tolist()) for key,group in frame.groupby(ID_COLUMNS,sort=False)]
        actual = predictor.predict(entries)
        np.testing.assert_array_equal(actual,expected)
        report = export_predictions(tmp_path/'exports',keys,actual)
        assert report['all']['rows'] == 20
        saved = pd.read_csv(tmp_path/'exports/probabilities.csv',dtype=str)
        assert saved.Subject_id.tolist() == ['0001','0002']
        assert list(saved.columns) == ID_COLUMNS+CLASS_NAMES
        with pytest.raises(FileExistsError): export_predictions(tmp_path/'exports',keys,actual)
    finally:
        predictor.close()


def test_teacher_aggregates_features_before_head(tmp_path,monkeypatch):
    from scripts import medical_teacher
    from src.image_store import ImageStore
    for i,value in enumerate((10,60,120)):
        Image.new('RGB',(8,8),(value,value,value)).save(tmp_path/f'{i}.png')
    seen = []
    def encode(encoder,processor,image,device,kind):
        value = image.getpixel((0,0))[0]
        seen.append(value)
        return np.array([value,value*value],np.float32), [1,3,8,8]
    monkeypatch.setattr(medical_teacher,'encode_one',encode)
    predictor = StudyPredictor.__new__(StudyPredictor)
    predictor.kind='teacher'; predictor.device=torch.device('cpu')
    predictor.store=ImageStore(tmp_path); predictor.encoder=None; predictor.processor=None
    predictor.mean=torch.tensor([5.,100.]); predictor.std=torch.tensor([10.,1000.])
    predictor.head=nn.Linear(2,10).eval()
    with torch.no_grad():
        predictor.head.weight.fill_(0.2); predictor.head.bias.zero_()
    entries=[(('0001','0002'),['0.png','1.png']), (('0003','0004'),['2.png'])]
    actual=predictor.predict(entries)
    features=torch.tensor([[35.,1850.],[120.,14400.]])
    with torch.no_grad():expected=predictor.head((features-predictor.mean)/predictor.std).sigmoid().numpy()
    np.testing.assert_array_equal(actual,expected)
    assert seen == [10,60,120]
    predictor.close()


def test_export_rejects_bad_probabilities(tmp_path):
    with pytest.raises(ValueError):
        export_predictions(tmp_path,[('0001','0002')],np.full((1,10),np.nan))


@pytest.mark.parametrize('chunk', [8, 16])
def test_deployment_preserves_checkpoint_validation_chunk_for_predict_and_warmup(tmp_path, monkeypatch, chunk):
    from src import deployment
    model = build_model('resnet18', 'mean', 0.0).eval()
    preprocess = dict(img_size=64, resize_mode='letterbox', normalization='gray')
    torch.save(checkpoint_payload(model, preprocess, {'view_batch_size': chunk}), tmp_path/'model.pth')
    (tmp_path/'spec.json').write_text(json.dumps(dict(kind='student', checkpoint='model.pth',
                                                     warmup_view_shapes=[1, 3])))
    Image.new('RGB', (64, 64), (10, 20, 30)).save(tmp_path/'image.png')
    seen = []
    original = deployment.forward_studies
    def capture(*args, **kwargs):
        seen.append(kwargs['view_batch_size'])
        return original(*args, **kwargs)
    monkeypatch.setattr(deployment, 'forward_studies', capture)
    predictor = StudyPredictor(tmp_path/'spec.json', tmp_path, torch.device('cpu'))
    try:
        predictor.predict([(('p', 's'), ['image.png'])])
        assert seen == [chunk, chunk, chunk]
        assert predictor.runtime_options['view_batch_size'] == chunk
    finally:
        predictor.close()


@pytest.mark.parametrize('size',[(13,8),(321,319),(800,500),(1025,1025)])
def test_native_gray_letterbox_is_pixel_identical(size):
    from src.transforms import LetterBox
    pixels=np.random.default_rng(42).integers(0,256,(size[1],size[0]),dtype=np.uint8)
    image=Image.fromarray(pixels)
    np.testing.assert_array_equal(np.asarray(LetterBox(320)(image)),
                                  np.asarray(LetterBox(320)(image.convert('RGB'))))


@pytest.mark.parametrize('warmup',[True,[1,2,3,4,5]])
def test_shape_warmup_covers_first_three_view_case_without_changing_model(tmp_path,monkeypatch,warmup):
    from src import deployment
    model=build_model('resnet18','mean',0.0).eval()
    torch.save(checkpoint_payload(model,dict(img_size=64),{}),tmp_path/'model.pth')
    (tmp_path/'spec.json').write_text(json.dumps(dict(kind='student',checkpoint='model.pth',
                                                   warmup_view_shapes=warmup)))
    seen=[]
    original=deployment.forward_studies
    def capture(*args,**kwargs):
        seen.append(len(args[1]))
        return original(*args,**kwargs)
    monkeypatch.setattr(deployment,'forward_studies',capture)
    predictor=StudyPredictor(tmp_path/'spec.json',tmp_path,torch.device('cpu'))
    try:
        assert seen==(list(range(1,17)) if warmup is True else warmup)
        for key,value in model.state_dict().items():
            assert torch.equal(value,predictor.model.state_dict()[key])
    finally:predictor.close()
