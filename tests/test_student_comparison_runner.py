from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader

from src.data import collate_studies
from src.train import train_epoch, state_fingerprint, parse_args
from scripts.run_student_comparison import configurations


def test_fixed_screen_only_changes_distillation_and_output(tmp_path):
    recipes = configurations(tmp_path/'run',tmp_path/'data',tmp_path/'targets.csv')
    a,b = recipes['control'],recipes['kd']
    differences = {k for k in a if a[k] != b[k]}
    assert differences == {'out','distill_alpha','distill_cache'}
    assert a['epochs'] == b['epochs'] == 2
    assert a['deterministic_training'] and b['deterministic_training']
    parallel=configurations(tmp_path/'run',tmp_path/'data',tmp_path/'targets.csv',num_workers=4)
    for name in ('control','kd'):
        assert parallel[name]['num_workers']==4
        assert {k for k in recipes[name] if parallel[name][k]!=recipes[name][k]}=={'num_workers'}
    larger=configurations(tmp_path/'run',tmp_path/'data',tmp_path/'targets.csv',batch_size=8)
    for name in ('control','kd'):
        assert larger[name]['batch_size']*larger[name]['accum_steps']==16
        assert {k for k in recipes[name] if larger[name][k]!=recipes[name][k]}=={'batch_size','accum_steps'}
    import json
    for name,recipe in recipes.items():
        path = tmp_path/f'{name}.json'
        path.write_text(json.dumps(recipe),encoding='utf-8')
        assert parse_args(['--config',str(path)]).seed == 42


def test_initial_state_fingerprint_detects_parameter_and_buffer_changes():
    model = torch.nn.Sequential(torch.nn.Linear(2,2),torch.nn.BatchNorm1d(2))
    original = state_fingerprint(model)
    assert state_fingerprint(model) == original
    with torch.no_grad():
        model[1].running_mean.add_(1)
    assert state_fingerprint(model) != original


def test_training_progress_reports_real_samples_and_updates():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.layer=torch.nn.Linear(12,10)
        def forward(self,images,groups,n):
            return self.layer(images.flatten(1))
    model=Model()
    rows=[(torch.rand(1,3,2,2),torch.zeros(10),(str(i),str(i))) for i in range(5)]
    loader=DataLoader(rows,batch_size=2,collate_fn=collate_studies)
    optimizer=torch.optim.SGD(model.parameters(),lr=.01)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.)
    args=SimpleNamespace(batch_size=2,accum_steps=2,no_amp=True,grad_clip=1.)
    events=[]
    loss,updates=train_epoch(model,loader,torch.nn.BCEWithLogitsLoss(),optimizer,
                            torch.amp.GradScaler('cuda',enabled=False),scheduler,None,
                            torch.device('cpu'),args,progress_callback=lambda **v:events.append(v))
    assert updates==2 and events[0]['micro_batches_done']==1
    assert events[-1]['studies_done']==5 and events[-1]['images_done']==5
    assert events[-1]['optimizer_updates']==2 and events[-1]['micro_batches_total']==3


def test_worker_prefetch_preserves_order_tensors_and_parent_rng():
    rows=[(torch.full((1+i%3,3,4,4),float(i)),torch.zeros(10),(str(i),str(i))) for i in range(9)]
    runs=[]
    for workers in (0,4):
        torch.manual_seed(42)
        loader=DataLoader(rows,batch_size=4,shuffle=True,num_workers=workers,collate_fn=collate_studies)
        batches=list(loader)
        runs.append((batches,torch.get_rng_state()))
    assert torch.equal(runs[0][1],runs[1][1])
    for a,b in zip(runs[0][0],runs[1][0]):
        assert a[3]==b[3]
        for x,y in zip(a[:3],b[:3]):
            assert torch.equal(x,y)


def test_strict_budget_stops_nonfinite_backward_before_weights_or_schedule_change():
    class BadGradient(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x):return x.clone()
        @staticmethod
        def backward(ctx,gradient):return torch.full_like(gradient,float('nan'))
    class Model(torch.nn.Module):
        def __init__(self):super().__init__();self.weight=torch.nn.Parameter(torch.zeros(1,10))
        def forward(self,images,groups,n):return BadGradient.apply(self.weight).expand(n,10)
    model=Model();before=state_fingerprint(model)
    loader=DataLoader([(torch.ones(1,3,2,2),torch.zeros(10),('1','1'))],batch_size=1,collate_fn=collate_studies)
    optimizer=torch.optim.SGD(model.parameters(),lr=.1)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.)
    previous=scheduler.state_dict().copy()
    args=SimpleNamespace(no_amp=True,amp_dtype='bfloat16',strict_updates=True,batch_size=1,accum_steps=1,grad_clip=1.)
    with pytest.raises(RuntimeError,match='Nonfinite gradient'):
        train_epoch(model,loader,torch.nn.BCEWithLogitsLoss(),optimizer,
                    torch.amp.GradScaler('cuda',enabled=False),scheduler,None,torch.device('cpu'),args)
    assert state_fingerprint(model)==before and scheduler.state_dict()==previous


def test_bf16_recipe_is_explicit_and_invalid_json_dtype_rejected(tmp_path):
    import json
    args=parse_args(['--pretrained','--amp-dtype','bfloat16','--strict-updates'])
    assert args.amp_dtype=='bfloat16' and args.strict_updates and args.lr==8e-5
    path=tmp_path/'invalid.json';path.write_text(json.dumps(dict(amp_dtype='float8')))
    with pytest.raises(SystemExit):parse_args(['--config',str(path)])


def test_pretrained_six_epoch_comparison_changes_only_kd_and_output(tmp_path):
    from scripts.run_pretrained_comparison import configurations
    recipes=configurations(tmp_path,tmp_path/'data',tmp_path/'cache.csv','a'*64)
    a,b=recipes['control'],recipes['kd']
    assert {key for key in a if a[key]!=b[key]}=={'out','distill_alpha','distill_cache'}
    assert a['pretrained'] and a['epochs']==6 and a['strict_updates']
    assert a['amp_dtype']=='bfloat16' and a['expected_initial_state']=='a'*64
    assert a['deterministic_training'] and a['batch_size']*a['accum_steps']==16


def test_pretrained_round_plan_resumes_incomplete_arm_and_rejects_skips(tmp_path):
    import json
    from scripts.run_pretrained_comparison import configurations,pending_jobs
    recipes=configurations(tmp_path,tmp_path/'data',tmp_path/'cache','a'*64)
    row=dict(optimizer_updates=1158,train_studies=18513,train_images=30344)
    for name,count in [('control',2),('kd',1)]:
        path=tmp_path/name/'history.json';path.parent.mkdir()
        path.write_text(json.dumps([row]*count))
    plan=pending_jobs(tmp_path,recipes)
    assert [(e,n) for e,n,_ in plan][:3]==[(2,'kd'),(3,'control'),(3,'kd')]
    (tmp_path/'kd/history.json').write_text(json.dumps([{**row,'optimizer_updates':1157}]))
    with pytest.raises(ValueError,match='budget'):pending_jobs(tmp_path,recipes)
