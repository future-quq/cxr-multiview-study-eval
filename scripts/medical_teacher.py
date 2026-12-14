"""Frozen public medical encoder -> study features -> train-only 10-label head.

The smoke test uses synthetic pixels/labels and does not measure medical accuracy.
MedSigLIP requires the user's own acceptance of HAI-DEF and explicit --hf-auth.
No language-generated confidence or cross-disease softmax is used.
"""
import argparse
import hashlib
import io
import json
try:
    import resource
except ImportError:  # Native Windows supports deployment too.
    resource = None
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from src.data import load_manifest, resolve_image_root, study_table
from src.image_store import ImageStore
from src.distillation import DistillationLoss, sha256_file
from src.io_utils import configure_runtime, env_info, get_device, set_seed, write_json
from src.labels import CLASS_NAMES, CLASS_IDS, ID_COLUMNS
from src.metrics import calculate_metrics

MODELS = {
    "rad-dino": ("microsoft/rad-dino", "110cbc18d5133582e320b43d53bf5c44e410c936"),
    "medsiglip": ("google/medsiglip-448", "9cea28a1a1195f665105faa6e8544c112fd960a4"),
}


def peak_rss_mib():
    if resource is None:
        return None
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (1024**2 if sys.platform == 'darwin' else 1024)


def load_encoder(args):
    from transformers import AutoImageProcessor, AutoModel
    from huggingface_hub import hf_hub_download
    model_id, revision = MODELS[args.model]
    location = args.local_model or model_id
    kwargs = {} if args.local_model else {"revision": revision, "token": True if args.hf_auth else False}
    processor = AutoImageProcessor.from_pretrained(location, use_fast=False, **kwargs)
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    full = AutoModel.from_pretrained(location, torch_dtype=dtype, **kwargs)
    # SigLIP text tower is unnecessary for a supervised 10-class head.
    encoder = full.vision_model if args.model == "medsiglip" else full
    if args.model == "medsiglip":
        del full
    encoder.requires_grad_(False).eval().to(get_device(args.device))
    weight_path = (Path(location) / "model.safetensors" if args.local_model else Path(
        hf_hub_download(model_id, "model.safetensors", revision=revision,
                        token=True if args.hf_auth else False)))
    fingerprint = {"source": model_id, "revision": revision,
                   "weights_sha256": sha256_file(weight_path),
                   "encoder_params": sum(p.numel() for p in encoder.parameters()),
                   "preprocess": processor.to_dict(),
                   "feature": "CLS" if args.model == "rad-dino" else "vision_pooler_output",
                   "declared_revision_of_local_model": bool(args.local_model)}
    return encoder, processor, fingerprint


@torch.inference_mode()
def encode_one(encoder, processor, image, device, kind):
    pixels = processor(images=image, return_tensors="pt")["pixel_values"]
    pixels = pixels.to(device=device, dtype=next(encoder.parameters()).dtype)
    result = encoder(pixel_values=pixels)
    feature = result.last_hidden_state[:, 0] if kind == "rad-dino" else result.pooler_output
    if feature.ndim != 2 or feature.shape[0] != 1 or not torch.isfinite(feature).all():
        raise ValueError("医学编码器输出形状错误或非有限值")
    # A regular detached tensor is required by a trainable linear head.
    return feature.float().cpu().numpy().copy()[0], list(pixels.shape)


def smoke(args):
    from src.model import build_model
    configure_runtime(); set_seed(42)
    device = get_device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    encoder, processor, identity = load_encoder(args)
    load_seconds = time.perf_counter() - started
    # Deliberately artificial geometry: no real patient or medical score claim.
    yy, xx = np.mgrid[:512, :384]
    pixels = ((xx + yy) % 127 + 40).astype(np.uint8)
    image = Image.fromarray(pixels).convert("RGB")
    forwards = []
    features = []
    for _ in range(2):
        began = time.perf_counter()
        feature, shape = encode_one(encoder, processor, image, device, args.model)
        if device.type == "cuda":
            torch.cuda.synchronize()
        forwards.append(time.perf_counter()-began); features.append(feature)
    deterministic_delta = float(np.max(np.abs(features[0]-features[1])))
    head = nn.Linear(len(feature), 10).to(device)
    x = torch.tensor(np.stack(features), device=device)
    labels = torch.tensor([[0,1,0,1,0,0,0,0,0,0]]*2, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3)
    head_loss = nn.BCEWithLogitsLoss()(head(x), labels)
    head_loss.backward(); optimizer.step(); optimizer.zero_grad(set_to_none=True)
    teacher_logits = head(x).detach()
    student = build_model("efficientnet_b0", "mean", 0.0).to(device)
    # A constant zero batch collapses every BatchNorm variance in this deep
    # network and can overflow backward even in float32. Use seeded artificial
    # variation so the check exercises a nondegenerate training input.
    student_images = torch.rand(2,3,64,64,device=device) * 2 - 1
    student_loss = DistillationLoss(nn.BCEWithLogitsLoss(), alpha=.3, temperature=2)(
        student(student_images), labels, teacher_logits)
    student_loss.backward()
    gradients = [p.grad for p in student.parameters() if p.grad is not None]
    finite_gradients = bool(gradients) and all(bool(torch.isfinite(g).all()) for g in gradients)
    gradient_norm = float(sum(g.abs().sum().double() for g in gradients)) if finite_gradients else None
    frozen = all(p.grad is None and not p.requires_grad for p in encoder.parameters())
    result = {"passed": frozen and finite_gradients and gradient_norm>0 and bool(torch.isfinite(student_loss)),
              "data": "synthetic pixels and labels; engineering only", "encoder": identity,
              "environment": env_info(), "input_shape": shape, "feature_dim": len(feature),
              "load_seconds": load_seconds, "forward_seconds": forwards,
              "repeat_max_abs_difference": deterministic_delta,
              "frozen_encoder_no_grad": frozen, "head_demo_updates": 1,
              "student_arch": "efficientnet_b0", "student_gradient_l1": gradient_norm,
              "student_gradients_finite": finite_gradients,
              "student_demo_pixels": "seeded uniform synthetic variation",
              "head_device": str(device), "student_device": str(device),
              "student_demo_image_size":64, "student_demo_batch_size":2,
              "student_state_tensor_bytes": sum(v.numel()*v.element_size() for v in student.state_dict().values()),
              "student_loss": float(student_loss.detach()), "peak_process_rss_mib": peak_rss_mib(),
              "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated()/2**20 if device.type=="cuda" else None,
              "limitations": ["Head only smoke-tested on artificial labels; not a disease-trained teacher",
                              "No official CXR accuracy", "CPU timings are not GPU or end-to-end T4 timings",
                              "CUDA peak, when available, covers this tiny smoke test only, not 320px all-view training"]}
    write_json(args.out, result)
    print(json.dumps({"passed":result["passed"],"feature_dim":len(feature),"report":args.out},ensure_ascii=False))
    return result


def extract(args, loaded_encoder=None):
    configure_runtime(); device=get_device(args.device)
    frame=load_manifest(args.manifest)
    store=ImageStore(resolve_image_root(args.manifest,args.img_root))
    output=Path(args.out)
    if output.suffix != ".npz" or output.exists() or output.with_suffix('.json').exists():
        raise ValueError("使用新的 .npz 输出路径，不能覆盖特征缓存")
    encoder,processor,identity=loaded_encoder if loaded_encoder is not None else load_encoder(args)
    identities=[]; features=[]; image_fingerprint=hashlib.sha256()
    started=time.perf_counter()
    for key, group in frame.groupby(ID_COLUMNS,sort=False):
        views=[]
        for path in group.image:
            image_bytes=store.read_bytes(path)
            image_fingerprint.update(str(path).encode()); image_fingerprint.update(hashlib.sha256(image_bytes).digest())
            with Image.open(io.BytesIO(image_bytes)) as source:
                value,_=encode_one(encoder,processor,source.convert('RGB'),device,args.model)
            views.append(value)
        features.append(np.mean(views,axis=0)); identities.append(key)
    table=study_table(frame).set_index(ID_COLUMNS).loc[identities]
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,features=np.asarray(features,dtype=np.float32),
                        keys=np.asarray(identities,dtype=str),labels=table[CLASS_NAMES].to_numpy(np.float32))
    metadata={"format_version":1,"split":args.split,"manifest_sha256":sha256_file(args.manifest),
              "features_sha256":sha256_file(output),"classes":CLASS_NAMES,"class_ids":CLASS_IDS,
              "encoder":identity,"view_policy":"all_manifest_images",
              "augmentation":"deterministic_eval","pooling":"mean_view_features",
              "image_paths_and_bytes_sha256":image_fingerprint.hexdigest(),
              "studies":len(identities),"images":len(frame),"seconds":time.perf_counter()-started,
              "environment":env_info()}
    write_json(output.with_suffix('.json'),metadata)
    print(f"提取 {len(identities)} 次检查/{len(frame)} 张图片: {output}")
    return metadata


def read_features(path, split):
    path=Path(path); metadata=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    if (metadata.get('format_version')!=1 or metadata.get('split')!=split
            or metadata.get('classes')!=CLASS_NAMES or metadata.get('class_ids')!=CLASS_IDS
            or metadata.get('view_policy')!='all_manifest_images'
            or metadata.get('augmentation')!='deterministic_eval'
            or metadata.get('pooling')!='mean_view_features'
            or metadata.get('features_sha256')!=sha256_file(path)):
        raise ValueError("特征缓存划分、类别或文件指纹不符")
    with np.load(path,allow_pickle=False) as data:
        features=data['features'].copy(); keys=data['keys'].copy(); labels=data['labels'].copy()
    if (features.ndim!=2 or keys.shape!=(len(features),2) or labels.shape!=(len(features),10)
            or not len(features) or not np.isfinite(features).all()
            or not np.isin(labels,[0,1]).all() or len(set(map(tuple,keys)))!=len(keys)
            or any(not str(x).strip() for x in keys.flat)):
        raise ValueError("特征缓存形状、编号或数值错误")
    return torch.tensor(features,dtype=torch.float32), keys, torch.tensor(labels,dtype=torch.float32),metadata


def fit(args):
    configure_runtime(); set_seed(args.seed)
    train,keys,y,meta=read_features(args.train_features,'train')
    val,valkeys,yval,valmeta=read_features(args.val_features,'val')
    if (meta['encoder']!=valmeta['encoder'] or train.shape[1]!=val.shape[1]
            or meta['view_policy']!=valmeta['view_policy'] or meta['pooling']!=valmeta['pooling']):
        raise ValueError("train/val 特征须来自同一教师与处理协议")
    if set(map(tuple,keys)) & set(map(tuple,valkeys)):
        raise ValueError("教师训练/验证存在相同检查")
    output=Path(args.out)
    if output.exists():
        raise FileExistsError("教师输出目录已存在，请换 --out")
    output.mkdir(parents=True)
    mean=train.mean(0); std=train.std(0,unbiased=False).clamp_min(1e-4)
    train=(train-mean)/std; val=(val-mean)/std
    head=nn.Linear(train.shape[1],10)
    optimizer=torch.optim.AdamW(head.parameters(),lr=args.lr,weight_decay=1e-3)
    best=-1.; best_state=None; best_epoch=None
    for epoch in range(args.epochs):
        head.train(); optimizer.zero_grad(set_to_none=True)
        loss=nn.BCEWithLogitsLoss()(head(train),y)
        if not torch.isfinite(loss):
            raise RuntimeError("教师头损失非有限")
        loss.backward(); optimizer.step(); head.eval()
        with torch.no_grad():
            metrics=calculate_metrics(yval.numpy(),head(val).sigmoid().numpy())
        if metrics['mean_auc'] is None:
            raise ValueError("验证集无可定义AUC")
        if metrics['mean_auc']>best:
            best=metrics['mean_auc']; best_epoch=epoch+1
            best_state={k:v.detach().clone() for k,v in head.state_dict().items()}
    head.load_state_dict(best_state)
    with torch.no_grad():
        logits=head(train).numpy(); valprob=head(val).sigmoid().numpy()
    head_path=output/'teacher_head.pth'
    torch.save({'format':'medical_linear_head_v1','state_dict':best_state,'mean':mean,'std':std,
                'encoder':meta['encoder'],'classes':CLASS_NAMES,
                'train_manifest_sha256':meta['manifest_sha256'],'selected_epoch':best_epoch},head_path)
    cache=output/'train_logits.csv'
    table=pd.DataFrame(keys,columns=ID_COLUMNS)
    table[CLASS_NAMES]=logits; table.to_csv(cache,index=False,encoding='utf-8')
    combined_hash=hashlib.sha256((meta['encoder']['weights_sha256']+sha256_file(head_path)).encode()).hexdigest()
    metadata={'format_version':1,'scope':'train_only','target_type':'logits','classes':CLASS_NAMES,
              'class_ids':CLASS_IDS,'train_manifest_sha256':meta['manifest_sha256'],
              'targets_sha256':sha256_file(cache),'studies':len(keys),
              'teacher':{'source':meta['encoder']['source'],'weights_sha256':combined_hash,
                         'hash_semantics':'SHA256 of concatenated hex encoder/head SHA256s',
                         'encoder':meta['encoder'],'head_sha256':sha256_file(head_path)},
              'preprocess':meta['encoder']['preprocess'],'view_policy':'all_manifest_images',
              'augmentation':'deterministic_eval','pooling':'mean_view_features',
              'training_image_fingerprint':meta['image_paths_and_bytes_sha256'],
              'provenance_limit':'Student verifies manifest/logit/metadata hashes, not original image bytes; freeze image files.',
              'selected_epoch':best_epoch,'score_semantics':'Independent 10-class logits from an officially labelled classifier head, not calibrated probabilities.'}
    write_json(cache.with_suffix('.json'),metadata)
    metrics=calculate_metrics(yval.numpy(),valprob)
    write_json(output/'val_metrics.json',metrics)
    validation=pd.DataFrame(valkeys,columns=ID_COLUMNS); validation[CLASS_NAMES]=valprob
    validation.to_csv(output/'val_probabilities.csv',index=False)
    report={'epochs':args.epochs,'selected_epoch':best_epoch,'seed':args.seed,
            'teacher_macro_auc':metrics['mean_auc'],
            'patient_overlap':len(set(keys[:,0]) & set(valkeys[:,0])),
            'encoder_frozen':True,'head_params':sum(p.numel() for p in head.parameters()),
            'train_features_sha256':sha256_file(args.train_features),
            'val_features_sha256':sha256_file(args.val_features),
            'selection':'official validation AUC, never test labels',
            'next_step':'Compare against supervised student before accepting distillation.'}
    write_json(output/'head_training.json',report)
    print(f"教师验证 Macro-AUC={metrics['mean_auc']:.5f}; 学生缓存: {cache}")
    return report


def main(argv=None):
    parser=argparse.ArgumentParser('医学教师冻结提特征、10类头与蒸馏缓存')
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('smoke','extract'):
        p=sub.add_parser(name)
        p.add_argument('--model',choices=MODELS,default='rad-dino')
        p.add_argument('--local-model',default='',help='已下载且有合法许可的模型目录')
        p.add_argument('--hf-auth',action='store_true',help='显式使用自己已获许可的HF登录，不会替你接受条款')
        p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
        p.add_argument('--out',required=True)
        if name=='extract':
            p.add_argument('--manifest',required=True)
            p.add_argument('--img-root',default=None)
            p.add_argument('--split',choices=['train','val'],required=True)
    p=sub.add_parser('fit')
    p.add_argument('--train-features',required=True); p.add_argument('--val-features',required=True)
    p.add_argument('--epochs',type=int,default=100); p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--out',required=True)
    args=parser.parse_args(argv)
    if args.command=='fit' and (args.epochs<1 or not np.isfinite(args.lr) or args.lr<=0):
        parser.error('epochs/lr 必须为有限正数')
    result = {'smoke':smoke,'extract':extract,'fit':fit}[args.command](args)
    if args.command == 'smoke' and not result['passed']:
        raise RuntimeError('CUDA/CPU teacher smoke failed; inspect the saved report')
    return result


if __name__=='__main__':
    main()
