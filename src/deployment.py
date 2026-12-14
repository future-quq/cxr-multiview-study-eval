"""Offline study-level inference for a student or frozen medical encoder/head."""
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

from .engine import forward_studies
from .image_store import ImageStore
from .io_utils import load_checkpoint, write_json
from .labels import CLASS_NAMES, ID_COLUMNS
from .model import build_model_from_ckpt
from .predict import make_submission, probabilities_frame, validate_submission
from .transforms import build_transforms


def load_teacher_head(path, encoder_identity):
    state = load_checkpoint(path)
    if state.get('format') != 'medical_linear_head_v1' or state.get('classes') != CLASS_NAMES:
        raise ValueError('Teacher head format or class order mismatch')
    recorded = state.get('encoder', {})
    for key in ('source', 'revision', 'weights_sha256', 'feature', 'preprocess'):
        if recorded.get(key) != encoder_identity.get(key) or key not in recorded:
            raise ValueError(f'Teacher head encoder mismatch: {key}')
    mean, std = state['mean'], state['std']
    if (mean.ndim != 1 or std.shape != mean.shape or not torch.isfinite(mean).all()
            or not torch.isfinite(std).all() or not (std > 0).all()):
        raise ValueError('Invalid teacher feature standardization')
    head = nn.Linear(len(mean), 10)
    head.load_state_dict(state['state_dict'], strict=True)
    if not all(torch.isfinite(p).all() for p in head.parameters()):
        raise ValueError('Nonfinite teacher head weights')
    return head.eval(), mean, std


class StudyPredictor:
    def __init__(self, spec_path, image_root, device):
        self.spec_path = Path(spec_path).resolve()
        self.spec = json.loads(self.spec_path.read_text(encoding='utf-8'))
        self.kind = self.spec['kind']
        self.device = device
        self.store = ImageStore(image_root)
        self.weight_files = []
        warmup=self.spec.get('warmup_view_shapes',False)
        counts=list(range(1,17)) if warmup is True else [] if warmup is False else warmup
        if not isinstance(counts,list) or any(type(c) is not int or not 1<=c<=16 for c in counts):
            raise ValueError('warmup_view_shapes must be a boolean or a list of view counts in 1..16')
        self.runtime_options = dict(native_gray_resize=bool(self.spec.get('native_gray_resize',False)),
                                    warmup_view_shapes=bool(counts),warmup_view_counts=sorted(set(counts)),
                                    warmup_seconds=0.0)
        def resolve(value):
            return (self.spec_path.parent / value).resolve()
        if self.kind == 'student':
            checkpoint_path = resolve(self.spec['checkpoint'])
            checkpoint = load_checkpoint(checkpoint_path)
            self.view_batch_size = int(checkpoint.get('training', {}).get('view_batch_size', 16))
            if self.view_batch_size < 1:
                raise ValueError('Checkpoint validation view_batch_size must be positive')
            self.runtime_options['view_batch_size'] = self.view_batch_size
            self.model = build_model_from_ckpt(checkpoint).to(device).eval()
            if device.type == 'cuda':
                self.model = self.model.to(memory_format=torch.channels_last)
            self.transform = build_transforms(**checkpoint['preprocess'])
            self.preprocess = checkpoint['preprocess']
            self.weight_files = [checkpoint_path]
        elif self.kind == 'teacher':
            from scripts.medical_teacher import load_encoder
            location = resolve(self.spec['encoder_directory'])
            head_path = resolve(self.spec['head_checkpoint'])
            self.encoder, self.processor, self.encoder_identity = load_encoder(SimpleNamespace(
                model='rad-dino', local_model=str(location), hf_auth=False, device=str(device)))
            self.head, self.mean, self.std = load_teacher_head(head_path, self.encoder_identity)
            self.preprocess = self.encoder_identity['preprocess']
            self.weight_files = [location/'model.safetensors', head_path]
        else:
            raise ValueError(f'Unknown predictor kind: {self.kind}')
        self.weight_bytes = sum(p.stat().st_size for p in self.weight_files)
        if self.weight_bytes > 500_000_000:
            raise ValueError('Total uncompressed model files exceed 500 MB')
        if self.kind != 'student' and any(self.runtime_options[k] for k in ('native_gray_resize','warmup_view_shapes')):
            raise ValueError('Student runtime optimizations cannot be applied to the teacher')
        if self.runtime_options['warmup_view_shapes']:
            began=time.perf_counter()
            self.warmup_student(self.runtime_options['warmup_view_counts'])
            self.runtime_options['warmup_seconds']=time.perf_counter()-began

    @torch.inference_mode()
    def warmup_student(self,view_counts=None):
        """Warm declared deployment shapes without changing model parameters."""
        if self.kind != 'student':
            raise ValueError('Shape warmup requires a student')
        size=self.preprocess.get('img_size',320)
        for count in (view_counts if view_counts is not None else range(1,17)):
            with torch.autocast(self.device.type,enabled=self.device.type=='cuda'):
                forward_studies(self.model,torch.zeros(count,3,size,size),torch.zeros(count,dtype=torch.long),
                                1,view_batch_size=self.view_batch_size)
        if self.device.type=='cuda':torch.cuda.synchronize()

    @torch.inference_mode()
    def predict(self, entries):
        """entries is ordered [(study_key, all_original_image_paths), ...]."""
        if not entries or any(not paths for _, paths in entries):
            raise ValueError('Each study must contain at least one image')
        if self.kind == 'teacher':
            from scripts.medical_teacher import encode_one
            features = []
            for key, paths in entries:
                values = []
                for path in paths:
                    with self.store.open(path) as image:
                        value, _ = encode_one(self.encoder, self.processor, image.convert('RGB'),
                                              self.device, 'rad-dino')
                    values.append(value)
                # Match the training feature cache: float32 per-view features,
                # NumPy mean across all views, then train-only standardization.
                features.append(np.mean(values, axis=0))
            x = torch.from_numpy(np.asarray(features, dtype=np.float32))
            probabilities = self.head((x-self.mean)/self.std).sigmoid().numpy()
        else:
            views, groups = [], []
            for index, (key, paths) in enumerate(entries):
                for path in paths:
                    with self.store.open(path) as image:
                        # L-mode bilinear resizing yields the same pixels as
                        # resizing three identical RGB channels, with less work.
                        native=(self.runtime_options['native_gray_resize'] and image.mode=='L'
                                and self.preprocess.get('resize_mode','letterbox')=='letterbox')
                        views.append(self.transform(image if native else image.convert('RGB')))
                    groups.append(index)
            with torch.autocast(self.device.type, enabled=self.device.type == 'cuda'):
                logits = forward_studies(self.model, torch.stack(views), torch.tensor(groups),
                                         len(entries), view_batch_size=self.view_batch_size)
            probabilities = logits.float().sigmoid().cpu().numpy()
        if (probabilities.shape != (len(entries), 10) or not np.isfinite(probabilities).all()
                or ((probabilities < 0) | (probabilities > 1)).any()):
            raise ValueError('Invalid study probabilities')
        return probabilities

    def close(self):
        self.store.close()


def export_predictions(directory, keys, probabilities):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory/name for name in ('probabilities.csv', 'all_classes.csv', 'positive.csv')]
    if any(p.exists() for p in paths):
        raise FileExistsError('Use a new export directory; existing predictions are preserved')
    probabilities_frame(keys, probabilities).to_csv(paths[0], index=False, encoding='utf-8', float_format='%.9g')
    reports = {}
    for mode, path in (('all', paths[1]), ('positive', paths[2])):
        frame = make_submission(keys, probabilities, mode)
        frame.to_csv(path, index=False, encoding='utf-8', float_format='%.9g')
        saved = pd.read_csv(path, dtype={c:str for c in ID_COLUMNS}, keep_default_na=False)
        reports[mode] = validate_submission(saved, keys, mode)
    reports['files'] = {p.name: {'bytes':p.stat().st_size,
                               'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths}
    reports['submission_rule'] = ('Official submission requires all_classes.csv with all 10 classes per study; '
                                  'positive.csv is diagnostic only. No online submission performed.')
    write_json(directory/'exports.json', reports)
    return reports
