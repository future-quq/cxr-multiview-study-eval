"""Probability averaging of fixed student models with one image-decoding pass."""
import json
from pathlib import Path

import numpy as np
import torch

from .deployment import StudyPredictor
from .engine import forward_studies


class ProbabilityEnsemble:
    def __init__(self, spec_path, image_root, device):
        self.spec_path = Path(spec_path).resolve()
        self.spec = json.loads(self.spec_path.read_text(encoding='utf-8'))
        self.kind = self.spec['kind']
        if self.kind != 'probability_ensemble':
            raise ValueError('Expected probability_ensemble spec')
        members = self.spec['members']
        self.weights = np.asarray(self.spec['weights'], dtype=np.float64)
        if (len(members) < 2 or self.weights.shape != (len(members),)
                or not np.isfinite(self.weights).all() or (self.weights <= 0).any()
                or not np.isclose(self.weights.sum(), 1, rtol=0, atol=1e-8)):
            raise ValueError('Positive finite member weights must sum to one')
        self.device, self.members = device, []
        try:
            for name in members:
                self.members.append(StudyPredictor(self.spec_path.parent/name, image_root, device))
            if any(m.kind != 'student' for m in self.members):
                raise ValueError('Only student members support shared preprocessing')
            self.preprocess = self.members[0].preprocess
            if any(m.preprocess != self.preprocess for m in self.members):
                raise ValueError('Shared preprocessing requires identical member preprocessing')
            self.weight_files = [p for m in self.members for p in m.weight_files]
            self.weight_bytes = sum(m.weight_bytes for m in self.members)
            if self.weight_bytes > 500_000_000:
                raise ValueError('Combined model files exceed 500 MB')
            self.store, self.transform = self.members[0].store, self.members[0].transform
            self.native_gray_resize = self.members[0].runtime_options['native_gray_resize']
            self.runtime_options = dict(shared_decode=True, probability_weights=self.weights.tolist(),
                member_specs=[str(m.spec_path) for m in self.members],
                members=[m.runtime_options for m in self.members])
        except BaseException:
            self.close()
            raise

    @torch.inference_mode()
    def predict(self, entries):
        if not entries or any(not paths for _, paths in entries):
            raise ValueError('Each study must contain at least one image')
        views, groups = [], []
        for index, (_, paths) in enumerate(entries):
            for path in paths:
                with self.store.open(path) as image:
                    native = (self.native_gray_resize and image.mode == 'L'
                              and self.preprocess.get('resize_mode', 'letterbox') == 'letterbox')
                    views.append(self.transform(image if native else image.convert('RGB')))
                groups.append(index)
        images, groups = torch.stack(views), torch.tensor(groups)
        probabilities = []
        for member in self.members:
            with torch.autocast(self.device.type, enabled=self.device.type == 'cuda'):
                logits = forward_studies(member.model, images, groups, len(entries), view_batch_size=16)
            probabilities.append(logits.float().sigmoid().cpu().numpy())
        result = np.average(np.stack(probabilities), axis=0, weights=self.weights)
        if (result.shape != (len(entries), 10) or not np.isfinite(result).all()
                or ((result < 0) | (result > 1)).any()):
            raise ValueError('Invalid ensemble probabilities')
        return result

    def close(self):
        for member in self.members:
            member.close()
