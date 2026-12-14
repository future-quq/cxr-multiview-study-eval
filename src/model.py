"""Small image encoders with class-specific, permutation-invariant study pooling."""
import torch
from torch import nn
from torchvision import models
from .spatial_pool import SPATIAL_POOLING_MODES, build_spatial_pool

ARCHITECTURES = ("efficientnet_v2_s", "efficientnet_b0", "densenet121", "convnext_tiny", "resnet18")
POOLING_MODES = ("attention", "mean", "max")


class StudyClassifier(nn.Module):
    def __init__(self, arch="efficientnet_v2_s", pooling="attention", dropout=0.2,
                 pretrained=False, spatial_pooling="avg", lse_gamma=1.0):
        super().__init__()
        if arch not in ARCHITECTURES or pooling not in POOLING_MODES:
            raise ValueError(f"未知模型/检查汇总方式: {arch}/{pooling}")
        self.arch, self.pooling, self.dropout = arch, pooling, float(dropout)
        self.spatial_pooling, self.lse_gamma = spatial_pooling, float(lse_gamma)
        # External pretrained weights are opt-in, after organizer confirmation.
        net = getattr(models, arch)(weights="DEFAULT" if pretrained else None)
        if arch in ("efficientnet_v2_s", "efficientnet_b0"):
            self.encoder, dim = net.features, net.classifier[-1].in_features
        elif arch == "densenet121":
            self.encoder = nn.Sequential(net.features, nn.ReLU())
            dim = net.classifier.in_features
        elif arch == "convnext_tiny":
            self.encoder, dim = net.features, net.classifier[-1].in_features
        else:
            self.encoder, dim = nn.Sequential(*list(net.children())[:-2]), net.fc.in_features
        self.spatial_pool = build_spatial_pool(spatial_pooling, self.lse_gamma)
        self.projection = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 256), nn.GELU())
        self.head_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(256, 10)
        if pooling == "attention":
            self.attention_tanh = nn.Linear(256, 64)
            self.attention_gate = nn.Linear(256, 64)
            self.attention_score = nn.Linear(64, 10)
            # Start as equal pooling rather than trusting a random view selector.
            nn.init.zeros_(self.attention_score.weight)
            nn.init.zeros_(self.attention_score.bias)

    def encode_images(self, images):
        features = self.spatial_pool(self.encoder(images)).flatten(1)
        return self.projection(features)

    def pool_features(self, features, study_index=None, num_studies=None):
        logits = self.classifier(self.head_dropout(features))
        if study_index is None:
            return logits
        if study_index.shape != (len(features),):
            raise ValueError("study_index 必须为每张图片提供一个检查索引")
        count = int(num_studies if num_studies is not None else study_index.max().item() + 1)
        # Validate once on the host, avoiding one CUDA synchronization per study.
        identities = study_index.detach().cpu().tolist()
        if count < 1 or set(identities) != set(range(count)):
            raise ValueError("检查索引越界，或存在没有图片的检查")
        indices = study_index[:, None].expand(-1, 10)
        values = logits.float()
        if self.pooling == "attention":
            hidden = torch.tanh(self.attention_tanh(features)) * torch.sigmoid(self.attention_gate(features))
            scores = self.attention_score(hidden).float()
            maximum = scores.new_full((count, 10), -torch.inf)
            maximum.scatter_reduce_(0, indices, scores, reduce="amax", include_self=True)
            exponent = (scores - maximum[study_index]).exp()
            denominator = scores.new_zeros((count, 10)).index_add_(0, study_index, exponent)
            weights = exponent / denominator[study_index]
            return values.new_zeros((count, 10)).index_add_(0, study_index, values * weights)
        if self.pooling == "max":
            result = values.new_full((count, 10), -torch.inf)
            return result.scatter_reduce_(0, indices, values, reduce="amax", include_self=True)
        counts = torch.bincount(study_index, minlength=count).to(values.dtype)[:, None]
        return values.new_zeros((count, 10)).index_add_(0, study_index, values) / counts

    def forward(self, images, study_index=None, num_studies=None):
        return self.pool_features(self.encode_images(images), study_index, num_studies)

    def model_spec(self):
        return {"arch": self.arch, "pooling": self.pooling, "dropout": self.dropout,
                "spatial_pooling": self.spatial_pooling, "lse_gamma": self.lse_gamma}


def build_model(arch="efficientnet_v2_s", pooling="attention", dropout=0.2, pretrained=False,
                spatial_pooling="avg", lse_gamma=1.0):
    return StudyClassifier(arch, pooling, dropout, pretrained, spatial_pooling, lse_gamma)


def build_model_from_ckpt(checkpoint):
    if checkpoint.get("format_version") != 2:
        raise ValueError("这是旧版按图片训练的权重，不能直接用于新版检查级模型，请重新训练")
    from .labels import CLASS_NAMES
    if checkpoint.get("classes") != CLASS_NAMES:
        raise ValueError("checkpoint 的类别或顺序与官方 10 类不一致")
    model = build_model(**checkpoint["model"])
    model.load_state_dict(checkpoint["state_dict"])
    return model
