from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from .config import DATASETS, IMAGENET_MEAN, IMAGENET_STD, NUM_CLASSES, REGIMES


class Normalize(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


def _resize(x, size):
    if x.shape[-2:] != (size, size):
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=size < x.shape[-1])
    return x


class SimpleCNN(nn.Module):
    """Conv(32)-Pool-Conv(64)-Pool-Linear. 60,362 parameters at ANY input size.

    v4: an adaptive 8x8 average pool sits before the classifier. At 32x32 input the feature map is already
    8x8, so the network is identical to v3; at 96x96 (RQ4 resolution control) the parameter count stays the
    same instead of growing the classifier 9x.
    """

    def __init__(self, dataset="CIFAR-10", img_size=32, num_classes=NUM_CLASSES):
        super().__init__()
        spec = DATASETS[dataset]
        self.img_size = img_size
        self.norm = Normalize(spec["mean"], spec["std"])
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.squeeze = nn.AdaptiveAvgPool2d(8)
        self.fc = nn.Linear(64 * 8 * 8, num_classes)

    def forward(self, x):
        x = self.norm(_resize(x, self.img_size))
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        return self.fc(torch.flatten(self.squeeze(x), 1))


class FeatureAugment(nn.Module):
    """Feature-space augmentation on frozen, pooled MobileNetV2 features (training only).

    A simple stand-in inspired by frozen-feature augmentation (Bär et al., CVPR 2024): channel-wise
    multiplicative jitter plus additive Gaussian noise scaled by each feature's batch std. It is not
    a re-implementation of their method; describe it as "feature-space jitter" in the paper.
    """

    def __init__(self, scale=0.2, noise=0.1):
        super().__init__()
        self.scale, self.noise = scale, noise

    def forward(self, f):
        if not self.training:
            return f
        jitter = 1 + (torch.rand(1, f.shape[1], device=f.device) * 2 - 1) * self.scale
        std = f.detach().std(0, keepdim=True) if f.shape[0] > 1 else f.detach().abs()
        return f * jitter + torch.randn_like(f) * std * self.noise


class MobileNetV2Classifier(nn.Module):
    """MobileNetV2 with a new 10-way head.

    trainable: "head" (frozen backbone = linear probe), "last2" (features[17], features[18] + head),
               "all" (full fine-tuning, or training from scratch when pretrained=False),
               "lpft" (starts as "head"; `start_finetune()` switches to "all": Kumar et al. 2022).
    stride:    "imagenet" (stock) or "cifar" (stride 1 in the stem and in block 2, for 32x32 inputs; the
               weights are unchanged, so pretrained weights still load).
    Frozen blocks keep BatchNorm in eval mode, so their statistics never drift.
    """

    def __init__(self, trainable="head", pretrained=True, img_size=96, stride="imagenet", feataug=None,
                 num_classes=NUM_CLASSES):
        super().__init__()
        if trainable not in ("head", "last2", "all", "lpft"):
            raise ValueError(trainable)
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.mobilenet_v2(weights=weights)
        if stride == "cifar":
            net.features[0][0].stride = (1, 1)
            net.features[2].conv[1][0].stride = (1, 1)
        self.img_size, self.trainable, self.stride, self._pretrained = img_size, trainable, stride, pretrained
        self.norm = Normalize(IMAGENET_MEAN, IMAGENET_STD)
        self.features = net.features
        self.feataug = FeatureAugment(**feataug) if feataug else nn.Identity()
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, num_classes))
        n = len(self.features)
        self._set_frozen({"head": n, "lpft": n, "last2": n - 2, "all": 0}[trainable])
        self.phase = "lp" if trainable == "lpft" else "main"

    def _set_frozen(self, upto):
        self.frozen_upto = upto
        for i, block in enumerate(self.features):
            for p in block.parameters():
                p.requires_grad = i >= upto
        self.train(self.training)

    def start_finetune(self):
        """LP-FT phase 2: unfreeze the whole backbone."""
        assert self.trainable == "lpft" and self.phase == "lp"
        self.phase = "ft"
        self._set_frozen(0)

    @property
    def backbone_frozen(self):
        return self.frozen_upto == len(self.features)

    def train(self, mode=True):
        super().train(mode)
        if mode:
            for block in self.features[: self.frozen_upto]:
                block.eval()
        return self

    def forward_features(self, x):
        x = self.features(self.norm(_resize(x, self.img_size)))
        return F.adaptive_avg_pool2d(x, 1).flatten(1)

    def forward_head(self, f):
        return self.head(self.feataug(f))

    def forward(self, x):
        return self.forward_head(self.forward_features(x))

    def param_groups(self, lr, wd, backbone_mult):
        head = list(self.head.parameters())
        backbone = [p for p in self.features.parameters() if p.requires_grad]
        groups = _decay_groups(head, lr, wd)
        if backbone:
            pretrained = self.trainable in ("last2", "lpft") or (self.trainable == "all" and self._pretrained)
            groups += _decay_groups(backbone, lr * (backbone_mult if pretrained else 1.0), wd)
        return groups


def _decay_groups(params, lr, wd):
    """No weight decay on biases and BatchNorm parameters."""
    decay = [p for p in params if p.ndim > 1]
    no_decay = [p for p in params if p.ndim <= 1]
    return [g for g in ({"params": decay, "lr": lr, "weight_decay": wd},
                        {"params": no_decay, "lr": lr, "weight_decay": 0.0}) if g["params"]]


def build_model(cfg, settings):
    spec = REGIMES[cfg.regime]
    if spec["arch"] == "cnn":
        return SimpleCNN(settings.dataset, img_size=cfg.img_size or 32)
    pretrained = spec["pretrained"] and settings.pretrained
    feataug = dict(scale=settings.feataug_scale, noise=settings.feataug_noise) if cfg.aug == "feataug" else None
    return MobileNetV2Classifier(spec["trainable"], pretrained=pretrained,
                                 img_size=cfg.img_size or settings.img_size, stride=cfg.stride, feataug=feataug)


def build_optimizer(model, lr, wd, settings):
    if isinstance(model, MobileNetV2Classifier):
        groups = model.param_groups(lr, wd, settings.backbone_lr_mult)
    else:
        groups = _decay_groups(list(model.parameters()), lr, wd)
    return torch.optim.AdamW(groups)
