"""RQ3 mechanism: how far does each augmentation move the frozen pretrained features?

For a frozen ImageNet MobileNetV2 (no training needed), we embed N labelled images clean and K augmented
draws of each, and report the cosine distance between the clean and augmented embeddings. To make the
number comparable across datasets it is also divided by the mean cosine distance between two *different*
images of the same class ("relative shift": 1.0 means the augmentation moves an image as far as swapping
it for another image of its class). The stats module then correlates each transform's accuracy change
(aug minus none, frozen regime) with this shift.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from .config import AUGMENTATIONS, NUM_CLASSES, Settings
from .data import build_transforms
from .models import FeatureAugment, MobileNetV2Classifier

TRANSFORMS = ("flip", "crop", "rotate", "fcr", "feataug")


@torch.no_grad()
def measure_invariance(split, settings: Settings, device, n_per_class=100, draws=4, seed=0, img_size=None):
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    idx = np.concatenate([rng.permutation(v)[:n_per_class] for v in split["by_class"].values()])
    x, y = split["x_train"][idx], split["y_train"][idx]
    model = MobileNetV2Classifier("head", pretrained=settings.pretrained,
                                  img_size=img_size or settings.img_size).to(device).eval()
    _, eval_tf = build_transforms(split["dataset_name"], "none")

    def embed(tf, imgs):
        out = []
        for i in range(0, len(imgs), settings.eval_batch_size):
            batch = torch.stack([tf(Image.fromarray(im)) for im in imgs[i:i + settings.eval_batch_size]])
            out.append(model.forward_features(batch.to(device)).cpu())
        return torch.cat(out)

    clean = embed(eval_tf, x)
    # reference scale: distance between different images of the same class
    within = []
    for c in range(NUM_CLASSES):
        e = clean[y == c]
        perm = torch.randperm(len(e))
        within.append(1 - F.cosine_similarity(e, e[perm]))
    within = torch.cat(within)
    within = within[within > 0].mean().item()

    rows = []
    for name in TRANSFORMS:
        dists = []
        for _ in range(draws):
            if AUGMENTATIONS[name]["feature"]:
                fa = FeatureAugment(settings.feataug_scale, settings.feataug_noise).train()
                aug = torch.cat([fa(clean[i:i + settings.batch_size])
                                 for i in range(0, len(clean), settings.batch_size)])
            else:
                train_tf, _ = build_transforms(split["dataset_name"], name)
                aug = embed(train_tf, x)
            dists.append(1 - F.cosine_similarity(clean, aug))
        d = torch.stack(dists).mean(0).numpy()          # per image, averaged over draws
        half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
        rows.append(dict(dataset=split["dataset_name"], transform=name, n_images=len(d), draws=draws,
                         img_size=img_size or settings.img_size, mean_cos_dist=float(d.mean()),
                         ci95_low=float(d.mean() - half), ci95_high=float(d.mean() + half),
                         within_class_cos_dist=within, relative_shift=float(d.mean() / within)))
    return pd.DataFrame(rows)
