from __future__ import annotations

import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from .config import AUGMENTATIONS, DATASETS, NUM_CLASSES, SPLIT_SEED, STL_TO_CIFAR


class ArrayDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, transform):
        assert images.ndim == 4 and images.shape[-1] == 3, "expected N x H x W x 3"
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.transform(Image.fromarray(self.images[i])), int(self.labels[i])


# ------------------------------------------------------------------ raw data
def load_raw(dataset: str, data_dir: str):
    if dataset == "CIFAR-10":
        tr = datasets.CIFAR10(data_dir, train=True, download=True)
        te = datasets.CIFAR10(data_dir, train=False, download=True)
        return tr.data, np.asarray(tr.targets), te.data, np.asarray(te.targets)
    if dataset == "STL-10":
        tr = datasets.STL10(data_dir, split="train", download=True)
        te = datasets.STL10(data_dir, split="test", download=True)
        return (tr.data.transpose(0, 2, 3, 1), np.asarray(tr.labels),   # NCHW -> NHWC
                te.data.transpose(0, 2, 3, 1), np.asarray(te.labels))
    raise ValueError(dataset)


def make_synthetic(n_train_per_class=60, n_test_per_class=20, size=32, seed=0):
    """Fake data for smoke tests: per-class tint + stripe angle + noise."""
    rng = np.random.RandomState(seed)
    yy, xx = np.mgrid[0:size, 0:size] / size

    def make(n):
        imgs, labels = [], []
        for c in range(NUM_CLASSES):
            ang = np.pi * c / NUM_CLASSES
            stripes = 0.5 + 0.5 * np.sin(2 * np.pi * 4 * (xx * np.cos(ang) + yy * np.sin(ang)))
            tint = np.array([(c * 37) % 255, (c * 91) % 255, (c * 151) % 255]) / 255.0
            for _ in range(n):
                img = 0.5 * stripes[..., None] + 0.5 * tint + rng.normal(0, 0.15, (size, size, 3))
                imgs.append(np.clip(img * 255, 0, 255).astype(np.uint8))
                labels.append(c)
        return np.stack(imgs), np.asarray(labels)

    x_tr, y_tr = make(n_train_per_class)
    x_te, y_te = make(n_test_per_class)
    return x_tr, y_tr, x_te, y_te


def build_split(x_train, y_train, x_test, y_test, dataset_name, class_names):
    """Holds the raw arrays; the train/val partition is drawn per run (see `partition`)."""
    by_class = {c: np.where(y_train == c)[0] for c in range(NUM_CLASSES)}
    return dict(dataset_name=dataset_name, class_names=list(class_names), x_train=x_train, y_train=y_train,
                x_test=x_test, y_test=y_test, by_class=by_class,
                min_class_size=min(len(v) for v in by_class.values()))


def load_split(dataset: str, data_dir: str):
    spec = DATASETS[dataset]
    split = build_split(*load_raw(dataset, data_dir), dataset, spec["class_names"])
    print(f"[{dataset}] labelled train={len(split['y_train'])} ({split['min_class_size']}/class) "
          f"| test={len(split['y_test'])}")
    return split


# ------------------------------------------------------------------ partitions
def partition(split, n_per_class: int, seed: int, settings):
    """Class-balanced train and validation indices for one run.

    scaled (default): for each class, one seed-specific permutation of all labelled images;
      train = first n, validation = last v, with v = clip(ceil(0.2 n), 10, 500).
      Both are nested in n for a fixed seed, and they never overlap.
    fixed (v3 protocol): a fixed validation set (SPLIT_SEED), train drawn from the rest.
    """
    v = settings.val_per_class(n_per_class)
    tr, va = [], []
    for c, idx in split["by_class"].items():
        if settings.val_mode == "fixed":
            base = np.random.RandomState(SPLIT_SEED).permutation(idx)
            val_c, pool = base[:v], base[v:]
            order = np.random.RandomState(10_000 + seed).permutation(pool)
            if n_per_class > len(order):
                raise ValueError(f"class {c}: {len(order)} images left, {n_per_class} requested")
            tr.append(order[:n_per_class])
            va.append(val_c)
        else:
            order = np.random.RandomState(10_000 + seed).permutation(idx)
            if n_per_class + v > len(order):
                raise ValueError(f"class {c}: {len(order)} images cannot supply {n_per_class} train "
                                 f"+ {v} validation images")
            tr.append(order[:n_per_class])
            va.append(order[len(order) - v:])
    return np.concatenate(tr), np.concatenate(va)


# ------------------------------------------------------------------ transforms
def build_transforms(dataset: str, aug: str):
    spec, pol = DATASETS[dataset], AUGMENTATIONS[aug]
    eval_tf = transforms.ToTensor()  # normalisation happens inside each model
    ops = []
    if pol["crop"]:
        ops.append(transforms.RandomCrop(spec["native_size"], padding=spec["crop_padding"]))
    if pol["flip"]:
        ops.append(transforms.RandomHorizontalFlip())
    if pol["rotate"]:
        ops.append(transforms.RandomRotation(15))
    if not ops:   # "none" and "feataug" (feature-space augmentation is applied inside the model)
        return eval_tf, eval_tf
    return transforms.Compose(ops + [transforms.ToTensor()]), eval_tf


def _seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def make_loaders(split, cfg, seed, settings, device):
    train_tf, eval_tf = build_transforms(split["dataset_name"], cfg.aug)
    tr_idx, va_idx = partition(split, cfg.n_per_class, seed, settings)
    x, y = split["x_train"], split["y_train"]
    gen = torch.Generator().manual_seed(seed)
    common = dict(num_workers=settings.workers, pin_memory=device.type == "cuda", worker_init_fn=_seed_worker)
    bs = settings.batch_size
    loaders = dict(
        # a final batch of size 1 breaks BatchNorm in train mode
        train=DataLoader(ArrayDataset(x[tr_idx], y[tr_idx], train_tf), batch_size=bs, shuffle=True,
                         generator=gen, drop_last=(len(tr_idx) % bs == 1), **common),
        train_eval=DataLoader(ArrayDataset(x[tr_idx], y[tr_idx], eval_tf), batch_size=settings.eval_batch_size, **common),
        val=DataLoader(ArrayDataset(x[va_idx], y[va_idx], eval_tf), batch_size=settings.eval_batch_size, **common),
        test=DataLoader(ArrayDataset(split["x_test"], split["y_test"], eval_tf),
                        batch_size=settings.eval_batch_size, **common),
    )
    return loaders, gen, len(tr_idx), len(va_idx)


# ------------------------------------------------------------------ RQ5 shift set
def stl_shift_arrays(x_stl_test, y_stl_test, size=32):
    """STL-10 test images of the 9 classes shared with CIFAR-10, relabelled to CIFAR-10 indices and
    downsampled to 32x32 so that the shift is in content, not resolution (as in Kumar et al. 2022)."""
    keep = np.isin(y_stl_test, list(STL_TO_CIFAR))
    imgs = np.stack([np.asarray(Image.fromarray(im).resize((size, size), Image.BILINEAR))
                     for im in x_stl_test[keep]])
    labels = np.asarray([STL_TO_CIFAR[int(v)] for v in y_stl_test[keep]])
    return imgs, labels


def load_shift_set(data_dir: str):
    te = datasets.STL10(data_dir, split="test", download=True)
    return stl_shift_arrays(te.data.transpose(0, 2, 3, 1), np.asarray(te.labels))


def shift_loader(x, y, settings, device):
    return DataLoader(ArrayDataset(x, y, transforms.ToTensor()), batch_size=settings.eval_batch_size,
                      num_workers=settings.workers, pin_memory=device.type == "cuda")
