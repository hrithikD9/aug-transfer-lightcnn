"""Single source of truth for the v4 study.

v4 design (see README, "Research questions"):
  RQ1  scaling and crossover of adaptation regimes            -> group "core"
  RQ2  augmentation x adaptation depth x data size (core)     -> group "core"
  RQ3  which transform hurts a frozen backbone, and why       -> group "mechanism" + `invariance` command
  RQ4  pretraining vs architecture vs input resolution        -> group "resolution"
  RQ5  distribution shift (STL-10 native; CIFAR-10 -> STL-10) -> STL-10 runs + shift evaluation of CIFAR runs
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

NUM_CLASSES = 10
SPLIT_SEED = 42  # only used by val_mode="fixed" (the v3 protocol)

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

CIFAR_CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
STL_CLASSES = ("airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck")

# STL-10 label -> CIFAR-10 label for the 9 shared classes ("monkey" has no CIFAR-10 counterpart,
# CIFAR-10 "frog" has no STL-10 counterpart). Used for the CIFAR-10 -> STL-10 shift test (RQ5).
STL_TO_CIFAR = {0: 0, 1: 2, 2: 1, 3: 3, 4: 4, 5: 5, 6: 7, 8: 8, 9: 9}
CIFAR_ONLY_CLASS = 6  # frog: its logit is masked when scoring STL-10 images

DATASETS: Dict[str, dict] = {
    "CIFAR-10": dict(
        native_size=32, crop_padding=4,
        # labelled images per class used for training; 4500 is the largest that leaves 500/class for validation
        labels_per_class=(5, 10, 25, 50, 100, 250, 500, 4500),
        tune_sizes=(10, 100, 1000),
        mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616),
        class_names=CIFAR_CLASSES, fixed_val_per_class=500,
    ),
    # STL-10 has 500 labelled training images per class. With a validation split of >=20% of N,
    # 400/class is the largest training size that still fits (400 + 100 = 500).
    # STL-10 was drawn from ImageNet: pretrained backbones may have seen these images (report this).
    "STL-10": dict(
        native_size=96, crop_padding=12,
        labels_per_class=(5, 10, 25, 50, 100, 250, 400),
        tune_sizes=(10, 50, 250),
        mean=(0.4467, 0.4398, 0.4066), std=(0.2603, 0.2566, 0.2713),
        class_names=STL_CLASSES, fixed_val_per_class=100,
    ),
}

# Adaptation regimes, ordered by how much of the backbone is trained (RQ2's "adaptation depth").
# depth: 0 = nothing pretrained is trained ... 3 = everything trained.
REGIMES: Dict[str, dict] = {
    "simplecnn":    dict(label="SimpleCNN (scratch)",          arch="cnn",  pretrained=False, trainable="all",  depth=None),
    "mnv2_scratch": dict(label="MobileNetV2 (scratch)",        arch="mnv2", pretrained=False, trainable="all",  depth=None),
    "mnv2_frozen":  dict(label="MobileNetV2 frozen (LP)",      arch="mnv2", pretrained=True,  trainable="head", depth=0),
    "mnv2_partial": dict(label="MobileNetV2 partial FT",       arch="mnv2", pretrained=True,  trainable="last2", depth=1),
    "mnv2_lpft":    dict(label="MobileNetV2 LP-FT",            arch="mnv2", pretrained=True,  trainable="lpft", depth=2),
    "mnv2_full":    dict(label="MobileNetV2 full FT",          arch="mnv2", pretrained=True,  trainable="all",  depth=3),
}

# Input-space augmentation policies (RQ2, RQ3) plus one feature-space policy for frozen backbones.
AUGMENTATIONS: Dict[str, dict] = {
    "none":    dict(label="no aug",               flip=False, crop=False, rotate=False, feature=False),
    "flip":    dict(label="flip",                 flip=True,  crop=False, rotate=False, feature=False),
    "crop":    dict(label="crop",                 flip=False, crop=True,  rotate=False, feature=False),
    "rotate":  dict(label="rotation 15°",         flip=False, crop=False, rotate=True,  feature=False),
    "fcr":     dict(label="flip+crop+rotation",   flip=True,  crop=True,  rotate=True,  feature=False),
    "feataug": dict(label="feature-space aug",    flip=False, crop=False, rotate=False, feature=True),
}

# Which tuned hyperparameters each augmentation reuses (tuning is run for "none" and "fcr" only).
TUNE_AUG_OF = {"none": "none", "feataug": "none", "flip": "fcr", "crop": "fcr", "rotate": "fcr", "fcr": "fcr"}


@dataclass(frozen=True)
class RunConfig:
    regime: str
    n_per_class: int
    aug: str = "none"
    img_size: Optional[int] = None    # None = regime default (CNN 32, MobileNetV2 settings.img_size)
    stride: str = "imagenet"          # "cifar": MobileNetV2 with stride-1 stem/block 2 (for 32x32 inputs)

    def __post_init__(self):
        if self.regime not in REGIMES:
            raise ValueError(f"unknown regime {self.regime}")
        if self.aug not in AUGMENTATIONS:
            raise ValueError(f"unknown augmentation {self.aug}")
        if self.aug == "feataug" and REGIMES[self.regime]["trainable"] != "head":
            raise ValueError("feature-space augmentation is defined for the frozen regime only")
        if self.stride not in ("imagenet", "cifar"):
            raise ValueError(self.stride)

    @property
    def name(self) -> str:
        res = "" if self.img_size is None else f"_r{self.img_size}"
        st = "" if self.stride == "imagenet" else "_cs"
        return f"{self.regime}_n{self.n_per_class:04d}_{self.aug}{res}{st}"


@dataclass
class Settings:
    dataset: str = "CIFAR-10"
    seeds: Tuple[int, ...] = (1, 2, 3, 4, 5)
    groups: Tuple[str, ...] = ("core",)
    labels_per_class: Optional[Tuple[int, ...]] = None   # None = dataset default
    regimes: Optional[Tuple[str, ...]] = None            # None = every regime the group uses

    # --- validation (Major concern 5) ---
    val_mode: str = "scaled"      # "scaled": val = clip(ceil(val_frac*N), val_min, val_max) per class; "fixed": v3
    val_frac: float = 0.2
    val_min: int = 10
    val_max: int = 500

    # --- optimisation (Major concerns 3, 4) ---
    batch_size: int = 64
    lr: float = 1e-3              # fallback when no tuned value exists
    weight_decay: float = 0.0     # fallback when no tuned value exists
    backbone_lr_mult: float = 0.1
    min_steps: int = 2000         # never stop before this many optimizer steps
    max_steps: int = 60_000       # hard cap per run
    max_epochs: int = 300         # hard cap per run
    eval_interval_steps: int = 200  # evaluate about this often (at least once per epoch)
    patience: int = 10            # evaluations without val improvement before stopping
    lr_patience: int = 4          # evaluations without improvement before LR x lr_factor
    lr_factor: float = 0.2
    min_lr_reductions: int = 1    # the LR must have been reduced at least this often before stopping
    lpft_lp_fraction: float = 0.3 # LP-FT: share of min_steps spent on the linear probe phase
    use_tuned: bool = True        # read tuned_hparams.json if present
    feature_cache: bool = True    # cache frozen features when the input is not augmented (exact, much faster)

    # --- tuning grid (Major concern 4) ---
    tune_lrs: Tuple[float, ...] = (3e-4, 1e-3, 3e-3)
    tune_wds: Tuple[float, ...] = (0.0, 1e-4, 5e-2)
    tune_augs: Tuple[str, ...] = ("none", "fcr")
    tune_seed: int = 0

    # --- feature-space augmentation (frozen only; RQ3) ---
    feataug_scale: float = 0.2    # channel-wise multiplicative jitter: f * U(1-s, 1+s)
    feataug_noise: float = 0.1    # additive Gaussian noise, in units of each feature's running std

    # --- models ---
    img_size: int = 96            # default MobileNetV2 input size
    pretrained: bool = True       # False only in smoke tests
    shift_eval: bool = True       # CIFAR-10 runs: also score the 9 shared STL-10 classes (RQ5)

    deterministic: bool = True
    workers: int = 2
    eval_batch_size: int = 256

    # --- execution only (do not change results) ---
    shard_index: int = 0          # Kaggle T4 x2: run two processes, shard 0/2 on GPU 0 and 1/2 on GPU 1
    shard_count: int = 1
    deadline: Optional[float] = None  # unix time; stop cleanly (checkpoint, exit) once passed

    def __post_init__(self):
        if self.dataset not in DATASETS:
            raise ValueError(f"Unknown dataset {self.dataset}; choose from {list(DATASETS)}")
        unknown = set(self.groups) - set(GROUPS)
        if unknown:
            raise ValueError(f"Unknown groups {unknown}; choose from {list(GROUPS)}")
        if self.val_mode not in ("scaled", "fixed"):
            raise ValueError(self.val_mode)
        self.seeds, self.groups = tuple(self.seeds), tuple(self.groups)
        if self.labels_per_class is not None:
            self.labels_per_class = tuple(int(n) for n in self.labels_per_class)
        if self.regimes is not None:
            self.regimes = tuple(self.regimes)
            bad = set(self.regimes) - set(REGIMES)
            if bad:
                raise ValueError(f"Unknown regimes {bad}")

    @property
    def spec(self) -> dict:
        return DATASETS[self.dataset]

    @property
    def active_sizes(self) -> Tuple[int, ...]:
        return self.labels_per_class or self.spec["labels_per_class"]

    def val_per_class(self, n_per_class: int) -> int:
        if self.val_mode == "fixed":
            return self.spec["fixed_val_per_class"]
        return int(min(max(math.ceil(self.val_frac * n_per_class), self.val_min), self.val_max))

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------------------------
# Experiment groups. Each entry: (regimes, augmentations, sizes or None=all, extra RunConfig kwargs)
# ---------------------------------------------------------------------------------------------
_ALL = tuple(REGIMES)
_PRETRAINED = ("mnv2_frozen", "mnv2_partial", "mnv2_lpft", "mnv2_full")

GROUPS: Dict[str, List[dict]] = {
    # RQ1 + RQ2: every regime, with and without the v3 augmentation, at every size
    "core": [dict(regimes=_ALL, augs=("none", "fcr"))],
    # RQ3: one transform at a time, for each pretrained regime; feature-space aug for the frozen one
    "mechanism": [
        dict(regimes=_PRETRAINED, augs=("flip", "crop", "rotate"), sizes="mechanism"),
        dict(regimes=("mnv2_frozen",), augs=("feataug",), sizes="mechanism"),
    ],
    # RQ4: same architecture/parameters/tuning, varied resolution; run at two sizes to keep cost down
    "resolution": [
        dict(regimes=("simplecnn",), augs=("none", "fcr"), img_size=96, sizes="resolution"),
        dict(regimes=("mnv2_scratch", "mnv2_full"), augs=("none", "fcr"), img_size=32, stride="cifar",
             sizes="resolution"),
        dict(regimes=("mnv2_scratch", "mnv2_full"), augs=("none", "fcr"), img_size=224, sizes="resolution"),
    ],
}
RESOLUTION_SIZES = {"CIFAR-10": (50, 500), "STL-10": (50, 400)}
MECHANISM_SIZES = {"CIFAR-10": (10, 50, 500, 4500), "STL-10": (10, 50, 400)}
SUBSET_SIZES = {"resolution": RESOLUTION_SIZES, "mechanism": MECHANISM_SIZES}

# Smaller profile for limited compute: the minimum publishable paper (RQ2 + RQ3) from the review.
PROFILES = {
    "full": dict(groups=("core", "mechanism", "resolution")),
    "minimal": dict(groups=("core", "mechanism"),
                    regimes=("simplecnn", "mnv2_frozen", "mnv2_partial", "mnv2_full")),
}


def build_grid(settings: Settings) -> List[RunConfig]:
    grid, seen = [], set()
    for group in settings.groups:
        for block in GROUPS[group]:
            sizes = settings.active_sizes
            if block.get("sizes") in SUBSET_SIZES:
                wanted = SUBSET_SIZES[block["sizes"]][settings.dataset]
                # with --labels-per-class, keep only the subset sizes that were asked for
                sizes = tuple(n for n in wanted if n in settings.active_sizes) or wanted
            for regime in block["regimes"]:
                if settings.regimes is not None and regime not in settings.regimes:
                    continue
                for aug in block["augs"]:
                    for n in sizes:
                        cfg = RunConfig(regime, n, aug, block.get("img_size"), block.get("stride", "imagenet"))
                        if cfg.name not in seen:
                            seen.add(cfg.name)
                            grid.append(cfg)
    return grid


def shard(items, settings: Settings):
    """Stable round-robin split of the FULL list (not just the unfinished part), so each shard keeps the
    same runs across sessions and finds its own checkpoints again."""
    return [x for i, x in enumerate(items) if i % settings.shard_count == settings.shard_index]


def build_experiments(settings: Settings):
    return shard([(cfg, seed) for cfg in build_grid(settings) for seed in settings.seeds], settings)


def build_tuning_grid(settings: Settings, sharded=True) -> List[Tuple[RunConfig, float, float]]:
    regimes = settings.regimes or tuple(REGIMES)
    out = []
    for regime in regimes:
        for aug in settings.tune_augs:
            for n in settings.spec["tune_sizes"]:
                for lr in settings.tune_lrs:
                    for wd in settings.tune_wds:
                        out.append((RunConfig(regime, n, aug), lr, wd))
    return shard(out, settings) if sharded else out
