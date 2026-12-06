#!/usr/bin/env python
"""AUG-CNN v4 command line.

Order of work for one dataset (each step is resumable; finished runs are skipped):
  python run_benchmark.py tune       --dataset CIFAR-10 --root ./outputs            # 1. LR x WD grid (validation only)
  python run_benchmark.py run        --dataset CIFAR-10 --root ./outputs --profile full   # 2. main runs
  python run_benchmark.py invariance --dataset CIFAR-10 --root ./outputs            # 3. RQ3 feature shifts (no training)
  python run_benchmark.py report     --dataset CIFAR-10 --root ./outputs            # 4. tables + figures
  python run_benchmark.py smoke      --root /tmp/smoke                              # offline pipeline check

Two GPUs (Kaggle T4 x2): run each command twice in parallel, with CUDA_VISIBLE_DEVICES=0 ... --shard 0/2
--root OUT/shard0 and CUDA_VISIBLE_DEVICES=1 ... --shard 1/2 --root OUT/shard1, then
  python run_benchmark.py merge --dataset CIFAR-10 --root OUT/merged --shard-roots OUT/shard0 OUT/shard1
"""
import argparse
import time

from augcnn.config import PROFILES, REGIMES, Settings
from augcnn.data import build_split, load_shift_set, load_split, make_synthetic, stl_shift_arrays
from augcnn.invariance import measure_invariance
from augcnn.merge import merge_shards
from augcnn.reporting import generate_report
from augcnn.train import done_ids, execute_benchmark, get_device, log, make_paths
from augcnn.tuning import run_tuning


def settings_from(a):
    prof = PROFILES[a.profile]
    kw = dict(dataset=a.dataset, seeds=tuple(a.seeds), workers=a.workers, min_steps=a.min_steps,
              max_steps=a.max_steps, val_mode=a.val_mode, shift_eval=not a.no_shift,
              groups=tuple(a.groups) if a.groups else prof["groups"],
              regimes=tuple(a.regimes) if a.regimes else prof.get("regimes"))
    if a.labels_per_class:
        kw["labels_per_class"] = tuple(a.labels_per_class)
    for k in ("tune_lrs", "tune_wds", "tune_augs"):
        if getattr(a, k):
            kw[k] = tuple(getattr(a, k))
    k, n = (int(v) for v in a.shard.split("/"))
    if not 0 <= k < n:
        raise SystemExit("--shard must look like 0/2 or 1/2")
    kw.update(shard_index=k, shard_count=n)
    if a.hours:
        kw["deadline"] = time.time() + a.hours * 3600
    return Settings(**kw)


def smoke(root):
    """Synthetic data, random-init MobileNetV2 at 32 px, tiny budgets: exercises every command."""
    import augcnn.config as C
    # shrink the design for a CPU: two tuning sizes, one resolution size, 48 px instead of 224 px
    C.DATASETS["CIFAR-10"] = dict(C.DATASETS["CIFAR-10"], tune_sizes=(10, 40))
    C.RESOLUTION_SIZES["CIFAR-10"] = (20,)
    C.MECHANISM_SIZES["CIFAR-10"] = (10, 40)
    C.GROUPS["resolution"][2] = dict(C.GROUPS["resolution"][2], img_size=48)
    s = Settings(dataset="CIFAR-10", seeds=(1, 2, 3), groups=("core", "mechanism", "resolution"),
                 labels_per_class=(10, 20, 40), pretrained=False, workers=0, img_size=32,
                 min_steps=20, max_steps=60, max_epochs=8, eval_interval_steps=1, patience=2, lr_patience=1,
                 tune_lrs=(1e-3, 3e-3), tune_wds=(0.0,), val_min=5)
    x_tr, y_tr, x_te, y_te = make_synthetic(n_train_per_class=70, n_test_per_class=20)
    split = build_split(x_tr, y_tr, x_te, y_te, "CIFAR-10", s.spec["class_names"])
    paths = make_paths(root.rstrip("/") + "/SYNTHETIC_SMOKE", s.dataset)
    device = get_device()
    run_tuning(split, s, paths, device)
    # a synthetic "STL-10 shift set": the same synthetic classes at 96 px, mapped like the real one
    sx, sy, _, _ = make_synthetic(n_train_per_class=10, n_test_per_class=1, size=96, seed=7)
    execute_benchmark(split, s, paths, device, shift_arrays=stl_shift_arrays(sx, sy))
    measure_invariance(split, s, device, n_per_class=10, draws=2).to_csv(paths.invariance_csv, index=False)
    generate_report(paths, s.dataset, synthetic=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["tune", "run", "invariance", "report", "merge", "smoke"])
    ap.add_argument("--dataset", default="CIFAR-10", choices=["CIFAR-10", "STL-10"])
    ap.add_argument("--root", default="./outputs")
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--profile", default="full", choices=list(PROFILES))
    ap.add_argument("--groups", nargs="+", default=None, help="override the profile's experiment groups")
    ap.add_argument("--regimes", nargs="+", default=None, choices=list(REGIMES))
    ap.add_argument("--labels-per-class", type=int, nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--val-mode", default="scaled", choices=["scaled", "fixed"])
    ap.add_argument("--min-steps", type=int, default=2000)
    ap.add_argument("--max-steps", type=int, default=60_000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-shift", action="store_true", help="skip the CIFAR-10 -> STL-10 evaluation")
    ap.add_argument("--shard", default="0/1", help="K/N: run every N-th job starting at K (one per GPU)")
    ap.add_argument("--hours", type=float, default=None,
                    help="stop cleanly after this many hours (checkpoint, exit); resume next session")
    ap.add_argument("--shard-roots", nargs="+", default=None, help="merge: the shard output folders")
    ap.add_argument("--skip-done-in", default=None,
                    help="also skip runs already finished in this (merged) output folder")
    ap.add_argument("--tune-lrs", type=float, nargs="+", default=None)
    ap.add_argument("--tune-wds", type=float, nargs="+", default=None)
    ap.add_argument("--tune-augs", nargs="+", default=None, choices=["none", "fcr"])
    a = ap.parse_args()

    if a.command == "smoke":
        smoke(a.root)
        return
    settings = settings_from(a)
    paths = make_paths(a.root, settings.dataset)
    if a.command == "report":
        generate_report(paths, settings.dataset)
        return
    if a.command == "merge":
        merge_shards(settings, a.shard_roots, a.root)
        return
    device = get_device()
    split = load_split(settings.dataset, a.data_dir)
    other = make_paths(a.skip_done_in, settings.dataset) if a.skip_done_in else None
    if a.command == "tune":
        run_tuning(split, settings, paths, device, extra_done=done_ids(other.tuning_csv) if other else set())
    elif a.command == "run":
        shift = None
        if settings.dataset == "CIFAR-10" and settings.shift_eval:
            log("loading the STL-10 test split for the CIFAR-10 -> STL-10 shift test (first time: ~2.6 GB download)")
            shift = load_shift_set(a.data_dir)
        finished = execute_benchmark(split, settings, paths, device, shift_arrays=shift,
                                     extra_done=done_ids(other.results_csv) if other else set())
        if finished and settings.shard_count == 1:
            generate_report(paths, settings.dataset)
    elif a.command == "invariance":
        measure_invariance(split, settings, device).to_csv(paths.invariance_csv, index=False)
        log(f"wrote {paths.invariance_csv}")


if __name__ == "__main__":
    main()
