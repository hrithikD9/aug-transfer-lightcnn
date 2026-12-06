"""Hyperparameter tuning on the validation split only (Major concern 4: untuned baselines).

For every regime x augmentation ("none", "fcr") x tuning size, a grid of learning rate x weight decay is
trained with seed `tune_seed` (default 0, which no main run uses). The best validation accuracy picks the
values; main runs use the values tuned at the nearest size in log space ("reuse in between").
Single-transform policies reuse the "fcr" values; feature-space augmentation reuses "none".
The test set is never touched during tuning.
"""
from __future__ import annotations

import json
import math
import os

import pandas as pd

from .config import TUNE_AUG_OF, RunConfig, Settings, build_tuning_grid


def _key(regime, aug, n):
    return f"{regime}|{aug}|{n}"


def select_hparams(paths) -> dict:
    """Pick the best (lr, wd) per regime/aug/size from tuning.csv and write tuned_hparams.json."""
    df = pd.read_csv(paths.tuning_csv)
    out = {}
    for (regime, aug, n), g in df.groupby(["regime", "aug", "n_per_class"]):
        # ties -> the smaller weight decay, then the smaller learning rate (more conservative)
        best = g.sort_values(["val_acc_best", "weight_decay", "lr"], ascending=[False, True, True]).iloc[0]
        out[_key(regime, aug, int(n))] = dict(lr=float(best.lr), weight_decay=float(best.weight_decay),
                                              val_acc=float(best.val_acc_best), grid_size=len(g))
    with open(paths.tuned_json, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    return out


def lookup_hparams(cfg: RunConfig, settings: Settings, paths):
    """(lr, weight_decay, source) for a main run."""
    if settings.use_tuned and os.path.exists(paths.tuned_json):
        table = json.load(open(paths.tuned_json))
        aug = TUNE_AUG_OF[cfg.aug]
        sizes = sorted({int(k.split("|")[2]) for k in table if k.startswith(f"{cfg.regime}|{aug}|")})
        if sizes:
            n = min(sizes, key=lambda s: abs(math.log(s) - math.log(cfg.n_per_class)))
            hp = table[_key(cfg.regime, aug, n)]
            return hp["lr"], hp["weight_decay"], f"tuned@{aug}/n{n}"
    return settings.lr, settings.weight_decay, "fallback"


def run_tuning(split, settings: Settings, paths, device, extra_done=frozenset()):
    from .train import done_ids, log, run_id_of, run_single_experiment, write_run_manifest

    grid = build_tuning_grid(settings)
    write_run_manifest(paths, settings, device, name="tuning_settings.json")
    done = done_ids(paths.tuning_csv) | set(extra_done)
    todo = [(c, lr, wd) for c, lr, wd in grid
            if run_id_of(c, settings.tune_seed, settings.dataset, lr, wd) not in done]
    log(f"tuning {settings.dataset}: {len(grid) - len(todo)}/{len(grid)} grid runs already complete", paths)
    import time
    from .train import DeadlineReached
    for i, (cfg, lr, wd) in enumerate(todo, 1):
        if settings.deadline is not None and time.time() > settings.deadline:
            log(f"deadline reached: {len(todo) - i + 1} tuning runs left for the next session", paths)
            return None
        log(f"[tune {i}/{len(todo)}] {cfg.name} lr={lr:g} wd={wd:g}", paths)
        try:
            run_single_experiment(cfg, settings.tune_seed, split, settings, paths, device, mode="tune",
                                  hparams=(lr, wd))
        except DeadlineReached as e:
            log(f"deadline reached during a tuning run ({e}); it resumes next session", paths)
            return None
    if settings.shard_count > 1:
        log("shard finished its tuning runs; run `merge` to pick the hyperparameters from all shards", paths)
        return None
    table = select_hparams(paths)
    log(f"wrote {len(table)} tuned settings -> {paths.tuned_json}", paths)
    return table


def tuning_complete(paths, settings: Settings) -> bool:
    from .train import done_ids, run_id_of
    done = done_ids(paths.tuning_csv)
    return all(run_id_of(c, settings.tune_seed, settings.dataset, lr, wd) in done
               for c, lr, wd in build_tuning_grid(settings, sharded=False))
