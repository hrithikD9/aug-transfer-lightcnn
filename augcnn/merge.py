"""Combine the outputs of several shards (e.g. one per Kaggle T4 GPU) into one result folder.

Shard folders stay where they are (each shard resumes from its own folder next session); the merged
folder is rebuilt from them every time, so it is safe to run `merge` as often as you like.
"""
from __future__ import annotations

import glob
import os
import shutil

import pandas as pd

from .config import Settings
from .train import log, make_paths
from .tuning import select_hparams, tuning_complete

CSV_KEYS = {"results.csv": ["run_id"], "tuning.csv": ["run_id"],
            "history.csv": ["run_id", "epoch"], "tuning_history.csv": ["run_id", "epoch"]}


def merge_shards(settings: Settings, shard_roots, merged_root):
    merged = make_paths(merged_root, settings.dataset)
    shards = [make_paths(r, settings.dataset) for r in shard_roots]
    counts = {}
    for name, keys in CSV_KEYS.items():
        parts = [pd.read_csv(os.path.join(s.results, name)) for s in shards
                 if os.path.exists(os.path.join(s.results, name))]
        if parts:
            df = pd.concat(parts, ignore_index=True).drop_duplicates(keys, keep="last")
            df.to_csv(os.path.join(merged.results, name), index=False)
            counts[name] = df.run_id.nunique()
    for s in shards:
        for f in glob.glob(os.path.join(s.preds, "*.npy")):
            shutil.copy2(f, merged.preds)
        for f in ("invariance.csv", "settings.json", "tuning_settings.json"):
            src = os.path.join(s.results, f)
            if os.path.exists(src):
                shutil.copy2(src, merged.results)
    # hyperparameters are picked only once every shard has finished its tuning runs
    if os.path.exists(merged.tuning_csv) and tuning_complete(merged, settings):
        table = select_hparams(merged)
        for s in shards:
            shutil.copy2(merged.tuned_json, s.tuned_json)
        log(f"tuning complete: {len(table)} settings -> {merged.tuned_json} (copied to every shard)")
    elif os.path.exists(merged.tuning_csv):
        log("tuning not complete yet: hyperparameters not selected")
    log(f"merged {len(shards)} shards -> {merged.root}: " + ", ".join(f"{k} {v} runs" for k, v in counts.items()))
    return merged
