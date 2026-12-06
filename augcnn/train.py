from __future__ import annotations

import copy
import json
import math
import os
import platform
import random
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset

from .config import CIFAR_ONLY_CLASS, REGIMES, RunConfig, Settings, build_experiments
from .data import make_loaders, shift_loader
from .models import MobileNetV2Classifier, build_model, build_optimizer
from .tuning import lookup_hparams

CODE_VERSION = "v4.0"


class DeadlineReached(Exception):
    """Raised after a checkpoint is saved once settings.deadline has passed; the run resumes next session."""


# ------------------------------------------------------------------ paths, logging, RNG
def make_paths(root: str, dataset: str) -> SimpleNamespace:
    ds = os.path.join(root, dataset.upper())
    p = SimpleNamespace(root=ds, ckpt=os.path.join(ds, "checkpoints"), results=os.path.join(ds, "results"),
                        preds=os.path.join(ds, "results", "preds"), figures=os.path.join(ds, "figures"),
                        tables=os.path.join(ds, "tables"), logs=os.path.join(ds, "logs"))
    for d in vars(p).values():
        os.makedirs(d, exist_ok=True)
    p.results_csv = os.path.join(p.results, "results.csv")
    p.history_csv = os.path.join(p.results, "history.csv")
    p.tuning_csv = os.path.join(p.results, "tuning.csv")
    p.tuning_history_csv = os.path.join(p.results, "tuning_history.csv")
    p.tuned_json = os.path.join(p.results, "tuned_hparams.json")
    p.invariance_csv = os.path.join(p.results, "invariance.csv")
    p.labels_npy = os.path.join(p.preds, "y_test.npy")
    p.log_file = os.path.join(p.logs, "benchmark_log.txt")
    return p


def log(msg, paths=None):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if paths is not None:
        try:
            with open(paths.log_file, "a") as f:
                f.write(line + "\n")
        except OSError:
            pass


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name(device):
    return torch.cuda.get_device_name(0) if device.type == "cuda" else f"{device.type}:{platform.processor() or 'cpu'}"


def set_seed(seed, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


def capture_rng(gen):
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, loader=gen.get_state())


def restore_rng(st, gen):
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"].cpu())
    gen.set_state(st["loader"].cpu())
    if st.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def atomic_write(path, writer):
    tmp = path + ".tmp"
    writer(tmp)
    os.replace(tmp, path)


def upsert_csv(path, new_df, key="run_id"):
    if os.path.exists(path):
        old = pd.read_csv(path)
        old = old[~old[key].isin(set(new_df[key]))]
        new_df = pd.concat([old, new_df], ignore_index=True)
    atomic_write(path, lambda p: new_df.to_csv(p, index=False))


def done_ids(csv_path):
    return set(pd.read_csv(csv_path)["run_id"]) if os.path.exists(csv_path) else set()


# ------------------------------------------------------------------ identities and checkpoints
def run_id_of(cfg: RunConfig, seed: int, dataset: str, lr=None, wd=None) -> str:
    rid = f"{dataset}_{cfg.name}_s{seed}"
    return rid if lr is None else f"{rid}_lr{lr:g}_wd{wd:g}"


PROTOCOL_KEYS = ("dataset", "batch_size", "backbone_lr_mult", "min_steps", "max_steps", "max_epochs",
                 "eval_interval_steps", "patience", "lr_patience", "lr_factor", "min_lr_reductions",
                 "lpft_lp_fraction", "val_mode", "val_frac", "val_min", "val_max", "img_size", "pretrained",
                 "feataug_scale", "feataug_noise", "deterministic", "feature_cache")


def fingerprint(cfg, seed, settings, lr, wd):
    fp = {k: getattr(settings, k) for k in PROTOCOL_KEYS}
    fp.update(cfg=cfg.name, seed=seed, lr=lr, wd=wd, code_version=CODE_VERSION)
    return fp


def ckpt_path(paths, run_id):
    return os.path.join(paths.ckpt, f"{run_id}.pt")


def load_checkpoint(paths, run_id, fp):
    f = ckpt_path(paths, run_id)
    if not os.path.exists(f):
        return None
    try:
        ck = torch.load(f, map_location="cpu", weights_only=False)
    except Exception:
        return None
    return ck if ck.get("fingerprint") == fp else None


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


# ------------------------------------------------------------------ train / evaluate
def train_epoch(model, loader, criterion, optimizer, device, cached=False):
    model.train(True)
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        out = model.forward_head(x) if cached else model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def predict(model, loader, device, cached=False):
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        x = x.to(device)
        logits.append((model.forward_head(x) if cached else model(x)).float().cpu())
        labels.append(y)
    return torch.cat(logits), torch.cat(labels)


def evaluate(model, loader, criterion, device, cached=False):
    logits, labels = predict(model, loader, device, cached)
    return criterion(logits, labels).item(), float((logits.argmax(1) == labels).float().mean())


@torch.no_grad()
def cache_features(model, loader, device):
    model.eval()
    feats, labels = [], []
    for x, y in loader:
        feats.append(model.forward_features(x.to(device)).cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def budget(n_train, settings, regime):
    bs = settings.batch_size
    spe = n_train // bs + (1 if n_train % bs > 1 else 0)   # matches the drop_last rule
    min_epochs = math.ceil(settings.min_steps / spe)
    lp_epochs = max(1, math.ceil(settings.lpft_lp_fraction * min_epochs)) if regime == "mnv2_lpft" else 0
    min_epochs += lp_epochs                                 # LP-FT: the fine-tuning phase also gets min_steps
    max_epochs = max(min_epochs, min(settings.max_epochs, math.ceil(settings.max_steps / spe)) + lp_epochs)
    eval_every = max(1, round(settings.eval_interval_steps / spe))
    return dict(steps_per_epoch=spe, min_epochs=min_epochs, max_epochs=max_epochs, eval_every=eval_every,
                lp_epochs=lp_epochs)


def _make_scheduler(optimizer, settings):
    return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=settings.lr_factor,
                                                      patience=settings.lr_patience)


def run_single_experiment(cfg: RunConfig, seed, split, settings: Settings, paths, device, *, mode="main",
                          hparams=None, shift=None, _interrupt_after_epoch=None):
    """Train one configuration and return its result row.

    mode="main": hyperparameters from tuned_hparams.json (or the fallback), evaluates on test (once) and on
                 the STL-10 shift set if given. mode="tune": hparams=(lr, wd); never touches the test set.
    """
    dataset = split["dataset_name"]
    if mode == "tune":
        lr, wd = hparams
        hp_source = "grid"
        run_id = run_id_of(cfg, seed, dataset, lr, wd)
        res_csv, hist_csv = paths.tuning_csv, paths.tuning_history_csv
    else:
        lr, wd, hp_source = hparams if hparams is not None else lookup_hparams(cfg, settings, paths)
        run_id = run_id_of(cfg, seed, dataset)
        res_csv, hist_csv = paths.results_csv, paths.history_csv

    set_seed(seed, settings.deterministic)
    loaders, gen, n_train, n_val = make_loaders(split, cfg, seed, settings, device)
    b = budget(n_train, settings, cfg.regime)
    fp = fingerprint(cfg, seed, settings, lr, wd)

    model = build_model(cfg, settings).to(device)
    criterion = nn.CrossEntropyLoss()
    is_mnv2 = isinstance(model, MobileNetV2Classifier)
    # exact speed-up: a backbone frozen for the whole run, fed un-augmented images, gives fixed features
    cached = (settings.feature_cache and is_mnv2 and REGIMES[cfg.regime]["trainable"] == "head"
              and cfg.aug in ("none", "feataug"))
    if cached:
        ftr, ytr = cache_features(model, loaders["train_eval"], device)
        fva, yva = cache_features(model, loaders["val"], device)
        bs = settings.batch_size
        train_loader = DataLoader(TensorDataset(ftr, ytr), batch_size=bs, shuffle=True, generator=gen,
                                  drop_last=(len(ytr) % bs == 1))
        train_eval_loader = DataLoader(TensorDataset(ftr, ytr), batch_size=settings.eval_batch_size)
        val_loader = DataLoader(TensorDataset(fva, yva), batch_size=settings.eval_batch_size)
    else:
        train_loader, train_eval_loader, val_loader = loaders["train"], loaders["train_eval"], loaders["val"]

    optimizer = build_optimizer(model, lr, wd, settings)
    scheduler = _make_scheduler(optimizer, settings)

    st = dict(history=[], best_val=-1.0, best_epoch=0, best_state=None, since_best=0, lr_reductions=0,
              phase_start=1, train_time=0.0, eval_time=0.0, n_resumes=0, stop_reason="max_epochs",
              stopped=False)
    start_epoch = 1
    ck = load_checkpoint(paths, run_id, fp)
    if ck is not None:
        if is_mnv2 and ck["phase"] == "ft":
            model.start_finetune()
            optimizer = build_optimizer(model, lr, wd, settings)
            scheduler = _make_scheduler(optimizer, settings)
        model.load_state_dict(ck["model_state"])
        optimizer.load_state_dict(ck["optimizer_state"])
        scheduler.load_state_dict(ck["scheduler_state"])
        st = ck["state"]
        st["n_resumes"] += 1
        start_epoch = ck["epoch"] + 1
        restore_rng(ck["rng"], gen)
        log(f"   resuming {run_id} from epoch {start_epoch}", paths)

    epoch = start_epoch - 1
    for epoch in range(start_epoch, b["max_epochs"] + 1):
        if st["stopped"]:
            epoch -= 1
            break
        _sync(device); t0 = time.perf_counter()
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device, cached)
        _sync(device); st["train_time"] += time.perf_counter() - t0

        switch = b["lp_epochs"] and epoch == b["lp_epochs"]
        if epoch % b["eval_every"] and epoch != b["max_epochs"] and not switch:
            continue
        t1 = time.perf_counter()
        va_loss, va_acc = evaluate(model, val_loader, criterion, device, cached)
        st["eval_time"] += time.perf_counter() - t1
        cur_lr = optimizer.param_groups[0]["lr"]
        st["history"].append(dict(run_id=run_id, epoch=epoch, step=epoch * b["steps_per_epoch"],
                                  phase=getattr(model, "phase", "main"), lr=cur_lr, train_loss=tr_loss,
                                  train_acc_aug=tr_acc, val_loss=va_loss, val_acc=va_acc))
        if va_acc > st["best_val"]:
            st.update(best_val=va_acc, best_epoch=epoch, since_best=0,
                      best_state=copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}))
        else:
            st["since_best"] += 1
        scheduler.step(va_acc)
        if optimizer.param_groups[0]["lr"] < cur_lr - 1e-12:
            st["lr_reductions"] += 1

        stop = False
        if switch:   # LP-FT: linear probe done; fine-tune everything from the best probe
            model.load_state_dict({k: v.to(device) for k, v in st["best_state"].items()})
            model.start_finetune()
            optimizer = build_optimizer(model, lr, wd, settings)
            scheduler = _make_scheduler(optimizer, settings)
            st.update(since_best=0, lr_reductions=0, phase_start=epoch + 1)
        elif (epoch >= b["min_epochs"] and st["since_best"] >= settings.patience
              and st["lr_reductions"] >= settings.min_lr_reductions):
            st["stop_reason"], st["stopped"], stop = "plateau", True, True

        torch_state = dict(model_state=model.state_dict(), optimizer_state=optimizer.state_dict(),
                           scheduler_state=scheduler.state_dict(), epoch=epoch, fingerprint=fp,
                           phase=getattr(model, "phase", "main"), state=st, rng=capture_rng(gen))
        atomic_write(ckpt_path(paths, run_id), lambda p: torch.save(torch_state, p))
        if _interrupt_after_epoch is not None and epoch >= _interrupt_after_epoch:
            raise KeyboardInterrupt(f"simulated interruption after epoch {epoch}")
        if settings.deadline is not None and time.time() > settings.deadline and not stop:
            raise DeadlineReached(f"{run_id}: checkpointed at epoch {epoch}")
        if stop:
            break

    # ---------------- final evaluation with the best-validation weights
    model.load_state_dict({k: v.to(device) for k, v in st["best_state"].items()})
    _, train_clean_acc = evaluate(model, train_eval_loader, criterion, device, cached)
    row = dict(
        run_id=run_id, dataset=dataset, config=cfg.name, regime=cfg.regime, regime_label=REGIMES[cfg.regime]["label"],
        depth=REGIMES[cfg.regime]["depth"], n_per_class=cfg.n_per_class, n_train=n_train, n_val=n_val,
        aug=cfg.aug, img_size=cfg.img_size or (32 if cfg.regime == "simplecnn" else settings.img_size),
        stride=cfg.stride, seed=seed, lr=lr, weight_decay=wd, hp_source=hp_source,
        epochs_run=epoch, steps_run=epoch * b["steps_per_epoch"], min_epochs=b["min_epochs"],
        max_epochs=b["max_epochs"], stop_reason=st["stop_reason"], lr_reductions=st["lr_reductions"],
        best_epoch=st["best_epoch"], val_acc_best=st["best_val"], train_acc_clean_best=train_clean_acc,
        generalization_gap_pp=(train_clean_acc - st["best_val"]) * 100, feature_cache=cached,
        train_time_s=st["train_time"], eval_time_s=st["eval_time"], n_resumes=st["n_resumes"],
        params_total=sum(p.numel() for p in model.parameters()),
        params_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        pretrained=bool(REGIMES[cfg.regime]["pretrained"] and settings.pretrained),
        device=device_name(device), torch_version=torch.__version__, code_version=CODE_VERSION,
    )
    if mode == "main":
        logits, labels = predict(model, loaders["test"], device)
        preds, labels = logits.argmax(1).numpy(), labels.numpy()
        prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
        row.update(test_accuracy=accuracy_score(labels, preds), precision_macro=prec, recall_macro=rec, f1_macro=f1)
        np.save(os.path.join(paths.preds, f"{run_id}.npy"), preds.astype(np.int8))
        if not os.path.exists(paths.labels_npy):
            np.save(paths.labels_npy, labels.astype(np.int8))
        if shift is not None:   # RQ5: CIFAR-10 model on the 9 shared STL-10 classes
            s_logits, s_labels = predict(model, shift, device)
            s_logits[:, CIFAR_ONLY_CLASS] = -float("inf")
            row.update(shift_accuracy=float((s_logits.argmax(1) == s_labels).float().mean()),
                       shift_n=len(s_labels))

    upsert_csv(hist_csv, pd.DataFrame(st["history"]))
    upsert_csv(res_csv, pd.DataFrame([row]))
    if os.path.exists(ckpt_path(paths, run_id)):
        os.remove(ckpt_path(paths, run_id))
    msg = f"test {row['test_accuracy']*100:.2f}%" if mode == "main" else f"val {st['best_val']*100:.2f}%"
    if "shift_accuracy" in row:
        msg += f" | STL shift {row['shift_accuracy']*100:.2f}%"
    log(f"done {run_id}: {msg} | {row['stop_reason']} at ep {epoch} ({row['steps_run']} steps, best ep "
        f"{st['best_epoch']}) | gap {row['generalization_gap_pp']:.1f}pp | {st['train_time']:.0f}s", paths)
    return row


# ------------------------------------------------------------------ drivers
def write_run_manifest(paths, settings, device, name="settings.json"):
    manifest = dict(settings=settings.to_dict(), code_version=CODE_VERSION, torch=torch.__version__,
                    python=platform.python_version(), device=device_name(device),
                    started=time.strftime("%Y-%m-%d %H:%M:%S"))
    atomic_write(os.path.join(paths.results, name),
                 lambda p: open(p, "w").write(json.dumps(manifest, indent=2, default=str)))


def execute_benchmark(split, settings: Settings, paths, device, experiments=None, shift_arrays=None,
                      extra_done=frozenset()):
    experiments = experiments if experiments is not None else build_experiments(settings)
    write_run_manifest(paths, settings, device)
    shift = None
    if shift_arrays is not None and settings.dataset == "CIFAR-10" and settings.shift_eval:
        shift = shift_loader(*shift_arrays, settings, device)
    if not os.path.exists(paths.tuned_json) and settings.use_tuned:
        log("WARNING: no tuned_hparams.json -> every run uses the fallback lr/weight decay. "
            "Run the `tune` command first (Major concern 4).", paths)
    done = done_ids(paths.results_csv) | set(extra_done)   # extra_done: finished in another shard's folder
    todo = [(c, s) for c, s in experiments if run_id_of(c, s, settings.dataset) not in done]
    log(f"{settings.dataset}: {len(experiments) - len(todo)}/{len(experiments)} runs already complete", paths)
    for i, (cfg, seed) in enumerate(todo, 1):
        if settings.deadline is not None and time.time() > settings.deadline:
            log(f"deadline reached: {len(todo) - i + 1} runs left for the next session", paths)
            return False
        log(f"[{i}/{len(todo)}] {run_id_of(cfg, seed, settings.dataset)}", paths)
        try:
            run_single_experiment(cfg, seed, split, settings, paths, device, shift=shift)
        except DeadlineReached as e:
            log(f"deadline reached during a run ({e}); it resumes next session", paths)
            return False
    return True
