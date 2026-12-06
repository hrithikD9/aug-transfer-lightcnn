import json
import os

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from augcnn.config import (CIFAR_ONLY_CLASS, STL_TO_CIFAR, RunConfig, Settings, build_grid,
                           build_tuning_grid)
from augcnn.data import build_split, build_transforms, make_synthetic, partition, stl_shift_arrays
from augcnn.models import FeatureAugment, MobileNetV2Classifier, SimpleCNN, build_optimizer
from augcnn.stats import (augmentation_interaction, fit_curve, holm, learning_curves, paired_summary,
                          run_hypothesis_tests)
from augcnn.train import budget, make_paths, run_single_experiment
from augcnn.tuning import lookup_hparams, select_hparams

CLASSES = Settings().spec["class_names"]


@pytest.fixture(scope="module")
def split():
    return build_split(*make_synthetic(70, 20), "CIFAR-10", CLASSES)


def tiny(**kw):
    base = dict(seeds=(1,), labels_per_class=(20, 40), min_steps=0, max_steps=40, max_epochs=6,
                eval_interval_steps=1, patience=3, lr_patience=1, pretrained=False, workers=0, img_size=32,
                val_min=5, use_tuned=False)
    base.update(kw)
    return Settings(**base)


# ------------------------------------------------------------------ data
def test_validation_scales_with_n():
    s = Settings()
    assert [s.val_per_class(n) for n in (5, 50, 500, 4500)] == [10, 10, 100, 500]
    st = Settings(dataset="STL-10")
    assert st.val_per_class(400) == 80 and 400 + 80 <= 500
    assert Settings(val_mode="fixed").val_per_class(5) == 500


def test_partition_disjoint_balanced_nested(split):
    s = tiny()
    for seed in (1, 2):
        tr_s, va_s = partition(split, 20, seed, s)
        tr_b, va_b = partition(split, 40, seed, s)
        assert len(np.intersect1d(tr_b, va_b)) == 0
        assert set(tr_s) <= set(tr_b) and set(va_s) <= set(va_b)          # nested in n
        assert len(set(np.bincount(split["y_train"][tr_b]))) == 1           # class-balanced
        assert len(va_b) == 10 * s.val_per_class(40)
    assert not np.array_equal(partition(split, 20, 1, s)[0], partition(split, 20, 2, s)[0])
    with pytest.raises(ValueError):
        partition(split, 69, 1, s)       # 69 + 14 > 70 images per class


def test_fixed_validation_mode(split):
    s = tiny(val_mode="fixed")
    s.spec  # noqa
    import augcnn.config as C
    old = C.DATASETS["CIFAR-10"]["fixed_val_per_class"]
    C.DATASETS["CIFAR-10"]["fixed_val_per_class"] = 20
    try:
        va1, va2 = partition(split, 10, 1, s)[1], partition(split, 30, 3, s)[1]
        assert np.array_equal(np.sort(va1), np.sort(va2))                  # same val for every run
    finally:
        C.DATASETS["CIFAR-10"]["fixed_val_per_class"] = old


def test_transforms_per_policy():
    for aug, n_ops in (("none", 0), ("feataug", 0), ("flip", 1), ("crop", 1), ("rotate", 1), ("fcr", 3)):
        train_tf, _ = build_transforms("CIFAR-10", aug)
        ops = getattr(train_tf, "transforms", [])
        assert len(ops) == (n_ops + 1 if n_ops else 0), aug


def test_stl_shift_arrays_map_and_resize():
    x = np.random.RandomState(0).randint(0, 255, (20, 96, 96, 3), dtype=np.uint8)
    y = np.arange(20) % 10
    xs, ys = stl_shift_arrays(x, y)
    assert xs.shape == (18, 32, 32, 3)                         # the two "monkey" images are dropped
    assert CIFAR_ONLY_CLASS not in set(ys)
    assert set(ys) == set(STL_TO_CIFAR.values())


# ------------------------------------------------------------------ grid
def test_grid_sizes_and_unique_names():
    s = Settings(groups=("core", "mechanism", "resolution"))
    grid = build_grid(s)
    n_sizes = len(s.active_sizes)
    core = 6 * 2 * n_sizes
    mech = (4 * 3 + 1) * 4                                     # 4 mechanism sizes on CIFAR-10
    res = (2 + 2 * 2 + 2 * 2) * 2
    assert len(grid) == core + mech + res
    assert len({c.name for c in grid}) == len(grid)
    assert len(build_tuning_grid(s)) == 6 * 2 * 3 * 3 * 3
    with pytest.raises(ValueError):
        RunConfig("mnv2_full", 10, "feataug")                  # feature-space aug only with a frozen backbone


def test_minimal_profile_and_stl_sizes():
    from augcnn.config import PROFILES
    s = Settings(dataset="STL-10", **PROFILES["minimal"])
    assert {c.regime for c in build_grid(s)} == {"simplecnn", "mnv2_frozen", "mnv2_partial", "mnv2_full"}
    assert max(s.active_sizes) == 400


# ------------------------------------------------------------------ models
def test_simplecnn_constant_params_and_v3_equivalence():
    m = SimpleCNN()
    assert sum(p.numel() for p in m.parameters()) == 60_362
    assert sum(p.numel() for p in SimpleCNN(img_size=96).parameters()) == 60_362
    x = torch.rand(2, 3, 32, 32)
    h = m.norm(x)
    h = m.pool(F.relu(m.conv1(h)))
    h = m.pool(F.relu(m.conv2(h)))
    assert torch.allclose(m(x), m.fc(torch.flatten(h, 1)))    # v3 network at 32 px
    assert SimpleCNN(img_size=96)(torch.rand(2, 3, 32, 32)).shape == (2, 10)


@pytest.mark.parametrize("mode", ["head", "last2", "all", "lpft"])
def test_mobilenet_regimes(mode):
    m = MobileNetV2Classifier(mode, pretrained=False)
    total = sum(p.numel() for p in m.parameters())
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    if mode in ("head", "lpft"):
        assert trainable == 12_810
    if mode == "last2":
        assert 12_810 < trainable < total
    if mode == "all":
        assert trainable == total
    m.train()
    assert all(not b.training for b in m.features[: m.frozen_upto])
    if mode == "lpft":
        m.start_finetune()
        assert sum(p.numel() for p in m.parameters() if p.requires_grad) == total
        m.train()
        assert all(b.training for b in m.features)


def test_cifar_stride_keeps_more_spatial_detail():
    stock = MobileNetV2Classifier("all", pretrained=False, img_size=32)
    cifar = MobileNetV2Classifier("all", pretrained=False, img_size=32, stride="cifar")
    x = torch.rand(2, 3, 32, 32)
    stock.eval(), cifar.eval()
    assert stock.features(x).shape[-1] == 1 and cifar.features(x).shape[-1] == 4
    assert sum(p.numel() for p in stock.parameters()) == sum(p.numel() for p in cifar.parameters())


def test_frozen_backbone_unchanged_with_weight_decay():
    m = MobileNetV2Classifier("head", pretrained=False)
    before = {k: v.clone() for k, v in m.features.state_dict().items()}
    opt = build_optimizer(m, 1e-2, 5e-2, tiny())
    F.cross_entropy(m(torch.rand(4, 3, 32, 32)), torch.tensor([0, 1, 2, 3])).backward()
    opt.step()
    for k, v in m.features.state_dict().items():
        assert torch.equal(v, before[k]), k


def test_feature_augment_only_in_training():
    fa = FeatureAugment(0.2, 0.1)
    f = torch.rand(8, 1280)
    assert torch.equal(fa.eval()(f), f)
    assert not torch.equal(fa.train()(f), f)


# ------------------------------------------------------------------ training
def test_budget_rules():
    s = Settings()
    b = budget(450, s, "simplecnn")                 # 8 steps/epoch
    assert b["steps_per_epoch"] == 8 and b["min_epochs"] == 250 and b["max_epochs"] == 300
    assert b["eval_every"] == 25
    b = budget(45000, s, "mnv2_full")               # 704 steps/epoch
    assert b["min_epochs"] == 3 and b["eval_every"] == 1 and b["max_epochs"] == 86
    lp = budget(450, s, "mnv2_lpft")
    assert lp["lp_epochs"] == 75 and lp["min_epochs"] == 325


def test_resume_is_bit_exact(split, tmp_path):
    s = tiny()
    cfg, dev = RunConfig("simplecnn", 40, "fcr"), torch.device("cpu")
    ref = run_single_experiment(cfg, 1, split, s, make_paths(str(tmp_path / "a"), "CIFAR-10"), dev)
    pb = make_paths(str(tmp_path / "b"), "CIFAR-10")
    with pytest.raises(KeyboardInterrupt):
        run_single_experiment(cfg, 1, split, s, pb, dev, _interrupt_after_epoch=2)
    resumed = run_single_experiment(cfg, 1, split, s, pb, dev)
    assert resumed["n_resumes"] == 1
    for k in ("test_accuracy", "val_acc_best", "best_epoch", "epochs_run", "train_acc_clean_best"):
        assert ref[k] == resumed[k], k


def test_lpft_switches_phase_and_resumes(split, tmp_path):
    s = tiny(min_steps=12, max_epochs=10, lpft_lp_fraction=0.5)
    cfg, dev = RunConfig("mnv2_lpft", 20, "none"), torch.device("cpu")
    ref = run_single_experiment(cfg, 1, split, s, make_paths(str(tmp_path / "a"), "CIFAR-10"), dev)
    hist = pd.read_csv(tmp_path / "a/CIFAR-10/results/history.csv")
    assert {"lp", "ft"} <= set(hist.phase)
    pb = make_paths(str(tmp_path / "b"), "CIFAR-10")
    lp_epochs = budget(200, s, "mnv2_lpft")["lp_epochs"]
    with pytest.raises(KeyboardInterrupt):
        run_single_experiment(cfg, 1, split, s, pb, dev, _interrupt_after_epoch=lp_epochs + 1)
    resumed = run_single_experiment(cfg, 1, split, s, pb, dev)
    assert ref["test_accuracy"] == resumed["test_accuracy"] and ref["epochs_run"] == resumed["epochs_run"]


def test_feature_cache_matches_uncached(split, tmp_path):
    cfg, dev = RunConfig("mnv2_frozen", 40, "none"), torch.device("cpu")
    a = run_single_experiment(cfg, 1, split, tiny(), make_paths(str(tmp_path / "a"), "CIFAR-10"), dev)
    b = run_single_experiment(cfg, 1, split, tiny(feature_cache=False), make_paths(str(tmp_path / "b"), "CIFAR-10"), dev)
    assert a["feature_cache"] and not b["feature_cache"]
    pa = np.load(tmp_path / "a/CIFAR-10/results/preds" / f"{a['run_id']}.npy")
    pb = np.load(tmp_path / "b/CIFAR-10/results/preds" / f"{b['run_id']}.npy")
    assert (pa == pb).mean() > 0.97


def test_shift_evaluation_masks_frog(split, tmp_path):
    from augcnn.data import shift_loader
    sx, sy, _, _ = make_synthetic(5, 1, size=96, seed=3)
    s = tiny()
    loader = shift_loader(*stl_shift_arrays(sx, sy), s, torch.device("cpu"))
    row = run_single_experiment(RunConfig("simplecnn", 20, "none"), 1, split, s,
                                make_paths(str(tmp_path), "CIFAR-10"), torch.device("cpu"), shift=loader)
    assert row["shift_n"] == 45 and 0 <= row["shift_accuracy"] <= 1


def test_mobilenet_learns_in_pipeline(split, tmp_path):
    s = tiny(min_steps=60, max_steps=120, max_epochs=20, patience=20)
    row = run_single_experiment(RunConfig("mnv2_scratch", 40, "none", img_size=32, stride="cifar"), 1, split, s,
                                make_paths(str(tmp_path), "CIFAR-10"), torch.device("cpu"))
    assert row["test_accuracy"] > 0.3  # chance = 0.1


def test_tuning_never_touches_test_and_lookup_is_nearest(split, tmp_path):
    s = tiny()
    paths = make_paths(str(tmp_path), "CIFAR-10")
    for lr in (1e-3, 3e-3):
        row = run_single_experiment(RunConfig("simplecnn", 20, "none"), 0, split, s, paths, torch.device("cpu"),
                                    mode="tune", hparams=(lr, 0.0))
        assert "test_accuracy" not in row
    assert not list((tmp_path / "CIFAR-10/results/preds").glob("*.npy"))
    table = select_hparams(paths)
    assert list(table) == ["simplecnn|none|20"]
    s2 = tiny(use_tuned=True)
    lr, wd, src = lookup_hparams(RunConfig("simplecnn", 400, "feataug" if False else "none"), s2, paths)
    assert src == "tuned@none/n20" and lr == table["simplecnn|none|20"]["lr"]
    assert lookup_hparams(RunConfig("simplecnn", 20, "crop"), s2, paths)[2] == "fallback"   # no fcr tuning
    json.load(open(paths.tuned_json))


# ------------------------------------------------------------------ statistics
def test_holm_matches_reference():
    assert np.allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])


def test_paired_summary():
    r = paired_summary(np.array([0.80, 0.82, 0.81]), np.array([0.70, 0.73, 0.70]))
    assert np.isclose(r["mean_diff_pp"], 10.0)
    assert r["ci95_low_pp"] < 10 < r["ci95_high_pp"]
    assert np.isnan(r["p_wilcoxon"])


def _fake_results(effect):
    rows = []
    for regime, sign in (("simplecnn", 1), ("mnv2_frozen", -1)):
        for n in (10, 100, 1000):
            for seed in (1, 2, 3, 4):
                base = 0.9 - 0.6 * n ** -0.4 + 0.002 * seed
                for aug in ("none", "fcr"):
                    eff = sign * effect(n) if aug == "fcr" else 0.0
                    rows.append(dict(config=f"{regime}_n{n:04d}_{aug}", regime=regime, aug=aug, n_per_class=n,
                                     seed=seed, test_accuracy=base + eff + 0.001 * ((seed * 7 + n) % 3)))
    return pd.DataFrame(rows)


def test_interaction_detects_regime_by_size():
    df = _fake_results(lambda n: 0.05 if n == 10 else 0.01)
    t = augmentation_interaction(df).set_index("term")
    assert t.loc["C(regime):C(n)", "p"] < 0.01 and t.loc["C(regime)", "p"] < 0.01
    tests = run_hypothesis_tests(df)
    rq2 = tests[tests.family == "RQ2 augmentation x regime"]
    assert len(rq2) == 6 and (rq2[rq2.comparison.str.startswith("mnv2_frozen")].mean_diff_pp < 0).all()


def test_learning_curve_fit_and_crossover():
    n = np.array([5, 10, 25, 50, 100, 250, 500], float)
    p = fit_curve(n, 1 - (0.8 * n ** -0.5 + 0.1))
    assert np.allclose(p, [0.8, 0.5, 0.1], atol=0.02)
    rows = []
    for seed in (1, 2, 3):
        for ni in n:
            for regime, acc in (("a", 1 - (0.3 * ni ** -0.1 + 0.15)), ("b", 1 - (1.2 * ni ** -0.6 + 0.05))):
                rows.append(dict(config=f"{regime}_n{int(ni):04d}_none", seed=seed, n_per_class=int(ni),
                                 test_accuracy=acc + 0.002 * seed))
    fits, cross = learning_curves(pd.DataFrame(rows), n_boot=20)
    assert len(fits) == 2
    c = cross.iloc[0]
    assert 5 < c.crossover_n_per_class < 500 and c.boot_share_with_crossover > 0.9


# ------------------------------------------------------------------ Kaggle execution: shards, deadline, merge
def test_shards_partition_the_work():
    full = Settings(groups=("core", "mechanism"))
    a, b = Settings(groups=("core", "mechanism"), shard_index=0, shard_count=2), \
        Settings(groups=("core", "mechanism"), shard_index=1, shard_count=2)
    from augcnn.config import build_experiments
    ea, eb, ef = build_experiments(a), build_experiments(b), build_experiments(full)
    assert not set(ea) & set(eb) and set(ea) | set(eb) == set(ef) and abs(len(ea) - len(eb)) <= 1
    assert len(build_tuning_grid(a)) + len(build_tuning_grid(b)) == len(build_tuning_grid(full))


def test_deadline_checkpoints_then_resumes_identically(split, tmp_path):
    import time
    from augcnn.train import execute_benchmark
    exp = [(RunConfig("simplecnn", 20, "fcr"), 1)]
    ref = make_paths(str(tmp_path / "ref"), "CIFAR-10")
    assert execute_benchmark(split, tiny(), ref, torch.device("cpu"), experiments=exp)
    from augcnn.train import DeadlineReached
    p = make_paths(str(tmp_path / "dl"), "CIFAR-10")
    past = tiny(deadline=time.time() - 1)
    # the driver starts nothing new once the deadline has passed ...
    assert execute_benchmark(split, past, p, torch.device("cpu"), experiments=exp) is False
    # ... and a run already in progress checkpoints and stops at its next evaluation
    with pytest.raises(DeadlineReached):
        run_single_experiment(*exp[0], split, past, p, torch.device("cpu"))
    assert list((tmp_path / "dl/CIFAR-10/checkpoints").glob("*.pt"))        # nothing lost
    assert execute_benchmark(split, tiny(), p, torch.device("cpu"), experiments=exp)
    a, b = pd.read_csv(ref.results_csv).iloc[0], pd.read_csv(p.results_csv).iloc[0]
    assert a.test_accuracy == b.test_accuracy and b.n_resumes == 1


def test_merge_selects_hparams_only_when_all_shards_tuned(split, tmp_path):
    from augcnn.merge import merge_shards
    from augcnn.tuning import run_tuning
    roots = [str(tmp_path / f"shard{k}") for k in (0, 1)]
    kw = dict(regimes=("simplecnn",), tune_augs=("none",), tune_lrs=(1e-3, 3e-3), tune_wds=(0.0,))
    import augcnn.config as C
    old = C.DATASETS["CIFAR-10"]["tune_sizes"]
    C.DATASETS["CIFAR-10"]["tune_sizes"] = (20,)
    try:
        s0 = tiny(shard_index=0, shard_count=2, **kw)
        assert run_tuning(split, s0, make_paths(roots[0], "CIFAR-10"), torch.device("cpu")) is None
        merged = merge_shards(tiny(**kw), roots, str(tmp_path / "merged"))
        assert not os.path.exists(merged.tuned_json)                            # shard 1 still missing
        s1 = tiny(shard_index=1, shard_count=2, **kw)
        run_tuning(split, s1, make_paths(roots[1], "CIFAR-10"), torch.device("cpu"))
        merged = merge_shards(tiny(**kw), roots, str(tmp_path / "merged"))
        assert os.path.exists(merged.tuned_json)
        assert all(os.path.exists(make_paths(r, "CIFAR-10").tuned_json) for r in roots)
    finally:
        C.DATASETS["CIFAR-10"]["tune_sizes"] = old
