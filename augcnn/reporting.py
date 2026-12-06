from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sstats
from sklearn.metrics import classification_report

from .config import AUGMENTATIONS, DATASETS, REGIMES
from .stats import (add_variant, augmentation_interaction, invariance_correlation, learning_curves,
                    run_hypothesis_tests)

# colour per regime, ordered by adaptation depth (scratch models in grey/blue)
REGIME_STYLE = {
    "simplecnn":    dict(color="#2a78d6", marker="o"),
    "mnv2_scratch": dict(color="#8a8984", marker="D"),
    "mnv2_frozen":  dict(color="#eb6834", marker="s"),
    "mnv2_partial": dict(color="#eda100", marker="^"),
    "mnv2_lpft":    dict(color="#9b59b6", marker="v"),
    "mnv2_full":    dict(color="#1baf7a", marker="P"),
}
TRANSFORM_STYLE = {"flip": "#2a78d6", "crop": "#1baf7a", "rotate": "#eb6834", "fcr": "#52514e", "feataug": "#9b59b6"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e4e3df", "grid.linewidth": 0.6, "axes.edgecolor": "#8a8984",
    "lines.linewidth": 1.8, "lines.markersize": 5, "savefig.dpi": 300, "figure.dpi": 110,
})


def _ci(x):
    x = np.asarray(x, float)
    return 0.0 if len(x) < 2 else sstats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def _save(fig, paths, name, synthetic):
    if synthetic:
        fig.text(0.5, 0.5, "SMOKE TEST — SYNTHETIC DATA — NOT RESULTS", ha="center", va="center",
                 fontsize=16, color="red", alpha=0.25, rotation=20, transform=fig.transFigure)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(paths.figures, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def _logx(ax, sizes):
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes], fontsize=7)
    ax.minorticks_off()
    ax.set_xlabel("Labelled training images per class (log scale)")


# ------------------------------------------------------------------ tables
def summary_table(df):
    metrics = [m for m in ("test_accuracy", "shift_accuracy", "f1_macro", "val_acc_best", "generalization_gap_pp",
                           "epochs_run", "best_epoch", "train_time_s") if m in df.columns]
    g = df.groupby(["variant", "regime", "aug", "img_size", "stride", "n_per_class"])
    s = g[metrics].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s["n_seeds"] = g.size()
    s["hp_source"] = g.hp_source.agg(lambda x: ";".join(sorted(set(x))))
    s["share_stopped_on_plateau"] = g.stop_reason.agg(lambda x: float((x == "plateau").mean()))
    s["devices"] = g.device.agg(lambda x: ";".join(sorted(set(x))))
    return s.reset_index()


def latex_summary(s, metric="test_accuracy"):
    core = s[s.variant.str.fullmatch(r"[a-z0-9_]+_(none|fcr)")]
    sizes = sorted(core.n_per_class.unique())
    rows = []
    for v, g in core.groupby("variant", sort=False):
        g = g.set_index("n_per_class")
        cells = [f"{g.loc[n, metric + '_mean']*100:.1f} $\\pm$ {g.loc[n, metric + '_std']*100:.1f}"
                 if n in g.index and not np.isnan(g.loc[n, metric + "_mean"]) else "--" for n in sizes]
        r, a = v.rsplit("_", 1)
        rows.append(f"{REGIMES[r]['label']} ({AUGMENTATIONS[a]['label']}) & " + " & ".join(cells) + r" \\")
    return (f"% {metric} (%), mean $\\pm$ SD over seeds. Columns: labelled images per class. Auto-generated.\n"
            "\\begin{tabular}{l" + "c" * len(sizes) + "}\n\\toprule\n"
            f"Configuration & {' & '.join(map(str, sizes))} \\\\\n\\midrule\n" + "\n".join(rows)
            + "\n\\bottomrule\n\\end{tabular}\n")


def per_class_reports(df, paths, class_names):
    y = np.load(paths.labels_npy)
    out = []
    for r in df.itertuples():
        f = os.path.join(paths.preds, f"{r.run_id}.npy")
        if not os.path.exists(f):
            continue
        rep = classification_report(y, np.load(f), labels=range(len(class_names)), target_names=class_names,
                                    output_dict=True, zero_division=0)
        for c in class_names:
            out.append(dict(variant=r.variant, n_per_class=r.n_per_class, seed=r.seed, cls=c,
                            **{k: rep[c][k] for k in ("precision", "recall", "f1-score")}))
    pc = pd.DataFrame(out)
    if pc.empty:
        return pc
    return pc.groupby(["variant", "n_per_class", "cls"])[["precision", "recall", "f1-score"]].agg(["mean", "std"]).reset_index()


# ------------------------------------------------------------------ figures
def fig_accuracy_vs_size(df, paths, ds, synthetic, metric="test_accuracy", name="fig1_accuracy_vs_size"):
    if metric not in df.columns or df[metric].isna().all():
        return
    sizes = sorted(df.n_per_class.unique())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
    for ax, aug in zip(axes, ("none", "fcr")):
        for regime, st in REGIME_STYLE.items():
            g = df[df.variant == f"{regime}_{aug}"].groupby("n_per_class")[metric]
            if not len(g):
                continue
            ax.errorbar(g.mean().index, g.mean() * 100, yerr=g.agg(_ci) * 100, capsize=2.5,
                        label=REGIMES[regime]["label"], **st)
        _logx(ax, sizes)
        ax.set_title(f"{AUGMENTATIONS[aug]['label']}")
    label = "Test accuracy (%)" if metric == "test_accuracy" else "STL-10 shift accuracy (%, 9 classes)"
    axes[0].set_ylabel(label)
    axes[1].legend(frameon=False, loc="lower right")
    fig.suptitle(f"{ds}: {label.split(' (')[0].lower()} vs. labelled data per class (mean ± 95% CI, "
                 f"n={df.seed.nunique()} seeds)")
    _save(fig, paths, name, synthetic)


def fig_aug_effect_by_regime(tests, df, paths, ds, synthetic, metric="test_accuracy", name="fig2_aug_effect_by_regime"):
    fam = "RQ2 augmentation x regime" if metric == "test_accuracy" else "RQ5 shift: augmentation"
    t = tests[tests.family == fam] if not tests.empty else tests
    if t.empty:
        return
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for regime, st in REGIME_STYLE.items():
        g = t[t.comparison.str.startswith(f"{regime}:")].sort_values("n_per_class")
        if g.empty:
            continue
        ax.errorbar(g.n_per_class, g.mean_diff_pp, yerr=[g.mean_diff_pp - g.ci95_low_pp, g.ci95_high_pp - g.mean_diff_pp],
                    capsize=2.5, label=REGIMES[regime]["label"], **st)
        for x, y, sig in zip(g.n_per_class, g.ci95_high_pp, g.significant_holm):
            if sig:
                ax.annotate("*", (x, y), ha="center", va="bottom", fontsize=10, color=st["color"])
    ax.axhline(0, color="#52514e", lw=0.9)
    _logx(ax, sorted(df.n_per_class.unique()))
    ax.set_ylabel("Augmentation effect: flip+crop+rot − none (pp)")
    where = "test" if metric == "test_accuracy" else "STL-10 shift"
    ax.set_title(f"{ds}: augmentation effect by adaptation regime ({where}; paired, 95% CI; * Holm p<0.05)", fontsize=9)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    _save(fig, paths, name, synthetic)


def fig_transform_effects(tests, df, paths, ds, synthetic):
    t = tests[tests.family == "RQ3 transforms"] if not tests.empty else tests
    if t.empty:
        return
    regimes = [r for r in ("mnv2_frozen", "mnv2_partial", "mnv2_lpft", "mnv2_full")
               if t.comparison.str.startswith(f"{r}:").any()]
    fig, axes = plt.subplots(1, len(regimes), figsize=(3.2 * len(regimes), 3.4), sharey=True, squeeze=False)
    for ax, regime in zip(axes[0], regimes):
        for tr, col in TRANSFORM_STYLE.items():
            g = t[t.comparison == f"{regime}: {tr} - none"].sort_values("n_per_class")
            if g.empty:
                continue
            ax.errorbar(g.n_per_class, g.mean_diff_pp,
                        yerr=[g.mean_diff_pp - g.ci95_low_pp, g.ci95_high_pp - g.mean_diff_pp],
                        color=col, marker="o", capsize=2, label=AUGMENTATIONS[tr]["label"])
        ax.axhline(0, color="#52514e", lw=0.9)
        _logx(ax, sorted(df.n_per_class.unique()))
        ax.set_title(REGIMES[regime]["label"], fontsize=9)
    axes[0, 0].set_ylabel("Effect vs. no augmentation (pp)")
    axes[0, -1].legend(frameon=False, fontsize=7)
    fig.suptitle(f"{ds}: which transform helps or hurts each pretrained regime (paired, 95% CI)")
    _save(fig, paths, "fig3_transform_effects", synthetic)


def fig_invariance(points, paths, ds, synthetic):
    if points is None or points.empty:
        return
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    cmap = plt.get_cmap("viridis")
    sizes = sorted(points.n_per_class.unique())
    for i, n in enumerate(sizes):
        g = points[points.n_per_class == n]
        ax.scatter(g.relative_shift, g.acc_change_pp, color=cmap(i / max(1, len(sizes) - 1)), label=f"{n}/class", s=22)
    for t, g in points.groupby("transform"):
        ax.annotate(AUGMENTATIONS[t]["label"], (g.relative_shift.iloc[0], g.acc_change_pp.max()),
                    fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.axhline(0, color="#52514e", lw=0.9)
    ax.set_xlabel("Feature shift of the transform (clean→aug cosine distance ÷ within-class distance)")
    ax.set_ylabel("Frozen-regime accuracy change (pp)")
    ax.set_title(f"{ds}: does harm follow how far a transform moves frozen features?", fontsize=9)
    ax.legend(frameon=False, fontsize=7, title="labels", title_fontsize=7)
    _save(fig, paths, "fig4_invariance_vs_effect", synthetic)


def fig_resolution(df, paths, ds, synthetic):
    res = df[df.variant.str.contains(r"_r\d+") | df.variant.isin(
        [f"{r}_{a}" for r in ("simplecnn", "mnv2_scratch", "mnv2_full") for a in ("none", "fcr")])]
    res_sizes = sorted(df[df.variant.str.contains(r"_r\d+")].n_per_class.unique())
    if not len(res_sizes):
        return
    res = res[res.n_per_class.isin(res_sizes)]
    fig, axes = plt.subplots(1, len(res_sizes), figsize=(4.6 * len(res_sizes), 3.6), squeeze=False)
    for ax, n in zip(axes[0], res_sizes):
        for regime in ("simplecnn", "mnv2_scratch", "mnv2_full"):
            for aug, ls in (("none", "--"), ("fcr", "-")):
                g = res[(res.n_per_class == n) & (res.regime == regime) & (res.aug == aug)]
                if g.empty:
                    continue
                m = g.groupby("img_size").test_accuracy
                ax.errorbar(m.mean().index, m.mean() * 100, yerr=m.agg(_ci) * 100, ls=ls, capsize=2,
                            label=f"{REGIMES[regime]['label']} ({AUGMENTATIONS[aug]['label']})", **REGIME_STYLE[regime])
        ax.set_xscale("log")
        ax.set_xticks([32, 96, 224])
        ax.set_xticklabels(["32", "96", "224"])
        ax.minorticks_off()
        ax.set_xlabel("Input resolution (px)")
        ax.set_title(f"{n} labelled images/class")
    axes[0, 0].set_ylabel("Test accuracy (%)")
    axes[0, -1].legend(frameon=False, fontsize=6, loc="lower right")
    fig.suptitle(f"{ds}: pretraining vs. architecture vs. resolution (RQ4)")
    _save(fig, paths, "fig5_resolution", synthetic)


def fig_curves(df, fits, paths, ds, synthetic):
    from .stats import _power
    if fits is None or fits.empty:
        return
    sizes = sorted(df.n_per_class.unique())
    grid = np.exp(np.linspace(np.log(min(sizes)), np.log(max(sizes)), 200))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
    for ax, aug in zip(axes, ("none", "fcr")):
        for r in fits[fits.variant.str.endswith(f"_{aug}")].itertuples():
            regime = r.variant.rsplit("_", 1)[0]
            st = REGIME_STYLE[regime]
            ax.plot(grid, (1 - _power(grid, r.a, r.b, r.c_floor_err)) * 100, color=st["color"], lw=1.2)
            m = df[df.variant == r.variant].groupby("n_per_class").test_accuracy.mean()
            ax.scatter(m.index, m * 100, color=st["color"], marker=st["marker"], s=16, label=REGIMES[regime]["label"])
        _logx(ax, sizes)
        ax.set_title(f"{AUGMENTATIONS[aug]['label']}: power-law fits")
    axes[0].set_ylabel("Test accuracy (%)")
    axes[1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle(f"{ds}: learning curves (points = seed means; lines = acc = 1 − (a·n^−b + c))")
    _save(fig, paths, "fig6_learning_curve_fits", synthetic)


def fig_gap(df, paths, ds, synthetic):
    sizes = sorted(df.n_per_class.unique())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, aug in zip(axes, ("none", "fcr")):
        for regime, st in REGIME_STYLE.items():
            g = df[df.variant == f"{regime}_{aug}"].groupby("n_per_class").generalization_gap_pp
            if not len(g):
                continue
            ax.errorbar(g.mean().index, g.mean(), yerr=g.agg(_ci), capsize=2, label=REGIMES[regime]["label"], **st)
        ax.axhline(0, color="#52514e", lw=0.9)
        _logx(ax, sizes)
        ax.set_title(AUGMENTATIONS[aug]["label"])
    axes[0].set_ylabel("Clean train acc − val acc (pp)")
    axes[1].legend(frameon=False, fontsize=7)
    fig.suptitle(f"{ds}: generalisation gap at the selected checkpoint (near 0 = underfitting)")
    _save(fig, paths, "fig7_generalization_gap", synthetic)


# ------------------------------------------------------------------ entry point
def generate_report(paths, dataset, synthetic=False):
    if not os.path.exists(paths.results_csv):
        print(f"No results for {dataset} yet.")
        return None
    df = add_variant(pd.read_csv(paths.results_csv))
    T = lambda name: os.path.join(paths.tables, name)  # noqa: E731

    summ = summary_table(df)
    summ.to_csv(T("summary.csv"), index=False)
    open(T("summary_accuracy.tex"), "w").write(latex_summary(summ))
    if "shift_accuracy" in df.columns:
        open(T("summary_shift_accuracy.tex"), "w").write(latex_summary(summ, "shift_accuracy"))

    tests = run_hypothesis_tests(df)
    tests.to_csv(T("hypothesis_tests.csv"), index=False)

    inter = [augmentation_interaction(df, m, a) for m in ("test_accuracy", "shift_accuracy") for a in ("fcr",)]
    inter = pd.concat([t for t in inter if not t.empty], ignore_index=True) if any(not t.empty for t in inter) else pd.DataFrame()
    inter.to_csv(T("interaction_anova.csv"), index=False)

    fits, cross = learning_curves(df)
    fits.to_csv(T("learning_curve_fits.csv"), index=False)
    cross.to_csv(T("crossovers.csv"), index=False)

    points = None
    if os.path.exists(paths.invariance_csv):
        inv = pd.read_csv(paths.invariance_csv)
        points, corr = invariance_correlation(df, inv)
        points.to_csv(T("invariance_points.csv"), index=False)
        corr.to_csv(T("invariance_correlation.csv"), index=False)

    df["best_epoch_share"] = df.best_epoch / df.epochs_run
    diag = df.groupby(["regime", "aug"]).agg(
        runs=("run_id", "size"), share_plateau=("stop_reason", lambda x: (x == "plateau").mean()),
        median_epochs=("epochs_run", "median"), median_best_epoch_share=("best_epoch_share", "median"),
        hp_sources=("hp_source", lambda x: ";".join(sorted(set(x))))).reset_index()
    diag.to_csv(T("training_diagnostics.csv"), index=False)
    pcr = per_class_reports(df, paths, DATASETS[dataset]["class_names"])
    pcr.to_csv(T("per_class_report.csv"), index=False)

    fig_accuracy_vs_size(df, paths, dataset, synthetic)
    fig_aug_effect_by_regime(tests, df, paths, dataset, synthetic)
    fig_transform_effects(tests, df, paths, dataset, synthetic)
    fig_invariance(points, paths, dataset, synthetic)
    fig_resolution(df, paths, dataset, synthetic)
    fig_curves(df, fits, paths, dataset, synthetic)
    fig_gap(df, paths, dataset, synthetic)
    if "shift_accuracy" in df.columns and df.shift_accuracy.notna().any():
        fig_accuracy_vs_size(df, paths, dataset, synthetic, "shift_accuracy", "fig8_shift_accuracy_vs_size")
        fig_aug_effect_by_regime(tests, df, paths, dataset, synthetic, "shift_accuracy", "fig9_shift_aug_effect")
    print(f"Tables -> {paths.tables}\nFigures -> {paths.figures}")
    return dict(summary=summ, tests=tests, interaction=inter, fits=fits, crossovers=cross)
