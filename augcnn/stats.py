from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit

ALPHA = 0.05
MIN_N_WILCOXON = 6  # Wilcoxon cannot reach p < 0.05 with fewer pairs


def holm(pvals):
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.where(ok)[0][np.argsort(p[ok])]
    m, running = len(idx), 0.0
    for rank, i in enumerate(idx):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def paired_summary(treat, ctrl):
    d = (np.asarray(treat, float) - np.asarray(ctrl, float)) * 100  # percentage points
    n = len(d)
    mean = d.mean()
    sd = d.std(ddof=1) if n > 1 else np.nan
    half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
    t, p = stats.ttest_rel(treat, ctrl) if n > 1 and sd > 0 else (np.nan, np.nan)
    w_p = stats.wilcoxon(d).pvalue if n >= MIN_N_WILCOXON and np.any(d != 0) else np.nan
    # d_z is kept for the appendix only: with 5 near-identical paired differences it is not interpretable
    return dict(n=n, mean_diff_pp=mean, sd_diff_pp=sd, ci95_low_pp=mean - half, ci95_high_pp=mean + half,
                t_stat=t, p_ttest=p, p_wilcoxon=w_p, cohens_dz_appendix=mean / sd if sd and sd > 0 else np.nan)


def add_variant(df: pd.DataFrame) -> pd.DataFrame:
    """'mnv2_full_n0050_fcr_r224' -> variant 'mnv2_full_fcr_r224' (the configuration without its size)."""
    df = df.copy()
    df["variant"] = [re.sub(r"_n\d{4}", "", c) for c in df.config]
    return df


# ------------------------------------------------------------------ planned comparisons
_PRE = ("mnv2_frozen", "mnv2_partial", "mnv2_lpft", "mnv2_full")
_ALL = ("simplecnn", "mnv2_scratch") + _PRE


def planned_comparisons():
    """(family, description, treatment variant, control variant, metric)."""
    c = []
    for r in _ALL:   # RQ2: augmentation effect per regime (the sign-flip question)
        c.append(("RQ2 augmentation x regime", f"{r}: fcr - none", f"{r}_fcr", f"{r}_none", "test_accuracy"))
    for a in ("none", "fcr"):   # RQ1: regime ranking
        c += [("RQ1 regimes", f"frozen - simplecnn ({a})", f"mnv2_frozen_{a}", f"simplecnn_{a}", "test_accuracy"),
              ("RQ1 regimes", f"partial - frozen ({a})", f"mnv2_partial_{a}", f"mnv2_frozen_{a}", "test_accuracy"),
              ("RQ1 regimes", f"lpft - frozen ({a})", f"mnv2_lpft_{a}", f"mnv2_frozen_{a}", "test_accuracy"),
              ("RQ1 regimes", f"full - frozen ({a})", f"mnv2_full_{a}", f"mnv2_frozen_{a}", "test_accuracy"),
              ("RQ1 regimes", f"lpft - full ({a})", f"mnv2_lpft_{a}", f"mnv2_full_{a}", "test_accuracy")]
    for r in _PRE:   # RQ3: one transform at a time
        for t in ("flip", "crop", "rotate"):
            c.append(("RQ3 transforms", f"{r}: {t} - none", f"{r}_{t}", f"{r}_none", "test_accuracy"))
    c.append(("RQ3 transforms", "mnv2_frozen: feataug - none", "mnv2_frozen_feataug", "mnv2_frozen_none",
              "test_accuracy"))
    for a in ("none", "fcr"):   # RQ4: pretraining vs architecture vs resolution
        c += [("RQ4 pretraining", f"full - scratch @96 ({a})", f"mnv2_full_{a}", f"mnv2_scratch_{a}", "test_accuracy"),
              ("RQ4 pretraining", f"full - scratch @32cs ({a})", f"mnv2_full_{a}_r32_cs", f"mnv2_scratch_{a}_r32_cs", "test_accuracy"),
              ("RQ4 pretraining", f"full - scratch @224 ({a})", f"mnv2_full_{a}_r224", f"mnv2_scratch_{a}_r224", "test_accuracy"),
              ("RQ4 architecture", f"mnv2_scratch - simplecnn @32 ({a})", f"mnv2_scratch_{a}_r32_cs", f"simplecnn_{a}", "test_accuracy"),
              ("RQ4 architecture", f"mnv2_scratch - simplecnn @96 ({a})", f"mnv2_scratch_{a}", f"simplecnn_{a}_r96", "test_accuracy"),
              ("RQ4 resolution", f"simplecnn 96 - 32 ({a})", f"simplecnn_{a}_r96", f"simplecnn_{a}", "test_accuracy"),
              ("RQ4 resolution", f"mnv2_full 224 - 96 ({a})", f"mnv2_full_{a}_r224", f"mnv2_full_{a}", "test_accuracy"),
              ("RQ4 resolution", f"mnv2_full 96 - 32cs ({a})", f"mnv2_full_{a}", f"mnv2_full_{a}_r32_cs", "test_accuracy")]
    for r in _ALL:   # RQ5: does the augmentation effect hold under CIFAR-10 -> STL-10 shift?
        c.append(("RQ5 shift: augmentation", f"{r}: fcr - none (STL shift)", f"{r}_fcr", f"{r}_none", "shift_accuracy"))
    for a in ("none", "fcr"):
        c += [("RQ5 shift: regimes", f"full - frozen ({a}, STL shift)", f"mnv2_full_{a}", f"mnv2_frozen_{a}", "shift_accuracy"),
              ("RQ5 shift: regimes", f"lpft - full ({a}, STL shift)", f"mnv2_lpft_{a}", f"mnv2_full_{a}", "shift_accuracy")]
    return c


def run_hypothesis_tests(df: pd.DataFrame) -> pd.DataFrame:
    df = add_variant(df)
    records = []
    for family, desc, treat, ctrl, metric in planned_comparisons():
        if metric not in df.columns:
            continue
        for n in sorted(df.n_per_class.unique()):
            sub = df[df.n_per_class == n]
            a = sub[sub.variant == treat].set_index("seed")[metric].dropna()
            b = sub[sub.variant == ctrl].set_index("seed")[metric].dropna()
            seeds = sorted(set(a.index) & set(b.index))
            if len(seeds) < 2:
                continue
            rec = dict(family=family, comparison=desc, metric=metric, n_per_class=n, seeds=" ".join(map(str, seeds)))
            rec.update(paired_summary(a.loc[seeds].values, b.loc[seeds].values))
            records.append(rec)
    out = pd.DataFrame(records)
    if out.empty:
        return out
    out["p_holm"] = np.nan
    for _, g in out.groupby("family"):
        out.loc[g.index, "p_holm"] = holm(g.p_ttest.values)
    out["significant_holm"] = out.p_holm < ALPHA
    return out


# ------------------------------------------------------------------ RQ2 interaction (Major concern 7)
def augmentation_interaction(df: pd.DataFrame, metric="test_accuracy", aug="fcr") -> pd.DataFrame:
    """Does the augmentation effect depend on regime and data size?

    Paired differences d = acc(aug) - acc(none) per regime x size x seed (default resolution only),
    then OLS  d ~ C(regime) * C(log size) + C(seed)  with a type-II ANOVA. The regime x size row answers
    "does the augmentation effect depend on adaptation depth differently at different sizes".
    """
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    df = add_variant(df)
    if metric not in df.columns:
        return pd.DataFrame()
    rows = []
    for regime in df.regime.unique():
        a = df[df.variant == f"{regime}_{aug}"].set_index(["n_per_class", "seed"])[metric]
        b = df[df.variant == f"{regime}_none"].set_index(["n_per_class", "seed"])[metric]
        both = a.index.intersection(b.index)
        for (n, s) in both:
            rows.append(dict(regime=regime, n=str(n), seed=str(s), d=(a.loc[(n, s)] - b.loc[(n, s)]) * 100))
    d = pd.DataFrame(rows)
    if d.empty or d.regime.nunique() < 2 or d.n.nunique() < 2 or d.seed.nunique() < 2:
        return pd.DataFrame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = smf.ols("d ~ C(regime) * C(n) + C(seed)", data=d).fit()
        table = sm.stats.anova_lm(fit, typ=2).reset_index().rename(columns={"index": "term", "PR(>F)": "p"})
    table.insert(0, "metric", metric)
    table.insert(1, "augmentation", aug)
    table["n_obs"] = len(d)
    return table


# ------------------------------------------------------------------ RQ1 learning curves and crossovers
def _power(n, a, b, c):
    return a * np.power(n, -b) + c   # error rate


def fit_curve(n, acc):
    err = 1 - np.asarray(acc, float)
    n = np.asarray(n, float)
    if len(n) < 4:
        return None
    try:
        p, _ = curve_fit(_power, n, err, p0=(1.0, 0.3, max(0.0, err.min() - 0.05)),
                         bounds=([0, 0, 0], [50, 3, 1]), maxfev=20000)
        return p
    except (RuntimeError, ValueError):
        return None


def learning_curves(df: pd.DataFrame, metric="test_accuracy", n_boot=300, seed=0):
    """Power-law fit per variant + crossover sizes between regime pairs with seed-bootstrap 95% CIs."""
    df = add_variant(df)
    core = [v for v in df.variant.unique() if re.fullmatch(r"[a-z0-9_]+_(none|fcr)", v)]
    rng = np.random.RandomState(seed)
    fits, cross = [], []
    seeds = sorted(df.seed.unique())
    grid = np.exp(np.linspace(np.log(df.n_per_class.min()), np.log(df.n_per_class.max()), 400))

    def mean_curve(v, s_sample):
        g = df[(df.variant == v) & (df.seed.isin(s_sample))]
        # bootstrap with replacement: weight duplicated seeds
        w = pd.Series(s_sample).value_counts()
        g = g.assign(w=g.seed.map(w))
        g = g.assign(wm=g[metric] * g.w)
        m = g.groupby("n_per_class").wm.sum() / g.groupby("n_per_class").w.sum()
        return m.index.values, m.values

    curves = {}
    for v in core:
        n, acc = mean_curve(v, seeds)
        p = fit_curve(n, acc)
        if p is not None:
            curves[v] = p
            pred = 1 - _power(n, *p)
            fits.append(dict(variant=v, a=p[0], b=p[1], c_floor_err=p[2], asymptotic_acc=1 - p[2],
                             rmse_pp=float(np.sqrt(np.mean((pred - acc) ** 2)) * 100), n_points=len(n)))

    def crossing(p1, p2):
        diff = (1 - _power(grid, *p1)) - (1 - _power(grid, *p2))
        s = np.sign(diff)
        idx = np.where(s[:-1] * s[1:] < 0)[0]
        return float(grid[idx[0]]) if len(idx) else np.nan

    aug_of = {v: v.rsplit("_", 1)[1] for v in curves}
    pairs = [(a, b) for a in curves for b in curves if a < b and aug_of[a] == aug_of[b]]
    for a, b in pairs:
        point = crossing(curves[a], curves[b])
        boots = []
        for _ in range(n_boot):
            s = list(rng.choice(seeds, len(seeds), replace=True))
            pa, pb = fit_curve(*mean_curve(a, s)), fit_curve(*mean_curve(b, s))
            if pa is not None and pb is not None:
                boots.append(crossing(pa, pb))
        boots = np.asarray(boots, float)
        found = boots[~np.isnan(boots)]
        cross.append(dict(variant_a=a, variant_b=b, crossover_n_per_class=point,
                          boot_share_with_crossover=len(found) / max(1, len(boots)),
                          ci95_low=np.percentile(found, 2.5) if len(found) else np.nan,
                          ci95_high=np.percentile(found, 97.5) if len(found) else np.nan))
    return pd.DataFrame(fits), pd.DataFrame(cross)


# ------------------------------------------------------------------ RQ3 mechanism correlation
def invariance_correlation(df: pd.DataFrame, inv: pd.DataFrame, regime="mnv2_frozen"):
    """Per size: accuracy change of each transform (vs none) for the frozen regime against its feature shift."""
    df = add_variant(df)
    rows = []
    for n in sorted(df.n_per_class.unique()):
        sub = df[df.n_per_class == n]
        base = sub[sub.variant == f"{regime}_none"].set_index("seed").test_accuracy
        for t in inv["transform"]:
            v = sub[sub.variant == f"{regime}_{t}"].set_index("seed").test_accuracy
            seeds = base.index.intersection(v.index)
            if len(seeds):
                rows.append(dict(n_per_class=n, transform=t, acc_change_pp=float((v[seeds] - base[seeds]).mean() * 100),
                                 relative_shift=float(inv.set_index("transform").relative_shift[t])))
    pts = pd.DataFrame(rows)
    summary = []
    for n, g in pts.groupby("n_per_class") if not pts.empty else []:
        if len(g) >= 3:
            rho, p = stats.spearmanr(g.relative_shift, g.acc_change_pp)
            summary.append(dict(n_per_class=n, n_transforms=len(g), spearman_rho=rho, p=p))
    return pts, pd.DataFrame(summary)
