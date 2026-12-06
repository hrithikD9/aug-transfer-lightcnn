# AUG-CNN v4: When Does Augmentation Help Transfer?

Augmentation, adaptation depth and data scale for lightweight CNNs on CIFAR-10 and STL-10
(Hrithik Dev Nath & Nabila Jannat, North East University Bangladesh).

> **Status (v4.0):** the pipeline is rebuilt around the revised research questions and passes 29 offline
> tests plus an end-to-end synthetic smoke run. **No v4 results exist yet.** v3 results (`AUG-CNN-RESULTS-v3`)
> come from a different protocol and must not be mixed with v4 results; v4 writes to `AUG-CNN-RESULTS-v4`.

## Research questions

| ID | Question | Group / command |
|----|----------|-----------------|
| RQ1 | For each regime, how does accuracy scale with labelled images per class, and at what size does each pair of regimes swap rank? | `core` → learning-curve fits + bootstrapped crossovers |
| RQ2 | Does the effect of augmentation change sign as more of the backbone is trained, and does that depend on data size? *(core question)* | `core` → paired tests + regime × size interaction ANOVA |
| RQ3 | Which transforms cause the harm when the backbone is frozen, and does the harm follow how far each transform moves the frozen features? Is feature-space augmentation a better fix? | `mechanism` + `invariance` |
| RQ4 | With parameters, resolution, tuning and budget held equal, how much of the gain is pretrained weights vs. architecture vs. input size? | `resolution` |
| RQ5 | Do rankings and the augmentation effect hold on STL-10 (native 96 px) and under CIFAR-10 → STL-10 shift? | STL-10 runs + shift score of every CIFAR-10 run |

## What changed from v3, and why

Each change answers a point in the reviewer report.

| Change | Review point |
|---|---|
| Six adaptation regimes: SimpleCNN, MobileNetV2 from scratch, **frozen (linear probe)**, **partial FT** (top 2 blocks), **LP-FT** (probe, then fine-tune all; Kumar et al. 2022), **full FT** | RQ4 had one fine-tuning depth, augmented only |
| Six augmentation policies: none, flip, crop, rotation, flip+crop+rotation, **feature-space jitter** (frozen only) | Per-transform ablation; Bär et al. 2024 as a fix |
| **Train until validation plateaus**: ReduceLROnPlateau + early stopping, ≥ 2,000 steps, ≤ 60,000 steps / 300 epochs. In v3, `mnv2_scratch` at 50 % and 100 % had its best epoch at 24.4 of 25, and augmented SimpleCNN at 23–24 of 25, so both were still improving when stopped | Major concern 3 |
| **LR × weight-decay tuning** on validation per regime, per augmentation (none / fcr), at three sizes; nearest size reused in between. AdamW, no decay on biases/BN | Major concern 4 |
| **Validation scales with N**: 20 % of N per class, at least 10, at most 500 (v3 used 500/class even when training on 45/class). `--val-mode fixed` reproduces v3 | Major concern 5 |
| Sizes in **labelled images per class**, the same scale on both datasets: CIFAR-10 5–500 + 4,500; STL-10 5–400 | Comparability across datasets |
| **Resolution controls**: SimpleCNN at 96 px (60,362 parameters at any size, via an 8×8 adaptive pool; identical to v3 at 32 px), MobileNetV2 at 32 px with a CIFAR stem (stride 1 in the stem and block 2), and at 224 px | Major concerns 2, 6 |
| **CIFAR-10 → STL-10 shift test**: every CIFAR-10 run is also scored on the 9 shared STL-10 classes (downsampled to 32 px, "frog" logit masked) | Major concern 8 |
| **Interaction test**: paired augmentation effects analysed with OLS `d ~ regime × size + seed` (type-II ANOVA). d_z moved to an appendix column | Major concern 7 |
| Runtime claims removed from the figures; device still logged per run | Major concern 9 |
| Exact feature caching for a frozen backbone with un-augmented input (same predictions, much faster) | Compute |

## Experiment design

| Factor | Levels |
|---|---|
| Dataset | CIFAR-10 (32 px, upsampled to 96 for MobileNetV2); STL-10 (96 px native); CIFAR-10 → STL-10 (9 classes) |
| Labelled images / class | CIFAR-10: 5, 10, 25, 50, 100, 250, 500, 4500 · STL-10: 5, 10, 25, 50, 100, 250, 400 |
| Regime | `simplecnn`, `mnv2_scratch`, `mnv2_frozen`, `mnv2_partial`, `mnv2_lpft`, `mnv2_full` |
| Augmentation | `none`, `flip`, `crop`, `rotate`, `fcr` (flip + crop + rotation 15°), `feataug` |
| Resolution control | SimpleCNN @ 96; MobileNetV2 scratch/full @ 32 (CIFAR stem) and @ 224; at 50 and 500 (STL-10: 400) per class |
| Seeds | 1–5 (seed sets init, batch order, augmentation draws, and the train/val draw); tuning uses seed 0 |

STL-10 has only 500 labelled images per class, so 400 is its largest size that leaves a 20 % validation split.
CIFAR-10's 4,500 uses the 500/class validation cap.

**Groups and profiles** (`augcnn/config.py`):

| Group | What | Sizes |
|---|---|---|
| `core` | every regime × {none, fcr} | all |
| `mechanism` | frozen / partial / LP-FT / full × {flip, crop, rotate}; frozen × feataug | CIFAR-10 10, 50, 500, 4500 · STL-10 10, 50, 400 |
| `resolution` | the resolution controls above | 50, 500 (STL-10 400) |

| Profile | Groups | Regimes | CIFAR-10 runs (5 seeds) | Tuning runs |
|---|---|---|---|---|
| `minimal` (RQ2 + RQ3: the smallest publishable paper) | core, mechanism | SimpleCNN, frozen, partial, full | 520 | 216 |
| `full` (RQ1–RQ5) | core, mechanism, resolution | all six | 840 | 324 |

STL-10: 430 (minimal) or 715 (full) main runs, plus the same tuning counts.

## Running

```bash
pip install -r requirements.txt
pytest -q tests/                                  # 29 tests, ~2 min on CPU, no downloads
python run_benchmark.py smoke --root /tmp/smoke   # synthetic end-to-end check of every command

# per dataset, in this order (every step resumes; finished runs are skipped)
python run_benchmark.py tune       --dataset CIFAR-10 --root ./outputs --profile minimal
python run_benchmark.py run        --dataset CIFAR-10 --root ./outputs --profile minimal
python run_benchmark.py invariance --dataset CIFAR-10 --root ./outputs
python run_benchmark.py report     --dataset CIFAR-10 --root ./outputs
```

**Kaggle (recommended, GPU T4 x2):** upload this folder as a private dataset `aug-cnn-v4-code`, create a notebook from
`notebooks/AUG-CNN_v4_Kaggle.ipynb`, set Accelerator = GPU T4 x2 and Internet = On, and commit one version per step.
The notebook runs one process per GPU (`--shard 0/2`, `--shard 1/2`), stops cleanly after `HOURS` (`--hours`),
merges the shards (`merge`), and carries everything to the next session through the version output.

**Colab:** upload this folder to `MyDrive/aug-cnn/` and run `notebooks/AUG-CNN_v4_Colab.ipynb` (GPU runtime).

Useful flags: `--shard K/N` (one process per GPU), `--hours H` (checkpoint and stop after H hours),
`--skip-done-in MERGED_ROOT`, `--labels-per-class 10 50 500` (subset of sizes), `--regimes ...`, `--groups ...`, `--seeds 1 2 3`,
`--tune-lrs 1e-3 3e-3 --tune-wds 0 0.05` (smaller grid), `--no-shift`, `--val-mode fixed`.

### Compute (rough; measure your first runs)

These are order-of-magnitude estimates from v3's Tesla T4 timings at 45,000 images, per epoch:
SimpleCNN ≈ 8 s (16 s augmented), frozen MobileNetV2 with augmentation ≈ 20 s, partial FT ≈ 20 s,
scratch or full FT ≈ 37 s at 96 px (about 5× more at 224 px). A frozen backbone without augmentation is
cached and takes about a minute per run. Training to plateau at 4,500/class will likely take 30–80 epochs.
Treat **CIFAR-10 `minimal`** as several tens of T4 GPU-hours, most of it in the 4,500/class runs and the
tuning grid. STL-10 is far cheaper (4,000 images at most).

Ways to cut cost without breaking the design:
* run `--profile minimal` first; add `full` only if time allows;
* shrink the tuning grid (`--tune-wds 0 0.05`) or tune only `--tune-augs fcr`;
* use 3 seeds for the `mechanism` group (`--groups mechanism --seeds 1 2 3`);
* split work across Colab and Kaggle sessions: everything resumes from Drive.

## Outputs (per dataset, under `AUG-CNN-RESULTS-v4/<DATASET>/`)

```
results/results.csv          one row per main run: config, lr/wd + source, stop reason, epochs, best epoch,
                             val/test/shift accuracy, clean-train acc, generalisation gap, params, device
results/tuning.csv           one row per tuning run (validation only)  ->  results/tuned_hparams.json
results/history.csv          per-evaluation train/val loss, accuracy, LR, LP-FT phase
results/invariance.csv       RQ3 feature shift per transform
results/preds/*.npy          test predictions per run (+ y_test.npy)
tables/summary.csv           mean ± SD per configuration and size (+ shift accuracy on CIFAR-10)
tables/summary_accuracy.tex  LaTeX table of the core grid   (summary_shift_accuracy.tex for RQ5)
tables/hypothesis_tests.csv  paired comparisons per size, 95 % CI, t-test, Holm per family (RQ1–RQ5)
tables/interaction_anova.csv RQ2: regime × size interaction for the augmentation effect (test and shift)
tables/learning_curve_fits.csv, crossovers.csv   RQ1
tables/invariance_points.csv, invariance_correlation.csv   RQ3
tables/training_diagnostics.csv  share of runs that stopped on a plateau, epochs, hyperparameter source
figures/fig1 … fig9           accuracy vs size · augmentation effect by regime · per-transform effects ·
                             feature shift vs harm · resolution · learning-curve fits · generalisation gap ·
                             shift accuracy · shift augmentation effect
```

**Check before writing the paper:** `training_diagnostics.csv` should show most runs stopping on a plateau,
not at `max_epochs`, and `hp_source` should read `tuned@…`, never `fallback`.

## Statistics

* Comparisons are paired by seed (same train/val draw, batch order and, within an architecture, initial weights).
  Per size: mean difference (pp), 95 % t-interval, paired t-test, Holm correction within each RQ family.
  Wilcoxon only for ≥ 6 seeds. Cohen's d_z is kept as `cohens_dz_appendix` only.
* **RQ2 interaction:** for every regime × size × seed, d = acc(fcr) − acc(none); OLS `d ~ C(regime) * C(size) + C(seed)`,
  type-II ANOVA. The `C(regime):C(n)` row tests whether the augmentation effect depends on adaptation depth
  differently at different sizes.
* **RQ1 curves:** acc = 1 − (a·n^−b + c) per configuration; crossover sizes between regime pairs with a 300-replicate
  bootstrap over seeds (`boot_share_with_crossover` = how often a crossing exists).
* **RQ3:** Spearman correlation, across transforms, between the frozen regime's accuracy change and the transform's
  relative feature shift (descriptive: there are only five transforms).

## Caveats to state in the paper

* **STL-10 comes from ImageNet**, so an ImageNet-pretrained backbone may have seen STL-10 images. Report this;
  do not present STL-10 as an unseen domain for pretrained models.
* `feataug` is a simple feature-space jitter (channel-wise scale + noise), inspired by but not a re-implementation of
  Bär et al. (CVPR 2024). Call it "feature-space jitter".
* Hyperparameters are tuned with one seed (seed 0) at three sizes; the other sizes reuse the nearest.
* The shift test downsamples STL-10 to 32 px so that the shift is in content, not resolution.
# aug-transfer-lightcnn
