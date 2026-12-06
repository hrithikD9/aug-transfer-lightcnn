# Change log

## v4.0: redesign around the revised research questions

v4 follows the reviewer report on the v3 manuscript. Results are written to a new root
(`AUG-CNN-RESULTS-v4`) and cannot be mixed with v3 results: the protocol, split, optimiser and run names all changed.

### Design
| Change | Why | Files |
|---|---|---|
| New regimes `mnv2_lpft` (linear probe, then fine-tune all) and `mnv2_full`; `mnv2_partialft` renamed `mnv2_partial` | RQ2 needs a range of adaptation depths | `config.py`, `models.py`, `train.py` |
| Augmentation is a policy (`none`, `flip`, `crop`, `rotate`, `fcr`, `feataug`) instead of on/off | RQ3 per-transform ablation; `fcr` = the v3 augmentation | `config.py`, `data.py` |
| Feature-space jitter for the frozen regime | RQ3: is augmenting features a better fix? | `models.py` |
| Sizes are labelled images per class (CIFAR-10 5–500 + 4,500; STL-10 5–400) | same scale on both datasets; denser low end | `config.py` |
| Groups `core`, `mechanism`, `resolution`; profiles `minimal` and `full` | map runs to RQs; a cheaper path to a paper | `config.py` |
| Resolution controls: SimpleCNN @ 96, MobileNetV2 @ 32 (CIFAR stem) and @ 224 | RQ4 confound of architecture and input size | `config.py`, `models.py` |
| CIFAR-10 runs also scored on the 9 shared STL-10 classes | RQ5 shift test | `data.py`, `train.py` |
| `invariance` command: cosine shift of frozen features per transform | RQ3 mechanism | `invariance.py` |

### Protocol
| Change | Why | Files |
|---|---|---|
| Train until validation plateaus (ReduceLROnPlateau, early stopping, min 2,000 / max 60,000 steps) instead of 25 / 15 fixed epochs | v3 scratch models were still improving at the last epoch (best epoch 24.4 of 25 at 50–100 %) | `train.py`, `config.py` |
| LR × weight-decay tuning on validation (`tune` command, seed 0, 3 sizes, none/fcr); AdamW, no decay on biases/BN | untuned baselines inflate transfer gains | `tuning.py`, `models.py` |
| Validation drawn per run and scaled with N (20 %, min 10, max 500 per class); `--val-mode fixed` = v3 | v3 selected checkpoints on 500/class even when training on 45/class | `data.py`, `config.py` |
| SimpleCNN gets an 8×8 adaptive pool before the classifier | constant 60,362 parameters at any resolution; identical to v3 at 32 px (tested) | `models.py` |
| Exact feature caching for a frozen backbone with un-augmented input | much faster probe training; predictions match the uncached path (tested) | `train.py` |
| The tuning path never evaluates the test set | no test leakage into model selection (tested) | `train.py`, `tuning.py` |

### Statistics and reporting
| Change | Why | Files |
|---|---|---|
| Planned comparisons grouped by RQ1–RQ5, Holm within each family | one table answers each RQ | `stats.py` |
| Regime × size interaction ANOVA on paired augmentation effects (test and shift accuracy) | RQ2 asks whether the effect *depends* on size; per-size tests cannot show that | `stats.py` |
| Power-law learning-curve fits and bootstrapped crossover sizes | RQ1 | `stats.py` |
| d_z kept only as `cohens_dz_appendix` | not interpretable with 5 near-identical differences | `stats.py` |
| New figures (9): accuracy vs size, augmentation effect by regime, per-transform effects, feature shift vs harm, resolution, curve fits, gap, shift accuracy, shift augmentation effect; confusion-matrix and runtime figures dropped | match the RQs; runtime mixed hardware | `reporting.py` |
| `training_diagnostics.csv`: share of runs stopped on a plateau, hyperparameter source | proves training reached convergence and used tuned values | `reporting.py` |

### Engineering
| Change | Files |
|---|---|
| CLI subcommands `tune`, `run`, `invariance`, `report`, `smoke` | `run_benchmark.py` |
| Checkpoints store scheduler, LP-FT phase and stopping state; resume stays bit-exact across the LP→FT switch (tested) | `train.py` |
| New Colab driver `notebooks/AUG-CNN_v4_Colab.ipynb` (v3 driver removed; legacy v2 notebook kept) | `notebooks/` |
| Kaggle support: `--shard K/N` (one process per T4), `--hours` (checkpoint and stop before the 12 h limit), `merge` command, `--skip-done-in`; `notebooks/AUG-CNN_v4_Kaggle.ipynb` | `config.py`, `train.py`, `tuning.py`, `merge.py`, `run_benchmark.py` |
| 29 tests (was 15); `statsmodels` added to requirements | `tests/`, `requirements.txt` |

## v3.0 — research audit and restructuring

Severity tags refer to `docs/AUDIT_REPORT.md`.

### Structure
| Change | Why | Files |
|---|---|---|
| Split the single notebook into the `augcnn` package plus a thin Colab driver and CLI | testable, one code path for notebook, CLI and tests | `augcnn/*`, `run_benchmark.py`, `notebooks/AUG-CNN_v3_Colab.ipynb` |
| One `Settings` dataclass replaces `ARGS` + `DATASET_CHOICE` | v2 built the grid from `ARGS.dataset` but executed `DATASET_CHOICE` (H3) | `config.py` |
| Descriptive config names (`simplecnn_f010_aug1`) replace numeric IDs | IDs shifted with the grid; figures were labelled by opaque numbers (M4) | `config.py`, `train.py` |
| `completed_runs.json` removed; `results.csv` is the single completion record | redundant state | `train.py` |
| Outputs go to a new root (`AUG-CNN-RESULTS-v3`) | v2 and v3 results must never mix | notebook |
| Legacy notebook kept unchanged | traceability | `notebooks/legacy_v2_…ipynb` |

### Methodology
| Change | Why | Files |
|---|---|---|
| Added CIFAR-10 fractions 1 % and 5 % (45 and 225 images/class) | v2's smallest subset (4,500 images) was not really "limited data" (C5) | `config.py` |
| STL-10 fractions → 10/25/50/100 % | align with CIFAR grid points | `config.py` |
| `min_steps=2000` optimizer-step floor | fixed epochs gave small subsets far fewer updates (H1) | `config.py`, `train.py` |
| Per-seed nested subsets (`resample_subsets_per_seed`) | variance across seeds now includes subset sampling (H2) | `data.py` |
| Added `mnv2_scratch` ablation | separates pretraining from architecture in the transfer comparison (C1) | `config.py`, `models.py`, `stats.py` |
| Generalisation gap = clean train acc − val acc, both on best-val weights | v2 used augmented, train-mode accuracy at the last epoch, which biases the gap in favour of augmentation (C3) | `train.py`, `data.py` |
| Default seeds 3 → 5 | power; Wilcoxon/t-test validity (C4) | `config.py` |
| STL-10 demoted to secondary, with an ImageNet-overlap caveat | STL-10 comes from ImageNet (C2) | `config.py`, README |
| Removed the "capacity-controlled" claim | SimpleCNN (60k) vs MobileNetV2 (2.2M, 3× resolution) is not capacity-controlled (C1) | `models.py`, README |

### Statistics and reporting
| Change | Why | Files |
|---|---|---|
| Paired summaries now report mean diff, SD (ddof=1), 95 % CI, Cohen's d_z, t-test p, Holm-adjusted p per family | v2 had no CIs/effect sizes, used ddof=0, made 20 uncorrected tests (C4) | `stats.py` |
| Wilcoxon reported only for n ≥ 6 | with n = 3 its minimum p is 0.25 (C4) | `stats.py` |
| New figures: learning curves, confusion matrices, augmentation gain with CIs, gap vs size | confusion matrix required by the proposal was never produced (H4) | `reporting.py` |
| Per-class classification reports; LaTeX summary table | paper tables | `reporting.py` |
| Synthetic/smoke outputs watermarked "NOT RESULTS" | prevents accidental use as results | `reporting.py` |

### Bugs and engineering
| Change | Why | Files |
|---|---|---|
| Training time excludes validation; CUDA sync around timing; GPU name logged | v2 "training time" included validation (H5) | `train.py` |
| MobileNetV2 applies frozen-BN eval mode at construction | frozen BN statistics drifted until `.train()` was called (found by a test) (M1) | `models.py` |
| Dedicated seeded generator for training order, checkpointed; seeded workers; deterministic cuDNN | batch order no longer depends on how much RNG the model init consumed (M2) | `data.py`, `train.py` |
| STL-10 arrays converted to HWC once at load | removes per-item shape heuristic | `data.py` |
| BatchNorm-safe `drop_last` only when the last batch has 1 sample | BN in train mode fails on batch size 1 | `data.py` |
| Fingerprint includes code version and all protocol settings | stale checkpoints cannot be resumed under a new protocol (M5) | `train.py` |
| Docstring corrections ("4096 features", block 18 is a 1×1 conv) | factual errors (M3) | `models.py` |
| Test suite (15 tests) | split integrity, nesting, param counts, freezing, bit-exact resume, epoch budget, stats | `tests/test_pipeline.py` |
