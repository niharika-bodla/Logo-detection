# Experiments

Reproduce everything: `python scripts/run_all.py` (`--skip-cnn` for the classical track only).
Results: `docs/RESULTS.md` (generated).

Measured stage times on the reference laptop (Intel i5-1145G7, 4 cores, CPU only):

| Stage | Time |
|---|---|
| Download, manifest, audit, split | not timed (short: 825 images of 56–70 px) |
| Classical models (features, grid search, calibration, denoising ablation, input gate) | ≈ 16 min |
| Scratch CNN / MobileNetV3-Small | ≈ 44 min / ≈ 8 min |
| Evaluation, model selection, robustness set (3 models) | ≈ 12 min |
| Generalisation experiments (`ml.experiments`, HGB) | ≈ 100 min while sharing the CPU with other jobs, serial calibration (now parallel; not re-timed) |

## Research question and hypothesis

*Does a transfer-learning model outperform an engineered-feature scikit-learn classifier on
an independently held-out, leakage-checked real/fake logo dataset?*

* H0: the best transfer model and the best classical model have equal test error rates.
* Test: exact McNemar test on the paired test predictions + 95% group-bootstrap CI of the
  macro-F1 difference (2,000 resamples of whole groups). Models compared are the best of
  each family **by validation macro-F1**, so the test split is not used to choose them.

## Data protocol

| Item | Setting |
|---|---|
| Dataset | Kaggle Fake/Real Logo v5, 825 images (275 real, 550 fake), 63 brands |
| Label mapping | `Genuine → real (0)`, `Fake → fake (1)`, from `file_mapping.csv`; positive class = fake |
| Grouping | genuine image + its rotated and rescaled fakes = derivation group; genuine near-duplicates (pHash ≤ 10 **and** dHash ≤ 10) merge groups (union-find) → 235 groups |
| Main split | ~70/15/15 by group, seed 42 (`data/processed/splits/main_split.csv`): 579 / 123 / 123 images |
| Class ratio | 1 real : 2 fake in every partition (a consequence of grouping) |
| Leakage checks | no group, source, exact hash or genuine near-duplicate pair spans partitions (all 0) |
| Unseen-brand folds | 5 brand-disjoint folds, seed 42 (`brand_folds.csv`), 156–174 images each |

Nothing is fitted before splitting: scalers, feature selection, calibration and
thresholds are fitted on training (or validation, for thresholds) data only.

## Classical track (`ml/train_classical.py`)

* Features: 387 handcrafted values on the 128 px canvas (docs/PREPROCESSING_AND_FEATURES.md).
* Models: `DummyClassifier` (most frequent, stratified), `LogisticRegression`
  (`class_weight="balanced"`), RBF `SVC` (balanced), `RandomForestClassifier` (400 trees,
  balanced subsample), `HistGradientBoostingClassifier` (balanced).
* Tuning: `GridSearchCV` with `StratifiedGroupKFold(5)` on the train split, refit on
  macro-F1. Grids: LR C ∈ {0.001, 0.01, 0.1, 1}; SVM C ∈ {0.3, 1, 3, 10} × γ ∈
  {scale, 0.0005}; RF max_depth ∈ {None, 12} × min_samples_leaf ∈ {1, 3} × max_features ∈
  {sqrt, 0.2}; HGB learning_rate ∈ {0.05, 0.1} × max_depth ∈ {3, None}.
* Calibration: `CalibratedClassifierCV(method="sigmoid")` on the same 5 group folds.
* Denoising ablation: each model is trained with and without NLM denoising; denoising is
  kept only if validation macro-F1 improves by ≥ 0.01 (CV scores are reported too).
* Explainability: feature-family permutation importance (validation ROC-AUC drop, 10
  repeats) for every model; individual-feature permutation importance (5 repeats) for the
  best classical model.

## CNN track (`ml/train_cnn.py`)

| | Scratch CNN | MobileNetV3-Small transfer |
|---|---|---|
| Input | 128 px | 224 px |
| Initialisation | random (seed 42) | ImageNet (torchvision `IMAGENET1K_V1`) |
| Stages | one stage, ≤ 40 epochs, lr 1e-3 | head only (backbone frozen), ≤ 10 epochs, lr 1e-3 → last 3 feature blocks + head, ≤ 20 epochs, lr 2e-4 |
| Optimiser | AdamW (wd 1e-4), cosine LR per stage | same |
| Loss | cross-entropy, inverse-frequency class weights (1.5 real / 0.75 fake) | same |
| Batch | 32, shuffled with a seeded generator | same |
| Early stopping | validation loss, patience 6, best checkpoint restored | same, per stage |
| Augmentation | brightness/contrast jitter ±15 % (train only) | same |
| Calibration | temperature scaling: T minimising validation NLL (bounded search on log T in [0.05, 20]) | same |

Frozen layers stay in eval mode so their BatchNorm statistics are not overwritten.
Training runs on CPU (`torch.use_deterministic_algorithms(True, warn_only=True)`).

## Evaluation (`ml/evaluate.py`)

Per model, on validation and on test: accuracy, balanced accuracy, per-class precision /
recall / F1 with support, macro and weighted F1, confusion matrix, ROC-AUC, PR-AUC (average
precision), ROC and PR curves, Brier score, reliability curve and ECE (10 bins),
false-real and false-fake counts and rates; test 95% group-bootstrap CIs (1,000 resamples)
for accuracy, balanced accuracy, macro-F1, false-real rate and ROC-AUC; accuracy by image
type (genuine / rotated / rescaled) and by brand; median and p95 single-image latency
(end to end from bytes, CPU); artifact size; parameter count (CNNs); train time.

**Abstention.** τ = the smallest confidence in [0.60, 0.99] (step 0.01) whose validation
selective accuracy is ≥ 0.95 (else 0.90, flagged). Inputs with max(p_real, p_fake) < τ are
INCONCLUSIVE. Coverage, selective accuracy and the risk–coverage curve are then measured on
test.

**Model selection (declared before looking at test):** highest validation macro-F1 among
non-dummy models; ties within 0.005 broken by lower validation false-real rate, then lower
median latency.

## Additional experiments

1. **Unseen brands** (`ml/experiments.py`): best classical configuration re-fitted (with
   calibration) on 4 brand folds, scored on the 5th; mean ± std over folds.
2. **Unseen manipulation:** train on genuine + rotated fakes (train split), test on genuine
   + rescaled fakes (test split), and vice versa.
3. **Feature-family ablation:** each family alone and each family removed; validation
   macro-F1 and ROC-AUC.
4. **Shortcut probes** (`ml/audit.py`): group 5-fold CV of a depth-3 tree and logistic
   regression on width/height/file bytes and on corner grey level.
5. **Synthetic robustness set** (`ml/robustness.py`): 13 benign transforms of the test
   images (brightness ±25 %, JPEG q30, resolution halved, grayscale, rotations 5°/15°/30°
   with replicated borders, 30° with black borders like the generator, mild perspective,
   noisy-background clutter, transparent-background PNG) and 32 no-logo distractors
   (natural-photo crops from scikit-learn's sample images, noise, gradients, solid colours,
   checkerboards, plain text). The full inference pipeline (gate + model + abstention) is
   used. Labelled synthetic; not evidence of counterfeit detection.

## Compute and environment

Reference machine: Intel Core i5-1145G7 (4 cores / 8 threads), 15.7 GB RAM, no CUDA GPU,
Windows 11, Python 3.11.9; versions in `requirements.txt` and in each report's
`environment` block. Measured training times are in every model report (`train_time_s`).

## Known threats to validity

* Small test set (123 images, 33 groups) → wide CIs; differences of a few images are noise.
* Validation (123 images) drives early stopping, calibration, τ and selection, so
  validation scores are optimistic; test is the honest estimate.
* Synthetic fake definition and measured shortcuts (docs/DATASET_CARD.md) limit external
  validity: results describe *this* benchmark, not real counterfeits.
* The unseen-brand and manipulation experiments use the classical model only (CNN repeats
  were not run within the compute budget; listed in docs/FUTURE_SCOPE.md).
