# Abstract traceability

Each functional statement of the approved abstract ("Fake or Real Logo Detection Using
Machine Learning", Batch 04) and of the repository README is mapped to implementation,
a demonstration action, and automated tests. The abstract PDF itself is not in the
repository; statements follow the project brief.

| # | Requirement (abstract / README) | Implementation | Demonstration | Tests / evidence |
|---|---|---|---|---|
| 1 | Accept a company logo image | `backend/app/main.py` `POST /api/v1/analyze-logo`; `frontend/src/components/ImagePicker.tsx` | Analyze Logo → drop or choose a PNG/JPEG/WebP | `tests/test_infer_api.py::test_analyze_logo_returns_schema`, `scripts/smoke_test.py` |
| 2 | Classify the logo as real or fake using ML | `ml/infer.py` (`analyze`, `Registry`); served model from `ml/models/serving.json` | Result card: Real-like / Fake-like / Inconclusive + research label | `test_fixture_registry_is_ready_and_predicts_both_classes`, `test_real_model_on_real_test_image` |
| 3 | Use image-processing techniques | `ml/preprocessing.py`, `ml/features.py`, `ml/lab.py` | Processing Lab page | `tests/test_preprocessing_features.py` |
| 4 | Labelled dataset of real and fake logos for training and evaluation | `scripts/download_datasets.py`, `scripts/build_manifest.py`, `data/SOURCES.md`, `docs/DATASET_CARD.md` | Dataset Intelligence page (counts, provenance, label meaning) | `tests/test_data_pipeline.py::test_real_manifest_labels_and_counts` |
| 5 | Preprocessing: resizing | `letterbox()` aspect-preserving resize + median-border padding | Lab panel 2 (letterboxed canvas) | `test_letterbox_is_square_and_pads_with_border_colour_not_black` |
| 6 | Preprocessing: normalisation | `[0,1]` scaling, `StandardScaler` in pipelines, ImageNet mean/std for CNNs | Lab "Normalization" card | `test_training_and_serving_preprocessing_are_identical` |
| 7 | Preprocessing: noise handling | `denoise()` (NLM, h=3), validation-selected; `ml/reports/denoise_ablation.json` | Lab panels "denoised" and "denoise difference"; Model Comparison → denoising ablation | RESULTS.md §4 denoising ablation |
| 8 | Extract shape features | Hu moments, contour solidity/extent/circularity/aspect, HOG (`ml/features.py`) | Lab panels "foreground mask", "contours", "hog cells" | `test_feature_vector_shape_names_and_determinism` |
| 9 | Extract colour features | HSV histograms, Lab statistics, colourfulness | Lab hue / saturation / value histograms | same + feature-family ablation (RESULTS.md) |
| 10 | Extract edges | Canny density, Sobel statistics, Laplacian sharpness | Lab panels "edges canny", "sobel magnitude" | same |
| 11 | Patterns and design structure | LBP texture histogram, HOG blocks, foreground layout | Lab "lbp codes" + LBP histogram | `test_rotation_with_black_fill_darkens_corners` (design-structure cue) |
| 12 | Study the features | Permutation importance (families and individual), feature-family ablation | Model Comparison → importance and ablation charts | `ml/reports/models/*.json`, `ml/reports/experiments.json` |
| 13 | Python, OpenCV, NumPy, Pandas, scikit-learn | `requirements.txt`; all of `ml/` | — | CI (`.github/workflows/ci.yml`) |
| 14 | Train and compare classification algorithms | `ml/train_classical.py` (Dummy, LR, SVM, RF, HGB), `ml/evaluate.py` comparison + McNemar | Model Comparison table, CI bar chart, hypothesis card | `tests/test_evaluate.py::test_selection_prefers_f1_then_false_real_rate` |
| 15 | README: CNN | `ml/train_cnn.py` `ScratchCNN` | Model Comparison → scratch CNN, training curves | `ml/reports/models/scratch_cnn.json` |
| 16 | README: transfer learning | `ml/train_cnn.py` MobileNetV3-Small (frozen head → fine-tune) | Model Comparison → transfer model, Grad-CAM on Analyze | `ml/reports/models/mobilenet_v3_small_transfer.json` |
| 17 | Users upload logos and inspect results | React app (`frontend/src/pages/Analyze.tsx`), downloadable/printable report (`frontend/src/lib/report.ts`) | Analyze → Download report / Print | `test_infer_api.py` contract tests; manual UI QA (docs/TESTING.md) |
| 18 | Measure accuracy, precision, recall, F1 | `ml/evaluate.py::classification_metrics` | Model Comparison table and detail | `test_metrics_match_hand_computation` |
| 19 | Stronger metrics | balanced accuracy, ROC/PR-AUC, Brier, ECE, bootstrap CIs, selective accuracy | Model detail charts (ROC, PR, reliability, risk–coverage) | `test_group_bootstrap_is_reproducible_and_brackets_point_estimate`, `test_selective_metrics_coverage` |
| 20 | Research prototype for brand-protection screening, not legal authentication | Disclaimer in every response (`ml/config.py::DISCLAIMER`), INCONCLUSIVE abstention, `docs/SECURITY_AND_ETHICS.md`, `docs/MODEL_CARD.md` | Overview "What fake means" notice; verdict wording "Real-like / Fake-like" | `test_low_confidence_and_ood_become_inconclusive`, `test_blank_image_never_runs_the_model` |

Supporting (non-abstract) requirements from the brief:

| Requirement | Where |
|---|---|
| Leakage-safe grouped splits, brand-held-out evaluation | `ml/split.py`, `ml/experiments.py`; `tests/test_data_pipeline.py` |
| Calibration and abstention on validation only | `ml/evaluate.py::choose_abstention_threshold`, temperature scaling in `ml/train_cnn.py` |
| Grad-CAM explanation | `ml/explain.py`; shown only for CNN models |
| Reference comparison (optional) | `ml/reference.py`, References page |
| Security (size, bombs, MIME signatures, CORS, timeouts, no retention) | `ml/preprocessing.py`, `backend/app/main.py`; `tests/test_infer_api.py` |
