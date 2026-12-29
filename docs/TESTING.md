# Testing

## Commands

```bash
pytest -q                          # all Python tests (real-data tests skip if the dataset is absent)
ruff check .                       # Python lint (pyflakes, pycodestyle, isort, bugbear, pyupgrade)
python scripts/smoke_test.py       # end to end: starts uvicorn, uploads real held-out images
cd frontend && npm run lint && npm run typecheck && npm run build
```

CI (`.github/workflows/ci.yml`) runs ruff, pytest and the frontend lint / typecheck /
build on every push. CI has no Kaggle download, so API and inference tests use a
**synthetic unit-test fixture model** trained at test time on generated shapes (never
shipped or reported); tests marked as real-data run locally after `scripts/run_all.py`.

## Test matrix

| Area | Test (file::name) | What it proves |
|---|---|---|
| Decoding | `test_preprocessing_features.py::test_decodes_supported_formats` | PNG, JPEG, WebP decode to RGB uint8 |
| Bad bytes | `::test_rejects_bad_bytes` | empty, non-image, truncated PNG, GIF → typed rejection codes |
| Decompression bomb | `::test_rejects_decompression_bomb_before_decoding` | 20 MP image (few KB) rejected from the header |
| Size limit | `::test_rejects_oversized_file` | > 5 MB rejected |
| Alpha / EXIF | `::test_alpha_is_composited_on_white`, `::test_exif_orientation_is_applied` | transparency → white; EXIF orientation applied |
| Letterbox | `::test_letterbox_is_square_and_pads_with_border_colour_not_black` | square canvas, no black padding |
| Quality gate | `::test_input_checks_flag_blank_tiny_and_extreme_aspect` | blank, tiny and extreme-aspect inputs blocked |
| Features | `::test_feature_vector_shape_names_and_determinism` | 387 finite, deterministic values; names and groups consistent |
| Train/serve parity | `::test_training_and_serving_preprocessing_are_identical` | identical features via the training and serving paths |
| Corner cue | `::test_rotation_with_black_fill_darkens_corners` | the corner diagnostic detects generator-style rotation |
| Hashing | `test_data_pipeline.py::test_perceptual_hash_matches_resized_copy_not_unrelated_image` | resized copy ≈ 0 distance, unrelated image far |
| Grouping | `::test_union_find_merges_transitively_and_names_stably` | transitive merges, stable group ids |
| Splits | `::test_split_is_deterministic_and_keeps_groups_whole` | seed-deterministic; groups never split |
| Leakage check | `::test_leakage_check_detects_a_split_group` | the checker catches a deliberately leaked group |
| Real manifest | `::test_real_manifest_labels_and_counts` | 825 images, 275/550, folder = CSV label, 3 images per source |
| Real split | `::test_real_split_has_no_leakage` | committed split passes all checks and is reproducible |
| Metrics | `test_evaluate.py::test_metrics_match_hand_computation` | confusion matrix, rates, per-class metrics, Brier vs hand values |
| Abstention | `::test_abstention_threshold_rules`, `::test_selective_metrics_coverage` | τ rule (minimum, raised, unreachable) and coverage |
| Bootstrap | `::test_group_bootstrap_is_reproducible_and_brackets_point_estimate` | reproducible group CIs containing the estimate |
| Selection | `::test_selection_prefers_f1_then_false_real_rate` | declared rule; dummies excluded |
| Inference | `test_infer_api.py::test_fixture_registry_is_ready_and_predicts_both_classes` | probabilities sum to 1; version reported |
| OOD / abstain | `::test_low_confidence_and_ood_become_inconclusive`, `::test_blank_image_never_runs_the_model` | noise → OUT_OF_DISTRIBUTION; blank → model not run |
| Artifact integrity | `::test_tampered_artifact_is_refused`, `::test_missing_artifacts_mean_not_ready` | modified artifact refused; no artifacts → not ready |
| API contract | `::test_health_and_metadata`, `::test_analyze_logo_returns_schema` | schemas, filename echo, explanation |
| Upload validation | `::test_rejects_invalid_uploads` (4 cases) | bad extension, bad MIME, non-image, empty → 415/422, no traceback |
| Bombs / body size | `::test_rejects_decompression_bomb_and_oversized_body` | 413 for both |
| Filenames | `::test_malicious_filename_is_sanitized` | traversal and markup removed |
| Fail closed | `::test_missing_model_is_503` | 503 MODEL_UNAVAILABLE; demo-only health; lab still works |
| Unknown ids | `::test_unknown_model_and_reference` | 404 UNKNOWN_MODEL / UNKNOWN_REFERENCE (incl. traversal attempt) |
| Batch | `::test_batch_limits_and_independent_results` | per-file results; > 8 files → 413 |
| Timeout | `::test_timeout_returns_504` | 504 TIMEOUT |
| CORS | `::test_cors_only_for_configured_origin` | allowed origin echoed; foreign origin not |
| Retention | `::test_uploads_are_not_written_to_disk` | no new files in data/, backend/ or the temp spool |
| Routes | `::test_unknown_route_is_json_404` | JSON error envelope |
| Samples | `::test_dataset_samples_cover_all_types_and_serve_images` | all three types; JPEG served; unknown ids 404 |
| Real model | `::test_real_model_on_real_test_image` | served artifact predicts a held-out image; version and τ match the report |
| End to end | `scripts/smoke_test.py` | real server, real held-out uploads, saved-model verdicts, UI at `/` |

## UI checks

Automated: TypeScript strict type-check, ESLint (typescript-eslint + react-hooks), Vite
production build. Manual (headless Chromium via gstack browse): every page loads without
console errors; uploads in Analyze, Processing Lab and Reference Comparison; DEMO-ONLY and
API-offline banners; keyboard navigation (skip link, focus rings, labelled controls);
mobile width (375 px) layout. Playwright is not installed, so UI flows are not part of CI.

## Latest run

2026-12-29 on the reference machine (Windows 11, Intel i5-1145G7, CPU only; Python 3.11.9,
Node 24.22.2), with the trained artifacts present:

| Check | Command | Result |
|---|---|---|
| Lint | `ruff check .` | passed |
| Unit, pipeline and API tests | `pytest -q` | 50 passed (13 s) |
| Frontend | `npm run lint`, `npm run typecheck`, `npm run build` | passed (Vite warns that the bundle chunk exceeds 500 kB; not an error) |
| End-to-end smoke test on the live server | `python scripts/smoke_test.py` | 8/8 checks passed (serving `scratch_cnn-20261229-57897dfb`) |
| Manual UI pass (headless Chromium) | gstack browse | all pages load; screenshots in `docs/images/manual_*.png` |

CI (GitHub Actions, Ubuntu) runs the lint, test and build steps on every pull request. One early
push build failed because a test compared float32 feature vectors bit-for-bit, which differs
across platforms; it now compares with a tolerance (`rtol=1e-5`).
