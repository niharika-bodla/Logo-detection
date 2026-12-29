# API reference

Base URL (local): `http://127.0.0.1:8000`. Interactive OpenAPI docs: `/docs`, schema:
`/openapi.json`. All endpoints are versioned under `/api/v1`.

Start: `uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`

## Error envelope

Every error has the same shape and never contains stack traces:

```json
{"error": {"code": "UNSUPPORTED_TYPE", "message": "Only PNG, JPEG and WebP images are accepted."}}
```

| HTTP | code | When |
|---|---|---|
| 404 | `UNKNOWN_MODEL`, `UNKNOWN_REFERENCE`, `UNKNOWN_SAMPLE`, `UNKNOWN_FIGURE`, `HTTP_ERROR` | unknown id or route |
| 413 | `FILE_TOO_LARGE`, `TOO_MANY_PIXELS`, `PAYLOAD_TOO_LARGE`, `TOO_MANY_FILES` | > 5 MB file, > 16 MP declared pixels, body over limit, > 8 batch files |
| 415 | `INVALID_EXTENSION`, `INVALID_MIME`, `UNSUPPORTED_TYPE`, `TYPE_MISMATCH` | not .png/.jpg/.jpeg/.webp, wrong declared type, magic bytes not PNG/JPEG/WebP |
| 422 | `EMPTY_FILE`, `CORRUPT_IMAGE`, `INVALID_REQUEST` | undecodable image, missing form field |
| 500 | `INTERNAL_ERROR` | unexpected server error (generic message only) |
| 503 | `MODEL_UNAVAILABLE` | no verified trained artifact (DEMO-ONLY mode) or checksum failure |
| 504 | `TIMEOUT` | analysis exceeded `LOGOGUARD_TIMEOUT_S` (default 30 s) |

## Endpoints

### `GET /api/v1/health`
Readiness, DEMO-ONLY flag, default model id/version and artifact provenance (file name,
SHA-256, training time, dataset id, selection objective).

### `GET /api/v1/metadata`
Supported types, limits, class and verdict meanings, uncertainty rules (hard blocks, OOD
threshold, per-model τ), available models with validation/test macro-F1 and latency, brands
with registered references, disclaimer.

### `POST /api/v1/analyze-logo` (multipart/form-data)

| Field | Type | Notes |
|---|---|---|
| `file` | file | required; PNG / JPEG / WebP |
| `model_id` | string | optional; default = served model (`GET /metadata`) |
| `explain` | bool | default `true`; Grad-CAM (CNN) or feature summary (classical) |
| `expected_brand` | string | optional; compares with that brand's registered references |
| `reference_id` | string | optional; compares with one reference |

```bash
curl -F "file=@logo.png;type=image/png" http://127.0.0.1:8000/api/v1/analyze-logo
```

Response (abridged; values are illustrative of the shape only):

```json
{
  "analysis_id": "uuid (not stored)",
  "status": "ANALYZED | INCONCLUSIVE",
  "verdict": "REAL_LIKE | FAKE_LIKE | INCONCLUSIVE",
  "label_for_research": "real | fake | null",
  "probabilities": {"real": 0.0, "fake": 0.0},
  "probabilities_reliable": true,
  "confidence": 0.0,
  "confidence_is_calibrated": true,
  "calibration_method": "...",
  "abstention_threshold": 0.0,
  "inconclusive_reasons": [{"code": "LOW_CONFIDENCE | OUT_OF_DISTRIBUTION | BLANK_IMAGE | TOO_SMALL | EXTREME_ASPECT_RATIO | TOO_BLURRY", "message": "..."}],
  "quality_warnings": [{"code": "TRANSPARENCY_FLATTENED | LETTERBOXED | EXIF_ROTATED | LOW_RESOLUTION | SHARPER_THAN_TRAINING", "message": "..."}],
  "input": {"filename": "sanitised.png", "format": "png", "width": 0, "height": 0, "had_alpha": false, "exif_rotated": false, "bytes": 0},
  "ood": {"score": 0.0, "threshold": 0.0, "deep_score": 0.0, "deep_threshold": 0.0, "in_distribution": true},
  "model": {"id": "...", "name": "...", "version": "...", "family": "classical | cnn | transfer", "dataset": "...", "is_default": true},
  "diagnostics": {"edge_density": 0.0, "sharpness_log_laplacian_var": 0.0, "corner_darkness": 0.0},
  "diagnostics_reference": {"real": {"edge_density": {"p5": 0, "p50": 0, "p95": 0}}, "fake": {}},
  "explanation": {"method": "gradcam | feature_summary", "available": true, "heatmap_png_base64": "...", "note": "..."},
  "reference_comparison": null,
  "timings_ms": {"decode": 0.0, "normalize_and_gate": 0.0, "inference": 0.0, "interpretation": 0.0},
  "disclaimer": "Image-pattern screening only ...",
  "timestamp_utc": "..."
}
```

Decision logic (`ml/infer.py`): hard input blocks → INCONCLUSIVE without running the model;
otherwise the model runs; OOD distance above threshold or confidence `max(p) < τ` →
INCONCLUSIVE (probabilities still shown, marked unreliable for OOD); else REAL_LIKE /
FAKE_LIKE at the 0.5 decision threshold.

### `POST /api/v1/analyze-batch`
Fields: `files` (repeat, ≤ 8), optional `model_id`. Each file is analysed independently;
invalid files return `{"ok": false, "error": {...}}` without failing the batch.

### `POST /api/v1/processing-lab`
Field: `file`. Returns every preprocessing stage as PNG (base64) — letterboxed canvas,
denoised and its difference, CLAHE preview, grayscale, Canny, Sobel, Otsu mask, contours,
HOG cell glyphs, LBP codes — plus histograms, normalisation statistics, diagnostics and the
named feature values. Works in DEMO-ONLY mode.

### `GET /api/v1/models/metrics`
`model_comparison.json` (table, selection objective, hypothesis test, not-trained list) and
every per-model report (metrics, curves, CIs, calibration, training history).

### `GET /api/v1/datasets/summary`
Dataset audit, split summary with leakage checks, download record, figure list, sources.

### `GET /api/v1/datasets/samples?split=test&per_type=4` and `GET /api/v1/datasets/samples/{image_id}/image`
Deterministic samples from the local dataset (ids `kfr-0000`…); images are read via the
manifest, never from a client-supplied path.

### `GET /api/v1/references`, `GET /api/v1/references/{id}/image`
Registered reference metadata/images (ids must match `^[a-z0-9][a-z0-9_-]{0,63}$`).

### `GET /api/v1/experiments`
Unseen-brand folds, unseen-manipulation tests, feature ablation, denoising ablation,
robustness results, input-gate calibration, shortcut probes and leakage checks.

### `GET /api/v1/reports/figures/{name}.png`
Generated figures from `ml/reports/figures/`.

### Not implemented by design
`GET /api/v1/analysis/{id}/report`: results are never stored server-side, so reports are
generated in the browser from the transient result (Analyze page → Download report /
Print). See `docs/SECURITY_AND_ETHICS.md`.

## Configuration (environment variables)

`LOGOGUARD_CORS_ORIGINS` (default `http://localhost:5173,http://127.0.0.1:5173`),
`LOGOGUARD_MAX_BATCH` (8), `LOGOGUARD_TIMEOUT_S` (30), `LOGOGUARD_MODELS_DIR`,
`LOGOGUARD_REPORTS_DIR`, `LOGOGUARD_DATASET_DIR`, `LOGOGUARD_REFERENCES_DIR`.
