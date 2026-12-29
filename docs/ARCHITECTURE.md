# Architecture

LogoGuard AI is three parts that share one Python package (`ml/`):

* **ML pipeline** (`ml/`, `scripts/`): download → manifest → audit → grouped split →
  classical + CNN training → evaluation/selection → robustness and experiments.
* **API** (`backend/app/`): FastAPI service that loads hash-verified artifacts and runs
  the exact same preprocessing code as training.
* **Web app** (`frontend/`): React + TypeScript + Vite + Tailwind + Recharts. Every
  number it shows comes from an API endpoint backed by generated report files.

## Component diagram

```mermaid
flowchart LR
  subgraph Data
    K[Kaggle archive<br/>data/external/kaggle_logo] --> M[build_manifest.py<br/>hashes, sizes, labels]
    M --> A[audit_datasets.py<br/>duplicates, groups, shortcut probes]
    A --> S[ml/split.py<br/>grouped train/val/test + brand folds]
  end
  subgraph Training
    S --> C[ml/train_classical.py<br/>OpenCV features + sklearn]
    S --> N[ml/train_cnn.py<br/>scratch CNN + MobileNetV3]
    C --> G[input gate<br/>handcrafted + pretrained-feature kNN OOD, blur floor]
    C & N --> E[ml/evaluate.py<br/>compare, select, McNemar]
    E --> R[ml/robustness.py]
    S --> X[ml/experiments.py<br/>unseen brands / manipulations / ablation]
  end
  subgraph Artifacts
    C --> MA[(ml/models/*.joblib, *.pt<br/>not committed)]
    N --> MA
    G --> MA
    E --> RP[(ml/reports/*.json, figures<br/>committed)]
  end
  subgraph Serving
    MA --> API[FastAPI backend/app/main.py<br/>ml/infer.py Registry]
    RP --> API
    API --> UI[React frontend<br/>served at / when built]
  end
```

## Inference data flow (one request)

```mermaid
sequenceDiagram
  participant U as Browser
  participant API as FastAPI
  participant P as ml.preprocessing
  participant G as InputGate
  participant M as Predictor
  U->>API: POST /api/v1/analyze-logo (multipart)
  API->>API: body-size limit, extension, declared MIME
  API->>P: decode_image(bytes): magic bytes, pixel limit, EXIF, alpha→white
  P-->>API: RGB array (in memory only)
  API->>P: letterbox(128) + input_checks
  API->>G: kNN distances to training logos (handcrafted + frozen ImageNet features)
  alt hard block (blank / tiny / extreme aspect / too blurry)
    API-->>U: INCONCLUSIVE, model not run
  else
    API->>M: calibrated P(fake)
    M-->>API: probability (+ Grad-CAM or feature summary)
    API-->>U: ANALYZED (REAL_LIKE / FAKE_LIKE) or INCONCLUSIVE (OOD / low confidence)
  end
```

Nothing is written to disk during a request; the response carries a random
`analysis_id` that is not stored anywhere.

## Model lifecycle

1. `train_classical.py` / `train_cnn.py` write an artifact plus a report JSON that records
   the artifact's **SHA-256**, version string, calibration, abstention threshold and all
   validation/test metrics.
2. `evaluate.py` applies the declared selection objective (validation macro-F1, then
   validation false-real rate, then latency) and writes `ml/models/serving.json`.
3. At startup `ml.infer.Registry` discovers trained reports, and loads an artifact only
   after its SHA-256 matches the report (tampered or missing files → 503). CNN
   checkpoints load with `torch.load(weights_only=True)`.
4. With no verified model, the API runs in **DEMO-ONLY** mode: prediction endpoints return
   `503 MODEL_UNAVAILABLE`; the processing lab, dataset and metrics pages still work.

## API lifecycle and security boundaries

* Per-route request-body limit enforced while the body streams in (ASGI middleware), file
  limit 5 MB, ≤16 MP declared pixels, ≤8 files per batch, 30 s timeout per analysis.
* Format decided by magic bytes; Pillow restricted to PNG/JPEG/WebP decoders.
* Filenames are only echoed back after sanitisation; never used as paths. Sample and
  reference images are addressed by validated ids, never by client paths.
* CORS restricted to configured origins; generic error envelope `{"error": {code, message}}`;
  no stack traces.

## Repository layout

```text
backend/app/        FastAPI app (main.py) and response schemas
ml/                 preprocessing, features, audit, split, training, evaluation, inference
scripts/            download, manifest, audit, run_all, smoke test, demo prep, references
frontend/           React app (src/pages, src/components, src/lib)
data/processed/     manifest.csv, split CSVs, download record (committed)
ml/reports/         metrics JSON, predictions CSV, figures (committed)
ml/models/          trained artifacts (generated locally, git-ignored)
tests/              pytest suite (synthetic fixture model + real-data tests)
docs/               academic documentation
```
