# LogoGuard AI — Fake or Real Logo Detection

Fake or Real Logo detection using machine learning: detects whether a brand logo image
resembles an original or a manipulated duplicate, using OpenCV image processing,
scikit-learn classifiers, a CNN and transfer learning in Python — with calibrated
confidence, honest abstention (INCONCLUSIVE) and explanations.

**Malla Reddy University — Data Science Batch 04 · research prototype.**

> **Read this first.** In the training dataset every "fake" logo is a genuine logo rotated
> by 30° (black corners) or rescaled to 0.8×. The model detects resemblance to those
> manipulations. It has never seen real counterfeits and **cannot verify brand
> authorization, trademarks or product authenticity**. See
> [docs/MODEL_CARD.md](docs/MODEL_CARD.md) and [docs/RESULTS.md](docs/RESULTS.md).

## What is inside

| Part | Path | Highlights |
|---|---|---|
| ML pipeline | `ml/`, `scripts/` | dataset download + audit, perceptual-hash grouping, leakage-safe splits, 387 OpenCV features, Dummy/LR/SVM/RF/HGB, scratch CNN, MobileNetV3 transfer learning, calibration, abstention, Grad-CAM, robustness and unseen-brand experiments |
| API | `backend/app/` | FastAPI, `/docs`, hash-verified artifacts, secure uploads, DEMO-ONLY fail-closed mode |
| Web app | `frontend/` | React + TypeScript + Vite + Tailwind + Recharts: Overview, Analyze, Processing Lab, Model Comparison, Dataset Intelligence, Reference Comparison, Methodology, Reports & History |
| Docs | `docs/` | traceability, architecture, dataset/model cards, experiments, results, API, security & ethics, testing, viva Q&A, demo script |

## Requirements

* Python **3.11** (3.11.9 tested), Node.js **20.19+ or 22+** (24 tested), ~3 GB free disk.
* CPU is enough (no GPU needed). Allow about 3 hours for the full pipeline on a 4-core laptop
  (stage times measured on an Intel i5-1145G7 are in `docs/EXPERIMENTS.md`); `--skip-cnn`
  skips the two CNNs.

## Setup — Windows (PowerShell)

```powershell
git clone https://github.com/niharika-bodla/Logo-detection.git
cd Logo-detection
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process RemoteSigned
python -m pip install --upgrade pip
pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-dev.txt
```

## Setup — Linux / macOS

```bash
git clone https://github.com/niharika-bodla/Logo-detection.git
cd Logo-detection
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu   # macOS: plain "pip install torch==2.16.0 torchvision==0.29.2"
pip install -r requirements.txt -r requirements-dev.txt
```

## Get the dataset

The Kaggle dataset is public (CC0 listing) and normally downloads without login:

```bash
python scripts/download_datasets.py
```

If Kaggle asks for credentials: create an API token at kaggle.com → Settings → API and set
it only in your shell (never commit it):

```powershell
$env:KAGGLE_USERNAME = "your_name"; $env:KAGGLE_KEY = "your_key"     # PowerShell
```
```bash
export KAGGLE_USERNAME=your_name KAGGLE_KEY=your_key                 # bash
```

Or download the zip manually from the
[dataset page](https://www.kaggle.com/datasets/prosperchuks/fakereal-logo-detection-dataset)
and run `python scripts/download_datasets.py --from-zip path/to/archive.zip`.

## Train and evaluate (everything)

```bash
python scripts/run_all.py              # audit -> split -> classical -> CNN -> evaluate -> experiments -> docs/RESULTS.md
python scripts/run_all.py --skip-cnn   # skips the two CNNs (the experiments step still runs and is the slowest)
```

Step by step (same commands on every OS):

```bash
python scripts/build_manifest.py       # data/processed/manifest.csv
python scripts/audit_datasets.py       # duplicates, groups, shortcuts, EDA figures
python -m ml.split                     # grouped train/val/test + brand folds, leakage checks
python -m ml.train_classical           # Dummy, LR, SVM, RF, HGB + input gate
python -m ml.train_cnn                 # scratch CNN + MobileNetV3-Small transfer learning
python -m ml.evaluate                  # comparison, model selection, McNemar test, robustness
python -m ml.experiments               # unseen brands / manipulations, feature ablation
python scripts/write_results_doc.py    # regenerate docs/RESULTS.md from the reports
```

Generated metrics live in `ml/reports/` (committed); trained artifacts in `ml/models/`
(git-ignored — every clone trains its own).

## Run the app

Single process (API + built UI on one port):

```bash
cd frontend && npm ci && npm run build && cd ..
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/> (UI), <http://127.0.0.1:8000/docs> (OpenAPI) and
<http://127.0.0.1:8000/api/v1/health>.

Development mode (hot reload): run the `uvicorn` command above in one terminal and, in a
second terminal, `cd frontend && npm run dev` → <http://localhost:5173/> (proxies `/api`).

Without trained artifacts the API starts in **DEMO-ONLY** mode: predictions return
`503 MODEL_UNAVAILABLE`, while the processing lab and dataset pages still work.

## Analyze a logo from the command line

```bash
curl -F "file=@my_logo.png;type=image/png" http://127.0.0.1:8000/api/v1/analyze-logo
```

## Tests and quality checks

```bash
pytest -q                              # unit, data, API and real-artifact tests
ruff check .
python scripts/smoke_test.py           # starts the server and runs end-to-end checks
cd frontend && npm run lint && npm run typecheck && npm run build
```

## Faculty demo

`python scripts/prepare_demo.py` registers a few clearly-labelled (unverified) reference
images and prints a checklist; follow [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md).

## Documentation

[Abstract traceability](docs/ABSTRACT_TRACEABILITY.md) ·
[Problem statement](docs/PROBLEM_STATEMENT.md) ·
[Literature review](docs/LITERATURE_REVIEW.md) ·
[Architecture](docs/ARCHITECTURE.md) ·
[Dataset card](docs/DATASET_CARD.md) ·
[Preprocessing & features](docs/PREPROCESSING_AND_FEATURES.md) ·
[Experiments](docs/EXPERIMENTS.md) ·
[Results](docs/RESULTS.md) ·
[Model card](docs/MODEL_CARD.md) ·
[API](docs/API.md) ·
[Security & ethics](docs/SECURITY_AND_ETHICS.md) ·
[User manual](docs/USER_MANUAL.md) ·
[Testing](docs/TESTING.md) ·
[Viva Q&A](docs/VIVA_QA.md) ·
[Demo script](docs/DEMO_SCRIPT.md) ·
[Future scope](docs/FUTURE_SCOPE.md) ·
[Data sources](data/SOURCES.md)

## Data and licences

The dataset is downloaded by each user and never committed. Logos are trademarks of their
owners; this is a non-commercial academic project. See [data/SOURCES.md](data/SOURCES.md).
