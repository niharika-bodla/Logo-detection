"""Shared fixtures. The synthetic fixture model exists ONLY to unit-test code paths
(it is trained on generated shapes in a temp dir and never shipped or reported)."""

from __future__ import annotations

import hashlib
import json

import cv2
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml import config
from ml import evaluate as ev
from ml.features import FEATURE_NAMES, extract
from ml.preprocessing import letterbox

REAL_DATA = (config.DATASET_DIR / "file_mapping.csv").is_file() and config.SPLIT_CSV.is_file()
REAL_MODELS = (config.MODELS_DIR / "serving.json").is_file()


def png_bytes(rgb: np.ndarray) -> bytes:
    return cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1].tobytes()


def synthetic_logo(rng: np.random.Generator, size: int = 70) -> np.ndarray:
    img = np.full((size, size, 3), 255, np.uint8)
    color = tuple(int(c) for c in rng.integers(0, 200, 3))
    if rng.random() < 0.5:
        cv2.circle(img, (size // 2, size // 2), int(rng.integers(12, 28)), color, -1)
    else:
        a, b = rng.integers(8, 30, 2)
        cv2.rectangle(img, (int(a), int(b)), (size - int(b), size - int(a)), color, -1)
    cv2.putText(img, "AB", (18, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def rotate_black(rgb: np.ndarray, angle: float = 30) -> np.ndarray:
    h, w = rgb.shape[:2]
    return cv2.warpAffine(rgb, cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1), (w, h))


@pytest.fixture(scope="session")
def fixture_artifacts(tmp_path_factory):
    """Writes models/ + reports/ dirs with a synthetic-shape classifier and input gate."""
    from ml.train_classical import fit_ood

    root = tmp_path_factory.mktemp("fixture")
    models_dir, reports_dir = root / "models", root / "reports"
    (reports_dir / "models").mkdir(parents=True)
    models_dir.mkdir()
    rng = np.random.default_rng(0)
    real = [synthetic_logo(rng) for _ in range(30)]
    fake = [rotate_black(x) for x in real]
    canvases = [letterbox(x) for x in real + fake]
    X = np.stack([extract(c) for c in canvases])
    y = np.array([0] * 30 + [1] * 30)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, y)
    artifact = models_dir / "classical_fixture_lr.joblib"
    joblib.dump({"model": model, "model_id": "fixture_lr", "use_denoise": False, "feature_names": FEATURE_NAMES}, artifact)
    p = model.predict_proba(X)[:, 1]
    m = ev.classification_metrics(y, p)
    report = {
        "model_id": "fixture_lr", "display_name": "Unit-test fixture (synthetic shapes)", "family": "classical", "status": "trained",
        "version": "fixture_lr-test", "artifact": artifact.name, "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "trained_utc": "fixture", "dataset_id": "synthetic-unit-test-fixture", "calibration": "none (unit-test fixture)",
        "confidence_is_calibrated": False, "abstention": {"tau": 0.6}, "validation": m, "test": m, "latency_ms": {"median": 1.0},
    }
    (reports_dir / "models" / "fixture_lr.json").write_text(json.dumps(report, default=float))
    frame = pd.DataFrame({"brand": [f"b{i % 6}" for i in range(60)], "label": ["real"] * 30 + ["fake"] * 30})
    ood = fit_ood(frame, X, frame, X, canvases)
    joblib.dump(ood, models_dir / "ood_knn.joblib")
    gate = {"artifact": "ood_knn.joblib", "artifact_sha256": hashlib.sha256((models_dir / "ood_knn.joblib").read_bytes()).hexdigest()}
    (reports_dir / "input_gate.json").write_text(json.dumps(gate))
    (models_dir / "serving.json").write_text(json.dumps({"selected_model": "fixture_lr", "artifact": artifact.name}))
    return {"models_dir": models_dir, "reports_dir": reports_dir, "real": real, "fake": fake}
