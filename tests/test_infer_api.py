"""Inference + API contract. Uses the synthetic fixture model for code paths (works in
CI without the dataset); tests marked real_models exercise the trained artifacts."""

import io
import json
import shutil
import tempfile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from conftest import REAL_DATA, REAL_MODELS, png_bytes, rotate_black, synthetic_logo
from ml import config
from ml.infer import ArtifactError, Registry, analyze


@pytest.fixture()
def fixture_registry(fixture_artifacts):
    return Registry(fixture_artifacts["models_dir"], fixture_artifacts["reports_dir"])


@pytest.fixture()
def client(fixture_registry):
    from backend.app.main import app

    with TestClient(app) as c:
        app.state.registry = fixture_registry
        yield c


# ------------------------------------------------------------------ inference core


def test_fixture_registry_is_ready_and_predicts_both_classes(fixture_registry, fixture_artifacts):
    assert fixture_registry.ready
    real = analyze(png_bytes(synthetic_logo(np.random.default_rng(99))), fixture_registry)
    fake = analyze(png_bytes(rotate_black(synthetic_logo(np.random.default_rng(99)))), fixture_registry)
    for r in (real, fake):
        if r["probabilities"]:
            assert r["probabilities"]["real"] + r["probabilities"]["fake"] == pytest.approx(1, abs=1e-3)
        assert r["model"]["version"] == "fixture_lr-test"
    assert real["probabilities"]["fake"] < fake["probabilities"]["fake"]


def test_low_confidence_and_ood_become_inconclusive(fixture_registry):
    noise = np.random.default_rng(5).integers(0, 256, (90, 90, 3), dtype=np.uint8)
    r = analyze(png_bytes(noise), fixture_registry)
    assert r["status"] == "INCONCLUSIVE" and r["verdict"] == "INCONCLUSIVE"
    assert "OUT_OF_DISTRIBUTION" in {b["code"] for b in r["inconclusive_reasons"]}
    assert r["probabilities_reliable"] is False


def test_blank_image_never_runs_the_model(fixture_registry):
    r = analyze(png_bytes(np.full((80, 80, 3), 200, np.uint8)), fixture_registry)
    assert r["probabilities"] is None and r["inconclusive_reasons"][0]["code"] == "BLANK_IMAGE"


def test_tampered_artifact_is_refused(fixture_artifacts, tmp_path):
    models = tmp_path / "models"
    shutil.copytree(fixture_artifacts["models_dir"], models)
    with open(models / "classical_fixture_lr.joblib", "ab") as f:
        f.write(b"tamper")
    reg = Registry(models, fixture_artifacts["reports_dir"])
    with pytest.raises(ArtifactError):
        reg.get()


def test_missing_artifacts_mean_not_ready(tmp_path):
    (tmp_path / "reports" / "models").mkdir(parents=True)
    reg = Registry(tmp_path / "models", tmp_path / "reports")
    assert not reg.ready and reg.default_id is None


# ------------------------------------------------------------------ API


def _post(client, data: bytes, name="logo.png", ctype="image/png", **form):
    return client.post("/api/v1/analyze-logo", files={"file": (name, data, ctype)}, data=form)


def test_health_and_metadata(client):
    h = client.get("/api/v1/health").json()
    assert h["ready"] and not h["demo_only"] and h["default_model"]["id"] == "fixture_lr"
    m = client.get("/api/v1/metadata").json()
    assert m["available_models"][0]["id"] == "fixture_lr" and ".png" in m["supported_types"]


def test_analyze_logo_returns_schema(client):
    r = _post(client, png_bytes(synthetic_logo(np.random.default_rng(7))))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] in ("ANALYZED", "INCONCLUSIVE") and body["disclaimer"]
    assert body["input"]["filename"] == "logo.png" and body["explanation"]["method"] == "feature_summary"


@pytest.mark.parametrize(
    "name,ctype,data,status,code",
    [
        ("logo.gif", "image/gif", b"GIF89a....", 415, "INVALID_EXTENSION"),
        ("logo.png", "text/html", b"<html>", 415, "INVALID_MIME"),
        ("logo.png", "image/png", b"definitely not an image", 415, "UNSUPPORTED_TYPE"),
        ("logo.png", "image/png", b"", 422, "EMPTY_FILE"),
    ],
)
def test_rejects_invalid_uploads(client, name, ctype, data, status, code):
    r = _post(client, data, name, ctype)
    assert r.status_code == status and r.json()["error"]["code"] == code
    assert "Traceback" not in r.text


def test_rejects_decompression_bomb_and_oversized_body(client):
    buf = io.BytesIO()
    Image.new("L", (5000, 4000)).save(buf, "PNG")
    r = _post(client, buf.getvalue())
    assert r.status_code == 413 and r.json()["error"]["code"] == "TOO_MANY_PIXELS"
    r = _post(client, b"\x89PNG\r\n\x1a\n" + b"\x00" * (7 * 2**20))
    assert r.status_code == 413


def test_malicious_filename_is_sanitized(client):
    r = _post(client, png_bytes(synthetic_logo(np.random.default_rng(8))), name="../../etc/<script>passwd.png")
    assert r.status_code == 200
    assert r.json()["input"]["filename"] == "_script_passwd.png"


def test_missing_model_is_503(client, tmp_path):
    (tmp_path / "r" / "models").mkdir(parents=True)
    client.app.state.registry = Registry(tmp_path / "m", tmp_path / "r")
    r = _post(client, png_bytes(synthetic_logo(np.random.default_rng(9))))
    assert r.status_code == 503 and r.json()["error"]["code"] == "MODEL_UNAVAILABLE"
    assert client.get("/api/v1/health").json()["demo_only"] is True
    # processing lab still works in demo-only mode
    lab = client.post("/api/v1/processing-lab", files={"file": ("a.png", png_bytes(synthetic_logo(np.random.default_rng(9))), "image/png")})
    assert lab.status_code == 200 and len(lab.json()["stages"]) >= 10


def test_unknown_model_and_reference(client):
    data = png_bytes(synthetic_logo(np.random.default_rng(10)))
    assert _post(client, data, model_id="nope").json()["error"]["code"] == "UNKNOWN_MODEL"
    assert _post(client, data, reference_id="../../secret").json()["error"]["code"] == "UNKNOWN_REFERENCE"


def test_batch_limits_and_independent_results(client):
    good = ("a.png", png_bytes(synthetic_logo(np.random.default_rng(11))), "image/png")
    bad = ("b.png", b"nope", "image/png")
    r = client.post("/api/v1/analyze-batch", files=[("files", good), ("files", bad)])
    assert r.status_code == 200
    res = r.json()["results"]
    assert res[0]["ok"] and not res[1]["ok"] and res[1]["error"]["code"] == "UNSUPPORTED_TYPE"
    r = client.post("/api/v1/analyze-batch", files=[("files", good)] * 9)
    assert r.status_code == 413


def test_timeout_returns_504(client, monkeypatch):
    import time

    import backend.app.main as main

    monkeypatch.setattr(main, "TIMEOUT_S", 0.05)
    monkeypatch.setattr(main, "analyze", lambda *a, **k: time.sleep(0.5))
    r = _post(client, png_bytes(synthetic_logo(np.random.default_rng(12))))
    assert r.status_code == 504 and r.json()["error"]["code"] == "TIMEOUT"


def test_cors_only_for_configured_origin(client):
    ok = client.get("/api/v1/health", headers={"Origin": "http://localhost:5173"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    evil = client.get("/api/v1/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in evil.headers


def test_uploads_are_not_written_to_disk(client, monkeypatch, tmp_path):
    spool = tmp_path / "spool"
    spool.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(spool))
    def snapshot():
        return {p for d in (config.ROOT / "data", config.ROOT / "backend") for p in d.rglob("*") if "__pycache__" not in p.parts}

    before = snapshot()
    r = _post(client, png_bytes(synthetic_logo(np.random.default_rng(13))))
    assert r.status_code == 200
    assert not list(spool.iterdir()) and snapshot() == before


def test_unknown_route_is_json_404(client):
    r = client.get("/api/v1/does-not-exist")
    assert r.status_code == 404 and r.json()["error"]["code"] == "HTTP_ERROR"


@pytest.mark.skipif(not REAL_DATA, reason="real dataset not downloaded")
def test_dataset_samples_cover_all_types_and_serve_images(client):
    r = client.get("/api/v1/datasets/samples?split=test&per_type=2")
    assert r.status_code == 200, r.text
    samples = r.json()["samples"]
    assert len(samples) == 6 and {s["fake_type"] for s in samples} == {"none", "rotate_30", "scale_0.8"}
    assert all(s["split"] == "test" for s in samples)
    img = client.get(samples[0]["url"])
    assert img.status_code == 200 and img.content[:3] == b"\xff\xd8\xff"
    assert client.get("/api/v1/datasets/samples/kfr-9999/image").status_code == 404
    assert client.get("/api/v1/datasets/samples/not-an-id/image").status_code == 404


# ------------------------------------------------------------------ real trained artifacts


@pytest.mark.skipif(not (REAL_DATA and REAL_MODELS), reason="trained artifacts not present")
def test_real_model_on_real_test_image():
    import pandas as pd

    reg = Registry()
    assert reg.ready
    split = pd.read_csv(config.SPLIT_CSV)
    row = split[(split.split == "test") & (split.fake_type == "rotate_30")].iloc[0]
    r = analyze((config.DATASET_DIR / row.rel_path).read_bytes(), reg, explain=True)
    report = json.loads((config.REPORTS_DIR / "models" / f"{reg.default_id}.json").read_text())
    assert r["model"]["version"] == report["version"]
    assert r["probabilities"] is not None and r["explanation"]["available"]
    assert r["abstention_threshold"] == report["abstention"]["tau"]


@pytest.mark.skipif(not (REAL_DATA and REAL_MODELS), reason="trained artifacts not present")
def test_real_gate_rejects_natural_photo():
    from sklearn.datasets import load_sample_images

    photo = np.ascontiguousarray(load_sample_images().images[0][100:300, 150:350])
    r = analyze(png_bytes(photo), Registry(), explain=False)
    assert r["verdict"] == "INCONCLUSIVE"
    assert "OUT_OF_DISTRIBUTION" in {b["code"] for b in r["inconclusive_reasons"]}
    assert r["ood"]["deep_score"] > r["ood"]["deep_threshold"]
