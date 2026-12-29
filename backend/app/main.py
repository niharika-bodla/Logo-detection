"""LogoGuard AI - FastAPI backend.

    uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

Serves real trained artifacts only. With no trained model it runs in DEMO-ONLY mode:
the processing lab and dataset/metrics pages work, prediction endpoints return 503.
Uploads are processed in memory and never stored.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.app.schemas import AnalysisResult, BatchResponse, ErrorResponse, Health
from ml import config, reference
from ml.infer import HARD_BLOCKS, ArtifactError, Registry, analyze
from ml.lab import processing_stages
from ml.preprocessing import MAX_ASPECT, MAX_BYTES, MAX_PIXELS, MIN_SIDE, ImageRejected, decode_image

API_VERSION = "1.0.0"
CORS_ORIGINS = [o.strip() for o in os.environ.get("LOGOGUARD_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]
MAX_BATCH = int(os.environ.get("LOGOGUARD_MAX_BATCH", "8"))
TIMEOUT_S = float(os.environ.get("LOGOGUARD_TIMEOUT_S", "30"))
ALLOWED_EXT = {".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_MIME = {"image/png", "image/jpeg", "image/jpg", "image/webp", "application/octet-stream", ""}
REJECT_STATUS = {"FILE_TOO_LARGE": 413, "TOO_MANY_PIXELS": 413, "UNSUPPORTED_TYPE": 415, "TYPE_MISMATCH": 415, "EMPTY_FILE": 422, "CORRUPT_IMAGE": 422}
IMAGE_ID = re.compile(r"^kfr-\d{4}$")
FIGURE = re.compile(r"^[a-z0-9_]+\.png$")
FRONTEND_DIST = config.ROOT / "frontend" / "dist"
ERRORS = {413: {"model": ErrorResponse}, 415: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 504: {"model": ErrorResponse}}


class BodyTooLarge(Exception):
    pass


class BodyLimitMiddleware:
    """Cuts off request bodies beyond the per-route limit while they stream in, so an
    oversized upload is never fully buffered or spooled."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        limit = (MAX_BATCH if scope["path"].endswith("/analyze-batch") else 1) * MAX_BYTES + 256 * 1024
        declared = dict(scope["headers"]).get(b"content-length")
        if declared and declared.isdigit() and int(declared) > limit:
            return await _error(413, "PAYLOAD_TOO_LARGE", "Request body exceeds the upload limit.")(scope, receive, send)
        seen = 0

        async def limited_receive():
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > limit:
                    raise BodyTooLarge
            return message

        await self.app(scope, limited_receive, send)


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


def fail(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


@asynccontextmanager
async def lifespan(app: FastAPI):
    reg = Registry()
    if reg.ready:
        try:  # verify the artifact checksum and warm the default model at startup
            reg.get()
        except ArtifactError:
            pass  # requests will fail closed with 503 MODEL_UNAVAILABLE
    app.state.registry = reg
    yield


app = FastAPI(
    title="LogoGuard AI - Fake or Real Logo Detection API",
    version=API_VERSION,
    description="Research prototype. Classifies images as real-like / fake-like relative to the Kaggle Fake/Real Logo dataset, "
    "or INCONCLUSIVE. It does not verify brand authorization or product authenticity.",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["Content-Type"], allow_credentials=False)
app.add_middleware(BodyLimitMiddleware)


@app.exception_handler(BodyTooLarge)
async def _too_large(_request, _exc):
    return _error(413, "PAYLOAD_TOO_LARGE", "Request body exceeds the upload limit.")


@app.exception_handler(StarletteHTTPException)
async def _http(_request, exc):
    if isinstance(exc.detail, dict):
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)
    return _error(exc.status_code, "HTTP_ERROR", "Not found." if exc.status_code == 404 else "Request failed.")


@app.exception_handler(RequestValidationError)
async def _invalid(_request, exc):
    fields = sorted({".".join(str(p) for p in e.get("loc", [])[1:]) for e in exc.errors()})
    return JSONResponse({"error": {"code": "INVALID_REQUEST", "message": "Missing or invalid request fields.", "fields": fields}}, status_code=422)


@app.exception_handler(Exception)
async def _unexpected(_request, _exc):  # never leak stack traces or internals
    return _error(500, "INTERNAL_ERROR", "Unexpected server error.")


def registry() -> Registry:
    return app.state.registry


def require_model(model_id: str | None) -> Registry:
    reg = registry()
    if not reg.ready:
        raise fail(503, "MODEL_UNAVAILABLE", "No verified trained model is loaded; the API is in DEMO-ONLY mode. Train with scripts/run_all.py.")
    if model_id and model_id not in reg.reports:
        raise fail(404, "UNKNOWN_MODEL", "Unknown model_id; see GET /api/v1/metadata for available models.")
    return reg


def safe_name(name: str | None) -> str:
    base = re.split(r"[\\/]", name or "")[-1]
    base = re.sub(r"[^\w.\- ()]", "_", base).strip(" .")[:120]
    return base or "upload"


async def read_upload(file: UploadFile) -> tuple[bytes, str]:
    name = safe_name(file.filename)
    if Path(name).suffix.lower() not in ALLOWED_EXT:
        raise fail(415, "INVALID_EXTENSION", "Allowed extensions: .png, .jpg, .jpeg, .webp.")
    if (file.content_type or "").split(";")[0].strip().lower() not in ALLOWED_MIME:
        raise fail(415, "INVALID_MIME", "Declared content type must be image/png, image/jpeg or image/webp.")
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise fail(413, "FILE_TOO_LARGE", f"Files must be at most {MAX_BYTES // 2**20} MB.")
    return data, name


async def in_worker(fn):
    try:
        return await asyncio.wait_for(run_in_threadpool(fn), TIMEOUT_S)
    except TimeoutError:
        raise fail(504, "TIMEOUT", "Analysis took too long and was abandoned.") from None
    except ImageRejected as exc:
        raise fail(REJECT_STATUS.get(exc.code, 422), exc.code, str(exc)) from None
    except ArtifactError:
        raise fail(503, "MODEL_UNAVAILABLE", "A model artifact failed verification.") from None


def _reference_block(data: bytes, reference_id: str | None, expected_brand: str | None) -> dict | None:
    if not reference_id and not expected_brand:
        return None
    query = decode_image(data).rgb
    if reference_id:
        try:
            candidates = [reference.load_reference(reference_id)]
        except KeyError:
            raise fail(404, "UNKNOWN_REFERENCE", "Unknown reference_id; see GET /api/v1/references.") from None
    else:
        metas = [m for m in reference.list_references() if m["brand"].strip().lower() == expected_brand.strip().lower()]
        if not metas:
            return {"available": False, "reason": "No registered reference image for this brand."}
        candidates = [reference.load_reference(m["id"]) for m in metas]
    scored = [(meta, reference.compare(query, rgb)) for meta, rgb in candidates]
    meta, best = max(scored, key=lambda s: s[1]["ssim_aligned"] if s[1]["ssim_aligned"] is not None else s[1]["ssim_unaligned"])
    return {"available": True, "reference": meta, "n_references_compared": len(scored), **best}


async def _analyze(data: bytes, model_id, explain: bool, reference_id=None, expected_brand=None) -> dict:
    reg = require_model(model_id)

    def work():
        result = analyze(data, reg, model_id, explain)
        result["reference_comparison"] = _reference_block(data, reference_id, expected_brand)
        return result

    return await in_worker(work)


def read_json(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


# ----------------------------------------------------------------------------- routes


@app.get("/api/v1/health", response_model=Health)
def health():
    reg = registry()
    r = reg.reports.get(reg.default_id) if reg.default_id else None
    serving = read_json(config.MODELS_DIR / "serving.json") or {}
    return {
        "status": "ready" if reg.ready else "demo_only",
        "ready": reg.ready,
        "demo_only": not reg.ready,
        "model_loaded": reg.default_id in reg._cache,
        "default_model": None if r is None else {"id": r["model_id"], "name": r["display_name"], "version": r["version"], "family": r["family"]},
        "input_gate_ready": reg.gate is not None,
        "artifact_provenance": None
        if r is None
        else {"artifact": r["artifact"], "sha256": r["artifact_sha256"], "trained_utc": r["trained_utc"], "dataset": r["dataset_id"], "selection_objective": serving.get("selection_objective")},
        "api_version": API_VERSION,
    }


@app.get("/api/v1/metadata")
def metadata():
    reg = registry()
    refs = reference.list_references()
    return {
        "title": "LogoGuard AI - Fake or Real Logo Detection",
        "supported_types": sorted(ALLOWED_EXT),
        "limits": {"max_file_bytes": MAX_BYTES, "max_pixels": MAX_PIXELS, "min_side_px": MIN_SIDE, "max_aspect_ratio": MAX_ASPECT, "max_batch_files": MAX_BATCH, "timeout_s": TIMEOUT_S},
        "classes": {
            "real": "Dataset 'Genuine' class: logos scraped by the dataset author (upright, 70x70).",
            "fake": "Dataset 'Fake' class: the genuine images rotated 30 degrees (black corners) or downscaled 0.8x.",
        },
        "verdicts": {"REAL_LIKE": "Resembles the dataset's genuine images.", "FAKE_LIKE": "Resembles the dataset's synthetic manipulations.", "INCONCLUSIVE": "Manual verification required."},
        "uncertainty_rules": {
            "hard_input_blocks": sorted(HARD_BLOCKS),
            "out_of_distribution": (
                "INCONCLUSIVE when the kNN distance to training logos (handcrafted features, and frozen ImageNet features when available) "
                "exceeds its threshold calibrated on unseen-brand distances (99th percentile)."
            ),
            "low_confidence": "INCONCLUSIVE when max(p_real, p_fake) is below the model's validation-chosen threshold tau.",
            "ood_threshold": None if reg.gate is None else round(reg.gate.threshold, 3),
            "ood_deep_threshold": None if reg.gate is None or reg.gate.deep_threshold is None else round(reg.gate.deep_threshold, 4),
        },
        "default_model": reg.default_id,
        "available_models": [
            {"id": m, "name": r["display_name"], "family": r["family"], "version": r["version"], "abstention_tau": r["abstention"]["tau"],
             "validation_macro_f1": r["validation"]["macro_f1"], "test_macro_f1": r["test"]["macro_f1"], "latency_ms_median": r["latency_ms"]["median"],
             "explanation": "gradcam" if r["family"] != "classical" else "feature_summary"}
            for m, r in reg.reports.items()
        ],
        "reference_brands": sorted({m["brand"] for m in refs}),
        "demo_only": not reg.ready,
        "disclaimer": config.DISCLAIMER,
    }


@app.post("/api/v1/analyze-logo", response_model=AnalysisResult, responses=ERRORS)
async def analyze_logo(
    file: UploadFile = File(..., description="PNG, JPEG or WebP image"),
    model_id: str | None = Form(None),
    expected_brand: str | None = Form(None),
    reference_id: str | None = Form(None),
    explain: bool = Form(True),
):
    require_model(model_id)
    data, name = await read_upload(file)
    result = await _analyze(data, model_id, explain, reference_id, expected_brand)
    result["input"]["filename"] = name
    return result


@app.post("/api/v1/analyze-batch", response_model=BatchResponse, responses=ERRORS)
async def analyze_batch(files: list[UploadFile] = File(...), model_id: str | None = Form(None)):
    require_model(model_id)
    if len(files) > MAX_BATCH:
        raise fail(413, "TOO_MANY_FILES", f"At most {MAX_BATCH} files per batch.")
    results = []
    for f in files:
        try:
            data, name = await read_upload(f)
            result = await _analyze(data, model_id, explain=False)
            result["input"]["filename"] = name
            results.append({"filename": name, "ok": True, "result": result})
        except HTTPException as exc:
            if exc.status_code in (503, 504):
                raise
            results.append({"filename": safe_name(f.filename), "ok": False, "error": exc.detail})
    return {"n_files": len(files), "results": results}


@app.post("/api/v1/processing-lab", responses=ERRORS)
async def processing_lab(file: UploadFile = File(...)):
    data, name = await read_upload(file)

    def work():
        dec = decode_image(data)
        return processing_stages(dec) | {"input": {"filename": name, "format": dec.fmt, "width": dec.width, "height": dec.height, "had_alpha": dec.had_alpha}}

    return await in_worker(work)


@app.get("/api/v1/models/metrics")
def models_metrics():
    reports = [json.loads(p.read_text()) for p in sorted((config.REPORTS_DIR / "models").glob("*.json"))]
    status = [json.loads(p.read_text()) for p in sorted(config.REPORTS_DIR.glob("*_status.json"))]
    return {"comparison": read_json(config.REPORTS_DIR / "model_comparison.json"), "models": reports, "untrained_status": status, "served_default": registry().default_id}


@app.get("/api/v1/datasets/summary")
def datasets_summary():
    audit = read_json(config.REPORTS_DIR / "dataset_audit.json")
    if audit is None:
        raise fail(404, "DATASET_NOT_AUDITED", "Run scripts/build_manifest.py and scripts/audit_datasets.py first.")
    return {
        "audit": audit,
        "splits": read_json(config.REPORTS_DIR / "split_summary.json"),
        "download_record": read_json(config.PROCESSED_DIR / "download_record.json"),
        "figures": sorted(p.name for p in config.FIGURES_DIR.glob("*.png")) if config.FIGURES_DIR.is_dir() else [],
        "sources": {
            "primary": "https://www.kaggle.com/datasets/prosperchuks/fakereal-logo-detection-dataset",
            "generator_code": "https://github.com/ProsperChuks/logo-data-scraping-processing/blob/main/fake_logo_gen.py",
            "license_per_listing": "CC0: Public Domain (logos remain trademarks of their owners)",
        },
        "dataset_present": (config.DATASET_DIR / "file_mapping.csv").is_file(),
    }


@app.get("/api/v1/datasets/samples")
def dataset_samples(split: str = "test", per_type: int = 4):
    split_path = config.SPLIT_CSV
    if not split_path.is_file() or not (config.DATASET_DIR / "file_mapping.csv").is_file():
        return {"samples": [], "note": "Dataset not available locally."}
    import pandas as pd

    df = pd.read_csv(split_path)
    df = df[df.split == split] if split in ("train", "val", "test") else df
    n = min(max(1, min(per_type, 12)), int(df.groupby("fake_type").size().min()))
    picks = df.groupby("fake_type").sample(n=n, random_state=config.SEED)
    return {
        "note": "Sample data from the Kaggle Fake/Real Logo dataset (CC0 listing). Test-split samples were never used for training or tuning.",
        "samples": [
            {"image_id": r.image_id, "brand": r.brand, "label": r.label, "fake_type": r.fake_type, "split": r.split, "url": f"/api/v1/datasets/samples/{r.image_id}/image"}
            for r in picks.itertuples()
        ],
    }


@app.get("/api/v1/datasets/samples/{image_id}/image")
def dataset_sample_image(image_id: str):
    if not IMAGE_ID.match(image_id) or not config.MANIFEST_CSV.is_file():
        raise fail(404, "UNKNOWN_SAMPLE", "Unknown sample id.")
    import pandas as pd

    m = pd.read_csv(config.MANIFEST_CSV, usecols=["image_id", "rel_path"])
    row = m[m.image_id == image_id]
    path = config.DATASET_DIR / row.rel_path.iloc[0] if len(row) else None
    if path is None or not path.is_file():
        raise fail(404, "UNKNOWN_SAMPLE", "Unknown sample id.")
    return Response(path.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/v1/references")
def references():
    return {"references": reference.list_references(), "caveats": reference.CAVEATS}


@app.get("/api/v1/references/{ref_id}/image")
def reference_image(ref_id: str):
    try:
        reference.load_reference(ref_id)
    except KeyError:
        raise fail(404, "UNKNOWN_REFERENCE", "Unknown reference id.") from None
    return FileResponse(config.REFERENCES_DIR / f"{ref_id}.png", media_type="image/png")


@app.get("/api/v1/experiments")
def experiments():
    audit = read_json(config.REPORTS_DIR / "dataset_audit.json") or {}
    splits = read_json(config.REPORTS_DIR / "split_summary.json") or {}
    return {
        "experiments": read_json(config.REPORTS_DIR / "experiments.json"),
        "robustness": read_json(config.REPORTS_DIR / "robustness.json"),
        "denoise_ablation": read_json(config.REPORTS_DIR / "denoise_ablation.json"),
        "input_gate": read_json(config.REPORTS_DIR / "input_gate.json"),
        "shortcut_probes": audit.get("shortcut_probes_group_cv"),
        "leakage_checks": {"main": splits.get("main_leakage_checks"), "brand_folds": splits.get("brand_fold_leakage_checks")},
        "model_comparison": read_json(config.REPORTS_DIR / "model_comparison.json"),
    }


@app.get("/api/v1/reports/figures/{name}")
def figure(name: str):
    path = config.FIGURES_DIR / name
    if not FIGURE.match(name) or not path.is_file():
        raise fail(404, "UNKNOWN_FIGURE", "Unknown figure.")
    return FileResponse(path, media_type="image/png")


if FRONTEND_DIST.is_dir():  # single-process demo: the built React app at http://127.0.0.1:8000/
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="ui")
