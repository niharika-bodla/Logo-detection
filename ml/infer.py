"""Inference: load hash-verified local artifacts and analyze one image.

Pipeline per request: secure decode -> input-suitability gate (quality checks + kNN
out-of-distribution score) -> calibrated model probability -> abstention ->
explanation. Used by the API and by the robustness evaluation, so both exercise the
exact same code path.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics.pairwise import euclidean_distances

from ml import config
from ml.features import diagnostics, extract
from ml.preprocessing import CANVAS, decode_image, denoise, input_checks, letterbox

HARD_BLOCKS = {"TOO_SMALL", "EXTREME_ASPECT_RATIO", "BLANK_IMAGE", "TOO_BLURRY"}  # model is not run at all


class ArtifactError(RuntimeError):
    """A trained artifact is missing or fails its recorded SHA-256 checksum."""


def _verified(path: Path, sha256: str) -> Path:
    if not path.is_file():
        raise ArtifactError(f"missing artifact {path.name}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise ArtifactError(f"checksum mismatch for {path.name}")
    return path


class ClassicalPredictor:
    def __init__(self, report: dict, models_dir: Path):
        bundle = joblib.load(_verified(models_dir / report["artifact"], report["artifact_sha256"]))
        self.model, self.use_denoise, self.report = bundle["model"], bundle["use_denoise"], report

    def predict(self, rgb: np.ndarray) -> float:
        canvas = letterbox(rgb, CANVAS)
        if self.use_denoise:
            canvas = denoise(canvas)
        return float(self.model.predict_proba(extract(canvas)[None])[0, 1])

    def explain(self, rgb: np.ndarray, class_idx: int) -> dict:
        return {
            "method": "feature_summary",
            "available": True,
            "global_feature_group_importance": self.report.get("permutation_importance_groups"),
            "top_features": self.report.get("permutation_importance_top_features"),
            "note": "Handcrafted-feature model: importances are global (validation permutation importance); "
            "the per-image diagnostics below show this image's measured colour/edge/shape values.",
        }


class CNNPredictor:
    def __init__(self, report: dict, models_dir: Path):
        import torch  # lazy: a classical-only deployment never imports torch

        from ml import train_cnn

        ckpt = torch.load(_verified(models_dir / report["artifact"], report["artifact_sha256"]), map_location="cpu", weights_only=True)
        self.torch, self.cnn = torch, train_cnn
        self.model = train_cnn.build(ckpt["arch"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.size, self.temperature, self.report = ckpt["input_size"], ckpt["temperature"], report
        self.lock = threading.Lock()  # ponytail: one lock per model (Grad-CAM hooks); fine for demo concurrency

    def predict(self, rgb: np.ndarray) -> float:
        with self.lock, self.torch.no_grad():
            logits = self.model(self.cnn.to_input(letterbox(rgb, self.size))[None])
            return float(self.torch.softmax(logits / self.temperature, 1)[0, 1])

    def explain(self, rgb: np.ndarray, class_idx: int) -> dict:
        from ml.explain import gradcam, overlay, png_base64

        canvas = letterbox(rgb, self.size)
        with self.lock:
            cam = gradcam(self.model, self.cnn.to_input(canvas)[None], self.cnn.gradcam_layer(self.model), class_idx)
        return {
            "method": "gradcam",
            "available": True,
            "target_class": config.CLASSES[class_idx],
            "layer": "features[-1] (last convolutional block)",
            "heatmap_png_base64": png_base64(overlay(canvas, cam)),
            "note": "Grad-CAM shows where the network's evidence for its predicted class is concentrated. "
            "It is model attention, not visual proof of forgery.",
        }


class InputGate:
    """Blur floor + kNN distance to training images in standardized feature space."""

    def __init__(self, models_dir: Path, reports_dir: Path):
        meta = json.loads((reports_dir / "input_gate.json").read_text())
        b = joblib.load(_verified(models_dir / meta["artifact"], meta["artifact_sha256"]))
        self.scaler, self.ref, self.k = b["scaler"], b["reference"], b["k"]
        self.threshold, self.blur_floor, self.reference_stats = b["threshold"], b["blur_floor"], b["reference_stats"]
        self.embedder = self.deep_threshold = None
        if "deep" in b and "deep" in meta:  # optional second score on frozen ImageNet features
            import torch

            from ml.train_cnn import Embedder

            weights = _verified(models_dir / meta["deep"]["artifact"], meta["deep"]["artifact_sha256"])
            self.embedder = Embedder(torch.load(weights, map_location="cpu", weights_only=True))
            self.deep_ref, self.deep_threshold = b["deep"]["reference"], b["deep"]["threshold"]
            self.lock = threading.Lock()

    def score(self, canvas: np.ndarray) -> float:
        q = self.scaler.transform(extract(canvas)[None]).astype(np.float32)
        return float(np.sort(euclidean_distances(q, self.ref)[0])[: self.k].mean())

    def deep_score(self, rgb: np.ndarray) -> float | None:
        if self.embedder is None:
            return None
        with self.lock:
            z = self.embedder([letterbox(rgb, 224)])
        return float(np.sort(euclidean_distances(z, self.deep_ref)[0])[: self.k].mean())


class Registry:
    """Discovers trained models from their reports; loads (and verifies) lazily."""

    def __init__(self, models_dir: Path = config.MODELS_DIR, reports_dir: Path = config.REPORTS_DIR):
        self.models_dir, self.reports_dir = models_dir, reports_dir
        self.reports = {}
        for p in sorted((reports_dir / "models").glob("*.json")):
            r = json.loads(p.read_text())
            if r.get("status") == "trained" and (models_dir / r["artifact"]).is_file():
                self.reports[r["model_id"]] = r
        serving = models_dir / "serving.json"
        selected = json.loads(serving.read_text())["selected_model"] if serving.is_file() else None
        self.default_id = selected if selected in self.reports else None
        self._cache: dict[str, object] = {}
        self._lock = threading.Lock()
        try:
            self.gate = InputGate(models_dir, reports_dir)
            self.gate_error = None
        except (OSError, KeyError, ArtifactError, json.JSONDecodeError) as exc:
            self.gate, self.gate_error = None, str(exc)

    @property
    def ready(self) -> bool:
        return self.default_id is not None and self.gate is not None

    def get(self, model_id: str | None = None):
        model_id = model_id or self.default_id
        if model_id not in self.reports:
            raise KeyError(model_id)
        with self._lock:
            if model_id not in self._cache:
                r = self.reports[model_id]
                cls = ClassicalPredictor if r["family"] == "classical" else CNNPredictor
                self._cache[model_id] = cls(r, self.models_dir)
        return self._cache[model_id]


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 2)


def analyze(data: bytes, registry: Registry, model_id: str | None = None, explain: bool = True) -> dict:
    """Raises preprocessing.ImageRejected for undecodable/unsafe input; otherwise returns
    an ANALYZED or INCONCLUSIVE result. Nothing is written to disk."""
    timings = {}
    t = time.perf_counter()
    dec = decode_image(data)
    timings["decode"] = _ms(t)
    t = time.perf_counter()
    canvas = letterbox(dec.rgb, CANVAS)
    gate = registry.gate
    blocks, warnings = input_checks(dec, canvas, gate.blur_floor)
    hard = any(b["code"] in HARD_BLOCKS for b in blocks)
    ood_score = None if hard else gate.score(canvas)
    deep_score = None if hard else gate.deep_score(dec.rgb)
    far = []
    if ood_score is not None and ood_score > gate.threshold:
        far.append(f"handcrafted-feature distance {ood_score:.1f} > {gate.threshold:.1f}")
    if deep_score is not None and deep_score > gate.deep_threshold:
        far.append(f"pretrained-feature distance {deep_score:.3f} > {gate.deep_threshold:.3f}")
    if far:
        blocks.append({"code": "OUT_OF_DISTRIBUTION", "message": "Image is unlike the training logos (" + "; ".join(far) + ")."})
    diag = diagnostics(canvas)
    sharp_ref = [gate.reference_stats[c]["sharpness_log_laplacian_var"]["p95"] for c in config.CLASSES]
    if diag["sharpness_log_laplacian_var"] > max(sharp_ref) + 0.5:  # training logos are 70 px images upscaled to the canvas
        warnings.append({"code": "SHARPER_THAN_TRAINING", "message": "Much sharper than the 70 px training logos (resolution shift); verdicts on high-resolution inputs are less reliable."})
    timings["normalize_and_gate"] = _ms(t)

    predictor = registry.get(model_id)
    report = predictor.report
    tau = report["abstention"]["tau"]
    result = {
        "analysis_id": str(uuid.uuid4()),
        "status": "INCONCLUSIVE",
        "verdict": "INCONCLUSIVE",
        "label_for_research": None,
        "probabilities": None,
        "probabilities_reliable": False,
        "confidence": None,
        "confidence_is_calibrated": report["confidence_is_calibrated"],
        "calibration_method": report["calibration"],
        "abstention_threshold": tau,
        "inconclusive_reasons": blocks,
        "quality_warnings": warnings,
        "input": {"format": dec.fmt, "width": dec.width, "height": dec.height, "had_alpha": dec.had_alpha, "exif_rotated": dec.exif_rotated, "bytes": len(data)},
        "ood": {
            "score": None if ood_score is None else round(ood_score, 3), "threshold": round(gate.threshold, 3),
            "deep_score": None if deep_score is None else round(deep_score, 4),
            "deep_threshold": None if gate.deep_threshold is None else round(gate.deep_threshold, 4),
            "in_distribution": ood_score is not None and not far,
        },
        "model": {
            "id": report["model_id"], "name": report["display_name"], "version": report["version"],
            "family": report["family"], "dataset": report["dataset_id"], "is_default": report["model_id"] == registry.default_id,
        },
        "diagnostics": diag,
        "diagnostics_reference": gate.reference_stats,
        "explanation": {"available": False, "method": None, "note": "Model was not run."},
        "reference_comparison": None,
        "timings_ms": timings,
        "disclaimer": config.DISCLAIMER,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if hard:
        return result
    t = time.perf_counter()
    p_fake = predictor.predict(dec.rgb)
    timings["inference"] = _ms(t)
    idx = int(p_fake >= 0.5)
    conf = max(p_fake, 1 - p_fake)
    result.update(
        probabilities={"real": round(1 - p_fake, 4), "fake": round(p_fake, 4)},
        confidence=round(conf, 4),
        label_for_research=config.CLASSES[idx],
    )
    if conf < tau:
        blocks.append({"code": "LOW_CONFIDENCE", "message": f"Calibrated confidence {conf:.2f} is below the validation-chosen threshold {tau:.2f}."})
    if not blocks:
        result.update(status="ANALYZED", verdict="FAKE_LIKE" if idx else "REAL_LIKE", probabilities_reliable=True)
    if explain:
        t = time.perf_counter()
        result["explanation"] = predictor.explain(dec.rgb, idx)
        timings["interpretation"] = _ms(t)
    else:
        result["explanation"] = {"available": False, "method": None, "note": "Explanation not requested."}
    return result
