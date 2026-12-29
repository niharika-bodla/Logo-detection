"""Response schemas (documented in OpenAPI at /docs)."""

from typing import Any, Literal

from pydantic import BaseModel


class Reason(BaseModel):
    code: str
    message: str


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody


class AnalysisResult(BaseModel):
    analysis_id: str
    status: Literal["ANALYZED", "INCONCLUSIVE"]
    verdict: Literal["REAL_LIKE", "FAKE_LIKE", "INCONCLUSIVE"]
    label_for_research: Literal["real", "fake"] | None
    probabilities: dict[str, float] | None
    probabilities_reliable: bool
    confidence: float | None
    confidence_is_calibrated: bool
    calibration_method: str
    abstention_threshold: float
    inconclusive_reasons: list[Reason]
    quality_warnings: list[Reason]
    input: dict[str, Any]
    ood: dict[str, Any]
    model: dict[str, Any]
    diagnostics: dict[str, Any]
    diagnostics_reference: dict[str, Any]
    explanation: dict[str, Any]
    reference_comparison: dict[str, Any] | None
    timings_ms: dict[str, float]
    disclaimer: str
    timestamp_utc: str


class BatchItem(BaseModel):
    filename: str
    ok: bool
    result: AnalysisResult | None = None
    error: ErrorBody | None = None


class BatchResponse(BaseModel):
    n_files: int
    results: list[BatchItem]


class Health(BaseModel):
    status: Literal["ready", "demo_only"]
    ready: bool
    demo_only: bool
    model_loaded: bool
    default_model: dict[str, Any] | None
    input_gate_ready: bool
    artifact_provenance: dict[str, Any] | None
    api_version: str
