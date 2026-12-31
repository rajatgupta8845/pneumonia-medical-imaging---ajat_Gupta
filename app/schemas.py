"""Pydantic models describing the API and agent input/output contracts.

These double as the *interface documentation* for every agent: each agent
consumes and produces these typed structures, which keeps the agentic pipeline
loosely coupled and easy to test.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from app.constants import DISCLAIMER

__all_disclaimer__ = DISCLAIMER  # re-exported for backwards compatibility


class Detection(BaseModel):
    """A single detected region (pneumonia / lung opacity)."""

    label: str = Field(..., description="Class label, e.g. 'lung_opacity'.")
    box_xyxy: List[float] = Field(..., min_length=4, max_length=4)
    confidence: float = Field(..., ge=0.0, le=1.0)


class DetectionResult(BaseModel):
    """Output of the pneumonia detector."""

    detections: List[Detection] = Field(default_factory=list)
    image_width: int
    image_height: int
    model_available: bool = Field(
        ..., description="False when running on placeholder/mock weights."
    )


class PneumothoraxResult(BaseModel):
    """Output of the pneumothorax segmenter."""

    present: bool
    mask_area_fraction: float = Field(0.0, ge=0.0, le=1.0)
    bounding_boxes: List[List[float]] = Field(default_factory=list)
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    model_available: bool


class ClassificationResult(BaseModel):
    """Multi-label classifier probabilities."""

    probabilities: Dict[str, float] = Field(default_factory=dict)
    model_available: bool


class SeverityResult(BaseModel):
    """Output of the severity / criticality agent."""

    severity_class: str = Field(..., description="Low | Moderate | High | Critical")
    severity_score_0_to_100: float = Field(..., ge=0.0, le=100.0)
    reasons: List[str] = Field(default_factory=list)
    uncertainty_flags: List[str] = Field(default_factory=list)
    urgent_review_flag: bool = False


class InferenceResponse(BaseModel):
    """Aggregate inference output returned by ``/inference``."""

    request_id: str
    filename: str
    detection: DetectionResult
    pneumothorax: PneumothoraxResult
    classification: ClassificationResult
    severity: SeverityResult
    confidence: float = Field(..., ge=0.0, le=1.0)
    uncertainty: float = Field(..., ge=0.0, le=1.0)
    safety_warning: str = DISCLAIMER
    disclaimer: str = DISCLAIMER


class EmbeddingResponse(BaseModel):
    """Embedding summary returned by ``/embedding``."""

    request_id: str
    image_embedding_dim: int
    image_embedding_norm: float
    image_embedding_preview: List[float]
    text_embedding_dim: Optional[int] = None
    text_embedding_norm: Optional[float] = None
    text_embedding_preview: Optional[List[float]] = None
    model_available: bool
    disclaimer: str = DISCLAIMER


class SimilarCase(BaseModel):
    """A retrieved similar case from the vector store."""

    case_id: str
    score: float
    metadata: Dict[str, str] = Field(default_factory=dict)


class ReportSection(BaseModel):
    """One titled section of the preliminary report."""

    title: str
    content: str


class EvidenceRow(BaseModel):
    """A single row of the evidence table backing the report."""

    finding: str
    source: str
    value: str
    confidence: Optional[float] = None


class ReportResponse(BaseModel):
    """Structured preliminary report returned by ``/report``."""

    request_id: str
    sections: List[ReportSection]
    evidence: List[EvidenceRow]
    similar_cases: List[SimilarCase] = Field(default_factory=list)
    severity: SeverityResult
    plain_text: str
    disclaimer: str = DISCLAIMER


class HealthResponse(BaseModel):
    """Response for ``/health``."""

    status: str
    version: str
    device: str


class ModelStatus(BaseModel):
    """Availability + source of a single model wrapper."""

    name: str
    weights_path: str
    weights_present: bool
    running_mode: str  # "fine_tuned" | "pretrained_base" | "mock"


class ModelStatusResponse(BaseModel):
    """Response for ``/models/status``."""

    models: List[ModelStatus]
    disclaimer: str = DISCLAIMER


class DatasetStatus(BaseModel):
    """Validation result for a single dataset."""

    name: str
    present: bool
    root: str
    messages: List[str] = Field(default_factory=list)


class DatasetPrepResponse(BaseModel):
    """Response for ``/datasets/prepare``."""

    datasets: List[DatasetStatus]
    disclaimer: str = DISCLAIMER
