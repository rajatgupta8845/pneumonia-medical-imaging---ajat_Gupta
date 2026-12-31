"""FastAPI backend for the pneumonia_pneumothorax_ai research prototype.

Endpoints
---------
GET  /health                 Liveness + device report.
GET  /models/status          Availability/mode of every model wrapper.
POST /upload                 Store an uploaded image, return a file token.
POST /inference              Full image analysis (detection/ptx/cls/severity).
POST /severity               Severity scoring from precomputed agent outputs.
POST /report                 Grounded preliminary report (+ validation).
POST /embedding              Image/text embeddings + similar-case retrieval.
POST /datasets/prepare       Validate local dataset availability.

Every response carries the research-prototype disclaimer. Inference results are
persisted as JSON under ``settings.output_dir``.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from app import __version__
from app.agents import DatasetAgent, Orchestrator, SeverityAgent
from app.logging_config import get_logger
from app.models.base import resolve_device
from app.schemas import (
    DISCLAIMER,
    DatasetPrepResponse,
    HealthResponse,
    ModelStatus,
    ModelStatusResponse,
)
from app.utils import image_io
from config import settings

logger = get_logger(__name__)

app = FastAPI(
    title="pneumonia_pneumothorax_ai",
    version=__version__,
    description=(
        "Clinical decision-support RESEARCH PROTOTYPE for chest X-ray analysis. "
        "NOT a medical device. All outputs require qualified clinician review."
    ),
)

# One shared orchestrator (models load lazily on first use).
_orchestrator: Optional[Orchestrator] = None


def get_orchestrator() -> Orchestrator:
    """Return a lazily-created singleton orchestrator."""
    global _orchestrator
    if _orchestrator is None:
        settings.ensure_dirs()
        _orchestrator = Orchestrator()
    return _orchestrator


def _strip_internal(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Remove non-serialisable internal values (numpy arrays etc.) at any depth."""
    payload.pop("_prepared", None)
    return _to_json(payload)


def _to_json(value: Any) -> Any:
    """Copy ``value`` without its arrays, with numpy numbers as plain ones."""
    if isinstance(value, dict):
        return {k: _to_json(v) for k, v in value.items() if not isinstance(v, np.ndarray)}
    if isinstance(value, (list, tuple)):
        return [_to_json(v) for v in value if not isinstance(v, np.ndarray)]
    return value.item() if isinstance(value, np.generic) else value


def _save_json(request_id: str, name: str, payload: Dict[str, Any]) -> Path:
    """Persist a payload to ``output_dir`` as ``<name>_<request_id>.json``."""
    settings.ensure_dirs()
    out_path = settings.output_dir / f"{name}_{request_id}.json"
    out_path.write_text(json.dumps(payload, indent=2, default=str))
    logger.info("saved %s", out_path)
    return out_path


@app.on_event("startup")
def _startup() -> None:
    settings.ensure_dirs()
    logger.info("backend starting (version=%s, device=%s)", __version__, resolve_device())


# -- Health & status ----------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness probe used by Docker healthchecks and the frontend."""
    return HealthResponse(status="ok", version=__version__, device=resolve_device())


@app.get("/models/status", response_model=ModelStatusResponse)
def models_status() -> ModelStatusResponse:
    """Report each model's weight presence and running mode."""
    orch = get_orchestrator()
    wrappers = [
        orch.detection.detector,
        orch.pneumothorax.segmenter,
        orch.classifier.classifier,
        orch.embedding.image_model,
        orch.embedding.text_model,
    ]
    statuses: List[ModelStatus] = []
    for w in wrappers:
        w.load()
        statuses.append(
            ModelStatus(
                name=w.name,
                weights_path=str(w.weights_path) if w.weights_filename else "(hub model)",
                weights_present=w.weights_present,
                running_mode=w.running_mode,
            )
        )
    return ModelStatusResponse(models=statuses)


# -- Upload -------------------------------------------------------------------
@app.post("/upload")
async def upload(file: UploadFile = File(...)) -> JSONResponse:
    """Store an uploaded image and return a token usable by other endpoints."""
    if not image_io.is_supported(file.filename or ""):
        raise HTTPException(status_code=400, detail="Unsupported file format.")
    try:
        content = await file.read()
        token = uuid.uuid4().hex
        settings.ensure_dirs()
        dest = settings.output_dir / f"upload_{token}{Path(file.filename).suffix.lower()}"
        dest.write_bytes(content)
        return JSONResponse(
            {"token": token, "filename": file.filename, "path": str(dest), "disclaimer": DISCLAIMER}
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("upload failed")
        raise HTTPException(status_code=500, detail=f"Upload failed: {exc}") from exc


# -- Inference ----------------------------------------------------------------
@app.post("/inference")
async def inference(
    file: UploadFile = File(...), clinical_notes: str = Form("")
) -> JSONResponse:
    """Run full analysis on an uploaded image and persist the JSON result."""
    if not image_io.is_supported(file.filename or ""):
        raise HTTPException(status_code=400, detail="Unsupported file format.")
    try:
        content = await file.read()
        orch = get_orchestrator()
        result = orch.analyze(
            filename=file.filename, content=content, clinical_notes=clinical_notes
        )
        result = _strip_internal(result)
        result["safety_warning"] = DISCLAIMER
        result["disclaimer"] = DISCLAIMER
        _save_json(result["request_id"], "inference", result)
        return JSONResponse(result)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("inference failed")
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc


# -- Severity -----------------------------------------------------------------
@app.post("/severity")
def severity(payload: Dict[str, Any] = Body(...)) -> JSONResponse:
    """Score severity from precomputed detection/ptx/classification dicts."""
    try:
        agent = SeverityAgent()
        result = agent(
            detection=payload.get("detection", {}),
            pneumothorax=payload.get("pneumothorax", {}),
            classification=payload.get("classification", {}),
            clinical_notes=payload.get("clinical_notes", ""),
        )
        result["disclaimer"] = DISCLAIMER
        return JSONResponse(result)
    except Exception as exc:  # noqa: BLE001
        logger.exception("severity scoring failed")
        raise HTTPException(status_code=500, detail=f"Severity failed: {exc}") from exc


# -- Report -------------------------------------------------------------------
@app.post("/report")
async def report(
    file: UploadFile = File(...), clinical_notes: str = Form(""), k: int = Form(5)
) -> JSONResponse:
    """Generate and validate a grounded preliminary report."""
    if not image_io.is_supported(file.filename or ""):
        raise HTTPException(status_code=400, detail="Unsupported file format.")
    try:
        content = await file.read()
        orch = get_orchestrator()
        result = orch.generate_report(
            filename=file.filename, content=content, clinical_notes=clinical_notes, k=k
        )
        result["disclaimer"] = DISCLAIMER
        _save_json(result["request_id"], "report", result)
        return JSONResponse(result)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("report generation failed")
        raise HTTPException(status_code=500, detail=f"Report failed: {exc}") from exc


# -- Embedding ----------------------------------------------------------------
@app.post("/embedding")
async def embedding(
    file: Optional[UploadFile] = File(None),
    text: str = Form(""),
    k: int = Form(5),
) -> JSONResponse:
    """Return image/text embedding summaries and similar-case retrieval."""
    try:
        orch = get_orchestrator()
        content = await file.read() if file is not None else None
        filename = file.filename if file is not None else "text_only"
        result = orch.embed(filename=filename, content=content, text=text or None, k=k)

        emb = result["embedding"]
        img_emb = emb.get("image_embedding")
        txt_emb = emb.get("text_embedding")

        def summarise(vec: Optional[np.ndarray]) -> Dict[str, Any]:
            if vec is None:
                return {}
            return {
                "dim": int(vec.shape[0]),
                "norm": float(np.linalg.norm(vec)),
                "preview": [round(float(x), 4) for x in vec[:8]],
            }

        response = {
            "request_id": result["request_id"],
            "image_embedding": summarise(img_emb),
            "text_embedding": summarise(txt_emb),
            "similar_cases": result["retrieval"]["similar_cases"],
            "model_available": emb.get("model_available", False),
            "disclaimer": DISCLAIMER,
        }
        _save_json(result["request_id"], "embedding", response)
        return JSONResponse(response)
    except Exception as exc:  # noqa: BLE001
        logger.exception("embedding failed")
        raise HTTPException(status_code=500, detail=f"Embedding failed: {exc}") from exc


# -- Datasets -----------------------------------------------------------------
@app.post("/datasets/prepare", response_model=DatasetPrepResponse)
def datasets_prepare(payload: Dict[str, Any] = Body(default={})) -> DatasetPrepResponse:
    """Validate that requested datasets are present and correctly structured."""
    try:
        agent = DatasetAgent()
        names = payload.get("dataset_names")
        result = agent(dataset_names=names)
        return DatasetPrepResponse(datasets=result["datasets"])
    except Exception as exc:  # noqa: BLE001
        logger.exception("dataset preparation failed")
        raise HTTPException(status_code=500, detail=f"Dataset prep failed: {exc}") from exc


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("app.main:app", host=settings.api_host, port=settings.api_port, reload=False)
