"""Orchestrator: coordinate the agentic pipeline end-to-end.

The orchestrator owns one shared instance of each agent (and therefore each
model wrapper) so weights load once. It exposes three high-level entry points:

* :meth:`analyze`  -> detection + pneumothorax + classification + severity.
* :meth:`embed`    -> image/text embeddings + similar-case retrieval.
* :meth:`report`   -> full grounded report (runs analyze internally if needed).

Every method returns plain dicts that map cleanly onto the Pydantic schemas in
:mod:`app.schemas`.
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, Optional

import numpy as np

from app.agents.classifier_agent import ClassifierAgent
from app.agents.detection_agent import DetectionAgent
from app.agents.embedding_agent import EmbeddingAgent
from app.agents.pneumothorax_agent import PneumothoraxAgent
from app.agents.preprocessing_agent import PreprocessingAgent
from app.agents.rag_agent import RAGAgent
from app.agents.report_agent import ReportAgent
from app.agents.severity_agent import SeverityAgent
from app.agents.validator_agent import ValidatorAgent
from app.logging_config import get_logger
from app.vectorstore import VectorStore

logger = get_logger(__name__)


class Orchestrator:
    """Single entry point that composes all agents."""

    def __init__(self) -> None:
        self.store = VectorStore()
        self.preprocess = PreprocessingAgent()
        self.detection = DetectionAgent()
        self.pneumothorax = PneumothoraxAgent()
        self.classifier = ClassifierAgent()
        self.severity = SeverityAgent()
        self.embedding = EmbeddingAgent()
        self.rag = RAGAgent(store=self.store)
        self.report = ReportAgent()
        self.validator = ValidatorAgent()

    # -- Preprocessing --------------------------------------------------------
    def _prepare(self, filename: str, content: Optional[bytes], path: Optional[str]) -> Dict[str, Any]:
        return self.preprocess(filename=filename, content=content, path=path)

    # -- Analysis -------------------------------------------------------------
    def analyze(
        self,
        filename: str,
        content: Optional[bytes] = None,
        path: Optional[str] = None,
        clinical_notes: str = "",
        prepared: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run detection, segmentation, classification, and severity."""
        prepared = prepared or self._prepare(filename, content, path)
        image_rgb = prepared["image_rgb"]
        original_hw = prepared["original_hw"]

        detection = self.detection(image_rgb=image_rgb, original_hw=original_hw)
        pneumothorax = self.pneumothorax(image_rgb=image_rgb, original_hw=original_hw)
        classification = self.classifier(image_rgb=image_rgb)
        severity = self.severity(
            detection=detection,
            pneumothorax=pneumothorax,
            classification=classification,
            clinical_notes=clinical_notes,
        )

        # Aggregate confidence/uncertainty for the UI.
        det_scores = [d["confidence"] for d in detection["detections"]]
        confidence = float(np.mean(det_scores)) if det_scores else 0.0
        any_placeholder = not all(
            [detection["model_available"], pneumothorax["model_available"], classification["model_available"]]
        )
        uncertainty = 1.0 if any_placeholder else float(1.0 - confidence)

        return {
            "request_id": uuid.uuid4().hex,
            "filename": filename,
            "detection": detection,
            "pneumothorax": pneumothorax,
            "classification": classification,
            "severity": severity,
            "confidence": round(confidence, 4),
            "uncertainty": round(min(max(uncertainty, 0.0), 1.0), 4),
            "_prepared": prepared,  # internal, stripped before serialisation
        }

    # -- Embedding + retrieval ------------------------------------------------
    def embed(
        self,
        filename: str,
        content: Optional[bytes] = None,
        path: Optional[str] = None,
        text: Optional[str] = None,
        k: int = 5,
        prepared: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Produce embeddings and retrieve similar cases."""
        image_rgb = None
        if content is not None or path is not None:
            prepared = prepared or self._prepare(filename, content, path)
            image_rgb = prepared["image_rgb"]
        emb = self.embedding(image_rgb=image_rgb, text=text)
        rag = self.rag(
            image_embedding=emb["image_embedding"],
            text_embedding=emb["text_embedding"],
            k=k,
        )
        return {"request_id": uuid.uuid4().hex, "embedding": emb, "retrieval": rag}

    # -- Full report ----------------------------------------------------------
    def generate_report(
        self,
        filename: str,
        content: Optional[bytes] = None,
        path: Optional[str] = None,
        clinical_notes: str = "",
        k: int = 5,
    ) -> Dict[str, Any]:
        """Run the full pipeline and return a validated report."""
        prepared = self._prepare(filename, content, path)
        analysis = self.analyze(
            filename=filename, clinical_notes=clinical_notes, prepared=prepared
        )
        emb = self.embedding(image_rgb=prepared["image_rgb"], text=clinical_notes or None)
        rag = self.rag(image_embedding=emb["image_embedding"], k=k)

        report = self.report(
            detection=analysis["detection"],
            pneumothorax=analysis["pneumothorax"],
            classification=analysis["classification"],
            severity=analysis["severity"],
            similar_cases=rag["similar_cases"],
            clinical_notes=clinical_notes,
        )
        validation = self.validator(report=report)

        return {
            "request_id": analysis["request_id"],
            "report": report,
            "validation": validation,
            "severity": analysis["severity"],
            "similar_cases": rag["similar_cases"],
        }
