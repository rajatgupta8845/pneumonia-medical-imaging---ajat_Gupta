"""ReportAgent: assemble a grounded, structured preliminary report.

Contract
--------
run(detection, pneumothorax, classification, severity,
    similar_cases=None, clinical_notes="") -> {
    "sections": [ {title, content}, ... ],
    "evidence": [ {finding, source, value, confidence}, ... ],
    "plain_text": str,
}

The report is grounded strictly in the passed-in agent outputs. Every sentence
maps to an evidence row. The agent never introduces findings, diagnoses, or
treatment recommendations that are not present in the model outputs.

Required sections:
    Preliminary Findings, Detected Regions, Pneumonia Assessment,
    Pneumothorax Assessment, Severity / Criticality,
    Recommended Review Priority, Limitations, Radiologist Review Disclaimer
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.agents.base import BaseAgent
from app.constants import DISCLAIMER
from app.models import ReportGenerator
from config import DISEASE_LABELS


class ReportAgent(BaseAgent):
    """Produces the structured preliminary report and its evidence table."""

    name = "report_agent"

    def __init__(self, generator: ReportGenerator | None = None) -> None:
        super().__init__()
        self.generator = generator or ReportGenerator(use_generation=False)

    def run(
        self,
        detection: Dict[str, Any],
        pneumothorax: Dict[str, Any],
        classification: Dict[str, Any],
        severity: Dict[str, Any],
        similar_cases: Optional[List[Dict[str, Any]]] = None,
        clinical_notes: str = "",
        **_: Any,
    ) -> Dict[str, Any]:
        detections = detection.get("detections", [])
        probs = classification.get("probabilities", {}) or {}
        evidence: List[Dict[str, Any]] = []
        sections: List[Dict[str, str]] = []

        # -- Grounding for the (optional) generator --------------------------
        grounding = {
            "detection_count": len(detections),
            "pneumothorax_present": pneumothorax.get("present", False),
            "pneumothorax_area_fraction": pneumothorax.get("mask_area_fraction", 0.0),
        }
        prelim_sentences = self.generator.compose(grounding)

        # -- 1. Preliminary Findings -----------------------------------------
        sections.append({"title": "Preliminary Findings", "content": " ".join(prelim_sentences)})

        # -- 2. Detected Regions ---------------------------------------------
        if detections:
            lines = []
            for i, det in enumerate(detections, 1):
                x0, y0, x1, y1 = det["box_xyxy"]
                conf = det.get("confidence", 0.0)
                lines.append(
                    f"Region {i}: {det.get('label', 'lung_opacity')} at "
                    f"[{x0:.0f}, {y0:.0f}, {x1:.0f}, {y1:.0f}] (confidence {conf:.2f})."
                )
                evidence.append({
                    "finding": f"Detected region {i}",
                    "source": "DetectionAgent",
                    "value": f"box=[{x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f}]",
                    "confidence": float(conf),
                })
            detected_text = "\n".join(lines)
        else:
            detected_text = "No focal regions were flagged by the detector."
            evidence.append({
                "finding": "Focal regions", "source": "DetectionAgent",
                "value": "none", "confidence": None,
            })
        sections.append({"title": "Detected Regions", "content": detected_text})

        # -- 3. Pneumonia Assessment -----------------------------------------
        pneumonia_prob = float(probs.get("pneumonia", 0.0))
        consolidation_prob = float(probs.get("consolidation", 0.0))
        pneumonia_text = (
            f"Model-estimated probability of pneumonia is {pneumonia_prob:.2f} and of "
            f"consolidation {consolidation_prob:.2f}. This is a probabilistic model "
            "output, not a diagnosis, and requires radiologist correlation."
        )
        sections.append({"title": "Pneumonia Assessment", "content": pneumonia_text})
        evidence.append({
            "finding": "Pneumonia probability", "source": "ClassifierAgent",
            "value": f"{pneumonia_prob:.2f}", "confidence": pneumonia_prob,
        })

        # -- 4. Pneumothorax Assessment --------------------------------------
        if pneumothorax.get("present"):
            frac = float(pneumothorax.get("mask_area_fraction", 0.0))
            ptx_text = (
                f"A candidate pneumothorax region was segmented covering ~{frac * 100:.1f}% "
                f"of the image ({len(pneumothorax.get('bounding_boxes', []))} region(s)). "
                "Pneumothorax can be time-critical; prioritise human review."
            )
            evidence.append({
                "finding": "Pneumothorax area fraction", "source": "PneumothoraxAgent",
                "value": f"{frac * 100:.1f}%", "confidence": float(pneumothorax.get("confidence", 0.0)),
            })
        else:
            ptx_text = "No pneumothorax region was segmented by the model."
            evidence.append({
                "finding": "Pneumothorax", "source": "PneumothoraxAgent",
                "value": "not segmented", "confidence": None,
            })
        sections.append({"title": "Pneumothorax Assessment", "content": ptx_text})

        # -- 5. Severity / Criticality ---------------------------------------
        sev_text = (
            f"Research-only severity estimate: {severity.get('severity_class')} "
            f"(score {severity.get('severity_score_0_to_100')}/100). "
            "Reasons: " + "; ".join(severity.get("reasons", []) or ["n/a"]) + "."
        )
        sections.append({"title": "Severity / Criticality", "content": sev_text})
        evidence.append({
            "finding": "Severity score", "source": "SeverityAgent",
            "value": f"{severity.get('severity_score_0_to_100')}/100",
            "confidence": None,
        })

        # -- 6. Recommended Review Priority ----------------------------------
        if severity.get("urgent_review_flag"):
            priority = "HIGH - flagged for prompt radiologist review."
        elif severity.get("severity_class") in {"High", "Critical"}:
            priority = "ELEVATED - recommend timely radiologist review."
        else:
            priority = "ROUTINE - radiologist review still required."
        sections.append({"title": "Recommended Review Priority", "content": priority})

        # -- 7. Limitations ---------------------------------------------------
        limitations = self._limitations(detection, pneumothorax, classification, severity)
        sections.append({"title": "Limitations", "content": limitations})

        # -- 8. Radiologist Review Disclaimer --------------------------------
        sections.append({"title": "Radiologist Review Disclaimer", "content": DISCLAIMER})

        plain_text = self._render_plain_text(sections, similar_cases)
        return {"sections": sections, "evidence": evidence, "plain_text": plain_text}

    @staticmethod
    def _limitations(detection, pneumothorax, classification, severity) -> str:
        items = [
            "This is an automated research prototype, not a validated diagnostic tool.",
            "Outputs may contain false positives and false negatives.",
            "The model does not consider prior imaging, full clinical history, or labs.",
        ]
        if not detection.get("model_available", False):
            items.append("Detector is in placeholder mode; detection results are not reliable.")
        if not pneumothorax.get("model_available", False):
            items.append("Segmenter is in placeholder mode; pneumothorax results are not reliable.")
        if not classification.get("model_available", False):
            items.append("Classifier is in placeholder mode; probabilities are not reliable.")
        for flag in severity.get("uncertainty_flags", []):
            items.append(flag)
        return " ".join(f"- {i}" for i in items)

    @staticmethod
    def _render_plain_text(sections, similar_cases) -> str:
        lines = ["PRELIMINARY CHEST X-RAY REPORT (RESEARCH PROTOTYPE)", "=" * 52, ""]
        for sec in sections:
            lines.append(sec["title"].upper())
            lines.append("-" * len(sec["title"]))
            lines.append(sec["content"])
            lines.append("")
        if similar_cases:
            lines.append("SIMILAR PRIOR CASES (context only)")
            lines.append("-" * 33)
            for c in similar_cases:
                lines.append(f"- {c['case_id']} (similarity {c['score']:.3f})")
            lines.append("")
        return "\n".join(lines)
