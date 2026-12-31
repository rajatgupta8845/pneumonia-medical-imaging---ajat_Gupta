"""SeverityAgent: estimate imaging-based criticality / severity.

This produces a *research-only* severity estimate derived from model outputs. It
is NOT a clinical triage score and must not be used to prioritise real patients.
The scoring is transparent and rule-based so every point is explainable.

Contract
--------
run(
    detection: dict,            # DetectionAgent output
    pneumothorax: dict,         # PneumothoraxAgent output
    classification: dict,       # ClassifierAgent output
    clinical_notes: str = "",   # optional free text
) -> {
    "severity_class": str,               # Low | Moderate | High | Critical
    "severity_score_0_to_100": float,
    "reasons": [str, ...],
    "uncertainty_flags": [str, ...],
    "urgent_review_flag": bool,
}

Severity factors (each contributes to the 0-100 score):
    * Pneumonia detection confidence (max det. score)
    * Total abnormal area percentage (union of detection boxes)
    * Number of abnormal boxes
    * Bilateral involvement (both lung fields)
    * Pneumothorax mask area percentage (weighted heavily; can be emergent)
    * Multi-label classifier probabilities (pneumonia/pneumothorax/consolidation)
    * Optional clinical-note keyword signals
"""

from __future__ import annotations

from typing import Any, Dict, List

from app.agents.base import BaseAgent
from app.utils import bbox_utils

# Score component weights (sum of maxima <= 100 by construction below).
_W_DET_CONF = 20.0
_W_AREA = 20.0
_W_NUM_BOXES = 10.0
_W_BILATERAL = 10.0
_W_PTX_AREA = 30.0
_W_CLS = 10.0

# Keywords in optional clinical notes that raise concern. These only *raise*
# uncertainty/urgency flags; they never assert a diagnosis on their own.
_URGENT_NOTE_KEYWORDS = (
    "acute", "sudden", "severe", "desaturation", "hypoxia", "respiratory distress",
    "chest pain", "shortness of breath", "tension",
)

_CLASS_BOUNDS = ((0, "Low"), (35, "Moderate"), (60, "High"), (80, "Critical"))


def _classify(score: float) -> str:
    """Map a 0-100 score to a severity class label."""
    label = "Low"
    for threshold, name in _CLASS_BOUNDS:
        if score >= threshold:
            label = name
    return label


class SeverityAgent(BaseAgent):
    """Combines detection, segmentation, and classification into a score."""

    name = "severity_agent"

    def run(
        self,
        detection: Dict[str, Any],
        pneumothorax: Dict[str, Any],
        classification: Dict[str, Any],
        clinical_notes: str = "",
        **_: Any,
    ) -> Dict[str, Any]:
        reasons: List[str] = []
        uncertainty_flags: List[str] = []
        score = 0.0

        detections = detection.get("detections", [])
        img_w = int(detection.get("image_width", 1) or 1)
        img_h = int(detection.get("image_height", 1) or 1)

        # -- 1. Detection confidence -----------------------------------------
        det_scores = [float(d.get("confidence", 0.0)) for d in detections]
        max_conf = max(det_scores) if det_scores else 0.0
        score += _W_DET_CONF * max_conf
        if max_conf > 0:
            reasons.append(f"Max detection confidence {max_conf:.2f} (+{_W_DET_CONF * max_conf:.1f}).")

        # -- 2. Total abnormal area ------------------------------------------
        boxes = [d.get("box_xyxy", [0, 0, 0, 0]) for d in detections]
        area_frac = bbox_utils.total_area_fraction(boxes, img_w, img_h) if boxes else 0.0
        score += _W_AREA * min(area_frac / 0.30, 1.0)  # saturates at 30% coverage
        if area_frac > 0:
            reasons.append(f"Abnormal-area fraction {area_frac * 100:.1f}%.")

        # -- 3. Number of abnormal boxes -------------------------------------
        n_boxes = len(detections)
        score += _W_NUM_BOXES * min(n_boxes / 4.0, 1.0)  # saturates at 4 boxes
        if n_boxes:
            reasons.append(f"{n_boxes} abnormal region(s) detected.")

        # -- 4. Bilateral involvement ----------------------------------------
        bilateral = bbox_utils.detect_bilateral(boxes, img_w) if boxes else False
        if bilateral:
            score += _W_BILATERAL
            reasons.append("Bilateral involvement suspected (regions in both lung fields).")

        # -- 5. Pneumothorax area (weighted heavily) -------------------------
        ptx_present = bool(pneumothorax.get("present", False))
        ptx_area = float(pneumothorax.get("mask_area_fraction", 0.0))
        if ptx_present:
            ptx_component = _W_PTX_AREA * min(ptx_area / 0.10, 1.0)  # saturates at 10%
            score += ptx_component
            reasons.append(
                f"Candidate pneumothorax ~{ptx_area * 100:.1f}% of image (+{ptx_component:.1f})."
            )

        # -- 6. Classifier probabilities -------------------------------------
        probs = classification.get("probabilities", {}) or {}
        key_prob = max(
            float(probs.get("pneumonia", 0.0)),
            float(probs.get("pneumothorax", 0.0)),
            float(probs.get("consolidation", 0.0)),
        )
        score += _W_CLS * key_prob
        if key_prob > 0:
            reasons.append(f"Classifier key-label probability {key_prob:.2f}.")

        # -- 7. Optional clinical notes --------------------------------------
        note_hits = [k for k in _URGENT_NOTE_KEYWORDS if k in (clinical_notes or "").lower()]
        if note_hits:
            uncertainty_flags.append(
                "Clinical notes mention concerning terms: " + ", ".join(sorted(set(note_hits)))
            )

        # -- Uncertainty / degraded-mode flags -------------------------------
        if not detection.get("model_available", False):
            uncertainty_flags.append("Detector running without fine-tuned weights (placeholder mode).")
        if not pneumothorax.get("model_available", False):
            uncertainty_flags.append("Segmenter running without fine-tuned weights (placeholder mode).")
        if not classification.get("model_available", False):
            uncertainty_flags.append("Classifier running without fine-tuned weights (placeholder mode).")

        score = float(max(0.0, min(100.0, score)))
        severity_class = _classify(score)

        # Urgent review if pneumothorax is present OR score is Critical OR notes
        # flagged concern. This is a conservative, safety-forward default.
        urgent = ptx_present or severity_class == "Critical" or bool(note_hits)
        if urgent:
            reasons.append("Flagged for urgent human review (conservative safety default).")

        self.logger.info("severity=%s score=%.1f urgent=%s", severity_class, score, urgent)
        return {
            "severity_class": severity_class,
            "severity_score_0_to_100": round(score, 1),
            "reasons": reasons,
            "uncertainty_flags": uncertainty_flags,
            "urgent_review_flag": bool(urgent),
        }
