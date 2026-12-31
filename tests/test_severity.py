"""Tests for the SeverityAgent scoring logic."""

from __future__ import annotations

from app.agents.severity_agent import SeverityAgent


def _empty_inputs():
    detection = {"detections": [], "image_width": 1000, "image_height": 1000, "model_available": True}
    pneumothorax = {"present": False, "mask_area_fraction": 0.0, "model_available": True}
    classification = {"probabilities": {l: 0.0 for l in ["pneumonia", "pneumothorax", "consolidation"]},
                      "model_available": True}
    return detection, pneumothorax, classification


def test_no_findings_is_low():
    agent = SeverityAgent()
    det, ptx, cls = _empty_inputs()
    result = agent(detection=det, pneumothorax=ptx, classification=cls)
    assert result["severity_class"] == "Low"
    assert result["severity_score_0_to_100"] == 0.0
    assert result["urgent_review_flag"] is False


def test_pneumothorax_sets_urgent_flag():
    agent = SeverityAgent()
    det, ptx, cls = _empty_inputs()
    ptx = {"present": True, "mask_area_fraction": 0.05, "model_available": True}
    result = agent(detection=det, pneumothorax=ptx, classification=cls)
    assert result["urgent_review_flag"] is True
    assert result["severity_score_0_to_100"] > 0


def test_large_pneumothorax_scores_high():
    agent = SeverityAgent()
    det, _, cls = _empty_inputs()
    ptx = {"present": True, "mask_area_fraction": 0.15, "model_available": True}  # saturates
    result = agent(detection=det, pneumothorax=ptx, classification=cls)
    # 30 points from ptx alone -> at least Moderate.
    assert result["severity_score_0_to_100"] >= 30


def test_high_confidence_bilateral_detection():
    agent = SeverityAgent()
    detection = {
        "detections": [
            {"label": "lung_opacity", "box_xyxy": [50, 100, 250, 400], "confidence": 0.9},
            {"label": "lung_opacity", "box_xyxy": [700, 100, 900, 400], "confidence": 0.85},
        ],
        "image_width": 1000, "image_height": 1000, "model_available": True,
    }
    _, ptx, cls = _empty_inputs()
    result = agent(detection=detection, pneumothorax=ptx, classification=cls)
    # Should mention bilateral involvement and score meaningfully above zero.
    assert any("ilateral" in r for r in result["reasons"])
    assert result["severity_score_0_to_100"] > 20


def test_placeholder_mode_raises_uncertainty_flag():
    agent = SeverityAgent()
    detection = {"detections": [], "image_width": 1000, "image_height": 1000, "model_available": False}
    pneumothorax = {"present": False, "mask_area_fraction": 0.0, "model_available": False}
    classification = {"probabilities": {}, "model_available": False}
    result = agent(detection=detection, pneumothorax=pneumothorax, classification=classification)
    assert len(result["uncertainty_flags"]) >= 3


def test_score_bounded_0_100():
    agent = SeverityAgent()
    detection = {
        "detections": [
            {"label": "lung_opacity", "box_xyxy": [0, 0, 1000, 1000], "confidence": 1.0},
            {"label": "lung_opacity", "box_xyxy": [0, 0, 500, 500], "confidence": 1.0},
            {"label": "lung_opacity", "box_xyxy": [500, 500, 1000, 1000], "confidence": 1.0},
            {"label": "lung_opacity", "box_xyxy": [200, 200, 800, 800], "confidence": 1.0},
        ],
        "image_width": 1000, "image_height": 1000, "model_available": True,
    }
    pneumothorax = {"present": True, "mask_area_fraction": 0.5, "model_available": True}
    classification = {"probabilities": {"pneumonia": 1.0, "pneumothorax": 1.0, "consolidation": 1.0},
                      "model_available": True}
    result = agent(detection=detection, pneumothorax=pneumothorax, classification=classification)
    assert 0.0 <= result["severity_score_0_to_100"] <= 100.0
    assert result["severity_class"] == "Critical"
