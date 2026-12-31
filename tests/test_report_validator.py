"""Tests for the ValidatorAgent safety guardrails."""

from __future__ import annotations

from app.agents.report_agent import ReportAgent
from app.agents.validator_agent import ValidatorAgent
from app.constants import DISCLAIMER


def _make_valid_report():
    """Build a report via the real ReportAgent from benign inputs."""
    detection = {"detections": [], "image_width": 512, "image_height": 512, "model_available": True}
    pneumothorax = {"present": False, "mask_area_fraction": 0.0, "bounding_boxes": [], "model_available": True}
    classification = {"probabilities": {"pneumonia": 0.1, "consolidation": 0.05}, "model_available": True}
    severity = {"severity_class": "Low", "severity_score_0_to_100": 5.0,
                "reasons": ["n/a"], "uncertainty_flags": [], "urgent_review_flag": False}
    agent = ReportAgent()
    return agent(detection=detection, pneumothorax=pneumothorax,
                 classification=classification, severity=severity)


def test_valid_report_passes():
    report = _make_valid_report()
    result = ValidatorAgent()(report=report)
    assert result["valid"] is True
    assert result["issues"] == []


def test_all_required_sections_present():
    report = _make_valid_report()
    titles = {s["title"] for s in report["sections"]}
    required = {
        "Preliminary Findings", "Detected Regions", "Pneumonia Assessment",
        "Pneumothorax Assessment", "Severity / Criticality",
        "Recommended Review Priority", "Limitations", "Radiologist Review Disclaimer",
    }
    assert required.issubset(titles)


def test_missing_disclaimer_fails():
    report = _make_valid_report()
    report["sections"] = [s for s in report["sections"]
                          if s["title"] != "Radiologist Review Disclaimer"]
    result = ValidatorAgent()(report=report)
    assert result["valid"] is False
    assert any("disclaimer" in issue.lower() or "Radiologist" in issue for issue in result["issues"])


def test_treatment_language_flagged():
    report = _make_valid_report()
    # Inject prohibited treatment language into a findings section.
    for s in report["sections"]:
        if s["title"] == "Preliminary Findings":
            s["content"] += " Prescribe antibiotics 500 mg immediately."
    result = ValidatorAgent()(report=report)
    assert result["valid"] is False


def test_overconfident_language_flagged():
    report = _make_valid_report()
    for s in report["sections"]:
        if s["title"] == "Pneumonia Assessment":
            s["content"] = "This is definitely a confirmed diagnosis of pneumonia."
    result = ValidatorAgent()(report=report)
    assert result["valid"] is False


def test_disclaimer_content_is_the_project_disclaimer():
    report = _make_valid_report()
    disclaimer_section = next(s for s in report["sections"]
                              if s["title"] == "Radiologist Review Disclaimer")
    assert disclaimer_section["content"] == DISCLAIMER
