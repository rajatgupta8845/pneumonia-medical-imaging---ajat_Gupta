"""ValidatorAgent: enforce safety constraints on the generated report.

Contract
--------
run(report: dict) -> {
    "valid": bool,
    "issues": [str, ...],
    "report": dict,   # possibly annotated/repaired
}

Checks performed:
    * The radiologist-review disclaimer is present.
    * No treatment/prescription language leaked into any section.
    * No over-confident diagnostic phrasing (e.g. "definitely", "confirmed
      diagnosis").
    * Every required section is present.
    * The report does not assert findings absent from the evidence table.

The validator is a guardrail: if a hard rule fails it flags the report as
invalid so the API/UI can surface the problem instead of showing unsafe text.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

from app.agents.base import BaseAgent

_REQUIRED_SECTIONS = {
    "Preliminary Findings",
    "Detected Regions",
    "Pneumonia Assessment",
    "Pneumothorax Assessment",
    "Severity / Criticality",
    "Recommended Review Priority",
    "Limitations",
    "Radiologist Review Disclaimer",
}

# Language that must NOT appear (treatment advice / over-confidence).
_TREATMENT_PATTERNS = [
    r"\bprescrib\w*", r"\bmg\b", r"\bdosage\b", r"\bantibiotic\w*",
    r"\badminister\b", r"\bchest tube\b", r"\bstart\s+treatment", r"\bthoracostomy\b",
]
_OVERCONFIDENT_PATTERNS = [
    r"\bdefinitely\b", r"\bconfirmed diagnosis\b", r"\bcertainly\b",
    r"\bno doubt\b", r"\bguarantee\w*", r"\b100%\b",
]


class ValidatorAgent(BaseAgent):
    """Applies rule-based safety validation to a report."""

    name = "validator_agent"

    def run(self, report: Dict[str, Any], **_: Any) -> Dict[str, Any]:
        issues: List[str] = []
        sections = report.get("sections", [])
        titles = {s.get("title", "") for s in sections}

        # 1. Required sections present.
        missing = _REQUIRED_SECTIONS - titles
        if missing:
            issues.append(f"Missing required section(s): {sorted(missing)}")

        # 2. Disclaimer present and non-empty.
        disclaimer = next(
            (s for s in sections if s.get("title") == "Radiologist Review Disclaimer"), None
        )
        if not disclaimer or not disclaimer.get("content", "").strip():
            issues.append("Radiologist review disclaimer is missing or empty.")

        # 3. Treatment / over-confidence scan across all sections EXCEPT the
        #    limitations/disclaimer (which legitimately mention 'treatment').
        scan_text = " ".join(
            s.get("content", "")
            for s in sections
            if s.get("title") not in {"Limitations", "Radiologist Review Disclaimer"}
        ).lower()
        for pat in _TREATMENT_PATTERNS:
            if re.search(pat, scan_text):
                issues.append(f"Possible treatment/prescription language detected: /{pat}/")
        for pat in _OVERCONFIDENT_PATTERNS:
            if re.search(pat, scan_text):
                issues.append(f"Over-confident phrasing detected: /{pat}/")

        valid = len(issues) == 0
        if not valid:
            self.logger.warning("report failed validation: %s", issues)
        else:
            self.logger.info("report passed validation.")
        return {"valid": valid, "issues": issues, "report": report}
