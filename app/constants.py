"""Lightweight, dependency-free constants shared across the project.

Kept separate from :mod:`app.schemas` so that core logic (agents, severity,
validation) can import the disclaimer text without pulling in pydantic/FastAPI.
"""

from __future__ import annotations

DISCLAIMER = (
    "RESEARCH PROTOTYPE - NOT A MEDICAL DEVICE. These automated outputs are "
    "preliminary, may be incomplete or incorrect, and must be reviewed and "
    "confirmed by a qualified clinician / radiologist before any clinical use. "
    "No diagnosis or treatment decision should be based on this output alone."
)
