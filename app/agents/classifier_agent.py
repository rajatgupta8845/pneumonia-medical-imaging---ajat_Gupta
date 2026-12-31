"""ClassifierAgent: multi-label disease probability estimation.

Contract
--------
run(image_rgb) -> {
    "probabilities": {label: prob, ...},
    "model_available": bool,
}
"""

from __future__ import annotations

from typing import Any, Dict

from app.agents.base import BaseAgent
from app.models import MultiLabelClassifier


class ClassifierAgent(BaseAgent):
    """Estimates per-label disease probabilities."""

    name = "classifier_agent"

    def __init__(self, classifier: MultiLabelClassifier | None = None) -> None:
        super().__init__()
        self.classifier = classifier or MultiLabelClassifier()

    def run(self, image_rgb, **_: Any) -> Dict[str, Any]:
        probs = self.classifier.predict(image_rgb)
        self.logger.info("classified [mode=%s]", self.classifier.running_mode)
        return {"probabilities": probs, "model_available": self.classifier.available}
