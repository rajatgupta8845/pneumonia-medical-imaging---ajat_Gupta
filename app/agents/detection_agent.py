"""DetectionAgent: run the pneumonia / lung-opacity detector.

Contract
--------
run(image_rgb, original_hw, conf_threshold=0.25) -> {
    "detections": [ {label, box_xyxy, confidence}, ... ],  # in ORIGINAL pixels
    "image_width": int, "image_height": int,
    "model_available": bool,
}

Boxes produced on the resized model input are mapped back to the original image
resolution so overlays line up with the uploaded X-ray.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from app.agents.base import BaseAgent
from app.models import PneumoniaDetector


class DetectionAgent(BaseAgent):
    """Detects candidate lung-opacity regions."""

    name = "detection_agent"

    def __init__(self, detector: PneumoniaDetector | None = None) -> None:
        super().__init__()
        self.detector = detector or PneumoniaDetector()

    def run(
        self,
        image_rgb,
        original_hw: Tuple[int, int],
        conf_threshold: float = 0.25,
        **_: Any,
    ) -> Dict[str, Any]:
        model_h, model_w = image_rgb.shape[:2]
        orig_h, orig_w = original_hw
        scale_x = orig_w / model_w
        scale_y = orig_h / model_h

        raw = self.detector.predict(image_rgb, conf_threshold=conf_threshold)
        detections: List[Dict[str, Any]] = []
        for (x0, y0, x1, y1), score, label in raw:
            detections.append(
                {
                    "label": label,
                    "box_xyxy": [x0 * scale_x, y0 * scale_y, x1 * scale_x, y1 * scale_y],
                    "confidence": float(score),
                }
            )
        self.logger.info("detected %d region(s) [mode=%s]", len(detections), self.detector.running_mode)
        return {
            "detections": detections,
            "image_width": int(orig_w),
            "image_height": int(orig_h),
            "model_available": self.detector.available,
        }
