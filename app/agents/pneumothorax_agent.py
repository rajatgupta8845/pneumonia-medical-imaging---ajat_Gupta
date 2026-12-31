"""PneumothoraxAgent: segment pneumothorax and derive bounding boxes.

Contract
--------
run(image_rgb, original_hw) -> {
    "present": bool,
    "mask_area_fraction": float,
    "bounding_boxes": [ [x0,y0,x1,y1], ... ],   # in ORIGINAL pixels
    "confidence": float,
    "mask": np.ndarray (S, S) uint8,             # resized-resolution mask
    "model_available": bool,
}
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from app.agents.base import BaseAgent
from app.models import PneumothoraxSegmenter
from app.utils import mask_utils


class PneumothoraxAgent(BaseAgent):
    """Segments pneumothorax regions and converts them to boxes."""

    name = "pneumothorax_agent"

    def __init__(self, segmenter: PneumothoraxSegmenter | None = None, min_area_fraction: float = 0.001) -> None:
        super().__init__()
        self.segmenter = segmenter or PneumothoraxSegmenter()
        self.min_area_fraction = min_area_fraction

    def run(self, image_rgb, original_hw: Tuple[int, int], **_: Any) -> Dict[str, Any]:
        mask, confidence = self.segmenter.predict(image_rgb)
        area_fraction = mask_utils.mask_area_fraction(mask)
        present = area_fraction >= self.min_area_fraction

        model_h, model_w = mask.shape[:2]
        orig_h, orig_w = original_hw
        scale_x = orig_w / model_w
        scale_y = orig_h / model_h

        boxes_orig: List[List[float]] = []
        if present:
            for x0, y0, x1, y1 in mask_utils.mask_to_bboxes(mask):
                boxes_orig.append([x0 * scale_x, y0 * scale_y, x1 * scale_x, y1 * scale_y])

        self.logger.info(
            "pneumothorax present=%s area=%.4f [mode=%s]",
            present, area_fraction, self.segmenter.running_mode,
        )
        return {
            "present": bool(present),
            "mask_area_fraction": float(area_fraction),
            "bounding_boxes": boxes_orig,
            "confidence": float(confidence),
            "mask": mask,
            "model_available": self.segmenter.available,
        }
