"""Pneumonia / lung-opacity detector wrapper.

Designed for an Ultralytics YOLO or RT-DETR style detector, but the public
interface (``predict`` -> list of ``(box_xyxy, score, label)``) is independent
of the backend so you can swap in Faster R-CNN later.

Fine-tuned weights load from ``model_weights/pneumonia_detector.pt``. When no
weights exist and mock mode is enabled, ``predict`` returns an **empty**
detection list (no fabricated boxes) together with ``model_available=False``.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from app.logging_config import get_logger
from app.models.base import BaseModelWrapper
from config import settings

logger = get_logger(__name__)

Detection = Tuple[Tuple[float, float, float, float], float, str]


class PneumoniaDetector(BaseModelWrapper):
    """Detects lung-opacity bounding boxes on a chest X-ray."""

    name = "pneumonia_detector"
    weights_filename = settings.pneumonia_detector_weights
    default_label = "lung_opacity"

    def _load_finetuned(self) -> None:
        from ultralytics import YOLO  # imported lazily

        self._model = YOLO(str(self.weights_path))

    def _load_pretrained_base(self) -> None:
        # A pretrained COCO detector is NOT a pneumonia detector, so we do not
        # pretend it is. We only load fine-tuned weights; otherwise fall back to
        # mock mode where no findings are fabricated.
        raise RuntimeError(
            "No fine-tuned detector weights found. Fine-tune the detector first "
            "(training/fine_tune_pneumonia_detector.py)."
        )

    def predict(
        self, image_rgb: np.ndarray, conf_threshold: float = 0.25
    ) -> List[Detection]:
        """Return detected boxes as ``(xyxy, score, label)`` tuples.

        Args:
            image_rgb: ``(H, W, 3)`` uint8 array.
            conf_threshold: Minimum confidence to keep a detection.
        """
        self.load()
        if not self.available:
            # Mock mode: deliberately return NO detections rather than invent
            # boxes. The caller marks the result as model_available=False.
            logger.debug("[%s] mock mode -> no detections produced.", self.name)
            return []

        results = self._model.predict(
            source=image_rgb, conf=conf_threshold, device=self.device, verbose=False
        )
        detections: List[Detection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                xyxy = box.xyxy[0].tolist()
                score = float(box.conf[0])
                cls_idx = int(box.cls[0]) if box.cls is not None else 0
                label = (
                    result.names.get(cls_idx, self.default_label)
                    if hasattr(result, "names")
                    else self.default_label
                )
                detections.append((tuple(float(v) for v in xyxy), score, label))
        return detections
