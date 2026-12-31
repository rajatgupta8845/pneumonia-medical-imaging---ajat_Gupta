"""Pneumothorax segmenter wrapper (U-Net / SegFormer style).

Produces a per-pixel probability map that is thresholded into a binary mask.
Fine-tuned weights load from ``model_weights/pneumothorax_segmenter.pt``.

In mock mode (no weights), ``predict`` returns an all-zero mask and
``present=False`` -- it never fabricates a positive pneumothorax finding.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from app.logging_config import get_logger
from app.models.base import BaseModelWrapper
from app.utils import mask_utils
from config import settings

logger = get_logger(__name__)


class PneumothoraxSegmenter(BaseModelWrapper):
    """Segments pneumothorax regions on a chest X-ray."""

    name = "pneumothorax_segmenter"
    weights_filename = settings.pneumothorax_segmenter_weights

    def __init__(self, device=None, threshold: float = 0.5) -> None:
        super().__init__(device=device)
        self.threshold = threshold

    def _build_architecture(self):
        """Instantiate a U-Net using segmentation_models_pytorch."""
        import segmentation_models_pytorch as smp

        return smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,  # weights come from the fine-tuned checkpoint
            in_channels=3,
            classes=1,
        )

    def _load_finetuned(self) -> None:
        import torch

        model = self._build_architecture()
        state = torch.load(str(self.weights_path), map_location=self.device)
        state = state.get("model_state_dict", state) if isinstance(state, dict) else state
        model.load_state_dict(state)
        model.to(self.device).eval()
        self._model = model

    def _load_pretrained_base(self) -> None:
        raise RuntimeError(
            "No fine-tuned segmenter weights found. Fine-tune first "
            "(training/fine_tune_pneumothorax_segmenter.py)."
        )

    def predict(self, image_rgb: np.ndarray) -> Tuple[np.ndarray, float]:
        """Return ``(binary_mask, confidence)``.

        Args:
            image_rgb: ``(H, W, 3)`` uint8 array.

        Returns:
            A tuple of the ``uint8`` binary mask (same H, W as input) and a
            scalar confidence (mean foreground probability).
        """
        self.load()
        h, w = image_rgb.shape[:2]
        if not self.available:
            logger.debug("[%s] mock mode -> empty mask.", self.name)
            return np.zeros((h, w), dtype=np.uint8), 0.0

        import torch

        tensor = (
            torch.from_numpy(image_rgb.astype(np.float32) / 255.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device)
        )
        with torch.no_grad():
            logits = self._model(tensor)
            probs = torch.sigmoid(logits)[0, 0].cpu().numpy()

        mask = mask_utils.binarize(probs, self.threshold)
        confidence = float(probs[mask > 0].mean()) if mask.any() else 0.0
        return mask, confidence
