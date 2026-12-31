"""PreprocessingAgent: load and normalise an input image.

Contract
--------
run(filename: str, content: bytes | None = None, path: str | None = None) -> {
    "image_gray": np.ndarray (H, W) uint8,
    "image_rgb":  np.ndarray (S, S, 3) uint8,   # resized model input
    "original_hw": (H, W),
    "image_size": int,
}

Accepts either raw upload ``content`` or a filesystem ``path``. Handles DICOM,
PNG, JPG, JPEG via :mod:`app.utils.image_io`.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from app.agents.base import BaseAgent
from app.utils import image_io
from config import settings


class PreprocessingAgent(BaseAgent):
    """Turns raw image input into a normalised model-ready array."""

    name = "preprocessing_agent"

    def run(
        self,
        filename: str,
        content: Optional[bytes] = None,
        path: Optional[str] = None,
        **_: Any,
    ) -> Dict[str, Any]:
        if content is not None:
            gray = image_io.load_image_from_upload(filename, content)
        elif path is not None:
            gray = image_io.load_image(path)
        else:
            raise ValueError("PreprocessingAgent requires either 'content' or 'path'.")

        rgb, original_hw = image_io.preprocess(gray, settings.image_size)
        self.logger.info(
            "preprocessed %s: original=%s resized=%s", filename, original_hw, rgb.shape
        )
        return {
            "image_gray": gray,
            "image_rgb": rgb,
            "original_hw": original_hw,
            "image_size": settings.image_size,
        }
