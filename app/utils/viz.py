"""Visualisation helpers: draw detection boxes and segmentation overlays.

These functions return NumPy RGB arrays so they can be shown by Streamlit,
saved to disk, or embedded in a report. They depend only on Pillow.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont

    _HAS_PIL = True
except Exception:  # pragma: no cover
    _HAS_PIL = False

RGB = Tuple[int, int, int]

_SEVERITY_COLORS: Dict[str, RGB] = {
    "Low": (46, 204, 113),
    "Moderate": (241, 196, 15),
    "High": (230, 126, 34),
    "Critical": (231, 76, 60),
}


def _ensure_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return np.stack([image] * 3, axis=-1)
    return image


def draw_boxes(
    image: np.ndarray,
    boxes: Sequence[Sequence[float]],
    labels: Optional[Sequence[str]] = None,
    scores: Optional[Sequence[float]] = None,
    color: RGB = (231, 76, 60),
    width: int = 3,
) -> np.ndarray:
    """Draw ``xyxy`` boxes with optional labels/scores onto an RGB copy."""
    if not _HAS_PIL:
        raise RuntimeError("Pillow is required for drawing.")
    img = Image.fromarray(_ensure_rgb(image).astype(np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(img)
    for i, box in enumerate(boxes):
        x0, y0, x1, y1 = [float(v) for v in box]
        draw.rectangle([x0, y0, x1, y1], outline=color, width=width)
        caption_parts: List[str] = []
        if labels is not None and i < len(labels):
            caption_parts.append(str(labels[i]))
        if scores is not None and i < len(scores):
            caption_parts.append(f"{scores[i]:.2f}")
        if caption_parts:
            caption = " ".join(caption_parts)
            text_y = max(0.0, y0 - 14)
            draw.rectangle([x0, text_y, x0 + 8 * len(caption), text_y + 14], fill=color)
            draw.text((x0 + 2, text_y + 1), caption, fill=(255, 255, 255))
    return np.array(img)


def overlay_mask(
    image: np.ndarray,
    mask: np.ndarray,
    color: RGB = (52, 152, 219),
    alpha: float = 0.45,
) -> np.ndarray:
    """Alpha-blend a binary ``mask`` over ``image`` and return an RGB array."""
    rgb = _ensure_rgb(image).astype(np.float32)
    if mask.shape != rgb.shape[:2]:
        if not _HAS_PIL:
            raise RuntimeError("Pillow is required to resize the mask.")
        mask_img = Image.fromarray((mask > 0).astype(np.uint8) * 255)
        mask_img = mask_img.resize((rgb.shape[1], rgb.shape[0]), Image.NEAREST)
        mask = (np.array(mask_img) > 127).astype(np.uint8)
    color_arr = np.array(color, dtype=np.float32)
    selection = mask > 0
    rgb[selection] = (1 - alpha) * rgb[selection] + alpha * color_arr
    return rgb.clip(0, 255).astype(np.uint8)


def severity_color(severity_class: str) -> RGB:
    """Return an RGB colour associated with a severity class."""
    return _SEVERITY_COLORS.get(severity_class, (149, 165, 166))
