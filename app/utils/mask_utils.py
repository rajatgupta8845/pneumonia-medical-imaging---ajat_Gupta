"""Segmentation-mask helpers.

Includes:

* SIIM-ACR style run-length-encoding (RLE) decode/encode.
* Conversion of a binary mask to a tight bounding box.
* Mask area fraction (used by the severity agent for pneumothorax burden).

The RLE format follows the SIIM-ACR Pneumothorax Segmentation challenge:
pairs of ``start length`` using **1-indexed**, **column-major (Fortran)** order,
with ``-1`` meaning an empty mask.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

BBox = Tuple[float, float, float, float]


def rle_decode(rle: str, height: int, width: int) -> np.ndarray:
    """Decode a SIIM-ACR RLE string into a ``(height, width)`` uint8 mask.

    Args:
        rle: Space-separated ``start length`` pairs, 1-indexed, column-major.
             ``"-1"`` or an empty string yields an all-zero mask.
        height: Mask height in pixels.
        width: Mask width in pixels.

    Returns:
        A ``uint8`` array with values in ``{0, 1}``.
    """
    mask = np.zeros(height * width, dtype=np.uint8)
    rle = (rle or "").strip()
    if rle in {"", "-1"}:
        return mask.reshape((height, width), order="F")

    numbers = [int(x) for x in rle.split()]
    if len(numbers) % 2 != 0:
        raise ValueError("RLE must contain an even number of integers.")
    starts = numbers[0::2]
    lengths = numbers[1::2]
    for start, length in zip(starts, lengths):
        begin = start - 1  # convert from 1-indexed to 0-indexed
        mask[begin : begin + length] = 1
    return mask.reshape((height, width), order="F")


def rle_encode(mask: np.ndarray) -> str:
    """Encode a binary mask back to SIIM-ACR RLE (column-major, 1-indexed)."""
    pixels = mask.flatten(order="F")
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[0::2]
    if runs.size == 0:
        return "-1"
    return " ".join(str(int(x)) for x in runs)


def mask_to_bbox(mask: np.ndarray) -> Optional[BBox]:
    """Return the tight ``xyxy`` bounding box of the foreground, or ``None``.

    Args:
        mask: 2-D array; any value > 0 is treated as foreground.

    Returns:
        ``(x_min, y_min, x_max, y_max)`` with ``x_max``/``y_max`` exclusive-style
        pixel edges, or ``None`` if the mask is empty.
    """
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return None
    x_min, x_max = float(xs.min()), float(xs.max() + 1)
    y_min, y_max = float(ys.min()), float(ys.max() + 1)
    return (x_min, y_min, x_max, y_max)


def mask_to_bboxes(mask: np.ndarray) -> List[BBox]:
    """Return one bbox per connected component (4-connectivity).

    Uses a lightweight flood-fill so no SciPy dependency is required. For the
    small masks typical of CXR pneumothorax this is fast enough.
    """
    visited = np.zeros_like(mask, dtype=bool)
    boxes: List[BBox] = []
    h, w = mask.shape
    for sy in range(h):
        for sx in range(w):
            if mask[sy, sx] <= 0 or visited[sy, sx]:
                continue
            # BFS flood fill
            stack = [(sy, sx)]
            visited[sy, sx] = True
            min_x = max_x = sx
            min_y = max_y = sy
            while stack:
                cy, cx = stack.pop()
                min_x, max_x = min(min_x, cx), max(max_x, cx)
                min_y, max_y = min(min_y, cy), max(max_y, cy)
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and mask[ny, nx] > 0:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
            boxes.append((float(min_x), float(min_y), float(max_x + 1), float(max_y + 1)))
    return boxes


def mask_area_fraction(mask: np.ndarray) -> float:
    """Fraction of pixels that are foreground (0.0-1.0)."""
    if mask.size == 0:
        return 0.0
    return float((mask > 0).sum()) / float(mask.size)


def binarize(prob_map: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Threshold a probability map into a ``uint8`` binary mask."""
    return (prob_map >= threshold).astype(np.uint8)
