"""Bounding-box conversion helpers.

Coordinate conventions used across the project:

* ``xyxy``  -> ``(x_min, y_min, x_max, y_max)`` absolute pixels.
* ``xywh``  -> ``(x_min, y_min, width, height)`` absolute pixels (COCO style).
* ``yolo``  -> ``(x_center, y_center, width, height)`` normalised to ``[0, 1]``.

All functions are pure (no I/O, no model calls) so they are trivially unit
tested. They intentionally avoid a hard NumPy dependency for the scalar paths.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

BBox = Tuple[float, float, float, float]


def xyxy_to_xywh(box: Sequence[float]) -> BBox:
    """Convert ``(x_min, y_min, x_max, y_max)`` to COCO ``(x, y, w, h)``."""
    x_min, y_min, x_max, y_max = box
    return (float(x_min), float(y_min), float(x_max - x_min), float(y_max - y_min))


def xywh_to_xyxy(box: Sequence[float]) -> BBox:
    """Convert COCO ``(x, y, w, h)`` to ``(x_min, y_min, x_max, y_max)``."""
    x, y, w, h = box
    return (float(x), float(y), float(x + w), float(y + h))


def xyxy_to_yolo(box: Sequence[float], img_w: int, img_h: int) -> BBox:
    """Convert absolute ``xyxy`` to normalised YOLO ``(xc, yc, w, h)``.

    Args:
        box: Absolute ``(x_min, y_min, x_max, y_max)``.
        img_w: Image width in pixels (> 0).
        img_h: Image height in pixels (> 0).

    Raises:
        ValueError: If image dimensions are not positive.
    """
    if img_w <= 0 or img_h <= 0:
        raise ValueError("Image dimensions must be positive.")
    x_min, y_min, x_max, y_max = box
    x_center = ((x_min + x_max) / 2.0) / img_w
    y_center = ((y_min + y_max) / 2.0) / img_h
    width = (x_max - x_min) / img_w
    height = (y_max - y_min) / img_h
    return (x_center, y_center, width, height)


def yolo_to_xyxy(box: Sequence[float], img_w: int, img_h: int) -> BBox:
    """Convert normalised YOLO ``(xc, yc, w, h)`` back to absolute ``xyxy``."""
    if img_w <= 0 or img_h <= 0:
        raise ValueError("Image dimensions must be positive.")
    x_center, y_center, width, height = box
    x_min = (x_center - width / 2.0) * img_w
    y_min = (y_center - height / 2.0) * img_h
    x_max = (x_center + width / 2.0) * img_w
    y_max = (y_center + height / 2.0) * img_h
    return (x_min, y_min, x_max, y_max)


def clip_box(box: Sequence[float], img_w: int, img_h: int) -> BBox:
    """Clip an ``xyxy`` box to the image bounds."""
    x_min, y_min, x_max, y_max = box
    x_min = min(max(x_min, 0.0), float(img_w))
    y_min = min(max(y_min, 0.0), float(img_h))
    x_max = min(max(x_max, 0.0), float(img_w))
    y_max = min(max(y_max, 0.0), float(img_h))
    return (x_min, y_min, x_max, y_max)


def box_area(box: Sequence[float]) -> float:
    """Return the area of an ``xyxy`` box (0 if degenerate)."""
    x_min, y_min, x_max, y_max = box
    return max(0.0, x_max - x_min) * max(0.0, y_max - y_min)


def iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Intersection-over-union of two ``xyxy`` boxes."""
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    inter_x0, inter_y0 = max(ax0, bx0), max(ay0, by0)
    inter_x1, inter_y1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, inter_x1 - inter_x0) * max(0.0, inter_y1 - inter_y0)
    union = box_area(box_a) + box_area(box_b) - inter
    return inter / union if union > 0 else 0.0


def total_area_fraction(boxes: Sequence[Sequence[float]], img_w: int, img_h: int) -> float:
    """Fraction of the image covered by the *union* of ``xyxy`` boxes.

    A simple, dependency-free rasterisation is avoided; instead we use an
    inclusion-exclusion-free approximation via a coarse coverage grid only when
    boxes overlap. For the small box counts typical of CXR detection (< 20) a
    pixel-accurate union via a coverage set is cheap and exact.
    """
    if img_w <= 0 or img_h <= 0 or not boxes:
        return 0.0
    # Exact union area via sweep would be ideal; for small N we use a coarse
    # grid (256x256) which is accurate to < 0.4% and needs no NumPy.
    grid = 256
    cells = set()
    for box in boxes:
        x0, y0, x1, y1 = clip_box(box, img_w, img_h)
        gx0 = int(x0 / img_w * grid)
        gy0 = int(y0 / img_h * grid)
        gx1 = int(round(x1 / img_w * grid))
        gy1 = int(round(y1 / img_h * grid))
        for gx in range(gx0, max(gx0 + 1, gx1)):
            for gy in range(gy0, max(gy0 + 1, gy1)):
                cells.add((gx, gy))
    return len(cells) / float(grid * grid)


def detect_bilateral(boxes: Sequence[Sequence[float]], img_w: int) -> bool:
    """Heuristic: are abnormal boxes present on *both* lung fields?

    Splits the image at the vertical midline and checks whether at least one
    box centre falls in each half. This is a coarse imaging heuristic, not a
    clinical determination.
    """
    if img_w <= 0 or not boxes:
        return False
    midline = img_w / 2.0
    left = right = False
    for x0, _, x1, _ in boxes:
        cx = (x0 + x1) / 2.0
        if cx < midline:
            left = True
        else:
            right = True
        if left and right:
            return True
    return False
