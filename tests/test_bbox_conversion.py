"""Tests for bounding-box conversion utilities (pure Python, no models)."""

from __future__ import annotations

import pytest

from app.utils import bbox_utils


def test_xyxy_xywh_roundtrip():
    box = (10.0, 20.0, 110.0, 220.0)
    xywh = bbox_utils.xyxy_to_xywh(box)
    assert xywh == (10.0, 20.0, 100.0, 200.0)
    assert bbox_utils.xywh_to_xyxy(xywh) == box


def test_xyxy_yolo_roundtrip():
    box = (100.0, 100.0, 300.0, 500.0)
    img_w, img_h = 1000, 1000
    yolo = bbox_utils.xyxy_to_yolo(box, img_w, img_h)
    # centre (200, 300) normalised -> (0.2, 0.3); size (200, 400) -> (0.2, 0.4)
    assert yolo == pytest.approx((0.2, 0.3, 0.2, 0.4))
    back = bbox_utils.yolo_to_xyxy(yolo, img_w, img_h)
    assert back == pytest.approx(box)


def test_yolo_requires_positive_dims():
    with pytest.raises(ValueError):
        bbox_utils.xyxy_to_yolo((0, 0, 1, 1), 0, 100)


def test_clip_box():
    clipped = bbox_utils.clip_box((-10, -10, 200, 200), 100, 150)
    assert clipped == (0.0, 0.0, 100.0, 150.0)


def test_iou_identical_and_disjoint():
    box = (0, 0, 10, 10)
    assert bbox_utils.iou(box, box) == pytest.approx(1.0)
    assert bbox_utils.iou(box, (100, 100, 110, 110)) == 0.0


def test_iou_half_overlap():
    a = (0, 0, 10, 10)
    b = (5, 0, 15, 10)
    # intersection 50, union 150 -> 1/3
    assert bbox_utils.iou(a, b) == pytest.approx(1 / 3, rel=1e-3)


def test_total_area_fraction_single_box():
    # A box covering a quarter of the image should give ~0.25.
    frac = bbox_utils.total_area_fraction([(0, 0, 500, 500)], 1000, 1000)
    assert frac == pytest.approx(0.25, abs=0.01)


def test_total_area_fraction_overlap_not_double_counted():
    boxes = [(0, 0, 500, 500), (250, 250, 750, 750)]
    frac = bbox_utils.total_area_fraction(boxes, 1000, 1000)
    # Two 0.25 boxes overlapping by 0.0625 -> union ~0.4375, definitely < 0.5.
    assert frac < 0.5
    assert frac > 0.25


def test_detect_bilateral():
    left = (100, 100, 200, 200)   # centre x=150 (< 500)
    right = (700, 100, 800, 200)  # centre x=750 (> 500)
    assert bbox_utils.detect_bilateral([left, right], 1000) is True
    assert bbox_utils.detect_bilateral([left], 1000) is False
