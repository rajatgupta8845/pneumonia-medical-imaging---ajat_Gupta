"""Tests for mask utilities: RLE decode/encode, mask-to-bbox, area fraction."""

from __future__ import annotations

import numpy as np

from app.utils import mask_utils


def test_rle_decode_empty():
    mask = mask_utils.rle_decode("-1", 10, 10)
    assert mask.shape == (10, 10)
    assert mask.sum() == 0


def test_rle_roundtrip_single_run():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:5, 3:6] = 1  # a 3x3 block
    encoded = mask_utils.rle_encode(mask)
    decoded = mask_utils.rle_decode(encoded, 10, 10)
    assert np.array_equal(mask, decoded)


def test_rle_decode_known_pattern():
    # Column-major, 1-indexed: start=1 length=3 fills first 3 pixels of column 0.
    mask = mask_utils.rle_decode("1 3", 4, 4)
    assert mask[0, 0] == 1 and mask[1, 0] == 1 and mask[2, 0] == 1
    assert mask[3, 0] == 0


def test_mask_to_bbox_basic():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:40, 30:60] = 1
    box = mask_utils.mask_to_bbox(mask)
    assert box == (30.0, 20.0, 60.0, 40.0)


def test_mask_to_bbox_empty_returns_none():
    assert mask_utils.mask_to_bbox(np.zeros((10, 10), dtype=np.uint8)) is None


def test_mask_to_bboxes_two_components():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:20, 10:20] = 1
    mask[60:70, 60:80] = 1
    boxes = mask_utils.mask_to_bboxes(mask)
    assert len(boxes) == 2
    # Sort by x for deterministic comparison.
    boxes = sorted(boxes, key=lambda b: b[0])
    assert boxes[0] == (10.0, 10.0, 20.0, 20.0)
    assert boxes[1] == (60.0, 60.0, 80.0, 70.0)


def test_mask_area_fraction():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[:5, :] = 1  # half the pixels
    assert mask_utils.mask_area_fraction(mask) == 0.5


def test_binarize_threshold():
    prob = np.array([[0.2, 0.6], [0.5, 0.9]], dtype=np.float32)
    out = mask_utils.binarize(prob, 0.5)
    assert out.tolist() == [[0, 1], [1, 1]]
