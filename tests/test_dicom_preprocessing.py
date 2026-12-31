"""Tests for image preprocessing.

DICOM parsing needs pydicom + a real DICOM file, so those tests are skipped when
pydicom is unavailable. The format-agnostic preprocessing path is always tested
using a synthetic PNG so the resize/RGB/original-shape logic is verified.
"""

from __future__ import annotations

import io

import numpy as np
import pytest

from app.utils import image_io

pytest.importorskip("PIL", reason="Pillow required for image preprocessing tests")
from PIL import Image  # noqa: E402


def _make_png_bytes(width: int, height: int) -> bytes:
    arr = (np.random.default_rng(0).random((height, width)) * 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(arr).save(buffer, format="PNG")
    return buffer.getvalue()


def test_is_supported():
    assert image_io.is_supported("scan.dcm")
    assert image_io.is_supported("scan.PNG")
    assert image_io.is_supported("scan.jpeg")
    assert not image_io.is_supported("notes.txt")


def test_load_standard_image_grayscale():
    png = _make_png_bytes(64, 48)
    gray = image_io.load_standard_image(png)
    assert gray.ndim == 2
    assert gray.shape == (48, 64)
    assert gray.dtype == np.uint8


def test_load_image_from_upload_png():
    png = _make_png_bytes(30, 40)
    gray = image_io.load_image_from_upload("upload.png", png)
    assert gray.shape == (40, 30)


def test_preprocess_returns_rgb_and_original_shape():
    png = _make_png_bytes(200, 100)
    gray = image_io.load_standard_image(png)
    rgb, original_hw = image_io.preprocess(gray, size=128)
    assert rgb.shape == (128, 128, 3)
    assert original_hw == (100, 200)  # (H, W) of the source


def test_to_rgb_from_gray():
    gray = np.zeros((10, 10), dtype=np.uint8)
    rgb = image_io.to_rgb(gray)
    assert rgb.shape == (10, 10, 3)


def test_unsupported_upload_raises():
    with pytest.raises(ValueError):
        image_io.load_image_from_upload("bad.txt", b"nope")
