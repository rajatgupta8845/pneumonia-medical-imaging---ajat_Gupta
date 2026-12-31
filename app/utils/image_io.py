"""Image loading and preprocessing for chest X-rays.

Supports DICOM (``.dcm``), PNG, JPG and JPEG. DICOM handling applies the
standard windowing pipeline (rescale slope/intercept, VOI LUT, and
photometric-interpretation inversion for MONOCHROME1) and returns an 8-bit
grayscale image so downstream models see a consistent representation.

``pydicom`` and ``Pillow`` are optional at import time: the module degrades
gracefully and raises a clear error only when a format is actually requested
without its dependency installed.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Tuple, Union

import numpy as np

try:  # Pillow is required for PNG/JPG and for resizing.
    from PIL import Image

    _HAS_PIL = True
except Exception:  # pragma: no cover - exercised only when Pillow missing
    _HAS_PIL = False

try:  # pydicom is optional; only needed for DICOM input.
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_voi_lut

    _HAS_PYDICOM = True
except Exception:  # pragma: no cover
    _HAS_PYDICOM = False

PathLike = Union[str, Path]

DICOM_SUFFIXES = {".dcm", ".dicom"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
SUPPORTED_SUFFIXES = DICOM_SUFFIXES | IMAGE_SUFFIXES


def is_supported(path: PathLike) -> bool:
    """Return True if the file extension is a supported image format."""
    return Path(path).suffix.lower() in SUPPORTED_SUFFIXES


def _to_uint8(array: np.ndarray) -> np.ndarray:
    """Min-max normalise an array to ``uint8`` in ``[0, 255]``."""
    array = array.astype(np.float32)
    lo, hi = float(array.min()), float(array.max())
    if hi - lo < 1e-6:
        return np.zeros_like(array, dtype=np.uint8)
    array = (array - lo) / (hi - lo)
    return (array * 255.0).clip(0, 255).astype(np.uint8)


def load_dicom(path: PathLike) -> np.ndarray:
    """Load a DICOM file into an 8-bit grayscale ``(H, W)`` array.

    Raises:
        RuntimeError: If ``pydicom`` is not installed.
    """
    if not _HAS_PYDICOM:
        raise RuntimeError(
            "pydicom is required to read DICOM files. Install with `pip install pydicom`."
        )
    ds = pydicom.dcmread(str(path))
    pixels = ds.pixel_array.astype(np.float32)

    # Apply rescale slope / intercept when present.
    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
    pixels = pixels * slope + intercept

    # Apply VOI LUT / windowing when available.
    try:
        pixels = apply_voi_lut(pixels, ds)
    except Exception:
        pass  # Fall back to the raw rescaled pixels.

    # MONOCHROME1 means low values are white; invert for a consistent look.
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        pixels = pixels.max() - pixels

    return _to_uint8(pixels)


def load_standard_image(path_or_bytes: Union[PathLike, bytes]) -> np.ndarray:
    """Load a PNG/JPG image as an 8-bit grayscale ``(H, W)`` array."""
    if not _HAS_PIL:
        raise RuntimeError("Pillow is required to read PNG/JPG images. `pip install pillow`.")
    if isinstance(path_or_bytes, (bytes, bytearray)):
        img = Image.open(io.BytesIO(path_or_bytes))
    else:
        img = Image.open(str(path_or_bytes))
    img = img.convert("L")  # grayscale
    return np.array(img, dtype=np.uint8)


def load_image(path: PathLike) -> np.ndarray:
    """Dispatch to the right loader based on file extension.

    Returns an 8-bit grayscale ``(H, W)`` array regardless of input format.
    """
    suffix = Path(path).suffix.lower()
    if suffix in DICOM_SUFFIXES:
        return load_dicom(path)
    if suffix in IMAGE_SUFFIXES:
        return load_standard_image(path)
    raise ValueError(f"Unsupported image format: {suffix!r}")


def load_image_from_upload(filename: str, content: bytes) -> np.ndarray:
    """Load an image from an in-memory upload (used by the FastAPI endpoint)."""
    suffix = Path(filename).suffix.lower()
    if suffix in DICOM_SUFFIXES:
        if not _HAS_PYDICOM:
            raise RuntimeError("pydicom is required to read DICOM uploads.")
        ds = pydicom.dcmread(io.BytesIO(content))
        pixels = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
        intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
        pixels = pixels * slope + intercept
        try:
            pixels = apply_voi_lut(pixels, ds)
        except Exception:
            pass
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            pixels = pixels.max() - pixels
        return _to_uint8(pixels)
    if suffix in IMAGE_SUFFIXES:
        return load_standard_image(content)
    raise ValueError(f"Unsupported upload format: {suffix!r}")


def resize_image(image: np.ndarray, size: int) -> np.ndarray:
    """Resize a grayscale array to ``(size, size)`` using bilinear interpolation."""
    if not _HAS_PIL:
        raise RuntimeError("Pillow is required for resizing.")
    img = Image.fromarray(image)
    img = img.resize((size, size), Image.BILINEAR)
    return np.array(img, dtype=np.uint8)


def to_rgb(image: np.ndarray) -> np.ndarray:
    """Stack a grayscale ``(H, W)`` array into a 3-channel ``(H, W, 3)`` array."""
    if image.ndim == 2:
        return np.stack([image] * 3, axis=-1)
    return image


def preprocess(image: np.ndarray, size: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Resize + convert to RGB, returning the array and the *original* ``(H, W)``.

    The original shape is returned so detection boxes produced on the resized
    image can be mapped back to the uploaded resolution.
    """
    original_hw = (image.shape[0], image.shape[1])
    resized = resize_image(image, size)
    return to_rgb(resized), original_hw
