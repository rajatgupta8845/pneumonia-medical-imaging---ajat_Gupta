"""Prepare the SIIM-ACR Pneumothorax Segmentation dataset.

Source (obtain yourself, per licence):
    https://www.kaggle.com/c/siim-acr-pneumothorax-segmentation

Expected local layout under ``$PPX_DATA_DIR/siim_acr_pneumothorax``:
    train-rle.csv                     # ImageId, EncodedPixels (RLE, -1 = none)
    dicom-images-train/**/*.dcm

Decodes the RLE masks into PNG mask files (one per image; empty masks kept as
all-black) and writes deterministic splits. No downloading occurs here.

Usage:
    python -m datasets.prepare_siim_acr --mask-size 1024
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

from app.logging_config import get_logger
from app.utils import mask_utils
from datasets.common import check_paths, dataset_root, write_splits

logger = get_logger(__name__)

DATASET = "siim_acr_pneumothorax"


def _read_rle(csv_path: Path) -> Dict[str, List[str]]:
    """Return ``ImageId -> list of RLE strings`` (may be multiple per image)."""
    rles: Dict[str, List[str]] = defaultdict(list)
    with csv_path.open(newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        for row in reader:
            if len(row) < 2:
                continue
            image_id, rle = row[0].strip(), row[1].strip()
            rles[image_id].append(rle)
    return rles


def prepare(mask_size: int = 1024) -> None:
    root = dataset_root(DATASET)
    ok, messages = check_paths(root, ["train-rle.csv"], ["dicom-images-train"])
    for m in messages:
        logger.info("[siim] %s", m)
    if not ok:
        logger.error("[siim] dataset not ready; aborting. See README.")
        return

    try:
        from PIL import Image
    except Exception:
        logger.error("[siim] Pillow required to write PNG masks. `pip install pillow`.")
        return

    rles = _read_rle(root / "train-rle.csv")
    mask_dir = root / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)

    positive = 0
    for image_id, rle_list in rles.items():
        mask = np.zeros((mask_size, mask_size), dtype=np.uint8)
        for rle in rle_list:
            if rle and rle != "-1":
                mask = np.maximum(mask, mask_utils.rle_decode(rle, mask_size, mask_size))
        if mask.any():
            positive += 1
        Image.fromarray(mask * 255).save(mask_dir / f"{image_id}.png")

    logger.info("[siim] wrote %d masks (%d positive) to %s", len(rles), positive, mask_dir)
    write_splits(sorted(rles.keys()), root / "splits")
    logger.info("[siim] preparation complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare SIIM-ACR Pneumothorax dataset.")
    parser.add_argument("--mask-size", type=int, default=1024)
    args = parser.parse_args()
    prepare(mask_size=args.mask_size)


if __name__ == "__main__":
    main()
