"""Prepare the RSNA Pneumonia Detection Challenge dataset.

Source (obtain yourself, per licence):
    https://www.kaggle.com/c/rsna-pneumonia-detection-challenge

Expected local layout under ``$PPX_DATA_DIR/rsna_pneumonia``:
    stage_2_train_labels.csv         # patientId,x,y,width,height,Target
    stage_2_train_images/*.dcm

This script converts the bounding-box CSV into YOLO label files (one .txt per
image, class 0 = lung_opacity) and writes deterministic train/val/test splits.
It never downloads data; it only validates and converts what is already present.

Usage:
    python -m datasets.prepare_rsna --out-format yolo
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from app.logging_config import get_logger
from app.utils import bbox_utils
from datasets.common import check_paths, dataset_root, write_splits, write_yolo_label

logger = get_logger(__name__)

DATASET = "rsna_pneumonia"
# RSNA images are 1024x1024 DICOMs.
IMG_SIZE = 1024


def _read_labels(csv_path: Path) -> Dict[str, List[Tuple[float, float, float, float]]]:
    """Return ``patientId -> list of (x, y, w, h)`` for positive boxes only."""
    boxes: Dict[str, List[Tuple[float, float, float, float]]] = defaultdict(list)
    with csv_path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("Target") == "1" and row.get("x"):
                boxes[row["patientId"]].append(
                    (float(row["x"]), float(row["y"]), float(row["width"]), float(row["height"]))
                )
            else:
                boxes.setdefault(row["patientId"], [])
    return boxes


def prepare(out_format: str = "yolo") -> None:
    root = dataset_root(DATASET)
    ok, messages = check_paths(root, ["stage_2_train_labels.csv"], ["stage_2_train_images"])
    for m in messages:
        logger.info("[rsna] %s", m)
    if not ok:
        logger.error("[rsna] dataset not ready; aborting. See README for download steps.")
        return

    boxes = _read_labels(root / "stage_2_train_labels.csv")
    patient_ids = sorted(boxes.keys())
    logger.info("[rsna] %d patients (%d positive)", len(patient_ids),
                sum(1 for v in boxes.values() if v))

    if out_format == "yolo":
        label_dir = root / "yolo_labels"
        for pid, patient_boxes in boxes.items():
            rows = []
            for (x, y, w, h) in patient_boxes:
                xc, yc, nw, nh = bbox_utils.xyxy_to_yolo(
                    bbox_utils.xywh_to_xyxy((x, y, w, h)), IMG_SIZE, IMG_SIZE
                )
                rows.append((0, xc, yc, nw, nh))
            write_yolo_label(label_dir / f"{pid}.txt", rows)
        logger.info("[rsna] wrote YOLO labels to %s", label_dir)

    write_splits(patient_ids, root / "splits")
    logger.info("[rsna] preparation complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare RSNA Pneumonia dataset.")
    parser.add_argument("--out-format", choices=["yolo"], default="yolo")
    args = parser.parse_args()
    prepare(out_format=args.out_format)


if __name__ == "__main__":
    main()
