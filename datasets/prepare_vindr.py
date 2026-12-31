"""Prepare the VinDr-CXR dataset (multi-disease chest X-ray with bboxes).

Source (obtain yourself, per licence; PhysioNet credentialed access):
    https://physionet.org/content/vindr-cxr/

Expected local layout under ``$PPX_DATA_DIR/vindr_cxr``:
    annotations/annotations_train.csv   # image_id,class_name,x_min,y_min,x_max,y_max,...
    train/*.dicom

Converts the multi-class bounding-box annotations into COCO format and writes
splits. No downloading occurs here.

Usage:
    python -m datasets.prepare_vindr
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from app.logging_config import get_logger
from datasets.common import check_paths, dataset_root, write_coco, write_splits

logger = get_logger(__name__)

DATASET = "vindr_cxr"
# "No finding" rows are dropped from detection annotations.
_NO_FINDING = {"No finding", "no_finding", "No Finding"}


def _read_annotations(csv_path: Path):
    rows_by_image: Dict[str, List[dict]] = defaultdict(list)
    categories: Dict[str, int] = {}
    with csv_path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            cls = row.get("class_name", "").strip()
            if cls in _NO_FINDING or not row.get("x_min"):
                rows_by_image.setdefault(row["image_id"], [])
                continue
            if cls not in categories:
                categories[cls] = len(categories) + 1
            rows_by_image[row["image_id"]].append(
                {
                    "category_id": categories[cls],
                    "bbox_xyxy": [
                        float(row["x_min"]), float(row["y_min"]),
                        float(row["x_max"]), float(row["y_max"]),
                    ],
                }
            )
    return rows_by_image, categories


def prepare() -> None:
    root = dataset_root(DATASET)
    ok, messages = check_paths(root, ["annotations/annotations_train.csv"], ["train"])
    for m in messages:
        logger.info("[vindr] %s", m)
    if not ok:
        logger.error("[vindr] dataset not ready; aborting. See README.")
        return

    rows_by_image, categories = _read_annotations(root / "annotations" / "annotations_train.csv")
    image_ids = sorted(rows_by_image.keys())

    images, annotations = [], []
    ann_id = 1
    for img_idx, image_id in enumerate(image_ids, 1):
        images.append({"id": img_idx, "file_name": f"train/{image_id}.dicom"})
        for ann in rows_by_image[image_id]:
            x0, y0, x1, y1 = ann["bbox_xyxy"]
            annotations.append({
                "id": ann_id,
                "image_id": img_idx,
                "category_id": ann["category_id"],
                "bbox": [x0, y0, x1 - x0, y1 - y0],
                "area": (x1 - x0) * (y1 - y0),
                "iscrowd": 0,
            })
            ann_id += 1

    coco_categories = [{"id": cid, "name": name} for name, cid in categories.items()]
    write_coco(root / "coco" / "annotations_train.json", images, annotations, coco_categories)
    write_splits(image_ids, root / "splits")
    logger.info("[vindr] preparation complete (%d classes).", len(categories))


def main() -> None:
    argparse.ArgumentParser(description="Prepare VinDr-CXR dataset.").parse_args()
    prepare()


if __name__ == "__main__":
    main()
