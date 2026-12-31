"""Shared helpers for dataset preparation scripts.

None of these functions download credentialed data. They validate local folders,
convert annotations into YOLO/COCO format, convert RLE masks, and write
train/val/test split files. Each ``prepare_*.py`` script composes these helpers.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from app.logging_config import get_logger
from config import settings

logger = get_logger(__name__)


def dataset_root(name: str) -> Path:
    """Return the expected local root folder for a dataset."""
    return settings.data_dir / name


def check_paths(root: Path, files: Sequence[str], dirs: Sequence[str]) -> Tuple[bool, List[str]]:
    """Validate that expected files/dirs exist under ``root``.

    Returns ``(ok, messages)``.
    """
    messages: List[str] = []
    ok = root.is_dir()
    if not ok:
        return False, [f"Dataset root not found: {root}"]
    for rel in files:
        if not (root / rel).is_file():
            ok = False
            messages.append(f"Missing file: {rel}")
    for rel in dirs:
        if not (root / rel).is_dir():
            ok = False
            messages.append(f"Missing folder: {rel}")
    if ok:
        messages.append("Structure OK.")
    return ok, messages


def write_splits(
    ids: Sequence[str],
    out_dir: Path,
    ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> Dict[str, Path]:
    """Deterministically split ``ids`` into train/val/test and write files.

    Returns a mapping ``split_name -> written file path``.
    """
    assert abs(sum(ratios) - 1.0) < 1e-6, "Split ratios must sum to 1."
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = list(ids)
    random.Random(seed).shuffle(ids)
    n = len(ids)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    splits = {
        "train": ids[:n_train],
        "val": ids[n_train : n_train + n_val],
        "test": ids[n_train + n_val :],
    }
    paths: Dict[str, Path] = {}
    for split, items in splits.items():
        p = out_dir / f"{split}.txt"
        p.write_text("\n".join(items))
        paths[split] = p
        logger.info("wrote %d ids to %s", len(items), p)
    return paths


def write_yolo_label(label_path: Path, rows: Iterable[Tuple[int, float, float, float, float]]) -> None:
    """Write a YOLO label file: ``class xc yc w h`` (normalised)."""
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for cls, xc, yc, w, h in rows]
    label_path.write_text("\n".join(lines))


def write_coco(
    coco_path: Path,
    images: List[Dict],
    annotations: List[Dict],
    categories: List[Dict],
) -> None:
    """Write a COCO-format JSON annotation file."""
    coco_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"images": images, "annotations": annotations, "categories": categories}
    coco_path.write_text(json.dumps(payload, indent=2))
    logger.info("wrote COCO annotations to %s (%d images, %d anns)",
                coco_path, len(images), len(annotations))
