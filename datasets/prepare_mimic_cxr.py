"""Prepare the MIMIC-CXR dataset (image + free-text report pairs).

Source (obtain yourself; PhysioNet CREDENTIALED access + training required):
    https://physionet.org/content/mimic-cxr/

MIMIC-CXR is credentialed data. You must complete the required CITI training and
sign the data use agreement on PhysioNet before downloading. This script does
NOT and CANNOT download it; it only validates a local copy and builds an index
of image/report pairs for the text model and RAG components.

Expected local layout under ``$PPX_DATA_DIR/mimic_cxr``:
    files/pXX/pXXXXXXXX/sYYYYYYYY/*.jpg    # images
    files/pXX/pXXXXXXXX/sYYYYYYYY.txt      # free-text reports

Usage:
    python -m datasets.prepare_mimic_cxr
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Tuple

from app.logging_config import get_logger
from datasets.common import check_paths, dataset_root, write_splits

logger = get_logger(__name__)

DATASET = "mimic_cxr"


def _index_pairs(files_root: Path, limit: int = 0) -> List[Tuple[str, str, str]]:
    """Return ``(study_id, image_path, report_path)`` tuples for study/report pairs."""
    pairs: List[Tuple[str, str, str]] = []
    for report_path in files_root.rglob("s*.txt"):
        study_id = report_path.stem
        study_dir = report_path.with_suffix("")
        if not study_dir.is_dir():
            continue
        images = sorted(study_dir.glob("*.jpg"))
        if not images:
            continue
        pairs.append((study_id, str(images[0]), str(report_path)))
        if limit and len(pairs) >= limit:
            break
    return pairs


def prepare(limit: int = 0) -> None:
    root = dataset_root(DATASET)
    ok, messages = check_paths(root, [], ["files"])
    for m in messages:
        logger.info("[mimic] %s", m)
    if not ok:
        logger.error(
            "[mimic] dataset not ready. MIMIC-CXR requires PhysioNet credentialed "
            "access; complete CITI training and the DUA, then download it yourself."
        )
        return

    pairs = _index_pairs(root / "files", limit=limit)
    if not pairs:
        logger.warning("[mimic] no image/report pairs found under files/.")
        return

    index_path = root / "processed" / "pairs.csv"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with index_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["study_id", "image_path", "report_path"])
        writer.writerows(pairs)
    logger.info("[mimic] indexed %d image/report pairs -> %s", len(pairs), index_path)

    write_splits([p[0] for p in pairs], root / "splits")
    logger.info("[mimic] preparation complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare MIMIC-CXR dataset.")
    parser.add_argument("--limit", type=int, default=0, help="Index at most N pairs (0 = all).")
    args = parser.parse_args()
    prepare(limit=args.limit)


if __name__ == "__main__":
    main()
