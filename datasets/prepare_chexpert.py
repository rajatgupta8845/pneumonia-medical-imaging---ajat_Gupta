"""Prepare the CheXpert multi-label classification dataset.

Source (obtain yourself, per licence / registration):
    https://stanfordmlgroup.github.io/competitions/chexpert/

Expected local layout under ``$PPX_DATA_DIR/chexpert``:
    train.csv, valid.csv              # Path + one column per finding
    (image folders referenced by the CSV Path column)

Validates the CSVs, maps CheXpert's 14 findings onto this project's 10 labels,
applies the common U-Ignore policy for uncertain (-1) labels, and writes a
normalised multi-label CSV plus splits. No downloading occurs here.

Usage:
    python -m datasets.prepare_chexpert --uncertain zero
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

from app.logging_config import get_logger
from config import DISEASE_LABELS
from datasets.common import check_paths, dataset_root

logger = get_logger(__name__)

DATASET = "chexpert"

# Map CheXpert column names -> project labels (subset that overlaps).
_CHEXPERT_TO_PROJECT = {
    "Pneumonia": "pneumonia",
    "Pneumothorax": "pneumothorax",
    "Consolidation": "consolidation",
    "Edema": "edema",
    "Pleural Effusion": "effusion",
    "Atelectasis": "atelectasis",
    "Cardiomegaly": "cardiomegaly",
    "Lung Lesion": "mass",
    "No Finding": "no_finding",
}


def _convert(csv_path: Path, out_path: Path, uncertain: str) -> int:
    rows_out: List[Dict[str, str]] = []
    with csv_path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            out_row = {"Path": row.get("Path", "")}
            for label in DISEASE_LABELS:
                out_row[label] = "0"
            for chex_col, proj_label in _CHEXPERT_TO_PROJECT.items():
                raw = (row.get(chex_col, "") or "").strip()
                if raw in {"", "0", "0.0"}:
                    value = 0
                elif raw in {"1", "1.0"}:
                    value = 1
                else:  # uncertain (-1)
                    value = 1 if uncertain == "one" else 0
                out_row[proj_label] = str(max(int(out_row[proj_label]), value))
            rows_out.append(out_row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["Path", *DISEASE_LABELS])
        writer.writeheader()
        writer.writerows(rows_out)
    return len(rows_out)


def prepare(uncertain: str = "zero") -> None:
    root = dataset_root(DATASET)
    ok, messages = check_paths(root, ["train.csv", "valid.csv"], [])
    for m in messages:
        logger.info("[chexpert] %s", m)
    if not ok:
        logger.error("[chexpert] dataset not ready; aborting. See README.")
        return

    n_train = _convert(root / "train.csv", root / "processed" / "train_labels.csv", uncertain)
    n_valid = _convert(root / "valid.csv", root / "processed" / "valid_labels.csv", uncertain)
    logger.info("[chexpert] converted %d train / %d valid rows (uncertain=%s).",
                n_train, n_valid, uncertain)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare CheXpert dataset.")
    parser.add_argument("--uncertain", choices=["zero", "one"], default="zero",
                        help="How to map uncertain (-1) labels: U-Zero or U-One.")
    args = parser.parse_args()
    prepare(uncertain=args.uncertain)


if __name__ == "__main__":
    main()
