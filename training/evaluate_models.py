"""Evaluate fine-tuned models on held-out data.

Computes standard metrics per task:
    * Classifier: per-label AUROC (falls back to accuracy if sklearn absent).
    * Segmenter: mean Dice / IoU on a held-out image/mask folder.

This script only evaluates; it does not train. It writes a JSON metrics summary
to the outputs directory.

Usage:
    python -m training.evaluate_models classifier --labels-csv data/val.csv --images-root data/
    python -m training.evaluate_models segmenter --images-dir data/val_imgs --masks-dir data/val_masks
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from app.logging_config import get_logger
from config import DISEASE_LABELS, settings

logger = get_logger(__name__)


def evaluate_classifier(labels_csv: Path, images_root: Path, image_size: int = 512) -> Dict:
    import torch
    from PIL import Image

    from app.models import MultiLabelClassifier

    clf = MultiLabelClassifier().load()
    if clf.running_mode != "fine_tuned":
        logger.warning("classifier is not fine-tuned (mode=%s); metrics not meaningful.", clf.running_mode)

    y_true: List[List[float]] = []
    y_pred: List[List[float]] = []
    with labels_csv.open(newline="") as fh:
        for row in csv.DictReader(fh):
            path = images_root / row["Path"]
            if not path.is_file():
                continue
            img = Image.open(path).convert("RGB").resize((image_size, image_size))
            probs = clf.predict(np.array(img))
            y_pred.append([probs.get(l, 0.0) for l in DISEASE_LABELS])
            y_true.append([float(row.get(l, "0") or 0) for l in DISEASE_LABELS])

    metrics: Dict[str, float] = {}
    y_true_arr, y_pred_arr = np.array(y_true), np.array(y_pred)
    try:
        from sklearn.metrics import roc_auc_score

        for i, label in enumerate(DISEASE_LABELS):
            if len(np.unique(y_true_arr[:, i])) > 1:
                metrics[f"auroc_{label}"] = float(roc_auc_score(y_true_arr[:, i], y_pred_arr[:, i]))
    except Exception:
        preds_bin = (y_pred_arr >= 0.5).astype(int)
        metrics["accuracy"] = float((preds_bin == y_true_arr).mean())
    return metrics


def evaluate_segmenter(images_dir: Path, masks_dir: Path, image_size: int = 512) -> Dict:
    from PIL import Image

    from app.models import PneumothoraxSegmenter

    seg = PneumothoraxSegmenter().load()
    if seg.running_mode != "fine_tuned":
        logger.warning("segmenter is not fine-tuned (mode=%s); metrics not meaningful.", seg.running_mode)

    dices, ious = [], []
    for img_path in sorted(images_dir.glob("*.png")):
        mask_path = masks_dir / img_path.name
        if not mask_path.is_file():
            continue
        img = Image.open(img_path).convert("RGB").resize((image_size, image_size))
        gt = np.array(Image.open(mask_path).convert("L").resize((image_size, image_size))) > 127
        pred, _ = seg.predict(np.array(img))
        pred = pred.astype(bool)
        inter = np.logical_and(pred, gt).sum()
        union = np.logical_or(pred, gt).sum()
        denom = pred.sum() + gt.sum()
        dices.append((2 * inter / denom) if denom > 0 else 1.0)
        ious.append((inter / union) if union > 0 else 1.0)

    return {
        "mean_dice": float(np.mean(dices)) if dices else 0.0,
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "n_samples": len(dices),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned models.")
    sub = parser.add_subparsers(dest="task", required=True)

    p_cls = sub.add_parser("classifier")
    p_cls.add_argument("--labels-csv", type=Path, required=True)
    p_cls.add_argument("--images-root", type=Path, required=True)

    p_seg = sub.add_parser("segmenter")
    p_seg.add_argument("--images-dir", type=Path, required=True)
    p_seg.add_argument("--masks-dir", type=Path, required=True)

    args = parser.parse_args()
    if args.task == "classifier":
        metrics = evaluate_classifier(args.labels_csv, args.images_root)
    else:
        metrics = evaluate_segmenter(args.images_dir, args.masks_dir)

    settings.ensure_dirs()
    out_path = settings.output_dir / f"eval_{args.task}.json"
    out_path.write_text(json.dumps(metrics, indent=2))
    logger.info("metrics: %s", metrics)
    logger.info("wrote %s", out_path)


if __name__ == "__main__":
    main()
