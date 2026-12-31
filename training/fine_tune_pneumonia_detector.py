"""Fine-tune the pneumonia / lung-opacity detector.

This wraps Ultralytics YOLO fine-tuning from a pretrained checkpoint (never from
scratch). It expects the RSNA dataset to have been prepared with
``datasets.prepare_rsna`` (YOLO labels + splits) and a YOLO data YAML.

The script is intentionally thin: Ultralytics owns the training loop, AMP, and
checkpointing. We fine-tune from ``base_checkpoint`` and copy the best weights
into the project weights directory as ``pneumonia_detector.pt``.

Usage:
    python -m training.fine_tune_pneumonia_detector --data-yaml data/rsna.yaml
"""

from __future__ import annotations

import shutil
from pathlib import Path

from app.logging_config import get_logger
from config import settings
from training.common import apply_overrides, base_arg_parser, load_config, resolve_train_device

logger = get_logger(__name__)


def fine_tune(data_yaml: Path, cfg: dict, device: str) -> None:
    try:
        from ultralytics import YOLO
    except Exception as exc:  # noqa: BLE001
        logger.error("ultralytics is required: pip install ultralytics (%s)", exc)
        return

    if not data_yaml.is_file():
        logger.error(
            "data YAML not found: %s. Create one pointing at the RSNA YOLO labels "
            "produced by datasets.prepare_rsna.", data_yaml
        )
        return

    model = YOLO(cfg.get("base_checkpoint", "yolov8m.pt"))  # pretrained -> fine-tune
    logger.info("fine-tuning detector from %s on %s", cfg.get("base_checkpoint"), device)
    results = model.train(
        data=str(data_yaml),
        epochs=cfg.get("epochs", 50),
        imgsz=cfg.get("image_size", 640),
        batch=cfg.get("batch_size", 8),
        lr0=cfg.get("learning_rate", 0.001),
        weight_decay=cfg.get("weight_decay", 0.0005),
        device=0 if device == "cuda" else "cpu",
        patience=cfg.get("early_stopping_patience", 8),
        amp=cfg.get("mixed_precision", True),
        seed=cfg.get("seed", 42),
        verbose=True,
    )

    # Copy the best checkpoint into the project weights directory.
    best = Path(getattr(results, "save_dir", "runs/detect/train")) / "weights" / "best.pt"
    if best.is_file():
        settings.ensure_dirs()
        dest = settings.weight_path(cfg.get("output_name", "pneumonia_detector.pt"))
        shutil.copyfile(best, dest)
        logger.info("copied best detector weights -> %s", dest)
    else:
        logger.warning("could not locate best.pt at %s", best)


def main() -> None:
    parser = base_arg_parser("Fine-tune the pneumonia detector.")
    parser.add_argument("--data-yaml", type=Path, required=True,
                        help="Ultralytics data YAML describing train/val images + labels.")
    args = parser.parse_args()
    cfg = apply_overrides(load_config("pneumonia_detector", args.config), args)
    device = resolve_train_device(args.device)
    fine_tune(args.data_yaml, cfg, device)


if __name__ == "__main__":
    main()
