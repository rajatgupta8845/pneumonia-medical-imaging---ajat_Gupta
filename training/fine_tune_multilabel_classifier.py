"""Fine-tune the multi-label chest X-ray classifier.

Expects a CheXpert-style normalised CSV (produced by
``datasets.prepare_chexpert``) with a ``Path`` column plus one 0/1 column per
project label. Fine-tunes a pretrained backbone (DenseNet121 by default) with
BCE-with-logits, mixed precision, early stopping, and best-checkpoint saving
into ``multilabel_classifier.pt``.

Usage:
    python -m training.fine_tune_multilabel_classifier \
        --labels-csv data/chexpert/processed/train_labels.csv \
        --images-root data/chexpert
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Tuple

import numpy as np

from app.logging_config import get_logger
from app.models.multilabel_classifier import build_backbone
from config import DISEASE_LABELS
from training.common import (
    EarlyStopping,
    apply_overrides,
    base_arg_parser,
    load_config,
    make_amp,
    resolve_train_device,
    save_checkpoint,
)

logger = get_logger(__name__)


def _read_rows(labels_csv: Path) -> List[Tuple[str, List[float]]]:
    rows = []
    with labels_csv.open(newline="") as fh:
        for row in csv.DictReader(fh):
            labels = [float(row.get(l, "0") or 0) for l in DISEASE_LABELS]
            rows.append((row["Path"], labels))
    return rows


def _build_dataset(rows, images_root: Path, image_size: int):
    import torch
    from PIL import Image
    from torch.utils.data import Dataset

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    class ClsDataset(Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            rel_path, labels = self.items[idx]
            img = Image.open(images_root / rel_path).convert("RGB").resize((image_size, image_size))
            arr = (np.array(img, dtype=np.float32) / 255.0 - mean) / std
            img_t = torch.from_numpy(arr).permute(2, 0, 1)
            return img_t, torch.tensor(labels, dtype=torch.float32)

    return ClsDataset(rows)


def fine_tune(labels_csv: Path, images_root: Path, cfg: dict, device: str) -> None:
    import torch
    from torch.utils.data import DataLoader, random_split

    rows = _read_rows(labels_csv)
    if not rows:
        logger.error("no rows found in %s", labels_csv)
        return
    logger.info("loaded %d labelled rows", len(rows))

    image_size = cfg.get("image_size", 512)
    dataset = _build_dataset(rows, images_root, image_size)
    n_val = max(1, int(len(dataset) * 0.1))
    train_ds, val_ds = random_split(
        dataset, [len(dataset) - n_val, n_val],
        generator=torch.Generator().manual_seed(cfg.get("seed", 42)),
    )
    train_loader = DataLoader(train_ds, batch_size=cfg.get("batch_size", 16), shuffle=True,
                              num_workers=cfg.get("num_workers", 4))
    val_loader = DataLoader(val_ds, batch_size=cfg.get("batch_size", 16),
                            num_workers=cfg.get("num_workers", 4))

    model = build_backbone(cfg.get("backbone", "densenet121"), len(DISEASE_LABELS))
    if cfg.get("pretrained", True):
        _load_pretrained_backbone_weights(model, cfg.get("backbone", "densenet121"))
    model = model.to(device)

    criterion = torch.nn.BCEWithLogitsLoss()
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.get("learning_rate", 1e-4),
                              weight_decay=cfg.get("weight_decay", 1e-5))
    autocast, scaler = make_amp(device, cfg.get("mixed_precision", True))
    stopper = EarlyStopping(patience=cfg.get("early_stopping_patience", 8))

    for epoch in range(cfg.get("epochs", 30)):
        model.train()
        train_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optim.zero_grad()
            with autocast():
                loss = criterion(model(imgs), labels)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                with autocast():
                    val_loss += criterion(model(imgs), labels).item()
        val_loss /= max(1, len(val_loader))
        logger.info("epoch %d train=%.4f val=%.4f", epoch,
                    train_loss / max(1, len(train_loader)), val_loss)

        if stopper.update(val_loss):
            save_checkpoint(model, cfg.get("output_name", "multilabel_classifier.pt"),
                            {"epoch": epoch, "val_loss": val_loss, "labels": DISEASE_LABELS})
        if stopper.should_stop:
            logger.info("early stopping at epoch %d", epoch)
            break


def _load_pretrained_backbone_weights(model, backbone: str) -> None:
    """Load ImageNet-pretrained backbone weights, keeping the new head random."""
    import torch
    import torchvision.models as tvm

    try:
        if backbone == "densenet121":
            pre = tvm.densenet121(weights=tvm.DenseNet121_Weights.IMAGENET1K_V1)
        elif backbone == "convnext_tiny":
            pre = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        elif backbone == "swin_tiny":
            pre = tvm.swin_t(weights=tvm.Swin_T_Weights.IMAGENET1K_V1)
        elif backbone == "vit_base":
            pre = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1)
        else:
            return
        pre_state = pre.state_dict()
        model_state = model.state_dict()
        # Copy only matching-shape tensors (skips the replaced classifier head).
        for k, v in pre_state.items():
            if k in model_state and model_state[k].shape == v.shape:
                model_state[k] = v
        model.load_state_dict(model_state)
        logger.info("initialised %s from ImageNet-pretrained weights.", backbone)
    except Exception as exc:  # noqa: BLE001
        logger.warning("could not load pretrained backbone weights: %s", exc)


def main() -> None:
    parser = base_arg_parser("Fine-tune the multi-label classifier.")
    parser.add_argument("--labels-csv", type=Path, required=True)
    parser.add_argument("--images-root", type=Path, required=True)
    args = parser.parse_args()
    cfg = apply_overrides(load_config("multilabel_classifier", args.config), args)
    device = resolve_train_device(args.device)
    fine_tune(args.labels_csv, args.images_root, cfg, device)


if __name__ == "__main__":
    main()
