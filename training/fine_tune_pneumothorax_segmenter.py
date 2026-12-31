"""Fine-tune the pneumothorax segmenter (U-Net, pretrained encoder).

Expects SIIM-ACR data prepared by ``datasets.prepare_siim_acr`` (PNG masks +
splits). Uses a pretrained ImageNet encoder and fine-tunes the whole U-Net with
a combined Dice + BCE loss, mixed precision, early stopping, and best-checkpoint
saving into ``pneumothorax_segmenter.pt``.

Usage:
    python -m training.fine_tune_pneumothorax_segmenter \
        --images-dir data/siim_acr_pneumothorax/png-images \
        --masks-dir  data/siim_acr_pneumothorax/masks
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np

from app.logging_config import get_logger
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


def _list_pairs(images_dir: Path, masks_dir: Path) -> List[Tuple[Path, Path]]:
    pairs = []
    for img in sorted(images_dir.glob("*.png")):
        mask = masks_dir / img.name
        if mask.is_file():
            pairs.append((img, mask))
    return pairs


def _build_dataset(pairs, image_size: int):
    import torch
    from PIL import Image
    from torch.utils.data import Dataset

    class SegDataset(Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            img_path, mask_path = self.items[idx]
            img = Image.open(img_path).convert("RGB").resize((image_size, image_size))
            mask = Image.open(mask_path).convert("L").resize((image_size, image_size))
            img_t = torch.from_numpy(np.array(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
            mask_t = torch.from_numpy((np.array(mask) > 127).astype(np.float32)).unsqueeze(0)
            return img_t, mask_t

    return SegDataset(pairs)


def _dice_bce_loss(logits, targets):
    import torch
    import torch.nn.functional as F

    bce = F.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    num = 2 * (probs * targets).sum(dim=(1, 2, 3)) + 1.0
    den = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + 1.0
    dice = 1 - (num / den).mean()
    return bce + dice


def fine_tune(images_dir: Path, masks_dir: Path, cfg: dict, device: str) -> None:
    import torch
    from torch.utils.data import DataLoader, random_split

    try:
        import segmentation_models_pytorch as smp
    except Exception as exc:  # noqa: BLE001
        logger.error("segmentation_models_pytorch required: pip install it (%s)", exc)
        return

    pairs = _list_pairs(images_dir, masks_dir)
    if not pairs:
        logger.error("no (image, mask) pairs found under %s / %s", images_dir, masks_dir)
        return
    logger.info("found %d image/mask pairs", len(pairs))

    image_size = cfg.get("image_size", 512)
    dataset = _build_dataset(pairs, image_size)
    n_val = max(1, int(len(dataset) * 0.1))
    train_ds, val_ds = random_split(
        dataset, [len(dataset) - n_val, n_val],
        generator=torch.Generator().manual_seed(cfg.get("seed", 42)),
    )
    train_loader = DataLoader(train_ds, batch_size=cfg.get("batch_size", 8), shuffle=True,
                              num_workers=cfg.get("num_workers", 4))
    val_loader = DataLoader(val_ds, batch_size=cfg.get("batch_size", 8),
                            num_workers=cfg.get("num_workers", 4))

    model = smp.Unet(
        encoder_name=cfg.get("encoder", "resnet34"),
        encoder_weights=cfg.get("encoder_weights", "imagenet"),  # pretrained encoder
        in_channels=3, classes=1,
    ).to(device)

    optim = torch.optim.Adam(model.parameters(), lr=cfg.get("learning_rate", 3e-4))
    autocast, scaler = make_amp(device, cfg.get("mixed_precision", True))
    stopper = EarlyStopping(patience=cfg.get("early_stopping_patience", 8))

    for epoch in range(cfg.get("epochs", 40)):
        model.train()
        train_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optim.zero_grad()
            with autocast():
                logits = model(imgs)
                loss = _dice_bce_loss(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                with autocast():
                    val_loss += _dice_bce_loss(model(imgs), masks).item()
        val_loss /= max(1, len(val_loader))
        logger.info("epoch %d train=%.4f val=%.4f", epoch, train_loss / max(1, len(train_loader)), val_loss)

        if stopper.update(val_loss):
            save_checkpoint(model, cfg.get("output_name", "pneumothorax_segmenter.pt"),
                            {"epoch": epoch, "val_loss": val_loss})
        if stopper.should_stop:
            logger.info("early stopping at epoch %d", epoch)
            break


def main() -> None:
    parser = base_arg_parser("Fine-tune the pneumothorax segmenter.")
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--masks-dir", type=Path, required=True)
    args = parser.parse_args()
    cfg = apply_overrides(load_config("pneumothorax_segmenter", args.config), args)
    device = resolve_train_device(args.device)
    fine_tune(args.images_dir, args.masks_dir, cfg, device)


if __name__ == "__main__":
    main()
