"""Fine-tune the biomedical text classifier (PubMedBERT head).

Fine-tunes a pretrained PubMedBERT/BioBERT encoder with a multi-label head to
extract project labels from free-text radiology reports (e.g. MIMIC-CXR reports
paired with CheXpert-style labels). Saves ``text_classifier.pt``.

Expects a CSV with a ``text`` column plus one 0/1 column per project label.

Usage:
    python -m training.fine_tune_text_classifier --labels-csv data/reports_labels.csv
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Tuple

from app.logging_config import get_logger
from config import DISEASE_LABELS, settings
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
            rows.append((row.get("text", ""), labels))
    return rows


def fine_tune(labels_csv: Path, cfg: dict, device: str) -> None:
    import torch
    from torch.utils.data import DataLoader, Dataset, random_split
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    rows = _read_rows(labels_csv)
    if not rows:
        logger.error("no rows found in %s", labels_csv)
        return
    logger.info("loaded %d report rows", len(rows))

    tokenizer = AutoTokenizer.from_pretrained(cfg.get("base_model", settings.text_model_id))
    max_length = cfg.get("max_length", 320)

    class TextDataset(Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            text, labels = self.items[idx]
            enc = tokenizer(text, truncation=True, max_length=max_length,
                            padding="max_length", return_tensors="pt")
            return (
                {k: v.squeeze(0) for k, v in enc.items()},
                torch.tensor(labels, dtype=torch.float32),
            )

    dataset = TextDataset(rows)
    n_val = max(1, int(len(dataset) * 0.1))
    train_ds, val_ds = random_split(
        dataset, [len(dataset) - n_val, n_val],
        generator=torch.Generator().manual_seed(cfg.get("seed", 42)),
    )
    train_loader = DataLoader(train_ds, batch_size=cfg.get("batch_size", 16), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.get("batch_size", 16))

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.get("base_model", settings.text_model_id),
        num_labels=len(DISEASE_LABELS),
        problem_type="multi_label_classification",
    ).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=cfg.get("learning_rate", 2e-5))
    autocast, scaler = make_amp(device, cfg.get("mixed_precision", True))
    stopper = EarlyStopping(patience=cfg.get("early_stopping_patience", 8))

    for epoch in range(cfg.get("epochs", 8)):
        model.train()
        train_loss = 0.0
        for enc, labels in train_loader:
            enc = {k: v.to(device) for k, v in enc.items()}
            labels = labels.to(device)
            optim.zero_grad()
            with autocast():
                out = model(**enc, labels=labels)
            scaler.scale(out.loss).backward()
            scaler.step(optim)
            scaler.update()
            train_loss += out.loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for enc, labels in val_loader:
                enc = {k: v.to(device) for k, v in enc.items()}
                labels = labels.to(device)
                with autocast():
                    val_loss += model(**enc, labels=labels).loss.item()
        val_loss /= max(1, len(val_loader))
        logger.info("epoch %d train=%.4f val=%.4f", epoch,
                    train_loss / max(1, len(train_loader)), val_loss)

        if stopper.update(val_loss):
            save_checkpoint(model, cfg.get("output_name", "text_classifier.pt"),
                            {"epoch": epoch, "val_loss": val_loss, "labels": DISEASE_LABELS})
        if stopper.should_stop:
            logger.info("early stopping at epoch %d", epoch)
            break


def main() -> None:
    parser = base_arg_parser("Fine-tune the biomedical text classifier.")
    parser.add_argument("--labels-csv", type=Path, required=True)
    args = parser.parse_args()
    cfg = apply_overrides(load_config("text_classifier", args.config), args)
    device = resolve_train_device(args.device)
    fine_tune(args.labels_csv, cfg, device)


if __name__ == "__main__":
    main()
