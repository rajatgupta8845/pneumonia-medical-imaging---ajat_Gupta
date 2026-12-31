"""Shared training utilities used by every fine-tuning script.

Provides config loading from ``config/model_config.yaml``, device/AMP setup,
an early-stopping helper, and best-checkpoint saving. Keeping these here means
each ``fine_tune_*.py`` script stays focused on its model-specific data and loop.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

from app.logging_config import get_logger
from config import settings

logger = get_logger(__name__)


def load_config(section: str, config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load ``common`` + a named section from the YAML config, merged."""
    import yaml

    config_path = config_path or (settings.project_root / "config" / "model_config.yaml")
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)
    merged = dict(cfg.get("common", {}))
    merged.update(cfg.get(section, {}))
    return merged


def resolve_train_device(preference: str = "auto") -> str:
    """Resolve a torch device string for training."""
    from app.models.base import resolve_device

    return resolve_device(preference)


def make_amp(device: str, enabled: bool):
    """Return ``(autocast_context_factory, GradScaler)`` for mixed precision."""
    import torch

    use_amp = bool(enabled) and device == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    def autocast():
        return torch.cuda.amp.autocast(enabled=use_amp)

    return autocast, scaler


@dataclass
class EarlyStopping:
    """Simple early-stopping tracker on a monitored metric (lower is better)."""

    patience: int = 8
    best: float = field(default=float("inf"))
    counter: int = 0
    should_stop: bool = False

    def update(self, metric: float) -> bool:
        """Return True if this is a new best (caller should checkpoint)."""
        if metric < self.best:
            self.best = metric
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


def save_checkpoint(model, output_name: str, extra: Optional[Dict[str, Any]] = None) -> Path:
    """Save a model state dict (plus optional metadata) into the weights dir."""
    import torch

    settings.ensure_dirs()
    out_path = settings.weights_dir / output_name
    payload: Dict[str, Any] = {"model_state_dict": model.state_dict()}
    if extra:
        payload.update(extra)
    torch.save(payload, out_path)
    logger.info("saved checkpoint -> %s", out_path)
    return out_path


def base_arg_parser(description: str) -> argparse.ArgumentParser:
    """Return an argparse parser with the common fine-tuning flags."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=None, help="Path to model_config.yaml.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--data-dir", type=Path, default=None, help="Override dataset root.")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision.")
    return parser


def apply_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Apply CLI overrides onto a config dict."""
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.learning_rate is not None:
        cfg["learning_rate"] = args.learning_rate
    if args.no_amp:
        cfg["mixed_precision"] = False
    return cfg
