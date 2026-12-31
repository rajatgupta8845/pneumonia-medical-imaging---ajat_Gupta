"""Base class for all model wrappers.

Every wrapper follows the same lifecycle:

1. Resolve the compute device (``cuda`` when available, else ``cpu``).
2. Try to load fine-tuned weights from ``model_weights/<name>.pt``.
3. If those are absent, optionally fall back to a pretrained base model.
4. If nothing loads and ``PPX_ALLOW_MOCK`` is set, run in **mock mode**, which
   returns clearly-labelled, deliberately non-committal placeholder outputs so
   the pipeline runs end-to-end for demos **without ever fabricating confident
   clinical findings**.

The ``running_mode`` property makes the current state explicit to the UI and to
the report/severity agents, which annotate outputs accordingly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from app.logging_config import get_logger
from config import settings

logger = get_logger(__name__)


def resolve_device(preference: Optional[str] = None) -> str:
    """Resolve the torch device string from a preference or settings.

    Returns ``"cuda"`` or ``"cpu"``. Never raises if torch is missing; falls
    back to ``"cpu"`` so non-GPU utilities keep working.
    """
    pref = (preference or settings.device or "auto").lower()
    if pref == "cpu":
        return "cpu"
    try:
        import torch

        if pref in {"cuda", "auto"} and torch.cuda.is_available():
            return "cuda"
    except Exception:  # torch not installed / no CUDA build
        logger.debug("torch unavailable or CUDA not found; using CPU.")
    return "cpu"


class BaseModelWrapper:
    """Common weight-loading and mode-reporting behaviour."""

    #: Human-readable model name (overridden by subclasses).
    name: str = "base"
    #: Weight filename relative to ``settings.weights_dir``.
    weights_filename: str = ""

    def __init__(self, device: Optional[str] = None) -> None:
        self.device = resolve_device(device)
        self._model = None
        self._running_mode = "mock"
        self._loaded = False

    # -- Loading --------------------------------------------------------------
    @property
    def weights_path(self) -> Path:
        return settings.weight_path(self.weights_filename)

    @property
    def weights_present(self) -> bool:
        return bool(self.weights_filename) and self.weights_path.is_file()

    @property
    def running_mode(self) -> str:
        """One of ``"fine_tuned"``, ``"pretrained_base"``, ``"mock"``."""
        return self._running_mode

    @property
    def available(self) -> bool:
        """True only when a *real* model (fine-tuned or pretrained) is loaded."""
        return self._running_mode in {"fine_tuned", "pretrained_base"}

    def load(self) -> "BaseModelWrapper":
        """Load weights lazily; safe to call multiple times."""
        if self._loaded:
            return self
        try:
            if self.weights_present:
                self._load_finetuned()
                self._running_mode = "fine_tuned"
                logger.info("[%s] loaded fine-tuned weights from %s", self.name, self.weights_path)
            else:
                self._load_pretrained_base()
                self._running_mode = "pretrained_base"
                logger.info("[%s] no fine-tuned weights; loaded pretrained base.", self.name)
        except Exception as exc:  # noqa: BLE001 - we want robust degradation
            if settings.allow_mock:
                self._running_mode = "mock"
                logger.warning(
                    "[%s] falling back to MOCK mode (no confident findings will be produced): %s",
                    self.name,
                    exc,
                )
            else:
                raise
        self._loaded = True
        return self

    # -- To be implemented by subclasses -------------------------------------
    def _load_finetuned(self) -> None:
        """Load fine-tuned weights from :pyattr:`weights_path`."""
        raise NotImplementedError

    def _load_pretrained_base(self) -> None:
        """Load a pretrained base model (used before fine-tuning is available)."""
        raise NotImplementedError
