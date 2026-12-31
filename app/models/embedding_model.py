"""Biomedical vision-language embedding wrapper.

Prefers BiomedCLIP (open_clip) or BioViL-T if available; otherwise falls back
to a deterministic hashing-based embedding so the vector-store and retrieval
demo still function offline. The fallback is clearly flagged via
``model_available`` and is **only** used for structural demonstration, never
presented as a clinical signal.
"""

from __future__ import annotations

import hashlib
from typing import Optional

import numpy as np

from app.logging_config import get_logger
from app.models.base import BaseModelWrapper
from config import settings

logger = get_logger(__name__)

_FALLBACK_DIM = 512


def _deterministic_embedding(seed_bytes: bytes, dim: int = _FALLBACK_DIM) -> np.ndarray:
    """Return a stable unit-norm vector derived from ``seed_bytes``.

    This is a *structural* fallback (so retrieval demos work offline); it carries
    no biomedical meaning and must never be interpreted clinically.
    """
    digest = hashlib.sha256(seed_bytes).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    vec = rng.standard_normal(dim).astype(np.float32)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


class BiomedicalEmbeddingModel(BaseModelWrapper):
    """Produces image (and optionally text) embeddings for retrieval."""

    name = "biomedical_embedding"
    weights_filename = ""  # uses a Hugging Face / open_clip model id

    def __init__(self, device=None) -> None:
        super().__init__(device=device)
        self._preprocess = None
        self._tokenizer = None

    def _load_finetuned(self) -> None:  # no local .pt; treat as pretrained path
        self._load_pretrained_base()

    def _load_pretrained_base(self) -> None:
        import open_clip
        import torch  # noqa: F401 - ensures torch present

        model, _, preprocess = open_clip.create_model_and_transforms(
            f"hf-hub:{settings.embedding_model_id}"
        )
        tokenizer = open_clip.get_tokenizer(f"hf-hub:{settings.embedding_model_id}")
        model.to(self.device).eval()
        self._model = model
        self._preprocess = preprocess
        self._tokenizer = tokenizer

    @property
    def embedding_dim(self) -> int:
        return _FALLBACK_DIM if not self.available else getattr(self._model, "embed_dim", _FALLBACK_DIM)

    def embed_image(self, image_rgb: np.ndarray) -> np.ndarray:
        """Return a unit-norm image embedding."""
        self.load()
        if not self.available:
            return _deterministic_embedding(image_rgb.tobytes())

        import torch
        from PIL import Image

        pil = Image.fromarray(image_rgb.astype(np.uint8))
        tensor = self._preprocess(pil).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feats = self._model.encode_image(tensor)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats[0].cpu().numpy().astype(np.float32)

    def embed_text(self, text: str) -> np.ndarray:
        """Return a unit-norm text embedding."""
        self.load()
        if not self.available or self._tokenizer is None:
            return _deterministic_embedding(text.encode("utf-8"))

        import torch

        tokens = self._tokenizer([text]).to(self.device)
        with torch.no_grad():
            feats = self._model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats[0].cpu().numpy().astype(np.float32)
