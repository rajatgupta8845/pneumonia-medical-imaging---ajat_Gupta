"""EmbeddingAgent: produce image and text embeddings for retrieval.

Contract
--------
run(image_rgb=None, text=None) -> {
    "image_embedding": np.ndarray | None,
    "text_embedding": np.ndarray | None,
    "image_dim": int | None,
    "text_dim": int | None,
    "model_available": bool,
}
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from app.agents.base import BaseAgent
from app.models import BiomedicalEmbeddingModel, BiomedicalTextModel


class EmbeddingAgent(BaseAgent):
    """Generates biomedical embeddings for images and report text."""

    name = "embedding_agent"

    def __init__(
        self,
        image_model: BiomedicalEmbeddingModel | None = None,
        text_model: BiomedicalTextModel | None = None,
    ) -> None:
        super().__init__()
        self.image_model = image_model or BiomedicalEmbeddingModel()
        self.text_model = text_model or BiomedicalTextModel()

    def run(
        self,
        image_rgb: Optional[np.ndarray] = None,
        text: Optional[str] = None,
        **_: Any,
    ) -> Dict[str, Any]:
        image_emb = self.image_model.embed_image(image_rgb) if image_rgb is not None else None
        text_emb = self.text_model.embed_text(text) if text else None
        return {
            "image_embedding": image_emb,
            "text_embedding": text_emb,
            "image_dim": int(image_emb.shape[0]) if image_emb is not None else None,
            "text_dim": int(text_emb.shape[0]) if text_emb is not None else None,
            "model_available": self.image_model.available,
        }
