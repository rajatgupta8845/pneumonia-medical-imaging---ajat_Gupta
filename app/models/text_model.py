"""Biomedical text model wrapper (PubMedBERT / BioBERT / CXR-BERT).

Used for two purposes:

* Text embeddings of report snippets (for the vector store).
* Optional multi-label classification of free-text clinical notes when a
  fine-tuned head (``model_weights/text_classifier.pt``) is available.

Falls back to a deterministic hashing embedding when transformers are not
installed, clearly flagged via ``model_available``.
"""

from __future__ import annotations

import hashlib
from typing import Dict, Optional

import numpy as np

from app.logging_config import get_logger
from app.models.base import BaseModelWrapper
from config import DISEASE_LABELS, settings

logger = get_logger(__name__)

_FALLBACK_DIM = 768


def _deterministic_text_embedding(text: str, dim: int = _FALLBACK_DIM) -> np.ndarray:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    vec = rng.standard_normal(dim).astype(np.float32)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


class BiomedicalTextModel(BaseModelWrapper):
    """Encodes clinical text and optionally classifies it."""

    name = "biomedical_text_model"
    weights_filename = settings.text_classifier_weights

    def __init__(self, device=None) -> None:
        super().__init__(device=device)
        self._tokenizer = None
        self.labels = list(DISEASE_LABELS)

    def _load_finetuned(self) -> None:
        # A fine-tuned classification head over the base encoder.
        self._load_encoder(num_labels=len(self.labels))
        import torch

        state = torch.load(str(self.weights_path), map_location=self.device)
        state = state.get("model_state_dict", state) if isinstance(state, dict) else state
        self._model.load_state_dict(state, strict=False)

    def _load_pretrained_base(self) -> None:
        self._load_encoder(num_labels=None)

    def _load_encoder(self, num_labels: Optional[int]) -> None:
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(settings.text_model_id)
        if num_labels is not None:
            self._model = AutoModelForSequenceClassification.from_pretrained(
                settings.text_model_id,
                num_labels=num_labels,
                problem_type="multi_label_classification",
            )
        else:
            self._model = AutoModel.from_pretrained(settings.text_model_id)
        self._model.to(self.device).eval()

    def embed_text(self, text: str) -> np.ndarray:
        """Return a unit-norm text embedding (mean-pooled hidden states)."""
        self.load()
        if not self.available or self._tokenizer is None:
            return _deterministic_text_embedding(text)

        import torch

        inputs = self._tokenizer(
            text, return_tensors="pt", truncation=True, max_length=320
        ).to(self.device)
        with torch.no_grad():
            outputs = self._model(**inputs, output_hidden_states=True)
        hidden = outputs.hidden_states[-1] if hasattr(outputs, "hidden_states") else outputs.last_hidden_state
        emb = hidden.mean(dim=1)[0].cpu().numpy().astype(np.float32)
        norm = np.linalg.norm(emb)
        return emb / norm if norm > 0 else emb

    def classify_text(self, text: str) -> Dict[str, float]:
        """Return ``label -> probability`` if a fine-tuned head is present."""
        self.load()
        if self.running_mode != "fine_tuned":
            # Do not fabricate label probabilities from an unfit head.
            return {}
        import torch

        inputs = self._tokenizer(
            text, return_tensors="pt", truncation=True, max_length=320
        ).to(self.device)
        with torch.no_grad():
            logits = self._model(**inputs).logits
            probs = torch.sigmoid(logits)[0].cpu().numpy()
        return {label: float(p) for label, p in zip(self.labels, probs)}
