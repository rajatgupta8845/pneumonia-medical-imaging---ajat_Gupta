"""Multi-label chest X-ray classifier wrapper.

Supports a DenseNet121 / ConvNeXt / Swin / ViT backbone (selectable via config)
fine-tuned for the 10 project labels. Fine-tuned weights load from
``model_weights/multilabel_classifier.pt``.

In mock mode, ``predict`` returns a uniform low probability for every label
(no confident findings), with ``model_available=False`` propagated upward.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from app.logging_config import get_logger
from app.models.base import BaseModelWrapper
from config import DISEASE_LABELS, settings

logger = get_logger(__name__)


def build_backbone(name: str, num_labels: int):
    """Create a torchvision/timm backbone with a ``num_labels`` output head."""
    import torch.nn as nn
    import torchvision.models as tvm

    name = name.lower()
    if name == "densenet121":
        model = tvm.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, num_labels)
    elif name == "convnext_tiny":
        model = tvm.convnext_tiny(weights=None)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_labels)
    elif name == "swin_tiny":
        model = tvm.swin_t(weights=None)
        model.head = nn.Linear(model.head.in_features, num_labels)
    elif name == "vit_base":
        model = tvm.vit_b_16(weights=None)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_labels)
    else:
        raise ValueError(f"Unknown backbone: {name!r}")
    return model


class MultiLabelClassifier(BaseModelWrapper):
    """Predicts probabilities for the 10 project disease labels."""

    name = "multilabel_classifier"
    weights_filename = settings.multilabel_classifier_weights

    def __init__(self, device=None, backbone: str = "densenet121") -> None:
        super().__init__(device=device)
        self.backbone_name = backbone
        self.labels = list(DISEASE_LABELS)

    def _load_finetuned(self) -> None:
        import torch

        model = build_backbone(self.backbone_name, len(self.labels))
        state = torch.load(str(self.weights_path), map_location=self.device)
        state = state.get("model_state_dict", state) if isinstance(state, dict) else state
        model.load_state_dict(state)
        model.to(self.device).eval()
        self._model = model

    def _load_pretrained_base(self) -> None:
        raise RuntimeError(
            "No fine-tuned classifier weights found. Fine-tune first "
            "(training/fine_tune_multilabel_classifier.py)."
        )

    def predict(self, image_rgb: np.ndarray) -> Dict[str, float]:
        """Return a mapping ``label -> probability`` in ``[0, 1]``."""
        self.load()
        if not self.available:
            logger.debug("[%s] mock mode -> uniform low probabilities.", self.name)
            # Non-committal placeholder: everything low, nothing asserted.
            return {label: 0.0 for label in self.labels}

        import torch

        # Standard ImageNet normalisation for the pretrained backbone.
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = image_rgb.astype(np.float32) / 255.0
        arr = (arr - mean) / std
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self._model(tensor)
            probs = torch.sigmoid(logits)[0].cpu().numpy()
        return {label: float(p) for label, p in zip(self.labels, probs)}
