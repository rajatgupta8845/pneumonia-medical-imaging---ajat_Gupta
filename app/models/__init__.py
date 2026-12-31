"""Modular model wrappers. Each loads fine-tuned weights when present and
degrades gracefully to a clearly-labelled placeholder mode otherwise."""
from .base import BaseModelWrapper, resolve_device
from .embedding_model import BiomedicalEmbeddingModel
from .multilabel_classifier import MultiLabelClassifier
from .pneumonia_detector import PneumoniaDetector
from .pneumothorax_segmenter import PneumothoraxSegmenter
from .report_generator import ReportGenerator
from .text_model import BiomedicalTextModel

__all__ = [
    "BaseModelWrapper",
    "resolve_device",
    "PneumoniaDetector",
    "PneumothoraxSegmenter",
    "MultiLabelClassifier",
    "BiomedicalEmbeddingModel",
    "BiomedicalTextModel",
    "ReportGenerator",
]
