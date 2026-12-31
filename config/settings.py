"""Central configuration for the pneumonia_pneumothorax_ai project.

All paths and tunables are read from environment variables so that nothing is
hard-coded to a particular machine. Defaults are chosen to be safe for a local
single-GPU workstation. Import ``settings`` from this module everywhere else.

Environment variables (see ``.env.example``):
    PPX_DATA_DIR            Root folder that contains the raw datasets.
    PPX_WEIGHTS_DIR         Folder that contains fine-tuned model weights.
    PPX_OUTPUT_DIR          Folder where inference JSON / reports are written.
    PPX_VECTORSTORE_DIR     Folder for the local FAISS / Chroma index.
    PPX_DEVICE              "cuda", "cpu", or "auto".
    PPX_LOG_LEVEL           Standard logging level name, e.g. "INFO".
    PPX_API_HOST / PPX_API_PORT
    PPX_ALLOW_MOCK          If "1", wrappers return clearly-labelled mock
                            outputs when no real weights are present. This lets
                            the whole app run end-to-end for demos without ever
                            fabricating confident clinical findings.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import List


def _env_path(name: str, default: str) -> Path:
    """Return an environment path, expanding ``~`` and resolving to absolute."""
    raw = os.environ.get(name, default)
    return Path(raw).expanduser().resolve()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# The 10 labels used by the multi-label classifier. Order is significant and is
# reused by the classifier wrapper, severity agent, and report agent.
DISEASE_LABELS: List[str] = [
    "pneumonia",
    "pneumothorax",
    "consolidation",
    "edema",
    "effusion",
    "atelectasis",
    "cardiomegaly",
    "mass",
    "nodule",
    "no_finding",
]


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings resolved from the environment."""

    # Filesystem layout -------------------------------------------------------
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1])
    data_dir: Path = field(default_factory=lambda: _env_path("PPX_DATA_DIR", "./data"))
    weights_dir: Path = field(default_factory=lambda: _env_path("PPX_WEIGHTS_DIR", "./model_weights"))
    output_dir: Path = field(default_factory=lambda: _env_path("PPX_OUTPUT_DIR", "./outputs"))
    vectorstore_dir: Path = field(default_factory=lambda: _env_path("PPX_VECTORSTORE_DIR", "./vectorstore_index"))

    # Runtime -----------------------------------------------------------------
    device: str = field(default_factory=lambda: os.environ.get("PPX_DEVICE", "auto"))
    log_level: str = field(default_factory=lambda: os.environ.get("PPX_LOG_LEVEL", "INFO"))
    allow_mock: bool = field(default_factory=lambda: _env_bool("PPX_ALLOW_MOCK", True))

    # API ---------------------------------------------------------------------
    api_host: str = field(default_factory=lambda: os.environ.get("PPX_API_HOST", "0.0.0.0"))
    api_port: int = field(default_factory=lambda: int(os.environ.get("PPX_API_PORT", "8000")))
    backend_url: str = field(default_factory=lambda: os.environ.get("PPX_BACKEND_URL", "http://localhost:8000"))

    # Model weight filenames (kept relative to ``weights_dir``) ---------------
    pneumonia_detector_weights: str = "pneumonia_detector.pt"
    pneumothorax_segmenter_weights: str = "pneumothorax_segmenter.pt"
    multilabel_classifier_weights: str = "multilabel_classifier.pt"
    text_classifier_weights: str = "text_classifier.pt"

    # Hugging Face model ids used when local weights are absent ----------------
    embedding_model_id: str = field(
        default_factory=lambda: os.environ.get("PPX_EMBEDDING_MODEL", "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    )
    text_model_id: str = field(
        default_factory=lambda: os.environ.get("PPX_TEXT_MODEL", "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract")
    )
    report_model_id: str = field(default_factory=lambda: os.environ.get("PPX_REPORT_MODEL", "microsoft/biogpt"))

    # Image preprocessing -----------------------------------------------------
    image_size: int = field(default_factory=lambda: int(os.environ.get("PPX_IMAGE_SIZE", "512")))
    labels: List[str] = field(default_factory=lambda: list(DISEASE_LABELS))

    def weight_path(self, filename: str) -> Path:
        """Return the absolute path to a weight file inside ``weights_dir``."""
        return self.weights_dir / filename

    def ensure_dirs(self) -> None:
        """Create writable directories if they do not already exist."""
        for path in (self.weights_dir, self.output_dir, self.vectorstore_dir):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached :class:`Settings` instance."""
    return Settings()


settings = get_settings()
