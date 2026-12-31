"""DatasetAgent: validate local dataset availability and structure.

Contract
--------
run(dataset_names: Optional[list[str]] = None) -> {
    "datasets": [ {name, present, root, messages}, ... ]
}

The agent never downloads credentialed data; it only *checks* that the expected
folders/files exist locally and reports actionable messages otherwise. Download
instructions live in the README and in each ``datasets/prepare_*.py`` script.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.agents.base import BaseAgent
from config import settings

# Expected top-level artefacts for each supported dataset.
_DATASET_SPECS: Dict[str, Dict[str, List[str]]] = {
    "rsna_pneumonia": {
        "files": ["stage_2_train_labels.csv"],
        "dirs": ["stage_2_train_images"],
    },
    "vindr_cxr": {"files": ["annotations/annotations_train.csv"], "dirs": ["train"]},
    "siim_acr_pneumothorax": {"files": ["train-rle.csv"], "dirs": ["dicom-images-train"]},
    "chexpert": {"files": ["train.csv", "valid.csv"], "dirs": []},
    "mimic_cxr": {"files": [], "dirs": ["files"]},
}


class DatasetAgent(BaseAgent):
    """Checks whether datasets are present and correctly structured."""

    name = "dataset_agent"

    def run(self, dataset_names: Optional[List[str]] = None, **_: Any) -> Dict[str, Any]:
        names = dataset_names or list(_DATASET_SPECS.keys())
        results: List[Dict[str, Any]] = []
        for name in names:
            spec = _DATASET_SPECS.get(name)
            root = settings.data_dir / name
            messages: List[str] = []
            if spec is None:
                results.append(
                    {"name": name, "present": False, "root": str(root),
                     "messages": [f"Unknown dataset '{name}'."]}
                )
                continue
            present = root.is_dir()
            if not present:
                messages.append(
                    f"Dataset folder not found: {root}. See README for manual, "
                    "license-compliant download instructions."
                )
            else:
                for rel in spec["files"]:
                    if not (root / rel).is_file():
                        present = False
                        messages.append(f"Missing expected file: {rel}")
                for rel in spec["dirs"]:
                    if not (root / rel).is_dir():
                        present = False
                        messages.append(f"Missing expected folder: {rel}")
                if present:
                    messages.append("All expected artefacts found.")
            results.append(
                {"name": name, "present": present, "root": str(root), "messages": messages}
            )
        return {"datasets": results}
