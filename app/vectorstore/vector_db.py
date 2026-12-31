"""Local-only vector store for image/report embeddings and case metadata.

Prefers FAISS for the index; if FAISS is unavailable it falls back to a pure
NumPy brute-force cosine search so the retrieval demo works everywhere. The
index and metadata persist under ``settings.vectorstore_dir`` so it is entirely
local (no external services).

Stored per entry:
    * embedding vector (image or report)
    * case_id
    * metadata dict (dataset, modality, notes, kind='image'|'report', ...)
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.logging_config import get_logger
from config import settings

logger = get_logger(__name__)

try:
    import faiss

    _HAS_FAISS = True
except Exception:  # pragma: no cover
    _HAS_FAISS = False

SearchResult = Tuple[str, float, Dict[str, str]]


class VectorStore:
    """A small, persistent, local vector index with metadata."""

    def __init__(self, dim: Optional[int] = None, index_name: str = "cases") -> None:
        self.index_name = index_name
        self.dir = settings.vectorstore_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._dim = dim
        self._vectors: Optional[np.ndarray] = None  # (N, dim), L2-normalised
        self._ids: List[str] = []
        self._meta: List[Dict[str, str]] = []
        self._faiss_index = None
        self._load()

    # -- Persistence ----------------------------------------------------------
    @property
    def _vec_path(self) -> Path:
        return self.dir / f"{self.index_name}_vectors.npy"

    @property
    def _meta_path(self) -> Path:
        return self.dir / f"{self.index_name}_meta.json"

    def _load(self) -> None:
        if self._vec_path.is_file() and self._meta_path.is_file():
            self._vectors = np.load(self._vec_path)
            payload = json.loads(self._meta_path.read_text())
            self._ids = payload["ids"]
            self._meta = payload["meta"]
            self._dim = self._vectors.shape[1] if self._vectors.size else self._dim
            if _HAS_FAISS and self._vectors is not None and self._vectors.size:
                self._rebuild_faiss()
            logger.info("loaded vector store with %d entries", len(self._ids))

    def _persist(self) -> None:
        if self._vectors is not None:
            np.save(self._vec_path, self._vectors)
        self._meta_path.write_text(json.dumps({"ids": self._ids, "meta": self._meta}, indent=2))

    def _rebuild_faiss(self) -> None:
        if not _HAS_FAISS or self._vectors is None or not self._vectors.size:
            return
        index = faiss.IndexFlatIP(self._vectors.shape[1])  # inner product on unit vectors = cosine
        index.add(self._vectors.astype(np.float32))
        self._faiss_index = index

    # -- Core ops -------------------------------------------------------------
    @staticmethod
    def _normalise(vec: np.ndarray) -> np.ndarray:
        vec = vec.astype(np.float32)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def add(self, case_id: str, vector: np.ndarray, metadata: Optional[Dict[str, str]] = None) -> None:
        """Add a single embedding with metadata and persist."""
        vector = self._normalise(np.asarray(vector))
        with self._lock:
            if self._dim is None:
                self._dim = int(vector.shape[0])
            if vector.shape[0] != self._dim:
                raise ValueError(f"Embedding dim {vector.shape[0]} != index dim {self._dim}.")
            if self._vectors is None or not self._vectors.size:
                self._vectors = vector.reshape(1, -1)
            else:
                self._vectors = np.vstack([self._vectors, vector.reshape(1, -1)])
            self._ids.append(case_id)
            self._meta.append(metadata or {})
            self._rebuild_faiss()
            self._persist()

    def add_batch(self, items: List[Tuple[str, np.ndarray, Dict[str, str]]]) -> None:
        """Add many entries efficiently."""
        for case_id, vector, meta in items:
            self.add(case_id, vector, meta)

    def search(self, query: np.ndarray, k: int = 5) -> List[SearchResult]:
        """Return the ``k`` most similar entries as ``(id, score, metadata)``."""
        if self._vectors is None or not self._vectors.size:
            return []
        q = self._normalise(np.asarray(query)).reshape(1, -1)
        k = min(k, len(self._ids))
        if _HAS_FAISS and self._faiss_index is not None:
            scores, idx = self._faiss_index.search(q.astype(np.float32), k)
            pairs = list(zip(idx[0].tolist(), scores[0].tolist()))
        else:
            sims = (self._vectors @ q[0]).tolist()
            order = np.argsort(sims)[::-1][:k]
            pairs = [(int(i), float(sims[i])) for i in order]
        return [(self._ids[i], float(score), self._meta[i]) for i, score in pairs if i >= 0]

    def __len__(self) -> int:
        return len(self._ids)
