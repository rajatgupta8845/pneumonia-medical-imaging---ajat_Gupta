"""RAGAgent: retrieve similar prior cases from the local vector store.

Contract
--------
run(image_embedding=None, text_embedding=None, k=5) -> {
    "similar_cases": [ {case_id, score, metadata}, ... ]
}

Retrieval is used only to surface *comparable prior examples* to the reviewing
clinician. Retrieved cases are evidence context, never a diagnosis.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from app.agents.base import BaseAgent
from app.vectorstore import VectorStore


class RAGAgent(BaseAgent):
    """Queries the vector store for similar cases."""

    name = "rag_agent"

    def __init__(self, store: VectorStore | None = None) -> None:
        super().__init__()
        self.store = store or VectorStore()

    def run(
        self,
        image_embedding: Optional[np.ndarray] = None,
        text_embedding: Optional[np.ndarray] = None,
        k: int = 5,
        **_: Any,
    ) -> Dict[str, Any]:
        query = image_embedding if image_embedding is not None else text_embedding
        if query is None:
            return {"similar_cases": []}
        results = self.store.search(query, k=k)
        similar = [
            {"case_id": cid, "score": float(score), "metadata": meta}
            for cid, score, meta in results
        ]
        self.logger.info("retrieved %d similar case(s)", len(similar))
        return {"similar_cases": similar}
