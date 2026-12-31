"""Tests for the API health endpoint and the vector store.

The FastAPI test uses Starlette's TestClient and is skipped if FastAPI is not
installed. The vector-store test always runs (NumPy-only fallback path).
"""

from __future__ import annotations

import numpy as np
import pytest


def test_vector_store_add_and_search(tmp_path, monkeypatch):
    # Point the vector store at a temp dir via the settings env var.
    monkeypatch.setenv("PPX_VECTORSTORE_DIR", str(tmp_path / "vs"))

    import importlib

    # Use import_module to avoid the config.settings package-attribute shadow.
    settings_module = importlib.import_module("config.settings")
    settings_module.get_settings.cache_clear()
    fresh = settings_module.get_settings()

    import app.vectorstore.vector_db as vdb

    monkeypatch.setattr(vdb, "settings", fresh)
    store = vdb.VectorStore(index_name="test_cases")

    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    store.add("case_a", a, {"kind": "image"})
    store.add("case_b", b, {"kind": "image"})
    assert len(store) == 2

    results = store.search(np.array([0.9, 0.1, 0.0], dtype=np.float32), k=2)
    assert results[0][0] == "case_a"  # closest to 'a'
    assert results[0][1] > results[1][1]


def test_health_endpoint():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from app.main import app

    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "version" in body
    assert body["device"] in {"cuda", "cpu"}


def test_inference_returns_json():
    """The analysis holds a mask array internally; the response must not."""
    pytest.importorskip("fastapi")
    import io

    from fastapi.testclient import TestClient
    from PIL import Image

    from app.main import app

    buffer = io.BytesIO()
    Image.fromarray(np.full((64, 64), 120, dtype=np.uint8)).save(buffer, format="PNG")
    resp = TestClient(app).post(
        "/inference", files={"file": ("scan.png", buffer.getvalue(), "image/png")}
    )
    assert resp.status_code == 200
    assert "severity" in resp.json()
