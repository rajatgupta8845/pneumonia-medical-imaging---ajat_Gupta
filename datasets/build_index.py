"""Populate the local vector store with case embeddings for retrieval.

Walks a folder of images (and optionally paired reports), computes embeddings
with the biomedical embedding model (or the offline hashing fallback), and adds
them to the persistent :class:`~app.vectorstore.VectorStore`. This is what makes
the "similar cases" panel in the report tab non-empty.

Usage:
    python -m datasets.build_index --images-dir /path/to/pngs --limit 500
"""

from __future__ import annotations

import argparse
from pathlib import Path

from app.agents import EmbeddingAgent
from app.logging_config import get_logger
from app.utils import image_io
from app.vectorstore import VectorStore
from config import settings

logger = get_logger(__name__)


def build(images_dir: Path, limit: int = 0) -> None:
    settings.ensure_dirs()
    agent = EmbeddingAgent()
    store = VectorStore()

    count = 0
    for path in sorted(images_dir.rglob("*")):
        if not image_io.is_supported(path):
            continue
        try:
            gray = image_io.load_image(path)
            rgb, _ = image_io.preprocess(gray, settings.image_size)
            out = agent(image_rgb=rgb)
            emb = out["image_embedding"]
            store.add(
                case_id=path.stem,
                vector=emb,
                metadata={"path": str(path), "kind": "image",
                          "embedding_model_available": str(out["model_available"])},
            )
            count += 1
            if limit and count >= limit:
                break
        except Exception as exc:  # noqa: BLE001
            logger.warning("skipping %s: %s", path, exc)

    logger.info("indexed %d images. Vector store now holds %d entries.", count, len(store))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the retrieval vector index.")
    parser.add_argument("--images-dir", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    build(args.images_dir, limit=args.limit)


if __name__ == "__main__":
    main()
