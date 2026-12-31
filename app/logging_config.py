"""Project-wide logging configuration.

Call :func:`configure_logging` once at process start (the FastAPI app and the
Streamlit frontend both do this). Everywhere else, use
``logger = get_logger(__name__)``.
"""

from __future__ import annotations

import logging
import sys
from functools import lru_cache

from config import settings

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


@lru_cache(maxsize=1)
def configure_logging() -> None:
    """Configure the root logger exactly once."""
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    root = logging.getLogger()
    root.setLevel(level)
    # Avoid duplicate handlers when reloaded (e.g. uvicorn --reload).
    if not any(isinstance(h, logging.StreamHandler) for h in root.handlers):
        root.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    """Return a configured module logger."""
    configure_logging()
    return logging.getLogger(name)
