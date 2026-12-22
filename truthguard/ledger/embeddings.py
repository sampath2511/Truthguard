"""Lazy-loaded sentence-transformer embeddings for TruthGuard claims."""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384

_model: Any | None = None


def _get_model() -> Any:
    """Lazy-load and cache the SentenceTransformer model."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        model_name = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        logger.info("Loading embedding model: %s", model_name)
        try:
            _model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            _model = SentenceTransformer(model_name)
    return _model


def embed(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """Compute L2-normalized 384-dim embeddings for a list of texts in batches."""
    if not texts:
        return []
    model = _get_model()
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return [vec.tolist() if hasattr(vec, "tolist") else list(vec) for vec in vectors]
