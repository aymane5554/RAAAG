"""Embedding interface shared by local and fake implementations."""

from collections.abc import Sequence
from typing import Protocol


class Embedder(Protocol):
    """Create embeddings for documents and individual queries."""

    model_id: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of document texts."""

    def embed_query(self, text: str) -> list[float]:
        """Embed one query text."""
