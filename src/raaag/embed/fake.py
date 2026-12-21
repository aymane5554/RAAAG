"""Deterministic hash-based embeddings for tests and local smoke runs."""

import hashlib
from collections.abc import Sequence


class FakeEmbedder:
    """Produce stable vectors without model downloads or network access."""

    def __init__(
        self,
        dim: int = 32,
        *,
        fail_on_call: int | None = None,
        model_id: str | None = None,
    ) -> None:
        if dim < 1:
            raise ValueError("embedding dimension must be positive")
        self.model_id = model_id or f"fake-hash-{dim}"
        self.dim = dim
        self.fail_on_call = fail_on_call
        self.calls = 0

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch, optionally failing on a selected call for tests."""
        self.calls += 1
        if self.fail_on_call == self.calls:
            raise RuntimeError(f"fake embedder failure on call {self.calls}")
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed one query without changing the document-batch counter."""
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.shake_256(text.encode("utf-8")).digest(self.dim)
        return [byte / 127.5 - 1.0 for byte in digest]
