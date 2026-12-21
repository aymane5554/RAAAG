"""Shared retrieval result and interface definitions."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Hit:
    """One ranked chunk with its canonical source section."""

    chunk_id: int
    doc_id: int
    source_path: str
    section_anchor: str
    score: float
    source: str


class Retriever(Protocol):
    """Retrieve ranked chunks for one query."""

    def retrieve(self, query: str, k: int) -> list[Hit]:
        """Return at most `k` ranked hits."""


class Reranker(Protocol):
    """Reorder retrieved hits for a query."""

    def rerank(self, query: str, hits: Sequence[Hit], top_n: int) -> list[Hit]:
        """Return at most `top_n` hits in reranked order."""


class RetrievalError(RuntimeError):
    """Raised when retrieval cannot produce a valid result."""
