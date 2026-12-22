"""Shared document and chunking interfaces."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class DocumentSection:
    """A heading-scoped document section."""

    source_path: str
    section_anchor: str
    heading_path: Sequence[str]
    content: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class ChunkSpec:
    """A text chunk and the source section needed to cite it."""

    content: str
    source_path: str
    section_anchor: str
    heading_path: Sequence[str]
    chunk_index: int
    metadata: dict[str, Any]


@dataclass(frozen=True)
class TokenSpan:
    """A tokenizer token and its half-open character offsets in the input."""

    start: int
    end: int


class OffsetTokenizer(Protocol):
    """Tokenizer interface exposing token offsets in the original text."""

    def encode_with_offsets(self, text: str) -> Sequence[TokenSpan]:
        """Return tokens with character offsets into `text`."""


class Chunker(Protocol):
    """Strategy interface for converting sections into retrieval chunks."""

    name: str
    tokenizer: OffsetTokenizer

    def chunk(self, sections: Sequence[DocumentSection]) -> list[ChunkSpec]:
        """Split sections independently, preserving their source locations."""
