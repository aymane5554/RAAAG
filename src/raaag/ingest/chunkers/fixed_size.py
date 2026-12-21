"""Token-count chunking with character-level source coverage."""

from collections.abc import Sequence
from typing import Any

from raaag.ingest.chunkers.base import (
    ChunkSpec,
    DocumentSection,
    OffsetTokenizer,
    TokenSpan,
)


class FixedSizeChunker:
    """Split each document section into token-sized chunks with overlap."""

    name = "fixed_size"

    def __init__(self, tokenizer: OffsetTokenizer, *, size: int, overlap: int) -> None:
        if size < 1:
            raise ValueError("chunk size must be positive")
        if overlap < 0 or overlap >= size:
            raise ValueError("chunk overlap must be non-negative and smaller than size")
        self.tokenizer = tokenizer
        self.size = size
        self.overlap = overlap

    def chunk(self, sections: Sequence[DocumentSection]) -> list[ChunkSpec]:
        """Chunk sections independently; empty sections yield no chunks."""
        chunks: list[ChunkSpec] = []
        for section in sections:
            chunks.extend(self._chunk_section(section))
        return chunks

    def _chunk_section(self, section: DocumentSection) -> list[ChunkSpec]:
        text = section.content
        if not text:
            return []

        spans = list(self.tokenizer.encode_with_offsets(text))
        self._validate_spans(spans, text)
        if not spans:
            return [self._make_chunk(section, text, 0, 0, len(text))]

        result: list[ChunkSpec] = []
        token_start = 0
        while token_start < len(spans):
            token_end = min(token_start + self.size, len(spans))
            char_start = 0 if token_start == 0 else spans[token_start].start
            char_end = len(text) if token_end == len(spans) else spans[token_end].start
            result.append(
                self._make_chunk(
                    section, text[char_start:char_end], len(result), char_start, char_end
                )
            )
            if token_end == len(spans):
                break
            token_start = token_end - self.overlap
        return result

    @staticmethod
    def _validate_spans(spans: Sequence[TokenSpan], text: str) -> None:
        previous_end = 0
        for span in spans:
            if (
                span.start < previous_end
                or span.start < 0
                or span.end <= span.start
                or span.end > len(text)
            ):
                raise ValueError("tokenizer returned invalid or unordered character offsets")
            previous_end = span.end

    @staticmethod
    def _make_chunk(
        section: DocumentSection,
        content: str,
        chunk_index: int,
        char_start: int,
        char_end: int,
    ) -> ChunkSpec:
        metadata: dict[str, Any] = {
            **section.metadata,
            "char_start": char_start,
            "char_end": char_end,
        }
        return ChunkSpec(
            content=content,
            source_path=section.source_path,
            section_anchor=section.section_anchor,
            heading_path=section.heading_path,
            chunk_index=chunk_index,
            metadata=metadata,
        )
