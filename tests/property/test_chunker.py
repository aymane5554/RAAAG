import re

from hypothesis import given
from hypothesis import strategies as st

from raaag.ingest.chunkers.base import DocumentSection, TokenSpan
from raaag.ingest.chunkers.fixed_size import FixedSizeChunker


class WhitespaceTokenizer:
    """Offline tokenizer for chunking properties."""

    def encode_with_offsets(self, text: str) -> list[TokenSpan]:
        return [TokenSpan(match.start(), match.end()) for match in re.finditer(r"\S+", text)]


@given(
    text=st.text(alphabet="ab \n\t", min_size=1, max_size=100),
    size=st.integers(min_value=1, max_value=12),
    overlap=st.integers(min_value=0, max_value=11),
)
def test_fixed_chunking_covers_characters_and_respects_token_overlap(
    text: str, size: int, overlap: int
) -> None:
    if overlap >= size:
        return
    section = DocumentSection(
        source_path="fastapi/property.md",
        section_anchor="#property",
        heading_path=("Property",),
        content=text,
        metadata={"source_url": "https://example.test/property"},
    )
    chunker = FixedSizeChunker(WhitespaceTokenizer(), size=size, overlap=overlap)

    chunks = chunker.chunk([section])

    assert all(chunk.content for chunk in chunks)
    assert all(chunk.source_path == section.source_path for chunk in chunks)
    assert all(chunk.section_anchor == section.section_anchor for chunk in chunks)
    if text:
        ranges = [(chunk.metadata["char_start"], chunk.metadata["char_end"]) for chunk in chunks]
        assert ranges[0][0] == 0
        assert ranges[-1][1] == len(text)
        assert all(left[1] >= right[0] for left, right in zip(ranges, ranges[1:], strict=False))

    token_spans = WhitespaceTokenizer().encode_with_offsets(text)
    token_groups = [
        {index for index, span in enumerate(token_spans) if start <= span.start and span.end <= end}
        for start, end in (
            (chunk.metadata["char_start"], chunk.metadata["char_end"]) for chunk in chunks
        )
    ]
    assert all(len(group) <= size for group in token_groups)
    for left, right in zip(token_groups, token_groups[1:], strict=False):
        assert len(left & right) == overlap


def test_fixed_chunker_does_not_merge_sections() -> None:
    chunker = FixedSizeChunker(WhitespaceTokenizer(), size=2, overlap=0)
    sections = [
        DocumentSection("fastapi/a.md", "#a", ("A",), "one two three", {}),
        DocumentSection("fastapi/b.md", "#b", ("B",), "four five", {}),
    ]

    chunks = chunker.chunk(sections)

    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 0]
    assert [chunk.source_path for chunk in chunks] == [
        "fastapi/a.md",
        "fastapi/a.md",
        "fastapi/b.md",
    ]


def test_empty_sections_do_not_produce_empty_chunks() -> None:
    section = DocumentSection("fastapi/empty.md", "#empty", ("Empty",), "", {})

    assert FixedSizeChunker(WhitespaceTokenizer(), size=4, overlap=1).chunk([section]) == []
