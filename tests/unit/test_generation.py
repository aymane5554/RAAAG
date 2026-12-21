import json
import re

import pytest

from raaag.generate.cite import CitationError, GenerationError, generate_answer
from raaag.generate.llm import FakeLLMClient
from raaag.generate.prompt import ContextChunk, build_context
from raaag.ingest.chunkers.base import TokenSpan
from raaag.retrieve.base import Hit


class WhitespaceTokenizer:
    """Offline tokenizer for prompt-budget tests."""

    def encode_with_offsets(self, text: str) -> list[TokenSpan]:
        return [TokenSpan(match.start(), match.end()) for match in re.finditer(r"\S+", text)]


def _chunk(
    content: str,
    *,
    start: int,
    end: int,
    chunk_id: int,
) -> ContextChunk:
    return ContextChunk(
        hit=Hit(
            chunk_id=chunk_id,
            doc_id=1,
            source_path="fastapi/guide.md",
            section_anchor="#guide",
            score=1.0 - chunk_id / 10,
            source="dense",
        ),
        content=content,
        heading_path=("Guide",),
        source_url="https://example.test/guide#guide",
        metadata={"char_start": start, "char_end": end},
    )


def _response(
    answer: str = "The documented answer.",
    citations: list[dict[str, str]] | None = None,
    insufficient_evidence: bool = False,
) -> str:
    return json.dumps(
        {
            "answer": answer,
            "citations": [{"tag": "S1"}] if citations is None else citations,
            "insufficient_evidence": insufficient_evidence,
        }
    )


def test_context_builder_deduplicates_overlapping_text_and_enforces_budget() -> None:
    text = "alpha beta gamma delta"
    chunks = [
        _chunk(text[:10], start=0, end=10, chunk_id=1),
        _chunk(text[6:16], start=6, end=16, chunk_id=2),
        _chunk(text[16:], start=16, end=len(text), chunk_id=3),
    ]
    tokenizer = WhitespaceTokenizer()

    context = build_context(chunks, tokenizer=tokenizer, token_budget=45)

    assert context.sources
    assert context.token_count == len(tokenizer.encode_with_offsets(context.text))
    assert context.token_count <= 45
    assert "alpha beta" in context.text
    assert "beta gamma" not in context.text
    assert context.sources[0].tag == "S1"


def test_generate_answer_resolves_only_supplied_citations() -> None:
    context = build_context(
        [_chunk("supported fact", start=0, end=14, chunk_id=1)],
        tokenizer=WhitespaceTokenizer(),
        token_budget=100,
    )
    client = FakeLLMClient([_response()])

    result = generate_answer("What is documented?", context, client)

    assert result.answer == "The documented answer."
    assert len(result.citations) == 1
    assert result.citations[0].source_path == "fastapi/guide.md"
    assert result.citations[0].section_anchor == "#guide"


def test_generate_answer_rejects_unknown_tags_and_missing_factual_citations() -> None:
    context = build_context(
        [_chunk("supported fact", start=0, end=14, chunk_id=1)],
        tokenizer=WhitespaceTokenizer(),
        token_budget=100,
    )
    unknown = FakeLLMClient([_response(citations=[{"tag": "S2"}])])
    uncited = FakeLLMClient([_response(citations=[])])

    with pytest.raises(CitationError, match="unknown citation tag"):
        generate_answer("Question?", context, unknown)
    with pytest.raises(CitationError, match="must cite"):
        generate_answer("Question?", context, uncited)


def test_insufficient_evidence_can_be_returned_without_citations() -> None:
    context = build_context([], tokenizer=WhitespaceTokenizer(), token_budget=30)
    client = FakeLLMClient(
        [_response("The supplied sources do not answer this.", [], insufficient_evidence=True)]
    )

    result = generate_answer("Question?", context, client)

    assert result.insufficient_evidence
    assert not result.citations


def test_malformed_response_retries_once_then_fails_clearly() -> None:
    context = build_context(
        [_chunk("supported fact", start=0, end=14, chunk_id=1)],
        tokenizer=WhitespaceTokenizer(),
        token_budget=100,
    )
    retry_client = FakeLLMClient(["not json", _response()])
    failing_client = FakeLLMClient(["not json", "{"])

    assert generate_answer("Question?", context, retry_client).answer == "The documented answer."
    with pytest.raises(GenerationError, match="after one retry"):
        generate_answer("Question?", context, failing_client)
