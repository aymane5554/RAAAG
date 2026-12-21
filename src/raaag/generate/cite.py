"""Strictly validate model-provided tags against supplied source locations."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from raaag.generate.llm import LLMClient, LLMClientError, LLMResult
from raaag.generate.prompt import SYSTEM_PROMPT, ContextBundle, ContextSource, build_user_prompt


class CitationError(ValueError):
    """Raised when a model response contains invalid or missing citations."""


class GenerationError(RuntimeError):
    """Raised when the LLM cannot return a valid structured answer."""


@dataclass(frozen=True)
class Citation:
    """A source location resolved from one model tag."""

    tag: str
    source_path: str
    section_anchor: str
    source_url: str | None


@dataclass(frozen=True)
class AnswerResult:
    """Validated answer and provider usage information."""

    answer: str
    citations: tuple[Citation, ...]
    insufficient_evidence: bool
    input_tokens: int
    output_tokens: int
    latency_ms: int


def generate_answer(
    question: str,
    context: ContextBundle,
    client: LLMClient,
    *,
    max_tokens: int = 512,
) -> AnswerResult:
    """Generate and validate JSON, retrying malformed output once."""
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")

    user_prompt = build_user_prompt(question, context)
    last_error: Exception | None = None
    response: LLMResult | None = None
    data: dict[str, Any] | None = None
    for _ in range(2):
        try:
            response = client.complete(
                SYSTEM_PROMPT,
                user_prompt,
                max_tokens=max_tokens,
                temperature=0.0,
            )
        except LLMClientError as error:
            raise GenerationError(str(error)) from error
        try:
            data = _parse_response(response.text)
            break
        except ValueError as error:
            last_error = error
    if data is None or response is None:
        raise GenerationError(f"LLM returned malformed JSON after one retry: {last_error}")

    answer = data["answer"]
    insufficient_evidence = data["insufficient_evidence"]
    supplied_sources = {source.tag: source for source in context.sources}
    citations = _resolve_citations(data["citations"], supplied_sources)
    if not insufficient_evidence and not citations:
        raise CitationError("a factual answer must cite at least one supplied source tag")
    if not answer.strip():
        raise GenerationError("LLM answer must not be empty")

    return AnswerResult(
        answer=answer,
        citations=tuple(citations),
        insufficient_evidence=insufficient_evidence,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        latency_ms=response.latency_ms,
    )


def _parse_response(text: str) -> dict[str, Any]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"response is not valid JSON: {error}") from error
    if not isinstance(value, dict) or set(value) != {
        "answer",
        "citations",
        "insufficient_evidence",
    }:
        raise ValueError(
            "response must contain exactly answer, citations, and insufficient_evidence"
        )
    if not isinstance(value["answer"], str):
        raise ValueError("answer must be a string")
    if not isinstance(value["citations"], list):
        raise ValueError("citations must be an array")
    if not isinstance(value["insufficient_evidence"], bool):
        raise ValueError("insufficient_evidence must be a boolean")
    return value


def _resolve_citations(
    values: Sequence[object],
    supplied_sources: dict[str, ContextSource],
) -> list[Citation]:
    citations: list[Citation] = []
    seen_locations: set[tuple[str, str]] = set()
    for value in values:
        if not isinstance(value, dict) or set(value) != {"tag"}:
            raise CitationError("each citation must contain exactly one tag")
        tag = value["tag"]
        if not isinstance(tag, str):
            raise CitationError("citation tag must be a string")
        source = supplied_sources.get(tag)
        if source is None:
            raise CitationError(f"unknown citation tag: {tag}")
        location = (source.source_path, source.section_anchor)
        if location in seen_locations:
            continue
        seen_locations.add(location)
        citations.append(
            Citation(
                tag=tag,
                source_path=source.source_path,
                section_anchor=source.section_anchor,
                source_url=source.source_url,
            )
        )
    return citations
