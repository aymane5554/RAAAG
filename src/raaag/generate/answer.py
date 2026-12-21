"""Question-answer generation orchestration."""

from collections.abc import Sequence

from raaag.generate.cite import AnswerResult, generate_answer
from raaag.generate.llm import LLMClient
from raaag.generate.prompt import ContextBundle, ContextChunk, build_context
from raaag.ingest.chunkers.base import OffsetTokenizer


def answer_with_context(
    question: str,
    chunks: Sequence[ContextChunk],
    *,
    tokenizer: OffsetTokenizer,
    token_budget: int,
    client: LLMClient,
    max_tokens: int = 512,
) -> tuple[AnswerResult, ContextBundle]:
    """Build a bounded evidence context and generate a validated answer."""
    context = build_context(chunks, tokenizer=tokenizer, token_budget=token_budget)
    return generate_answer(question, context, client, max_tokens=max_tokens), context
