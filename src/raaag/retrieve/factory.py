"""Shared config-driven retriever factory and trace metadata."""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from raaag.config import PipelineConfig
from raaag.embed.base import Embedder
from raaag.retrieve.base import Reranker, Retriever
from raaag.retrieve.dense import DenseRetriever
from raaag.retrieve.hybrid import HybridRetriever
from raaag.retrieve.lexical import BM25Retriever
from raaag.retrieve.rerank import CrossEncoderReranker


def build_retriever(
    config: PipelineConfig,
    session_factory: sessionmaker[Session],
    embedder: Embedder,
    *,
    reranker: Reranker | None = None,
) -> Retriever:
    """Instantiate the retriever selected by `config.retriever`.

    Pass `reranker` explicitly to override model loading (for example with
    `FakeReranker` in offline tests).
    """
    if config.retriever == "dense":
        return DenseRetriever(session_factory, embedder, ef_search=config.ef_search)
    if config.retriever == "bm25":
        return BM25Retriever(session_factory)
    if config.retriever == "hybrid":
        active_reranker = reranker
        if active_reranker is None and config.reranker_model is not None:
            active_reranker = CrossEncoderReranker(session_factory, model_id=config.reranker_model)
        return HybridRetriever(
            [
                DenseRetriever(session_factory, embedder, ef_search=config.ef_search),
                BM25Retriever(session_factory),
            ],
            candidate_k=config.candidate_k,
            rrf_k=config.rrf_k,
            reranker=active_reranker,
        )
    raise ValueError(f"unsupported retriever: {config.retriever}")


def retrieval_trace(
    config: PipelineConfig,
    *,
    top_k: int | None = None,
) -> tuple[str, dict[str, Any]]:
    """Return the `retrieval_logs` stage name and config payload."""
    k = config.top_k if top_k is None else top_k
    if config.retriever == "bm25":
        return "lexical", {"k": k, "retriever": "bm25", "backend": "pg_search"}
    if config.retriever == "hybrid":
        return (
            "hybrid",
            {
                "k": k,
                "candidate_k": config.candidate_k,
                "rrf_k": config.rrf_k,
                "reranker_model": config.reranker_model,
                "ef_search": config.ef_search,
            },
        )
    return "dense", {"k": k, "ef_search": config.ef_search, "exact": False}
