from typing import cast

import pytest
from sqlalchemy.orm import Session, sessionmaker

from raaag.config import PipelineConfig
from raaag.retrieve.factory import retrieval_trace
from raaag.retrieve.lexical import BM25Retriever


def _unused_session_factory() -> sessionmaker[Session]:
    class _FailSessionFactory:
        def __call__(self) -> Session:
            raise AssertionError("database session should not be opened")

    return cast(sessionmaker[Session], _FailSessionFactory())


def test_bm25_retriever_rejects_non_positive_k() -> None:
    retriever = BM25Retriever(_unused_session_factory())

    with pytest.raises(ValueError, match="k must be positive"):
        retriever.retrieve("fastapi", 0)


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_bm25_retriever_returns_empty_for_blank_query(query: str) -> None:
    retriever = BM25Retriever(_unused_session_factory())

    assert retriever.retrieve(query, 5) == []


def test_retrieval_trace_matches_configured_retriever() -> None:
    dense_stage, dense_config = retrieval_trace(PipelineConfig(retriever="dense", top_k=7))
    bm25_stage, bm25_config = retrieval_trace(PipelineConfig(retriever="bm25", top_k=7))

    assert dense_stage == "dense"
    assert dense_config == {"k": 7, "ef_search": 40, "exact": False}
    assert bm25_stage == "lexical"
    assert bm25_config == {"k": 7, "retriever": "bm25", "backend": "pg_search"}
