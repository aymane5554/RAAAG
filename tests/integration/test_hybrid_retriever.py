"""PostgreSQL/ParadeDB integration coverage for hybrid dense + BM25 retrieval."""

from collections.abc import Sequence
from uuid import uuid4

import pytest
from sqlalchemy import delete, func, insert

from raaag.db.embeddings_tables import embedding_table_slug, ensure_embedding_table
from raaag.db.models import Chunk, Document, Section
from raaag.db.session import create_session_factory, session_engine
from raaag.retrieve.dense import DenseRetriever
from raaag.retrieve.hybrid import HybridRetriever
from raaag.retrieve.lexical import BM25Retriever
from raaag.retrieve.rerank import FakeReranker

pytestmark = pytest.mark.integration


class _StaticEmbedder:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.dim = 3

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        del text
        return [1.0, 0.0, 0.0]


def test_hybrid_retriever_combines_dense_and_bm25_and_filters_failed_docs() -> None:
    session_factory = create_session_factory()
    suffix = uuid4().hex[:10]
    model_id = f"hybrid-test-{suffix}"
    token = f"hybridtok{suffix}"
    indexed_path = f"integration/hybrid-{suffix}.md"
    failed_path = f"integration/hybrid-failed-{suffix}.md"
    table_name = f"chunk_embeddings_{embedding_table_slug(model_id)}"

    with session_factory.begin() as session:
        indexed = Document(source_path=indexed_path, status="indexed")
        failed = Document(source_path=failed_path, status="failed")
        session.add_all([indexed, failed])
        session.flush()
        indexed_section = Section(
            document_id=indexed.id,
            section_anchor="#hybrid",
            heading_path=["Hybrid"],
            content="hybrid evidence",
            source_path=indexed_path,
        )
        failed_section = Section(
            document_id=failed.id,
            section_anchor="#failed",
            heading_path=["Failed"],
            content="failed evidence",
            source_path=failed_path,
        )
        session.add_all([indexed_section, failed_section])
        session.flush()

        dense_winner = Chunk(
            document_id=indexed.id,
            section_id=indexed_section.id,
            strategy="integration",
            chunk_index=0,
            content="vector match without lexical keyword",
            tsv=func.to_tsvector("english", "vector match"),
        )
        lexical_winner = Chunk(
            document_id=indexed.id,
            section_id=indexed_section.id,
            strategy="integration",
            chunk_index=1,
            content=f"{token} exact keyword reference",
            tsv=func.to_tsvector("english", f"{token} exact"),
        )
        failed_chunk = Chunk(
            document_id=failed.id,
            section_id=failed_section.id,
            strategy="integration",
            chunk_index=0,
            content=f"{token} failed doc should stay hidden",
            tsv=func.to_tsvector("english", f"{token} failed"),
        )
        session.add_all([dense_winner, lexical_winner, failed_chunk])
        session.flush()

        indexed_id = indexed.id
        failed_id = failed.id
        dense_winner_id = dense_winner.id
        lexical_winner_id = lexical_winner.id
        failed_chunk_id = failed_chunk.id

        embedding_table = ensure_embedding_table(
            session.connection(), embedding_table_slug(model_id), 3
        )
        session.execute(
            insert(embedding_table),
            [
                {"chunk_id": dense_winner_id, "embedding": [1.0, 0.0, 0.0]},
                {"chunk_id": lexical_winner_id, "embedding": [0.0, 1.0, 0.0]},
                {"chunk_id": failed_chunk_id, "embedding": [1.0, 0.0, 0.0]},
            ],
        )

    try:
        embedder = _StaticEmbedder(model_id)
        dense = DenseRetriever(session_factory, embedder, exact=True)
        lexical = BM25Retriever(session_factory)

        fused = HybridRetriever([dense, lexical], candidate_k=5, rrf_k=60).retrieve(token, 5)
        assert {dense_winner_id, lexical_winner_id}.issubset({hit.chunk_id for hit in fused})
        assert all(hit.doc_id != failed_id for hit in fused)
        assert all(hit.source == "fused" for hit in fused)

        reranked = HybridRetriever(
            [dense, lexical],
            candidate_k=5,
            rrf_k=60,
            reranker=FakeReranker({lexical_winner_id: 2.0, dense_winner_id: 1.0}),
        ).retrieve(token, 2)
        assert [hit.chunk_id for hit in reranked] == [lexical_winner_id, dense_winner_id]
        assert all(hit.doc_id == indexed_id for hit in reranked)
        assert all(hit.source == "rerank" for hit in reranked)
    finally:
        with session_factory.begin() as session:
            session.execute(delete(Document).where(Document.id.in_([indexed_id, failed_id])))
        engine = session_engine(session_factory)
        with engine.begin() as connection:
            connection.exec_driver_sql(f'DROP TABLE IF EXISTS "{table_name}" CASCADE')
