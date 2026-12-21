"""PostgreSQL integration coverage for exact and approximate dense retrieval."""

from collections.abc import Sequence
from uuid import uuid4

import pytest
from sqlalchemy import delete, func, insert

from raaag.db.embeddings_tables import embedding_table_slug, ensure_embedding_table
from raaag.db.models import Chunk, Document, Section
from raaag.db.session import create_session_factory, session_engine
from raaag.retrieve.dense import DenseRetriever

pytestmark = pytest.mark.integration


class StaticEmbedder:
    """Embedder returning a fixed vector for a controlled nearest-neighbor test."""

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.dim = 3

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]


def test_dense_retriever_returns_expected_neighbors_and_filters_failed_docs() -> None:
    session_factory = create_session_factory()
    suffix = uuid4().hex[:10]
    model_id = f"dense-test-{suffix}"
    source_path = f"integration/dense-{suffix}.md"
    embedder = StaticEmbedder(model_id)
    table_name = f"chunk_embeddings_{embedding_table_slug(model_id)}"

    with session_factory.begin() as session:
        indexed = Document(source_path=source_path, status="indexed")
        failed = Document(source_path=f"{source_path}-failed", status="failed")
        session.add_all([indexed, failed])
        session.flush()
        indexed_section = Section(
            document_id=indexed.id,
            section_anchor="#indexed",
            heading_path=["Indexed"],
            content="indexed evidence",
            source_path=source_path,
        )
        failed_section = Section(
            document_id=failed.id,
            section_anchor="#failed",
            heading_path=["Failed"],
            content="failed evidence",
            source_path=failed.source_path,
        )
        session.add_all([indexed_section, failed_section])
        session.flush()
        chunks = [
            Chunk(
                document_id=indexed.id,
                section_id=indexed_section.id,
                strategy="integration",
                chunk_index=index,
                content=f"indexed chunk {index}",
                tsv=func.to_tsvector("english", "indexed"),
            )
            for index in range(2)
        ]
        failed_chunk = Chunk(
            document_id=failed.id,
            section_id=failed_section.id,
            strategy="integration",
            chunk_index=0,
            content="failed chunk",
            tsv=func.to_tsvector("english", "failed"),
        )
        session.add_all([*chunks, failed_chunk])
        session.flush()
        chunk_ids = [chunk.id for chunk in chunks]
        failed_chunk_id = failed_chunk.id
        indexed_id = indexed.id
        failed_id = failed.id
        embedding_table = ensure_embedding_table(
            session.connection(), embedding_table_slug(model_id), 3
        )
        session.execute(
            insert(embedding_table),
            [
                {"chunk_id": chunk_ids[0], "embedding": [1.0, 0.0, 0.0]},
                {"chunk_id": chunk_ids[1], "embedding": [0.8, 0.6, 0.0]},
                {"chunk_id": failed_chunk_id, "embedding": [1.0, 0.0, 0.0]},
            ],
        )

    try:
        exact_hits = DenseRetriever(session_factory, embedder, exact=True).retrieve("test", 5)
        ann_hits = DenseRetriever(session_factory, embedder, exact=False).retrieve("test", 5)

        assert [hit.chunk_id for hit in exact_hits] == chunk_ids
        assert exact_hits[0].score == pytest.approx(1.0)
        assert [hit.doc_id for hit in exact_hits] == [indexed_id, indexed_id]
        assert [hit.chunk_id for hit in ann_hits] == chunk_ids
        assert all(hit.doc_id != failed_id for hit in [*exact_hits, *ann_hits])
        assert all(hit.source == "dense" for hit in [*exact_hits, *ann_hits])
    finally:
        with session_factory.begin() as session:
            session.execute(delete(Document).where(Document.id.in_([indexed_id, failed_id])))
        engine = session_engine(session_factory)
        with engine.begin() as connection:
            connection.exec_driver_sql(f'DROP TABLE IF EXISTS "{table_name}" CASCADE')
