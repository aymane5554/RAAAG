"""PostgreSQL/ParadeDB integration coverage for BM25 lexical retrieval."""

from uuid import uuid4

import pytest
from sqlalchemy import delete, func

from raaag.db.models import Chunk, Document, Section
from raaag.db.session import create_session_factory
from raaag.retrieve.lexical import BM25Retriever

pytestmark = pytest.mark.integration


def test_bm25_retriever_ranks_rare_terms_higher_and_filters_non_indexed_docs() -> None:
    session_factory = create_session_factory()
    suffix = uuid4().hex[:10]
    common_token = f"commontok{suffix}"
    rare_token = f"raretok{suffix}"
    indexed_path = f"integration/bm25-{suffix}.md"
    failed_path = f"integration/bm25-failed-{suffix}.md"

    with session_factory.begin() as session:
        indexed = Document(source_path=indexed_path, status="indexed")
        failed = Document(source_path=failed_path, status="failed")
        session.add_all([indexed, failed])
        session.flush()
        indexed_section = Section(
            document_id=indexed.id,
            section_anchor="#bm25",
            heading_path=["BM25"],
            content="bm25 evidence",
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

        common_chunks = [
            Chunk(
                document_id=indexed.id,
                section_id=indexed_section.id,
                strategy="integration",
                chunk_index=index,
                content=f"{common_token} {common_token} {common_token} filler document {index}",
                tsv=func.to_tsvector("english", f"{common_token} filler"),
            )
            for index in range(4)
        ]
        rare_chunk = Chunk(
            document_id=indexed.id,
            section_id=indexed_section.id,
            strategy="integration",
            chunk_index=10,
            content=f"{common_token} {rare_token} exact technical reference",
            tsv=func.to_tsvector("english", f"{common_token} {rare_token}"),
        )
        failed_chunk = Chunk(
            document_id=failed.id,
            section_id=failed_section.id,
            strategy="integration",
            chunk_index=0,
            content=f"{common_token} {rare_token} {rare_token} should not appear",
            tsv=func.to_tsvector("english", f"{common_token} {rare_token}"),
        )
        session.add_all([*common_chunks, rare_chunk, failed_chunk])
        session.flush()

        indexed_id = indexed.id
        failed_id = failed.id
        rare_chunk_id = rare_chunk.id

    try:
        retriever = BM25Retriever(session_factory)
        hits = retriever.retrieve(f'{common_token} ({rare_token})? "exact"', 5)

        assert hits
        assert hits[0].chunk_id == rare_chunk_id
        assert hits[0].doc_id == indexed_id
        assert hits[0].source_path == indexed_path
        assert hits[0].section_anchor == "#bm25"
        assert hits[0].score > 0.0
        assert all(hit.doc_id != failed_id for hit in hits)
        assert all(hit.source == "lexical" for hit in hits)
        assert all(left.score >= right.score for left, right in zip(hits, hits[1:], strict=False))
        assert retriever.retrieve("??? () []", 5) == []
    finally:
        with session_factory.begin() as session:
            session.execute(delete(Document).where(Document.id.in_([indexed_id, failed_id])))
