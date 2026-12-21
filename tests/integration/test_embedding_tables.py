"""PostgreSQL integration coverage for model-specific embedding tables."""

import os
from uuid import uuid4

import pytest
from pgvector.sqlalchemy import Vector
from sqlalchemy import create_engine, delete, func, insert, select

from raaag.db.embeddings_tables import ensure_embedding_table
from raaag.db.models import Chunk, Document, Section

pytestmark = pytest.mark.integration


def test_embedding_tables_support_distinct_dimensions() -> None:
    """Create, insert, and query vector tables of dimensions 32 and 384."""
    database_url = os.environ.get(
        "DATABASE_URL",
        "postgresql+psycopg://raaag:replace-this-password@127.0.0.1:5432/raaag",
    )
    engine = create_engine(database_url)
    suffix = uuid4().hex[:12]
    tables = []

    try:
        with engine.begin() as connection:
            document_id = connection.scalar(
                insert(Document)
                .values(source_path=f"integration/{suffix}.md", status="indexed")
                .returning(Document.id)
            )
            assert document_id is not None
            section_id = connection.scalar(
                insert(Section)
                .values(
                    document_id=document_id,
                    section_anchor="#integration",
                    heading_path=["Integration"],
                    content="Vector integration test.",
                    source_path=f"integration/{suffix}.md",
                )
                .returning(Section.id)
            )
            assert section_id is not None
            chunk_id = connection.scalar(
                insert(Chunk)
                .values(
                    document_id=document_id,
                    section_id=section_id,
                    strategy="integration",
                    chunk_index=0,
                    content="Vector integration test.",
                    tsv=func.to_tsvector("english", "Vector integration test."),
                )
                .returning(Chunk.id)
            )
            assert chunk_id is not None

            for dim in (32, 384):
                table = ensure_embedding_table(connection, f"test_{suffix}_{dim}", dim)
                tables.append(table)
                vector = [0.0] * dim
                vector[0] = 1.0
                connection.execute(insert(table).values(chunk_id=chunk_id, embedding=vector))
                retrieved_id = connection.scalar(
                    select(table.c.chunk_id)
                    .order_by(table.c.embedding.cosine_distance(vector))
                    .limit(1)
                )
                assert retrieved_id == chunk_id
                assert isinstance(table.c.embedding.type, Vector)
                assert table.c.embedding.type.dim == dim

            connection.execute(delete(Document).where(Document.id == document_id))
    finally:
        with engine.begin() as connection:
            for table in tables:
                table.drop(connection, checkfirst=True)
        engine.dispose()
