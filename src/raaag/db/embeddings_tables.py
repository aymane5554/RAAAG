"""Helpers for model-specific pgvector embedding tables."""

import re

from pgvector.sqlalchemy import Vector
from sqlalchemy import BigInteger, Column, ForeignKey, Index, Table
from sqlalchemy.engine import Connection
from sqlalchemy.inspection import inspect

from raaag.db.models import Base

_SLUG_PATTERN = re.compile(r"[a-z0-9][a-z0-9_]{0,29}\Z")


def embedding_table_slug(model_id: str) -> str:
    """Convert a model identifier into a bounded SQL-safe table suffix."""
    slug = re.sub(r"[^a-z0-9_]", "_", model_id.lower()).strip("_")
    slug = re.sub(r"_+", "_", slug)[:30].rstrip("_")
    if not slug or not slug[0].isalnum():
        slug = f"model_{slug}"
    return slug


def ensure_embedding_table(connection: Connection, slug: str, dim: int) -> Table:
    """Create and return a fixed-dimension embedding table.

    The slug is restricted to a short lowercase identifier so it can safely be
    incorporated into PostgreSQL's table and index names. Reusing a slug with
    a different vector dimension is rejected rather than silently accepted.
    """
    if not _SLUG_PATTERN.fullmatch(slug):
        raise ValueError(
            "embedding table slug must be 1-30 lowercase letters, digits, or underscores"
        )
    if dim < 1:
        raise ValueError("embedding dimension must be positive")

    table_name = f"chunk_embeddings_{slug}"
    index_name = f"ix_{table_name}_hnsw"
    table = Base.metadata.tables.get(table_name)
    if table is None:
        table = Table(
            table_name,
            Base.metadata,
            Column(
                "chunk_id",
                BigInteger,
                ForeignKey("chunks.id", ondelete="CASCADE"),
                primary_key=True,
            ),
            Column("embedding", Vector(dim), nullable=False),
        )
        Index(
            index_name,
            table.c.embedding,
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        )
    else:
        existing_type = table.c.embedding.type
        if not isinstance(existing_type, Vector) or existing_type.dim != dim:
            raise ValueError(f"embedding table {table_name!r} already uses a different dimension")

    table.create(connection, checkfirst=True)
    inspector = inspect(connection)
    embedding_column = next(
        column for column in inspector.get_columns(table_name) if column["name"] == "embedding"
    )
    existing_type = embedding_column["type"]
    if not isinstance(existing_type, Vector) or existing_type.dim != dim:
        raise ValueError(f"embedding table {table_name!r} already uses a different dimension")
    return table
