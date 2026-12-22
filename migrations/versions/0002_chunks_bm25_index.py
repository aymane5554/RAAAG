"""Enable ParadeDB pg_search and add a BM25 index on chunks."""

from collections.abc import Sequence

from alembic import op

revision: str = "0002_chunks_bm25_index"
down_revision: str | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create the pg_search extension and ParadeDB V2 BM25 index on chunks."""
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_search")
    op.execute("CREATE INDEX IF NOT EXISTS ix_chunks_bm25 ON chunks USING paradedb (id, content)")


def downgrade() -> None:
    """Drop the BM25 index on chunks while keeping the shared pg_search extension."""
    op.execute("DROP INDEX IF EXISTS ix_chunks_bm25")
