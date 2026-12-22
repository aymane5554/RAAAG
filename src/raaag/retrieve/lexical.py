"""BM25 lexical retrieval backed by ParadeDB pg_search."""

from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from raaag.db.models import Chunk, Document, Section
from raaag.retrieve.base import Hit


class BM25Retriever:
    """Retrieve indexed chunks ranked by BM25 score via ParadeDB `pg_search`."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self.session_factory = session_factory

    def retrieve(self, query: str, k: int) -> list[Hit]:
        """Return up to `k` indexed chunks ordered by descending BM25 score.

        Raises ValueError when `k < 1` and returns an empty list for blank queries.
        """
        if k < 1:
            raise ValueError("k must be positive")
        if not query.strip():
            return []

        with self.session_factory() as session:
            score_expr = func.pdb.score(Chunk.id).label("score")
            rows = session.execute(
                select(
                    Chunk.id,
                    Chunk.document_id,
                    Section.source_path,
                    Section.section_anchor,
                    score_expr,
                )
                .join(Document, Document.id == Chunk.document_id)
                .join(Section, Section.id == Chunk.section_id)
                .where(Chunk.content.op("|||")(query))
                .where(Document.status == "indexed")
                .order_by(score_expr.desc(), Chunk.id)
                .limit(k)
            )
            return [
                Hit(
                    chunk_id=row.id,
                    doc_id=row.document_id,
                    source_path=row.source_path,
                    section_anchor=row.section_anchor,
                    score=float(row.score),
                    source="lexical",
                )
                for row in rows
            ]
