"""pgvector cosine-distance retrieval with ANN and exact-scan modes."""

from sqlalchemy import MetaData, Table, func, select
from sqlalchemy.orm import Session, sessionmaker

from raaag.db.embeddings_tables import embedding_table_slug
from raaag.db.models import Chunk, Document, Section
from raaag.db.session import session_engine
from raaag.embed.base import Embedder
from raaag.retrieve.base import Hit, RetrievalError


class DenseRetriever:
    """Retrieve indexed chunks by cosine similarity over pgvector embeddings."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        embedder: Embedder,
        *,
        ef_search: int = 40,
        exact: bool = False,
    ) -> None:
        if ef_search < 1:
            raise ValueError("ef_search must be positive")
        self.session_factory = session_factory
        self.embedder = embedder
        self.ef_search = ef_search
        self.exact = exact
        self.table_name = f"chunk_embeddings_{embedding_table_slug(embedder.model_id)}"
        self.embedding_table = Table(
            self.table_name,
            MetaData(),
            autoload_with=session_engine(session_factory),
        )

    def retrieve(self, query: str, k: int) -> list[Hit]:
        """Return the nearest indexed chunks using an HNSW index or exact scan."""
        if k < 1:
            raise ValueError("k must be positive")
        vector = self.embedder.embed_query(query)
        if len(vector) != self.embedder.dim:
            raise RetrievalError("embedder returned a vector with the wrong dimension")
        with self.session_factory() as session:
            if self.exact:
                session.execute(select(func.set_config("enable_indexscan", "off", True)))
                session.execute(select(func.set_config("enable_bitmapscan", "off", True)))
            else:
                session.execute(
                    select(func.set_config("hnsw.ef_search", str(self.ef_search), True))
                )

            cosine_distance = self.embedding_table.c.embedding.cosine_distance(vector)
            rows = session.execute(
                select(
                    Chunk.id,
                    Chunk.document_id,
                    Section.source_path,
                    Section.section_anchor,
                    (1.0 - cosine_distance).label("score"),
                )
                .join(self.embedding_table, self.embedding_table.c.chunk_id == Chunk.id)
                .join(Document, Document.id == Chunk.document_id)
                .join(Section, Section.id == Chunk.section_id)
                .where(Document.status == "indexed")
                .order_by(cosine_distance, Chunk.id)
                .limit(k)
            )
            return [
                Hit(
                    chunk_id=row.id,
                    doc_id=row.document_id,
                    source_path=row.source_path,
                    section_anchor=row.section_anchor,
                    score=float(row.score),
                    source="dense",
                )
                for row in rows
            ]
