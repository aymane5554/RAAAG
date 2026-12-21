"""Atomic, idempotent document ingestion."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from sqlalchemy import delete, func, insert, select
from sqlalchemy.orm import Session, sessionmaker

from raaag.db.embeddings_tables import ensure_embedding_table
from raaag.db.models import Chunk, Document, Section
from raaag.db.session import session_engine
from raaag.embed.base import Embedder
from raaag.ingest.chunkers.base import Chunker, ChunkSpec, DocumentSection
from raaag.ingest.extract import IngestionError, parse_markdown_file
from raaag.ingest.status import start_new_attempt, transition

DEFAULT_SOURCE_REVISION = "deddb98ff24b5123941711ccd0612137c3638d5a"


@dataclass(frozen=True)
class IngestionResult:
    """Summary of one completed or already-current document ingestion."""

    document_id: int
    status: str
    chunk_count: int


class IngestionPipeline:
    """Parse, chunk, embed, and atomically persist a Markdown document."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        embedder: Embedder,
        chunker: Chunker,
        *,
        source_revision: str = DEFAULT_SOURCE_REVISION,
        batch_size: int = 32,
    ) -> None:
        if batch_size < 1:
            raise ValueError("embedding batch size must be positive")
        self.session_factory = session_factory
        self.embedder = embedder
        self.chunker = chunker
        self.source_revision = source_revision
        self.batch_size = batch_size

    def ingest(
        self,
        path: Path,
        *,
        source_path: str,
        source_url: str | None = None,
    ) -> IngestionResult:
        """Ingest one document and leave no partial chunk/embedding rows on failure."""
        content = self._read_content(path)
        content_hash = hashlib.sha256(content).hexdigest()
        document_id, already_indexed = self._begin_attempt(
            source_path=source_path,
            source_url=source_url,
            content_hash=content_hash,
        )
        if already_indexed:
            return IngestionResult(document_id, "indexed", self._count_chunks(document_id))

        try:
            sections = parse_markdown_file(
                path,
                source_path=source_path,
                source_url=source_url,
                source_revision=self.source_revision,
            )
            self._set_status(document_id, "chunking")
            chunks = self.chunker.chunk(sections)
            if any(not chunk.content for chunk in chunks):
                raise IngestionError("chunker produced an empty chunk")

            self._set_status(document_id, "embedding")
            vectors = self._embed(chunks)
            self._store_index(document_id, sections, chunks, vectors)
            return IngestionResult(document_id, "indexed", len(chunks))
        except Exception as error:
            self._mark_failed(document_id, error)
            raise

    def register_upload(self, source_path: str, source_url: str | None = None) -> int:
        """Create an uploaded document row before scheduling background work."""
        with self.session_factory.begin() as session:
            document = Document(
                source_path=source_path,
                source_url=source_url,
                source_revision=self.source_revision,
                status="uploaded",
            )
            session.add(document)
            session.flush()
            return document.id

    def get_status(self, document_id: int) -> tuple[str, str | None] | None:
        """Return a document's current status and error, if it exists."""
        with self.session_factory() as session:
            document = session.get(Document, document_id)
            if document is None:
                return None
            return document.status, document.error

    def _begin_attempt(
        self,
        *,
        source_path: str,
        source_url: str | None,
        content_hash: str,
    ) -> tuple[int, bool]:
        with self.session_factory.begin() as session:
            document = session.scalar(
                select(Document).where(Document.source_path == source_path).with_for_update()
            )
            if document is None:
                document = Document(
                    source_path=source_path,
                    source_url=source_url,
                    source_revision=self.source_revision,
                    sha256=content_hash,
                    status="uploaded",
                )
                session.add(document)
                session.flush()
            elif document.sha256 == content_hash and document.status == "indexed":
                return document.id, True
            else:
                if document.status in {"indexed", "failed"}:
                    start_new_attempt(document)
                document.source_url = source_url
                document.source_revision = self.source_revision
                document.sha256 = content_hash
                document.error = None

            transition(document, "extracting")
            document_id = document.id
        return document_id, False

    def _set_status(self, document_id: int, status: str) -> None:
        with self.session_factory.begin() as session:
            document = self._require_document(session, document_id)
            transition(document, status)

    def _embed(self, chunks: Sequence[ChunkSpec]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(chunks), self.batch_size):
            batch = chunks[start : start + self.batch_size]
            batch_vectors = self.embedder.embed_documents([chunk.content for chunk in batch])
            if len(batch_vectors) != len(batch):
                raise IngestionError("embedder returned a different number of vectors than inputs")
            if any(len(vector) != self.embedder.dim for vector in batch_vectors):
                raise IngestionError("embedder returned a vector with the wrong dimension")
            vectors.extend(batch_vectors)
        return vectors

    def _store_index(
        self,
        document_id: int,
        sections: Sequence[DocumentSection],
        chunks: Sequence[ChunkSpec],
        vectors: Sequence[Sequence[float]],
    ) -> None:
        if len(chunks) != len(vectors):
            raise IngestionError("chunk and embedding counts do not match")
        slug = _embedding_slug(self.embedder.model_id)
        engine = session_engine(self.session_factory)
        with engine.begin() as connection:
            embedding_table = ensure_embedding_table(connection, slug, self.embedder.dim)

        with self.session_factory.begin() as session:
            document = self._require_document(session, document_id)
            session.execute(delete(Chunk).where(Chunk.document_id == document_id))
            session.execute(delete(Section).where(Section.document_id == document_id))

            section_ids: dict[str, int] = {}
            for section in sections:
                section_row = Section(
                    document_id=document_id,
                    section_anchor=section.section_anchor,
                    heading_path=list(section.heading_path),
                    content=section.content,
                    source_path=section.source_path,
                    source_url=section.metadata.get("source_url"),
                )
                session.add(section_row)
                session.flush()
                section_ids[section.section_anchor] = section_row.id

            chunk_rows: list[Chunk] = []
            for chunk in chunks:
                row = Chunk(
                    document_id=document_id,
                    strategy=f"{self.chunker.name}:{self.chunker.__class__.__name__}",
                    section_id=section_ids[chunk.section_anchor],
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    tsv=func.to_tsvector("english", chunk.content),
                    chunk_metadata=_json_metadata(chunk.metadata),
                )
                session.add(row)
                chunk_rows.append(row)
            session.flush()

            connection = session.connection()
            connection.execute(
                insert(embedding_table),
                [
                    {"chunk_id": row.id, "embedding": list(vector)}
                    for row, vector in zip(chunk_rows, vectors, strict=True)
                ],
            )
            transition(document, "indexed")

    def _mark_failed(self, document_id: int, error: Exception) -> None:
        with self.session_factory.begin() as session:
            document = self._require_document(session, document_id)
            session.execute(delete(Chunk).where(Chunk.document_id == document_id))
            session.execute(delete(Section).where(Section.document_id == document_id))
            if document.status != "failed":
                transition(document, "failed")
            document.error = f"{type(error).__name__}: {error}"[:4000]

    def _count_chunks(self, document_id: int) -> int:
        with self.session_factory() as session:
            count = session.scalar(
                select(func.count()).select_from(Chunk).where(Chunk.document_id == document_id)
            )
            return int(count or 0)

    @staticmethod
    def _read_content(path: Path) -> bytes:
        try:
            return path.read_bytes()
        except OSError as error:
            raise IngestionError(f"cannot read Markdown document {path}: {error}") from error

    @staticmethod
    def _require_document(session: Session, document_id: int) -> Document:
        document = session.get(Document, document_id)
        if document is None:
            raise IngestionError(f"document {document_id} disappeared during ingestion")
        return document


def _embedding_slug(model_id: str) -> str:
    """Convert a configured model name to a bounded SQL-safe table suffix."""
    slug = re.sub(r"[^a-z0-9_]", "_", model_id.lower()).strip("_")
    slug = re.sub(r"_+", "_", slug)[:30].rstrip("_")
    if not slug or not slug[0].isalnum():
        slug = f"model_{slug}"
    return slug


def _json_metadata(metadata: dict[str, object]) -> dict[str, object]:
    """Keep chunk metadata limited to JSON-compatible values."""
    import json

    return cast(dict[str, object], json.loads(json.dumps(metadata, default=str)))
