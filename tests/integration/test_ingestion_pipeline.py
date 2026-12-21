"""PostgreSQL-backed ingestion and upload API tests."""

import re
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select

from raaag.api.main import create_app
from raaag.db.embeddings_tables import ensure_embedding_table
from raaag.db.models import Chunk, Document
from raaag.db.session import create_session_factory, session_engine
from raaag.embed.fake import FakeEmbedder
from raaag.ingest.chunkers.base import TokenSpan
from raaag.ingest.chunkers.fixed_size import FixedSizeChunker
from raaag.ingest.pipeline import IngestionPipeline

pytestmark = pytest.mark.integration


class WhitespaceTokenizer:
    """Deterministic tokenizer for ingestion integration tests."""

    def encode_with_offsets(self, text: str) -> list[TokenSpan]:
        return [TokenSpan(match.start(), match.end()) for match in re.finditer(r"\S+", text)]


def _pipeline(
    session_factory: object,
    embedder: FakeEmbedder,
) -> IngestionPipeline:
    return IngestionPipeline(
        session_factory,  # type: ignore[arg-type]
        embedder,
        FixedSizeChunker(WhitespaceTokenizer(), size=2, overlap=0),
        batch_size=1,
    )


def test_failed_embedding_is_atomic_and_retry_is_idempotent(tmp_path: Path) -> None:
    session_factory = create_session_factory()
    source_path = f"integration/{uuid4().hex}.md"
    document_path = tmp_path / "retry.md"
    document_path.write_text("# Retry\none two three four\n", encoding="utf-8")
    failing_embedder = FakeEmbedder(fail_on_call=2)
    pipeline = _pipeline(session_factory, failing_embedder)
    engine = session_engine(session_factory)
    with engine.begin() as connection:
        embedding_table = ensure_embedding_table(connection, "fake_hash_32", 32)

    with pytest.raises(RuntimeError, match="failure on call 2"):
        pipeline.ingest(document_path, source_path=source_path)

    with session_factory() as session:
        document = session.scalar(select(Document).where(Document.source_path == source_path))
        assert document is not None
        assert document.status == "failed"
        assert (
            session.scalar(
                select(func.count())
                .select_from(embedding_table.join(Chunk, embedding_table.c.chunk_id == Chunk.id))
                .where(Chunk.document_id == document.id)
            )
            == 0
        )
        assert (
            session.scalar(
                select(func.count()).select_from(Chunk).where(Chunk.document_id == document.id)
            )
            == 0
        )
        assert (
            session.scalar(
                select(func.count())
                .select_from(Chunk)
                .join(Document, Document.id == Chunk.document_id)
                .where(Document.id == document.id, Document.status == "indexed")
            )
            == 0
        )
        document_id = document.id

    retry_embedder = FakeEmbedder()
    retry_pipeline = _pipeline(session_factory, retry_embedder)
    result = retry_pipeline.ingest(document_path, source_path=source_path)
    assert result.status == "indexed"
    assert result.chunk_count == 2

    repeated = retry_pipeline.ingest(document_path, source_path=source_path)
    assert repeated.document_id == result.document_id
    assert repeated.chunk_count == 2
    assert retry_embedder.calls == 2
    with session_factory() as session:
        assert (
            session.scalar(
                select(func.count()).select_from(Chunk).where(Chunk.document_id == document_id)
            )
            == 2
        )
        session.execute(delete(Document).where(Document.id == document_id))


def test_upload_api_queues_document_and_exposes_status(tmp_path: Path) -> None:
    session_factory = create_session_factory()
    embedder = FakeEmbedder()
    pipeline = _pipeline(session_factory, embedder)
    client = TestClient(create_app(lambda: pipeline, upload_dir=tmp_path / "uploads"))

    response = client.post(
        "/documents",
        files={"file": ("guide.md", b"# Guide\none two three\n", "text/markdown")},
    )

    assert response.status_code == 202
    document_id = response.json()["document_id"]
    status_response = client.get(f"/documents/{document_id}/status")
    assert status_response.status_code == 200
    assert status_response.json()["status"] == "indexed"
    with session_factory.begin() as session:
        session.execute(delete(Document).where(Document.id == document_id))


def test_upload_api_rejects_non_markdown_and_oversized_files(tmp_path: Path) -> None:
    pipeline = _pipeline(create_session_factory(), FakeEmbedder())
    client = TestClient(
        create_app(lambda: pipeline, upload_dir=tmp_path / "uploads", max_upload_bytes=8)
    )

    unsupported = client.post(
        "/documents",
        files={"file": ("guide.txt", b"# Guide\n", "text/plain")},
    )
    oversized = client.post(
        "/documents",
        files={"file": ("guide.md", b"# Guide is long\n", "text/markdown")},
    )

    assert unsupported.status_code == 400
    assert oversized.status_code == 413
