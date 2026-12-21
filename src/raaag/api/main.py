"""FastAPI application and document-ingestion endpoints."""

from collections.abc import Callable
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile, status
from pydantic import BaseModel

from raaag.db.session import create_session_factory
from raaag.embed.st import SentenceTransformerEmbedder
from raaag.ingest.chunkers.fixed_size import FixedSizeChunker
from raaag.ingest.pipeline import IngestionPipeline

MAX_UPLOAD_BYTES = 5 * 1024 * 1024


class DocumentAccepted(BaseModel):
    """Acknowledgement returned after an upload is queued."""

    document_id: int
    status: str


class DocumentStatus(BaseModel):
    """Current ingestion status for an uploaded document."""

    document_id: int
    status: str
    error: str | None


def create_app(
    pipeline_factory: Callable[[], IngestionPipeline] | None = None,
    *,
    upload_dir: Path = Path("data/uploads"),
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
) -> FastAPI:
    """Create an app, allowing tests to inject an offline pipeline."""
    app = FastAPI(title="RAAAG", version="0.1.0")
    pipeline_instance: IngestionPipeline | None = None

    def pipeline() -> IngestionPipeline:
        nonlocal pipeline_instance
        if pipeline_instance is None:
            factory = pipeline_factory or _default_pipeline
            pipeline_instance = factory()
        return pipeline_instance

    @app.post(
        "/documents",
        status_code=status.HTTP_202_ACCEPTED,
        response_model=DocumentAccepted,
    )
    async def upload_document(
        background_tasks: BackgroundTasks,
        file: Annotated[UploadFile, File()],
    ) -> DocumentAccepted:
        """Validate and queue one Markdown document for background ingestion."""
        filename = Path(file.filename or "").name
        if Path(filename).suffix.lower() != ".md":
            raise HTTPException(status_code=400, detail="only .md files are accepted")
        content = await file.read(max_upload_bytes + 1)
        if len(content) > max_upload_bytes:
            raise HTTPException(status_code=413, detail="Markdown upload exceeds size limit")
        try:
            content.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise HTTPException(status_code=400, detail="Markdown upload must be UTF-8") from error

        upload_dir.mkdir(parents=True, exist_ok=True)
        file_id = uuid4().hex
        storage_path = upload_dir / f"{file_id}.md"
        storage_path.write_bytes(content)
        source_path = f"uploads/{file_id}.md"

        configured_pipeline = pipeline()
        try:
            document_id = configured_pipeline.register_upload(source_path)
        except Exception:
            storage_path.unlink(missing_ok=True)
            raise
        background_tasks.add_task(
            configured_pipeline.ingest,
            storage_path,
            source_path=source_path,
        )
        return DocumentAccepted(document_id=document_id, status="uploaded")

    @app.get("/documents/{document_id}/status", response_model=DocumentStatus)
    def document_status(document_id: int) -> DocumentStatus:
        """Return the persisted status for an ingestion job."""
        current = pipeline().get_status(document_id)
        if current is None:
            raise HTTPException(status_code=404, detail="document not found")
        status_value, error = current
        return DocumentStatus(document_id=document_id, status=status_value, error=error)

    return app


def _default_pipeline() -> IngestionPipeline:
    """Build the default local embedding and fixed-size ingestion pipeline."""
    embedder = SentenceTransformerEmbedder()
    chunker = FixedSizeChunker(embedder, size=256, overlap=32)
    return IngestionPipeline(create_session_factory(), embedder, chunker)


app = create_app()
