"""FastAPI application and document-ingestion endpoints."""

from collections.abc import Callable
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

from raaag.db.session import create_session_factory
from raaag.embed.st import SentenceTransformerEmbedder
from raaag.generate.cite import CitationError, GenerationError, generate_answer
from raaag.generate.llm import LLMClient, OpenRouterLLMClient
from raaag.generate.prompt import build_context, load_context_chunks
from raaag.ingest.chunkers.fixed_size import FixedSizeChunker
from raaag.ingest.pipeline import IngestionPipeline
from raaag.retrieve.dense import DenseRetriever
from raaag.telemetry import timed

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


class AskRequest(BaseModel):
    """Question and bounded retrieval/generation options."""

    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=50)
    context_token_budget: int = Field(default=2048, ge=1)
    max_tokens: int = Field(default=512, ge=1, le=4096)


class AskCitation(BaseModel):
    """Validated source location in an answer."""

    tag: str
    source_path: str
    section_anchor: str
    source_url: str | None


class AskResponse(BaseModel):
    """Answer payload with validated source citations and trace ID."""

    answer: str
    citations: list[AskCitation]
    insufficient_evidence: bool
    retrieval_trace_id: str


def create_app(
    pipeline_factory: Callable[[], IngestionPipeline] | None = None,
    llm_factory: Callable[[], LLMClient] | None = None,
    *,
    upload_dir: Path = Path("data/uploads"),
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
) -> FastAPI:
    """Create an app, allowing tests to inject an offline pipeline."""
    app = FastAPI(title="RAAAG", version="0.1.0")
    pipeline_instance: IngestionPipeline | None = None
    llm_instance: LLMClient | None = None

    def pipeline() -> IngestionPipeline:
        nonlocal pipeline_instance
        if pipeline_instance is None:
            factory = pipeline_factory or _default_pipeline
            pipeline_instance = factory()
        return pipeline_instance

    def llm_client() -> LLMClient:
        nonlocal llm_instance
        if llm_instance is None:
            llm_instance = (llm_factory or OpenRouterLLMClient)()
        return llm_instance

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

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        """Retrieve evidence, generate JSON, validate citations, and log a trace."""
        configured_pipeline = pipeline()
        run_id = uuid4().hex
        retriever = DenseRetriever(
            configured_pipeline.session_factory,
            configured_pipeline.embedder,
            ef_search=40,
        )
        with timed(
            configured_pipeline.session_factory,
            run_id=run_id,
            query=request.question,
            stage="dense",
            config={"k": request.top_k, "ef_search": 40, "exact": False},
        ) as retrieval_timing:
            hits = retriever.retrieve(request.question, request.top_k)
            retrieval_timing.chunk_ids = [hit.chunk_id for hit in hits]
            retrieval_timing.scores = [hit.score for hit in hits]

        context_chunks = load_context_chunks(configured_pipeline.session_factory, hits)
        with timed(
            configured_pipeline.session_factory,
            run_id=run_id,
            query=request.question,
            stage="context",
            config={"token_budget": request.context_token_budget},
        ) as context_timing:
            context = build_context(
                context_chunks,
                tokenizer=configured_pipeline.chunker.tokenizer,
                token_budget=request.context_token_budget,
            )
            context_timing.chunk_ids = [
                source_chunk.hit.chunk_id for source_chunk in context_chunks
            ]

        try:
            with timed(
                configured_pipeline.session_factory,
                run_id=run_id,
                query=request.question,
                stage="generation",
                config={"model": getattr(llm_client(), "model", "configured")},
            ) as generation_timing:
                answer = generate_answer(
                    request.question,
                    context,
                    llm_client(),
                    max_tokens=request.max_tokens,
                )
                generation_timing.input_tokens = answer.input_tokens
                generation_timing.output_tokens = answer.output_tokens
                generation_timing.chunk_ids = [hit.chunk_id for hit in hits]
                generation_timing.scores = [hit.score for hit in hits]
        except (CitationError, GenerationError) as error:
            raise HTTPException(status_code=502, detail=str(error)) from error

        return AskResponse(
            answer=answer.answer,
            citations=[
                AskCitation(
                    tag=citation.tag,
                    source_path=citation.source_path,
                    section_anchor=citation.section_anchor,
                    source_url=citation.source_url,
                )
                for citation in answer.citations
            ],
            insufficient_evidence=answer.insufficient_evidence,
            retrieval_trace_id=run_id,
        )

    return app


def _default_pipeline() -> IngestionPipeline:
    """Build the default local embedding and fixed-size ingestion pipeline."""
    embedder = SentenceTransformerEmbedder()
    chunker = FixedSizeChunker(embedder, size=256, overlap=32)
    return IngestionPipeline(create_session_factory(), embedder, chunker)


app = create_app()
