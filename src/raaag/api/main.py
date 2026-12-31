"""FastAPI application and question-answering endpoint."""

import os
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from raaag.config import PipelineConfig, load_pipeline_config
from raaag.db.session import create_session_factory
from raaag.embed.st import SentenceTransformerEmbedder
from raaag.generate.cite import CitationError, GenerationError, generate_answer
from raaag.generate.llm import LLMClient, OpenRouterLLMClient
from raaag.generate.prompt import build_context, load_context_chunks
from raaag.ingest.chunkers.fixed_size import FixedSizeChunker
from raaag.ingest.pipeline import IngestionPipeline
from raaag.retrieve.base import Retriever
from raaag.retrieve.factory import build_retriever, retrieval_trace
from raaag.telemetry import timed

DEFAULT_CONFIG_PATH = Path("configs/hybrid.yaml")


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
    config: PipelineConfig | None = None,
    retriever_factory: Callable[[IngestionPipeline, PipelineConfig], Retriever] | None = None,
) -> FastAPI:
    """Create an app, allowing tests to inject an offline pipeline and retriever."""
    app = FastAPI(title="RAAAG", version="0.1.0")
    active_config = config
    pipeline_instance: IngestionPipeline | None = None
    retriever_instance: Retriever | None = None
    llm_instance: LLMClient | None = None

    def pipeline_config() -> PipelineConfig:
        nonlocal active_config
        if active_config is None:
            active_config = _load_default_config()
        return active_config

    def pipeline() -> IngestionPipeline:
        nonlocal pipeline_instance
        if pipeline_instance is None:
            factory = pipeline_factory or (lambda: _default_pipeline(pipeline_config()))
            pipeline_instance = factory()
        return pipeline_instance

    def retriever() -> Retriever:
        nonlocal retriever_instance
        if retriever_instance is None:
            configured_pipeline = pipeline()
            configured_settings = pipeline_config()
            if retriever_factory is not None:
                retriever_instance = retriever_factory(configured_pipeline, configured_settings)
            else:
                retriever_instance = build_retriever(
                    configured_settings,
                    configured_pipeline.session_factory,
                    configured_pipeline.embedder,
                )
        return retriever_instance

    def llm_client() -> LLMClient:
        nonlocal llm_instance
        if llm_instance is None:
            llm_instance = (
                llm_factory or (lambda: OpenRouterLLMClient(pipeline_config().llm_model))
            )()
        return llm_instance

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        """Retrieve evidence, generate JSON, validate citations, and log a trace."""
        configured_pipeline = pipeline()
        configured_settings = pipeline_config()
        configured_retriever = retriever()
        run_id = uuid4().hex
        stage, stage_config = retrieval_trace(configured_settings, top_k=request.top_k)
        with timed(
            configured_pipeline.session_factory,
            run_id=run_id,
            query=request.question,
            stage=stage,
            config=stage_config,
        ) as retrieval_timing:
            hits = configured_retriever.retrieve(request.question, request.top_k)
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


def _load_default_config() -> PipelineConfig:
    """Load the pipeline config named by PIPELINE_CONFIG or default to hybrid.yaml."""
    config_path = Path(os.environ.get("PIPELINE_CONFIG", str(DEFAULT_CONFIG_PATH)))
    return load_pipeline_config(config_path)


def _default_pipeline(config: PipelineConfig) -> IngestionPipeline:
    """Build the configured local embedding and fixed-size ingestion pipeline."""
    embedder = SentenceTransformerEmbedder(config.embedder_model)
    chunker = FixedSizeChunker(embedder, size=config.chunk_size, overlap=config.chunk_overlap)
    return IngestionPipeline(
        create_session_factory(),
        embedder,
        chunker,
        source_revision=config.source_revision,
    )


app = create_app()
