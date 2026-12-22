"""Typed, safe-loaded configuration for pipeline and evaluation runs."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from raaag.ingest.pipeline import DEFAULT_SOURCE_REVISION


class PipelineConfig(BaseModel):
    """Settings for a reproducible RAG pipeline configuration."""

    model_config = ConfigDict(extra="forbid")

    embedder_model: str = "BAAI/bge-small-en-v1.5"
    retriever: Literal["dense", "bm25", "hybrid"] = "dense"
    chunker: Literal["fixed_size"] = "fixed_size"
    chunk_size: int = Field(default=256, ge=1)
    chunk_overlap: int = Field(default=32, ge=0)
    ef_search: int = Field(default=40, ge=1)
    candidate_k: int = Field(default=30, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    reranker_model: str | None = None
    top_k: int = Field(default=5, ge=1)
    context_token_budget: int = Field(default=2048, ge=1)
    llm_model: str = "nvidia/nemotron-3.5-lightning:free"
    max_tokens: int = Field(default=512, ge=1)
    source_revision: str = DEFAULT_SOURCE_REVISION
    corpus_root: Path = Path("data/corpus")
    golden_path: Path = Path("data/golden/golden.jsonl")
    split_path: Path = Path("data/golden/split.json")

    @model_validator(mode="after")
    def validate_chunk_overlap(self) -> PipelineConfig:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


def load_pipeline_config(path: Path) -> PipelineConfig:
    """Load and validate one YAML pipeline config without executing content."""
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"cannot load pipeline config {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"pipeline config {path} must contain a YAML mapping")
    return PipelineConfig.model_validate(value)
