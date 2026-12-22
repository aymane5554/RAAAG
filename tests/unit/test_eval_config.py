from pathlib import Path

import pytest

from raaag.config import PipelineConfig, load_pipeline_config


def test_baseline_config_loads_as_typed_pipeline_config() -> None:
    config = load_pipeline_config(Path("configs/baseline.yaml"))

    assert config.embedder_model == "BAAI/bge-small-en-v1.5"
    assert config.llm_model == "nvidia/nemotron-3.5-lightning:free"
    assert config.chunk_overlap < config.chunk_size


def test_pipeline_config_rejects_overlap_not_smaller_than_chunk_size() -> None:
    with pytest.raises(ValueError, match="chunk_overlap must be smaller"):
        PipelineConfig(chunk_size=8, chunk_overlap=8)


def test_bm25_config_loads_with_bm25_retriever() -> None:
    config = load_pipeline_config(Path("configs/bm25.yaml"))

    assert config.retriever == "bm25"


def test_pipeline_config_rejects_unknown_retriever() -> None:
    with pytest.raises(ValueError):
        PipelineConfig(retriever="ts_rank")  # type: ignore[arg-type]


def test_hybrid_config_loads_with_rrf_and_reranker() -> None:
    config = load_pipeline_config(Path("configs/hybrid.yaml"))

    assert config.retriever == "hybrid"
    assert config.candidate_k == 30
    assert config.rrf_k == 60
    assert config.reranker_model == "cross-encoder/ettin-reranker-68m-v1"
    assert config.top_k == 5
