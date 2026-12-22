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
