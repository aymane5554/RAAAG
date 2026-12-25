import json
from pathlib import Path

import pytest

from raaag.config import PipelineConfig
from raaag.eval.gate import check_regression
from raaag.eval.gate import main as gate_main
from raaag.retrieve.base import Hit
from raaag.retrieve.factory import retrieval_trace
from raaag.retrieve.fusion import rrf_fuse
from raaag.retrieve.hybrid import HybridRetriever
from raaag.retrieve.rerank import FakeReranker


def _hit(chunk_id: int, score: float = 1.0, source: str = "dense") -> Hit:
    return Hit(
        chunk_id=chunk_id,
        doc_id=chunk_id,
        source_path=f"fastapi/doc_{chunk_id}.md",
        section_anchor=f"#s{chunk_id}",
        score=score,
        source=source,
    )


class _StaticRetriever:
    def __init__(self, hits: list[Hit]) -> None:
        self.hits = hits
        self.last_k: int | None = None

    def retrieve(self, query: str, k: int) -> list[Hit]:
        del query
        self.last_k = k
        return self.hits[:k]


def test_rrf_rejects_non_positive_parameters() -> None:
    with pytest.raises(ValueError, match="rrf k must be positive"):
        rrf_fuse([], k=0)
    with pytest.raises(ValueError, match="top_n must be positive"):
        rrf_fuse([], top_n=0)


def test_fake_reranker_orders_by_score_map_and_breaks_ties_by_chunk_id() -> None:
    reranker = FakeReranker({1: 0.2, 2: 0.9, 3: 0.9})
    hits = [_hit(1), _hit(3), _hit(2), _hit(4)]

    reranked = reranker.rerank("query", hits, top_n=3)

    assert [hit.chunk_id for hit in reranked] == [2, 3, 1]
    assert all(hit.source == "rerank" for hit in reranked)


def test_hybrid_retriever_fuses_candidates_and_applies_reranker() -> None:
    dense = _StaticRetriever([_hit(1, source="dense"), _hit(2, source="dense")])
    lexical = _StaticRetriever([_hit(3, source="lexical"), _hit(2, source="lexical")])
    reranker = FakeReranker({1: 0.1, 2: 0.5, 3: 0.9})
    retriever = HybridRetriever([dense, lexical], candidate_k=10, rrf_k=60, reranker=reranker)

    hits = retriever.retrieve("path params", 2)

    assert dense.last_k == 10
    assert lexical.last_k == 10
    assert [hit.chunk_id for hit in hits] == [3, 2]
    assert all(hit.source == "rerank" for hit in hits)


def test_hybrid_retriever_without_reranker_returns_fused_hits() -> None:
    dense = _StaticRetriever([_hit(1, source="dense"), _hit(2, source="dense")])
    lexical = _StaticRetriever([_hit(2, source="lexical"), _hit(3, source="lexical")])
    retriever = HybridRetriever([dense, lexical], candidate_k=5, rrf_k=60)

    hits = retriever.retrieve("query", 2)

    assert [hit.chunk_id for hit in hits] == [2, 1]
    assert all(hit.source == "fused" for hit in hits)


def test_retrieval_trace_for_hybrid_config() -> None:
    config = PipelineConfig(
        retriever="hybrid",
        candidate_k=30,
        rrf_k=60,
        reranker_model="cross-encoder/ettin-reranker-68m-v1",
        top_k=5,
    )

    stage, payload = retrieval_trace(config)

    assert stage == "hybrid"
    assert payload == {
        "k": 5,
        "candidate_k": 30,
        "rrf_k": 60,
        "reranker_model": "cross-encoder/ettin-reranker-68m-v1",
        "ef_search": 40,
    }


def test_check_regression_passes_within_tolerance_and_fails_below_floor() -> None:
    baseline = {"recall@5": 0.80, "citation_validity": 1.00, "tolerance": 0.03}

    assert check_regression({"recall@5": 0.77, "citation_validity": 0.97}, baseline) == []

    failures = check_regression({"recall@5": 0.76, "citation_validity": 0.95}, baseline)
    assert len(failures) == 2
    assert "recall@5" in failures[0]
    assert "citation_validity" in failures[1]


def test_gate_cli_exits_nonzero_on_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline_path = tmp_path / "baseline.json"
    report_path = tmp_path / "report.json"
    baseline_path.write_text(
        json.dumps(
            {
                "run_id": "base",
                "recall@5": 0.80,
                "citation_validity": 1.0,
                "tolerance": 0.03,
            }
        ),
        encoding="utf-8",
    )
    report_path.write_text(
        json.dumps({"metrics": {"recall@5": 0.70, "citation_validity": 1.0}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "sys.argv",
        ["gate", "--baseline", str(baseline_path), "--report", str(report_path)],
    )

    with pytest.raises(SystemExit) as exc_info:
        gate_main()
    assert exc_info.value.code == 1
