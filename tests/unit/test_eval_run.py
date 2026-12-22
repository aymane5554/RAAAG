import json
from pathlib import Path

import pytest

from raaag.eval.run import (
    _aggregate_question_results,
    _nearest_rank,
    _write_report,
    update_baseline,
)


def test_update_baseline_requires_dev_split(tmp_path: Path) -> None:
    report = {
        "run_id": "run-1",
        "split": "heldout",
        "metrics": {"recall@5": 0.8, "citation_validity": 1.0},
    }
    with pytest.raises(ValueError, match="dev split"):
        update_baseline(report, tmp_path / "baseline.json")


def test_update_baseline_writes_expected_keys(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.json"
    report = {
        "run_id": "run-1",
        "split": "dev",
        "metrics": {"recall@5": 0.75, "citation_validity": 1.0},
    }
    update_baseline(report, baseline_path)

    written = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert written == {
        "run_id": "run-1",
        "split": "dev",
        "recall@5": 0.75,
        "citation_validity": 1.0,
        "tolerance": 0.03,
    }


def test_write_report_writes_json_and_marks_unanswerable_recall_na(tmp_path: Path) -> None:
    report = {
        "run_id": "test-run",
        "git_sha": "abc123",
        "split": "dev",
        "config": {"retriever": "dense"},
        "metrics": {"recall@5": 0.5, "citation_validity": 1.0, "abstention_accuracy": 1.0},
        "per_qtype": {
            "exact_term": {
                "question_count": 1,
                "recall@5": 0.5,
                "citation_validity": 1.0,
                "abstention_accuracy": 1.0,
            },
            "unanswerable": {
                "question_count": 1,
                "citation_validity": 1.0,
                "abstention_accuracy": 1.0,
            },
        },
        "per_question": {},
        "latency_ms": {"p50": 10, "p95": 20},
        "tokens": {"input": 100, "output": 25},
    }

    _write_report(report, output_dir=tmp_path)

    assert json.loads((tmp_path / "test-run.json").read_text(encoding="utf-8")) == report
    markdown = (tmp_path / "test-run.md").read_text(encoding="utf-8")
    assert "| exact_term | 1 | 0.5000 | 1.0000 | 1.0000 |" in markdown
    assert "| unanswerable | 1 | n/a | 1.0000 | 1.0000 |" in markdown


def test_aggregate_excludes_unanswerable_from_retrieval_metrics() -> None:
    results = [
        {
            "answerable": True,
            "retrieval_metrics": {"recall@5": 1.0},
            "answer_metrics": {"citation_validity": 1.0, "abstention_accuracy": 1.0},
        },
        {
            "answerable": False,
            "retrieval_metrics": {},
            "answer_metrics": {"citation_validity": 1.0, "abstention_accuracy": 0.0},
        },
    ]

    aggregated = _aggregate_question_results(results)

    assert aggregated == {
        "recall@5": 1.0,
        "citation_validity": 1.0,
        "abstention_accuracy": 0.5,
        "question_count": 2,
    }


def test_nearest_rank_handles_empty_and_percentiles() -> None:
    assert _nearest_rank([], 0.5) == 0
    assert _nearest_rank([10.0, 20.0, 30.0, 40.0], 0.5) == 20
    assert _nearest_rank([10.0, 20.0, 30.0, 40.0], 0.95) == 40
