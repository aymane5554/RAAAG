from math import log2

import pytest

from raaag.eval.metrics import (
    answer_metrics,
    deduplicate_locations,
    reciprocal_rank_fusion,
    retrieval_metrics,
)


def test_retrieval_metrics_match_hand_computed_values() -> None:
    a = ("fastapi/a.md", "#a")
    b = ("fastapi/b.md", "#b")
    c = ("fastapi/c.md", "#c")
    d = ("fastapi/d.md", "#d")

    result = retrieval_metrics([a, b, c, d], {b, d}, k=2)

    assert result["recall@2"] == 0.5
    assert result["hit@2"] == 1.0
    assert result["mrr"] == 0.5
    assert result["ndcg@2"] == pytest.approx((1.0 / log2(3.0)) / (1.0 + 1.0 / log2(3.0)))


def test_retrieval_metrics_deduplicate_locations_before_scoring() -> None:
    a = ("fastapi/a.md", "#a")
    b = ("fastapi/b.md", "#b")

    assert deduplicate_locations([a, a, b]) == [a, b]
    assert retrieval_metrics([a, a, b], {b}, k=2)["mrr"] == 0.5


def test_retrieval_metrics_reject_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="k must be positive"):
        retrieval_metrics([], {("fastapi/a.md", "#a")}, k=0)
    with pytest.raises(ValueError, match="at least one gold"):
        retrieval_metrics([], set())


def test_answer_metrics_check_citations_and_abstention() -> None:
    gold = ("fastapi/a.md", "#a")
    supplied = ("fastapi/b.md", "#b")
    metrics = answer_metrics(
        [gold, supplied],
        {gold},
        {gold},
        answerable=True,
        insufficient_evidence=False,
    )

    assert metrics == {
        "citation_accuracy": 0.5,
        "citation_validity": 0.5,
        "abstention_accuracy": 1.0,
    }


def test_reciprocal_rank_fusion_combines_lists_deterministically() -> None:
    a = ("fastapi/a.md", "#a")
    b = ("fastapi/b.md", "#b")
    c = ("fastapi/c.md", "#c")

    fused = reciprocal_rank_fusion([[a, b], [b, c]])

    assert [location for location, _ in fused] == [b, a, c]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


def test_retrieval_metrics_handle_missing_gold_and_unanswerable_abstention() -> None:
    a = ("fastapi/a.md", "#a")
    b = ("fastapi/b.md", "#b")

    miss = retrieval_metrics([a], {b}, k=5)
    assert miss == {"recall@5": 0.0, "hit@5": 0.0, "mrr": 0.0, "ndcg@5": 0.0}

    abstained = answer_metrics(
        [],
        {a},
        set(),
        answerable=False,
        insufficient_evidence=True,
    )
    assert abstained["abstention_accuracy"] == 1.0
    assert abstained["citation_validity"] == 1.0

    wrongly_answered = answer_metrics(
        [a],
        {a},
        set(),
        answerable=False,
        insufficient_evidence=False,
    )
    assert wrongly_answered["abstention_accuracy"] == 0.0
    assert wrongly_answered["citation_accuracy"] == 0.0
