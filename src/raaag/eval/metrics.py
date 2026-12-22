"""Pure retrieval and answer-level evaluation metrics.

Retrieval metrics operate on ranked, deduplicated ``(source_path, section_anchor)``
locations rather than chunk IDs so scores remain comparable across chunkers.
Use ``deduplicate_locations`` to keep the first occurrence of each location.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import log2

type Location = tuple[str, str]


def deduplicate_locations(ranked: Sequence[Location]) -> list[Location]:
    """Keep the first occurrence of each canonical source location."""
    unique: list[Location] = []
    seen: set[Location] = set()
    for location in ranked:
        if location not in seen:
            seen.add(location)
            unique.append(location)
    return unique


def retrieval_metrics(
    ranked: Sequence[Location],
    gold: set[Location],
    *,
    k: int = 5,
) -> dict[str, float]:
    """Compute recall@K, hit@K, MRR, and binary nDCG@K."""
    if k < 1:
        raise ValueError("k must be positive")
    if not gold:
        raise ValueError("retrieval metrics require at least one gold location")
    unique = deduplicate_locations(ranked)
    top_k = unique[:k]
    first_gold_rank = next(
        (rank for rank, location in enumerate(unique, start=1) if location in gold),
        None,
    )
    dcg = sum(
        1.0 / log2(rank + 1) for rank, location in enumerate(top_k, start=1) if location in gold
    )
    ideal_relevant = min(len(gold), k)
    idcg = sum(1.0 / log2(rank + 1) for rank in range(1, ideal_relevant + 1))
    return {
        f"recall@{k}": len(set(top_k) & gold) / len(gold),
        f"hit@{k}": float(bool(set(top_k) & gold)),
        "mrr": 0.0 if first_gold_rank is None else 1.0 / first_gold_rank,
        f"ndcg@{k}": 0.0 if idcg == 0.0 else dcg / idcg,
    }


def answer_metrics(
    citations: Sequence[Location],
    supplied_sources: set[Location],
    gold: set[Location],
    *,
    answerable: bool,
    insufficient_evidence: bool,
) -> dict[str, float]:
    """Compute citation accuracy/validity and deterministic abstention accuracy."""
    citation_accuracy = (
        sum(location in gold for location in citations) / len(citations) if citations else 1.0
    )
    citation_validity = (
        sum(location in supplied_sources for location in citations) / len(citations)
        if citations
        else 1.0
    )
    predicted_answerable = not insufficient_evidence
    return {
        "citation_accuracy": citation_accuracy,
        "citation_validity": citation_validity,
        "abstention_accuracy": float(predicted_answerable == answerable),
    }


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Location]],
    *,
    k: int = 60,
) -> list[tuple[Location, float]]:
    """Combine ranked location lists using reciprocal rank fusion."""
    if k < 1:
        raise ValueError("RRF constant must be positive")
    scores: dict[Location, float] = {}
    first_seen: list[Location] = []
    for ranking in rankings:
        for rank, location in enumerate(deduplicate_locations(ranking), start=1):
            if location not in scores:
                scores[location] = 0.0
                first_seen.append(location)
            scores[location] += 1.0 / (k + rank)
    order = {location: index for index, location in enumerate(first_seen)}
    return sorted(scores.items(), key=lambda item: (-item[1], order[item[0]]))


def mean_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    """Average matching metric keys across nonempty per-question rows."""
    if not rows:
        return {}
    keys = rows[0].keys()
    return {key: sum(row[key] for row in rows) / len(rows) for key in keys}
