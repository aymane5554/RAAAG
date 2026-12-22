"""Deterministic result fusion for hybrid retrieval."""

from collections.abc import Sequence

from raaag.retrieve.base import Hit


def rrf_fuse(
    ranked_lists: Sequence[Sequence[Hit]],
    *,
    k: int = 60,
    top_n: int | None = None,
) -> list[Hit]:
    """Fuse ranked hit lists with Reciprocal Rank Fusion.

    Each unique chunk receives ``sum(1 / (k + rank))`` across lists using
    1-based ranks. Duplicate ``chunk_id`` entries within a single input list
    count only at their first occurrence. Ties break deterministically by
    ascending ``chunk_id``.
    """
    if k < 1:
        raise ValueError("rrf k must be positive")
    if top_n is not None and top_n < 1:
        raise ValueError("top_n must be positive")

    scores: dict[int, float] = {}
    representatives: dict[int, Hit] = {}
    for ranked in ranked_lists:
        seen_in_list: set[int] = set()
        rank = 0
        for hit in ranked:
            if hit.chunk_id in seen_in_list:
                continue
            seen_in_list.add(hit.chunk_id)
            rank += 1
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
            representatives.setdefault(hit.chunk_id, hit)

    ordered_ids = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    if top_n is not None:
        ordered_ids = ordered_ids[:top_n]
    return [
        Hit(
            chunk_id=chunk_id,
            doc_id=representatives[chunk_id].doc_id,
            source_path=representatives[chunk_id].source_path,
            section_anchor=representatives[chunk_id].section_anchor,
            score=scores[chunk_id],
            source="fused",
        )
        for chunk_id in ordered_ids
    ]
