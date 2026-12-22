"""Property tests for Reciprocal Rank Fusion."""

from hypothesis import given
from hypothesis import strategies as st

from raaag.retrieve.base import Hit
from raaag.retrieve.fusion import rrf_fuse


def _hit(chunk_id: int, score: float = 1.0, source: str = "dense") -> Hit:
    return Hit(
        chunk_id=chunk_id,
        doc_id=chunk_id,
        source_path=f"fastapi/doc_{chunk_id}.md",
        section_anchor=f"#s{chunk_id}",
        score=score,
        source=source,
    )


_chunk_id_lists = st.lists(
    st.lists(st.integers(min_value=1, max_value=30), max_size=12, unique=True),
    max_size=5,
)


@given(id_lists=_chunk_id_lists, k=st.integers(min_value=1, max_value=100))
def test_rrf_output_has_unique_ids_positive_sorted_scores(
    id_lists: list[list[int]], k: int
) -> None:
    ranked_lists = [[_hit(cid) for cid in ids] for ids in id_lists]
    fused = rrf_fuse(ranked_lists, k=k)

    all_ids = {cid for ids in id_lists for cid in ids}
    assert {hit.chunk_id for hit in fused} == all_ids
    assert len(fused) == len(all_ids)
    assert all(hit.score > 0.0 for hit in fused)
    assert all(hit.source == "fused" for hit in fused)
    assert all(left.score >= right.score for left, right in zip(fused, fused[1:], strict=False))
    for left, right in zip(fused, fused[1:], strict=False):
        if left.score == right.score:
            assert left.chunk_id < right.chunk_id


@given(id_lists=_chunk_id_lists, k=st.integers(min_value=1, max_value=100))
def test_rrf_is_order_invariant_across_input_lists(id_lists: list[list[int]], k: int) -> None:
    ranked_lists = [[_hit(cid) for cid in ids] for ids in id_lists]
    forward = rrf_fuse(ranked_lists, k=k)
    backward = rrf_fuse(list(reversed(ranked_lists)), k=k)

    assert [hit.chunk_id for hit in forward] == [hit.chunk_id for hit in backward]
    for left, right in zip(forward, backward, strict=True):
        assert abs(left.score - right.score) < 1e-12


@given(
    ids=st.lists(st.integers(min_value=1, max_value=30), min_size=2, max_size=10, unique=True),
    k=st.integers(min_value=1, max_value=100),
)
def test_rrf_score_is_monotone_when_promoting_a_document(ids: list[int], k: int) -> None:
    target = ids[-1]
    promoted = [target, *ids[:-1]]
    baseline_score = {
        hit.chunk_id: hit.score for hit in rrf_fuse([[_hit(cid) for cid in ids]], k=k)
    }
    promoted_score = {
        hit.chunk_id: hit.score for hit in rrf_fuse([[_hit(cid) for cid in promoted]], k=k)
    }

    assert promoted_score[target] > baseline_score[target]


def test_rrf_handles_empty_lists_and_within_list_duplicates() -> None:
    assert rrf_fuse([]) == []
    assert rrf_fuse([[], []]) == []

    deduped = rrf_fuse([[_hit(1), _hit(1), _hit(2)]], k=60)
    single = rrf_fuse([[_hit(1), _hit(2)]], k=60)
    assert deduped == single
