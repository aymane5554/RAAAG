"""Hybrid retrieval combining multiple retrievers with RRF and optional reranking."""

from collections.abc import Sequence

from raaag.retrieve.base import Hit, Reranker, Retriever
from raaag.retrieve.fusion import rrf_fuse


class HybridRetriever:
    """Fuse candidate lists from multiple retrievers with RRF and optional reranking."""

    def __init__(
        self,
        retrievers: Sequence[Retriever],
        *,
        candidate_k: int = 30,
        rrf_k: int = 60,
        reranker: Reranker | None = None,
    ) -> None:
        if not retrievers:
            raise ValueError("HybridRetriever requires at least one retriever")
        if candidate_k < 1:
            raise ValueError("candidate_k must be positive")
        if rrf_k < 1:
            raise ValueError("rrf_k must be positive")
        self.retrievers = tuple(retrievers)
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.reranker = reranker

    def retrieve(self, query: str, k: int) -> list[Hit]:
        """Retrieve candidates from each sub-retriever, fuse with RRF, and optionally rerank."""
        if k < 1:
            raise ValueError("k must be positive")
        fetch_k = max(self.candidate_k, k)
        ranked_lists = [retriever.retrieve(query, fetch_k) for retriever in self.retrievers]
        fused_limit = fetch_k if self.reranker is not None else k
        fused = rrf_fuse(ranked_lists, k=self.rrf_k, top_n=fused_limit)
        if self.reranker is None:
            return fused[:k]
        return self.reranker.rerank(query, fused, top_n=k)
