"""Cross-encoder reranking and deterministic test fake."""

from collections.abc import Mapping, Sequence
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from raaag.db.models import Chunk, Document
from raaag.retrieve.base import Hit

DEFAULT_RERANKER_MODEL = "cross-encoder/ettin-reranker-68m-v1"


class FakeReranker:
    """Order candidate hits by a supplied chunk-ID score map for offline tests."""

    def __init__(self, scores: Mapping[int, float]) -> None:
        self.scores = dict(scores)

    def rerank(self, query: str, hits: Sequence[Hit], top_n: int) -> list[Hit]:
        """Return up to `top_n` hits sorted by descending mapped score, then `chunk_id`."""
        del query
        if top_n < 1:
            raise ValueError("top_n must be positive")
        ranked = sorted(
            hits,
            key=lambda hit: (-self.scores.get(hit.chunk_id, float("-inf")), hit.chunk_id),
        )
        return [
            Hit(
                chunk_id=hit.chunk_id,
                doc_id=hit.doc_id,
                source_path=hit.source_path,
                section_anchor=hit.section_anchor,
                score=float(self.scores.get(hit.chunk_id, float("-inf"))),
                source="rerank",
            )
            for hit in ranked[:top_n]
        ]


class CrossEncoderReranker:
    """Rerank candidate chunks using a sentence-transformers cross-encoder."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        model_id: str = DEFAULT_RERANKER_MODEL,
    ) -> None:
        from sentence_transformers import CrossEncoder

        self.session_factory = session_factory
        self.model_id = model_id
        self.model: Any = CrossEncoder(model_id)

    def rerank(self, query: str, hits: Sequence[Hit], top_n: int) -> list[Hit]:
        """Score `(query, chunk_content)` pairs and return the top `top_n` hits."""
        if top_n < 1:
            raise ValueError("top_n must be positive")
        if not hits:
            return []

        hit_ids = [hit.chunk_id for hit in hits]
        with self.session_factory() as session:
            rows = session.execute(
                select(Chunk.id, Chunk.content)
                .join(Document, Document.id == Chunk.document_id)
                .where(Chunk.id.in_(hit_ids), Document.status == "indexed")
            )
            content_by_id = {row.id: row.content for row in rows}

        available = [hit for hit in hits if hit.chunk_id in content_by_id]
        if not available:
            return []

        pairs = [(query, content_by_id[hit.chunk_id]) for hit in available]
        raw_scores = self.model.predict(pairs, show_progress_bar=False)
        scored = [(hit, float(score)) for hit, score in zip(available, raw_scores, strict=True)]
        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return [
            Hit(
                chunk_id=hit.chunk_id,
                doc_id=hit.doc_id,
                source_path=hit.source_path,
                section_anchor=hit.section_anchor,
                score=score,
                source="rerank",
            )
            for hit, score in scored[:top_n]
        ]
