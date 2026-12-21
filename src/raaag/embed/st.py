"""Sentence-transformer embedding implementation for the selected model."""

from collections.abc import Sequence
from typing import Any, cast

from raaag.ingest.chunkers.base import TokenSpan


class SentenceTransformerEmbedder:
    """Load the configured sentence-transformer model lazily at construction."""

    def __init__(self, model_id: str = "BAAI/bge-small-en-v1.5") -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

        self.model_id = model_id
        self.model = SentenceTransformer(model_id)
        self.dim = self.model.get_sentence_embedding_dimension()
        if self.dim is None:
            raise ValueError(f"model {model_id!r} does not expose an embedding dimension")

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode document texts to normalized vectors."""
        vectors = self.model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return cast(list[list[float]], vectors.tolist())

    def embed_query(self, text: str) -> list[float]:
        """Encode one query to a normalized vector."""
        return self.embed_documents([text])[0]

    def encode_with_offsets(self, text: str) -> list[TokenSpan]:
        """Tokenize text with the same model tokenizer used by the embedder."""
        tokenizer: Any = self.model.tokenizer
        if not tokenizer.is_fast:
            raise ValueError(f"model {self.model_id!r} requires a fast tokenizer")
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )
        return [TokenSpan(start, end) for start, end in encoded["offset_mapping"]]
