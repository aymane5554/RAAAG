"""Document ingestion status transitions."""

from raaag.db.models import Document

ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "uploaded": frozenset({"extracting", "failed"}),
    "extracting": frozenset({"chunking", "failed"}),
    "chunking": frozenset({"embedding", "failed"}),
    "embedding": frozenset({"indexed", "failed"}),
    "indexed": frozenset(),
    "failed": frozenset(),
}


def transition(document: Document, next_status: str) -> None:
    """Advance a document one step or raise for an invalid transition."""
    if next_status not in ALLOWED_TRANSITIONS.get(document.status, frozenset()):
        raise ValueError(f"invalid document status transition: {document.status} -> {next_status}")
    document.status = next_status


def start_new_attempt(document: Document) -> None:
    """Reset an existing terminal document for a new ingestion attempt."""
    if document.status not in {"indexed", "failed"}:
        raise ValueError(f"cannot restart ingestion from status {document.status}")
    document.status = "uploaded"
    document.error = None
