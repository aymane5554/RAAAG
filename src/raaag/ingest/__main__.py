"""Run ingestion for one Markdown document from the command line."""

import argparse
from pathlib import Path
from urllib.parse import quote

from raaag.db.session import create_session_factory
from raaag.embed.st import SentenceTransformerEmbedder
from raaag.ingest.chunkers.fixed_size import FixedSizeChunker
from raaag.ingest.pipeline import DEFAULT_SOURCE_REVISION, IngestionPipeline


def main() -> None:
    """Parse arguments and ingest a selected Markdown file."""
    parser = argparse.ArgumentParser(description="Ingest one Markdown document")
    parser.add_argument("path", type=Path)
    parser.add_argument("--source-revision", default=DEFAULT_SOURCE_REVISION)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=32)
    arguments = parser.parse_args()
    path = arguments.path.resolve()
    if path.suffix.lower() != ".md" or not path.is_file():
        parser.error("path must be an existing Markdown file")

    corpus_root = Path("data/corpus").resolve()
    source_url: str | None = None
    if path.is_relative_to(corpus_root):
        source_path = path.relative_to(corpus_root).as_posix()
        if source_path.startswith("fastapi/"):
            upstream_path = f"docs/en/docs/tutorial/{source_path.removeprefix('fastapi/')}"
            source_url = (
                "https://github.com/fastapi/fastapi/blob/"
                f"{quote(arguments.source_revision, safe='')}/{quote(upstream_path, safe='/')}"
            )
    else:
        source_path = f"uploads/{path.name}"

    embedder = SentenceTransformerEmbedder()
    chunker = FixedSizeChunker(
        embedder,
        size=arguments.chunk_size,
        overlap=arguments.overlap,
    )
    result = IngestionPipeline(
        create_session_factory(),
        embedder,
        chunker,
        source_revision=arguments.source_revision,
    ).ingest(path, source_path=source_path, source_url=source_url)
    print(f"document_id={result.document_id} status={result.status} chunks={result.chunk_count}")


if __name__ == "__main__":
    main()
