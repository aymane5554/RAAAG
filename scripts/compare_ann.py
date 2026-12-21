"""Compare exact dense scan and HNSW results for one query."""

import argparse
from time import perf_counter

from raaag.db.session import create_session_factory
from raaag.embed.st import SentenceTransformerEmbedder
from raaag.retrieve.dense import DenseRetriever


def main() -> None:
    """Run exact and HNSW retrieval and print overlap and latency."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--ef-search", type=int, default=40)
    arguments = parser.parse_args()

    embedder = SentenceTransformerEmbedder()
    session_factory = create_session_factory()
    exact = DenseRetriever(session_factory, embedder, exact=True, ef_search=arguments.ef_search)
    ann = DenseRetriever(session_factory, embedder, exact=False, ef_search=arguments.ef_search)

    started = perf_counter()
    exact_hits = exact.retrieve(arguments.query, arguments.k)
    exact_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    ann_hits = ann.retrieve(arguments.query, arguments.k)
    ann_ms = (perf_counter() - started) * 1000

    exact_ids = {hit.chunk_id for hit in exact_hits}
    ann_ids = {hit.chunk_id for hit in ann_hits}
    recall = len(exact_ids & ann_ids) / len(exact_ids) if exact_ids else 1.0
    print(f"exact_count={len(exact_hits)} exact_ms={exact_ms:.2f}")
    print(f"hnsw_count={len(ann_hits)} hnsw_ms={ann_ms:.2f} ann_recall={recall:.4f}")


if __name__ == "__main__":
    main()
