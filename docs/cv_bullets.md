# CV Bullets (Measured Facts Only)

All numbers below come directly from the committed evaluation reports in
[`docs/results/`](results/) and the current test suite. No unmeasured claims
are included.

- Built an evidence-first RAG pipeline in Python (FastAPI, SQLAlchemy 2.0,
  Alembic, PostgreSQL 16 + `pgvector` + ParadeDB `pg_search`) without
  orchestration frameworks, indexing a commit-pinned snapshot of 51 FastAPI
  documentation Markdown files with atomic, idempotent ingestion and
  section-level provenance.
- Implemented hybrid retrieval combining `pgvector` HNSW dense search
  (`BAAI/bge-small-en-v1.5`, top-30), ParadeDB BM25 lexical search (top-30),
  Reciprocal Rank Fusion (`k=60`), and `cross-encoder/ettin-reranker-68m-v1`
  reranking (top-5), improving `dev` (39 questions) `recall@5` from `0.8378`
  to `0.9054` (`+0.0676`), `mrr` from `0.4523` to `0.6811` (`+0.2288`), and
  `ndcg@5` from `0.5488` to `0.7347` (`+0.1859`) over the dense-only baseline
  (CPU reranking latency moved p50 from `1689 ms` to `10818 ms`).
- Evaluated the final hybrid configuration once on a 13-question `heldout`
  split, achieving `recall@5 = 0.9091`, `hit@5 = 0.9091`, `mrr = 0.6364`,
  `ndcg@5 = 0.6966`, `citation_validity = 1.0000`, and
  `abstention_accuracy = 0.9231` (1 of 2 unanswerable questions missed; p50
  latency `9997 ms`).
- Enforced strict citation validation (`[S#]` tags mapped to canonical
  `(source_path, section_anchor)` locations, hard-failing on unknown or
  missing tags) and `<untrusted_source>` delimiter escaping against prompt
  injection, maintaining `1.0000` `citation_validity` across all three
  evaluated runs (`citation_accuracy`: `0.4239` baseline `dev`, `0.4154`
  hybrid `dev`, `0.3577` hybrid `heldout`).
- Added automated verification with `ruff`, `mypy --strict`, 71 offline
  unit/property tests (Hypothesis for chunking and RRF invariants,
  prompt-injection tests, retry tests), 9 ParadeDB integration tests, and a CI
  regression gate checking `recall@5` and `citation_validity` against
  [`eval/baseline.json`](../eval/baseline.json).

## Source Reports

- Baseline `dev`: [`docs/results/20261222T104404Z-f6567f3a.md`](results/20261222T104404Z-f6567f3a.md)
- Hybrid `dev`: [`docs/results/20261223T101733Z-9c2516d4.md`](results/20261223T101733Z-9c2516d4.md)
- Hybrid `heldout`: [`docs/results/20261225T102716Z-e64c28a1.md`](results/20261225T102716Z-e64c28a1.md)
