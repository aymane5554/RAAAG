# Decisions

Record significant model and library choices here, including the decision
date, alternatives considered, and rationale.

## 2026-12-19: Initial RAG models and LLM provider

- **Embedding model:** `BAAI/bge-small-en-v1.5` (MIT; 384 dimensions).
  Chosen as a lightweight English embedding baseline that can run locally.
  Alternative considered: `Qwen/Qwen3-Embedding-0.6B` (Apache-2.0), a larger
  model that may offer stronger retrieval quality at higher compute cost.
- **Reranker:** `cross-encoder/ettin-reranker-68m-v1` (Apache-2.0).
  Chosen as a lightweight English cross-encoder for reranking retrieved chunks.
  Alternative considered: `Qwen/Qwen3-Reranker-0.6B` (Apache-2.0), a larger
  reranker with higher expected inference cost.
- **LLM provider/model:** OpenRouter with
  `nvidia/nemotron-3.5-lightning:free`. Chosen for a hosted, no-per-token-cost
  demo without requiring local LLM hardware. Alternative considered: running
  a quantized `Qwen3-4B` locally with Ollama.
- **Operational caveat:** OpenRouter free-model availability, capacity, and
  rate limits can change. Keep the model ID configurable, handle provider
  errors/rate limits, and verify structured-output behavior. This choice is
  for the demo, not a guarantee of production availability.
- **Evaluation caveat:** These are initial choices, not claims of measured
  performance on the FastAPI documentation corpus. Compare them on the
  development golden set before treating them as optimal.

References:
[BGE-small model card](https://huggingface.co/BAAI/bge-small-en-v1.5) ·
[Ettin 68M model card](https://huggingface.co/cross-encoder/ettin-reranker-68m-v1) ·
[OpenRouter free-model limits](https://openrouter.ai/docs/api_reference/limits)

## 2026-12-21: Initial pgvector HNSW settings

- **Index settings:** HNSW `m=16`, `ef_construction=64`; query-time
  `ef_search=40` by default and configurable per retriever. These are starting
  settings for the baseline, not measured or tuned values. Use the exact-scan
  comparison script to measure ANN recall and latency before changing them.

## 2026-12-22: Disable OpenRouter reasoning tokens for structured JSON answers

- **Setting:** `OpenRouterLLMClient` sends `"reasoning": {"enabled": false}`
  by default (configurable via `disable_reasoning`).
- **Rationale:** On `nvidia/nemotron-3.5-lightning:free`, a probe `"Say hello."`
  prompt consumed 210 of 232 completion tokens on reasoning. Under RAG context
  and `max_tokens=512`, reasoning exhausted the output budget and caused
  OpenRouter to return `content: null`. Disabling reasoning yielded
  `reasoning_tokens: 0` and clean JSON responses within the budget.
- **Alternative considered:** Raising `max_tokens` to allow reasoning plus JSON
  output, which increases latency and token usage for baseline evaluation.
- **Prompt note:** `SYSTEM_PROMPT` explicitly shows the required citation item
  shape (`[{"tag": "S1"}]`) because the initial run emitted an invalid item
  shape that triggered `CitationError`.

## 2026-12-22: BM25-only lexical retrieval via ParadeDB `pg_search`

- **Scope:** For P2-1, implement BM25 retrieval only and omit PostgreSQL's
  built-in `ts_rank`. Per the PostgreSQL full-text search documentation,
  `ts_rank` scores documents based on how frequently matching lexemes appear
  inside each document and does not account for global document frequency (IDF)
  across the corpus.
- **Implementation choice:** ParadeDB `pg_search` via the pinned Docker image
  `paradedb/paradedb:0.28.2-pg16` (replacing `pgvector/pgvector:pg16` in
  `docker-compose.yml` and `.github/workflows/ci.yml`). The image bundles both
  `pgvector` and `pg_search` with zero custom Dockerfile build.
- **Alternatives considered:**
  - *Own Okapi BM25 over Postgres `tsv` postings:* No new extension, image, or
    license change, and pure-function testability, but requires maintaining
    custom IDF/length-norm queries or SQL.
  - *Timescale `pg_textsearch`:* Permissive PostgreSQL license, but no
    official standalone prebuilt Docker image; requires compiling from source
    in a custom Dockerfile for local dev and CI.
  - *Python in-memory BM25 (e.g., `rank-bm25`):* Adds a Python dependency and
    moves lexical indexing out of Postgres.
- **License caveat:** ParadeDB Community Edition (`pg_search`) is licensed
  under AGPL-3.0 (PostgreSQL and `pgvector` remain under the PostgreSQL
  License). Acceptable for this local/self-hosted project; revisit before
  offering a managed database service.
- **Index/query caveat:** Keep the existing `chunks.tsv` column and GIN index
  untouched for schema compatibility; add a `pg_search` V2 index
  (`USING paradedb (id, content)`) on `chunks` via Alembic migration
  (`0002_chunks_bm25_index`). ParadeDB `0.28.2` deprecates `USING bm25` in
  favor of `USING paradedb`. Query via `chunks.content ||| :query` and rank by
  `pdb.score(chunks.id) DESC`. `docker-compose.yml` explicitly sets
  `shared_preload_libraries=pg_search,pg_cron,pg_stat_statements` so both
  fresh volumes and volumes upgraded from `pgvector/pgvector:pg16` load
  `pg_search` on startup.

References:
[PostgreSQL `ts_rank` docs](https://www.postgresql.org/docs/current/textsearch-controls.html#TEXTSEARCH-RANKING) ·
[ParadeDB Docker Hub](https://hub.docker.com/r/paradedb/paradedb) ·
[ParadeDB `pg_search` repo](https://github.com/paradedb/paradedb)
