# Architecture

RAAAG is an evidence-first documentation QA system organized around narrow, protocol-typed stages in `src/raaag/` so each stage can be swapped via `PipelineConfig` and tested offline with deterministic fakes.

## End-to-end Pipeline

```mermaid
flowchart TB
    subgraph Ingest["Ingestion (CLI / FastAPI Background Task)"]
        MD["Markdown files (data/corpus/fastapi/)"] --> EX["extract.py: front matter, headings, anchors"]
        EX --> CH["chunkers/fixed_size.py: per-section token chunks"]
        CH --> EM["embed/st.py: BAAI/bge-small-en-v1.5 (384-d)"]
        EM --> TX["Single DB transaction: sections, chunks, tsv, embeddings"]
    end

    subgraph Storage["PostgreSQL 16 (paradedb/paradedb:0.28.2-pg16)"]
        DOC["documents (status state machine)"]
        SEC["sections (document_id, section_anchor)"]
        CHK["chunks (content, tsv GIN, ix_chunks_bm25)"]
        VEC["chunk_embeddings_<slug> (vector(384), HNSW)"]
        LOG["retrieval_logs (stage, chunk_ids, scores, latency_ms, tokens)"]
        EVAL["eval_runs (metrics, per_question, config, git_sha)"]
    end

    TX --> DOC
    TX --> SEC
    TX --> CHK
    TX --> VEC

    subgraph Query["Retrieval & Generation (eval/run.py)"]
        Q["Question"] --> DR["DenseRetriever (pgvector cosine, top-30)"]
        Q --> BR["BM25Retriever (pg_search |||, top-30)"]
        VEC --> DR
        CHK --> BR
        DR --> RRF["rrf_fuse (k=60, deterministic ties)"]
        BR --> RRF
        RRF --> RR["CrossEncoderReranker (ettin-reranker-68m-v1, top-5)"]
        RR --> CTX["prompt.py: dedupe, token budget, <untrusted_source> escaping"]
        CTX --> GEN["llm.py: OpenRouter JSON completion + 429 backoff"]
        GEN --> VAL["cite.py: strict tag -> (source_path, section_anchor) validation"]
    end

    Query --> LOG
```

## Module Layout

| Package | Responsibility | Key types / entry points |
|---|---|---|
| `src/raaag/config.py` | Safe YAML-loaded, strict Pydantic configuration | `PipelineConfig`, `load_pipeline_config` |
| `src/raaag/db/` | SQLAlchemy 2.0 models, session factory, dynamic vector tables | `Document`, `Section`, `Chunk`, `RetrievalLog`, `EvalRun`, `ensure_embedding_table` |
| `src/raaag/ingest/` | Untrusted Markdown parsing, section-scoped chunking, atomic ingestion state machine | `parse_markdown_file`, `FixedSizeChunker`, `IngestionPipeline` |
| `src/raaag/embed/` | Embedding protocol, `sentence-transformers` implementation, deterministic fake | `Embedder`, `SentenceTransformerEmbedder`, `FakeEmbedder` |
| `src/raaag/retrieve/` | Retrieval, fusion, and reranking stages | `Hit`, `DenseRetriever`, `BM25Retriever`, `rrf_fuse`, `HybridRetriever`, `CrossEncoderReranker`, `FakeReranker` |
| `src/raaag/generate/` | Delimited context builder, OpenRouter client, strict citation validator | `build_context`, `OpenRouterLLMClient`, `FakeLLMClient`, `generate_answer`, `CitationError` |
| `src/raaag/eval/` | Golden-set schema/validator, pure metrics, runner, comparison, CI gate | `validate`, `metrics`, `run`, `compare`, `gate` |
| `src/raaag/api/` | FastAPI HTTP service (OpenAPI committed at `docs/openapi.json`) | `POST /documents`, `GET /documents/{id}/status`, `POST /ask` |
| `src/raaag/telemetry.py` | Per-stage timing context manager persisting rows to `retrieval_logs` | `timed` |

> `POST /ask` in `src/raaag/api/main.py` shares `build_retriever` and `retrieval_trace` (`src/raaag/retrieve/factory.py`) with `raaag.eval.run`, defaulting to `configs/hybrid.yaml` (overridable via `PIPELINE_CONFIG`). The retriever instance is cached across requests so the reranker loads once.

## Data Model & Atomicity

Migrations live in `migrations/versions/`:
- `0001_initial_schema`: creates `vector` extension and core tables (`documents`, `sections`, `chunks`, `retrieval_logs`, `eval_runs`).
- `0002_chunks_bm25_index`: creates `pg_search` extension and `ix_chunks_bm25` using ParadeDB V2 (`USING paradedb (id, content)`).
- Embedding tables (`chunk_embeddings_<slug>`) are created per model by `db/embeddings_tables.py::ensure_embedding_table` because `pgvector` columns require a fixed dimension.

Ingestion state machine (`src/raaag/ingest/status.py`):
- Forward-only transitions: `uploaded → extracting → chunking → embedding → indexed`, or `→ failed` from any state with `error` recorded.
- Idempotent by `(source_path, sha256)`: unchanged indexed documents are skipped; changed content replaces prior sections/chunks/embeddings.
- All section, chunk, and embedding rows for a document are written in **one transaction**, and `status` becomes `indexed` only on commit. Every retrieval query filters to `documents.status = 'indexed'`.

## Retrieval & Citation Guarantees

- **Section-level grounding:** Every chunk links to a canonical `(source_path, section_anchor)` and commit-pinned GitHub URL. Evaluation deduplicates retrieved chunks to unique source locations before computing `recall@K`, `hit@K`, `mrr`, and `ndcg@K`.
- **BM25 lexical retrieval:** Uses ParadeDB `pg_search` V2 (`chunks.content ||| :query`, ordered by `pdb.score(chunks.id) DESC, chunks.id`). Blank queries short-circuit to `[]`.
- **Hybrid RRF fusion:** Pure, side-effect-free `rrf_fuse` sums `1 / (k + rank)` (`k=60`, 1-based ranks), deduplicates repeated `chunk_id`s within each input list, and breaks ties by ascending `chunk_id`.
- **Reranking:** `CrossEncoderReranker` loads candidate chunk texts from Postgres (filtering `status='indexed'`), scores `(query, content)` pairs with `cross-encoder/ettin-reranker-68m-v1`, and returns top `k` (`5` in `configs/hybrid.yaml`).
- **Untrusted evidence handling:** `build_context` wraps each chunk in `<untrusted_source tag="S#">...</untrusted_source>`, neutralizes embedded `<untrusted_source>` / `</untrusted_source>` tags to prevent delimiter breakouts, deduplicates overlapping byte spans within the same section, and enforces `context_token_budget`.
- **Strict citation validation:** `generate_answer` retries malformed JSON once, then validates that every citation item has exactly `{"tag": "..."}`, resolves to a supplied source tag, and that non-abstaining answers cite at least one source. Any violation raises `CitationError` rather than silently dropping bad tags.

## Evaluation & CI

- `tests/unit` and `tests/property` run fully offline via `make check` (`ruff check`, `ruff format --check`, `mypy --strict src`, `pytest`).
- `tests/integration` runs against the `paradedb/paradedb:0.28.2-pg16` Docker service container (`pgvector` + `pg_search`).
- `python -m raaag.eval.gate --baseline eval/baseline.json` verifies `recall@5` and `citation_validity` stay within `tolerance` (`0.03`) of the committed baseline.
