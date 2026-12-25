# PLAN.md: Evidence-First RAG

Audience: AI coding agents (and the human owner). Read this whole file before touching code.

## 0. How to use this file

1. Work on **one task at a time**, in the order given unless a task lists no dependencies.
2. Before starting a task: read its **Depends on**, **Spec**, and **Done when** sections.
3. After finishing: tick its checkbox, run `make check`, and commit with message `P<phase>-<n>: <summary>`.
4. If a task says **HUMAN**, stop and ask the owner. Do not guess, invent, or fill in.
5. If the spec is ambiguous or contradicts the code, **stop and ask**. Don't silently choose.
6. Keep this file current: if you change a design decision, update the relevant section in the same commit.

## 1. Project in one paragraph

A document QA system over technical documentation. The initial corpus is a selected set of Markdown documents from the official [FastAPI repository](https://github.com/fastapi/fastapi), pinned to a recorded Git revision. Users (a single owner for now) ask questions and get answers with **section-level citations validated in code**. The point of the project is not the app: it is a **measured retrieval pipeline**. Every stage (chunking, dense, lexical, fusion, rerank, query handling) is a swappable, config-driven component evaluated against a hand-labeled golden set, with results committed to the repo.

## 2. Hard rules (violating any of these is a bug)

### Must
- **Section-level gold labels.** Evaluation compares against canonical `(source path, section anchor)` locations, never chunk IDs (chunk IDs change with chunking strategy).
- **Citations are validated.** The model cites source *tags* (`[S1]`); code maps tags to a source path and section URL. Any citation outside the supplied set is a hard failure that is logged and surfaced, never silently dropped.
- **Config-driven ablations.** Chunker, embedder, retriever, fusion, reranker, generator are selected via a config object. No code edits to switch variants.
- **Determinism in tests.** Unit/integration tests never call the network or download models. Use the fakes in section 6.
- **Idempotent ingestion.** Same source path and content hash → no duplicate; changed content at that path replaces the prior indexed version. A document is searchable only in status `indexed`.
- **Type hints everywhere; `mypy --strict` passes** on `src/`.
- **Secrets only via env vars.** Never commit keys. Provide `.env.example`.

### Must not
- **Never fabricate** golden-set questions, gold sections, reference answers, benchmark numbers, or CV claims. Those are HUMAN-owned or must come from an actual run.
- **Never edit `eval/baseline.json` or the frozen golden subset** to make CI pass. Baseline updates require an explicit `--update-baseline` flag and owner review.
- Do not add LangChain / LlamaIndex / Haystack. Build the pipeline directly.
- Do not add Celery, Redis, MinIO, Kubernetes, a frontend framework, or multi-tenancy. They are out of scope (section 12).
- Do not pick an embedding or reranker model from memory. Check the current leaderboard/model card first and record the choice and date in `docs/decisions.md`.
- Do not tune hyperparameters on the held-out split.
- Do not widen scope. If you think something is missing, add it to `docs/ideas.md`, not to the codebase.

## 3. Stack (decided)

| Concern | Choice |
|---|---|
| Language | Python 3.12+ |
| Package/tooling | `uv`, `ruff` (lint + format), `mypy --strict`, `pytest`, `hypothesis` |
| API | FastAPI + Pydantic v2 |
| DB | PostgreSQL + `pgvector` (use the `pgvector/pgvector` Docker image, pin a tag) |
| ORM/migrations | SQLAlchemy 2.0 + Alembic |
| Source documents | Selected Markdown files from FastAPI's official repository (`docs/en/docs/`), pinned to a Git commit |
| Document parsing | Native Markdown front matter, headings, anchors, and body text |
| Embeddings | `sentence-transformers` (model: **HUMAN decision**, see P0-3) |
| Reranker | cross-encoder via `sentence-transformers` (model: **HUMAN decision**) |
| LLM | behind an `LLMClient` protocol (provider: **HUMAN decision**) |
| Config | `pydantic-settings` + a typed `PipelineConfig` |
| Local infra | `docker compose` (Postgres + app) |
| CI | GitHub Actions |

Background jobs: **no queue**. Ingestion runs as a FastAPI background task / CLI command driven by a `documents.status` state machine. Revisit only if profiling shows a bottleneck.

## 4. Repository layout

```
.
├── PLAN.md
├── README.md                 # written in P5; results + how to reproduce
├── Makefile
├── pyproject.toml
├── docker-compose.yml
├── .env.example
├── docs/
│   ├── decisions.md          # dated record of model/library choices
│   ├── ideas.md              # parking lot for out-of-scope ideas
│   └── results/              # committed eval reports (md + json)
├── data/
│   ├── corpus/               # selected FastAPI docs snapshot + MANIFEST.md
│   └── golden/
│       ├── golden.jsonl      # HUMAN-authored
│       ├── split.json        # dev / heldout / ci_subset question ids
│       └── README.md         # labeling guidelines
├── migrations/
├── src/rag/
│   ├── config.py             # PipelineConfig, Settings
│   ├── db/                   # models.py, session.py, embeddings_tables.py
│   ├── ingest/               # extract.py, chunkers/, pipeline.py, status.py
│   ├── embed/                # base.py (Protocol), st.py, fake.py
│   ├── retrieve/             # base.py, dense.py, lexical.py, fusion.py, rerank.py, hybrid.py
│   ├── generate/             # llm.py (Protocol + clients), prompt.py, cite.py
│   ├── eval/                 # dataset.py, metrics.py, run.py, report.py, judge.py
│   └── api/                  # main.py, routes/
├── tests/
│   ├── unit/
│   ├── integration/          # needs docker postgres; marker: integration
│   ├── fixtures/             # tiny Markdown docs, tiny golden set
│   └── property/
└── eval/
    └── baseline.json         # committed metrics for the CI regression gate
```

## 5. Conventions

- **One interface per pipeline stage** (section 6). Implementations register in a small registry keyed by the string in `PipelineConfig`.
- Pure functions for scoring/fusion/metrics (no DB, no network) so they are property-testable.
- All timings via a single `timed()` context manager that writes to `retrieval_logs`.
- Structured logging (JSON) with `run_id` on every eval/query.
- No global mutable state. Dependencies passed explicitly.
- Public functions have docstrings stating inputs, outputs, and failure behavior.
- Errors: define `IngestionError`, `RetrievalError`, `CitationError`, `ConfigError`. Never bare `except:`.
- Preserve source paths, heading hierarchy, and section anchors through ingestion; citations link to the matching source file and heading at the recorded Git revision.

## 6. Core interfaces (implement exactly these shapes)

```python
# embed/base.py
class Embedder(Protocol):
    model_id: str
    dim: int
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...

# retrieve/base.py
@dataclass(frozen=True)
class Hit:
    chunk_id: int
    doc_id: int
    source_path: str
    section_anchor: str
    score: float
    source: str            # "dense" | "lexical" | "fused" | "rerank" | ...

class Retriever(Protocol):
    def retrieve(self, query: str, k: int) -> list[Hit]: ...

class Reranker(Protocol):
    def rerank(self, query: str, hits: Sequence[Hit], top_n: int) -> list[Hit]: ...

# ingest/chunkers/base.py
@dataclass(frozen=True)
class DocumentSection:
    source_path: str
    section_anchor: str
    heading_path: Sequence[str]
    content: str
    metadata: dict

@dataclass(frozen=True)
class ChunkSpec:
    content: str
    source_path: str
    section_anchor: str
    heading_path: Sequence[str]
    chunk_index: int
    metadata: dict

class Chunker(Protocol):
    name: str
    def chunk(self, sections: Sequence[DocumentSection]) -> list[ChunkSpec]: ...

# generate/llm.py
class LLMClient(Protocol):
    def complete(self, system: str, user: str, *, max_tokens: int, temperature: float = 0.0) -> LLMResult: ...
    # LLMResult: text, input_tokens, output_tokens, latency_ms
```

### Test fakes (required, in `src/rag/*/fake.py`)
- `FakeEmbedder`: deterministic hash-based vectors (dim 32). Similar strings need not be similar; tests that need semantics use hand-built vectors.
- `FakeLLMClient`: returns scripted responses; supports scripting valid and invalid citations.
- `FakeReranker`: orders by a supplied score map.

## 7. Data model

Alembic migration for the core tables. Embedding tables are created per model by a helper (pgvector columns have fixed dimensions), not by Alembic autogenerate.

```sql
documents(
  id bigserial pk, source_path text unique, source_url text,
  source_revision text, sha256 text,
  status text check (status in
    ('uploaded','extracting','chunking','embedding','indexed','failed')),
  error text null, created_at timestamptz default now()
)

sections(
  id bigserial pk, document_id bigint fk on delete cascade,
  section_anchor text, heading_path text[], content text,
  source_path text, source_url text,
  unique(document_id, section_anchor)
)

chunks(
  id bigserial pk, document_id bigint fk on delete cascade,
  strategy text,              -- chunker name + params hash
  section_id bigint fk references sections(id),
  chunk_index int,
  content text, tsv tsvector, metadata jsonb default '{}'
)
-- GIN index on tsv; btree on (document_id, strategy)

-- created by db/embeddings_tables.py::ensure_embedding_table(slug, dim)
chunk_embeddings_<slug>(
  chunk_id bigint pk fk on delete cascade, embedding vector(<dim>)
)
-- HNSW index; record m, ef_construction in docs/decisions.md

retrieval_logs(
  id bigserial pk, run_id text, query text, config jsonb,
  stage text, chunk_ids bigint[], scores float8[],
  latency_ms int, input_tokens int null, output_tokens int null,
  created_at timestamptz default now()
)

eval_runs(
  id bigserial pk, run_id text unique, config jsonb, split text,
  metrics jsonb, per_question jsonb, git_sha text, created_at timestamptz default now()
)
```

### Ingestion state machine and atomicity
- Transitions only forward: `uploaded → extracting → chunking → embedding → indexed`, or → `failed` from any state (with `error` set).
- All chunk rows and embedding rows for one `(document, strategy, embedder)` are written **in one transaction**, and status moves to `indexed` only after commit. A crash mid-embedding leaves the document non-`indexed` and its partial rows rolled back.
- Retrieval queries must filter to documents with `status = 'indexed'`.
- Re-ingesting the same `sha256` deletes prior rows for that document and rebuilds.

## 8. Evaluation specification

### 8.1 Golden set (HUMAN-authored)
`data/golden/golden.jsonl`, one object per line:

```json
{"id":"q_001","question":"...","gold_locations":[{"path":"content/develop/example.md","anchor":"#getting-started"}],
 "gold_answer":"...","evidence_type":["text"],"difficulty":"easy","answerable":true,
 "qtype":"exact_term|paraphrase|multi_section|table|unanswerable"}
```
`split.json` assigns each id to `dev`, `heldout`, or `ci_subset`. `heldout` is never used for tuning.

Agents may write the **loader, validator and JSON schema** (P0-4) but must not author questions.

### 8.2 Mapping retrieved chunks to source locations
Each chunk belongs to a source document section identified by `(source_path, section_anchor)`. Convert a ranked list of chunks to a ranked list of **unique source locations**, keeping the first occurrence of each location. All retrieval metrics run on that list. Document this in `metrics.py`.

### 8.3 Metrics (pure functions, hand-verified tests required)
Let `gold` be the set of gold `(source_path, section_anchor)` locations and `ranked` the deduplicated location list.

- `recall@K = |gold ∩ ranked[:K]| / |gold|`
- `hit@K = 1 if gold ∩ ranked[:K] ≠ ∅ else 0`
- `MRR = 1 / rank_of_first_gold` (0 if none)
- `nDCG@K` with binary relevance, `DCG = Σ rel_i / log2(i+1)` (1-based `i`)
- `RRF(d) = Σ_r 1 / (k + rank_r(d))`, ranks 1-based, default `k = 60`, configurable
- **Answer-level (deterministic):** `citation_accuracy` = fraction of cited locations that are in `gold_locations`; `citation_validity` = fraction of citations that are in the supplied-source set (must be 1.0); `abstention_accuracy` over `answerable=false` (model said insufficient) and `answerable=true` (model answered).
- **Answer-level (LLM-judged, optional):** faithfulness and relevance via `judge.py`. Report judge/human agreement on the owner's calibration sample; if not available, label results "uncalibrated".

Unanswerable questions are excluded from retrieval metrics and included in abstention metrics.

### 8.4 Run output
`python -m raaag.eval.run --config configs/<name>.yaml --split dev` writes:
- `docs/results/<run_id>.json` (config, git sha, metrics overall, metrics per `qtype`, per-question details, latency p50/p95, tokens)
- `docs/results/<run_id>.md` (human-readable table)
- a row in `eval_runs`

`python -m raaag.eval.compare <run_a> <run_b>` prints per-metric and per-`qtype` deltas.

### 8.5 CI regression gate
- Runs on `ci_subset` over a tiny fixture corpus using a **small local embedder cached in CI** or the fake components where semantics are not needed.
- Fails if `recall@5` or `citation_validity` is below `eval/baseline.json` minus tolerance (default 0.03, configurable).
- Baseline changes only via `--update-baseline` plus owner review.

## 9. Tasks

Legend: `[ ]` todo · `HUMAN` = owner action required · deps in brackets.

### Phase 0: Foundations

- [x] **P0-1 Scaffold** [none]
  - Spec: `pyproject.toml` (uv), ruff, mypy strict, pytest markers (`integration`, `slow`), `Makefile` with `make setup | lint | type | test | integration | check | eval`, `docker-compose.yml` (Postgres+pgvector), `.env.example`.
  - Done when: `make check` runs lint + mypy + unit tests green on an empty package.
- [x] **P0-2 CI** [P0-1]
  - Spec: GitHub Actions running `make check` and integration tests with a Postgres service container.
  - Done when: workflow green on main; badge in README placeholder.
- [x] **P0-3 Model and corpus decisions** HUMAN
  - Corpus source chosen by owner: FastAPI's official repository, `https://github.com/fastapi/fastapi`. Owner uses the full local snapshot of 51 Markdown files from `docs/en/docs/` and confirms applicable usage/redistribution terms before copying.
  - Record the repository URL, pinned commit, complete set of source paths, and usage terms in `data/corpus/MANIFEST.md`. The owner confirmed MIT terms; retain the copyright and permission notice when redistributing. Verify local files against the pinned revision during P1-2.
  - Owner also chooses the embedding model, reranker, and LLM provider. Agent action: check current leaderboard/model cards and summarize 2–3 candidates per slot with size, license, dimension, and CPU feasibility in `docs/decisions.md`. Do not choose for the owner.
- [x] **P0-4 Golden-set tooling** [P0-1]
  - Spec: Pydantic models + JSON schema for the golden format, loader, validator (every `gold_locations` entry must resolve to an ingested source path and section anchor; ids unique; split coverage), CLI `python -m raaag.eval.validate`.
  - Done when: validator passes on a 5-question fixture set and fails with clear messages on malformed ones.
- [x] **P0-5 Golden set v0** HUMAN [P0-3]
  - Owner writes 30 questions across all `qtype`s, ~10% unanswerable, and assigns splits.

### Phase 1: Baseline

- [x] **P1-1 Schema and migrations** [P0-1]
  - Spec: section 7 tables + `ensure_embedding_table`.
  - Done when: `alembic upgrade head` on a clean DB works; integration test creates an embedding table for dim 32 and a dim 384 and inserts/queries a vector.
- [x] **P1-2 Documentation parsing** [P1-1]
  - Spec: ingest all Markdown files in the owner's full local FastAPI corpus snapshot from the pinned repository revision. Parse front matter, headings, heading hierarchy, anchors, and body text into `DocumentSection` records; preserve source path and commit-pinned GitHub URL for citations. Treat Markdown content as untrusted input; do not execute templates, shortcodes, scripts, or embedded code.
  - Done when: tests cover representative Markdown/front matter/headings and malformed input; parsed sections retain stable anchors and source provenance.
- [x] **P1-3 Fixed-size chunker** [P1-2]
  - Spec: token-count chunking (tokenizer = the chosen embedder's), configurable `size`, `overlap`; never produce empty chunks; preserve source path and section anchor on every chunk; do not merge chunks across section boundaries.
  - Done when: property tests: every character belongs to ≥1 chunk, overlap respected, and every chunk resolves to a valid source section.
- [x] **P1-4 Ingestion pipeline + state machine** [P1-1, P1-2, P1-3, embedder]
  - Spec: section 7 atomicity rules; idempotent by source path and content hash; CLI `python -m raaag.ingest <path>` for a selected Markdown file; API `POST /documents` and `GET /documents/{id}/status` using a background task.
  - Done when: **failure-injection test**: `FakeEmbedder` raises on the Nth batch → document ends `failed`, zero chunk/embedding rows remain, retrieval returns nothing from it; re-running succeeds and yields no duplicates.
- [x] **P1-5 Dense retriever** [P1-4]
  - Spec: cosine distance via pgvector, HNSW index, `ef_search` configurable, filter `status='indexed'`. Also implement an **exact scan** mode for ANN recall comparison.
  - Done when: integration test with hand-built vectors returns the expected nearest neighbors; exact vs HNSW comparison script exists.
- [x] **P1-6 Prompt, generation, citation validation** [P1-5]
  - Spec: context builder assigns `[S1..Sn]` tags with source path, heading, source URL, and type; enforces a token budget (drop lowest-ranked, dedupe overlapping chunks); LLM returns JSON `{answer, citations:[{tag}], insufficient_evidence}`; `cite.py` maps tags to validated source locations and raises `CitationError` on unknown tags. Treat retrieved text as untrusted data (delimiters + instruction).
  - Done when: tests with `FakeLLMClient` covering valid citation, unknown tag, no citation on a factual answer, insufficient-evidence response, malformed JSON (retry once, then fail clearly).
- [x] **P1-7 API** [P1-6]
  - Spec: `POST /ask` (question → answer, citations with source path, section anchor, and source URL, retrieval trace id). SSE streaming is optional; do not block on it.
  - Done when: API tests with fakes; OpenAPI schema committed.
- [x] **P1-8 Eval harness + baseline run** [P0-4, P0-5, P1-6]
  - Spec: section 8 (metrics, run, report, compare). Run baseline = fixed-size chunks + dense only on `dev`.
  - Done when: metrics unit tests pass against hand-computed cases; baseline report committed in `docs/results/`; `eval/baseline.json` created from a real run.

### Phase 2: Single Hybrid Retrieval Pipeline

Build **one** production-minded retrieval pipeline on top of the Phase 1 baseline (fixed-size section-scoped chunks + `DenseRetriever`): `DenseRetriever + BM25Retriever → RRF (k=60) → CrossEncoderReranker → generate`. Multi-strategy comparisons and ablations are deferred to `docs/ideas.md`.

- [x] **P2-1 BM25 lexical retrieval** [P1-4]: BM25 retriever using ParadeDB's `pg_search` extension (`paradedb/paradedb:0.28.2-pg16`, V2 `USING paradedb (id, content)` index). `ts_rank` intentionally omitted because Postgres docs confirm it lacks corpus-level IDF. Decision, license caveat, and syntax recorded in `docs/decisions.md`. Standalone BM25 eval skipped in favor of the single hybrid pipeline evaluation in P2-5.
- [x] **P2-2 Hybrid retrieval (RRF)** [P1-5, P2-1]: pure-function `rrf_fuse` (`k=60`, deterministic tie-breaking, property tests for empty lists, deduplication, score positivity/monotonicity, and rank monotonicity) plus `HybridRetriever` combining `DenseRetriever` and `BM25Retriever`.
- [x] **P2-3 Cross-encoder reranker** [P2-2]: `CrossEncoderReranker` using `cross-encoder/ettin-reranker-68m-v1` (candidates top-30 → `top_k`, default `5`, matching `baseline.yaml` and `recall@5`) plus `FakeReranker` for offline tests. Wire `configs/hybrid.yaml` into `eval/run.py`.
- [x] **P2-4 CI regression gate** [P1-8]: section 8.5 (`src/raaag/eval/gate.py` + CI step checking `ci_subset` against `eval/baseline.json` minus tolerance).
- [x] **P2-5 Injection tests & final evaluation** [P1-6, P2-3]: offline prompt-injection tests (8 adversarial document snippets verifying delimiter wrapping and `CitationError` on forged tags), `dev` run of `configs/hybrid.yaml` (`20261223T101733Z-9c2516d4`, `recall@5=0.9054`, `citation_validity=1.0000`, regression gate PASSED), and single `heldout` run (`20261225T102716Z-e64c28a1`, `recall@5=0.9091`, `citation_validity=1.0000`).

**Checkpoint (end of Phase 2): the project is complete enough for the CV.** Only the write-up (Phase 3) remains.

### Phase 3: Write-up

- [x] **P3-1 README** [all]: architecture diagram, reproduce instructions (`make setup && make eval`), results tables copied from committed reports, **limitations section**.
- [x] **P3-2 Docs** [all]: `docs/architecture.md`, finalized `docs/decisions.md`.
- [x] **P3-3 CV bullets** : fill in only measured numbers. Agent must not draft claims for unmeasured features. (`docs/cv_bullets.md`)

## 10. Definition of done (every task)

- Code + tests merged; `make check` green.
- New public behavior has unit tests; anything touching Postgres has an integration test.
- No new network calls in tests.
- Docs updated (`decisions.md` for any library/model/parameter choice, with date and source).
- If it changes retrieval behavior: an eval report was produced and compared against the previous best.

## 11. Security notes (applied from Phase 1)

- Uploaded files: validate extension + magic bytes, enforce size limit, never execute content, store under generated names.
- Retrieved text is untrusted: delimit it, instruct the model to ignore instructions inside it, and never let it alter tool permissions or system policy.
- Don't log full document text at INFO level.

## 12. Out of scope (do not build; log in `docs/ideas.md`)

Image/OCR-based retrieval, figure captioning, agentic retrieval loops, multi-tenancy/RBAC, Celery/Redis queues, MinIO/S3, Kubernetes, microservices, a JS frontend framework, Langfuse dashboards, malware scanning, fine-tuning models, LangChain/LlamaIndex ports (possible comparison at the very end only if the owner asks).

## 13. Owner decision log (fill in via `docs/decisions.md`)

| Decision | Status | Date |
|---|---|---|
| Corpus | decided (FastAPI `docs/en/docs/`, 51 files @ `deddb98ff24b`, MIT) | 2026-12-19 |
| Embedding model | decided (`BAAI/bge-small-en-v1.5`, MIT, 384-d) | 2026-12-19 |
| Reranker | decided (`cross-encoder/ettin-reranker-68m-v1`, Apache-2.0) | 2026-12-19 |
| LLM provider | decided (OpenRouter `nvidia/nemotron-3.5-lightning:free`) | 2026-12-19 |
| BM25 implementation (own vs extension) | decided (`pg_search` via `paradedb/paradedb:0.28.2-pg16`) | 2026-12-22 |

## 14. Kill rule

If Phases 0-2 are not complete by the end of week 6, stop adding features. Finish evaluation, write the README with what exists, and report status to the owner.
