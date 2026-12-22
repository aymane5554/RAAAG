# Phase 1: Baseline — RAAAG

Source of truth: [`PLAN.md`](PLAN.md), Phase 1 (P1-1 through P1-8), plus the
referenced core interfaces, data model, ingestion rules, and evaluation
specification. This file turns that roadmap into an execution guide; it does not
change the scope or override `PLAN.md`.

## Goal

Build the first end-to-end, measurable RAG baseline over the pinned FastAPI
documentation corpus: parse and chunk documents, ingest them idempotently,
retrieve with dense search, answer with validated section citations, expose the
pipeline through an API, and record a real development-split evaluation.

Work on one task at a time. Before each task, read its dependencies, spec, and
done criteria in `PLAN.md`. Stop and ask the owner if requirements conflict or
an owner-only decision is needed.

## Starting context and decisions

- Phase 0 is marked complete in `PLAN.md`; the project README still describes
  the checkout as a scaffold. Verify the current repository state rather than
  assuming planned functionality exists.
- The corpus is the 51-file FastAPI documentation snapshot under
  `data/corpus/fastapi/`, pinned to
  `deddb98ff24b5123941711ccd0612137c3638d5a`. P1-2 must verify the local files
  against that revision before they are used for reproducible evaluation.
- Current recorded choices in `docs/decisions.md` are
  `BAAI/bge-small-en-v1.5` (384 dimensions), `cross-encoder/ettin-reranker-68m-v1`,
  and OpenRouter with `nvidia/nemotron-3.5-lightning:free`. Preserve these
  choices unless the owner changes them; record significant implementation
  decisions, alternatives, rationale, date, and sources in `docs/decisions.md`.
- Keep automated tests deterministic and offline. Use fakes; do not download
  models or call providers in tests. Keep secrets in environment variables.
- Do not create or alter golden questions, labels, or benchmark results. The
  owner owns the real golden set. Do not use the held-out split for tuning.
- Treat imported Markdown and retrieved content as untrusted data. Never execute
  templates, shortcodes, scripts, or embedded code; delimit retrieved passages
  in prompts and instruct the model to ignore instructions inside them.

## Recommended order

### 1. P1-1 — Schema and migrations

**Depends on:** P0-1.

**Implement:** Add the section 7 tables and constraints using SQLAlchemy and
Alembic. Add `ensure_embedding_table(slug, dim)` for fixed-dimension pgvector
tables, including the planned HNSW index. Keep model-specific embedding tables
out of Alembic autogeneration.

**Verify:** On a clean PostgreSQL/pgvector database, `alembic upgrade head`
works. An integration test creates embedding tables for dimensions 32 and 384
and inserts and queries vectors. Use the project’s integration-test setup and
do not require a live external service.

### 2. P1-2 — Documentation parsing

**Depends on:** P1-1.

**Implement:** Verify all 51 local Markdown files against the pinned FastAPI
revision, then parse front matter, headings, hierarchy, anchors, and body text
into `DocumentSection` records. Preserve relative source paths, stable section
anchors, and commit-pinned source URLs. Handle malformed input explicitly.

**Verify:** Tests cover representative front matter, headings, anchors, and
malformed Markdown. Parsed sections retain provenance and stable anchors. Treat
source content as data; do not execute it.

### 3. P1-3 — Fixed-size chunker

**Depends on:** P1-2.

**Implement:** Add token-count chunking using the chosen embedder’s tokenizer,
with configurable `size` and `overlap`. Never emit empty chunks or combine
content across section boundaries. Preserve source path and section anchor on
every chunk.

**Verify:** Property tests show every character belongs to at least one chunk,
overlap is respected, and each chunk resolves to a valid source section.

### 4. P1-4 — Ingestion pipeline and state machine

**Depends on:** P1-1, P1-2, P1-3, and the embedder decision.

**Implement:** Ingest a selected Markdown file via CLI and expose
`POST /documents` plus `GET /documents/{id}/status` with a FastAPI background
task. Enforce the forward-only status transitions and transaction atomicity in
`PLAN.md`. Make ingestion idempotent by source path and content hash: same
content must not duplicate rows; changed content replaces the prior indexed
version. Only `indexed` documents may be searchable.

**Verify:** Failure injection with `FakeEmbedder` raising on the Nth batch
leaves the document failed with no chunk or embedding rows and no retrieval
results. A subsequent successful run produces no duplicates.

### 5. P1-5 — Dense retriever

**Depends on:** P1-4.

**Implement:** Add pgvector cosine-distance retrieval, configurable
`ef_search`, HNSW indexing, and filtering to indexed documents. Also provide an
exact-scan mode so approximate-nearest-neighbor recall can be compared.

**Verify:** An integration test with hand-built vectors returns expected
neighbors. Add a script for comparing exact and HNSW results. Record index
parameters and significant choices in `docs/decisions.md`.

### 6. P1-6 — Prompt, generation, and citation validation

**Depends on:** P1-5.

**Implement:** Build a context with `[S1]`…`[Sn]` tags and each source’s path,
heading, URL, and type. Enforce a token budget by deduplicating overlapping
chunks and dropping the lowest-ranked content first. Require JSON output in
the shape `{answer, citations:[{tag}], insufficient_evidence}`. Map tags only
to supplied, validated source locations; unknown tags are a `CitationError`,
not silently discarded citations.

**Verify:** `FakeLLMClient` tests cover valid citations, unknown tags, a factual
answer without citations, insufficient evidence, and malformed JSON (one retry,
then a clear failure). Retrieved text is delimited and cannot override
instructions.

### 7. P1-7 — Ask API

**Depends on:** P1-6.

**Implement:** Add `POST /ask`, returning the answer, citations with source
path, section anchor, and source URL, plus a retrieval trace ID. SSE streaming
is optional and should not block this task.

**Verify:** API tests use fakes, and the generated OpenAPI schema is committed.

### 8. P1-8 — Evaluation harness and baseline

**Depends on:** P0-4, P0-5, and P1-6.

**Implement:** Implement the metrics, run, report, and compare behavior in
section 8 of `PLAN.md`. The baseline configuration is fixed-size chunking plus
dense-only retrieval, evaluated on `dev`. Retrieval metrics use ranked,
deduplicated `(source_path, section_anchor)` locations—not chunk IDs.

**Verify:** Hand-computed metric tests pass. Run the baseline on the real,
owner-authored development set and commit the resulting report under
`docs/results/`. Create `eval/baseline.json` only from an actual run; never
invent metrics or edit a frozen golden subset to make a check pass. If the
required golden set or another prerequisite is not ready, stop and ask the
owner rather than fabricating data.

## Per-task completion checklist

- Read and satisfy the task’s dependencies, spec, and `Done when` criteria in
  `PLAN.md`.
- Add unit tests for public behavior and integration tests for PostgreSQL
  behavior. Keep tests offline and deterministic.
- Run `make check`; run `make integration` for database changes when PostgreSQL
  is available.
- Update `docs/decisions.md` for significant model, library, or parameter
  choices.
- Tick the corresponding task in `PLAN.md` only when it is done, then commit
  using the roadmap format: `P1-<n>: <summary>`.

## Phase 1 exit checklist

- [x] P1-1 schema, migrations, and embedding-table integration tests pass.
- [x] P1-2 parsing and corpus-revision verification pass.
- [x] P1-3 fixed-size chunker and property tests pass.
- [x] P1-4 atomic, idempotent ingestion and failure-injection test pass.
- [x] P1-5 dense retrieval and exact-vs-HNSW comparison are in place.
- [x] P1-6 prompt construction and citation validation tests pass.
- [x] P1-7 `/ask` API tests pass and OpenAPI schema is committed.
- [x] P1-8 real dev-split baseline report and baseline file are committed.
- [x] `make check` passes; relevant PostgreSQL integration tests pass.
