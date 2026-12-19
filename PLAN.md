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

A document QA system over technical PDFs. Users (a single owner for now) ingest PDFs, ask questions, and get answers with **page-level citations that are validated in code**. The point of the project is not the app: it is a **measured retrieval pipeline**. Every stage (chunking, dense, lexical, fusion, rerank, query handling) is a swappable, config-driven component evaluated against a hand-labeled golden set, with results committed to the repo.

## 2. Hard rules (violating any of these is a bug)

### Must
- **Page-level gold labels.** Evaluation compares against pages, never chunk IDs (chunk IDs change with chunking strategy).
- **Citations are validated.** The model cites source *tags* (`[S1]`); code maps tags to `(doc, page)`. Any citation outside the supplied set is a hard failure that is logged and surfaced, never silently dropped.
- **Config-driven ablations.** Chunker, embedder, retriever, fusion, reranker, generator are selected via a config object. No code edits to switch variants.
- **Determinism in tests.** Unit/integration tests never call the network or download models. Use the fakes in section 6.
- **Idempotent ingestion.** Same file hash → replace, never duplicate. A document is searchable only in status `indexed`.
- **Type hints everywhere; `mypy --strict` passes** on `src/`.
- **Secrets only via env vars.** Never commit keys. Provide `.env.example`.

### Must not
- **Never fabricate** golden-set questions, gold pages, reference answers, benchmark numbers, or CV claims. Those are HUMAN-owned or must come from an actual run.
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
| PDF extraction | PyMuPDF |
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
│   ├── corpus/               # PDFs (gitignored if licensing unclear) + MANIFEST.md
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
│   ├── fixtures/             # tiny PDFs, tiny golden set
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
- Page numbers are **1-based** everywhere (DB, API, golden set). Document it once in `docs/decisions.md`.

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
    page_start: int
    page_end: int
    score: float
    source: str            # "dense" | "lexical" | "fused" | "rerank" | ...

class Retriever(Protocol):
    def retrieve(self, query: str, k: int) -> list[Hit]: ...

class Reranker(Protocol):
    def rerank(self, query: str, hits: Sequence[Hit], top_n: int) -> list[Hit]: ...

# ingest/chunkers/base.py
@dataclass(frozen=True)
class ChunkSpec:
    content: str
    page_start: int
    page_end: int
    section: str | None
    chunk_index: int
    metadata: dict

class Chunker(Protocol):
    name: str
    def chunk(self, pages: Sequence[PageText]) -> list[ChunkSpec]: ...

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
  id bigserial pk, filename text, sha256 text unique,
  status text check (status in
    ('uploaded','extracting','chunking','embedding','indexed','failed')),
  error text null, page_count int null, created_at timestamptz default now()
)

pages(
  id bigserial pk, document_id bigint fk on delete cascade,
  page_number int, text text, image_path text null,
  unique(document_id, page_number)
)

chunks(
  id bigserial pk, document_id bigint fk on delete cascade,
  strategy text,              -- chunker name + params hash
  chunk_index int, page_start int, page_end int, section text null,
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
{"id":"q_001","question":"...","gold_pages":[{"doc":"file.pdf","page":12}],
 "gold_answer":"...","evidence_type":["text"],"difficulty":"easy","answerable":true,
 "qtype":"exact_term|paraphrase|multi_page|table|unanswerable"}
```
`split.json` assigns each id to `dev`, `heldout`, or `ci_subset`. `heldout` is never used for tuning.

Agents may write the **loader, validator and JSON schema** (P0-4) but must not author questions.

### 8.2 Mapping retrieved chunks to pages
A chunk covers pages `[page_start, page_end]`. A ranked list of chunks is converted to a ranked list of **unique pages**, keeping the first occurrence of each `(doc, page)`. All retrieval metrics run on that page list. Document this in `metrics.py`.

### 8.3 Metrics (pure functions, hand-verified tests required)
Let `gold` be the set of gold `(doc, page)`, `ranked` the deduped page list.

- `recall@K = |gold ∩ ranked[:K]| / |gold|`
- `hit@K = 1 if gold ∩ ranked[:K] ≠ ∅ else 0`
- `MRR = 1 / rank_of_first_gold` (0 if none)
- `nDCG@K` with binary relevance, `DCG = Σ rel_i / log2(i+1)` (1-based `i`)
- `RRF(d) = Σ_r 1 / (k + rank_r(d))`, ranks 1-based, default `k = 60`, configurable
- **Answer-level (deterministic):** `citation_accuracy` = fraction of cited pages that are in `gold_pages`; `citation_validity` = fraction of citations that are in the supplied-source set (must be 1.0); `abstention_accuracy` over `answerable=false` (model said insufficient) and `answerable=true` (model answered).
- **Answer-level (LLM-judged, optional):** faithfulness and relevance via `judge.py`. Report judge/human agreement on the owner's calibration sample; if not available, label results "uncalibrated".

Unanswerable questions are excluded from retrieval metrics and included in abstention metrics.

### 8.4 Run output
`python -m rag.eval.run --config configs/<name>.yaml --split dev` writes:
- `docs/results/<run_id>.json` (config, git sha, metrics overall, metrics per `qtype`, per-question details, latency p50/p95, tokens)
- `docs/results/<run_id>.md` (human-readable table)
- a row in `eval_runs`

`python -m rag.eval.compare <run_a> <run_b>` prints per-metric and per-`qtype` deltas.

### 8.5 CI regression gate
- Runs on `ci_subset` over a tiny fixture corpus using a **small local embedder cached in CI** or the fake components where semantics are not needed.
- Fails if `recall@5` or `citation_validity` is below `eval/baseline.json` minus tolerance (default 0.03, configurable).
- Baseline changes only via `--update-baseline` plus owner review.

## 9. Tasks

Legend: `[ ]` todo · `HUMAN` = owner action required · deps in brackets.

### Phase 0: Foundations

- [ ] **P0-1 Scaffold** [none]
  - Spec: `pyproject.toml` (uv), ruff, mypy strict, pytest markers (`integration`, `slow`), `Makefile` with `make setup | lint | type | test | integration | check | eval`, `docker-compose.yml` (Postgres+pgvector), `.env.example`.
  - Done when: `make check` runs lint + mypy + unit tests green on an empty package.
- [ ] **P0-2 CI** [P0-1]
  - Spec: GitHub Actions running `make check` and integration tests with a Postgres service container.
  - Done when: workflow green on main; badge in README placeholder.
- [ ] **P0-3 Model and corpus decisions** HUMAN
  - Owner decides: corpus (5-10 documents the owner can judge answers on), embedding model, reranker, LLM provider.
  - Agent action: check the current leaderboard/model cards, summarize 2-3 candidates per slot with size, license, dimension, CPU feasibility; write options to `docs/decisions.md` for the owner to pick. Do not pick.
- [ ] **P0-4 Golden-set tooling** [P0-1]
  - Spec: Pydantic models + JSON schema for the golden format, loader, validator (every `gold_pages` entry must exist in the ingested corpus; ids unique; split coverage), CLI `python -m rag.eval.validate`.
  - Done when: validator passes on a 5-question fixture set and fails with clear messages on malformed ones.
- [ ] **P0-5 Golden set v0** HUMAN [P0-3]
  - Owner writes 30 questions across all `qtype`s, ~10% unanswerable, and assigns splits.

### Phase 1: Baseline

- [ ] **P1-1 Schema and migrations** [P0-1]
  - Spec: section 7 tables + `ensure_embedding_table`.
  - Done when: `alembic upgrade head` on a clean DB works; integration test creates an embedding table for dim 32 and a dim 384 and inserts/queries a vector.
- [ ] **P1-2 Extraction** [P1-1]
  - Spec: PyMuPDF per-page text + page count; handle encrypted, zero-page, corrupt PDFs with `IngestionError`. Save a rendered PNG per page to `data/pages/<doc>/<n>.png` (needed for citation previews).
  - Done when: tests on fixture PDFs including malformed ones; no crash on any.
- [ ] **P1-3 Fixed-size chunker** [P1-2]
  - Spec: token-count chunking (tokenizer = the chosen embedder's), configurable `size`, `overlap`; never produce empty chunks; record `page_start/page_end` (a chunk may span pages).
  - Done when: property tests: every character belongs to ≥1 chunk, overlap respected, page ranges are valid.
- [ ] **P1-4 Ingestion pipeline + state machine** [P1-1, P1-2, P1-3, embedder]
  - Spec: section 7 atomicity rules; idempotent on `sha256`; CLI `python -m rag.ingest <path>`; API `POST /documents` and `GET /documents/{id}/status` using a background task.
  - Done when: **failure-injection test**: `FakeEmbedder` raises on the Nth batch → document ends `failed`, zero chunk/embedding rows remain, retrieval returns nothing from it; re-running succeeds and yields no duplicates.
- [ ] **P1-5 Dense retriever** [P1-4]
  - Spec: cosine distance via pgvector, HNSW index, `ef_search` configurable, filter `status='indexed'`. Also implement an **exact scan** mode for ANN recall comparison.
  - Done when: integration test with hand-built vectors returns the expected nearest neighbors; exact vs HNSW comparison script exists.
- [ ] **P1-6 Prompt, generation, citation validation** [P1-5]
  - Spec: context builder assigns `[S1..Sn]` tags with doc/page/type and enforces a token budget (drop lowest-ranked, dedupe overlapping chunks); LLM returns JSON `{answer, citations:[{tag}], insufficient_evidence}`; `cite.py` maps tags → `(doc, page)` and raises `CitationError` on unknown tags. Treat retrieved text as untrusted data (delimiters + instruction).
  - Done when: tests with `FakeLLMClient` covering valid citation, unknown tag, no citation on a factual answer, insufficient-evidence response, malformed JSON (retry once, then fail clearly).
- [ ] **P1-7 API** [P1-6]
  - Spec: `POST /ask` (question → answer, citations with doc/page/page-image URL, retrieval trace id), `GET /pages/{doc}/{n}.png`. SSE streaming is optional; do not block on it.
  - Done when: API tests with fakes; OpenAPI schema committed.
- [ ] **P1-8 Eval harness + baseline run** [P0-4, P0-5, P1-6]
  - Spec: section 8 (metrics, run, report, compare). Run baseline = fixed-size chunks + dense only on `dev`.
  - Done when: metrics unit tests pass against hand-computed cases; baseline report committed in `docs/results/`; `eval/baseline.json` created from a real run.

### Phase 2: Retrieval ablations

Each task adds a variant behind config, adds tests, runs an eval, and commits the report. Record findings in `docs/results/ABLATIONS.md` (measured numbers only).

- [ ] **P2-1 Lexical retrieval** [P1-4]: Postgres FTS (`ts_rank`) retriever. Add a second implementation with real BM25 (own scoring over postings, or an extension if the owner approves). Note: `ts_rank` has no corpus-level IDF; verify in Postgres docs and record in `decisions.md`.
- [ ] **P2-2 Fusion** [P1-5, P2-1]: RRF (pure function, property tests: missing docs, ties, empty lists, monotonicity in rank) and weighted-score fusion for comparison.
- [ ] **P2-3 Reranker** [P2-2]: cross-encoder rerank of top-30 → top-8; record latency impact.
- [ ] **P2-4 Chunkers** [P1-3]: recursive, structure-aware (headings/page boundaries/tables), semantic. Strategy name stored in `chunks.strategy`; multiple strategies coexist.
- [ ] **P2-5 ANN vs exact** [P1-5]: script varying `ef_search`, reporting recall loss vs latency.
- [ ] **P2-6 Query rewriting** [P2-2]: only after the raw-query baseline is recorded. Measure; keep only if it helps.
- [ ] **P2-7 CI regression gate** [P1-8]: section 8.5.
- [ ] **P2-8 Golden set growth** HUMAN: grow to 100+ questions; freeze `heldout`.
- [ ] **P2-9 Ablation report** [P2-1..P2-8]: full matrix on `dev`, final chosen config evaluated **once** on `heldout`. Per-`qtype` breakdown required.
- [ ] **P2-10 Judge calibration** HUMAN: owner grades ~30 answers; agent computes judge/human agreement and writes it up honestly.
- [ ] **P2-11 Injection tests** [P1-6]: 5-10 adversarial documents (e.g. a page instructing the model to ignore its rules); measure whether answers or citations are influenced and report the result.

**Checkpoint (end of Phase 2): the project is complete enough for the CV.** Only the write-up (Phase 3) remains.

### Phase 3: Write-up

- [ ] **P3-1 README** [all]: architecture diagram, reproduce instructions (`make setup && make eval`), results tables copied from committed reports, **limitations section**.
- [ ] **P3-2 Docs** [all]: `docs/architecture.md`, finalized `docs/decisions.md`.
- [ ] **P3-3 CV bullets** HUMAN: owner fills in only measured numbers. Agent must not draft claims for unmeasured features.
- [ ] **P3-4 Optional deploy/demo** HUMAN decision.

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

Multimodal retrieval (OCR pipelines, figure captioning, page-image/ColPali-style retrieval), agentic retrieval loops, multi-tenancy/RBAC, Celery/Redis queues, MinIO/S3, Kubernetes, microservices, a JS frontend framework, Langfuse dashboards, malware scanning, fine-tuning models, LangChain/LlamaIndex ports (possible comparison at the very end only if the owner asks).

## 13. Owner decision log (fill in via `docs/decisions.md`)

| Decision | Status | Date |
|---|---|---|
| Corpus | open | |
| Embedding model | open | |
| Reranker | open | |
| LLM provider | open | |
| BM25 implementation (own vs extension) | open | |

## 14. Kill rule

If Phases 0-2 are not complete by the end of week 6, stop adding features. Finish evaluation, write the README with what exists, and report status to the owner.