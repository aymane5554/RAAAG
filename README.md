# RAAAG

[![CI](https://github.com/aymane5554/RAAAG/actions/workflows/ci.yml/badge.svg)](https://github.com/aymane5554/RAAAG/actions/workflows/ci.yml)

Evidence-first Retrieval-Augmented Generation (RAG) over a commit-pinned snapshot of 51 [FastAPI](https://github.com/fastapi/fastapi) Markdown documentation pages (`docs/en/docs/`). Answers are generated as structured JSON with **section-level citations (`[S1]`, `[S2]`, …) validated in code** against the exact retrieved source set.

## Architecture

The evaluation pipeline runs a single hybrid retrieval stack built directly on PostgreSQL + `pgvector` + ParadeDB `pg_search` (no LangChain/LlamaIndex/Haystack):

```mermaid
flowchart LR
    M["FastAPI Markdown Snapshot (51 files)"] --> P["Section Parser (anchors + heading paths)"]
    P --> C["FixedSizeChunker (per-section, 256 tok / 32 overlap)"]
    C --> DB[("PostgreSQL 16 (ParadeDB): pgvector HNSW + pg_search BM25")]
    Q["User Question"] --> D["DenseRetriever (bge-small-en-v1.5, top-30)"]
    Q --> B["BM25Retriever (pg_search, top-30)"]
    DB --> D
    DB --> B
    D --> F["RRF Fusion (k=60, top-30)"]
    B --> F
    F --> R["CrossEncoderReranker (ettin-reranker-68m-v1, top-5)"]
    R --> CTX["Context Builder (dedupe + budget + delimiter escaping)"]
    CTX --> LLM["OpenRouter LLM (JSON output, reasoning disabled)"]
    LLM --> V["Citation Validator (hard-fail on unknown/missing tags)"]
```

See [docs/architecture.md](docs/architecture.md) for module boundaries, data model, and ingestion state machine, and [docs/decisions.md](docs/decisions.md) for model, library, and operational choices.

## Measured Evaluation Results

All numbers are copied directly from the committed evaluation reports in [`docs/results/`](docs/results/). Metrics are computed over deduplicated canonical `(source_path, section_anchor)` locations (unanswerable questions are excluded from retrieval metrics and included in abstention metrics).

### Overall

| Metric | Baseline `dev` (dense, 39 q) | Hybrid `dev` (39 q) | Hybrid `heldout` (13 q) |
|---|---:|---:|---:|
| `recall@5` | `0.8378` | `0.9054` (`+0.0676`) | `0.9091` |
| `hit@5` | `0.8378` | `0.9189` (`+0.0811`) | `0.9091` |
| `mrr` | `0.4523` | `0.6811` (`+0.2288`) | `0.6364` |
| `ndcg@5` | `0.5488` | `0.7347` (`+0.1859`) | `0.6966` |
| `citation_accuracy` | `0.4239` | `0.4154` (`-0.0085`) | `0.3577` |
| `citation_validity` | `1.0000` | `1.0000` (`+0.0000`) | `1.0000` |
| `abstention_accuracy` | `1.0000` | `1.0000` (`+0.0000`) | `0.9231` |
| Latency p50 / p95 | `1689 / 4974 ms` | `10818 / 12282 ms` | `9997 / 15263 ms` |
| Tokens input / output | `61508 / 4029` | `64300 / 4203` | `21478 / 1482` |

Committed reports:
- Baseline `dev` ([`configs/baseline.yaml`](configs/baseline.yaml)): [20261222T104404Z-f6567f3a.md](docs/results/20261222T104404Z-f6567f3a.md) · [JSON](docs/results/20261222T104404Z-f6567f3a.json)
- Hybrid `dev` ([`configs/hybrid.yaml`](configs/hybrid.yaml)): [20261223T101733Z-9c2516d4.md](docs/results/20261223T101733Z-9c2516d4.md) · [JSON](docs/results/20261223T101733Z-9c2516d4.json)
- Hybrid `heldout` ([`configs/hybrid.yaml`](configs/hybrid.yaml), evaluated once): [20261225T102716Z-e64c28a1.md](docs/results/20261225T102716Z-e64c28a1.md) · [JSON](docs/results/20261225T102716Z-e64c28a1.json)

### By question type (`recall@5` / `abstention_accuracy`)

| Question type | Baseline `dev` | Hybrid `dev` | Hybrid `heldout` |
|---|---:|---:|---:|
| `exact_term` | `0.8889` / `1.0000` (18 q) | `0.8889` / `1.0000` (18 q) | `1.0000` / `1.0000` (5 q) |
| `multi_section` | `0.0000` / `1.0000` (1 q) | `0.5000` / `1.0000` (1 q) | `1.0000` / `1.0000` (1 q) |
| `paraphrase` | `0.8333` / `1.0000` (18 q) | `0.9444` / `1.0000` (18 q) | `0.8000` / `1.0000` (5 q) |
| `unanswerable` | `n/a` / `1.0000` (2 q) | `n/a` / `1.0000` (2 q) | `n/a` / `0.5000` (2 q) |

All three runs achieved `citation_validity = 1.0000` across every question type.

## Reproduce

1. **Install dependencies and create `.env`:**
   ```bash
   make setup
   make setup-models   # installs sentence-transformers for embeddings & reranking
   ```
   Edit `.env` to set `DATABASE_PASSWORD` and (for live LLM evaluations) `OPENROUTER_API_KEY`.

2. **Start PostgreSQL (ParadeDB `pg_search` + `pgvector`) and apply migrations:**
   ```bash
   docker compose up -d --wait postgres
   uv run --env-file .env alembic upgrade head
   ```

3. **Run checks, integration tests, and regression gate:**
   ```bash
   make check
   make integration
   uv run python -m raaag.eval.gate --baseline eval/baseline.json
   ```

4. **Run evaluations:**
   ```bash
   # Dense baseline on dev (same command as `make eval`)
   make eval

   # Hybrid pipeline (dense + BM25 + RRF + Ettin 68M reranker)
   uv run --env-file .env python -m raaag.eval.run --config configs/hybrid.yaml --split dev
   uv run --env-file .env python -m raaag.eval.compare <run_a> <run_b>
   uv run --env-file .env python -m raaag.eval.run --config configs/hybrid.yaml --split heldout
   ```

5. **Run the API locally:**
   ```bash
   uv run --env-file .env uvicorn raaag.api.main:app --reload
   ```
   OpenAPI schema is committed at [docs/openapi.json](docs/openapi.json) (`POST /documents`, `GET /documents/{document_id}/status`, `POST /ask`).

## Limitations

- **Small evaluation set:** `dev` has 39 questions (only 1 `multi_section`, 2 `unanswerable`) and `heldout` has 13 questions (1 `multi_section`, 2 `unanswerable`). Deltas on small subsets are noisy—for example, 1 missed `unanswerable` abstention out of 2 drops `heldout` abstention accuracy to `0.5000`.
- **Low `citation_accuracy` despite `1.0000` `citation_validity`:** The validator guarantees every cited tag exists in the supplied context (`1.0000`), but the model frequently cites extra non-gold supplied sources (`0.4239` baseline `dev`, `0.4154` hybrid `dev`, `0.3577` hybrid `heldout`).
- **CPU reranking latency:** Adding `cross-encoder/ettin-reranker-68m-v1` over 30 candidates raised p50 latency from `1689 ms` (baseline dense) to `10818 ms` (`dev`) / `9997 ms` (`heldout`).
- **Single-pipeline evaluation (no full ablation matrix):** Deferred comparisons (`ts_rank`, weighted fusion, extra chunkers, ANN `ef_search` sweeps, query rewriting, LLM judge calibration) are parked in [docs/ideas.md](docs/ideas.md).
- **API retriever wiring:** `POST /ask` in [src/raaag/api/main.py](src/raaag/api/main.py) still uses `DenseRetriever` directly; the hybrid + reranker stack is wired through `configs/hybrid.yaml` and `raaag.eval.run`.
- **External free-tier LLM dependency:** Evaluations used OpenRouter's free tier (`nvidia/nemotron-3.5-lightning:free`, 50 requests/day limit), so availability, latency, and rate limits can vary.
- **No LLM-judged faithfulness/relevance scores:** Only deterministic retrieval, citation, and abstention metrics are reported.
- **CI regression gate scope:** Without HF model downloads or API keys in PR CI, the CI step validates the committed baseline report against [eval/baseline.json](eval/baseline.json) rather than re-running live retrieval + generation on every PR.
- **ParadeDB license:** `pg_search` (ParadeDB Community Edition) is AGPL-3.0; acceptable for self-hosted/local use, but revisit before offering a managed database service.

## Data and Licensing

- Corpus provenance and pinned revision are documented in [data/corpus/MANIFEST.md](data/corpus/MANIFEST.md) (FastAPI docs, MIT License, copyright © 2018 Sebastián Ramírez).
- Golden-set labeling rules live in [data/golden/README.md](data/golden/README.md), with splits in `data/golden/split.json`.
