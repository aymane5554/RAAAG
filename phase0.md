# Phase 0: Foundations — RAAAG

Source of truth: repository `PLAN.md`, Phase 0 (P0-1 through P0-5). Complete one task at a time; for each task, read its dependencies, spec, and done criteria before implementation. Keep this plan aligned with `PLAN.md` as decisions are made.

## Current repo facts

- The repository is still a scaffold. README says pipeline functionality is not implemented.
- The current `Makefile` exposes only `test`, `test-unit`, and `test-integration`; there is no `make check`, setup, lint, typecheck, or eval target yet.
- `pyproject.toml` currently requires Python `>=3.10` and configures pytest only. `PLAN.md` calls for Python 3.12+, uv, ruff, strict mypy, and pytest. P0-1 should bring executable config into alignment with the agreed plan rather than assuming those tools already exist.
- The integration marker is described as requiring PostgreSQL. `docker-compose.yml` currently starts PostgreSQL 16 and requires `DATABASE_PASSWORD` via `.env` interpolation.
- Tests directories exist but contain no tests yet; evaluation baseline is currently `{}`.

## Recommended order

### 1. P0-1 — Scaffold and developer workflow

**Agent implementation:**
- Reconcile Python/tooling requirements between `PLAN.md` and `pyproject.toml`; establish the intended uv workflow and lockfile.
- Configure ruff (lint + format), `mypy --strict`, pytest markers including `integration` and `slow`, and Makefile targets: `setup`, `lint`, `type`, `test`, `integration`, `check`, and `eval` as specified in `PLAN.md`.
- Ensure Compose uses the planned PostgreSQL + pgvector image (currently it is plain `postgres:16`), pin the image tag, and verify `.env.example` supports local setup.
- Keep tests deterministic and offline; do not add network/model downloads to the test workflow.

**Done when:** `make check` runs lint, strict type-checking, and unit tests successfully on the empty/scaffold package; setup and integration instructions are reproducible from a clean checkout.

**Before implementation:** verify the project owner confirms the Python version/tooling choices if the current `>=3.10` config was intentional. Otherwise follow the explicit `PLAN.md` stack.

### 2. P0-2 — CI

**Depends on:** P0-1.

**Agent implementation:** Add GitHub Actions to run `make check` and integration tests with a PostgreSQL service container. Keep CI tests offline/deterministic, and add the planned README badge placeholder if still desired.

**Done when:** the workflow passes on the default branch and covers both the `make check` and PostgreSQL integration paths.

### 3. P0-3 — Model and corpus decisions (owner decision required)

This is not an agent-selected implementation task. **You decide:**
- The initial corpus (5–10 documents you have permission to use and can judge answers for).
- Embedding model.
- Reranker model.
- LLM provider.

**Agent support after you authorize research:** compare 2–3 current candidates per model/provider slot using current model cards/leaderboards; summarize size, license, embedding dimension where applicable, CPU feasibility, source links, and date in `docs/decisions.md`. Do not select a model/provider on your behalf.

**Done when:** your choices and rationale are recorded in `docs/decisions.md`, and corpus sources/usage terms are recorded in `data/corpus/MANIFEST.md`.

### 4. P0-4 — Golden-set tooling

**Depends on:** P0-1. Can proceed after the foundations are stable; golden-set questions themselves remain owner-authored.

**Agent implementation:** Add Pydantic models and JSON Schema for the golden format, loader, validator, and `python -m rag.eval.validate`. Validate unique IDs, required fields, split coverage, and references to pages that exist in the ingested corpus. Add a small synthetic fixture set for tests; do not add invented benchmark data to the real golden set.

**Done when:** validation passes on a five-question fixture and fails clearly on malformed fixtures. Tests must not require network access or model downloads.

### 5. P0-5 — Golden set v0 (owner-authored)

**Depends on:** P0-3.

**Your action:** author about 30 questions covering every `qtype` in `PLAN.md`, include about 10% unanswerable examples, and assign IDs to `dev`, `heldout`, and `ci_subset` in `data/golden/split.json`. Check every gold page against the chosen corpus. Keep held-out examples out of tuning.

**Done when:** the real golden set and split validate using P0-4 tooling, and you have reviewed the labels/source pages for correctness.

## Your immediate actions

1. Confirm whether the planned Python 3.12+ / uv / ruff / strict-mypy stack should replace the current `>=3.10`-only configuration (recommended: follow `PLAN.md`).
2. Choose or authorize research for the corpus, embedding model, reranker, and LLM provider. These are explicitly owner-owned decisions.
3. Identify the 5–10 corpus documents and verify their usage/redistribution permissions; record them in the corpus manifest.
4. Once P0-1 is implemented, review the clean-checkout setup and CI workflow; then author the golden set after P0-4 validation exists.

## Phase 0 exit checklist

- [ ] P0-1 `make check` and reproducible setup complete.
- [ ] P0-2 CI passes check and PostgreSQL integration jobs.
- [ ] P0-3 corpus/model/provider decisions documented by owner.
- [ ] P0-4 schema, loader, and validator pass fixture tests.
- [ ] P0-5 owner-authored golden set and splits validate.
