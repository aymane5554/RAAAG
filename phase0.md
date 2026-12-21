# Phase 0: Foundations — RAAAG

Source of truth: repository `PLAN.md`, Phase 0 (P0-1 through P0-5). Complete one task at a time; for each task, read its dependencies, spec, and done criteria before implementation. Keep this plan aligned with `PLAN.md` as decisions are made.

## Current repo facts

- The RAG application pipeline is still a scaffold, but Phase 0 tooling is in place.
- `make setup`, `make check`, and `make integration` have all passed locally.
- The project uses the pinned Python version, uv, Ruff, strict mypy, pytest, and the planned Makefile targets.
- Compose and CI use the pinned `pgvector/pgvector:pg16` service.
- `.github/workflows/ci.yml` runs checks and PostgreSQL integration tests. The owner confirmed it passes on the default branch, including the PostgreSQL integration job.
- P0-4 uses synthetic fixtures; the real human-authored golden set is still empty.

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

**Done when:** the workflow passes on the default branch and covers both the `make check` and PostgreSQL integration paths. The owner confirmed hosted verification passes.

### 3. P0-3 — Model and corpus decisions (owner decision required)

This is not an agent-selected implementation task. **You decide:**
- The initial corpus; the owner has chosen to use the full local FastAPI snapshot.
- Embedding model.
- Reranker model.
- LLM provider.

Current status: the embedding, reranker, and LLM choices are recorded in
`docs/decisions.md`. The owner selected the official FastAPI GitHub repository
and full 51-file local corpus, supplied pinned revision
`deddb98ff24b5123941711ccd0612137c3638d5a`, and confirmed the MIT license.
Verify local files against that revision during P1-2.

**Agent support after you authorize research:** compare 2–3 current candidates per model/provider slot using current model cards/leaderboards; summarize size, license, embedding dimension where applicable, CPU feasibility, source links, and date in `docs/decisions.md`. Do not select a model/provider on your behalf.

**Done when:** your choices and rationale are recorded in `docs/decisions.md`, and corpus sources/usage terms are recorded in `data/corpus/MANIFEST.md`.

### 4. P0-4 — Golden-set tooling

**Depends on:** P0-1. Can proceed after the foundations are stable; golden-set questions themselves remain owner-authored.

**Agent implementation:** Add Pydantic models and JSON Schema for the golden format, loader, validator, and `python -m raaag.eval.validate`. Validate unique IDs, required fields, split coverage, and references to pages that exist in the ingested corpus. Add a small synthetic fixture set for tests; do not add invented benchmark data to the real golden set.

**Done when:** validation passes on a five-question fixture and fails clearly on malformed fixtures. Tests must not require network access or model downloads.

### 5. P0-5 — Golden set v0 (owner-authored)

**Depends on:** P0-3.

**Your action:** author about 30 questions covering every `qtype` in `PLAN.md`, include about 10% unanswerable examples, and assign IDs to `dev`, `heldout`, and `ci_subset` in `data/golden/split.json`. Check every gold page against the chosen corpus. Keep held-out examples out of tuning.

**Done when:** the real golden set and split validate using P0-4 tooling, and you have reviewed the labels/source pages for correctness.

## Next phase

Phase 0 is complete. During P1-2, verify that all 51 local corpus files
correspond to the pinned FastAPI revision.

## Phase 0 exit checklist

- [x] P0-1 `make check` and reproducible setup complete.
- [x] P0-2 CI passes check and PostgreSQL integration jobs.
- [x] P0-3 corpus/model/provider decisions documented by owner.
- [x] P0-4 schema, loader, and validator pass fixture tests.
- [x] P0-5 owner-reviewed golden set and splits validate.
