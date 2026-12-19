# Agent guidance

- This checkout is a scaffold; `README.md` describes current status. Treat `PLAN.md` as the roadmap, not as proof that planned features exist.
- Before implementing a roadmap task, read its dependencies, spec, and done criteria in `PLAN.md`. Stop for owner decisions or unresolved spec conflicts; keep one task in scope.
- Use `make setup` to create `.env` from `.env.example` if needed and install the locked uv environment. Python version is pinned by `.python-version`.
- Verification: `make check` runs lint, strict mypy, and unit/property tests; `make test` skips integration tests; `make integration` requires PostgreSQL; `make eval` intentionally fails until the runner is implemented.
- Integration database: `docker compose up -d --wait postgres` starts PostgreSQL with pgvector on `127.0.0.1:5432`; `.env` supplies its required `DATABASE_PASSWORD`.
- Preserve data ownership: golden evaluation questions/labels and corpus PDFs are human-owned; read `data/golden/README.md` and `data/corpus/MANIFEST.md` before changing them. Do not tune on the held-out split or invent benchmark results; see `PLAN.md`.
- Record significant model/library decisions, alternatives, rationale, and date in `docs/decisions.md`; unresolved model/provider choices are owner decisions.
