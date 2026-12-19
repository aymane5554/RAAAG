# RAAAG

[![CI](https://github.com/aymane5554/RAAAG/actions/workflows/ci.yml/badge.svg)](https://github.com/aymane5554/RAAAG/actions/workflows/ci.yml)

RAAAG is a retrieval-augmented generation project. This repository provides
the project structure for ingestion, retrieval, generation, API serving, and
evaluation; pipeline functionality is not implemented yet.

## Project status

The current checkout is a scaffold. See [PLAN.md](PLAN.md) for the planned
work and [docs/ideas.md](docs/ideas.md) for ideas that are not part of the
current scope.

## Development

Run `make setup` to install the uv environment and create `.env` from
`.env.example` if needed. Run `make check` for linting, strict type checking,
and unit/property tests. For PostgreSQL integration tests, start the local
service with `docker compose up -d --wait postgres`, then run
`make integration`.

## Results and reproduction

Evaluation reports belong in [`docs/results/`](docs/results/), and the
regression-gate baseline belongs in [`eval/baseline.json`](eval/baseline.json).
There are no committed evaluation results or runnable pipeline commands yet.
Add the reproduction commands and measured results here when the pipeline and
evaluation runner are implemented.

## Data

Human-authored evaluation examples belong in `data/golden/golden.jsonl`.
Follow the labeling guidance in `data/golden/README.md` and record split
membership in `data/golden/split.json`. See `data/corpus/MANIFEST.md` before
adding source documents.
