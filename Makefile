.PHONY: setup setup-models lint type test test-unit integration test-integration check eval serve up down

setup:
	@if [ ! -f .env ]; then cp .env.example .env; fi
	uv sync --all-groups

setup-models:
	uv sync --all-groups --extra models

lint:
	uv run ruff check .
	uv run ruff format --check src tests

type:
	uv run mypy --strict src

test:
	uv run pytest -m "not integration"

test-unit:
	uv run pytest tests/unit tests/property

integration test-integration:
	uv run pytest -m integration tests/integration

check: lint type test-unit

eval:
	uv run --env-file .env python -m raaag.eval.run --config configs/baseline.yaml --split dev

serve:
	uv run --env-file .env --extra models uvicorn raaag.api.main:app --reload

up:
	docker compose up -d --build --wait

down:
	docker compose down
