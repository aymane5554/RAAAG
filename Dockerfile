FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /uvx /bin/

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    PATH="/app/.venv/bin:$PATH"

COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --extra models

COPY src ./src
COPY migrations ./migrations
COPY alembic.ini ./
COPY configs ./configs
COPY data/corpus ./data/corpus

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra models \
    && useradd --create-home --shell /usr/sbin/nologin app \
    && mkdir -p /app/.cache/huggingface \
    && chown -R app:app /app/.cache

USER app

EXPOSE 8000

CMD ["sh", "-c", "alembic upgrade head && exec uvicorn raaag.api.main:app --host 0.0.0.0 --port 8000"]
