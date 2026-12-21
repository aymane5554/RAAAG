"""Shared per-stage timing and retrieval-log persistence."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any
from uuid import uuid4

from sqlalchemy.orm import Session, sessionmaker

from raaag.db.models import RetrievalLog


@dataclass
class StageMeasurement:
    """Mutable measurements populated while a stage runs."""

    chunk_ids: list[int] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    input_tokens: int | None = None
    output_tokens: int | None = None


@contextmanager
def timed(
    session_factory: sessionmaker[Session],
    *,
    run_id: str,
    query: str,
    stage: str,
    config: dict[str, Any],
) -> Iterator[StageMeasurement]:
    """Measure one pipeline stage and persist its latency and trace data."""
    measurement = StageMeasurement()
    started = perf_counter()
    try:
        yield measurement
    finally:
        latency_ms = round((perf_counter() - started) * 1000)
        with session_factory.begin() as session:
            session.add(
                RetrievalLog(
                    run_id=run_id or str(uuid4()),
                    query=query,
                    config=config,
                    stage=stage,
                    chunk_ids=measurement.chunk_ids,
                    scores=measurement.scores,
                    latency_ms=latency_ms,
                    input_tokens=measurement.input_tokens,
                    output_tokens=measurement.output_tokens,
                )
            )
