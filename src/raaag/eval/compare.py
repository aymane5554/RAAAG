"""Compare two persisted evaluation runs."""

import argparse
from collections.abc import Mapping
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from raaag.db.models import EvalRun
from raaag.db.session import create_session_factory


def compare_runs(
    session_factory: sessionmaker[Session],
    run_a: str,
    run_b: str,
) -> dict[str, Any]:
    """Return metric and per-question-type deltas between two stored runs."""
    with session_factory() as session:
        rows = session.scalars(select(EvalRun).where(EvalRun.run_id.in_([run_a, run_b]))).all()
        by_id = {row.run_id: row for row in rows}
        if run_a not in by_id or run_b not in by_id:
            missing = [run_id for run_id in (run_a, run_b) if run_id not in by_id]
            raise ValueError(f"evaluation run not found: {', '.join(missing)}")
        first, second = by_id[run_a], by_id[run_b]

    first_metrics: Mapping[str, Any] = first.metrics
    second_metrics: Mapping[str, Any] = second.metrics
    metrics = {
        key: second_metrics[key] - first_metrics[key]
        for key in sorted(first_metrics.keys() & second_metrics.keys())
    }
    first_types: Mapping[str, Mapping[str, Any]] = first.per_question.get("per_qtype", {})
    second_types: Mapping[str, Mapping[str, Any]] = second.per_question.get("per_qtype", {})
    per_qtype = {
        qtype: {
            metric: second_types[qtype][metric] - first_types[qtype][metric]
            for metric in sorted(first_types[qtype].keys() & second_types[qtype].keys())
            if isinstance(first_types[qtype][metric], (int, float))
            and isinstance(second_types[qtype][metric], (int, float))
        }
        for qtype in sorted(first_types.keys() & second_types.keys())
    }
    return {"run_a": run_a, "run_b": run_b, "metrics": metrics, "per_qtype": per_qtype}


def main() -> None:
    """Print metric and question-type deltas for two stored run IDs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_a")
    parser.add_argument("run_b")
    arguments = parser.parse_args()
    result = compare_runs(create_session_factory(), arguments.run_a, arguments.run_b)
    print(f"Comparing {result['run_a']} → {result['run_b']}")
    for metric, delta in result["metrics"].items():
        print(f"{metric}: {delta:+.4f}")
    for qtype, metrics in result["per_qtype"].items():
        print(f"[{qtype}]")
        for metric, delta in metrics.items():
            print(f"  {metric}: {delta:+.4f}")


if __name__ == "__main__":
    main()
