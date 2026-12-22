"""CI regression gate comparing an evaluation report against eval/baseline.json."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

GATED_METRICS = ("recall@5", "citation_validity")
DEFAULT_TOLERANCE = 0.03


def check_regression(
    report_metrics: Mapping[str, Any],
    baseline: Mapping[str, Any],
    *,
    tolerance: float | None = None,
) -> list[str]:
    """Return failure messages for gated metrics below baseline minus tolerance."""
    resolved_tolerance = float(
        baseline.get("tolerance", DEFAULT_TOLERANCE) if tolerance is None else tolerance
    )
    if resolved_tolerance < 0:
        raise ValueError("tolerance must be non-negative")

    failures: list[str] = []
    for metric in GATED_METRICS:
        if metric not in baseline:
            raise ValueError(f"baseline is missing required metric: {metric}")
        if metric not in report_metrics:
            failures.append(f"{metric}: missing from evaluation report")
            continue
        baseline_value = float(baseline[metric])
        actual_value = float(report_metrics[metric])
        floor = baseline_value - resolved_tolerance
        if actual_value < floor:
            delta = actual_value - baseline_value
            failures.append(
                f"{metric}: {actual_value:.4f} < {floor:.4f} "
                f"(baseline={baseline_value:.4f}, tolerance={resolved_tolerance:.4f}, "
                f"delta={delta:+.4f})"
            )
    return failures


def _load_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot load JSON file {path}: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def _default_report_path(baseline: Mapping[str, Any], results_dir: Path) -> Path:
    run_id = baseline.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("baseline must include a non-empty run_id when --report is omitted")
    return results_dir / f"{run_id}.json"


def main() -> None:
    """Validate one evaluation report against the committed regression baseline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("eval/baseline.json"))
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--tolerance", type=float, default=None)
    arguments = parser.parse_args()

    baseline = _load_json(arguments.baseline)
    report_path = arguments.report or _default_report_path(baseline, Path("docs/results"))
    report = _load_json(report_path)
    metrics = report.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError(f"evaluation report {report_path} is missing a metrics object")

    failures = check_regression(metrics, baseline, tolerance=arguments.tolerance)
    if failures:
        print("Regression gate FAILED:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        raise SystemExit(1)

    print(f"Regression gate PASSED: {report_path} vs {arguments.baseline}")


if __name__ == "__main__":
    main()
