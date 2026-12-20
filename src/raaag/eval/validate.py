"""Command-line validation for the human-authored golden dataset."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from raaag.eval.dataset import load_dataset, validate_dataset


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate golden questions and corpus references.")
    parser.add_argument("--golden", type=Path, default=Path("data/golden/golden.jsonl"))
    parser.add_argument("--splits", type=Path, default=Path("data/golden/split.json"))
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus"))
    args = parser.parse_args(argv)

    try:
        dataset = load_dataset(args.golden, args.splits)
        validate_dataset(dataset, args.corpus)
    except ValueError as exc:
        print(f"Golden-set validation failed: {exc}", file=sys.stderr)
        return 1

    split_counts = ", ".join(
        f"{name}={len(getattr(dataset.splits, name))}" for name in ("dev", "heldout", "ci_subset")
    )
    print(f"Golden set valid: {len(dataset.questions)} questions ({split_counts}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
