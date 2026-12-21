import json
from pathlib import Path

import pytest

from raaag.eval.dataset import (
    GoldenQuestion,
    GoldenSplits,
    _section_anchors,
    load_dataset,
    validate_dataset,
)
from raaag.eval.validate import main

FIXTURES = Path(__file__).parents[1] / "fixtures" / "golden"


def test_five_question_fixture_loads_and_validates() -> None:
    dataset = load_dataset(FIXTURES / "golden.jsonl", FIXTURES / "split.json")

    validate_dataset(dataset, FIXTURES / "corpus")

    assert len(dataset.questions) == 5
    assert GoldenQuestion.model_json_schema()["properties"]["gold_locations"]


def test_validation_rejects_duplicate_question_ids() -> None:
    dataset = load_dataset(FIXTURES / "golden.jsonl", FIXTURES / "split.json")
    dataset.questions[1] = dataset.questions[0]

    with pytest.raises(ValueError, match="duplicate question id"):
        validate_dataset(dataset, FIXTURES / "corpus")


def test_validation_rejects_missing_corpus_page() -> None:
    dataset = load_dataset(FIXTURES / "golden.jsonl", FIXTURES / "split.json")
    question = dataset.questions[0].model_copy(
        update={
            "gold_locations": [
                dataset.questions[0].gold_locations[0].model_copy(update={"path": "missing.md"})
            ]
        }
    )
    dataset.questions[0] = question

    with pytest.raises(ValueError, match="missing corpus page"):
        validate_dataset(dataset, FIXTURES / "corpus")


def test_validation_rejects_missing_section_anchor() -> None:
    dataset = load_dataset(FIXTURES / "golden.jsonl", FIXTURES / "split.json")
    question = dataset.questions[0].model_copy(
        update={
            "gold_locations": [
                dataset.questions[0]
                .gold_locations[0]
                .model_copy(update={"anchor": "#not-a-section"})
            ]
        }
    )
    dataset.questions[0] = question

    with pytest.raises(ValueError, match="missing section anchor"):
        validate_dataset(dataset, FIXTURES / "corpus")


def test_section_anchors_accept_spaced_explicit_ids() -> None:
    page = Path("data/corpus/fastapi/background-tasks.md")

    assert "background-tasks" in _section_anchors(page)


def test_cli_reports_valid_fixture(capsys: pytest.CaptureFixture[str]) -> None:
    status = main(
        [
            "--golden",
            str(FIXTURES / "golden.jsonl"),
            "--splits",
            str(FIXTURES / "split.json"),
            "--corpus",
            str(FIXTURES / "corpus"),
        ]
    )

    assert status == 0
    assert "5 questions" in capsys.readouterr().out


def test_loader_reports_malformed_question(tmp_path: Path) -> None:
    golden_path = tmp_path / "golden.jsonl"
    golden_path.write_text('{"id":"missing-fields"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="invalid golden question"):
        load_dataset(golden_path, FIXTURES / "split.json")


def test_validation_rejects_incomplete_split_coverage() -> None:
    dataset = load_dataset(FIXTURES / "golden.jsonl", FIXTURES / "split.json")
    dataset.splits.dev.remove("q_001")

    with pytest.raises(ValueError, match="missing split assignment"):
        validate_dataset(dataset, FIXTURES / "corpus")


def test_cli_returns_failure_for_invalid_dataset(capsys: pytest.CaptureFixture[str]) -> None:
    status = main(
        [
            "--golden",
            str(FIXTURES / "golden.jsonl"),
            "--splits",
            str(FIXTURES / "split.json"),
            "--corpus",
            str(FIXTURES / "missing-corpus"),
        ]
    )

    assert status == 1
    assert "Golden-set validation failed" in capsys.readouterr().err


def test_schema_file_is_valid_json() -> None:
    schema = json.loads((Path("data/golden/schema.json")).read_text())
    assert schema == GoldenQuestion.model_json_schema()

    split_schema = json.loads((Path("data/golden/split-schema.json")).read_text())
    assert split_schema == GoldenSplits.model_json_schema()
