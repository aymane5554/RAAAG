"""Models and loading/validation for the human-authored golden dataset."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

QuestionType = Literal["exact_term", "paraphrase", "multi_section", "table", "unanswerable"]
SplitName = Literal["dev", "heldout", "ci_subset"]


class GoldenLocation(BaseModel):
    """A source page and section anchor that supports a golden answer."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)
    anchor: str = Field(min_length=2)

    @field_validator("path")
    @classmethod
    def validate_relative_path(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or "\\" in value:
            raise ValueError("path must be a relative corpus path without '..'")
        if path.suffix.lower() != ".md":
            raise ValueError("path must refer to a Markdown page")
        return value

    @field_validator("anchor")
    @classmethod
    def validate_anchor(cls, value: str) -> str:
        if not value.startswith("#") or value == "#":
            raise ValueError("anchor must be a section anchor beginning with '#'")
        return value


class GoldenQuestion(BaseModel):
    """One human-authored question and its expected answer/evidence."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    gold_locations: list[GoldenLocation]
    gold_answer: str = Field(min_length=1)
    evidence_type: list[str] = Field(min_length=1)
    difficulty: str = Field(min_length=1)
    answerable: bool
    qtype: QuestionType

    @field_validator("id", "question", "gold_answer", "difficulty")
    @classmethod
    def reject_whitespace_only(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("evidence_type")
    @classmethod
    def validate_evidence_types(cls, value: list[str]) -> list[str]:
        if any(not evidence.strip() for evidence in value):
            raise ValueError("evidence_type entries must not be blank")
        return value


class GoldenSplits(BaseModel):
    """Question ids grouped into the three evaluation splits."""

    model_config = ConfigDict(extra="forbid")

    dev: list[str] = Field(min_length=1)
    heldout: list[str] = Field(min_length=1)
    ci_subset: list[str] = Field(min_length=1)


class GoldenDataset(BaseModel):
    """A golden question set with a complete split assignment."""

    model_config = ConfigDict(extra="forbid")

    questions: list[GoldenQuestion] = Field(min_length=1)
    splits: GoldenSplits


def load_dataset(golden_path: Path, split_path: Path) -> GoldenDataset:
    """Load JSONL questions and split assignments with file/line errors."""
    questions: list[GoldenQuestion] = []
    try:
        with golden_path.open(encoding="utf-8") as golden_file:
            for line_number, line in enumerate(golden_file, start=1):
                if not line.strip():
                    continue
                try:
                    questions.append(GoldenQuestion.model_validate_json(line))
                except ValidationError as exc:
                    raise ValueError(
                        f"{golden_path}:{line_number}: invalid golden question: {exc}"
                    ) from exc
    except OSError as exc:
        raise ValueError(f"cannot read golden questions {golden_path}: {exc}") from exc

    try:
        split_data = json.loads(split_path.read_text(encoding="utf-8"))
        splits = GoldenSplits.model_validate(split_data)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        raise ValueError(f"cannot load split assignments {split_path}: {exc}") from exc

    try:
        return GoldenDataset(questions=questions, splits=splits)
    except ValidationError as exc:
        raise ValueError(f"invalid golden dataset: {exc}") from exc


def validate_dataset(dataset: GoldenDataset, corpus_root: Path) -> None:
    """Validate unique ids, complete splits, and page/anchor references."""
    # Revalidate even if a caller has mutated a model after construction.
    try:
        dataset = GoldenDataset.model_validate(dataset.model_dump())
    except ValidationError as exc:
        raise ValueError(f"invalid golden dataset: {exc}") from exc

    question_ids = [question.id for question in dataset.questions]
    question_counts = Counter(question_ids)
    duplicates = sorted(question_id for question_id, count in question_counts.items() if count > 1)
    if duplicates:
        raise ValueError(f"duplicate question id(s): {', '.join(duplicates)}")

    split_ids = [
        question_id
        for split_name in ("dev", "heldout", "ci_subset")
        for question_id in getattr(dataset.splits, split_name)
    ]
    split_counts = Counter(split_ids)
    repeated_split_ids = sorted(
        question_id for question_id, count in split_counts.items() if count > 1
    )
    if repeated_split_ids:
        raise ValueError(
            f"question id(s) assigned to multiple splits: {', '.join(repeated_split_ids)}"
        )

    known_ids = set(question_ids)
    unknown_ids = sorted(set(split_ids) - known_ids)
    missing_ids = sorted(known_ids - set(split_ids))
    if unknown_ids:
        raise ValueError(
            f"split assignments reference unknown question id(s): {', '.join(unknown_ids)}"
        )
    if missing_ids:
        raise ValueError(f"question id(s) missing split assignment: {', '.join(missing_ids)}")

    root = corpus_root.resolve()
    anchors_by_page: dict[Path, set[str]] = {}
    for question in dataset.questions:
        for location in question.gold_locations:
            page = (root / location.path).resolve()
            if not page.is_relative_to(root):
                raise ValueError(
                    f"question {question.id}: corpus path escapes corpus root: {location.path}"
                )
            if not page.is_file():
                raise ValueError(f"question {question.id}: missing corpus page: {location.path}")
            if page not in anchors_by_page:
                anchors_by_page[page] = _section_anchors(page)
            if location.anchor[1:] not in anchors_by_page[page]:
                raise ValueError(
                    f"question {question.id}: missing section anchor "
                    f"{location.anchor} in {location.path}"
                )


def _section_anchors(page: Path) -> set[str]:
    text = page.read_text(encoding="utf-8")
    text = re.sub(r"\A---\s*\n.*?\n---\s*\n", "", text, count=1, flags=re.DOTALL)
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    for heading in re.finditer(r"^#{1,6}\s+(.+?)\s*#*\s*$", text, flags=re.MULTILINE):
        title = heading.group(1).strip()
        explicit_anchor = re.search(r"\s*\{\s*#([^}]+?)\s*\}\s*$", title)
        if explicit_anchor:
            anchors.add(explicit_anchor.group(1))
            continue
        slug = re.sub(r"[^\w-]", "", re.sub(r"\s+", "-", title.lower()))
        occurrence = counts.get(slug, 0)
        counts[slug] = occurrence + 1
        anchors.add(slug if occurrence == 0 else f"{slug}-{occurrence}")
    return anchors
