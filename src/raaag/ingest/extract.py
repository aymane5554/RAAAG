"""Safe extraction of section-level records from Markdown documents."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote

import yaml

_HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_EXPLICIT_ANCHOR_PATTERN = re.compile(r"\s*\{\s*#([^}]+?)\s*\}\s*$")
_FRONT_MATTER_MARKER = "---"


class IngestionError(ValueError):
    """Raised when a document cannot be safely parsed or lacks provenance."""


@dataclass(frozen=True)
class DocumentSection:
    """A heading-scoped document section with its source provenance."""

    source_path: str
    section_anchor: str
    heading_path: tuple[str, ...]
    content: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class _Heading:
    """A parsed heading and its source line."""

    line_number: int
    level: int
    title: str
    anchor: str
    heading_path: tuple[str, ...]


def parse_markdown(
    text: str,
    *,
    source_path: str,
    source_url: str,
    source_revision: str,
) -> list[DocumentSection]:
    """Parse Markdown into heading sections without executing source content.

    Front matter is parsed with PyYAML's safe loader. Section anchors follow
    the golden-set validator's explicit-ID and duplicate-slug rules. A
    document without headings or with malformed front matter is rejected.
    """
    if not source_path or not source_url or not source_revision:
        raise IngestionError("source path, source URL, and source revision are required")

    body, front_matter = _split_front_matter(text)
    lines = body.splitlines()
    headings: list[_Heading] = []
    hierarchy: list[tuple[int, str]] = []
    generated_anchor_counts: dict[str, int] = {}

    for line_number, line in enumerate(lines):
        match = _HEADING_PATTERN.match(line)
        if match is None:
            continue

        level = len(match.group(1))
        title = match.group(2).strip()
        explicit_match = _EXPLICIT_ANCHOR_PATTERN.search(title)
        if explicit_match is not None:
            anchor = explicit_match.group(1).strip()
            title = title[: explicit_match.start()].strip()
        else:
            slug = re.sub(r"[^\w-]", "", re.sub(r"\s+", "-", title.lower()))
            occurrence = generated_anchor_counts.get(slug, 0)
            generated_anchor_counts[slug] = occurrence + 1
            anchor = slug if occurrence == 0 else f"{slug}-{occurrence}"

        while hierarchy and hierarchy[-1][0] >= level:
            hierarchy.pop()
        hierarchy.append((level, title))
        headings.append(
            _Heading(
                line_number=line_number,
                level=level,
                title=title,
                anchor=anchor,
                heading_path=tuple(item[1] for item in hierarchy),
            )
        )

    if not headings:
        raise IngestionError(f"Markdown document has no headings: {source_path}")

    sections: list[DocumentSection] = []
    for index, heading in enumerate(headings):
        end_line = len(lines)
        for next_heading in headings[index + 1 :]:
            if next_heading.level <= heading.level:
                end_line = next_heading.line_number
                break

        section_lines = lines[heading.line_number + 1 : end_line]
        if index == 0 and heading.line_number > 0:
            section_lines = lines[: heading.line_number] + section_lines
        content = "\n".join(section_lines).strip()
        sections.append(
            DocumentSection(
                source_path=source_path,
                section_anchor=f"#{heading.anchor}",
                heading_path=heading.heading_path,
                content=content,
                metadata={
                    "front_matter": front_matter,
                    "heading": heading.title,
                    "source_revision": source_revision,
                    "source_url": source_url,
                },
            )
        )
    return sections


def parse_markdown_file(
    path: Path,
    *,
    source_path: str,
    source_url: str,
    source_revision: str,
) -> list[DocumentSection]:
    """Read and parse a UTF-8 Markdown file with explicit provenance."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as error:
        raise IngestionError(f"cannot read Markdown document {path}: {error}") from error
    return parse_markdown(
        text,
        source_path=source_path,
        source_url=source_url,
        source_revision=source_revision,
    )


def parse_fastapi_corpus(
    corpus_dir: Path,
    *,
    source_revision: str,
) -> list[DocumentSection]:
    """Parse every Markdown file in the selected FastAPI tutorial snapshot.

    The local snapshot's relative paths map directly beneath FastAPI's
    `docs/en/docs/tutorial/` directory at the pinned revision.
    """
    if not corpus_dir.is_dir():
        raise IngestionError(f"FastAPI corpus directory does not exist: {corpus_dir}")

    sections: list[DocumentSection] = []
    for path in sorted(corpus_dir.rglob("*.md")):
        relative_path = PurePosixPath(*path.relative_to(corpus_dir).parts)
        source_path = str(PurePosixPath(corpus_dir.name) / relative_path)
        upstream_path = PurePosixPath("docs/en/docs/tutorial") / relative_path
        source_url = (
            "https://github.com/fastapi/fastapi/blob/"
            f"{quote(source_revision, safe='')}/{quote(str(upstream_path), safe='/')}"
        )
        sections.extend(
            parse_markdown_file(
                path,
                source_path=source_path,
                source_url=source_url,
                source_revision=source_revision,
            )
        )
    return sections


def _split_front_matter(text: str) -> tuple[str, dict[str, Any]]:
    """Remove and safely parse a leading YAML front-matter block."""
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != _FRONT_MATTER_MARKER:
        return text, {}

    closing_line = next(
        (
            index
            for index, line in enumerate(lines[1:], start=1)
            if line.strip() in {_FRONT_MATTER_MARKER, "..."}
        ),
        None,
    )
    if closing_line is None:
        raise IngestionError("front matter starts with '---' but has no closing delimiter")

    yaml_text = "".join(lines[1:closing_line])
    try:
        metadata = yaml.safe_load(yaml_text)
    except yaml.YAMLError as error:
        raise IngestionError(f"invalid YAML front matter: {error}") from error
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise IngestionError("YAML front matter must contain a mapping")

    return "".join(lines[closing_line + 1 :]), metadata
