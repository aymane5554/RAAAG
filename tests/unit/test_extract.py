from pathlib import Path

import pytest

from raaag.ingest.extract import (
    IngestionError,
    parse_fastapi_corpus,
    parse_markdown,
    parse_markdown_file,
)

REVISION = "deddb98ff24b5123941711ccd0612137c3638d5a"


def test_parse_markdown_preserves_front_matter_hierarchy_and_provenance() -> None:
    sections = parse_markdown(
        """---
title: Example document
tags:
  - guide
---
Introductory text.

# Main heading { #main }
Main body.

## Child heading
Child body.

# Final heading
Final body.
""",
        source_path="fastapi/example.md",
        source_url=f"https://github.com/fastapi/fastapi/blob/{REVISION}/docs/en/docs/example.md",
        source_revision=REVISION,
    )

    assert [section.section_anchor for section in sections] == [
        "#main",
        "#child-heading",
        "#final-heading",
    ]
    assert sections[0].heading_path == ("Main heading",)
    assert sections[1].heading_path == ("Main heading", "Child heading")
    assert "Introductory text." in sections[0].content
    assert "Child body." in sections[0].content
    assert sections[1].content == "Child body."
    assert sections[2].content == "Final body."
    assert sections[0].metadata["front_matter"] == {
        "title": "Example document",
        "tags": ["guide"],
    }
    assert sections[0].metadata["source_revision"] == REVISION
    assert sections[0].metadata["source_url"].endswith("/docs/en/docs/example.md")
    assert all(section.source_path == "fastapi/example.md" for section in sections)


def test_parse_markdown_deduplicates_generated_anchors_like_golden_validator() -> None:
    sections = parse_markdown(
        "# Repeat\nFirst.\n# Repeat\nSecond.\n",
        source_path="fastapi/repeat.md",
        source_url="https://example.test/repeat.md",
        source_revision=REVISION,
    )

    assert [section.section_anchor for section in sections] == ["#repeat", "#repeat-1"]


@pytest.mark.parametrize(
    ("markdown", "message"),
    [
        ("---\ntitle: [unterminated\n---\n# Heading\nBody", "invalid YAML"),
        ("---\n- one\n- two\n---\n# Heading\nBody", "must contain a mapping"),
        ("---\ntitle: Missing closer\n# Heading\nBody", "no closing delimiter"),
        ("Body without a heading", "has no headings"),
    ],
)
def test_parse_markdown_rejects_malformed_documents(markdown: str, message: str) -> None:
    with pytest.raises(IngestionError, match=message):
        parse_markdown(
            markdown,
            source_path="fastapi/bad.md",
            source_url="https://example.test/bad.md",
            source_revision=REVISION,
        )


def test_parse_markdown_file_rejects_non_utf8_input(tmp_path: Path) -> None:
    path = tmp_path / "invalid.md"
    path.write_bytes(b"\xff")

    with pytest.raises(IngestionError, match="cannot read Markdown document"):
        parse_markdown_file(
            path,
            source_path="fastapi/invalid.md",
            source_url="https://example.test/invalid.md",
            source_revision=REVISION,
        )


def test_parse_fastapi_corpus_emits_revision_pinned_urls(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "fastapi"
    corpus_dir.mkdir()
    (corpus_dir / "guide.md").write_text("# Guide\nBody.\n", encoding="utf-8")

    sections = parse_fastapi_corpus(corpus_dir, source_revision=REVISION)

    assert len(sections) == 1
    assert sections[0].source_path == "fastapi/guide.md"
    assert sections[0].metadata["source_url"] == (
        f"https://github.com/fastapi/fastapi/blob/{REVISION}/docs/en/docs/tutorial/guide.md"
    )
