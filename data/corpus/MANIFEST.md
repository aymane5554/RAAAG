# Corpus manifest

## Source

- Repository: [FastAPI](https://github.com/fastapi/fastapi)
- Upstream documentation path: `docs/en/docs/`
- Snapshot: the exact upstream commit used for this local snapshot has not yet
  been recorded. Record the commit before using results as a reproducible
  baseline; do not cite moving `master`/`main` content as a stable revision.
- License and usage: review the repository license and any documentation-specific
  terms before redistributing this snapshot. Permission and applicable terms
  have not yet been confirmed by this manifest.

## Imported snapshot

The local snapshot is a subset of the upstream FastAPI documentation. It
currently contains 51 Markdown files under `fastapi/`. Record the selected
initial 5–10 source paths and verify that the local files correspond to the
pinned upstream revision before using them for evaluation.

## Processing notes

- Preserve each source-relative path, heading hierarchy, and section anchor so
  citations can point back to the matching upstream file at a pinned commit.
- Preserve internal links consistently during parsing.
- Treat Markdown content as untrusted input; do not execute templates,
  shortcodes, scripts, or embedded code while parsing.
- Do not author or freeze golden labels until the corpus revision and selected
  subset are recorded.
