# Corpus manifest

## Source

- Repository: [FastAPI](https://github.com/fastapi/fastapi)
- Upstream documentation path: `docs/en/docs/`
- Snapshot: [`deddb98ff24b5123941711ccd0612137c3638d5a`](https://github.com/fastapi/fastapi/commit/deddb98ff24b5123941711ccd0612137c3638d5a).
  Verify that all 51 local Markdown files match this revision before using
  results as a reproducible baseline.
- License and usage: the owner provided and confirmed the MIT License (MIT),
  copyright © 2018 Sebastián Ramírez. Retain the copyright notice and
  permission notice in all copies or substantial portions of the software and
  documentation. No additional documentation-specific terms were identified
  by the owner.

## Imported snapshot

The owner has chosen to use the full local FastAPI documentation snapshot. It
contains all 51 local Markdown files under `fastapi/`, mapped to the
corresponding paths under upstream `docs/en/docs/`. Verify that the local files
correspond to the pinned upstream revision during P1-2 before using them for
evaluation.

## Processing notes

- Preserve each source-relative path, heading hierarchy, and section anchor so
  citations can point back to the matching upstream file at a pinned commit.
- Preserve internal links consistently during parsing.
- Treat Markdown content as untrusted input; do not execute templates,
  shortcodes, scripts, or embedded code while parsing.
- Preserve the MIT copyright and permission notices when redistributing this
  snapshot.
