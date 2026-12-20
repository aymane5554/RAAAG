# Corpus manifest

## Source

- Repository: [`redis/docs`](https://github.com/redis/docs) (`git@github.com:redis/docs.git`)
- Snapshot: the exact upstream commit used for this import was not recorded. Record
  the commit before using results as a reproducible baseline; `main` is not a
  stable revision.
- License and usage: the upstream GitHub repository reports `Other` /
  `NOASSERTION` for its license. Review the upstream [`LICENSE`](https://github.com/redis/docs/blob/main/LICENSE)
  and any content-specific terms before redistributing this snapshot. Permission
  has not been established by this manifest.

## Imported snapshot

The local snapshot is a selected subset of the upstream documentation, not the
entire repository. The imported Markdown keeps its Hugo front matter and
Markdown body:

| Local path | Contents | Markdown files |
|---|---|---:|
| `commands/` | Redis command reference | 607 |
| `data-types/` | Redis data type documentation | 41 |
| `get-started/` | Getting-started guides and search tutorial | 11 |
| `pubsub/` | Pub/sub documentation | 3 |
| `ai-agent-resources.md` | Redis AI-agent documentation | 1 |

This is 663 content Markdown files. `commands/AGENTS.md` and
`commands/CLAUDE.md` are repository guidance files, not Redis reference
content; exclude them from ingestion. The snapshot also includes 42 image
assets and one JSON data file; these are not standalone text documents.

## Processing notes

- Preserve each source-relative path, front matter metadata, heading hierarchy,
  and section anchor so citations can point back to the matching upstream file
  at a pinned commit.
- Internal links still use the upstream `/content/...` form and have not been
  normalized. Resolve or preserve them consistently during parsing.
- Do not execute Hugo templates, shortcodes, scripts, or embedded code while
  parsing the Markdown.
- This snapshot is much larger than the 5–10-document sample proposed in
  `PLAN.md`; choose and record the initial evaluation subset before authoring
  the golden set.
