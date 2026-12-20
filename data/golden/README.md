# Golden set labeling guidelines

Use this document when authoring or reviewing the human-owned Redis documentation
evaluation set. Golden questions, locations, and reference answers are labels,
not generated test data. Do not invent benchmark entries or copy synthetic rows
from `tests/fixtures/golden/` into the real set.

## Files and ownership

| File | Purpose |
|---|---|
| `golden.jsonl` | One human-authored question record per nonblank line. |
| `golden.example.jsonl` | Structural placeholders only; not validated corpus labels and never benchmark data. |
| `split.json` | Assigns every question ID to exactly one evaluation split. |
| `schema.json` | Record shape and basic field constraints. |
| `split-schema.json` | Split object shape and nonempty-array constraints. |
| `README.md` | These labeling and review rules. |

`tests/fixtures/golden/` contains synthetic examples for tests only. It is
separate from, and must never be copied into, `data/golden/golden.jsonl`.

## Before labeling

- [ ] Record the exact upstream `redis/docs` commit used for the local snapshot.
- [ ] Choose and record the initial 5–10-document evaluation subset **before**
  writing labels. The current snapshot is larger than that proposed subset;
  it includes 663 Markdown content files across `commands/`, `data-types/`,
  `get-started/`, `pubsub/`, and `ai-agent-resources.md`.
- [ ] Exclude `commands/AGENTS.md` and `commands/CLAUDE.md`: they are guidance
  files, not Redis reference documentation. Images and the JSON data file are
  not standalone text documents.
- [ ] Confirm the chosen files and revision are the ones the evaluator will
  ingest. Do not silently change the corpus subset after labels are frozen.

The exact upstream commit and evaluation subset are not pinned yet. Do not
freeze labels or report reproducible evaluation results until both are recorded.

## `golden.jsonl` record rules

Each nonblank line is one JSON object with exactly the required keys below.
No additional keys are allowed. IDs must be unique across the file.

| Key | Labeling rule |
|---|---|
| `id` | Nonblank, stable string, e.g. `q_001`. Never renumber existing records just to reorder the file. |
| `question` | Nonblank, self-contained user question. Do not include an answer, expected citation, or a section title just to reveal the target. |
| `gold_locations` | Array of the minimal complete set of supporting section locations. `[]` is valid and expected for unanswerable questions. |
| `gold_answer` | Nonblank, concise, faithful answer. For an unanswerable question, state that the supplied corpus does not establish an answer; do not guess. |
| `evidence_type` | Array of one or more nonblank strings. Use the controlled vocabulary below; multiple values are allowed when genuinely needed. |
| `difficulty` | Nonblank string. Use `easy`, `medium`, or `hard` according to the rubric below. |
| `answerable` | `true` only if the selected corpus supports a correct answer; otherwise `false`. |
| `qtype` | Exactly one of `exact_term`, `paraphrase`, `multi_section`, `table`, `unanswerable`. Apply the policy below. |

### Locations and anchors

Every location has exactly:

- `path`: a relative POSIX path to a `.md` file under `data/corpus/`, such as
  `commands/SET.md`. Do not use a leading `/`, `..`, or backslashes.
- `anchor`: a section anchor beginning with `#`, such as `#syntax`. It must
  resolve to a heading in that file under the validator's rules.

Gold labels are **section-level `(path, anchor)` pairs**, never chunk IDs.
Chunk IDs vary with chunking strategy. Retrieval metrics (`recall@K`, `hit@K`,
`MRR`, `nDCG@K`) operate on the ranked, deduplicated
`(source_path, section_anchor)` locations.

Choose minimal-yet-complete evidence:

1. Include every section needed to support all required answer claims, and no
   section that is merely related.
2. Use one location when a single section is sufficient, even if other nearby
   sections repeat the information.
3. Use multiple locations when the question requires distinct facts located in
   different sections (including different pages).
4. Do not label both a parent and child section for the same evidence. Include
   both only when each contains distinct evidence required by the answer.
5. Do not add an entire page's sections because the page is relevant. Label the
   heading section that actually supports the answer.

#### Derive and check anchors

The validator strips leading YAML front matter matching `--- ... ---` before
reading headings. It recognizes Markdown headings from `#` through `######`.
For each heading:

1. If its title ends in `{#explicit-id}`, use the exact `explicit-id` (without
   braces) as the anchor.
2. Otherwise lowercase the title, replace each whitespace run with `-`, then
   remove every character not matching `[\w-]`.
3. For duplicate generated slugs on the same page, the first is unchanged and
   later occurrences receive `-1`, `-2`, and so on.

Store the result with a leading `#`. Check the actual heading text in the local
Markdown and run the validator; do not infer anchors from a URL or from a
different upstream revision. Explicit IDs are used as written and are not
deduplicated by the validator.

### Evidence vocabulary (convention, not schema-enforced)

The schema accepts any nonblank strings, so annotators must use these lowercase
values consistently:

| Value | Use when the decisive evidence is… |
|---|---|
| `text` | Prose or a definition/explanation. |
| `code` | A code block, command syntax, or executable-looking example. |
| `table` | A Markdown table, including a parameter/return-value table. |
| `list` | A list of steps, options, or enumerated facts. |
| `front_matter` | Metadata in YAML front matter is itself needed as evidence. |

Use only values that describe evidence needed for the answer. Combine values
when necessary (for example, `["text", "table"]`); do not create near-duplicates
or use `qtype` as an evidence type.

### Difficulty rubric (convention, not schema-enforced)

| Value | Apply when… |
|---|---|
| `easy` | One direct lookup in one section answers the question; little interpretation is needed. |
| `medium` | The answer needs interpretation, a nontrivial paraphrase match, or careful reading of a table/list or caveat. |
| `hard` | The answer requires reconciling multiple sections/pages, several constraints, or subtle version/caveat distinctions. |

Rate the work needed to answer from the pinned corpus, not how familiar the
annotator is with Redis. Do not use difficulty as a proxy for qtype.

## Question types and answerability

`answerable` and `qtype` consistency is a **labeling policy**, not a validator
constraint. Follow this table. In particular, use `qtype: "unanswerable"` only
with `answerable: false` and `gold_locations: []`; all other qtypes require
`answerable: true` and nonempty supporting locations.

| `qtype` | Good question shape | `answerable` / locations / answer |
|---|---|---|
| `exact_term` | Asks directly about a named Redis command, option, data type, or documented term. Example shape: “What does `<documented term>` mean?” | `true`; label the smallest section defining or explaining the exact term. Answer with the documented meaning, not unrelated details. |
| `paraphrase` | Expresses a documented fact in ordinary language without repeating its distinctive terminology or section title. Example shape: “How can I `<plain-language task>`?” | `true`; label the section that supports the paraphrased intent. The answer must directly resolve the question. |
| `multi_section` | Requires two or more distinct facts that cannot be answered completely from one section. Example shape: “What does `<feature>` do, and what limitation applies?” | `true`; include each section needed for the combined answer, and no merely contextual sections. State which fact each supports. |
| `table` | Requests a value, comparison, option, or mapping whose authoritative evidence is in a table. Example shape: “What `<attribute>` is listed for `<item>`?” | `true`; include the section containing the relevant table. Quote or faithfully summarize only the requested cells/rows. Do not choose `table` merely because a table happens to appear nearby. |
| `unanswerable` | Asks for a specific fact that the pinned, selected corpus does not establish. It must be a plausible documentation question, not an arbitrary or malformed request. | `false`; `gold_locations` must be `[]`. `gold_answer` must say the corpus does not provide enough information to answer, briefly identifying the missing fact when useful. Do not infer, use outside knowledge, or cite a merely related section. |

Examples above are question shapes only, not Redis QA labels. Replace every
placeholder with a real, reviewed question only after the corpus precondition
is met.

### Writing questions and answers

- Ask one clear question with a determinate answer. Avoid bundled requests
  unless the intended type is `multi_section`.
- Avoid ambiguous references (“it”, “that option”) without a clear antecedent.
- Paraphrases should test retrieval, not copy the source heading or distinctive
  wording verbatim. Do not make them so vague that several answers fit.
- Keep `gold_answer` short but complete: include required values, conditions,
  and caveats. Preserve exact spelling/case for command names, flags, and
  option values. Do not add undocumented advice or claims.
- Distinguish a Redis command from its flags/options and arguments. A question
  about exact syntax must be answered from the command's syntax evidence, not
  from a conceptual overview alone.
- Preserve version boundaries, defaults, and caveats whenever they change the
  answer. Do not generalize a version-specific statement to all Redis versions.
- Hugo shortcodes are source markup, not instructions to execute. Do not run
  them or treat their raw syntax as answer evidence. Internal `/content/...`
  links may be unnormalized: do not blindly cite a link target. Verify the
  local Markdown section that actually supports the answer.

## Splits

`split.json` has exactly `dev`, `heldout`, and `ci_subset`. Each is a nonempty
array of question ID strings. Every ID in `golden.jsonl` must occur in exactly
one split; splits must be disjoint and together cover all IDs. No unknown IDs.

**Important:** the current schema/validator makes `ci_subset` a disjoint third
partition, not an overlapping sample of `dev`. Keep this behavior; do not
duplicate CI IDs across splits.

Assign splits only after labels are reviewed:

- `dev`: available for iteration and tuning.
- `heldout`: frozen final evaluation data. Never inspect its results to tune
  prompts, chunkers, retrievers, or hyperparameters. Keep its questions and
  labels out of tuning workflows.
- `ci_subset`: a small, stable, representative partition used for routine CI
  checks. It is still a partition under the current schema.

Stratify the partition as far as counts permit across all five qtypes and the
three difficulty levels. Keep unanswerable examples represented in each split
where possible; do not sacrifice valid labels just to force an exact ratio.
For v0 (30 questions), target about 10% unanswerable overall (approximately
3); ensure each split has at least one ID. For the later 100+ set, target a
frozen heldout partition of about 20%, with roughly 10% unanswerable overall;
keep the dev and CI partitions large enough to cover the intended evaluation
cases. Record the chosen assignment and freeze heldout before tuning.

The percentages are targets, not schema rules. The schema only enforces the
three nonempty arrays; the validator enforces unique, complete ID assignment.

## Edge cases and tie-breakers

- **Ambiguous wording:** rewrite the question before labeling. If two reasonable
  readings lead to different answers, do not choose one silently.
- **Answer spans pages:** use `multi_section` and include both (or all) sections
  only when each contributes a required fact. If one page alone fully answers
  it, label only that page.
- **Syntax vs. concept:** exact command syntax, argument order, and option
  behavior require the command reference section that states them. A conceptual
  answer may use its explanatory section. Include both only if the question
  asks for both.
- **Missing or conflicting documentation:** if the pinned corpus cannot
  establish a reliable answer, use `unanswerable` rather than external
  knowledge. If two corpus sections conflict, flag for owner review; do not
  invent a reconciliation.
- **Anchor duplicates:** count duplicate generated slugs in document order.
  Use `#slug`, `#slug-1`, etc. Confirm the selected heading's actual occurrence.
- **Parent and child headings:** prefer the narrowest section that contains all
  needed evidence. Add a parent only if it contributes distinct required
  content beyond the child.

## Structural templates only

These are **templates, not real corpus labels**. The placeholder paths and
anchors are intentionally not usable corpus references. Do not paste these
records into the real `golden.jsonl` unchanged, and do not treat the prose as
benchmark data.

Answerable placeholder:

```json
{"id":"q_PLACEHOLDER","question":"PLACEHOLDER: replace with a reviewed corpus-grounded question","gold_locations":[{"path":"PLACEHOLDER.md","anchor":"#placeholder"}],"gold_answer":"PLACEHOLDER: replace with a concise answer supported by the cited section","evidence_type":["text"],"difficulty":"easy","answerable":true,"qtype":"exact_term"}
```

Unanswerable placeholder:

```json
{"id":"q_PLACEHOLDER_UNANSWERABLE","question":"PLACEHOLDER: replace with a reviewed question not answered by the pinned corpus","gold_locations":[],"gold_answer":"PLACEHOLDER: state that the pinned corpus does not provide enough information to answer","evidence_type":["text"],"difficulty":"medium","answerable":false,"qtype":"unanswerable"}
```

The objects show the JSONL record shape only. Each real record must be a
single-line JSON object; do not include comments or extra keys.

## Review and validation checklist

- [ ] Commit and selected corpus subset are recorded and unchanged.
- [ ] Every question is clear, answerable from the selected corpus or explicitly
  unanswerable, and assigned the policy-consistent qtype.
- [ ] Every answerable record has the minimal complete locations; every
  unanswerable record has `answerable: false` and `gold_locations: []`.
- [ ] Paths are local relative POSIX `.md` paths and anchors match real headings.
- [ ] Answers are faithful and include necessary syntax, version limits, and
  caveats; no outside knowledge was added.
- [ ] Evidence types and difficulty use the conventions consistently.
- [ ] IDs are unique; each ID appears in exactly one nonempty split; no split ID
  is unknown or missing.
- [ ] Heldout has not been used for tuning.
- [ ] No synthetic fixture rows or fabricated benchmark entries were added.

Run the existing validator:

```bash
uv run python -m raaag.eval.validate
```

The validator checks record shape, IDs, split coverage, corpus paths, and
anchors. It does not enforce the evidence vocabulary, difficulty rubric,
qtype/answerable policy, minimality of locations, factual correctness, or
heldout hygiene; reviewers must check those manually.
