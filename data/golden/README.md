# Golden set labeling guidelines

The golden set is human-authored. Each JSONL record should have a stable
question identifier, a question, and the expected answer and/or supporting
source references required by the evaluation task.

Keep development, held-out, and CI-subset membership in `split.json`, using
the stable identifiers from `golden.jsonl`. Do not use held-out examples to
tune the pipeline. Review labels and source references for correctness before
committing changes.
