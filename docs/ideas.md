# Out-of-scope ideas

Use this file as a parking lot for ideas that are not part of the current
implementation scope.

## Deferred from Phase 2 (single-pipeline simplification, 2026-12-22)

- PostgreSQL `ts_rank` lexical retrieval baseline (lacks corpus-level IDF).
- Weighted-score fusion comparison against RRF.
- Additional chunkers (recursive, dedicated structure-aware table handling,
  semantic) and multi-strategy `chunks.strategy` coexistence.
- ANN vs exact-scan `ef_search` recall/latency sweep script.
- Query rewriting / query expansion.
- Expanding the golden set to 100+ questions.
- LLM-judge faithfulness/relevance calibration against human grades.
- Full multi-strategy ablation matrix (`docs/results/ABLATIONS.md`).
