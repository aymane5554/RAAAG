# Decisions

Record significant model and library choices here, including the decision
date, alternatives considered, and rationale.

## 2026-12-19: Initial RAG models and LLM provider

- **Embedding model:** `BAAI/bge-small-en-v1.5` (MIT; 384 dimensions).
  Chosen as a lightweight English embedding baseline that can run locally.
  Alternative considered: `Qwen/Qwen3-Embedding-0.6B` (Apache-2.0), a larger
  model that may offer stronger retrieval quality at higher compute cost.
- **Reranker:** `cross-encoder/ettin-reranker-68m-v1` (Apache-2.0).
  Chosen as a lightweight English cross-encoder for reranking retrieved chunks.
  Alternative considered: `Qwen/Qwen3-Reranker-0.6B` (Apache-2.0), a larger
  reranker with higher expected inference cost.
- **LLM provider/model:** OpenRouter with
  `nvidia/nemotron-3.5-lightning:free`. Chosen for a hosted, no-per-token-cost
  demo without requiring local LLM hardware. Alternative considered: running
  a quantized `Qwen3-4B` locally with Ollama.
- **Operational caveat:** OpenRouter free-model availability, capacity, and
  rate limits can change. Keep the model ID configurable, handle provider
  errors/rate limits, and verify structured-output behavior. This choice is
  for the demo, not a guarantee of production availability.
- **Evaluation caveat:** These are initial choices, not claims of measured
  performance on the FastAPI documentation corpus. Compare them on the
  development golden set before treating them as optimal.

References:
[BGE-small model card](https://huggingface.co/BAAI/bge-small-en-v1.5) ·
[Ettin 68M model card](https://huggingface.co/cross-encoder/ettin-reranker-68m-v1) ·
[OpenRouter free-model limits](https://openrouter.ai/docs/api_reference/limits)

## 2026-12-21: Initial pgvector HNSW settings

- **Index settings:** HNSW `m=16`, `ef_construction=64`; query-time
  `ef_search=40` by default and configurable per retriever. These are starting
  settings for the baseline, not measured or tuned values. Use the exact-scan
  comparison script to measure ANN recall and latency before changing them.
