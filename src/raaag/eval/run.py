"""Reproducible dev/held-out evaluation runner."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from time import perf_counter
from typing import Any
from urllib.parse import quote
from uuid import uuid4

from sqlalchemy.orm import sessionmaker

from raaag.config import PipelineConfig, load_pipeline_config
from raaag.db.models import EvalRun
from raaag.db.session import create_session_factory
from raaag.embed.st import SentenceTransformerEmbedder
from raaag.eval.dataset import GoldenQuestion, load_dataset, validate_dataset
from raaag.eval.metrics import (
    answer_metrics,
    deduplicate_locations,
    mean_metrics,
    retrieval_metrics,
)
from raaag.generate.cite import generate_answer
from raaag.generate.llm import OpenRouterLLMClient
from raaag.generate.prompt import build_context, load_context_chunks
from raaag.ingest.chunkers.fixed_size import FixedSizeChunker
from raaag.ingest.pipeline import IngestionPipeline
from raaag.retrieve.base import Reranker, Retriever
from raaag.retrieve.dense import DenseRetriever
from raaag.retrieve.hybrid import HybridRetriever
from raaag.retrieve.lexical import BM25Retriever
from raaag.retrieve.rerank import CrossEncoderReranker
from raaag.telemetry import timed


def run_evaluation(config: PipelineConfig, split: str) -> dict[str, Any]:
    """Run the configured pipeline on one split and persist JSON/Markdown reports."""
    if split not in {"dev", "heldout", "ci_subset"}:
        raise ValueError(f"unknown evaluation split: {split}")

    dataset = load_dataset(config.golden_path, config.split_path)
    validate_dataset(dataset, config.corpus_root)
    questions_by_id = {question.id: question for question in dataset.questions}
    split_ids = getattr(dataset.splits, split)
    questions = [questions_by_id[question_id] for question_id in split_ids]

    llm = OpenRouterLLMClient(config.llm_model)
    if not llm.api_key:
        raise ValueError("set OPENROUTER_API_KEY before running a real evaluation")

    session_factory = create_session_factory()
    embedder = SentenceTransformerEmbedder(config.embedder_model)
    chunker = FixedSizeChunker(
        embedder,
        size=config.chunk_size,
        overlap=config.chunk_overlap,
    )
    ingestion = IngestionPipeline(
        session_factory,
        embedder,
        chunker,
        source_revision=config.source_revision,
    )
    _ensure_corpus_indexed(ingestion, config.corpus_root, config.source_revision)
    retriever = _build_retriever(config, session_factory, embedder)
    run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    question_results: dict[str, dict[str, Any]] = {}
    retrieval_rows: list[dict[str, float]] = []
    answer_rows: list[dict[str, float]] = []
    result_rows_by_type: dict[str, list[dict[str, Any]]] = {}
    latencies: list[float] = []
    input_tokens = 0
    output_tokens = 0

    for question in questions:
        result, retrieval_ms = _evaluate_question(
            question,
            run_id=run_id,
            config=config,
            retriever=retriever,
            session_factory=session_factory,
            tokenizer=chunker.tokenizer,
            llm=llm,
        )
        question_results[question.id] = result
        result_rows_by_type.setdefault(question.qtype, []).append(result)
        if question.answerable:
            retrieval_rows.append(result["retrieval_metrics"])
        answer_rows.append(result["answer_metrics"])
        latencies.append(retrieval_ms + result["generation_latency_ms"])
        input_tokens += result["input_tokens"]
        output_tokens += result["output_tokens"]

    overall_metrics = {
        **mean_metrics(retrieval_rows),
        **mean_metrics(answer_rows),
    }
    per_qtype = {
        qtype: _aggregate_question_results(results)
        for qtype, results in sorted(result_rows_by_type.items())
    }
    report = {
        "run_id": run_id,
        "git_sha": _git_sha(),
        "split": split,
        "config": config.model_dump(mode="json"),
        "metrics": overall_metrics,
        "per_qtype": per_qtype,
        "per_question": question_results,
        "latency_ms": {
            "p50": _nearest_rank(latencies, 0.50),
            "p95": _nearest_rank(latencies, 0.95),
        },
        "tokens": {"input": input_tokens, "output": output_tokens},
    }
    _write_report(report)
    _persist_report(session_factory, report)
    return report


def update_baseline(report: dict[str, Any], baseline_path: Path) -> None:
    """Write the two CI gate metrics from a completed real run."""
    if report["split"] != "dev":
        raise ValueError("the CI baseline must be created from the dev split")
    metrics = report["metrics"]
    baseline = {
        "run_id": report["run_id"],
        "split": report["split"],
        "recall@5": metrics["recall@5"],
        "citation_validity": metrics["citation_validity"],
        "tolerance": 0.03,
    }
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_path.write_text(json.dumps(baseline, indent=2, sort_keys=True) + "\n")


def _build_retriever(
    config: PipelineConfig,
    session_factory: sessionmaker[Any],
    embedder: SentenceTransformerEmbedder,
) -> Retriever:
    """Instantiate the retriever selected by `config.retriever`."""
    if config.retriever == "dense":
        return DenseRetriever(session_factory, embedder, ef_search=config.ef_search)
    if config.retriever == "bm25":
        return BM25Retriever(session_factory)
    if config.retriever == "hybrid":
        reranker: Reranker | None = None
        if config.reranker_model is not None:
            reranker = CrossEncoderReranker(session_factory, model_id=config.reranker_model)
        return HybridRetriever(
            [
                DenseRetriever(session_factory, embedder, ef_search=config.ef_search),
                BM25Retriever(session_factory),
            ],
            candidate_k=config.candidate_k,
            rrf_k=config.rrf_k,
            reranker=reranker,
        )
    raise ValueError(f"unsupported retriever: {config.retriever}")


def _retrieval_trace(config: PipelineConfig) -> tuple[str, dict[str, Any]]:
    """Return the retrieval_logs stage name and config payload."""
    if config.retriever == "bm25":
        return "lexical", {"k": config.top_k, "retriever": "bm25", "backend": "pg_search"}
    if config.retriever == "hybrid":
        return (
            "hybrid",
            {
                "k": config.top_k,
                "candidate_k": config.candidate_k,
                "rrf_k": config.rrf_k,
                "reranker_model": config.reranker_model,
                "ef_search": config.ef_search,
            },
        )
    return "dense", {"k": config.top_k, "ef_search": config.ef_search, "exact": False}


def _evaluate_question(
    question: GoldenQuestion,
    *,
    run_id: str,
    config: PipelineConfig,
    retriever: Retriever,
    session_factory: sessionmaker[Any],
    tokenizer: Any,
    llm: OpenRouterLLMClient,
) -> tuple[dict[str, Any], float]:
    stage, stage_config = _retrieval_trace(config)
    started = perf_counter()
    with timed(
        session_factory,
        run_id=run_id,
        query=question.question,
        stage=stage,
        config=stage_config,
    ) as timing:
        hits = retriever.retrieve(question.question, config.top_k)
        timing.chunk_ids = [hit.chunk_id for hit in hits]
        timing.scores = [hit.score for hit in hits]
    retrieval_ms = (perf_counter() - started) * 1000

    context_chunks = load_context_chunks(session_factory, hits)
    context = build_context(
        context_chunks,
        tokenizer=tokenizer,
        token_budget=config.context_token_budget,
    )
    with timed(
        session_factory,
        run_id=run_id,
        query=question.question,
        stage="generation",
        config={"model": config.llm_model},
    ) as timing:
        answer = generate_answer(question.question, context, llm, max_tokens=config.max_tokens)
        timing.chunk_ids = [hit.chunk_id for hit in hits]
        timing.scores = [hit.score for hit in hits]
        timing.input_tokens = answer.input_tokens
        timing.output_tokens = answer.output_tokens

    ranked_locations = deduplicate_locations(
        [(hit.source_path, hit.section_anchor) for hit in hits]
    )
    gold = {(location.path, location.anchor) for location in question.gold_locations}
    retrieval_values = retrieval_metrics(ranked_locations, gold, k=5) if question.answerable else {}
    supplied = {(source.source_path, source.section_anchor) for source in context.sources}
    citations = [(citation.source_path, citation.section_anchor) for citation in answer.citations]
    return (
        {
            "qtype": question.qtype,
            "answerable": question.answerable,
            "question": question.question,
            "answer": answer.answer,
            "insufficient_evidence": answer.insufficient_evidence,
            "gold_locations": sorted(gold),
            "ranked_locations": ranked_locations,
            "citations": citations,
            "retrieval_metrics": retrieval_values,
            "answer_metrics": answer_metrics(
                citations,
                supplied,
                gold,
                answerable=question.answerable,
                insufficient_evidence=answer.insufficient_evidence,
            ),
            "retrieval_latency_ms": round(retrieval_ms),
            "generation_latency_ms": answer.latency_ms,
            "input_tokens": answer.input_tokens,
            "output_tokens": answer.output_tokens,
        },
        retrieval_ms,
    )


def _aggregate_question_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    retrieval = [result["retrieval_metrics"] for result in results if result["answerable"]]
    answers = [result["answer_metrics"] for result in results]
    return {
        **mean_metrics(retrieval),
        **mean_metrics(answers),
        "question_count": len(results),
    }


def _ensure_corpus_indexed(
    ingestion: IngestionPipeline,
    corpus_root: Path,
    source_revision: str,
) -> None:
    """Idempotently ingest all selected local FastAPI Markdown pages."""
    fastapi_root = corpus_root / "fastapi"
    if not fastapi_root.is_dir():
        raise ValueError(f"FastAPI corpus directory does not exist: {fastapi_root}")
    for path in sorted(fastapi_root.rglob("*.md")):
        relative = PurePosixPath(*path.relative_to(fastapi_root).parts)
        source_path = str(PurePosixPath("fastapi") / relative)
        upstream_path = PurePosixPath("docs/en/docs/tutorial") / relative
        source_url = (
            "https://github.com/fastapi/fastapi/blob/"
            f"{quote(source_revision, safe='')}/{quote(str(upstream_path), safe='/')}"
        )
        ingestion.ingest(path, source_path=source_path, source_url=source_url)


def _write_report(report: dict[str, Any], output_dir: Path = Path("docs/results")) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = report["run_id"]
    (output_dir / f"{run_id}.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    lines = [
        f"# Evaluation {run_id}",
        "",
        f"- Split: `{report['split']}`",
        f"- Git SHA: `{report['git_sha']}`",
        "",
        "| Metric | Overall |",
        "|---|---:|",
    ]
    lines.extend(
        f"| {metric} | {value:.4f} |"
        for metric, value in report["metrics"].items()
        if isinstance(value, (int, float))
    )
    lines.extend(
        [
            "",
            f"Latency p50/p95: {report['latency_ms']['p50']} / {report['latency_ms']['p95']} ms",
            f"Tokens input/output: {report['tokens']['input']} / {report['tokens']['output']}",
            "",
            "## By question type",
            "",
            "| Type | Questions | Recall@5 | Citation validity | Abstention accuracy |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for qtype, metrics in report["per_qtype"].items():
        recall = f"{metrics['recall@5']:.4f}" if "recall@5" in metrics else "n/a"
        lines.append(
            f"| {qtype} | {metrics['question_count']} | "
            f"{recall} | "
            f"{metrics.get('citation_validity', 0.0):.4f} | "
            f"{metrics.get('abstention_accuracy', 0.0):.4f} |"
        )
    (output_dir / f"{run_id}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _persist_report(session_factory: sessionmaker[Any], report: dict[str, Any]) -> None:
    with session_factory.begin() as session:
        session.add(
            EvalRun(
                run_id=report["run_id"],
                config=report["config"],
                split=report["split"],
                metrics=report["metrics"],
                per_question={
                    "results": report["per_question"],
                    "per_qtype": report["per_qtype"],
                },
                git_sha=report["git_sha"],
            )
        )


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(f"cannot determine current git revision: {error}") from error


def _nearest_rank(values: list[float], percentile: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    rank = max(1, int(len(ordered) * percentile + 0.999999))
    return round(ordered[min(rank - 1, len(ordered) - 1)])


def main() -> None:
    """Command-line entry point for real evaluation runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "heldout", "ci_subset"), required=True)
    parser.add_argument("--update-baseline", action="store_true")
    arguments = parser.parse_args()
    config = load_pipeline_config(arguments.config)
    report = run_evaluation(config, arguments.split)
    if arguments.update_baseline:
        update_baseline(report, Path("eval/baseline.json"))
    print(
        f"run_id={report['run_id']} split={report['split']} "
        f"recall@5={report['metrics'].get('recall@5', 0.0):.4f} "
        f"citation_validity={report['metrics']['citation_validity']:.4f}"
    )


if __name__ == "__main__":
    main()
