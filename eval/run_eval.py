from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

from app.answering import answer_question
from app.config import settings
from app.llm.client import LLMError, LLMRateLimitError, Provider
from app.worker import process, set_status
from app.db import pool


ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "eval" / "corpus"
QUESTIONS_FILE = ROOT / "eval" / "questions.jsonl"
RESULTS_FILE = ROOT / "eval" / "results.json"
METHODS = ("keyword", "vector", "hybrid")
QUESTION_INTERVAL_SECONDS = 7
RATE_LIMIT_RETRY_SECONDS = 60
MAX_RATE_LIMIT_RETRIES = 3


def load_questions() -> list[dict[str, Any]]:
    questions = [
        json.loads(line)
        for line in QUESTIONS_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(questions) < 34:
        raise ValueError("Evaluation requires at least 34 labeled questions")
    for question in questions:
        required = {"id", "question", "expected_docs", "answerable", "conflict"}
        if not required.issubset(question):
            raise ValueError(f"Question {question.get('id')} is missing labels")
    return questions


def index_corpus() -> None:
    for path in sorted(CORPUS_DIR.glob("*.md")):
        content = path.read_bytes()
        content_hash = hashlib.sha256(content).hexdigest()
        with pool.connection() as connection:
            existing = connection.execute(
                "SELECT content_hash FROM documents WHERE name = %s",
                (path.name,),
            ).fetchone()
        if existing is not None and existing[0] == content_hash:
            continue

        with pool.connection() as connection:
            job_id = connection.execute(
                """
                INSERT INTO jobs (file_name, content, status)
                VALUES (%s, %s, 'queued')
                RETURNING id
                """,
                (path.name, content),
            ).fetchone()[0]
        job = {"id": job_id, "file_name": path.name, "content": content}
        try:
            process(job)
            set_status(job_id, "done")
        except Exception as error:
            set_status(job_id, "failed", str(error))
            raise


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def _format_percent(value: float | None) -> str:
    return f"{value:.1%}" if value is not None else "N/A"


def _format_rate(value: float | None, numerator: int, denominator: int) -> str:
    percentage = _format_percent(value)
    return f"{percentage} ({numerator}/{denominator})"


def _format_seconds(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "N/A"


def _format_tokens(value: float | None) -> str:
    return f"{value:.1f}" if value is not None else "N/A"


def _evaluate_question(
    question: dict[str, Any],
    method: str,
    provider: Provider,
) -> dict[str, Any]:
    result = None
    error_text = ""
    elapsed = 0.0
    retries = 0
    while True:
        started = time.perf_counter()
        try:
            result = answer_question(
                question["question"],
                provider=provider,
                retrieval_method=method,
                top_k=5,
            )
        except LLMRateLimitError as error:
            elapsed += time.perf_counter() - started
            if retries == MAX_RATE_LIMIT_RETRIES:
                error_text = str(error)
                break
            retries += 1
            time.sleep(RATE_LIMIT_RETRY_SECONDS)
        except LLMError as error:
            elapsed += time.perf_counter() - started
            error_text = str(error)
            break
        else:
            elapsed += time.perf_counter() - started
            break

    retrieved_docs = (
        {passage.document_name for passage in result.retrieved}
        if result
        else set()
    )
    cited_docs = (
        {passage.document_name for passage in result.citations}
        if result
        else set()
    )
    expected_docs = set(question["expected_docs"])
    answerable = bool(question["answerable"])
    expected_conflict = bool(question["conflict"])
    if answerable:
        citation_correct = (
            result is not None
            and expected_docs == cited_docs
            and result.conflict == expected_conflict
            and not result.abstained
        )
    else:
        citation_correct = (
            result is not None and result.abstained and not result.citations
        )

    return {
        "question_id": question["id"],
        "question": question["question"],
        "answer": result.answer if result else "",
        "abstained": result.abstained if result else False,
        "conflict": result.conflict if result else False,
        "expected_docs": sorted(expected_docs),
        "answerable": answerable,
        "expected_conflict": expected_conflict,
        "retrieved_docs": sorted(retrieved_docs),
        "cited_docs": sorted(cited_docs),
        "hit": bool(expected_docs.intersection(retrieved_docs)),
        "citation_correct": citation_correct,
        "refusal_correct": (
            result is not None and result.abstained
            if not answerable
            else None
        ),
        "conflict_correct": (
            result is not None and result.conflict == expected_conflict
        ),
        "latency_seconds": elapsed,
        "tokens": (
            result.prompt_tokens + result.completion_tokens if result else 0
        ),
        "error": error_text,
    }


def _metrics(records: list[dict[str, Any]]) -> dict[str, int | float | None]:
    successful = [record for record in records if not record["error"]]
    errored_count = len(records) - len(successful)
    labeled_retrieval = [
        record for record in successful if record["expected_docs"]
    ]
    hit_at_5_count = sum(record["hit"] for record in labeled_retrieval)
    all_expected_docs_hit_at_5_count = sum(
        set(record["expected_docs"]).issubset(record["retrieved_docs"])
        for record in labeled_retrieval
    )
    refusals = [
        record for record in successful if not record["answerable"]
    ]
    return {
        "total_questions": len(records),
        "successful_evaluations": len(successful),
        "errored_evaluations": errored_count,
        "coverage": len(successful) / len(records) if records else None,
        "hit_at_5": (
            hit_at_5_count / len(labeled_retrieval)
            if labeled_retrieval
            else None
        ),
        "hit_at_5_count": hit_at_5_count,
        "all_expected_docs_hit_at_5": (
            all_expected_docs_hit_at_5_count / len(labeled_retrieval)
            if labeled_retrieval
            else None
        ),
        "all_expected_docs_hit_at_5_count": all_expected_docs_hit_at_5_count,
        "labeled_retrieval_questions": len(labeled_retrieval),
        "citation_correctness": (
            sum(record["citation_correct"] for record in successful)
            / len(successful)
            if successful
            else None
        ),
        "correct_refusal_rate": (
            sum(record["refusal_correct"] for record in refusals)
            / len(refusals)
            if refusals
            else None
        ),
        "p50_seconds": _percentile(
            [record["latency_seconds"] for record in successful],
            0.50,
        ),
        "p95_seconds": _percentile(
            [record["latency_seconds"] for record in successful],
            0.95,
        ),
        "tokens_per_question": (
            sum(record["tokens"] for record in successful) / len(successful)
            if successful
            else None
        ),
    }


def _failure_categories(record: dict[str, Any]) -> list[str]:
    expected_docs = set(record["expected_docs"])
    retrieved_docs = set(record["retrieved_docs"])
    cited_docs = set(record["cited_docs"])
    answerable = record["answerable"]
    categories = []

    if expected_docs and not expected_docs.issubset(retrieved_docs):
        categories.append("retrieval miss")
    if (
        (answerable and cited_docs != expected_docs)
        or (not answerable and bool(cited_docs))
    ):
        categories.append("citation error")
    if record["abstained"] != (not answerable):
        categories.append("incorrect abstention")
    if record["conflict"] != record["expected_conflict"]:
        categories.append("incorrect conflict classification")
    return categories


def build_report(
    results: dict[str, list[dict[str, Any]]],
    provider: Provider,
    model_name: str | None = None,
) -> str:
    summaries = {method: _metrics(records) for method, records in results.items()}
    rankable_methods = [
        method
        for method in METHODS
        if summaries[method]["citation_correctness"] is not None
    ]
    best_method = (
        min(
            rankable_methods,
            key=lambda method: (
                -(
                    summaries[method]["citation_correctness"]
                    if summaries[method]["citation_correctness"] is not None
                    else -1.0
                ),
                -(
                    summaries[method]["correct_refusal_rate"]
                    if summaries[method]["correct_refusal_rate"] is not None
                    else -1.0
                ),
                -(
                    summaries[method]["hit_at_5"]
                    if summaries[method]["hit_at_5"] is not None
                    else -1.0
                ),
                (
                    summaries[method]["p95_seconds"]
                    if summaries[method]["p95_seconds"] is not None
                    else math.inf
                ),
            ),
        )
        if rankable_methods
        else None
    )
    if model_name is None:
        model_name = (
            settings.gemini_model
            if provider == "gemini"
            else settings.openrouter_model
        )
    lines = [
        "# DocGuard Evaluation",
        "",
        f"Provider: `{provider}`. Model: `{model_name}`. "
        "This run uses synthetic documents and questions.",
        "",
        "| Retrieval | Questions | Successful | Errored | Coverage | Hit@5 (hits/eligible) | All expected docs hit@5 (complete/eligible) | Citation correctness | Correct refusal | p50 latency (s) | p95 latency (s) | Tokens/question |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in METHODS:
        metrics = summaries[method]
        hit_at_5 = _format_rate(
            metrics["hit_at_5"],
            metrics["hit_at_5_count"],
            metrics["labeled_retrieval_questions"],
        )
        all_expected_docs_hit_at_5 = _format_rate(
            metrics["all_expected_docs_hit_at_5"],
            metrics["all_expected_docs_hit_at_5_count"],
            metrics["labeled_retrieval_questions"],
        )
        lines.append(
            f"| {method} | {metrics['total_questions']} | "
            f"{metrics['successful_evaluations']} | "
            f"{metrics['errored_evaluations']} | "
            f"{_format_percent(metrics['coverage'])} | "
            f"{hit_at_5} | "
            f"{all_expected_docs_hit_at_5} | "
            f"{_format_percent(metrics['citation_correctness'])} | "
            f"{_format_percent(metrics['correct_refusal_rate'])} | "
            f"{_format_seconds(metrics['p50_seconds'])} | "
            f"{_format_seconds(metrics['p95_seconds'])} | "
            f"{_format_tokens(metrics['tokens_per_question'])} |"
        )
    lines.extend([
        "",
        "Coverage is successful evaluations divided by total questions. "
        "Quality metrics use successful evaluations only; Hit@5 uses "
        "whether any expected document was retrieved. All expected docs "
        "hit@5 requires every expected document to be retrieved. Both Hit@5 "
        "metrics use successfully evaluated questions with expected documents "
        "as their denominator; hit or complete count / eligible count is shown. "
        "Correct refusal uses successfully evaluated unanswerable questions. "
        "Latency and tokens/question also use successful evaluations. "
        "Metrics without a valid denominator are shown as N/A.",
    ])
    if best_method is None:
        lines.extend([
            "",
            "Selection rule: citation correctness, then correct refusal rate, "
            "then Hit@5, then lower p95 latency; "
            "winner: **N/A** (no successful evaluations).",
            "",
        ])
    else:
        winner = summaries[best_method]
        lines.extend([
            "",
            "Selection rule: citation correctness, then correct refusal rate, "
            "then Hit@5, then lower p95 latency; "
            f"winner: **{best_method}** "
            f"(citation correctness "
            f"{_format_percent(winner['citation_correctness'])}, "
            f"correct refusal rate "
            f"{_format_percent(winner['correct_refusal_rate'])}, "
            f"Hit@5 {_format_percent(winner['hit_at_5'])}, "
            f"p95 latency {_format_seconds(winner['p95_seconds'])} s).",
            "",
        ])

    errored = [
        (method, record)
        for method, method_records in results.items()
        for record in method_records
        if record["error"]
    ]
    lines.extend(["## Errored questions", ""])
    if errored:
        for method, record in errored:
            lines.append(
                f"- **{record['question_id']}** ({method}): "
                f"{record['error']}"
            )
    else:
        lines.append("None.")
    lines.append("")

    lines.extend(["## Failures to inspect", ""])
    if best_method is None:
        lines.append("Found 0 failures.")
    else:
        failures = [
            record
            for record in results[best_method]
            if not record["error"]
            and _failure_categories(record)
        ]
        if not failures:
            lines.append("Found 0 failures.")
        else:
            if len(failures) < 5:
                lines.append(
                    f"Found {len(failures)} failure(s); showing all."
                )
            else:
                lines.append(
                    f"Found {len(failures)} failure(s); showing the first five."
                )
        for record in failures[:5]:
            expected_docs = record["expected_docs"] or []
            lines.append(
                f"- **{record['question_id']}** ({record['question']}) "
                f"Expected docs: {expected_docs}; "
                f"retrieved docs: {record['retrieved_docs']}; "
                f"cited docs: {record['cited_docs']}; "
                f"failure category: {', '.join(_failure_categories(record))}."
            )
    lines.append("")
    return "\n".join(lines)


def run(provider: Provider) -> str:
    questions = load_questions()
    pool.open()
    try:
        index_corpus()
        results: dict[str, list[dict[str, Any]]] = {
            method: [] for method in METHODS
        }
        RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
        has_evaluated_question = False
        for method in METHODS:
            for question in questions:
                if has_evaluated_question:
                    time.sleep(QUESTION_INTERVAL_SECONDS)
                print(f"[{method}] {question['id']}", flush=True)
                results[method].append(
                    _evaluate_question(question, method, provider)
                )
                RESULTS_FILE.write_text(
                    json.dumps(results, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                has_evaluated_question = True
    finally:
        pool.close()
    model_name = (
        settings.gemini_model
        if provider == "gemini"
        else settings.openrouter_model
    )
    return build_report(results, provider, model_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DocGuard retrieval evaluation")
    parser.add_argument(
        "--provider",
        choices=("gemini", "openrouter"),
        default=settings.llm_provider,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "docs" / "evaluation_report.md",
    )
    arguments = parser.parse_args()
    report = run(arguments.provider)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nReport written to {arguments.output}")


if __name__ == "__main__":
    main()