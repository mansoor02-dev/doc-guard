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


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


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


def _metrics(records: list[dict[str, Any]]) -> dict[str, float]:
    labeled_retrieval = [record for record in records if record["expected_docs"]]
    refusals = [record for record in records if not record["answerable"]]
    return {
        "hit_at_5": (
            sum(record["hit"] for record in labeled_retrieval)
            / len(labeled_retrieval)
            if labeled_retrieval
            else 0.0
        ),
        "citation_correctness": (
            sum(record["citation_correct"] for record in records) / len(records)
            if records
            else 0.0
        ),
        "correct_refusal_rate": (
            sum(record["refusal_correct"] for record in refusals)
            / len(refusals)
            if refusals
            else 0.0
        ),
        "p50_seconds": _percentile(
            [record["latency_seconds"] for record in records],
            0.50,
        ),
        "p95_seconds": _percentile(
            [record["latency_seconds"] for record in records],
            0.95,
        ),
        "tokens_per_question": (
            sum(record["tokens"] for record in records) / len(records)
            if records
            else 0.0
        ),
    }


def _failure_explanation(record: dict[str, Any]) -> str:
    missing = set(record["expected_docs"]) - set(record["retrieved_docs"])
    if missing:
        return f"Expected source(s) missed in top five: {', '.join(sorted(missing))}."
    if not record["citation_correct"]:
        return "Retrieved evidence was not cited correctly or the answerability label was mishandled."
    if not record["conflict_correct"]:
        return "The answer did not report the expected conflict state."
    return "This labeled hard case passed; review it for robustness."


def build_report(
    results: dict[str, list[dict[str, Any]]],
    provider: Provider,
    model_name: str | None = None,
) -> str:
    summaries = {method: _metrics(records) for method, records in results.items()}
    best_method = min(
        METHODS,
        key=lambda method: (
            -summaries[method]["citation_correctness"],
            -summaries[method]["correct_refusal_rate"],
            -summaries[method]["hit_at_5"],
            summaries[method]["p95_seconds"],
        ),
    )
    if model_name is None:
        model_name = (
            settings.gemini_model
            if provider == "gemini"
            else settings.openrouter_model
        )
    winner = summaries[best_method]
    lines = [
        "# DocGuard Evaluation",
        "",
        f"Provider: `{provider}`. Model: `{model_name}`. "
        "This run uses synthetic documents and questions.",
        "",
        "| Retrieval | Hit@5 | Citation correctness | Correct refusal | p50 latency (s) | p95 latency (s) | Tokens/question |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in METHODS:
        metrics = summaries[method]
        lines.append(
            f"| {method} | {metrics['hit_at_5']:.1%} | "
            f"{metrics['citation_correctness']:.1%} | "
            f"{metrics['correct_refusal_rate']:.1%} | "
            f"{metrics['p50_seconds']:.2f} | {metrics['p95_seconds']:.2f} | "
            f"{metrics['tokens_per_question']:.1f} |"
        )
    lines.extend([
        "",
        "Selection rule: citation correctness, then correct refusal rate, "
        "then Hit@5, then lower p95 latency; "
        f"winner: **{best_method}** "
        f"(citation correctness {winner['citation_correctness']:.1%}, "
        f"correct refusal rate {winner['correct_refusal_rate']:.1%}, "
        f"Hit@5 {winner['hit_at_5']:.1%}, "
        f"p95 latency {winner['p95_seconds']:.2f} s).",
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

    records = results[best_method]
    eligible_records = [record for record in records if not record["error"]]
    failures = [
        record
        for record in eligible_records
        if not record["citation_correct"] or not record["hit"]
    ]
    if len(failures) < 5:
        failures.extend(
            record
            for record in eligible_records
            if record not in failures
        )
    lines.extend(["## Five cases to inspect", ""])
    for record in failures[:5]:
        lines.append(
            f"- **{record['question_id']}** ({record['question']}) "
            f"Expected: {record['expected_docs'] or 'no supporting document'}; "
            f"retrieved: {record['retrieved_docs']}; cited: {record['cited_docs']}. "
            f"{_failure_explanation(record)}"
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