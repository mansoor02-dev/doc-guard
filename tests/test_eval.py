from eval import run_eval


def test_evaluation_questions_have_complete_corpus_labels() -> None:
    questions = run_eval.load_questions()
    corpus_names = {path.name for path in run_eval.CORPUS_DIR.glob("*.md")}

    assert len(questions) == 30
    assert {"direct", "multi_document", "conflict", "unanswerable"} <= {
        question["category"] for question in questions
    }
    assert all(
        set(question["expected_docs"]) <= corpus_names
        for question in questions
    )


def test_evaluation_metrics_and_report_cover_all_retrieval_methods() -> None:
    records = [
        {
            "question_id": f"Q{index}",
            "question": "Example question",
            "expected_docs": ["policy.md"],
            "answerable": True,
            "expected_conflict": False,
            "retrieved_docs": ["policy.md"],
            "cited_docs": ["policy.md"],
            "hit": True,
            "citation_correct": True,
            "refusal_correct": None,
            "conflict_correct": True,
            "latency_seconds": 0.1 * index,
            "tokens": 5,
            "error": "",
        }
        for index in range(1, 6)
    ]
    results = {method: records for method in run_eval.METHODS}

    report = run_eval.build_report(results, "gemini")

    assert "| keyword |" in report
    assert "| vector |" in report
    assert "| hybrid |" in report
    assert "Selected method by measured scores" in report
    assert len(report.split("## Five cases to inspect", 1)[1].splitlines()) >= 6
