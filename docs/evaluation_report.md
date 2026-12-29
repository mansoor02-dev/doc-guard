# DocGuard evaluation report

Run `uv run python -m eval.run_eval --provider gemini` (or `--provider openrouter`)
to index the synthetic corpus, evaluate all 30 labeled questions with keyword,
vector, and hybrid retrieval, and write the measured comparison to this file.
The evaluation reports hit rate at five, source citation correctness, correct
refusal rate for unanswerable questions, p50/p95 latency, tokens per question,
and five cases for review.

No live provider evaluation is claimed in this repository yet. The numbers are
generated when the command is run with a configured database and provider API
key; tests use mocked provider responses and do not call either service.
