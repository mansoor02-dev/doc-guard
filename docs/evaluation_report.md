# DocGuard Evaluation

> **Historical snapshot; fresh evaluation pending.** These figures and
> per-question records are from an earlier corpus revision. The current
> evaluation set contains 15 Markdown corpus files and 34 questions; this
> snapshot includes references to retired filenames (for example,
> `contractor_incident_addendum.md`). The evaluation has not been rerun against
> the current corpus, so these results are not current benchmark results.

Provider: `gemini`. Model: `gemini-2.5-flash`. This run uses synthetic documents and questions.

| Retrieval | Questions | Successful | Errored | Coverage (successful/total) | Hit@5 (hit/labeled) | All expected docs hit@5 (complete/labeled) | Citation correctness (correct/successful) | Correct refusal (correct/unanswerable successful) | p50 latency (s) | p95 latency (s) | Tokens/question |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| keyword | 34 | 32 | 2 | 94.1% | 100.0% (25/25) | 88.0% (22/25) | 87.5% | 100.0% | 5.38 | 6.64 | 727.9 |
| vector | 34 | 28 | 6 | 82.4% | 100.0% (23/23) | 100.0% (23/23) | 85.7% | 100.0% | 5.19 | 10.33 | 767.9 |
| hybrid | 34 | 32 | 2 | 94.1% | 100.0% (25/25) | 92.0% (23/25) | 90.6% | 100.0% | 4.31 | 8.93 | 780.5 |

Coverage is successful evaluations divided by total questions. Provider/API errors are excluded from quality, latency, and token denominators. Hit@5 is the fraction of successful questions with expected documents for which at least one expected document appears in the top five retrieved passages. All expected docs hit@5 requires every expected document to appear in those passages. Both retrieval metrics use successful questions with expected documents as their denominator.

The `citation_correctness` implementation divides its `citation_correct` result by all successful evaluations. For answerable questions, that result requires the cited document set to equal the expected document set, the expected conflict flag to match, and no abstention. For unanswerable questions, it requires abstention with no citations. Thus this metric also includes conflict and answer/abstention correctness; it is not a citation-only measure. Correct refusal is the fraction of successfully evaluated unanswerable questions that abstained. Latency percentiles and average tokens/question use successful evaluations. Metrics without a valid denominator are shown as N/A.

The evaluator's selection rule is citation correctness, then correct refusal rate, then Hit@5, then lower p95 latency; exact ties follow method order (keyword, vector, hybrid). In this historical snapshot, the reported winner was **hybrid** (citation correctness 90.6%, correct refusal rate 100.0%, Hit@5 100.0%, p95 latency 8.93 s). This is not a recommendation for the current corpus.

## Errored questions

- **Q03** (keyword): Could not connect to Gemini
- **Q33** (keyword): Gemini request failed
- **Q04** (vector): Gemini request failed
- **Q18** (vector): Gemini request failed
- **Q22** (vector): Gemini request failed
- **Q24** (vector): Gemini request failed
- **Q26** (vector): LLM returned malformed answer JSON
- **Q33** (vector): Gemini request failed
- **Q16** (hybrid): Gemini request failed
- **Q21** (hybrid): Gemini request failed

## Failures to inspect

Found 3 failure(s); showing all.
- **Q10** (How soon must a suspected security incident be reported?) Expected docs: ['incident_response.md']; failure analysis: citation error (expected citations: ['incident_response.md']; found: ['contractor_incident_addendum.md', 'contractor_incident_policy.md', 'incident_response.md']), incorrect conflict handling (expected conflict: False; evaluation: True).
- **Q18** (What should an employee do after discovering a company laptop was stolen?) Expected docs: ['incident_response.md', 'security_policy.md']; failure analysis: retrieval miss (missing expected docs: ['incident_response.md']), citation error (expected citations: ['incident_response.md', 'security_policy.md']; found: ['security_policy.md']).
- **Q22** (What should employees do when they suspect a phishing message?) Expected docs: ['incident_response.md', 'security_policy.md']; failure analysis: retrieval miss (missing expected docs: ['incident_response.md']), citation error (expected citations: ['incident_response.md', 'security_policy.md']; found: ['security_policy.md']).
