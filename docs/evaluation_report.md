# DocGuard Evaluation

Run ID: `76ee3422-d14a-40da-814f-8da897641ae4`
Run timestamp: `2027-01-01T04:59:24.710201Z`

Provider: `gemini`. Model: `gemini-2.5-flash`. This run uses synthetic documents and questions.

| Retrieval | Questions | Successful | Errored | Coverage (successful/total) | Hit@5 (hit/labeled) | All expected docs hit@5 (complete/labeled) | Citation correctness (correct/successful) | Correct refusal (correct/unanswerable successful) | p50 latency (s) | p95 latency (s) | Tokens/question |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| keyword | 34 | 34 | 0 | 100.0% (34/34) | 100.0% (27/27) | 88.9% (24/27) | 85.3% (29/34) | 100.0% (7/7) | 1.41 | 4.41 | 766.9 |
| vector | 34 | 33 | 1 | 97.1% (33/34) | 100.0% (26/26) | 100.0% (26/26) | 90.9% (30/33) | 100.0% (7/7) | 1.35 | 2.86 | 819.1 |
| hybrid | 34 | 34 | 0 | 100.0% (34/34) | 100.0% (27/27) | 96.3% (26/27) | 88.2% (30/34) | 100.0% (7/7) | 0.93 | 1.75 | 836.5 |

Coverage is successful evaluations divided by total questions. Quality metrics use successful evaluations only; Hit@5 uses whether any expected document was retrieved. All expected docs hit@5 requires every expected document to be retrieved. Both Hit@5 metrics use successfully evaluated questions with expected documents as their denominator; hit or complete count / eligible count is shown. Citation correctness divides correct citations by all successful evaluations. Correct refusal divides correct refusals by successfully evaluated unanswerable questions. Latency and tokens/question also use successful evaluations. Metrics without a valid denominator are shown as N/A.

Selection rule: citation correctness, then correct refusal rate, then Hit@5, then lower p95 latency. Methods with no successful citation evaluations are not rankable; at later criteria, N/A ranks below any valid value. Exact ties follow method order: keyword, vector, hybrid; winner: **vector** (citation correctness 90.9%, correct refusal rate 100.0%, Hit@5 100.0%, p95 latency 2.86 s).

## Errored questions

- **Q11** (vector): Could not connect to Gemini

## Failures to inspect

Found 3 failure(s); showing all.
- **Q10** (How soon must a suspected security incident be reported?) Expected docs: ['incident_response.md']; failure analysis: citation error (expected citations: ['incident_response.md']; found: ['contractor_addenda.md', 'contractor_incident_policy.md', 'incident_response.md']), incorrect conflict handling (expected conflict: False; evaluation: True).
- **Q18** (What should an employee do after discovering a company laptop was stolen?) Expected docs: ['incident_response.md', 'security_policy.md']; failure analysis: citation error (expected citations: ['incident_response.md', 'security_policy.md']; found: ['security_policy.md']).
- **Q22** (What should employees do when they suspect a phishing message?) Expected docs: ['incident_response.md', 'security_policy.md']; failure analysis: citation error (expected citations: ['incident_response.md', 'security_policy.md']; found: ['security_policy.md']).
