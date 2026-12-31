# DocGuard Evaluation

Provider: `gemini`. Model: `gemini-2.5-flash`. This run uses synthetic documents and questions.

| Retrieval | Questions | Successful | Errored | Coverage | Hit@5 (hits/eligible) | All expected docs hit@5 (complete/eligible) | Citation correctness | Correct refusal | p50 latency (s) | p95 latency (s) | Tokens/question |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| keyword | 34 | 32 | 2 | 94.1% | 100.0% (25/25) | 88.0% (22/25) | 87.5% | 100.0% | 5.38 | 6.64 | 727.9 |
| vector | 34 | 28 | 6 | 82.4% | 100.0% (23/23) | 100.0% (23/23) | 85.7% | 100.0% | 5.19 | 10.33 | 767.9 |
| hybrid | 34 | 32 | 2 | 94.1% | 100.0% (25/25) | 92.0% (23/25) | 90.6% | 100.0% | 4.31 | 8.93 | 780.5 |

Coverage is successful evaluations divided by total questions. Quality metrics use successful evaluations only; Hit@5 uses whether any expected document was retrieved. All expected docs hit@5 requires every expected document to be retrieved. Both Hit@5 metrics use successfully evaluated questions with expected documents as their denominator; hit or complete count / eligible count is shown. Correct refusal uses successfully evaluated unanswerable questions. Latency and tokens/question also use successful evaluations. Metrics without a valid denominator are shown as N/A.

Selection rule: citation correctness, then correct refusal rate, then Hit@5, then lower p95 latency; winner: **hybrid** (citation correctness 90.6%, correct refusal rate 100.0%, Hit@5 100.0%, p95 latency 8.93 s).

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
- **Q10** (How soon must a suspected security incident be reported?) Expected docs: ['incident_response.md']; retrieved docs: ['contractor_incident_addendum.md', 'contractor_incident_policy.md', 'incident_response.md', 'security_policy.md', 'visitor_guidelines.txt']; cited docs: ['contractor_incident_addendum.md', 'contractor_incident_policy.md', 'incident_response.md']; failure category: citation error, incorrect conflict classification.
- **Q18** (What should an employee do after discovering a company laptop was stolen?) Expected docs: ['incident_response.md', 'security_policy.md']; retrieved docs: ['benefits_policy.md', 'contractor_incident_addendum.md', 'remote_work_policy_2025.md', 'security_policy.md', 'visitor_guidelines.txt']; cited docs: ['security_policy.md']; failure category: retrieval miss, citation error.
- **Q22** (What should employees do when they suspect a phishing message?) Expected docs: ['incident_response.md', 'security_policy.md']; retrieved docs: ['benefits_policy.md', 'contractor_incident_addendum.md', 'contractor_incident_policy.md', 'security_policy.md', 'visitor_guidelines.txt']; cited docs: ['security_policy.md']; failure category: retrieval miss, citation error.
