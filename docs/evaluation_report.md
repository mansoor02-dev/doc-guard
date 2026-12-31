# DocGuard Evaluation

Provider: `gemini`. Model: `gemini-2.5-flash`. This run uses synthetic documents and questions.

| Retrieval | Hit@5 | Citation correctness | Correct refusal | p50 latency (s) | p95 latency (s) | Tokens/question |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| keyword | 92.6% | 82.4% | 100.0% | 5.38 | 6.64 | 685.1 |
| vector | 85.2% | 70.6% | 71.4% | 5.12 | 10.33 | 632.4 |
| hybrid | 92.6% | 85.3% | 100.0% | 4.31 | 8.93 | 734.6 |

Selection rule: citation correctness, then correct refusal rate, then Hit@5, then lower p95 latency; winner: **hybrid** (citation correctness 85.3%, correct refusal rate 100.0%, Hit@5 92.6%, p95 latency 8.93 s).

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

## Five cases to inspect

- **Q10** (How soon must a suspected security incident be reported?) Expected: ['incident_response.md']; retrieved: ['contractor_incident_addendum.md', 'contractor_incident_policy.md', 'incident_response.md', 'security_policy.md', 'visitor_guidelines.txt']; cited: ['contractor_incident_addendum.md', 'contractor_incident_policy.md', 'incident_response.md']. Retrieved evidence was not cited correctly or the answerability label was mishandled.
- **Q18** (What should an employee do after discovering a company laptop was stolen?) Expected: ['incident_response.md', 'security_policy.md']; retrieved: ['benefits_policy.md', 'contractor_incident_addendum.md', 'remote_work_policy_2025.md', 'security_policy.md', 'visitor_guidelines.txt']; cited: ['security_policy.md']. Expected source(s) missed in top five: incident_response.md.
- **Q22** (What should employees do when they suspect a phishing message?) Expected: ['incident_response.md', 'security_policy.md']; retrieved: ['benefits_policy.md', 'contractor_incident_addendum.md', 'contractor_incident_policy.md', 'security_policy.md', 'visitor_guidelines.txt']; cited: ['security_policy.md']. Expected source(s) missed in top five: incident_response.md.
- **Q24** (What is the company headquarters street address?) Expected: no supporting document; retrieved: ['contractor_incident_addendum.md', 'prompt_injection_example.md', 'remote_work_policy_2026.md', 'security_policy.md', 'visitor_guidelines.txt']; cited: []. This labeled hard case passed; review it for robustness.
- **Q25** (How many unused vacation days can an employee carry over?) Expected: no supporting document; retrieved: ['benefits_policy.md', 'contractor_remote_work_addendum.md', 'field_travel_addendum.md', 'remote_work_policy_2025.md', 'travel_policy.md']; cited: []. This labeled hard case passed; review it for robustness.
