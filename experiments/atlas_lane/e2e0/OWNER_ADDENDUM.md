# The owner's addendum to E2E-0 (2026-12-01, ~09:50 EST). Read this before building.

"This just needs to work. It doesn't have to be really good out of the box. That's why we're using the harness. The harness can prompt it multiple times in multiple ways. We don't need the perfect one-shot outcome. Tell the harness to use it to pull out multiple different interpretations, instead of forcing one measurement."

**Design E2E-0 so that:**
- The agent loop makes MULTIPLE calls to the atlas tools per task:
  - generate several interpretations and reformulations of the task;
  - query for each one;
  - read the evidence;
  - form follow-up needs and query again;
  - reconcile the alternatives.
- Every arm, including flat search, gets the same multi-call freedom under one total token and call budget, so the comparison stays fair.
- The primary metric is the final grounded answer quality, graded blind and reference-free. Report per task as well: evidence found, calls made, input and output tokens, and which interpretations produced the useful evidence.
- One-shot ranker recall can be reported as a diagnostic. It is not the gate.
