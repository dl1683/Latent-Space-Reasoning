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

## Simplification (owner, 2026-12-01 ~10:15 EST). Keep it THIS simple.
"The harness queries the atlas, and the atlas gives it some kind of natural-language output. The next step: instead of that output having to be perfect, the harness can query the system 3–4 times, or with 3–4 alternatives, to get multiple interpretations. It just needs to be that simple. Don't overcomplicate the build."

**So in E2E-0:**
1. The atlas tool takes a natural-language query and returns natural-language output: what it found, where, and the relevant passages with source pointers.
2. The harness asks 3–4 alternative phrasings of the task, or of a need, and gets 3–4 outputs back.
3. The harness reads them and writes its answer.

There is no separate interpretation-generation component and no latent-direction machinery for this. The flat-search arm gets the same 3–4 queries.

## The core advantage, restated by the owner (~10:20 EST). This defines the E2E-0 comparison.
"The harness gets those 3–4 [atlas outputs] if needed, and then it knows what to search for. It's not searching blind; that's the advantage. It gets a big approximation of the knowledge contained in the corpus and how it might be organized, which helps it ground better."

**So the atlas's job is to ORIENT the harness before it searches.** Its natural-language output is a map of the corpus as it relates to the task:
- what knowledge relevant to the task exists;
- how it is organized: themes and regions, documents and families, editions and authorities;
- the corpus's own terms and entities for the task's needs;
- where to look, with pointers.

**Arms, at the same total budget:**
- **SEARCH-ONLY (blind):** the harness uses the flat search tools directly.
- **ATLAS-THEN-SEARCH:** the harness first queries the atlas 3–4 times (alternative phrasings) to get the map, then uses the SAME flat search tools, now knowing what to search for, and reads the exact text.
- **No-corpus control.**

**Primary metric:** final grounded answer quality, graded blind and reference-free.

**Diagnostics:**
- the queries the harness issued after seeing the map, compared with the blind queries;
- the evidence found;
- tokens.

## Owner, ~10:25 EST
- **DROP the no-corpus arm.** We already know the model alone is poor for these use cases. E2E-0 has two arms: SEARCH-ONLY (blind) and ATLAS-THEN-SEARCH.
- **Later option, not now:** if the atlas's natural-language output is not good enough out of the box, a small efficient model can act as the "interpretation agent" that reads the latent atlas and writes the natural-language map. Candidates are the small donors from the Sutra work (granite-4.0-h-tiny, granite-h-1b, Qwen3 small) or the Laya encoder. It would be trained or programmed later, under the review gates.
