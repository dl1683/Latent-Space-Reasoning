# Resident GLiNER integration: frozen CPU development check

Classification: component progress. This turns the qualified native span seam
into a callable persistent reader on ordinary public prose. It is inference
only and separate from the registered evaluation, active reader training,
ops binding experiment and main E2E-0 server.

## Frozen inputs and decision

The selected corpus is two NASA sources / four complete prose paragraphs,
210 whitespace words, not the full source pages. Corpus SHA-256:
`32825ee9d420bc0ef424e92fbeac926586194bd64b777cdb568b47454aeeb9be`.
Task SHA-256:
`51fb4873962c6a97793d3e4869dcd2677f4f89f848a3dda70fc6e12d14f23e6a`.
Both files and annotations were authored before model execution. There are
19 distinct exact span/label annotations in two schemas; the third schema
permutes the second and adds no independent quality cases. Threshold is 0.5.

Ship this typed-span interface if a fresh process can query all schemas with:

- Complete joint ingestion and exactly one corpus encoder call at build.
- Every valid pre-threshold same-source span retained, including low scores.
- No corpus text, words or token IDs in the persistent bank/locator manifest.
- Zero corpus encoder/tokenizer attempts and zero source reads at warm query.
- Maximum valid-logit absolute error <= 1e-5 and identical native decoded
  span/label identities against ordinary full-corpus execution per schema.
- Nonempty correct outputs from both source sections, exact source reopening,
  and no lost correct annotations versus the matched ordinary baseline.

The shipping criterion is exact scoped implementation parity, not statistical
equivalence or superiority. Report TP/FP/FN and exact boundary regressions;
imperfections of the ordinary model remain visible. Do not tune the fixture,
threshold or schemas after observing outputs.

## Controls and accounting

Cold references replay the complete joined source through the same checkpoint
and ordinary dense-grid decoder. Warm decoding uses packed numerical candidates
and explicit span endpoints. Run warm queries in a separate process receiving
only model artifacts, bank, audit metadata and label requests. Deny opening the
corpus/task fixture files in that worker; disable its corpus encoder/tokenizer.

Reuse the state for multiple schemas; compare the permuted schema after
restoring label order. Zero the numeric bank as a memory-off diagnostic at the
same threshold and candidate inventory; do not count audit text as inference.
Exercise incorrect pins, edited/missing sources and tampered artifacts through
unit/integration checks. A source change requires a new full build and pin.

Measure model loading, corpus encoding/build, label preflight/encoding,
numerical scoring, native decoding and explicit audit separately. Report
numeric and archive bytes. Cost advantage is not required. This small
development panel has no independent generalization or uncertainty claim;
list every observed miss and extra span.

Fixed native reuse is the deliverable. No learned write, maintenance benefit,
relation inference or useful recurrence is claimed. Those remain separate
integration work; no decorative numerical iterations are added here.
