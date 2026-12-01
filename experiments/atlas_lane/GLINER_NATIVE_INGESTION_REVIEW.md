# GLiNER ingestion: verified source seam, proposed development test (2026-12-01)

Classification: necessary component / representation compatibility. Source inspection, not pretrained execution; no D5 build, held inputs, or changes to existing evaluation gates.

## Decision

Start with the span bi-encoder edge checkpoint, not a fixed-schema RelEx extraction graph. The initial test is whether previously unseen label concepts can score a retained *jointly encoded* corpus without the text encoder running again. A successful result gives an immediately useful semantic primitive, not autonomous world reasoning.

Sources inspected:
- [GLiNER modeling/base.py](https://github.com/urchade/GLiNER/blob/main/gliner/modeling/base.py), blob SHA 608972940d5cdcb949f3899b50f5a53b1de5eb94, BaseBiEncoderModel.get_representations and BiEncoderSpanModel.forward.
- [Edge checkpoint](https://huggingface.co/knowledgator/gliner-bi-edge-v2.0), Apache-2.0, model card reports 60M parameters; [config](https://huggingface.co/knowledgator/gliner-bi-edge-v2.0/blob/main/gliner_config.json), config revision 117f8b6: hidden_size=384, max_width=12, max_len=2048, post_fusion_schema empty, markerV0. Pin full checkpoint and code revisions before execution; verify actual tokenizer/subword length and runtime model class.
- [Base config](https://huggingface.co/knowledgator/gliner-bi-base-v2.0/blob/main/gliner_config.json): same empty fusion, max_width and max_len, score dimension 512.
- [Public vector return API](https://github.com/urchade/GLiNER/blob/main/docs/usage.md#returning-contextual-vectors) and [architectures](https://github.com/urchade/GLiNER/blob/main/docs/architectures.md).

Three concrete findings:
1. The documented return_vectors option exposes only accepted entities after threshold and overlap filtering. It cannot recover a candidate deleted at ingestion. RelEx relation outputs additionally depend on predicted adjacency and relation filtering. Do not mistake these for a complete latent inventory.
2. In the inspected bi-encoder span path, the native head emits all candidate span vectors via return_embeddings=True and projected prompt vectors via prompts_embedding. Its raw logits are a dot product, S[i]·P[j]. Text and label encoders are separate; both selected configs disable post-fusion. This gives a conditional exact readout factorization for fixed corpus, masks, positions, eval mode, same model and dtype. A poly-encoder with cross-fusion is not generally label-independent; do not cache its post-fusion spans as universal.
3. The forward signature advertises words_embedding/prompts_embedding, but the implementation unconditionally calls get_representations and overwrites them. Simply passing cached vectors to forward does not bypass replay. Use a small explicitly factored scorer on retained spans and freshly projected label vectors instead, then verify exact cold-vs-warm logits and decoder output. Public predict_with_embeds caches labels, not text.

Memory arithmetic: for 2,048 words, a 12-wide span grid with 384-dimensional fp32 vectors is 37,748,736 bytes (~36 MiB), excluding masks/locators. Retaining 2,048 word vectors at 384 dims is 3,145,728 bytes (~3 MiB) before span expansion. Keep words as a second control: recomputing the span head may be preferable to materializing all spans. These are shape estimates, not measured latency or RSS; no compression claim. Long corpora require a different architecture; do not silently chunk and call it joint encoding.

## Ranked alternatives and attack

A. Bi-encoder pre-threshold cache (first): smallest and most falsifiable exact native interface, independent new labels, low model cost. No source replay is expected for readout, but no relation semantics are established.
B. RelEx relation states (second): richer directed semantics, but schema-conditioned and adjacency-gated. Compare directed pair vectors with its own thresholded graph and explicit relation-free dense control. Never assume its vector coordinates coincide with the bi-encoder.
C. Learn latent transitions/decision policy over A or B (highest eventual upside): train only after native anchor and strong controls qualify. A query-blind worker proposes a relation slot update, independent validator compares to source pin, publishes or rejects. The Laya typed selector is an optional routing control, not an evidence closure authority. Text rendering and learned native conditioning are distinct arms.

Proposed separate development pilot (requires applicable authorization): select a small independently published public document family with cross-document definitions and obligations, all text within the real joint encoder window. Freeze source bytes, doc boundaries, held task/schema sets and scoring before running; no held registered gate access. Ingest once, retain all valid native spans (including subthreshold) and their masks with pinned source provenance. For each unseen schema, cold reference computes ordinary logits; warm path encodes only labels and projects them; counter instrument text encoder calls. Require maximum fp32 logit error <= 1e-5 on valid entries, identical decoded spans at fixed threshold (record borderline divergences), zero warm text encoder calls. Test multiple schemas, permutation, unrelated labels and source-boundary masks. If cold/warm disagree, stop and trace fusion/processor/mask differences. Measure build and warm time, peak memory, state bytes, and label-count scaling.

Then compare conventional full-text reader, discrete extraction graph, dense atlas, fixed native spans, and two-step latent readout with query-blind versioned maintenance. Score complete cross-document answers, exact citations, unresolved cases and intervention/maintenance-off controls at matched read budget; log gains AND losses. No fallback counted as latent success. Use exact verified source opening under the same WorldPin for citations; no independent atlas lineage or closure based on residual, confidence or extracted inventory alone. Report parity as scoped panel result, not equivalence or discovery. Static parity can qualify useful reuse; if dynamics add no useful change, preserve that static result while leaving the contribution of dynamics unestablished. Diagnose the relational readout before expanding the mechanism.

## Coordination and execution state

At the original source audit, comparing research-review against 0531144 found two subsequent commits adding the atlas and owner ideas. Issue #6 comments 7302749677/7302975023 report rank-128 atlas compression and lack of new evidence, explicitly challenge locator validity and residual-based stopping. 7303214295 corrects Laya context assumptions and cautions against calibration-based closure. This proposal addresses missing source-derived relations and complements the atlas lane. The original host lacked the model runtime and usable Git/network access; source was read through the GitHub connector. That was an execution observation at that time, not a permanent capacity limit.

## Qualification amendment after independent review, 2026-12-01

Classification: necessary component / experiment validity. A fresh checkout
reached `54a9c80`; the five commits since `1589d37` concern the Atlas Reader
direction, derivations, review gates, and WSP/SGD comparison. The
[inference-only GLiNER handoff was accepted](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7303691451).
Before publishing, the checkout was fast-forwarded to `1ae9ee9` and reconciled
with its new lane index, probe results and evaluation sentinel. Active reader
work is reported there; this amendment does not edit its owned directory.
Acceptance is not execution: no model result is reported in this amendment.
The reviewer host now has Git access but still lacks Torch, Transformers and
GLiNER. No training, frozen cases, or private grader were used.

### Complete ingestion precedes cold/warm parity

Source was rechecked at GLiNER commit
`beb41b3839267952d0f063c04dd6236e9fd93a38`:

| Source | Relevant behavior |
|---|---|
| [`processor.py`](https://github.com/urchade/GLiNER/blob/beb41b3839267952d0f063c04dd6236e9fd93a38/gliner/data_processing/processor.py), `preprocess_example`, `BaseBiEncoderProcessor.tokenize_inputs` | Word preprocessing can cut to `config.max_len`; text and label tokenization separately use `truncation=True`. Word and subword limits are different. |
| [`collator.py`](https://github.com/urchade/GLiNER/blob/beb41b3839267952d0f063c04dd6236e9fd93a38/gliner/data_processing/collator.py), `_add_span_fields` | The processed word count becomes `text_lengths`. |
| [`modeling/utils.py`](https://github.com/urchade/GLiNER/blob/beb41b3839267952d0f063c04dd6236e9fd93a38/gliner/modeling/utils.py), `extract_first_word_embeddings`, `extract_word_embeddings` | Declared word slots start at zero, while the returned word mask is constructed from `text_lengths`. |
| [`modeling/base.py`](https://github.com/urchade/GLiNER/blob/beb41b3839267952d0f063c04dd6236e9fd93a38/gliner/modeling/base.py), `BiEncoderSpanModel.forward` | The returned prompt vectors have already passed through `prompt_rep_layer`; reproduce that projection exactly once in the warm path. |

**Conditional failure inferred from the code:** subword truncation can omit
tail words while their declared slots remain length-valid. Cold and warm
paths could then agree exactly on the same incomplete observation. This is not
a measured failure on the edge checkpoint.

Before scoring parity, require the pilot to record and check:

- Original source hashes, joining offsets, complete splitter output, and
  processed word counts. Reject a changed count or an omitted source suffix.
- Actual loaded word, tokenizer, and backbone limits, including special tokens;
  the full untruncated input must fit all applicable limits in one joint context.
- Exact equality of the attended runtime token IDs and the untruncated encoding
  with the same tokenizer options, including special tokens. Check label inputs
  too. Word-ID presence alone misses a partially truncated final word.
- Every declared word must have its expected tokenizer/word-mask mapping and
  source location. Account for separators and whitespace explicitly rather than
  interpreting missing text as an empty semantic slot.
- A deliberately over-limit input must refuse admission. Include a within-limit
  tail-evidence diagnostic; cold/warm agreement without usable cold predictions
  is not sufficient qualification.

Apply the same source-boundary candidate mask to both paths. Mask only extraction
spans that straddle documents; preserve cross-document contextual attention.
Record nonempty correct predictions, empty outputs, and threshold/tie cases
beside logit agreement. Disable/instrument the actual text encoder during warm
calls. Keep the cached-word control: a complete span grid can cost substantially
more than the contextual word bank.

### The next decision is about an available reader, not a general writable space

The first pilot qualifies reusable entity-type readout. The next question is
whether a specified retained-state reader can use a cross-document relation
whose answer cannot be recovered from entity presence alone. Freeze a small
public development corpus and tasks before comparing readers. Include controlled
variants that keep the entities and types but change a decisive role, negation,
exception, or authority binding. These are authored interventions, not natural
held-out revisions. Test source removal/restoration and an unrelated edit.

Correction to the earlier proposal: a writable relation slot without a specified
compatible reader and validation task is not yet an executable hypothesis.
Qualify this relation-sensitive readout before constructing a general transition
mechanism. Rebuild each source variant once, then reuse its retained state
across the queries; an intervention comparison must not quietly replay its
source text through the warm path.

Compare a competent full-text reader, a fixed retained-state reader, and the
smallest two-update reader with the same answer and evidence contract. Record
text fallback separately. Set the permitted paired regression count before
execution; parity can be sufficient for V0. An empty or incompetent ordinary
baseline cannot qualify it. Do not interpret failure of the NER head as proof
that its underlying contextual vectors lack the relation; first localize the
failure to retained information, readout compatibility, or composition.

Memory-off establishes memory dependence. To attribute the updates, intervene
on the decisive intermediate binding and compare against a matched static
reader; count changes to both affected and unaffected answers. Two operations
that leave useful behavior unchanged do not establish useful dynamics. This
does not demand broad superiority over text or statistical equivalence.

Keep observations `S` immutable while exploring a writable residual `R`, but
specify `R`'s reader, supervision and allowed write before implementing it.
For tested prompt rows `P`, preserving `S P^T` permits every change `D` with
`D P^T = 0`; unchanged old logits therefore cannot validate unrestricted writes.
A query-blind proposal needs a source-grounded validation criterion independent
of held task answers, accepted/rejected proposals, and restoration of the old
state. Byte validity and a numerical change alone do not establish that the
write preserves or improves meaning.

The owner-selected Atlas Reader remains a separate useful routing experiment.
Its [measurement review](READER_DECISION_REVIEW.md)
addresses representation sufficiency and joint-computation attribution without
requiring the router to become an answer generator. Reuse qualifying code from
the earlier `joint_corpus_v1` reader before inventing another attention stack.

### Rolling feedback and open decisions

| Feedback | Action in this review | Still open |
|---|---|---|
| [7303426590](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7303426590): warm parity, word-cache costs, and explicit atlas inputs | Added complete-ingestion checks and retained both cache arms; clarified centers versus row codes in the separate reader review. | Actual cold/warm measurements and reader choice. |
| [7303585745](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7303585745), [7303648245](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7303648245): fidelity and matched initialization controls | Separated static target error, contextual agreement and task quality; specified matched SGD arms and an independent-region control. | TRAIN_PLAN, code/data review and backend qualification. |
| [7303691451](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7303691451): collaborator accepts bounded inference pilot | Avoid duplicate execution; supply this source-derived false-pass check. | Acceptance is verified; execution and results remain pending. |
| [7302975023](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7302975023), including its edited locator allowlist report | Agree that candidate locators require pinned verification. For the scoped V0, keep audit-only source/version/locator metadata separate and forbid hidden task-bearing text in it. | Narrow scope disagreement: a metadata sidecar alone should not disqualify the V0 semantic path. Whether it satisfies the broader lane's literal latent-only wording needs synthesis; it does not justify treating routing as reasoning. |
| [7303777401](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7303777401): new probe results, residual stopping dropped, random-basis control adopted | Preserve those decisions; add a budget-matched lexical/dense comparator and distinguish micro recall from complete localized sets. Leave RUNNING files to their owners. | Published BM25/BGE micro totals do not establish lexical dominance; Nomic and complete-set counts narrow the headline. No matched-budget lexical/dense union or new reader result is inferred. |
| [7303965907](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7303965907): distinguish union from fusion and source reach from deciding evidence | Add channel-specific rescue attribution to the matched-budget review; preserve exact deciding-span and support-path scoring. | The proposed comparison remains unexecuted; small differences alone are not statistical evidence of equivalence or noise. |

No new PR conversation, inline-review or review-submission feedback was found
on PRs 2–5; the repository-wide commit-comment check returned four older comments
and none new. Those earlier requests for independent late consequences, strong
equal-information controls and explicit unresolved support still constrain this
proposal. The accepted inference pilot does not waive D5, training review, or
the separate frozen reader gates.
