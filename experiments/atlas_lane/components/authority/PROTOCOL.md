# Authority register: protocol (frozen in FREEZE.json before any scored run)

This is a component probe on development data only. It does no training and no SGD.

## Claim under test
A query-blind, ingest-time worker can detect authority events and store them as latent state with exact pointers. The events are withdrawal, supersession, consolidated edition, amendment and restoration. A harness tool, `authority_context(units|documents)`, can then return the right standing status and evidence pointers for the ICICI traps that every retriever missed (Q23 and Q24 withdrawal, Q26 latest edition) and for the RFC 7234 → 9111 revision. The peer lifecycle rules hold:
- withdrawal abstains;
- a superseded policy is never reinstated;
- restoration needs a newly verified pin.

## State (what persists)
- **Line lens:** one bge-small vector per line of every unit, encoded once at ingest by `encode_lines.py`, plus exact (unit, start, end) pointers.
- **Event scores:** S = Lv · Wᵀ for five closed-form directions.
- **Supersession edges:** each binds a killer line to a victim document.
- **Sparse identity keys:** digit-bearing header tokens, with keys shared by more than 2 documents dropped.
- **Publication pins:** sha256.

Status, current authority and action are computed at call time from these. No status strings are stored.

## Arms
- **lda+key (primary).** Shrinkage LDA directions in closed form, fitted on fit-split lines. Labels come from the corpus's own regex teacher (`corpus_build/rbi.py`, `supersession.py`). Supersession targets are bound through the sparse identity-key channel.
- **lda+key+dense: DROPPED before freeze.** It was too slow at the 1,500-char window (more than 10 minutes into the fit run, unfinished). The channel stays in the code but is unscored.
- **proto+key.** Label-free directions, (mean of prototype statements) − (mean of neutral statements). Only the per-event threshold is calibrated on fit.
- **rand+key (control).** A random direction per event, with its threshold calibrated on fit the same way.
- **unit_lda (ablation, withdrawal only).** No line lens: LDA on the isolated [unit, head] vectors.
- **query cosine (control).** This is the mechanism retrievers use. It reports the rank of the trap anchor line within its own document by question cosine, and whether the anchor line appears in the top-20 dense units at all.
- **Teacher regex.** The exact symbolic comparator and label source. It is not a competitor on ICICI, since there it defines the labels. On RFC it is reported as a transfer comparator.

## Knobs chosen on the fit split before freezing (exploration logs: lsr_atlas_data/authority/explore_fit*.log, scratch/sweep_fit*.py)
- **Two-tier signals.** Only confirmed signals change status. Candidate signals are returned as pointers for the harness to verify (`possible_superseded_by`, `possible_newer_edition`).
- **Supersession binding screen.** A line scoring at least the fit-line-recall-0.90 quantile opens a 1,500-char window, and a key match binds the target.
  - **Confirmed edge:** line score ≥ 0.20 for lda. This was chosen on fit:

    | Line-score bar | Teacher hits /87 | Clean documents marked superseded /5,528 |
    |---:|---:|---:|
    | 0.296 | 4 | 12 |
    | 0.25 | 7 | 57 |
    | **0.20 (chosen)** | **20** | **90** |
    | 0.15 | 25 | 175 |
    | 0.11 | 29 | 478 |

  - **proto and rand** keep their own fit-F1 bar.
- **Confirmed edition families.** The documents carry an edition stamp in their envelope, have title-line cosine ≥ 0.95, and share a raw header identity key. Title cosine alone merged parallel per-entity directions and demoted 14–109 clean fit documents; with the key gate the count is 0.
- **Candidate families.** Title-line edition score ≥ the 20th percentile of fit reissue-document title scores, with title cosine ≥ 0.98. These are pointers only.
- **Peek disclosure.** One fit-sweep printout listed the titles and dates of the KYC Master Direction pair (forced-test documents), because families are corpus-wide. No test metric was computed or seen.

## Splits
- **Document split:** `sha256("authority-split:"+doc) % 2`.
- **Forced into test:** every title matching KYC, Know Your Customer, RTGS or Certificate of Authorisation, which covers the Q23, Q24 and Q26 families.
- **Fit split use:** directions, thresholds and knob choices.
- **Test split use:** exactly one scored run. Edges are scored for killers in test.
- The RFC micro-corpus is scored once, with the directions fitted on ICICI. That makes it a cross-domain transfer test.

## Metrics
1. **Self-withdrawal (document level, RBI test documents).** P, R and F1 against manifest status ∈ {withdrawn, superseded}. Predicted withdrawn = a withdrawal-flagged line in the document's first 12 lines.
2. **Supersession edges.** Recall of teacher (victim, killer) pairs, strong and section separately, for confirmed edges and for confirmed + candidate edges. A harm metric is added: the false-demotion rate on test RBI documents that carry no teacher signal. Also: the number of predicted edges, the fraction that are teacher pairs, and 25 sampled non-teacher edges kept for a precision audit by reading.
3. **Reissue families.** Agreement with the teacher's "likely_superseded_reissue" latest edition, counted where both documents are in the split.
4. **Traps, on the forced-test documents.**
   - Q23 (11998) and Q24 (12000): status withdrawn, action abstain, with a pointer whose text matches `^Withdrawn with effect`.
   - Q26: the KYC Master Direction family resolves to 11566, with a pointer to "Updated as on August 14, 2025". Count the family members that resolve to 11566.
5. **Loop.** Take the top-20 bge units for each trap question and call `authority_context` on the retrieved units. Record:
   - whether the trap anchor is surfaced as an authority event;
   - whether the anchor line was already inside the retrieved units;
   - the words returned.
6. **RFC.**
   - **Edges:** against the in-corpus "Obsoletes:" gold {2616←7231, 2616←7234, 7231←9110, 7234←9111}.
   - **T1:** 7234 → superseded, current = 9111.
   - **T2:** 2616 → split successors {9110, 9111}.
   - **T3:** withdraw the 9111 source. 7234 must abstain (no reinstatement), and an explicit historical request for 2014 must still be allowed.
   - **T4:** a wrong pin is refused, and only a verified pin restores.
   - **T5:** edition selection for the 12 peer cases (2014 → 7234, current → 9111). This selects only the source edition; modality is not computed.

## Staged checkpoints (stop at the first failure)
- **C1, feasibility:** at least 2 of the 3 traps pass with exact pointers (Q23, Q24, Q26).
- **C2, smoke:** primary self-withdrawal F1 ≥ 0.80 and above rand+key, and strong-edge recall ≥ 0.50.
- **C3, revision:** RFC T1, T3 and T4 pass. A T2 or T5 failure is reported, not a stop.

## Kill / scope
- If lda+key is no better than the teacher regex (it cannot be, on teacher labels), say so. The latent value claim then rests only on:
  - transfer to the RFC format, where the teacher's RBI phrasing does not apply;
  - the loop-surfacing result.
- If the proto arm is near rand, the label-free claim is dead.
