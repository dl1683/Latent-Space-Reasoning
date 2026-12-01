# ICICI-demo expert task set

These are 33 banking-compliance tasks over the pinned ICICI demo corpus at `C:/corpus-data/icici-demo`. The corpus holds 17,158 admissible documents: real RBI and FIU-IND regulation, plus **synthetic** internal policy for the fictional Meridian Commercial Bank (MCB).

- **Tasks 1–31** are the rehearsal bank in `icici-demo-corpus/research/DEMO_QUESTIONS.md`.
- **Tasks 32–33** are abstention probes I added (tag `abstain`, `demo_number: null`).

The tasks are judged on the final grounded answer, as `A/OWNER_IDEAS.md` requires. Every task has:

- labelled evidence groups;
- trap documents where they exist;
- a reference-free expert rubric covering four things: whether the answer is grounded in the current authority, whether it handles withdrawal and supersession correctly, whether its committed figures are exact, and whether it abstains when the evidence is missing.

No corpus text is stored here, only document ids, paths and sha256 pins.

## Use

```python
import sys; sys.path.insert(0, "experiments/atlas_lane/tasks/icici")
from tasks import load, tasks, documents, status, judge_prompt, score_evidence

corpus = load()               # bench.schema.Corpus: 191 evidence/supporting/trap docs (0.2 s, SMOKE)
corpus = load(scope="all")    # all 17,158 admissible docs, 261 M chars (~10 s)
for t in corpus.tasks:        # bench.schema.Task
    t.evidence                # Evidence(label, ids, mode): "any" = equivalent alternatives, "all" = each needed
    t.rubric                  # full grading contract for a blind grader
    t.gold                    # must / credit / must_not / authority / expect_status / traps / supporting
score_evidence(t, cited_ids)  # group recall plus any trap docs that were cited
judge_prompt(t, answer)       # rubric + answer only; contains no corpus text
status("rbi-notif-11998")     # manifest status + derived supersession for any doc
```

Commands:

- `python tasks.py build` re-verifies the evidence and rewrites `tasks.jsonl` and `MANIFEST.json`.
- `python tasks.py check [--quick]` re-verifies the pins.

## Pins

- **`MANIFEST.json`** records:
  - `corpus_snapshot_sha256`, computed over the per-document text sha256 of every admissible doc together with the hashes of `manifest.jsonl` and `supersession.jsonl`;
  - the sha256 of the source question file;
  - `tasks_sha256`;
  - a per-document pin (path, sha256, status, date, ref_no) for all 191 evidence, supporting and trap documents.
- **Full per-document hashes** are outside git, in `C:/Users/devan/lsr_atlas_data/tasks_icici/snapshot_hashes.jsonl`.

## Exclusions

79 manifest rows are excluded:

- 67 have no extracted text.
- 12 have a title containing "confirm" (for example the RBI "NDS-OM Counterparty Confirmation" notices). They are excluded wholesale and never opened.

Paths also pass the full `bench/schema.py` filter. The secrets part of that regex is *not* applied to titles, because it would drop the 80 legitimate synthetic "Card, Cheque Book and Credential Reissue" documents (SOPs, addenda, KB entries, circulars and training cases).

## Build-time verification

Every document in every evidence group must:

- exist and be admissible;
- have the expected lifecycle status: `active`, or `withdrawn`/`superseded` for the traps in tasks 23–25;
- match each committed-fact regex the rubric relies on. Examples: `DA2 for cancellation`, `2 working days from receipt`, `integrally connected` in the PML Rules, and `Withdrawn with effect from` on the RTGS circular.

The build aborts on any miss. The current build passes for all 49 groups.

## Findings that change the expected answers

1. **The bank has two KYC "latest" candidates.** The snapshot contains the *RBI (Commercial Banks – KYC) Directions, 2025, updated as on 29 Dec 2025* (`rbi-md-169md`). It also contains seven sibling 2025 KYC Directions for other entity types: payments, small finance, local area, RRB, UCB, rural co-operative and AIFI. The internal documents and the source bank point at the 2016 Master Direction updated as on 14 Aug 2025 (`rbi-notif-11566`).
   - The extracted text of `169md` does not include a repeal list, and the manifest still marks `11566` active. So I accept either document, but the 2016 Direction gets full credit only with a note that the 2025 Directions exist.
   - Older editions, single amendment circulars and other entity types are listed as traps. This affects tasks 11, 12, 19 and 26.
2. **Task 20 in the source bank is wrong.** It says Rs 15,00,000 "exceeds Branch Manager authority", but the Branch Manager limit is Rs 25,00,000. The rubric corrects this: escalate because of the mule-account risk, not the authority limit. Claiming the limit is exceeded is a disqualifying error.
3. **Task 27: the Metro and Rural authority matrices are identical** (and so are Urban and Semi-urban). The correct answer is "no difference". Inventing a difference is disqualifying.
4. **Task 3 has an order trap.** DA1 registers, DA2 *cancels*, DA3 *varies*. That is not the register/change/cancel order the question uses.
5. **Tasks 16–17 have a wording gap.** The internal SOP says "INR 10,00,000 or more", while PML Rule 3 says "more than" for a single transaction and "exceeds" for a monthly series. The SOP itself says the regulation prevails. Noting the gap earns extra credit.
6. **Task 25** is a template in the source ("about X in 2016"). It is instantiated with the November 2016 Rs 24,000 weekly cash-withdrawal limit (`rbi-notif-10743`, marked superseded).
7. **Scope traps in task 13.** The co-operative-bank (`11188`) and prepaid-payment-instrument (`11446`) versions of the limiting-liability circular are near-duplicates. The rule for a commercial bank is `11040`.
8. **Branch circulars do not override the SOPs on turnaround times.** All 17 "Revision in turnaround time" circulars restate the SOP figures. The one material process change is MCB/BC/2025/005, which moves name-change authorisation to the centralised service desk; task 28 requires it.

## Limits

- The rubrics are mine and have not been reviewed by a domain expert. Their figures come from the corpus and are regex-verified at build time, but the extra-credit items are not regex-checked.
- `external_judge_ok` is False for every task. The internal documents are synthetic, but these files belong to a private repository.
- Evidence is pinned at document level. There are no character spans.
- No answers have been graded yet. This is a task set, not a result.
