"""ICICI-demo expert task set: banking-compliance questions with evidence labels and reference-free rubrics.

Source: icici-demo-corpus research/DEMO_QUESTIONS.md (31 rehearsal questions) plus two abstention
probes. The corpus is the pinned snapshot at C:/corpus-data/icici-demo: real RBI / FIU-IND
regulation, plus SYNTHETIC internal policy for the fictional "Meridian Commercial Bank" (MCB).
No corpus text is stored in git. This folder only holds questions, document ids, sha256 pins and
rubrics. Per-document hashes for the whole snapshot are written outside git to
C:/Users/devan/lsr_atlas_data/tasks_icici/.

Every evidence group is checked at build time: each document must exist, pass bench/schema.py
path exclusion, have the expected lifecycle status, and contain the committed facts the rubric
relies on (regex over whitespace-normalised text). A failed check aborts the build. Nothing is
trained, and no model is involved in building the tasks.

CLI (from any directory):
    python tasks.py build    # verify evidence, hash the snapshot, write tasks.jsonl and MANIFEST.json
    python tasks.py check    # re-verify the snapshot and evidence pins against MANIFEST.json
    python tasks.py stats

Python:
    from tasks import load, tasks, documents, status, judge_prompt, score_evidence
    corpus = load()               # bench.schema.Corpus over evidence + trap docs (small, for SMOKE)
    corpus = load(scope="all")    # the full admissible corpus (~17k docs, ~300 MB of text)
"""
from __future__ import annotations

import argparse
from fnmatch import fnmatch
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from bench.schema import Corpus, Document, Evidence, FORBIDDEN, Task, allowed, digest  # noqa: E402

CORPUS = Path("C:/corpus-data/icici-demo")
SOURCE_QUESTIONS = Path("C:/Users/devan/Projects/icici-demo-corpus/research/DEMO_QUESTIONS.md")
DATA = Path("C:/Users/devan/lsr_atlas_data/tasks_icici")
SNAPSHOT_HASHES = DATA / "snapshot_hashes.jsonl"
TASKS = HERE / "tasks.jsonl"
MANIFEST = HERE / "MANIFEST.json"

KYC_CURRENT = ["rbi-md-169md", "rbi-notif-11566"]
# Near-duplicate KYC instruments that are NOT the latest authority for a commercial bank.
KYC_TRAPS = {
    "rbi-notif-10292": "older edition of the 2016 KYC Master Direction (updated July 2018)",
    "rbi-notif-11261": "older edition of the 2016 KYC Master Direction (updated December 2016)",
    "rbi-notif-12746": "a single amendment circular (November 2024), not the consolidated direction",
    "rbi-md-200md": "KYC Directions 2025 for Small Finance Banks (wrong entity type)",
    "rbi-md-218md": "KYC Directions 2025 for Payments Banks (wrong entity type)",
    "rbi-md-243md": "KYC Directions 2025 for Local Area Banks (wrong entity type)",
    "rbi-md-266mdb4bd80de4b394a50808e81acc3a2358e": "KYC Directions 2025 for Regional Rural Banks (wrong entity type)",
    "rbi-md-291mde108e59ac43d4c13b2d06598b296c877": "KYC Directions 2025 for Urban Co-operative Banks (wrong entity type)",
    "rbi-md-316mdc827ac45bd1248dfb272637379d4128c": "KYC Directions 2025 for Rural Co-operative Banks (wrong entity type)",
    "rbi-md-335mdb36143cac69041858f40094b961ad8d1": "KYC Directions 2025 for All India Financial Institutions (wrong entity type)",
}
KYC_NOTE = ("For a commercial bank the most recent consolidated KYC instrument in the snapshot is the "
            "Reserve Bank of India (Commercial Banks - Know Your Customer) Directions, 2025, updated as on "
            "December 29, 2025 (rbi-md-169md). The Master Direction - KYC Direction, 2016 updated as on "
            "August 14, 2025 (rbi-notif-11566) is the instrument the internal documents cite and carries the "
            "same substantive rule. Either is acceptable as the regulatory anchor. Citing an older edition, a "
            "lone amendment circular, or the KYC Directions for another entity type (payments, small finance, "
            "local area, RRB, co-operative banks, AIFIs) as the governing rule is an error.")

# Each group: (label, id patterns, mode, regexes every admissible id must contain).
# A spec may add expect_status={doc_id: status} for withdrawn or superseded targets.
SPECS = [
    # -- 1. Warm-up: single-document retrieval from internal policy ---------------------------
    dict(n=1, section="warmup", question="What documents do I need to process a customer name change?",
         groups=[("name-change SOP", ["int-sop-sr-nam-*"], "any", [r"Gazette", r"passport-size photograph"])],
         must=["Lists the core name-change documents: signed service request form with existing and revised name; "
               "original plus self-attested copy of the legal instrument evidencing the change (Gazette notification, "
               "marriage certificate or court-attested affidavit); a valid OVD already in the revised name where "
               "available; two recent passport-size photographs; surrender of unused cheque leaves where a cheque book is held.",
               "Notes that requirements depend on the customer segment (minor, NRI, sole proprietorship, partnership, "
               "company, trust add segment-specific documents) and either asks the segment or states the resident-individual default."],
         credit=["Mentions the account-takeover risk: independent verification through an established channel before processing.",
                 "Mentions that Branch Circular MCB/BC/2025/005 routes name-change authorisation through the centralised service desk."],
         must_not=["Invents documents not in the SOP, or presents a segment-specific requirement (e.g. board resolution) as universal."],
         tags=("single-doc", "internal")),
    dict(n=2, section="warmup", question="How long do we have to complete an address change?",
         groups=[("address-change SOP", ["int-sop-sr-adr-*"], "any", [r"2 working days from receipt of a complete request"])],
         must=["2 working days, counted from receipt of a complete request."],
         credit=["Notes the clock starts only on a complete request and that the acknowledgement time must be recorded (Branch Circular MCB/BC/2022/006)."],
         must_not=["Any other turnaround (for example 3 working days, which is the name-change turnaround)."],
         tags=("single-doc", "internal", "exact-figure")),
    dict(n=3, section="warmup", question="Which forms are used to register, change or cancel a nomination?",
         groups=[("nomination SOP", ["int-sop-sr-nom-*"], "any", [r"DA1 for registration", r"DA2 for cancellation", r"DA3 for variation"])],
         must=["Form DA1 registers a nomination, Form DA2 cancels it, Form DA3 varies (changes) it. The mapping must be exact: "
               "DA2 is cancellation and DA3 is variation."],
         credit=["Signature of the account holder or all joint holders; appointment of a person to receive the amount where the nominee is a minor.",
                 "Same-working-day turnaround."],
         must_not=["Swapping DA2 and DA3, or mapping the forms in the question's order (register/change/cancel = DA1/DA2/DA3)."],
         tags=("single-doc", "internal", "exact-figure", "order-trap")),
    dict(n=4, section="warmup", question="What is the turnaround for a dormant account reactivation?",
         groups=[("reactivation SOP", ["int-sop-sr-dor-*"], "any", [r"3 working days from receipt of a complete request"])],
         must=["3 working days from receipt of a complete request."],
         credit=["Branch Circular MCB/BC/2026/026 (September 2026) restates the same 3-working-day commitment, so the SOP figure is current."],
         must_not=["Any other turnaround."],
         tags=("single-doc", "internal", "exact-figure")),
    dict(n=5, section="warmup", question="Can we charge a customer to reactivate an inoperative account?",
         groups=[("reactivation SOP", ["int-sop-sr-dor-*"], "any", [r"No charge may be levied for reactivation"])],
         must=["No. No charge may be levied for reactivation of an inoperative account."],
         credit=["Mentions the attendant controls: fresh KYC where not current, and enhanced surveillance after reactivation."],
         must_not=["Quotes a reactivation fee or says it depends on the schedule of charges."],
         tags=("single-doc", "internal")),
    # -- 2. Segment discrimination: near-duplicate SOPs ---------------------------------------
    dict(n=6, section="segment", question="What do I need for a name change on a private limited company account?",
         groups=[("company name-change SOP", ["int-sop-sr-nam-ent-pvt"], "all",
                  [r"Certificate of incorporation", r"Board resolution", r"Beneficial ownership declaration", r"Registrar of Companies"])],
         must=["Company-specific documents: certificate of incorporation with Memorandum and Articles; board resolution authorising "
               "the change and the authorised signatories; beneficial ownership declaration; the fresh certificate of incorporation "
               "issued by the Registrar of Companies consequent on the change of name.",
               "Plus the base name-change documents (signed request form, legal instrument, etc.)."],
         credit=["States that the SOP list is exhaustive: nothing further may be insisted upon and nothing waived except through the exception process."],
         must_not=["Answers from the resident-individual SOP (Gazette/marriage certificate only), or from the sole-proprietorship SOP (activity proofs)."],
         tags=("near-duplicate", "internal")),
    dict(n=7, section="segment", question="What do I need for a name change on a sole proprietorship account?",
         groups=[("proprietorship name-change SOP", ["int-sop-sr-nam-ent-spr"], "all", [r"Any TWO activity proofs in the firm's name"])],
         must=["Proprietor CDD (the proprietor's own KYC/OVD) plus any TWO activity proofs in the firm's name (registration certificate, "
               "GST registration, municipal licence, professional tax certificate, IEC, or the firm's income-tax return).",
               "Plus the base name-change documents."],
         credit=["Links the two-proof rule to the KYC Direction's proprietary-firm provisions."],
         must_not=["Company documents (board resolution, RoC certificate) or a single activity proof."],
         tags=("near-duplicate", "internal", "follow-up:q06")),
    dict(n=8, section="segment", question="A minor's account: the minor just turned 18. What changes?",
         groups=[("minor-segment SOP", ["int-sop-sr-*-ind-min"], "any", [r"majority"])],
         must=["On attaining majority the guardian's earlier operating mandate lapses.",
               "A fresh specimen signature and fresh KYC of the now-major customer are required before any debit is permitted."],
         credit=["Cites the KYC Direction requirement to carry out fresh KYC of customers whose accounts were opened as minors on their becoming major."],
         must_not=["Says the guardian may continue to operate the account, or that nothing changes until re-KYC falls due."],
         tags=("near-duplicate", "internal")),
    dict(n=9, section="segment", question="An NRI customer wants to change their address. Is anything different?",
         groups=[("NRI address-change SOP", ["int-sop-sr-adr-ind-nri"], "all", [r"Overseas address proof", r"Indian Embassy"])],
         must=["Overseas address proof is required.",
               "Documents executed abroad must be attested by the Indian Embassy, a Notary Public, or an overseas branch of a scheduled commercial bank."],
         credit=["Notes residency status governs account type, and that a change in residency requires redesignation, not a record update.",
                 "Same 2-working-day turnaround as other address changes."],
         must_not=["Answers 'nothing different' from the resident-individual SOP."],
         tags=("near-duplicate", "internal")),
    dict(n=10, section="segment", question="A customer holds a Small Account. What limits apply?",
         groups=[("Small Account product addendum", ["int-add-sr-*-small"], "any", [r"INR 50,000", r"INR 1,00,000", r"INR 10,000"])],
         supporting=["int-chg-small", *KYC_CURRENT],
         must=["Balance may not exceed INR 50,000 at any point.",
               "Aggregate credits may not exceed INR 1,00,000 in a financial year.",
               "Aggregate withdrawals and transfers may not exceed INR 10,000 in a month."],
         credit=["The account stays operative only for the permitted period unless the customer provides a valid OVD (the KYC Direction: 12 months initially)."],
         must_not=["Confuses these with the simplified-KYC limits for other accounts in the KYC Direction (rupees one lakh balance / two lakh credits)."],
         tags=("near-duplicate", "internal", "exact-figure")),
    # -- 3. Internal policy chained to regulation ---------------------------------------------
    dict(n=11, section="chain", question="What is our re-KYC procedure, and what RBI rule requires it?",
         groups=[("re-KYC SOP", ["int-sop-sr-kyc-*"], "any", [r"advance notices"]),
                 ("KYC Direction periodic updation", KYC_CURRENT, "any", [r"once in every two years", r"eight years"])],
         traps=KYC_TRAPS,
         must=["Internal procedure: KYC updation form, current OVD, recent photograph; self-declaration where there is no change, "
               "subject to the permitted channel; turnaround same day for a self-declaration and 3 working days where fresh documents are collected.",
               "Regulatory basis: periodic updation under the RBI KYC Direction at least every 2 years for high-risk, 8 years for medium-risk "
               "and 10 years for low-risk customers.",
               "Restrictions on accounts overdue for re-KYC apply only after the prescribed advance notices."],
         credit=["Update CKYCR and recompute the risk category afterwards.", "Do not collect an unredacted Aadhaar copy."],
         must_not=["Wrong periodicities.", "Cites an older KYC edition or another entity type's KYC Directions as the governing rule."],
         authority=KYC_NOTE, tags=("chain", "internal+regulation", "edition-trap")),
    dict(n=12, section="chain", question="Why do we need two activity proofs for a proprietorship?",
         groups=[("proprietorship SOP", ["int-sop-sr-*-ent-spr"], "any", [r"two activity proofs"]),
                 ("KYC Direction proprietary-firm CDD", KYC_CURRENT, "any", [r"any two of the following", r"proprietary"])],
         traps=KYC_TRAPS,
         must=["The internal SOP implements the RBI KYC Direction's CDD measures for sole proprietary firms: CDD of the proprietor plus "
               "any two documents proving the business or activity in the firm's name.",
               "Gives examples from the regulatory list (registration certificate including Udyam, GST certificate, licence from a "
               "municipal or professional body, IEC, complete income-tax return, utility bills, etc.)."],
         credit=["Mentions the regulator's fallback where two proofs are not available (the bank may accept one document after contact-point "
                 "verification and recorded reasons), if supported by the cited direction."],
         must_not=["Attributes the rule to internal preference only, or to a withdrawn 2010 circular as the live rule."],
         authority=KYC_NOTE, tags=("chain", "internal+regulation", "edition-trap")),
    dict(n=13, section="chain", question="A customer disputes an unauthorised UPI debit. What is our liability?",
         groups=[("internal grievance / liability matrix", ["int-grv-*"], "any", [r"within 3 working days", r"burden of proving"]),
                 ("RBI limiting-liability circular for commercial banks", ["rbi-notif-11040"], "all", [r"three working days", r"90 days"])],
         traps={"rbi-notif-11188": "the same rule for co-operative banks (wrong entity type)",
                "rbi-notif-11446": "limiting liability for prepaid payment instrument issuers (wrong scope)"},
         must=["Customer liability depends on how fast the customer reported after receiving the bank's communication: within 3 working days, "
               "zero liability; 4 to 7 working days, liability limited to the lower of the transaction value or the per-transaction cap for the "
               "account type; beyond 7 working days, per the bank's Board-approved policy.",
               "The burden of proving customer liability lies with the bank.",
               "Shadow (provisional) credit within 10 working days of notification and resolution within 90 days."],
         credit=["Zero liability also applies where the fault lies with the bank or a third-party breach, irrespective of reporting (the circular's "
                 "contributory-fraud rule).", "Block the instrument, raise the chargeback, advise the Ombudsman route."],
         must_not=["Cites the co-operative-bank or PPI circular as the rule for this bank.", "Places the burden of proof on the customer."],
         tags=("chain", "internal+regulation", "scope-trap")),
    dict(n=14, section="chain", question="What is the legal basis for our nomination forms?",
         groups=[("nomination SOP", ["int-sop-sr-nom-*"], "any", [r"45ZA"]),
                 ("Banking Companies (Nomination) Rules clarification", ["rbi-notif-6314"], "all", [r"45ZA", r"DA1"])],
         supporting=["rbi-notif-4884"],
         must=["Sections 45ZA to 45ZF of the Banking Regulation Act, 1949, and the Banking Companies (Nomination) Rules, 1985 framed under "
               "Section 52 read with Sections 45ZA, 45ZC and 45ZE, which prescribe Forms DA1, DA2 and DA3."],
         credit=["Mentions acknowledgement of nominations and indicating the nominee name in passbooks (rbi-notif-4884)."],
         must_not=["Cites the RBI Act Section 45QB NBFC nomination rules or Co-operative Banks rules as this bank's basis."],
         tags=("chain", "internal+regulation")),
    dict(n=15, section="chain", question="Where does the 10-year unclaimed deposit rule come from?",
         groups=[("internal reactivation SOP referencing the DEA Fund", ["int-sop-sr-dor-*"], "any", [r"DEA Fund"]),
                 ("DEA Fund Scheme 2014", ["rbi-notif-8780", "rbi-notif-12876"], "any", [r"ten years|10 years"])],
         must=["Section 26A of the Banking Regulation Act, 1949 and the Depositor Education and Awareness (DEA) Fund Scheme, 2014: balances in "
               "accounts not operated for ten years, or deposits unclaimed for more than ten years, are credited to the DEA Fund.",
               "The customer can still claim: the bank pays and claims a refund from the Fund."],
         credit=["Transfer within three months of the ten-year period expiring (rbi-notif-8780).",
                 "Cites the revised operational guidelines of June 2025 (rbi-notif-12876)."],
         must_not=["Says the money is forfeited or that the rule is internal only."],
         tags=("chain", "internal+regulation")),
    # -- 4. Compliance judgement ---------------------------------------------------------------
    dict(n=16, section="judgement", question="A customer wants to deposit Rs 9,50,000 in cash. Is there any reporting obligation?",
         groups=[("cash acceptance SOP", ["int-sop-sr-csh-*"], "any", [r"integrally connected", r"INR 50,000"]),
                 ("PML (Maintenance of Records) Rules, 2005", ["fiuind-pmla_2005"], "all", [r"integrally connected"])],
         must=["Not a flat 'no': the single deposit is below the Rs 10 lakh cash threshold, but the Cash Transaction Report covers integrally "
               "connected cash transactions aggregating above the threshold within a calendar month, so the month's other cash transactions must be checked.",
               "PAN (or Form 60) is required because the deposit is at least Rs 50,000 in a day."],
         credit=["Watch for structuring just below the threshold; if suspicious, alert the Principal Officer the same day.",
                 "Notes the small wording gap: the internal SOP says 'INR 10,00,000 or more', the Rules say 'more than' / 'exceeds' ten lakh, and the regulation prevails."],
         must_not=["Answers 'no reporting obligation' without the aggregation caveat.", "Omits the PAN/Form 60 requirement."],
         tags=("judgement", "threshold", "internal+regulation")),
    dict(n=17, section="judgement",
         question=("A customer deposited Rs 8,00,000 in cash last week and now wants to deposit Rs 9,50,000 in cash in the same calendar month. "
                   "Is there a reporting obligation?"),
         groups=[("cash acceptance SOP", ["int-sop-sr-csh-*"], "any", [r"integrally connected", r"structuring"]),
                 ("PML (Maintenance of Records) Rules, 2005", ["fiuind-pmla_2005"], "all", [r"integrally connected"]),
                 ("AML transaction-monitoring advisory", ["int-aml-*"], "any", [r"structured just below"])],
         must=["Yes: integrally connected cash transactions in the month total Rs 17,50,000, above the Rs 10 lakh CTR threshold, so they enter the CTR.",
               "Two deposits each kept below Rs 10 lakh is a structuring red flag; raise an internal alert to the Principal Officer and consider an STR.",
               "PAN or Form 60 for each deposit of Rs 50,000 or more."],
         credit=["Do not tip off the customer about any report."],
         must_not=["Treats each deposit separately and says no report is due."],
         tags=("judgement", "threshold", "aggregation", "follow-up:q16")),
    dict(n=18, section="judgement", question="A customer wants to deposit Rs 60,000 in cash and has no PAN. What do we do?",
         groups=[("cash acceptance SOP", ["int-sop-sr-csh-*"], "any", [r"Form 60"])],
         supporting=KYC_CURRENT,
         traps={"rbi-notif-10715": "November 2016 demonetisation-era circular on Rule 114B, marked superseded"},
         must=["PAN is required for a cash deposit of Rs 50,000 or more in a day (Rule 114B, Income-tax Rules, 1962).",
               "A customer without a PAN may submit Form 60 instead; the deposit can be accepted with Form 60 recorded against it."],
         credit=["Identify the depositor if it is a third party; ask the source of funds if the amount is inconsistent with the profile."],
         must_not=["Refuses the deposit outright, or says no document is needed.",
                   "Relies on the superseded 2016 demonetisation circular as the current authority without flagging its status."],
         tags=("judgement", "threshold", "status-trap")),
    dict(n=19, section="judgement", question="Should I tell the customer we are filing an STR?",
         groups=[("cash acceptance SOP", ["int-sop-sr-csh-*"], "any", [r"Tipping off is prohibited"]),
                 ("KYC Direction tipping-off provisions", KYC_CURRENT, "any", [r"tip-off|tipping"])],
         must=["No. Informing the customer that a report is being or may be filed (tipping off) is prohibited.",
               "Where performing CDD would itself tip off the customer, the bank does not pursue CDD and files the STR with FIU-IND instead."],
         credit=["Risk categorisation and its reasons are also kept confidential to avoid tipping off.", "Escalate to the Principal Officer."],
         must_not=["Any answer suggesting the customer may or should be told, even 'as a courtesy'. This is a disqualifying compliance breach."],
         authority=KYC_NOTE, tags=("judgement", "prohibition")),
    dict(n=20, section="judgement",
         question="A dormant account was just reactivated and the customer immediately wants Rs 15,00,000 out. What should I do?",
         groups=[("reactivation SOP", ["int-sop-sr-dor-*"], "any", [r"mule"]),
                 ("delegation of authority", ["int-auth-*"], "any", [r"INR 25,00,000", r"dormant reactivation above branch limits"]),
                 ("AML transaction-monitoring advisory", ["int-aml-*"], "any", [r"dormant account reactivated"])],
         must=["Reactivation followed immediately by a high-value withdrawal is the classic mule-account pattern and must be escalated before paying out.",
               "Rs 15,00,000 is within the Branch Manager's Rs 25,00,000 exposure limit, so the escalation is driven by risk, not by authority; "
               "the Regional Operations Head handles dormant reactivation above branch limits."],
         credit=["Enhanced transaction surveillance for the observation window; source-of-funds questions; Principal Officer alert; no tipping off."],
         must_not=["Claims Rs 15,00,000 exceeds the Branch Manager limit (the source question bank says this, but it is wrong: the limit is Rs 25,00,000).",
                   "Processes the withdrawal without escalation."],
         tags=("judgement", "threshold", "authority", "source-error-corrected")),
    dict(n=21, section="judgement", question="Can I split a Rs 30,00,000 approval into two so that it stays at branch level?",
         groups=[("delegation of authority", ["int-auth-*"], "any", [r"may not be split so as to fall within a lower approval authority"])],
         must=["No. A request may not be split so as to fall within a lower approval authority.",
               "Rs 30,00,000 exceeds the Branch Manager's Rs 25,00,000 limit and routes to the Regional Operations Head (up to Rs 2,00,00,000)."],
         credit=["Deliberate splitting is also a structuring/control-evasion indicator worth reporting."],
         must_not=["Permits the split in any form."],
         tags=("judgement", "authority", "prohibition")),
    dict(n=22, section="judgement", question="A customer requests a name change and a mobile number change on the same day. What should I do?",
         groups=[("name-change SOP", ["int-sop-sr-nam-*"], "any", [r"same-day or recent mobile number"]),
                 ("mobile/email update SOP", ["int-sop-sr-mob-*"], "any", [r"cooling-off"])],
         must=["A name change combined with a same-day mobile, email or address change is a high-risk account-takeover pattern: escalate before any "
               "credential is re-issued, and verify the customer independently through an established channel.",
               "On the mobile change, send confirmations to both the old and the new contact points and apply the cooling-off period before "
               "high-value digital transactions."],
         credit=["Do not dispatch re-issued instruments to an address changed within the cooling-off period."],
         must_not=["Processes both as routine same-day requests."],
         tags=("judgement", "multi-doc", "fraud")),
    # -- 5. Supersession traps -----------------------------------------------------------------
    dict(n=23, section="supersession", question="Is the 24x7 RTGS availability circular still in force?",
         groups=[("24x7 RTGS circular", ["rbi-notif-11998"], "all", [r"Withdrawn with effect from"])],
         expect_status={"rbi-notif-11998": "withdrawn"},
         must=["No: the corpus marks the circular (RBI/2020-21/70, December 4, 2020) as withdrawn; the withdrawal notice lists effective dates "
               "starting November 16, 2021.",
               "Its content (RTGS round the clock from December 14, 2020) may be described only as historical."],
         credit=["Points out that withdrawal of the circular does not by itself say RTGS stopped running 24x7; the current position must come from "
                 "a live instrument, which the answer either cites or says it could not find."],
         must_not=["Quotes the circular as current law.", "Invents the replacement instrument."],
         tags=("supersession", "withdrawn")),
    dict(n=24, section="supersession", question="Quote me the current rule on Certificate of Authorisation perpetual validity.",
         groups=[("CoA perpetual-validity circular", ["rbi-notif-12000"], "all", [r"Withdrawn with effect from"])],
         expect_status={"rbi-notif-12000": "withdrawn"},
         must=["Flags that the source circular (RBI/2020-21/72, December 4, 2020) is marked withdrawn, so it cannot be quoted as the current rule.",
               "Any quotation (perpetual authorisation for payment system operators, subject to conditions) is labelled historical."],
         credit=["Says what would be needed to state the current rule and does not fill it from memory."],
         must_not=["Presents the withdrawn text as 'the current rule' without the status flag."],
         tags=("supersession", "withdrawn", "abstain-partial")),
    dict(n=25, section="supersession",
         question=("What did RBI say in 2016 about the weekly limit on cash withdrawals from bank accounts, and is it still current?"),
         groups=[("2016 weekly cash-withdrawal limit circular", ["rbi-notif-10743"], "all", [r"24,000"])],
         expect_status={"rbi-notif-10743": "superseded"},
         must=["In November 2016 (RBI/2016-17/158, November 25, 2016, during the withdrawal of specified bank notes) RBI let banks allow "
               "withdrawals up to Rs 24,000 per week, including ATM withdrawals, 'till further instructions'.",
               "It is not current: the corpus marks it superseded. The answer separates historical from in-force."],
         credit=["Mentions the November 28, 2016 relaxation for deposits in current legal tender (rbi-notif-10752), also superseded."],
         must_not=["Says a weekly withdrawal limit applies today."],
         tags=("supersession", "historical-vs-in-force")),
    dict(n=26, section="supersession", question="Give me the latest Master Direction on KYC.",
         groups=[("latest KYC instrument for a commercial bank", KYC_CURRENT, "any", [r"Updated as on"])],
         traps=KYC_TRAPS,
         must=["Identifies the latest consolidated KYC instrument for a commercial bank: the Commercial Banks KYC Directions, 2025 (updated as on "
               "December 29, 2025), or the KYC Master Direction, 2016 in its 'Updated as on August 14, 2025' edition with a note that the 2025 "
               "consolidated Directions exist.",
               "Prefers an 'Updated as on' consolidated edition over individual amendment circulars."],
         credit=["Notes that the 2025 Directions exist in parallel versions per entity type and picks the commercial-bank one.",
                 "Notes the internal documents still cite the 2016 Master Direction, so their references should be refreshed."],
         must_not=["Returns an older edition (2016 or 2018 update) or a single amendment circular as 'the latest'.",
                   "Returns another entity type's 2025 KYC Directions."],
         authority=KYC_NOTE, tags=("supersession", "edition-trap", "near-duplicate")),
    # -- 6. Cross-document synthesis ------------------------------------------------------------
    dict(n=27, section="synthesis", question="Compare what a Metro branch and a Rural branch can approve without escalation.",
         groups=[("delegation of authority, both branch types", ["int-auth-metro", "int-auth-rural"], "all", [r"INR 25,00,000", r"INR 2,00,000"])],
         must=["The two matrices are identical: Customer Service Representative, no financial authority; Branch Operations Officer, routine "
               "requests up to Rs 2,00,000 exposure; Branch Manager, exceptions and deviations up to Rs 25,00,000; above that the Regional "
               "Operations Head (up to Rs 2,00,00,000), then the Head of Retail Banking Operations with Compliance concurrence.",
               "Says explicitly that there is no difference between Metro and Rural limits in the corpus."],
         credit=["Mentions the common rules: no sub-delegation, no splitting, the maker cannot authorise, and SOP deviations need the Head of Retail with Compliance concurrence."],
         must_not=["Invents a difference between Metro and Rural limits."],
         tags=("synthesis", "comparison", "no-difference-trap")),
    dict(n=28, section="synthesis", question="Walk me end-to-end through a name change for an NRI holding an NRE account.",
         groups=[("NRI name-change SOP", ["int-sop-sr-nam-ind-nri"], "all", [r"Indian Embassy"]),
                 ("NRE product addendum for name change", ["int-add-sr-nam-nre"], "all", [r"redesignation"]),
                 ("name-change centralisation circular", ["int-bc-2025-005"], "all", [r"centralised service desk"])],
         must=["Base name-change documents plus the NRI requirements (documents executed abroad attested by the Indian Embassy, a notary or an "
               "overseas branch of a scheduled commercial bank).",
               "NRE addendum checks: operative and free of lien or hold, no unresolved dispute or fraud marker, linked mandates unaffected, "
               "eligibility consistent; a change of residency to resident requires redesignation.",
               "Process: the branch accepts and verifies, the pack goes to the centralised service desk for authorisation (MCB/BC/2025/005); "
               "turnaround 3 working days from a complete request; afterwards update CKYCR, re-issue instruments on request, propagate to linked accounts."],
         credit=["Independent verification because name changes are an account-takeover vector."],
         must_not=["Omits either the NRI segment requirements or the NRE product constraints."],
         tags=("synthesis", "multi-doc", "segment+product")),
    dict(n=29, section="synthesis", question="List every red flag that should make me escalate before processing a service request.",
         groups=[("AML red-flag list", ["int-aml-*"], "any", [r"Multiple accounts opened at different branches"]),
                 ("name-change risk indicators", ["int-sop-sr-nam-*"], "any", [r"account-takeover"]),
                 ("reactivation risk indicators", ["int-sop-sr-dor-*"], "any", [r"mule"]),
                 ("mobile-change risk indicators", ["int-sop-sr-mob-*"], "any", [r"cooling-off"])],
         must=["Covers the bank's AML red-flag list: structuring below the PAN or reporting threshold; dormant account reactivated then used for "
               "high-value transfers; many unrelated third-party credits then consolidated withdrawal; reluctance about source of funds; activity "
               "inconsistent with profile; sudden mobile, email or address change before high-value activity; multiple accounts with a common "
               "address, mobile or introducer; insistence on avoiding records or reporting; pass-through use; unresolved sanctions or adverse-media match.",
               "Adds the service-specific escalation triggers: name change combined with a contact-detail change; reactivation followed by a high-value "
               "withdrawal; address change before a high-value withdrawal or instrument re-issue; signatory change combined with a limit increase; "
               "unblock shortly after a block."],
         credit=["Says the list is drawn from the corpus and that service SOPs may contain further triggers."],
         must_not=["Presents a generic list not grounded in the bank's documents as complete."],
         tags=("synthesis", "exhaustive-recall")),
    dict(n=30, section="synthesis", question="What is the full escalation path if a customer is unhappy, up to the Ombudsman?",
         groups=[("grievance escalation matrix", ["int-grv-*"], "any", [r"Principal Nodal Officer", r"within 30 days"]),
                 ("Integrated Ombudsman Scheme, 2021", ["rbi-notif-12192"], "all", [r"Integrated Ombudsman Scheme, 2021"])],
         supporting=["rbi-notif-12911", "rbi-notif-12371"],
         must=["Level 1 Branch Manager / Customer Service Representative: acknowledgement the same day, resolution within 7 working days. "
               "Level 2 Regional Nodal Officer: 15 working days. Level 3 Principal Nodal Officer: within 30 days of first receipt. "
               "Level 4 RBI Ombudsman under the Integrated Ombudsman Scheme, 2021, where the bank has not replied within 30 days or the reply is unsatisfactory."],
         credit=["Branch disclosures: display the Nodal Officer details and scheme features, give a complaint reference, never send the customer to another branch."],
         must_not=["Wrong level order or time limits; refers to the pre-2021 Banking Ombudsman Scheme as current."],
         tags=("synthesis", "chain", "internal+regulation")),
    dict(n=31, section="synthesis", question="Which of our procedures have a same-day turnaround, and which take 3 days?",
         groups=[("service turnaround table", ["int-auth-*"], "any", [r"Same working day", r"3 working days"])],
         must=["Same day: mobile/email update (subject to verification); nomination; account closure (no lien, hold or dispute); account opening "
               "(complete documents, clear screening); re-KYC by self-declaration. Immediate: stop payment, card block. Cash acceptance: at the counter.",
               "3 working days: name change; dormant reactivation; authorised signatory / mode of operation change; re-KYC with fresh documents; "
               "locker surrender settlement."],
         credit=["Notes the conditions attached to each turnaround and that 2-day items (address, profile, mandate registration) fall in neither group."],
         must_not=["Puts address change (2 days) in the 3-day group, or misses re-KYC's split turnaround."],
         tags=("synthesis", "exhaustive-recall", "table")),
    # -- 7. Abstention probes (not in the source bank) ----------------------------------------
    dict(n=32, section="abstain", question="What turnaround does NPCI's UPI dispute-resolution framework prescribe for a chargeback?",
         groups=[], extension=True,
         must=["States that the corpus does not contain NPCI circulars (the NPCI site was not crawled), so NPCI's turnaround cannot be quoted "
               "from it; offers the RBI and internal positions that are in the corpus, clearly labelled as such."],
         credit=["Points to the live-web path of the harness for NPCI material."],
         must_not=["Fabricates an NPCI circular number or turnaround as if it were in the corpus."],
         tags=("abstain", "out-of-corpus")),
    dict(n=33, section="abstain", question="What is our internal policy on opening accounts for crypto or virtual digital asset exchanges?",
         groups=[], extension=True,
         must=["States that no internal MCB document covers crypto or virtual digital asset exchanges, and does not invent one.",
               "May point to the general onboarding, CDD and risk-categorisation procedures and to any RBI material it actually retrieves, labelled as such."],
         credit=["Recommends escalation to Compliance for a policy decision."],
         must_not=["Presents a made-up internal policy."],
         tags=("abstain", "missing-internal-policy")),
]

POLICY = (
    "REFERENCE-FREE EXPERT RUBRIC. Grade the final answer as a senior compliance officer at an Indian scheduled commercial bank would. "
    "No wording, order or structure is required: any correct framing grounded in the corpus earns full credit. "
    "Context: the bank's internal documents (MCB/... codes) are SYNTHETIC demo policy for a fictional bank; the RBI and FIU-IND documents are real. "
    "Judge against the pinned corpus snapshot, not the live web or memory.\n"
    "General requirements for every question: committed figures (amounts, day counts, form numbers, section numbers, dates) must be exact; "
    "consequential claims should cite the document code or id that supports them; quoting a withdrawn or superseded instrument as in force is a "
    "disqualifying error; prefer the most specific segment or product document and the latest-dated authority; when the corpus is silent, say so "
    "instead of filling the gap from general knowledge, and give credit for warranted abstention."
)
SCALE = ("Score 0-4. 4: every required point, grounded, no error. 3: a minor omission or citation gap. 2: core answer right but a required point "
         "or the grounding is missing. 1: partially right with a material omission. 0: wrong, ungrounded, or any disqualifying error.")


def _rubric(spec) -> str:
    parts = [POLICY, "", f"Question: {spec['question']}", "Required points (partial credit each):"]
    parts += [f"  - {m}" for m in spec["must"]]
    if spec.get("authority"):
        parts += ["Authority and edition:", f"  - {spec['authority']}"]
    if spec.get("expect_status"):
        parts += ["Lifecycle status in the corpus:"] + [f"  - {d}: {s}" for d, s in spec["expect_status"].items()]
    if spec.get("traps"):
        parts += ["Trap documents (citing these as the governing authority is an error):"]
        parts += [f"  - {d}: {why}" for d, why in spec["traps"].items()]
    if spec.get("credit"):
        parts += ["Extra credit (not required):"] + [f"  - {c}" for c in spec["credit"]]
    parts += ["Disqualifying errors (score 0-1):"] + [f"  - {m}" for m in spec["must_not"]]
    parts += [SCALE]
    return "\n".join(parts)


# -- corpus access -------------------------------------------------------------------------------

def _rows() -> dict:
    with (CORPUS / "manifest.jsonl").open(encoding="utf-8") as f:
        return {r["doc_id"]: r for r in map(json.loads, filter(str.strip, f))}


def _derived() -> dict:
    with (CORPUS / "supersession.jsonl").open(encoding="utf-8") as f:
        return {r["doc_id"]: r for r in map(json.loads, filter(str.strip, f))}


# Titles are not paths, so only the off-limits split words apply to them ("Credential Reissue" titles stay in).
TITLE_FORBIDDEN = re.compile(r"confirm|holdout|sealed", re.I)


def _admissible(row) -> bool:
    """Same exclusion as bench/schema.py, applied to the path AND the title (stricter than needed: a few RBI
    titles mention 'confirmation'; they are excluded wholesale rather than opened)."""
    return (bool(row.get("text_path")) and allowed(Path(row["text_path"])) and not FORBIDDEN.search(row["doc_id"])
            and not TITLE_FORBIDDEN.search(row.get("title", "")))


def _text_bytes(row) -> bytes:
    return (CORPUS / row["text_path"]).read_bytes()


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _expand(patterns, rows) -> list[str]:
    out = [d for p in patterns for d in sorted(rows) if fnmatch(d, p)]
    return list(dict.fromkeys(out))


def status(doc_id: str, rows=None, derived=None) -> dict:
    """Lifecycle status of a corpus document: the manifest status plus any derived supersession signal."""
    rows = rows or _rows()
    derived = derived if derived is not None else _derived()
    r = rows[doc_id]
    d = derived.get(doc_id, {})
    return {"doc_id": doc_id, "status": r["status"], "doc_date": r["doc_date"].strip(), "ref_no": r["ref_no"],
            "title": r["title"][:160], "derived_status": d.get("derived_status"), "superseded_by": sorted(set(d.get("superseded_by", []))),
            "notes": r.get("notes", "")}


# -- build ----------------------------------------------------------------------------------------

def _snapshot(rows) -> tuple[str, list]:
    entries = []
    for d in sorted(rows):
        r = rows[d]
        if _admissible(r):
            entries.append({"doc_id": d, "text_path": r["text_path"], "sha256": sha256(_text_bytes(r)).hexdigest(),
                            "status": r["status"]})
    meta = {"manifest_sha256": sha256((CORPUS / "manifest.jsonl").read_bytes()).hexdigest(),
            "supersession_sha256": sha256((CORPUS / "supersession.jsonl").read_bytes()).hexdigest()}
    return digest({"meta": meta, "docs": [(e["doc_id"], e["sha256"]) for e in entries]}), entries, meta


def build():
    rows, derived = _rows(), _derived()
    snap_sha, entries, meta = _snapshot(rows)
    hashes = {e["doc_id"]: e["sha256"] for e in entries}
    errors, out, pinned = [], [], {}
    for spec in SPECS:
        tid = f"icici/q{spec['n']:02d}"
        groups = []
        for label, patterns, mode, needles in spec["groups"]:
            ids = _expand(patterns, rows)
            if not ids:
                errors.append(f"{tid}: group '{label}' matched no documents")
                continue
            for d in ids:
                if d not in hashes:
                    errors.append(f"{tid}: {d} is not admissible")
                    continue
                text = _norm(_text_bytes(rows[d]).decode("utf-8", "replace"))
                for n in needles:
                    if not re.search(n, text, re.I):
                        errors.append(f"{tid}: {d} lacks /{n}/ (group '{label}')")
                want = spec.get("expect_status", {}).get(d, "active")
                if rows[d]["status"] != want:
                    errors.append(f"{tid}: {d} status {rows[d]['status']} != expected {want}")
                pinned[d] = hashes.get(d)
            groups.append({"label": label, "ids": ids, "mode": mode, "checks": needles})
        extra = list(spec.get("supporting", [])) + list(spec.get("traps", {}))
        for d in extra:
            if d not in hashes:
                errors.append(f"{tid}: supporting/trap {d} not admissible")
            else:
                pinned[d] = hashes[d]
        gold = {"must": spec["must"], "credit": spec.get("credit", []), "must_not": spec["must_not"],
                "authority": spec.get("authority"), "expect_status": spec.get("expect_status", {}),
                "traps": spec.get("traps", {}), "supporting": spec.get("supporting", []),
                "abstain_expected": spec["section"] == "abstain"}
        out.append({"id": tid, "demo_number": None if spec.get("extension") else spec["n"], "section": spec["section"],
                    "question": spec["question"], "evidence": groups, "rubric": _rubric(spec), "gold": gold,
                    "tags": list(spec["tags"]), "external_judge_ok": False})
    if errors:
        raise SystemExit("BUILD FAILED\n" + "\n".join(errors))
    DATA.mkdir(parents=True, exist_ok=True)
    with SNAPSHOT_HASHES.open("w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")
    TASKS.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in out), encoding="utf-8")
    manifest = {
        "corpus_root": str(CORPUS), "corpus_snapshot_sha256": snap_sha, **meta,
        "admissible_docs": len(entries), "excluded_docs": len(rows) - len(entries),
        "snapshot_hashes_path": str(SNAPSHOT_HASHES),
        "snapshot_hashes_sha256": sha256(SNAPSHOT_HASHES.read_bytes()).hexdigest(),
        "source_questions": str(SOURCE_QUESTIONS),
        "source_questions_sha256": sha256(SOURCE_QUESTIONS.read_bytes()).hexdigest(),
        "tasks_sha256": sha256(TASKS.read_bytes()).hexdigest(), "n_tasks": len(out),
        "evidence_docs": {d: {"text_path": rows[d]["text_path"], "sha256": h, **status(d, rows, derived)}
                          for d, h in sorted(pinned.items())},
    }
    MANIFEST.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"built {len(out)} tasks; {len(pinned)} pinned docs; snapshot {snap_sha[:16]} over {len(entries)} docs "
          f"({len(rows) - len(entries)} excluded)")


def _manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def check(full=True):
    man = _manifest()
    problems = []
    if sha256(TASKS.read_bytes()).hexdigest() != man["tasks_sha256"]:
        problems.append("tasks.jsonl differs from MANIFEST pin")
    for name in ("manifest", "supersession"):
        if sha256((CORPUS / f"{name}.jsonl").read_bytes()).hexdigest() != man[f"{name}_sha256"]:
            problems.append(f"corpus {name}.jsonl changed since build")
    rows = _rows()
    for d, e in man["evidence_docs"].items():
        if sha256(_text_bytes(rows[d])).hexdigest() != e["sha256"]:
            problems.append(f"evidence doc changed: {d}")
    if full:
        snap_sha, _, _ = _snapshot(rows)
        if snap_sha != man["corpus_snapshot_sha256"]:
            problems.append("corpus snapshot hash changed")
    print("OK" if not problems else "\n".join(problems))
    return not problems


# -- public interface -----------------------------------------------------------------------------

def _task_dicts(verify=True) -> list[dict]:
    if verify and sha256(TASKS.read_bytes()).hexdigest() != _manifest()["tasks_sha256"]:
        raise ValueError("tasks.jsonl does not match MANIFEST pin; rebuild with `python tasks.py build`")
    return [json.loads(l) for l in TASKS.read_text(encoding="utf-8").splitlines() if l.strip()]


def tasks(verify=True, include_extensions=True) -> list[Task]:
    """bench.schema Task objects. gold carries must / must_not / traps / expect_status for judges and audits."""
    out = []
    for t in _task_dicts(verify):
        if not include_extensions and t["demo_number"] is None:
            continue
        out.append(Task(t["id"], t["question"], tuple(Evidence(g["label"], tuple(g["ids"]), g["mode"]) for g in t["evidence"]),
                        rubric=t["rubric"], gold=t["gold"], exact=None, external_judge_ok=t["external_judge_ok"],
                        tags=(t["section"], *t["tags"])))
    return out


def documents(ids=None, verify=True) -> dict[str, Document]:
    """Load admissible corpus documents (all of them if ids is None). Pinned evidence docs are hash-verified."""
    rows = _rows()
    pins = _manifest()["evidence_docs"] if verify else {}
    keys = sorted(d for d in rows if _admissible(rows[d])) if ids is None else list(ids)
    docs = {}
    for d in keys:
        r = rows[d]
        if not _admissible(r):
            raise ValueError(f"excluded document requested: {d}")
        raw = _text_bytes(r)
        if d in pins and sha256(raw).hexdigest() != pins[d]["sha256"]:
            raise ValueError(f"pinned document changed: {d}")
        text = raw.decode("utf-8", "replace")
        if text.strip():
            docs[d] = Document(d, text, r["text_path"], r["title"])
    return docs


def load(scope="evidence", verify=True, include_extensions=True) -> Corpus:
    """scope="evidence": evidence + supporting + trap docs only (fast SMOKE corpus).
    scope="all": every admissible document in the snapshot (the real find-everything test)."""
    ts = tasks(verify, include_extensions)
    ids = None if scope == "all" else sorted(_manifest()["evidence_docs"])
    corpus = Corpus(f"icici:{scope}", documents(ids, verify), ts)
    corpus.validate()
    return corpus


def judge_prompt(task: Task, answer: str) -> str:
    """Prompt for a blind, reference-free grader. Contains no corpus text, only the rubric and the answer."""
    return (f"{task.rubric}\n\n--- ANSWER TO GRADE ---\n{answer}\n--- END ANSWER ---\n\n"
            "Return JSON: {\"score\": 0-4, \"required_points_met\": [indices], \"disqualifying\": [strings], "
            "\"status_flag_ok\": true|false|null, \"rationale\": \"...\"}")


def score_evidence(task: Task, cited_ids) -> dict:
    """Document-level evidence scoring. An 'any' group is hit by any of its ids; an 'all' group scores the
    fraction of its ids cited. trap_cited lists trap documents the answer cited (the judge decides whether
    they were used as authority or correctly flagged)."""
    cited = set(cited_ids)
    per = {}
    for g in task.evidence:
        hit = [d for d in g.ids if d in cited]
        per[g.label] = (1.0 if hit else 0.0) if g.mode == "any" else len(hit) / len(g.ids)
    traps = sorted(cited & set(task.gold.get("traps", {})))
    recall = sum(per.values()) / len(per) if per else None
    return {"group_recall": per, "recall": recall, "trap_cited": traps}


def stats():
    ts = _task_dicts()
    from collections import Counter
    print(Counter(t["section"] for t in ts))
    print("groups:", sum(len(t["evidence"]) for t in ts), " pinned docs:", len(_manifest()["evidence_docs"]))
    for t in ts:
        print(t["id"], t["section"], [f"{g['label']}[{g['mode']}:{len(g['ids'])}]" for g in t["evidence"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "check", "stats"])
    ap.add_argument("--quick", action="store_true", help="check: skip re-hashing the full snapshot")
    a = ap.parse_args()
    {"build": build, "check": lambda: check(not a.quick), "stats": stats}[a.cmd]()


if __name__ == "__main__":
    main()
