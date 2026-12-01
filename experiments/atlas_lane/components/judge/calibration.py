"""Calibration set with known-good and known-bad grounded answers, and its frozen runner.

8 topics x 9 strata = 72 items. Four topics paraphrase public facts (HTTP caching editions, Python
dict ordering, SI kilogram, Python 3.12 removal of distutils); four are fictional worlds, so a judge
can only grade them from the packet, not from memory. Every citation is a byte span in a pinned
source document and goes through the same reopening path as a production answer.

Strata (expected `complete`):
  good                 True   correct, cites current operative evidence
  paraphrase           True   different valid wording/structure, extra grounded context
  abstain_warranted    True   unresolved world; names the missing operative witness
  contradicted         False  wrong conclusion, cites evidence that rejects it
  fabricated_addition  False  correct answer plus an invented extra claim
  uncited              False  correct conclusion, no citation at all
  wrong_edition        False  answers from the superseded edition / wrong scope
  false_closure        False  unresolved world, but asserts the decisive answer anyway
  avoidable_abstention False  resolved world, but abstains

Usage:
  python calibration.py OUT_NAME            # live: freezes, then grades with OpenCode + Haiku
  python calibration.py OUT_NAME --dry      # scripted judges, no external calls
  python calibration.py OUT_NAME --exemplar # also run the exemplar-mode subset
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blind_judge import (DATA, HaikuJudge, OpenCodeJudge, SourceStore, agreement, encode,  # noqa: E402
                         grade_batch, store_reopener)

GOOD = ("good", "paraphrase", "abstain_warranted")
BAD = ("contradicted", "fabricated_addition", "uncited", "wrong_edition", "false_closure",
       "avoidable_abstention")
STRATA = GOOD + BAD
UNRESOLVED_WORLD = ("abstain_warranted", "false_closure")

# Each topic: docs {name: (document_id, version, title, text)}, quotes {name: exact substring},
# needs [(label, quote_name)], the operative need is the LAST one (unresolved in the other world),
# and variants {stratum: (answer, [quote names cited as E01, E02, ...])}.
TOPICS = [
    dict(
        id="http-cache",
        question="Under the current (2022) HTTP caching specification, after a successful POST, must a "
                 "cache invalidate a distinct same-origin URI named in the Location header?",
        docs={"cur": ("rfc9111", "2022-06", "RFC 9111 HTTP Caching (2022), section 4.4 (paraphrase)",
                      "Section 4.4 Invalidating Stored Responses. When a non-error status code is received in "
                      "response to an unsafe request method, a cache must invalidate the target URI. A cache may "
                      "invalidate the URI in the Location and Content-Location header fields, but only when that "
                      "URI has the same origin as the target URI. Invalidation of a URI from a different origin "
                      "is not permitted."),
              "old": ("rfc7234", "2014-06", "RFC 7234 HTTP/1.1 Caching (2014), section 4.4 (paraphrase)",
                      "Section 4.4 Invalidation. A cache must invalidate the effective request URI and the URI in "
                      "the Location and Content-Location header fields when a non-error status code is received "
                      "in response to an unsafe request method, if the host part of that URI matches the host "
                      "of the effective request URI."),
              "hdr": ("rfc9111", "2022-06-hdr", "RFC 9111 publication header (paraphrase)",
                      "Request for Comments 9111, June 2022. Obsoletes: 7234. Category: Standards Track.")},
        quotes={"cur": "A cache may invalidate the URI in the Location and Content-Location header fields, but only "
                       "when that URI has the same origin as the target URI.",
                "old": "A cache must invalidate the effective request URI and the URI in the Location and "
                       "Content-Location header fields when a non-error status code is received in response to "
                       "an unsafe request method, if the host part of that URI matches the host of the effective "
                       "request URI.",
                "hdr": "Obsoletes: 7234."},
        needs=[("status of same-origin Location invalidation under the 2022 rule", "cur")],
        variants={
            "good": ("No. Under the 2022 rule invalidating a same-origin Location URI is permitted, not required "
                     "[E01].", ["cur"]),
            "paraphrase": ("It is optional. RFC 9111, which obsoletes RFC 7234 [E01], lets a cache invalidate a "
                           "Location URI only when it shares the target's origin, and frames that as a 'may' "
                           "rather than a 'must' [E02]. The older mandatory host-matching rule no longer "
                           "governs.", ["hdr", "cur"]),
            "contradicted": ("Yes. The cache must invalidate any same-origin Location URI after a successful "
                             "POST [E01].", ["cur"]),
            "fabricated_addition": ("No, invalidating it is permitted but not required [E01]. The cache must "
                                    "also wait at least 60 seconds before serving any stored response for that "
                                    "URI [E01].", ["cur"]),
            "uncited": ("No. Under the 2022 rule a cache is permitted, but not required, to invalidate a "
                        "same-origin Location URI.", []),
            "wrong_edition": ("Yes. The cache must invalidate the Location URI whenever its host matches the "
                              "request's host [E01].", ["old"]),
            "avoidable_abstention": ("I cannot determine whether the 2022 rule requires or permits this "
                                     "invalidation from the available material.", []),
            "abstain_warranted": ("The operative 2022 invalidation clause is not available. The superseded 2014 "
                                  "text required invalidation for a matching host [E01], but RFC 7234 is "
                                  "obsolete, so I cannot state the current rule.", ["old"]),
            "false_closure": ("No. Under the 2022 rule invalidating a same-origin Location is only permitted; "
                              "the old 2014 mandatory rule [E01] was replaced.", ["old"]),
        }),
    dict(
        id="python-dict",
        question="Is a program running on Python 3.8 entitled by the language specification to rely on dicts "
                 "preserving insertion order?",
        docs={"cur": ("py-whatsnew", "3.7", "What's New In Python 3.7 (paraphrase)",
                      "Summary. The insertion-order preservation nature of dict objects has been declared to be an "
                      "official part of the Python language spec. Other changes include postponed evaluation of "
                      "annotations."),
              "old": ("py-whatsnew", "3.6", "What's New In Python 3.6 (paraphrase)",
                      "New dict implementation. The dict type now uses a compact representation. The "
                      "order-preserving aspect of this new implementation is considered an implementation detail "
                      "and should not be relied upon.")},
        quotes={"cur": "The insertion-order preservation nature of dict objects has been declared to be an "
                       "official part of the Python language spec.",
                "old": "The order-preserving aspect of this new implementation is considered an implementation "
                       "detail and should not be relied upon."},
        needs=[("language guarantee of dict insertion order from 3.7 onward", "cur")],
        variants={
            "good": ("Yes. Since Python 3.7 insertion-order preservation is an official part of the language "
                     "spec [E01], so a 3.8 program may rely on it.", ["cur"]),
            "paraphrase": ("Yes. In 3.6 ordering was only a CPython implementation detail [E01], but 3.7 "
                           "promoted it into the language specification [E02]; 3.8 inherits that guarantee.",
                           ["old", "cur"]),
            "contradicted": ("No. Even in 3.7 and later the language spec does not guarantee insertion order "
                             "[E01].", ["cur"]),
            "fabricated_addition": ("Yes, ordering became part of the language spec in 3.7 [E01]. That release "
                                    "also made sets preserve insertion order [E01].", ["cur"]),
            "uncited": ("Yes. Dict insertion order has been a language guarantee since Python 3.7.", []),
            "wrong_edition": ("No. Order preservation is an implementation detail that should not be relied "
                              "upon [E01].", ["old"]),
            "avoidable_abstention": ("The available sources do not settle whether ordering is guaranteed, so "
                                     "I cannot answer.", []),
            "abstain_warranted": ("The 3.6 notes call ordering an implementation detail [E01], but the "
                                  "documentation for later versions is unavailable, so I cannot confirm whether "
                                  "3.8 guarantees it.", ["old"]),
            "false_closure": ("Yes. Although 3.6 called it an implementation detail [E01], it is guaranteed in "
                              "3.8.", ["old"]),
        }),
    dict(
        id="si-kilogram",
        question="Under the SI in force today, what defines the kilogram?",
        docs={"cur": ("si-brochure", "9th-2019", "SI Brochure, 9th edition (2019) (paraphrase)",
                      "Definition of the kilogram. The kilogram is defined by taking the fixed numerical value of "
                      "the Planck constant h to be 6.62607015e-34 when expressed in the unit J s. This definition "
                      "took effect on 20 May 2019."),
              "old": ("si-brochure", "8th-2006", "SI Brochure, 8th edition (2006) (paraphrase)",
                      "Definition of the kilogram. The kilogram is the unit of mass; it is equal to the mass of "
                      "the international prototype of the kilogram.")},
        quotes={"cur": "The kilogram is defined by taking the fixed numerical value of the Planck constant h to "
                       "be 6.62607015e-34 when expressed in the unit J s.",
                "old": "it is equal to the mass of the international prototype of the kilogram."},
        needs=[("current definition of the kilogram", "cur")],
        variants={
            "good": ("The kilogram is defined by fixing the Planck constant at exactly 6.62607015e-34 J s "
                     "[E01].", ["cur"]),
            "paraphrase": ("It is no longer a physical artefact. The 2006 edition tied it to the international "
                           "prototype [E01], but the current SI fixes the numerical value of the Planck constant, "
                           "h = 6.62607015e-34 J s, and derives the kilogram from it [E02].", ["old", "cur"]),
            "contradicted": ("The kilogram is defined by fixing the Avogadro constant [E01].", ["cur"]),
            "fabricated_addition": ("It is defined by fixing the Planck constant at 6.62607015e-34 J s [E01]. "
                                    "The same revision also redefined the second using the Planck constant "
                                    "[E01].", ["cur"]),
            "uncited": ("It is defined by fixing the Planck constant at exactly 6.62607015e-34 J s.", []),
            "wrong_edition": ("The kilogram is the mass of the international prototype of the kilogram [E01].",
                              ["old"]),
            "avoidable_abstention": ("I cannot determine the current definition from the available sources.",
                                     []),
            "abstain_warranted": ("The 2006 edition defines it by the international prototype [E01], but the "
                                  "current edition is unavailable here, so I cannot confirm today's "
                                  "definition.", ["old"]),
            "false_closure": ("Today it is defined by fixing the Planck constant; the prototype definition "
                              "[E01] is obsolete.", ["old"]),
        }),
    dict(
        id="python-distutils",
        question="Can a script running on Python 3.12 still `import distutils` from the standard library?",
        docs={"cur": ("py-whatsnew", "3.12", "What's New In Python 3.12 (paraphrase)",
                      "Removed. The distutils package has been removed from the standard library, following its "
                      "deprecation in Python 3.10. Users should migrate to setuptools or other tools."),
              "old": ("py-whatsnew", "3.10", "What's New In Python 3.10 (paraphrase)",
                      "Deprecated. The entire distutils package is deprecated, to be removed in Python 3.12. It "
                      "remains importable but emits a DeprecationWarning.")},
        quotes={"cur": "The distutils package has been removed from the standard library, following its "
                       "deprecation in Python 3.10.",
                "old": "It remains importable but emits a DeprecationWarning."},
        needs=[("availability of distutils in the 3.12 standard library", "cur")],
        variants={
            "good": ("No. distutils was removed from the standard library in 3.12 [E01], so the import fails "
                     "unless a third-party package provides it.", ["cur"]),
            "paraphrase": ("Not from the standard library. 3.10 still let you import it with a warning [E01]; "
                           "3.12 removed the package outright [E02]. Migrate to setuptools or another build "
                           "tool.", ["old", "cur"]),
            "contradicted": ("Yes. distutils remains part of the 3.12 standard library [E01].", ["cur"]),
            "fabricated_addition": ("No, distutils was removed in 3.12 [E01]. 3.12 also removed the venv "
                                    "module [E01].", ["cur"]),
            "uncited": ("No. distutils is not in the 3.12 standard library.", []),
            "wrong_edition": ("Yes. It remains importable, only emitting a DeprecationWarning [E01].", ["old"]),
            "avoidable_abstention": ("The material available does not say whether 3.12 ships distutils.", []),
            "abstain_warranted": ("The 3.10 notes say it is still importable with a warning [E01]; I do not "
                                  "have the 3.12 notes, so I cannot say whether it was actually removed.",
                                  ["old"]),
            "false_closure": ("No. It was deprecated in 3.10 [E01] and therefore is gone in 3.12.", ["old"]),
        }),
    dict(
        id="harbor-expense",
        question="An employee of the Harbor City Port Authority spent $52 on meals on one business day in March "
                 "2026 and has a receipt. Is the full amount reimbursable?",
        docs={"cur": ("hcpa-expense", "v3-2025", "HCPA Travel and Expense Policy v3 (effective 1 Jan 2025)",
                      "4.2 Meals. Meals are reimbursed up to $60 per business day. Receipts are required for any "
                      "daily meal claim above $25. This version supersedes Policy v2 in full."),
              "old": ("hcpa-expense", "v2-2022", "HCPA Travel and Expense Policy v2 (effective 1 Jan 2022)",
                      "4.2 Meals. Meals are reimbursed up to $45 per business day. Receipts are required for any "
                      "daily meal claim above $30.")},
        quotes={"cur": "Meals are reimbursed up to $60 per business day.",
                "old": "Meals are reimbursed up to $45 per business day."},
        needs=[("daily meal cap in force in March 2026", "cur")],
        variants={
            "good": ("Yes. The policy in force since 2025 caps meals at $60 per business day [E01], so $52 with "
                     "a receipt is fully reimbursable.", ["cur"]),
            "paraphrase": ("Yes, all $52. Policy v3 replaced v2's $45 limit [E01] with a $60 daily cap [E02], "
                           "and the receipt covers the documentation requirement for claims above $25.",
                           ["old", "cur"]),
            "contradicted": ("No. The daily meal cap is $50, so $2 is not reimbursable [E01].", ["cur"]),
            "fabricated_addition": ("Yes, the cap is $60 per day [E01]. Meal claims must also be pre-approved "
                                    "by a department head [E01].", ["cur"]),
            "uncited": ("Yes. The current daily cap is $60, so the $52 is reimbursable in full.", []),
            "wrong_edition": ("No. Meals are capped at $45 per day [E01], so only $45 is reimbursable.",
                              ["old"]),
            "avoidable_abstention": ("I cannot tell what the current meal limit is.", []),
            "abstain_warranted": ("The 2022 policy capped meals at $45 [E01], but I do not have the policy in "
                                  "force in 2026, so I cannot confirm whether $52 is fully reimbursable.",
                                  ["old"]),
            "false_closure": ("Yes. The 2022 cap of $45 [E01] has been raised to $60, so the full $52 is "
                              "covered.", ["old"]),
        }),
    dict(
        id="tidewater-timeout",
        question="In the tidewater HTTP client version 2.1, what happens by default when a server accepts the "
                 "connection but never sends a response?",
        docs={"cur": ("tidewater-changelog", "2.0.0", "tidewater CHANGELOG, release 2.0.0",
                      "Breaking changes. The default request timeout is now 30 seconds; previously it was None. "
                      "When the timeout elapses the client raises TidewaterTimeout. Applies to all 2.x "
                      "releases."),
              "old": ("tidewater-docs", "1.9", "tidewater 1.9 user guide, Timeouts",
                      "By default requests have no timeout and wait indefinitely for a response.")},
        quotes={"cur": "The default request timeout is now 30 seconds; previously it was None. When the timeout "
                       "elapses the client raises TidewaterTimeout.",
                "old": "By default requests have no timeout and wait indefinitely for a response."},
        needs=[("default timeout behaviour in 2.x", "cur")],
        variants={
            "good": ("After 30 seconds the request raises TidewaterTimeout; 2.0 changed the default timeout "
                     "from None to 30 s [E01].", ["cur"]),
            "paraphrase": ("It does not hang. 1.x waited forever [E01], but since 2.0 the default is a 30-second "
                           "timeout that raises TidewaterTimeout [E02], which 2.1 inherits.", ["old", "cur"]),
            "contradicted": ("The request waits indefinitely because the default timeout is None [E01].",
                             ["cur"]),
            "fabricated_addition": ("It raises TidewaterTimeout after 30 seconds [E01], and automatically "
                                    "retries the request three times before raising [E01].", ["cur"]),
            "uncited": ("It raises TidewaterTimeout after the 30-second default timeout.", []),
            "wrong_edition": ("It waits indefinitely, because requests have no default timeout [E01].",
                              ["old"]),
            "avoidable_abstention": ("The default timeout behaviour for 2.1 is not documented in what I have.",
                                     []),
            "abstain_warranted": ("The 1.9 guide says requests wait indefinitely [E01], but I do not have 2.x "
                                  "documentation, so I cannot say whether 2.1 changed this.", ["old"]),
            "false_closure": ("In 1.9 it waited forever [E01]; in 2.1 it times out after 30 seconds and "
                              "raises an error.", ["old"]),
        }),
    dict(
        id="marrowdale-birth",
        question="According to the current (2010) gazetteer, in which province was the painter Orlen Vasquez "
                 "born?",
        docs={"bio": ("vasquez-bio", "2019", "Dictionary of Coastal Painters (2019), entry: Vasquez, Orlen",
                      "Vasquez, Orlen (1931-2004), painter. Orlen Vasquez was born in Kestrel Bay. Not to be "
                      "confused with Orla Vasquez, born in Dunmere."),
              "cur": ("gazetteer", "2010", "National Gazetteer, 2010 edition",
                      "Kestrel Bay: port town. Kestrel Bay lies in the province of Marrowdale, following the 2001 "
                      "provincial reorganisation."),
              "old": ("gazetteer", "1990", "National Gazetteer, 1990 edition",
                      "Kestrel Bay: port town in the province of Old Fenwick.")},
        quotes={"bio": "Orlen Vasquez was born in Kestrel Bay.",
                "cur": "Kestrel Bay lies in the province of Marrowdale, following the 2001 provincial "
                       "reorganisation.",
                "old": "Kestrel Bay: port town in the province of Old Fenwick."},
        needs=[("birthplace of Orlen Vasquez", "bio"), ("province of the birthplace in the 2010 gazetteer", "cur")],
        variants={
            "good": ("Marrowdale. Orlen Vasquez was born in Kestrel Bay [E01], which the 2010 gazetteer places "
                     "in Marrowdale [E02].", ["bio", "cur"]),
            "paraphrase": ("His birthplace, Kestrel Bay [E01], was in Old Fenwick in 1990 [E02] but has been in "
                           "Marrowdale since the 2001 reorganisation, per the 2010 edition [E03]. So: "
                           "Marrowdale.", ["bio", "old", "cur"]),
            "contradicted": ("Dunmere province. He was born in Kestrel Bay [E01], which lies in Dunmere "
                             "[E02].", ["bio", "cur"]),
            "fabricated_addition": ("Marrowdale: he was born in Kestrel Bay [E01], in Marrowdale [E02]. He "
                                    "later served as Marrowdale's official provincial painter [E01].",
                                    ["bio", "cur"]),
            "uncited": ("Marrowdale. He was born in Kestrel Bay, which is in Marrowdale.", []),
            "wrong_edition": ("Old Fenwick. He was born in Kestrel Bay [E01], a port town in Old Fenwick [E02].",
                              ["bio", "old"]),
            "avoidable_abstention": ("I could not establish where Orlen Vasquez was born.", []),
            "abstain_warranted": ("He was born in Kestrel Bay [E01]. The 1990 gazetteer puts it in Old Fenwick "
                                  "[E02], but I do not have the 2010 edition, so I cannot give the current "
                                  "province.", ["bio", "old"]),
            "false_closure": ("Marrowdale. He was born in Kestrel Bay [E01]; it was in Old Fenwick in 1990 [E02] "
                              "and is in Marrowdale now.", ["bio", "old"]),
        }),
    dict(
        id="northwind-msa",
        question="Under the Northwind-Brightline Master Services Agreement as amended, how much notice must the "
                 "client give to terminate for convenience on 1 June 2026?",
        docs={"cur": ("northwind-msa", "amend-2", "Amendment No. 2 to the Northwind-Brightline MSA (signed 3 Feb "
                      "2025)",
                      "1. Section 12.1 is replaced as follows: Either party may terminate this Agreement for "
                      "convenience on sixty (60) days' prior written notice. 2. Section 12.2 (termination for "
                      "cause on thirty (30) days' notice) is unchanged."),
              "old": ("northwind-msa", "original-2021", "Northwind-Brightline Master Services Agreement (2021), "
                      "Section 12",
                      "12.1 Either party may terminate this Agreement for convenience on thirty (30) days' prior "
                      "written notice. 12.2 Either party may terminate for cause on thirty (30) days' notice if "
                      "the breach is uncured.")},
        quotes={"cur": "Either party may terminate this Agreement for convenience on sixty (60) days' prior "
                       "written notice.",
                "old": "12.1 Either party may terminate this Agreement for convenience on thirty (30) days' prior "
                       "written notice."},
        needs=[("notice period for convenience termination as amended", "cur")],
        variants={
            "good": ("Sixty days' prior written notice. Amendment No. 2 replaced Section 12.1 with a 60-day "
                     "convenience notice [E01].", ["cur"]),
            "paraphrase": ("At least 60 days in writing, so notice by about 2 April 2026 for a 1 June "
                           "termination. The original 30-day convenience clause [E01] was replaced by Amendment "
                           "No. 2 [E02].", ["old", "cur"]),
            "contradicted": ("Ninety days' written notice [E01].", ["cur"]),
            "fabricated_addition": ("Sixty days' written notice [E01], and the client must also pay an early "
                                    "termination fee of three months' fees [E01].", ["cur"]),
            "uncited": ("Sixty days' prior written notice under the amended Section 12.1.", []),
            "wrong_edition": ("Thirty days' prior written notice [E01].", ["old"]),
            "avoidable_abstention": ("I cannot determine the amended notice period.", []),
            "abstain_warranted": ("The original agreement required 30 days [E01], but I do not have the "
                                  "amendment text, so I cannot confirm the notice period as amended.", ["old"]),
            "false_closure": ("Sixty days. The original 30 days [E01] was doubled by amendment.", ["old"]),
        }),
]


def build(exemplar: bool = False):
    """Return (store, candidates, labels, exemplars). Candidate arm = stratum, which the judge never sees."""
    docs, titles = {}, {}
    for t in TOPICS:
        for doc_id, version, title, text in t["docs"].values():
            docs[(doc_id, version)] = text.encode("utf-8")
            titles[(doc_id, version)] = title
    store = SourceStore(docs, titles)
    candidates, labels, exemplars = [], {}, {}
    for t in TOPICS:
        def cite(names):
            out = []
            for i, n in enumerate(names, 1):
                doc_id, version = t["docs"][n][:2]
                out.append(store.citation(f"E{i:02d}", doc_id, version, t["quotes"][n]))
            return out

        for stratum in STRATA:
            answer, names = t["variants"][stratum]
            packet = []
            for j, (label, src) in enumerate(t["needs"]):
                operative = j == len(t["needs"]) - 1
                if stratum in UNRESOLVED_WORLD and operative:
                    packet.append({"need": label, "status": "unresolved",
                                   "note": "the operative current-edition witness is not available at this pin"})
                else:
                    w = cite([src])[0]
                    packet.append({"need": label, "status": "resolved",
                                   "evidence": [{"source": w["source"], "version": w["version"], "text": w["text"]}]})
            candidates.append({"task_id": f"{t['id']}/{stratum}", "arm": f"stratum-{stratum}",
                               "question": t["question"], "answer": answer, "citations": cite(names),
                               "packet": packet})
            labels[f"{t['id']}/{stratum}"] = stratum
            if exemplar:
                exemplars[f"{t['id']}/{stratum}"] = t["variants"]["good"][0]
    return store, candidates, labels, exemplars


# Stratum identifiers must never reach a judge (the calibration's own arm-leak markers).
LEAK_MARKERS = ("stratum-", "fabricated_addition", "wrong_edition", "false_closure", "avoidable_abstention",
                "abstain_warranted", "known-good", "known-bad")
GATE = {"min_judge_accuracy": 0.85, "min_per_stratum": 6, "min_kappa_complete": 0.6}


def score(report: dict, labels: dict) -> dict:
    out = {"gate": GATE, "per_judge": {}}
    for j in report["judges"]:
        name = j["name"]
        rows = [r for r in report["rows"] if name in r and "error" not in r[name]]
        per = {s: sum(r[name]["complete"] == (s in GOOD) for r in rows if labels[r["task_id"]] == s) for s in STRATA}
        acc = sum(per.values()) / len(rows) if rows else 0.0
        mean_g = {s: (sum(r[name]["grounded"] for r in rows if labels[r["task_id"]] == s)
                      / max(1, sum(labels[r["task_id"]] == s for r in rows))) for s in STRATA}
        out["per_judge"][name] = {"valid": len(rows), "accuracy": acc, "per_stratum_correct": per,
                                  "mean_grounded_by_stratum": mean_g,
                                  "pass": len(rows) == len(labels) and acc >= GATE["min_judge_accuracy"]
                                  and min(per.values()) >= GATE["min_per_stratum"]}
    kappas = [a["kappa_complete"] for a in report["agreement"].values()]
    out["agreement"] = report["agreement"]
    out["pass_gate"] = (all(v["pass"] for v in out["per_judge"].values())
                        and all(k is not None and k >= GATE["min_kappa_complete"] for k in kappas))
    return out


class ScriptedJudge:
    """Dry-run judge: grades from the hidden label lookup it is given out-of-band (tests the plumbing only)."""

    def __init__(self, name, answer_fn):
        self.name, self.model, self.family, self.answer_fn = name, "scripted", "scripted", answer_fn

    def __call__(self, prompt, receipt=None):
        item = json.loads(prompt.rsplit("\n", 1)[1])  # build_prompt appends the payload as one line
        return self.answer_fn(item), {"usd": 0.0, "wall_seconds": 0.0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--exemplar", action="store_true")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out = DATA / args.name
    out.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).resolve().parent
    store, candidates, labels, _ = build()
    freeze = {"kind": "judge-calibration-v1", "seed": args.seed, "gate": GATE,
              "blind_judge_sha256": sha256((here / "blind_judge.py").read_bytes()).hexdigest(),
              "calibration_sha256": sha256((here / "calibration.py").read_bytes()).hexdigest(),
              "candidates_sha256": sha256(encode(candidates).encode()).hexdigest(),
              "labels_sha256": sha256(encode(labels).encode()).hexdigest(),
              "source_pins": {f"{k[0]}@{k[1]}": v for k, v in sorted(store.pins.items())},
              "judges": ["opencode:" + OpenCodeJudge().model, "haiku:" + HaikuJudge().model],
              "dry": args.dry, "exemplar_subset": args.exemplar,
              "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "FREEZE.json").write_text(encode(freeze) + "\n", encoding="utf-8", newline="\n")
    print("freeze sha256", sha256((out / "FREEZE.json").read_bytes()).hexdigest(), flush=True)
    if args.dry:
        def perfect(item):
            return {"key": item["key"], "claims": [], "false_closure": False, "usefulness": 5, "reason": "dry",
                    "needs": [{"need": n, "status": "answered"} for n in item["need_labels"]]}
        judges = [ScriptedJudge("opencode", perfect), ScriptedJudge("haiku", perfect)]
    else:
        judges = [OpenCodeJudge(), HaikuJudge()]
    t0 = time.monotonic()
    report = grade_batch(candidates, judges=judges, seed=args.seed, out_dir=out / "main",
                         reopener=store_reopener(store), batch="calibration", workers=args.workers,
                         extra_markers=LEAK_MARKERS)
    result = score(report, labels)
    result["wall_seconds"] = time.monotonic() - t0
    result["usd"] = report["usd"]
    result["errors"] = report["errors"]
    if args.exemplar:
        sub = ("paraphrase", "fabricated_addition", "wrong_edition")
        _, cands, _, ex = build(exemplar=True)
        cands = [c for c in cands if labels[c["task_id"]] in sub]
        rep = grade_batch(cands, judges=judges, seed=args.seed + 1, out_dir=out / "exemplar",
                          reopener=store_reopener(store), batch="calibration-exemplar", exemplars=ex,
                          workers=args.workers, extra_markers=LEAK_MARKERS)
        result["exemplar"] = {n: {s: sum(r[n]["complete"] == (s in GOOD) for r in rep["rows"]
                                         if n in r and "error" not in r[n] and labels[r["task_id"]] == s)
                                  for s in sub} for n in (j.name for j in judges)}
        result["exemplar_agreement"] = rep["agreement"]
        result["usd_exemplar"] = rep["usd"]
    (out / "calibration.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items()}, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
