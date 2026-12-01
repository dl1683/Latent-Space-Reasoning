"""Shared live search helpers and the canonical iteration-2 CLI.

Iteration-1 reproduction uses the source revision pinned for its historical receipts.
"""
from __future__ import annotations

from pathlib import Path
import re

from harness import HANDLE, PLAN, PLAN_SCHEMA
from judge import encode
from stage0 import World

HERE = Path(__file__).resolve().parent
CITATION_GROUP = re.compile(r"\[(E\d{2})(?:\s*[-–—]\s*(E\d{2})|((?:\s*[,;]\s*E\d{2})+))\]")


def normalize_answer(raw, state):
    if type(raw) is not str or not raw.strip():
        raise ValueError("Writer returned an empty or invalid answer")

    def expand(match):
        first, last, rest = match.groups()
        if last:
            begin, end = int(first[1:]), int(last[1:])
            if begin > end:
                return match[0]
            handles = [f"E{i:02d}" for i in range(begin, end + 1)]
        else:
            handles = [first, *re.findall(r"E\d{2}", rest)]
        if any(handle not in state.opened for handle in handles):
            return match[0]
        return "".join(f"[{handle}]" for handle in handles)

    answer = CITATION_GROUP.sub(expand, raw.strip())
    invalid = [tag for tag in re.findall(r"\[E\d[^\]\n]*\]", answer)
               if (match := HANDLE.fullmatch(tag)) is None or match[1] not in state.opened]
    verifiable = "".join(match[0] for match in HANDLE.finditer(answer) if match[1] in state.opened)
    return answer, state.reopen(verifiable), invalid


def document_type(panel, doc_id):
    if panel == "dolphin_alex":
        return "diary entry"
    if panel == "musique_eval80":
        return "reference passage"
    for prefix, kind in (("rbi-md-", "RBI direction"), ("rbi-notif-", "RBI notification"),
                         ("int-sop-", "bank SOP"), ("int-add-", "bank addendum"),
                         ("int-pol-", "bank policy"), ("int-bc-", "branch circular"),
                         ("fiu-", "FIU document")):
        if doc_id.startswith(prefix):
            return kind
    return "document"


class StageWorld(World):
    def __init__(self, name, panel, bank):
        import sys
        sys.path.insert(0, str(HERE.parent / "probes/envelope"))
        from p10 import provenance, verified_documents

        expanded = [None] * len(panel["units"])
        self.metadata = {}
        for doc_id, source, body, units in verified_documents(name, panel):
            for row, fields in provenance(name, doc_id, source, body, units):
                unit = panel["units"][row]
                expanded[row] = " ".join(v for v in fields.values() if v) + "\n" + unit["text"]
                self.metadata.setdefault(doc_id, {
                    "id": doc_id, "title": fields["title"], "date": fields["date"],
                    "status": fields["status"], "type": document_type(name, doc_id),
                })
        if any(text is None for text in expanded):
            raise ValueError("Incomplete lexical index roster")
        super().__init__(name, panel, bank, flat=True, expanded=expanded)

    def location(self, row):
        unit = self.units[row]
        doc_id = unit["document_id"]
        return dict(self.metadata[doc_id],
                    pointer=f"{doc_id[:24]}@{unit['start_byte']}–{unit['end_byte']}")



def queries(stage, question, prior, context, invoke):
    prompt = PLAN.format(count=3) + "\n" + encode({"question": question, "previous_queries": prior, **context})
    result = invoke(stage, prompt, PLAN_SCHEMA)["queries"]
    if (type(result) is not list or len(result) != 3
            or any(type(q) is not str or not 1 <= len(q.strip()) <= 240 for q in result)
            or len({q.strip().casefold() for q in result}) != 3):
        raise ValueError("Invalid query roster")
    return [q.strip() for q in result]


if __name__ == "__main__":
    from iteration2 import main

    main()
