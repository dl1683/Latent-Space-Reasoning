"""CPU unit tests on a synthetic 5-document corpus (no ICICI/RFC data): python test_register.py"""
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from register import EVENTS, Doc, Encoder, Register, lines_of, proto_directions, sha  # noqa: E402

DOCS = {
    "A": ("Widget Policy 2019\nRef WP/2019/0441\nJanuary 5, 2019\nWidgets must be blue.", date(2019, 1, 5)),
    "B": ("Widget Policy 2023\nRef WP/2023/0917\nMarch 3, 2023\nIn supersession of circular WP/2019/0441, "
          "the following instructions are issued.\nWidgets may be red.", date(2023, 3, 3)),
    "C": ("Gadget Rules\nRef GR/2020/0333\nMay 1, 2020\nWithdrawn with effect from June 1, 2021\nGadgets need a licence.",
          date(2020, 5, 1)),
    "D": ("Master Direction on Sprockets (Updated as on April 2, 2024)\nRef MD/2016/0088\nUpdated as on April 2, 2024\n"
          "Sprockets text.", date(2024, 4, 2)),
    "E": ("Master Direction on Sprockets (Updated as on May 9, 2021)\nRef MD/2016/0088\nUpdated as on May 9, 2021\n"
          "Sprockets text.", date(2021, 5, 9)),
}


def build():
    enc = Encoder()
    W = proto_directions(enc)
    unit_text, unit_doc, docs = [], [], {}
    for d, (t, dt) in DOCS.items():
        docs[d] = Doc(d, t.split("\n")[0], dt, [len(unit_text)], [sha(t.encode())])
        unit_text.append(t)
        unit_doc.append(d)
    idx = np.array([(u, s, e) for u, t in enumerate(unit_text) for s, e in lines_of(t)], np.int32)
    Lv = enc([unit_text[u][s:e] for u, s, e in idx])
    S = Lv @ W.T
    # calibrate one threshold per event from the synthetic markers (test fixture only)
    thr = np.array([0.5 * (S[:, k].max() + np.median(S[:, k])) for k in range(len(EVENTS))], np.float32)
    thr[EVENTS.index("restoration")] = 9.0
    thr[EVENTS.index("amendment")] = 9.0
    return Register(unit_text, unit_doc, docs, idx, Lv, W, thr).ingest(family_tau=0.80)


def main():
    R = build()
    a, c = R.authority_context(documents=["A", "C"])
    assert a["status"] == "superseded" and a["current_authorities"] == ["B"], a
    assert a["action"] == "quote_as_historical_only"
    assert c["status"] == "withdrawn" and c["action"] == "abstain_current_missing", c
    assert any("Withdrawn with effect" in e["text"] for e in c["events"])
    e = R.authority_context(documents=["E"])[0]
    assert e["status"] == "older_edition" and e["latest_edition"] == "D", e
    # withdraw B's source: A must NOT be reinstated
    R.withdraw_source("B")
    a = R.authority_context(documents=["A"])[0]
    assert a["action"] == "abstain_current_missing" and a["current_authorities"] == ["B"], a
    assert R.authority_context(documents=["A"], as_of=date(2020, 1, 1))[0]["historical_request_ok"]
    try:
        R.republish("B", b"tampered", expected_pin=R.docs["B"].pin)
        raise AssertionError("tampered republication accepted")
    except ValueError:
        pass
    R.republish("B", DOCS["B"][0].encode(), expected_pin=R.docs["B"].pin)
    assert R.authority_context(documents=["A"])[0]["action"] == "quote_as_historical_only"
    b = R.authority_context(units=[1])[0]
    assert b["doc"] == "B" and b["status"] == "current" and b["supersedes"] == ["A"], b
    print("ok: 9 checks")


if __name__ == "__main__":
    main()
