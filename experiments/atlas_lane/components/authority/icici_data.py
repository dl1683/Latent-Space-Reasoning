"""ICICI corpus adapter for the authority register: shared-cache units/vectors, metadata, teacher labels.

Inputs that enter the register: unit text, unit vectors, title vectors, manifest title + doc_date
(document metadata). Manifest `status`, `supersession.jsonl` and the teacher regexes are used ONLY
for fitting the LDA arm on fit-split documents and for scoring.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

ICICI = Path("C:/corpus-data/icici-demo")
OPS = Path("C:/Users/devan/lsr_atlas_data/ops/icici")
ENC = Path("C:/Users/devan/lsr_atlas_data/enc/icici/bge-small")
OUT = Path("C:/Users/devan/lsr_atlas_data/authority")
TEACHER_SRC = Path("C:/Users/devan/Projects/icici-demo-corpus")
UNITS_SHA = "3e0fa31c3262f83ce21a8a8107d5cc45ab921fbbaf5619fd7001fdcc625feb9e"

# eval targets forced into the test split (Q23, Q24, Q26 and their families)
FORCE_TEST_TITLE = re.compile(r"know your customer|\bkyc\b|\brtgs\b|certificate of authori[sz]ation", re.I)


def split_of(doc_id: str, title: str) -> str:
    if FORCE_TEST_TITLE.search(title or ""):
        return "test"
    return "fit" if int(hashlib.sha256(("authority-split:" + doc_id).encode()).hexdigest()[:8], 16) % 2 == 0 else "test"


def load_units():
    text, doc, part = [], [], []
    h = hashlib.sha256()
    with (OPS / "units.jsonl").open(encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            text.append(r["text"]); doc.append(r["doc"]); part.append(r["part"])
            h.update((r["doc"] + "\x00" + r["text"] + "\x01").encode())
    if h.hexdigest() != UNITS_SHA:
        raise ValueError("units do not match the shared encoding cache")
    V = np.load(ENC / "units.npy", mmap_mode="r")
    H = np.load(ENC / "head.npy", mmap_mode="r")
    assert V.shape[0] == len(text) == H.shape[0]
    return text, doc, part, V, H


def manifest():
    return {r["doc_id"]: r for r in (json.loads(l) for l in (ICICI / "manifest.jsonl").open(encoding="utf-8-sig"))}


def supersession_overlay():
    return [json.loads(l) for l in (ICICI / "supersession.jsonl").open(encoding="utf-8-sig") if l.strip()]


def teacher():
    sys.path.insert(0, str(TEACHER_SRC))
    from corpus_build.rbi import WITHDRAWN_RE, SUPERSEDE_RE
    from corpus_build.supersession import KILL_STRONG, KILL_SECTION
    upd = re.compile(r"updated\s+as\s+on", re.I)
    amd = re.compile(r"\bamendment to\b|\bshall be amended\b|\bis (?:hereby )?amended\b|\bstands amended\b"
                     r"|\bshall be substituted\b|\bchanges from rfc\b", re.I)
    rst = re.compile(r"\b(?:restored|reinstated)\b", re.I)

    def labels(t: str):
        lines = t.split("\n")
        return dict(
            withdrawal=any(WITHDRAWN_RE.match(l) for l in lines) or bool(SUPERSEDE_RE.search(t[:600])),
            supersession=any(p.search(t) for p in KILL_STRONG) or bool(KILL_SECTION.search(t)),
            edition=bool(upd.search(t)),
            amendment=bool(amd.search(t)),
            restoration=bool(rst.search(t)),
        )
    return labels
