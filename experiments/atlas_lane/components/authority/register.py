"""Authority / standing-fact register: a query-blind ingest-time worker plus a harness tool.

Persistent state (latent arrays + exact pointers; no status strings are stored):
  * Lv[i]          line-lens vectors (every line of every document, encoded once at ingest)
  * line_index[i]  exact pointer (unit, start, end) for line i
  * S[i, k]        event scores = Lv[i] . W[k] for K closed-form event directions
  * edges          killer-line -> victim-doc bindings (channel, score, pointer)
  * id_keys        sparse exact channel: identifying digit-bearing header tokens per document
  * pins           sha256 publication pins per document (history kept)
Status / current authority / action are COMPUTED at call time (resolve()); exact text appears
only at readout through a pointer.

Zero SGD anywhere: directions are label-free prototype means (arm "proto") or closed-form
shrinkage LDA fitted on fit-split documents against a corpus teacher (arm "lda").
"""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date

import numpy as np

ENCODER = "BAAI/bge-small-en-v1.5"
EVENTS = ("withdrawal", "supersession", "edition", "amendment", "restoration")
HEADER_LINES = 12          # a document's own status lives in its envelope (first lines)
WINDOW_CHARS = 1500        # reference window after a supersession line (repeal annexes are lists)
KEY_MAX_DOCS = 2           # a key in more than this many identity sets is not identifying

# Label-free prototypes: generic authority statements written for this component (not corpus text).
PROTOTYPES = {
    "withdrawal": [
        "This circular has been withdrawn.",
        "Withdrawn with effect from the date mentioned above.",
        "This notification stands withdrawn and is no longer in force.",
        "The instructions in this document have been withdrawn.",
        "This document is withdrawn.",
    ],
    "supersession": [
        "In supersession of the earlier circular, the following instructions are issued.",
        "This direction supersedes the instructions contained in the circulars listed below.",
        "The circulars listed in the annex are hereby repealed.",
        "This document obsoletes the earlier specification.",
        "The previous guidelines shall cease to be in force.",
    ],
    "edition": [
        "Updated as on the date shown.",
        "This consolidated edition incorporates all amendments issued up to this date.",
        "Master Direction, updated as on",
        "Revised edition replacing the previous version.",
    ],
    "amendment": [
        "Amendment to the Master Direction.",
        "The following paragraph shall be amended as under.",
        "The existing clause is substituted with the following.",
        "Changes from the previous version of this document.",
    ],
    "restoration": [
        "The withdrawn circular is hereby restored.",
        "The earlier instructions are reinstated with immediate effect.",
        "The withdrawal of the circular is rescinded and it is restored to force.",
    ],
}
NEUTRAL = [
    "Banks are advised to ensure compliance with these instructions.",
    "The customer shall submit the documents listed below.",
    "The interest rate shall be calculated on a daily basis.",
    "A reference is invited to the circular on the subject.",
    "Please acknowledge receipt.",
]

MONTHS = "january february march april may june july august september october november december".split()
_MON = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*"
DATE_RE = re.compile(rf"\b({_MON})\.?\s+(\d{{1,2}}),?\s+(\d{{4}})\b|\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MON})\.?,?\s+(\d{{4}})\b"
                     rf"|\b({_MON})\s+(\d{{4}})\b", re.I)
KEY_RE = re.compile(r"[A-Za-z0-9]*\d[A-Za-z0-9./\-]*")


def parse_dates(text: str) -> list[date]:
    out = []
    for m in DATE_RE.finditer(text):
        g = m.groups()
        try:
            if g[0]:
                mon, day, yr = g[0], int(g[1]), int(g[2])
            elif g[3]:
                mon, day, yr = g[4], int(g[3]), int(g[5])
            else:
                mon, day, yr = g[6], 1, int(g[7])
            mi = [i for i, n in enumerate(MONTHS) if n.startswith(mon.lower()[:3])][0]
            out.append(date(yr, mi + 1, day))
        except (ValueError, IndexError):
            continue
    return out


def ident_keys(text: str) -> set[str]:
    """Generic digit-bearing identifier tokens (not corpus-specific). Bare years/short numbers dropped."""
    out = set()
    for tok in KEY_RE.findall(text):
        k = tok.strip("./-").upper()
        if sum(c.isdigit() for c in k) < 3 or len(k) < 4:
            continue
        if re.fullmatch(r"(19|20)\d\d", k):
            continue
        out.add(k)
    return out


def lines_of(text: str, max_len: int = 400):
    """Exact (start, end) char spans of non-empty lines; long lines split at max_len."""
    spans, pos = [], 0
    for line in text.split("\n"):
        s = pos
        pos += len(line) + 1
        if not line.strip():
            continue
        for a in range(0, len(line), max_len):
            spans.append((s + a, s + min(len(line), a + max_len)))
    return spans


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class Encoder:
    def __init__(self, device="cpu"):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(ENCODER, device=device)

    def __call__(self, texts, bs=256):
        return self.m.encode(list(texts), batch_size=bs, normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


# ------------------------------------------------------------------ directions (zero SGD)
def proto_directions(enc) -> np.ndarray:
    neu = enc(NEUTRAL).mean(0)
    D = []
    for k in EVENTS:
        d = enc(PROTOTYPES[k]).mean(0) - neu
        D.append(d / np.linalg.norm(d))
    return np.stack(D)


def lda_direction(X: np.ndarray, y: np.ndarray, shrink: float = 0.1) -> np.ndarray:
    """Closed-form shrinkage LDA: w = (S_w + a I)^-1 (mu1 - mu0). No SGD."""
    pos, neg = X[y].astype(np.float64), X[~y].astype(np.float64)
    mu1, mu0 = pos.mean(0), neg.mean(0)
    C = (np.cov(pos, rowvar=False) * len(pos) + np.cov(neg, rowvar=False) * len(neg)) / (len(pos) + len(neg))
    a = shrink * np.trace(C) / C.shape[0]
    w = np.linalg.solve(C + a * np.eye(C.shape[0]), mu1 - mu0)
    return (w / np.linalg.norm(w)).astype(np.float32)


def event_scores(Lv: np.ndarray, W: np.ndarray, batch=500_000) -> np.ndarray:
    S = np.zeros((len(Lv), len(W)), np.float32)
    for a in range(0, len(Lv), batch):
        S[a:a + batch] = np.asarray(Lv[a:a + batch], np.float32) @ W.T
    return S


# ------------------------------------------------------------------ the register
@dataclass
class Doc:
    doc_id: str
    title: str
    date: date | None
    units: list[int]
    pins: list[str]
    available: bool = True

    @property
    def pin(self):
        return self.pins[-1]


@dataclass
class Register:
    unit_text: list[str]
    unit_doc: list[str]
    docs: dict[str, Doc]
    line_index: np.ndarray            # N x 3 (unit, start, end)
    Lv: np.ndarray                    # N x dim line vectors
    W: np.ndarray                     # K x dim event directions
    thr: np.ndarray                   # K thresholds (event flags shown to the harness)
    S: np.ndarray = None              # N x K event scores
    bind_thr: float = None            # recall-oriented supersession screen for binding (key match gives precision)
    title_thr: float = None           # edition-likeness gate on a title line for CANDIDATE families
    cand_tau: float = 0.98            # title-vector similarity for candidate families
    cand_families: dict = field(default_factory=dict)
    doc_lines: dict = field(default_factory=dict)   # doc -> line ids in reading order
    edges: list = field(default_factory=list)
    id_keys: dict = field(default_factory=dict)
    families: dict = field(default_factory=dict)

    # ---------------- ingest (query blind)
    def ingest(self, bind_channels=("key",), dense_tau=None, family_tau=0.95):
        self.S = event_scores(self.Lv, self.W)
        dl = defaultdict(list)
        for i, u in enumerate(self.line_index[:, 0]):
            dl[self.unit_doc[u]].append(i)
        self.doc_lines = dict(dl)
        self._identity_keys()
        self.edges = []
        self._bind(bind_channels, dense_tau)
        self._families(family_tau)
        return self

    def text(self, i):
        u, s, e = self.line_index[i]
        return self.unit_text[u][s:e]

    def flagged(self, d, k, header_only=False):
        ls = self.doc_lines.get(d, [])
        if header_only:
            ls = ls[:HEADER_LINES]
        return [i for i in ls if self.S[i, k] >= self.thr[k]]

    def _identity_keys(self):
        kS, kA = EVENTS.index("supersession"), EVENTS.index("amendment")
        cand = {}
        for d, ls in self.doc_lines.items():
            ks = set()
            for i in ls[:HEADER_LINES]:
                # a header key on a line that announces supersession/amendment is a REFERENCE, not identity
                if self.S[i, kS] >= self.thr[kS] or self.S[i, kA] >= self.thr[kA]:
                    continue
                ks |= ident_keys(self.text(i))
            cand[d] = ks
        df = defaultdict(int)
        for ks in cand.values():
            for k in ks:
                df[k] += 1
        self.raw_keys = cand
        self.id_keys = {d: {k for k in ks if df[k] <= KEY_MAX_DOCS} for d, ks in cand.items()}
        self.key_index = defaultdict(set)
        for d, ks in self.id_keys.items():
            for k in ks:
                self.key_index[k].add(d)

    def _window(self, d, i):
        ls = self.doc_lines[d]
        j = ls.index(i)
        out, n = [], 0
        for x in ls[j:]:
            t = self.text(x)
            out.append(x)
            n += len(t)
            if n >= WINDOW_CHARS:
                break
        return out

    def _bind(self, channels, dense_tau):
        kS = EVENTS.index("supersession")
        tb = self.thr[kS] if self.bind_thr is None else self.bind_thr
        title_ids = sorted(self.doc_lines)
        T = np.stack([np.asarray(self.Lv[self.doc_lines[d][0]], np.float32) for d in title_ids]) \
            if "dense" in channels else None
        for d, ls in self.doc_lines.items():
            kd = self.docs[d].date
            for i in ls:
                if self.S[i, kS] < tb:
                    continue
                win = self._window(d, i)
                if "key" in channels:
                    keys = set().union(*(ident_keys(self.text(x)) for x in win)) - self.id_keys.get(d, set())
                    for key in keys:
                        for v in self.key_index.get(key, ()):
                            vd = self.docs[v].date
                            if v == d or (kd and vd and vd > kd):
                                continue
                            self.edges.append(dict(killer=d, line=int(i), victim=v, channel="key",
                                                   score=1.0, key=key, line_score=float(self.S[i, kS])))
                if "dense" in channels:
                    q = np.asarray(self.Lv[win], np.float32)
                    sims = (q @ T.T).max(0)
                    for j in np.nonzero(sims >= dense_tau)[0]:
                        v = title_ids[j]
                        vd = self.docs[v].date
                        if v == d or (kd and vd and vd > kd):
                            continue
                        self.edges.append(dict(killer=d, line=int(i), victim=v, channel="dense",
                                               score=float(sims[j]), line_score=float(self.S[i, kS])))
        self._index_edges()

    def _index_edges(self):
        kS = EVENTS.index("supersession")
        self.in_edges, self.out_edges, self.cand_in = defaultdict(list), defaultdict(list), defaultdict(list)
        for e in self.edges:
            e["tier"] = "confirmed" if e["line_score"] >= self.thr[kS] else "candidate"
            if e["tier"] == "confirmed":
                self.in_edges[e["victim"]].append(e)
                self.out_edges[e["killer"]].append(e)
            else:
                self.cand_in[e["victim"]].append(e)

    def _families(self, tau):
        """Edition families: documents with an edition event in their envelope, linked by title-line vectors."""
        kE = EVENTS.index("edition")
        cand = sorted(d for d in self.doc_lines if self.flagged(d, kE, header_only=True))
        # confirmed editions: near-identical title vector AND a shared raw header identity key (the original
        # reference number survives re-editions; parallel directions for other entity types do not share it)
        self.families = self._cluster(cand, tau, need_key=True)
        if self.title_thr is not None:
            cc = sorted(d for d, ls in self.doc_lines.items() if self.S[ls[0], kE] >= self.title_thr)
            self.cand_families = self._cluster(cc, self.cand_tau)

    def _cluster(self, cand, tau, need_key=False):
        out = {}
        if len(cand) < 2:
            return out
        X = np.stack([np.asarray(self.Lv[self.doc_lines[d][0]], np.float32) for d in cand])
        Sim = X @ X.T if len(cand) <= 6000 else None
        if Sim is None:  # blockwise for large candidate sets
            pairs = []
            for a in range(0, len(cand), 2000):
                blk = X[a:a + 2000] @ X.T
                ii, jj = np.nonzero(blk >= tau)
                pairs += [(a + i, j) for i, j in zip(ii, jj) if a + i < j]
        parent = list(range(len(cand)))

        def f(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        it = zip(*np.nonzero(np.triu(Sim >= tau, 1))) if Sim is not None else pairs
        rk = getattr(self, "raw_keys", {})
        for i, j in it:
            if need_key and not (rk.get(cand[i], set()) & rk.get(cand[j], set())):
                continue
            parent[f(i)] = f(j)
        groups = defaultdict(list)
        for i, d in enumerate(cand):
            groups[f(i)].append(d)
        for g in groups.values():
            if len(g) > 1:
                for d in g:
                    out[d] = min(g)
        return out

    def edition_date(self, d):
        kE = EVENTS.index("edition")
        ds = [x for i in self.flagged(d, kE) for x in parse_dates(self.text(i))]
        return max(ds) if ds else self.docs[d].date

    def latest_in_family(self, d):
        fam = self.families.get(d)
        if fam is None:
            return None
        members = [x for x, f in self.families.items() if f == fam]
        return max(members, key=lambda x: (self.edition_date(x) or date.min, x))

    def _cand_latest(self, d):
        fam = self.cand_families.get(d)
        if fam is None:
            return None
        members = [x for x, f in self.cand_families.items() if f == fam]
        return max(members, key=lambda x: (self.docs[x].date or date.min, x))

    # ---------------- lifecycle (pins)
    def withdraw_source(self, doc_id):
        """Source bytes become unavailable. Authority selection is unchanged (no reinstatement)."""
        self.docs[doc_id].available = False

    def republish(self, doc_id, payload: bytes, expected_pin: str | None = None):
        """Restoration = a newly verified publication: the payload is hashed and appended as a new pin."""
        new = sha(payload)
        if expected_pin is not None and new != expected_pin:
            raise ValueError("payload does not match the expected publication pin")
        self.docs[doc_id].pins.append(new)
        self.docs[doc_id].available = True
        return new

    # ---------------- resolution (computed, nothing stored)
    def _own_status(self, d):
        kW, kR = EVENTS.index("withdrawal"), EVENTS.index("restoration")
        if self.flagged(d, kW, header_only=True) and not self.flagged(d, kR, header_only=True):
            return "withdrawn"
        if self.in_edges.get(d):
            return "superseded"
        latest = self.latest_in_family(d)
        if latest is not None and latest != d:
            return "older_edition"
        return "current"

    def _ptr(self, i, **extra):
        u, s, e = (int(x) for x in self.line_index[i])
        t = self.unit_text[u][s:e]
        return dict(doc=self.unit_doc[u], unit=u, span=[s, e], text=t,
                    dates=[x.isoformat() for x in parse_dates(t)], **extra)

    def resolve(self, d, as_of: date | None = None, edition_pin: str | None = None):
        kW, kE, kA = EVENTS.index("withdrawal"), EVENTS.index("edition"), EVENTS.index("amendment")
        doc = self.docs[d]
        status = self._own_status(d)
        ev = [self._ptr(i, type="withdrawal", score=round(float(self.S[i, kW]), 4))
              for i in self.flagged(d, kW, header_only=True)[:2]]
        ev += [self._ptr(e["line"], type="superseded_by", channel=e["channel"], score=round(e["score"], 4))
               for e in self.in_edges.get(d, [])[:6]]
        latest = self.latest_in_family(d)
        if latest is not None:
            for i in self.flagged(latest, kE)[:1]:
                ev.append(self._ptr(i, type="latest_edition", edition_date=str(self.edition_date(latest))))
        ev += [self._ptr(i, type="amendment", score=round(float(self.S[i, kA]), 4))
               for i in self.flagged(d, kA, header_only=True)[:1]]
        # candidate (unconfirmed) signals: pointers for the harness to verify; they never change status
        ev += [self._ptr(e["line"], type="possible_superseded_by", channel=e["channel"],
                         line_score=round(e["line_score"], 4)) for e in self.cand_in.get(d, [])[:4]]
        cl = self._cand_latest(d)
        if cl is not None and cl != d and cl != latest:
            ev.append(self._ptr(self.doc_lines[cl][0], type="possible_newer_edition",
                                candidate_date=str(self.docs[cl].date)))
        # current authorities: walk successors; NEVER fall back to a superseded or withdrawn predecessor
        currents, chain, seen = [], [], {d}
        if status == "current":
            currents = [d]
        else:
            frontier = sorted({e["killer"] for e in self.in_edges.get(d, [])})
            if status == "older_edition":
                frontier.append(latest)
            while frontier:
                c = frontier.pop(0)
                if c in seen:
                    continue
                seen.add(c)
                chain.append(c)
                st = self._own_status(c)
                if st == "current":
                    currents.append(c)
                elif st == "superseded":
                    frontier += sorted({e["killer"] for e in self.in_edges.get(c, [])})
                elif st == "older_edition":
                    frontier.append(self.latest_in_family(c))
                # withdrawn successor: dead end, nothing reinstated
        avail = [c for c in currents if self.docs[c].available]
        if not currents:
            action, why = "abstain_current_missing", "no current authority found; do not present as current"
        elif not avail:
            action, why = "abstain_current_missing", "current authority source unavailable: " + ", ".join(currents)
        elif currents == [d]:
            action, why = "may_quote_as_current", "no withdrawal, supersession or newer edition detected"
        else:
            action, why = "quote_as_historical_only", "current authority: " + ", ".join(avail)
        return dict(doc=d, title=doc.title, status=status, action=action, reason=why,
                    current_authorities=currents, current_available=avail, successor_chain=chain,
                    supersedes=sorted({e["victim"] for e in self.out_edges.get(d, [])}),
                    family=self.families.get(d), latest_edition=latest,
                    historical_request_ok=bool(doc.available and (as_of is not None or edition_pin == doc.pin)),
                    pin=doc.pin, available=doc.available, events=ev,
                    caveat="absence of a detected event is not a certificate of currency")

    # ---------------- persistence (state only; unit text and line vectors stay in their own pinned stores)
    def save(self, directory):
        import json
        from pathlib import Path
        p = Path(directory)
        p.mkdir(parents=True, exist_ok=True)
        np.savez(p / "state.npz", S=self.S, W=self.W, thr=self.thr)
        meta = dict(edges=self.edges, families=self.families, cand_families=self.cand_families, id_keys={d: sorted(k) for d, k in self.id_keys.items()},
                    docs={d: dict(title=v.title, date=v.date.isoformat() if v.date else None, units=v.units,
                                  pins=v.pins, available=v.available) for d, v in self.docs.items()})
        (p / "state.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, directory, unit_text, unit_doc, line_index, Lv):
        import json
        from pathlib import Path
        p = Path(directory)
        z = np.load(p / "state.npz")
        m = json.loads((p / "state.json").read_text(encoding="utf-8"))
        docs = {d: Doc(d, v["title"], date.fromisoformat(v["date"]) if v["date"] else None, v["units"],
                       v["pins"], v["available"]) for d, v in m["docs"].items()}
        R = cls(unit_text, unit_doc, docs, line_index, Lv, z["W"], z["thr"], S=z["S"])
        dl = defaultdict(list)
        for i, u in enumerate(line_index[:, 0]):
            dl[unit_doc[u]].append(i)
        R.doc_lines = dict(dl)
        R.edges, R.families = m["edges"], m["families"]
        R.id_keys = {d: set(k) for d, k in m["id_keys"].items()}
        R.cand_families = m.get("cand_families", {})
        R._index_edges()
        return R

    # ---------------- harness tool
    def authority_context(self, units=None, documents=None, as_of=None, edition_pin=None):
        """units (unit ids) or documents (doc ids) -> per-document authority status + exact evidence pointers."""
        ds = list(documents or [])
        for u in units or []:
            d = self.unit_doc[int(u)]
            if d not in ds:
                ds.append(d)
        return [self.resolve(d, as_of=as_of, edition_pin=edition_pin) for d in ds if d in self.docs]
