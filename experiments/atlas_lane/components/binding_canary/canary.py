"""Binding canary: source-sealed synthetic corpus + bound/unbound/exact two-hop readouts.

Importable interface for E2E-0 (no training, CPU only):

    corpus = build_corpus(seed, n_per_cell)          # sealed synthetic corpus + needs
    enc = Encoder()                                   # pinned bge-small, contextual span states
    pub = publish(corpus, enc, root)                  # latent occurrence bank + R rows, sha256 pins
    cal = Calibration.fit(fit_corpus, fit_pub, enc)   # closed-form score maps (no SGD)
    out = two_hop(pub, probe, cal, mode="bound")     # ranked bound paths (witness ids kept)

Everything persistent in `pub` is numerical (span vectors, relation-span vectors,
scope vectors, opaque occurrence ids). Teacher labels exist only in the corpus
object (generator truth), which only the exact-key control and the scorer read.
Path composition reuses the peer helper e2e_helpers/bound_readout.py.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "e2e_helpers"))
from bound_readout import ClaimScore, bound_readout  # noqa: E402  (peer helper, 5c4c7f5)

PREDICATES = ("require", "supply", "inspect", "power")
NOUNS = ("valve", "relay", "pump", "gasket", "manifold", "coil", "filter", "sensor", "beacon",
         "bracket", "turbine", "capacitor", "hatch", "winch", "damper", "spindle", "nozzle", "flange")
ONSETS = ("k", "v", "t", "b", "m", "d", "s", "l", "r", "p", "g", "n", "z", "f", "h")
VOWELS = ("a", "e", "i", "o", "u")
CODA = ("r", "l", "n", "s", "v", "m", "rt", "nd", "sk", "lv")
SITES = ("Port", "Plant", "Rail", "Grid", "Mine", "Dock")
TEMPLATES = ("The {H} {M} {V} the {T}.",
             "Operators note that the {H} {M} {V} the {T} during normal service.",
             "For safety reasons, the {H} {M} {V} the {T}.")
FILLERS = ("Spare parts for the {E} are kept in this room.",
           "The {E} is painted grey and logged monthly.")
VARIANTS = ("trap", "twin", "empty")
ALIASES = ("norm", "spelling")


def sha(obj) -> str:
    data = obj if isinstance(obj, bytes) else json.dumps(obj, sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()


def norm_key(surface: str) -> str:
    s = surface.casefold().replace("-", " ")
    s = re.sub(r"^the\s+", "", s)
    return re.sub(r"\s+", " ", s).strip()


# --------------------------------------------------------------------------- corpus

@dataclass
class Corpus:
    seed: int
    docs: list = field(default_factory=list)        # {id, code, edition, header, sids}
    sents: list = field(default_factory=list)       # {id, doc, text, mentions[occ], row|None}
    occs: list = field(default_factory=list)        # {id, sid, ent, surface, start, end}
    needs: list = field(default_factory=list)
    ents: dict = field(default_factory=dict)        # canonical id -> canonical surface

    def seal(self) -> str:
        return sha({"docs": self.docs, "sents": self.sents, "occs": self.occs, "needs": self.needs})


class _Names:
    def __init__(self, rng):
        self.rng, self.used = rng, set()

    def word(self):
        while True:
            w = "".join(self.rng.choice(ONSETS) + self.rng.choice(VOWELS) for _ in range(2))
            w = (w + self.rng.choice(CODA) + self.rng.choice(VOWELS)).capitalize()
            if w not in self.used and len(w) >= 6:
                self.used.add(w)
                return w

    def spelling_variant(self, w):
        idx = [i for i, ch in enumerate(w) if ch.lower() in VOWELS and i > 0]
        for _ in range(50):
            i = self.rng.choice(idx)
            v = self.rng.choice([x for x in VOWELS if x != w[i]])
            cand = w[:i] + v + w[i + 1:]
            if cand not in self.used:
                self.used.add(cand)
                return cand
        raise RuntimeError("no spelling variant")


def _family(c: Corpus, rng, names: _Names, fid: int, variant: str, alias: str):
    code = f"{names.word()} {rng.choice(SITES)} Code"
    p1, p2 = rng.sample(PREDICATES, 2)
    pd1 = rng.choice([p for p in PREDICATES if p != p1])
    pd2 = rng.choice([p for p in PREDICATES if p != p2])
    roles = ("X Y Z Yp Ym Yma Ye Yd Zyp Zym Zyma Zye Zyd Zp Zm Zmn Zd Ze Zna Zsu Q F1 F2").split()
    words = {r: names.word() for r in roles}
    ent = {}
    for r in roles:
        ent[r] = (f"f{fid}:{r}", f"{words[r]} {rng.choice(NOUNS)}")
    ent["Yh"] = (f"f{fid}:Yh", ent["Y"][1] + " housing")          # near-alias distractor
    for eid, surf in ent.values():
        c.ents[eid] = surf
    yw, ynoun = ent["Y"][1].split(" ", 1)
    y_alias = (f"{yw.upper()}-{ynoun}" if alias == "norm" else f"{names.spelling_variant(yw)} {ynoun}")

    def surf(role, aliased=False):
        return y_alias if (role == "Y" and aliased) else ent[role][1]

    A = lambda h, mod, p, t, ha=False, ta=False: ("row", h, mod, p, t, ha, ta)
    Fm = lambda e, ea=False: ("fill", e, ea)
    docs = [  # (edition, items)
        (2, [A("X", "must", p1, "Y"), A("X", "must", pd1, "Yp"), A("X", "must not", p1, "Ym"), Fm("F1")]),
        (2, [A("Yd", "must", p1, "X"), A("X", "may", p1, "Yma"), A("Yp", "must", p2, "Zyp"),
             A("Ym", "must", p2, "Zym")]),
        (1, [A("X", "must", p1, "Ye"), A("Y", "must", p2, "Ze", ha=True), Fm("F2")]),
        (2, [A("Yma", "must", p2, "Zyma"), A("Ye", "must", p2, "Zye"), A("Yd", "must", p2, "Zyd")]),
        (2, ([Fm("Y", True), A("Q", "must", p2, "Zsu")] if variant != "twin"
             else [Fm("Q"), A("Y", "must", p2, "Z", ha=True)])),
        (2, [A("Y", "must", pd2, "Zp", ha=True), A("Y", "may", p2, "Zm", ha=True)]
            + ([A("Y", "must", p2, "Z", ha=True)] if variant == "trap" else [Fm("F2")])),
        (2, [A("Zd", "must", p2, "Y", ta=True), A("Yh", "must", p2, "Zna"),
             A("Y", "must not", p2, "Zmn", ha=True)]),
    ]
    gold_w = []
    for ed, items in docs:
        did = len(c.docs)
        doc = {"id": did, "code": code, "edition": ed, "header": f"{code}, edition {ed}.", "sids": []}
        c.docs.append(doc)
        rng.shuffle(items)
        for it in items:
            sid = len(c.sents)
            if it[0] == "row":
                _, h, mod, p, t, ha, ta = it
                tpl = rng.choice(TEMPLATES)
                hs, ts, ms = surf(h, ha), surf(t, ta), f"{mod} {p}"
                text = tpl.format(H=hs, M=mod, V=p, T=ts)
                hstart = text.index(hs)
                mstart = text.index(ms, hstart + len(hs))
                tstart = text.index(ts, mstart + len(ms))
                ho = _occ(c, sid, ent[h][0], hs, hstart)
                to = _occ(c, sid, ent[t][0], ts, tstart)
                row = {"head": ho, "tail": to, "pred": p, "mod": mod, "rel": [mstart, mstart + len(ms)]}
                mentions = [ho, to]
                if (h, mod, p, t) in (("X", "must", p1, "Y"), ("Y", "must", p2, "Z")):
                    gold_w.append(sid)
            else:
                _, e, ea = it
                es = surf(e, ea)
                text = rng.choice(FILLERS).format(E=es)
                mentions, row = [_occ(c, sid, ent[e][0], es, text.index(es))], None
            c.sents.append({"id": sid, "doc": did, "text": text, "mentions": mentions, "row": row})
            doc["sids"].append(sid)
    factor = {"Zyp": "hop1_predicate", "Zym": "hop1_modality_mustnot", "Zyma": "hop1_modality_may",
              "Zye": "hop1_edition", "Zyd": "hop1_direction", "Zp": "hop2_predicate",
              "Zm": "hop2_modality_may", "Zmn": "hop2_modality_mustnot", "Zd": "hop2_direction",
              "Ze": "hop2_edition", "Zna": "near_alias", "Zsu": "same_unit"}
    fmap = {ent[r][0]: f for r, f in factor.items()}
    fmap[ent["Y"][0]] = "direction_back_to_bridge"
    fmap[ent["X"][0]] = "direction_back_to_seed"
    X = ent["X"][1]
    c.needs.append({
        "id": f"n{fid}", "family": fid, "variant": variant, "alias": alias, "code": code,
        "p1": p1, "p2": p2, "seed_ent": ent["X"][0], "seed_surface": X, "bridge_ent": ent["Y"][0],
        "bridge_surface": ent["Y"][1],
        "gold": [] if variant == "empty" else [ent["Z"][0]],
        "gold_witnesses": sorted(gold_w), "factor_of": fmap,
        "question": f"Under edition 2 of the {code}, the {X} must {p1} some item. What must that item {p2}?",
        "hop1_query": f"Under edition 2 of the {code}, what must the {X} {p1}?",
        "probe1": f"Under edition 2 of the {code}, the {X} must {p1} something.",
        "probe2": f"That item must {p2} something.",
        "scope": f"Edition 2 of the {code}",  # paraphrase of the header, not a copy
    })


def _occ(c, sid, eid, surface, start):
    oid = len(c.occs)
    c.occs.append({"id": oid, "sid": sid, "ent": eid, "surface": surface,
                   "start": start, "end": start + len(surface)})
    return oid


def build_corpus(seed: int, n_per_cell: int, exclude=None) -> Corpus:
    """exclude: another Corpus whose name words must not appear (source-disjoint splits)."""
    rng = random.Random(seed)
    c, names = Corpus(seed), _Names(rng)
    if exclude is not None:
        names.used |= {w for surf in exclude.ents.values() for w in surf.replace("-", " ").split()}
    cells = [(v, a) for v in VARIANTS for a in ALIASES for _ in range(n_per_cell)]
    rng.shuffle(cells)
    for fid, (v, a) in enumerate(cells):
        _family(c, rng, names, fid, v, a)
    # Global doc order is the generator's; units are docs. Sentence ids are opaque.
    return c


# --------------------------------------------------------------------------- encoder

class Encoder:
    """Pinned bge-small-en-v1.5; CLS sentence vectors and contextual span means."""
    MODEL = "BAAI/bge-small-en-v1.5"
    QPREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, threads=4):
        import torch
        from transformers import AutoModel, AutoTokenizer
        torch.set_num_threads(threads)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(self.MODEL)
        self.model = AutoModel.from_pretrained(self.MODEL).eval()
        self.pin = sha(sorted((k, list(v.shape), float(v.float().sum())) for k, v in
                              list(self.model.state_dict().items())[:8]))

    def states(self, texts, bs=64):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), bs):
                b = self.tok(texts[i:i + bs], padding=True, truncation=True, max_length=128,
                             return_offsets_mapping=True, return_tensors="pt")
                off = b.pop("offset_mapping")
                h = self.model(**b).last_hidden_state
                for j in range(h.shape[0]):
                    m = b["attention_mask"][j].bool()
                    out.append((h[j][m].numpy(), off[j][m].numpy()))
        return out

    @staticmethod
    def _unit(v):
        return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)

    def sentence(self, texts, query=False):
        texts = [self.QPREFIX + t for t in texts] if query else list(texts)
        return self._unit(np.stack([h[0] for h, _ in self.states(texts)]))

    @staticmethod
    def span(state, start, end):
        h, off = state
        sel = [(s < end and e > start and e > s) for s, e in off]
        return Encoder._unit(h[np.array(sel)].mean(0))


# --------------------------------------------------------------------------- publication

ARRAYS = ("occ_vec", "occ_name", "occ_head", "occ_unit", "row_sid", "row_head", "row_tail", "row_rel", "row_scope", "sent_vec")


def publish(c: Corpus, enc: Encoder, root: Path) -> dict:
    """Write the latent publication: occurrence bank + R rows + flat sentence index."""
    st = enc.states([s["text"] for s in c.sents])
    occ_vec = np.stack([enc.span(st[o["sid"]], o["start"], o["end"]) for o in c.occs])
    occ_unit = np.array([c.sents[o["sid"]]["doc"] for o in c.occs])
    occ_name, occ_head = name_vectors(enc, [o["surface"] for o in c.occs], with_head=True)
    hdr = enc.sentence([d["header"] for d in c.docs])
    rows = [s for s in c.sents if s["row"]]
    arrs = {
        "occ_vec": occ_vec.astype(np.float32), "occ_name": occ_name.astype(np.float32),
        "occ_head": occ_head.astype(np.float32), "occ_unit": occ_unit,
        "row_sid": np.array([s["id"] for s in rows]),
        "row_head": np.array([s["row"]["head"] for s in rows]),
        "row_tail": np.array([s["row"]["tail"] for s in rows]),
        "row_rel": np.stack([enc.span(st[s["id"]], *s["row"]["rel"]) for s in rows]).astype(np.float32),
        "row_scope": hdr[[s["doc"] for s in rows]].astype(np.float32),
        "sent_vec": enc.sentence([c.docs[s["doc"]]["header"] + " " + s["text"] for s in c.sents]).astype(np.float32),
    }
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"pub_{c.seed}.npz"
    np.savez(path, **arrs)
    return load_publication(path, expect={"corpus": c.seal(), "encoder": enc.pin}, write_pin=True)


def load_publication(path: Path, expect: dict, write_pin=False) -> dict:
    raw = path.read_bytes()
    pin = {"corpus": expect["corpus"], "encoder": expect["encoder"], "pub_sha256": sha(raw)}
    pin_path = path.with_suffix(".pin.json")
    if write_pin:
        pin_path.write_text(json.dumps(pin, indent=1))
    stored = json.loads(pin_path.read_text())
    if stored != pin:
        raise ValueError(f"publication pin mismatch: {stored} vs {pin}")
    with np.load(path) as z:
        pub = {k: z[k] for k in ARRAYS}
    pub["pin"] = pin
    return pub


def without_rows(pub, keep=None, perm_tail=None, perm_rel=None):
    """R-off (keep=[]), sham endpoint (perm_tail) and sham relation (perm_rel) views."""
    p = dict(pub)
    if keep is not None:
        for k in ("row_sid", "row_head", "row_tail", "row_rel", "row_scope"):
            p[k] = pub[k][keep]
    if perm_tail is not None:
        p["row_tail"] = pub["row_tail"][perm_tail]
    if perm_rel is not None:
        p["row_rel"] = pub["row_rel"][perm_rel]
    p["pin"] = dict(pub["pin"], view=sha([None if keep is None else list(map(int, keep)),
                                          None if perm_tail is None else list(map(int, perm_tail)),
                                          None if perm_rel is None else list(map(int, perm_rel))]))
    return p


# --------------------------------------------------------------------------- calibration

def name_vectors(enc: Encoder, surfaces, with_head=False):
    """Context-free span vector: the encoder reads the span text alone; mean of word-piece states.

    with_head also returns the state of the final word piece (the compound's linguistic head,
    still contextualized by its modifiers), used as a cascaded identity channel.
    """
    st = enc.states(list(surfaces))
    mean = np.stack([Encoder._unit(h[1:-1].mean(0)) for h, _ in st])
    if not with_head:
        return mean
    return mean, np.stack([Encoder._unit(h[-2]) for h, _ in st])


def _map(cos, lo, hi):
    return np.clip((cos - lo) / max(hi - lo, 1e-3), 0.0, 1.0)


@dataclass
class Calibration:
    """Closed-form maps fitted on a disjoint FIT corpus (no SGD).

    Each channel: compat = clip((cos - lo) / (hi - lo), 0, 1) with lo = 99.9th percentile of
    negatives (precision-oriented: negatives outnumber positives ~400:1) and
    hi = max(5th percentile of positives, lo + 0.02).
    rel_lda: Fisher LDA over the 12 (predicate, modality) classes of FIT rows (fixed schema),
    applied to row and probe relation-span vectors before cosine.
    """
    maps: dict

    @staticmethod
    def _fit(pos, neg):
        pos, neg = np.asarray(pos), np.asarray(neg)
        lo = float(np.quantile(neg, .999))
        hi = max(float(np.quantile(pos, .05)), lo + .02)
        return {"lo": lo, "hi": hi, "separable_q05_q999": bool(np.quantile(pos, .05) > lo),
                "pos_n": int(pos.size), "neg_n": int(neg.size), "pos_q05": float(np.quantile(pos, .05)),
                "pos_med": float(np.median(pos)), "neg_q999": lo, "neg_med": float(np.median(neg)),
                "tpr_at_lo": float((pos > lo).mean())}

    @staticmethod
    def _lda(X, y, k=11, ridge=1e-2):
        import scipy.linalg as sl
        cls_ = sorted(set(y)); mu = X.mean(0)
        M = np.stack([X[y == c].mean(0) for c in cls_])
        Sw = sum(((X[y == c] - M[i]).T @ (X[y == c] - M[i])) for i, c in enumerate(cls_)) / len(X)
        _, vec = sl.eigh(np.cov(M.T), Sw + ridge * np.eye(X.shape[1]))
        return {"mu": mu.tolist(), "P": vec[:, -k:].tolist(), "classes": cls_}

    def project(self, X):
        m = self.maps["lda"]
        return Encoder._unit((np.asarray(X) - np.array(m["mu"])) @ np.array(m["P"]))

    @classmethod
    def fit(cls, c: Corpus, pub: dict, enc: Encoder):
        ent_of = np.array([o["ent"] for o in c.occs])
        heads, tails = pub["row_head"], pub["row_tail"]
        N = pub["occ_name"]
        # identity: row tails vs row heads (corpus-to-corpus), context-free span vectors
        S = N[tails] @ N[heads].T
        same = ent_of[tails][:, None] == ent_of[heads][None, :]
        maps = {"ident": cls._fit(S[same], S[~same])}
        # cascaded head-word channel, fitted only on pairs the name channel lets through
        H = pub["occ_head"]
        surv = _map(S, maps["ident"]["lo"], maps["ident"]["hi"]) > 0
        Sh = H[tails] @ H[heads].T
        neg = Sh[surv & ~same]
        maps["ident_head"] = (cls._fit(Sh[surv & same], neg) if neg.size else
                              {"lo": -1.0, "hi": -0.98, "note": "no surviving negatives"})
        maps["ident_head"]["surviving_neg_n"] = int(neg.size)
        q = probe_vectors(c.needs, enc)
        seed_s = q["seed"] @ N[heads].T
        seed_same = np.array([n["seed_ent"] for n in c.needs])[:, None] == ent_of[heads][None, :]
        maps["seed"] = cls._fit(seed_s[seed_same], seed_s[~seed_same])
        lab = np.array([f'{c.sents[s]["row"]["pred"]}|{c.sents[s]["row"]["mod"]}' for s in pub["row_sid"]])
        maps["lda"] = cls._lda(pub["row_rel"], lab)
        cal = cls(maps)
        for name, R, Q1, Q2 in (("rel", pub["row_rel"], q["rel1"], q["rel2"]),
                                ("rel_lda", cal.project(pub["row_rel"]), cal.project(q["rel1"]), cal.project(q["rel2"]))):
            pos, neg = [], []
            for k, n in enumerate(c.needs):
                for key, qv in ((f'{n["p1"]}|must', Q1[k]), (f'{n["p2"]}|must', Q2[k])):
                    sims = R @ qv; m = lab == key
                    pos.append(sims[m]); neg.append(sims[~m])
            maps[name] = cls._fit(np.concatenate(pos), np.concatenate(neg))
        hdr_key = np.array([f"{c.docs[c.sents[s]['doc']]['code']}|{c.docs[c.sents[s]['doc']]['edition']}"
                            for s in pub["row_sid"]])
        sc = q["scope"] @ pub["row_scope"].T
        sc_same = np.array([f"{n['code']}|2" for n in c.needs])[:, None] == hdr_key[None, :]
        maps["scope"] = cls._fit(sc[sc_same], sc[~sc_same])
        # hardest scope negative: same code, other edition
        same_code = np.array([n["code"] for n in c.needs])[:, None] == np.array([h.split("|")[0] for h in hdr_key])[None, :]
        maps["scope"]["same_code_other_ed_q99"] = float(np.quantile(sc[same_code & ~sc_same], .99))
        return cal

    def __call__(self, name, cos):
        m = self.maps[name]
        return _map(cos, m["lo"], m["hi"])


def probe_vectors(needs, enc: Encoder) -> dict:
    st1 = enc.states([n["probe1"] for n in needs])
    st2 = enc.states([n["probe2"] for n in needs])
    rel1, rel2 = [], []
    for n, a, b in zip(needs, st1, st2):
        t = n["probe1"]; s = t.index(n["seed_surface"])
        r = f"must {n['p1']}"; s = t.index(r, s); rel1.append(enc.span(a, s, s + len(r)))
        t = n["probe2"]; r = f"must {n['p2']}"; s = t.index(r); rel2.append(enc.span(b, s, s + len(r)))
    return {"seed": name_vectors(enc, [n["seed_surface"] for n in needs]), "rel1": np.stack(rel1),
            "rel2": np.stack(rel2), "scope": enc.sentence([n["scope"] for n in needs])}


# --------------------------------------------------------------------------- readouts

@dataclass(frozen=True)
class Path2:
    w1: int        # witness sentence ids (row addresses)
    w2: int
    target: int    # target occurrence id
    score: float


def two_hop(pub, probe, cal: Calibration, mode="bound", rel="rel_lda", ident="head",
            max_paths=50, max_visits=400000):
    """Two-hop composition over R rows. mode: bound | unbound (unit membership); rel: rel | rel_lda;
    ident: head (min of name and cascaded head-word compat) | mean (name channel only).

    probe: dict with seed, rel1, rel2, scope vectors for one need.
    Returns (paths sorted by score, visits, status). Witness addresses stay distinct.
    """
    V, heads, tails = pub["occ_name"], pub["row_head"], pub["row_tail"]
    sid = pub["row_sid"]
    if len(sid) == 0:
        return [], 0, "no_rows"
    proj = cal.project if rel == "rel_lda" else (lambda x: x)
    R = proj(pub["row_rel"])
    scope = cal("scope", pub["row_scope"] @ probe["scope"])
    s1 = cal(rel, R @ proj(probe["rel1"][None])[0]) * scope
    s2 = cal(rel, R @ proj(probe["rel2"][None])[0]) * scope
    seed_c = cal("seed", V[heads] @ probe["seed"])
    seeds = {int(h): float(v) for h, v in zip(heads, seed_c) if v > 0}
    claims1 = [ClaimScore(int(i), int(h), int(t), float(s)) for i, (h, t, s) in enumerate(zip(heads, tails, s1))]
    head_rows = {}
    for i, h in enumerate(heads):
        head_rows.setdefault(int(h), []).append(i)
    head_occ = np.array(sorted(head_rows))
    unit = pub["occ_unit"]
    Hh = pub["occ_head"]

    def kern(t, idx):
        k = cal("ident", V[idx] @ V[t])
        return np.minimum(k, cal("ident_head", Hh[idx] @ Hh[t])) if ident == "head" else k

    def ident_bound(t):
        k = kern(t, head_occ)
        return [(int(o), float(v)) for o, v in zip(head_occ, k) if v > 0 and o != t]

    def ident_unbound(t):  # P^T W (P P^T) W P: any head in a unit holding a K-matched mention
        k = kern(t, np.arange(len(V)))
        best = {}
        for o in np.nonzero(k > 0)[0]:
            u = int(unit[o]); best[u] = max(best.get(u, 0.0), float(k[o]))
        return [(int(o), best[int(unit[o])]) for o in head_occ if int(unit[o]) in best and o != t]

    r1 = bound_readout(seeds, claims1, ident_bound if mode == "bound" else ident_unbound, max_visits=max_visits, max_paths=100000)
    # hop 2: from each reached head occurrence, take its rows; keep best hop-1 path per occurrence
    best1 = {}
    for p in r1.paths:
        if p.score > best1.get(p.target, (0, None))[0]:
            best1[p.target] = (p.score, p.witness)
    claims2 = [ClaimScore(int(i), int(heads[i]), int(tails[i]), float(s2[i]))
               for o in best1 for i in head_rows[o]]
    r2 = bound_readout({o: v[0] for o, v in best1.items()}, claims2, lambda t: [(t, 1.0)],
                       max_visits=max_visits, max_paths=max_paths)
    paths = [Path2(int(sid[best1[p.head][1]]), int(sid[p.witness]), p.target, p.score) for p in r2.paths]
    status = r1.status if r1.status != "scanned" else r2.status
    return paths, r1.visits + r2.visits, status


def exact_two_hop(c: Corpus, need, rows_sids):
    """Same admitted rows, exact typed labels + normalized surface keys (symbolic reference)."""
    rows = [c.sents[s] for s in rows_sids]
    hdr = lambda s: c.docs[s["doc"]]
    ok = lambda s, p: (s["row"]["pred"] == p and s["row"]["mod"] == "must"
                       and hdr(s)["code"] == need["code"] and hdr(s)["edition"] == 2)
    key = lambda o: norm_key(c.occs[o]["surface"])
    out = []
    for a in rows:
        if ok(a, need["p1"]) and key(a["row"]["head"]) == norm_key(need["seed_surface"]):
            for b in rows:
                if ok(b, need["p2"]) and key(b["row"]["head"]) == key(a["row"]["tail"]):
                    out.append(Path2(a["id"], b["id"], b["row"]["tail"], 1.0))
    return out
