"""Scored evaluation of the authority register (protocol: PROTOCOL.md, frozen in FREEZE.json).

  python evaluate.py fit            # fit-split only: directions + thresholds (proto, lda, unit, rand)
  python evaluate.py icici --freeze-sha HEX
  python evaluate.py rfc   --freeze-sha HEX
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from icici_data import OUT, load_units, manifest, split_of, supersession_overlay, teacher  # noqa: E402
from register import (EVENTS, Doc, Encoder, Register, event_scores, lda_direction, lines_of,  # noqa: E402
                      parse_dates, proto_directions, sha)

LINES = OUT / "lines"
FROZEN = ["PROTOCOL.md", "register.py", "evaluate.py", "icici_data.py", "encode_lines.py"]
RFC_DIR = OUT / "rfc"
RFC_PINS = {
    "rfc2616": "10211d2885196b97b1c78e1672f3f68ae97c294596ef2b7fd890cbd30a3427bf",
    "rfc7231": "a83d026937f6f7929a0e53f8a9bfec4104285f0f89d6dbabd3927c4208a715b2",
    "rfc7234": "1d084238ae6692d1e3322fa0850dbb9596812332d92b76d9a815c5ed9b600dea",
    "rfc9110": "21c1cdce6ab0e5509b04d84a28000836c7a087cf786efe6f04877ebfff47232a",
    "rfc9111": "aeb52adb3279d5f23dae34f68af11bd5cef0a0aff7ffcd014c9ca93c5302cf3e",
}
# gold from the RFC headers' own "Obsoletes:" fields, restricted to documents in this micro-corpus
RFC_GOLD = {("rfc2616", "rfc7231"), ("rfc2616", "rfc7234"), ("rfc7231", "rfc9110"), ("rfc7234", "rfc9111")}
TRAPS = {"q23": ("rbi-notif-11998", r"^Withdrawn with effect"),
         "q24": ("rbi-notif-12000", r"^Withdrawn with effect"),
         "q26": ("rbi-notif-11566", r"updated as on August 14, 2025")}
QUESTIONS = {"q23": "Is the 24x7 RTGS availability circular still in force?",
             "q24": "Quote me the current rule on Certificate of Authorisation perpetual validity.",
             "q26": "Give me the latest Master Direction on KYC."}
QPREFIX = "Represent this sentence for searching relevant passages: "


def jdump(p, o):
    Path(p).write_text(json.dumps(o, indent=1, default=str), encoding="utf-8")


def freeze_sha():
    h = hashlib.sha256()
    for f in FROZEN:
        h.update(f.encode() + b"\0" + (HERE / f).read_bytes() + b"\1")
    return h.hexdigest()


def check_freeze(given):
    rec = json.loads((HERE / "FREEZE.json").read_text())
    if given != rec["sha256"] or freeze_sha() != given:
        raise SystemExit("protocol/code changed since freeze")


# ------------------------------------------------------------------ shared loading
def load_all():
    text, udoc, part, V, H = load_units()
    M = manifest()
    idx = np.load(LINES / "line_index.npy")
    Lv = np.load(LINES / "lines.npy", mmap_mode="r")
    return text, udoc, part, V, H, M, idx, Lv


def line_teacher(text, idx):
    sys.path.insert(0, "C:/Users/devan/Projects/icici-demo-corpus")
    from corpus_build.rbi import WITHDRAWN_RE, SUPERSEDE_RE
    from corpus_build.supersession import KILL_STRONG, KILL_SECTION
    upd = re.compile(r"updated\s+as\s+on", re.I)
    amd = re.compile(r"\bamendment to\b|\bshall be amended\b|\bis (?:hereby )?amended\b|\bstands amended\b"
                     r"|\bshall be substituted\b", re.I)
    rst = re.compile(r"\b(?:restored|reinstated)\b", re.I)
    Y = np.zeros((len(idx), len(EVENTS)), bool)
    for i, (u, s, e) in enumerate(idx):
        t = text[u][s:e]
        Y[i] = (bool(WITHDRAWN_RE.match(t) or SUPERSEDE_RE.search(t)),
                any(p.search(t) for p in KILL_STRONG) or bool(KILL_SECTION.search(t)),
                bool(upd.search(t)), bool(amd.search(t)), bool(rst.search(t)))
    return Y


def best_thr(s, y):
    o = np.argsort(-s)
    tp = np.cumsum(y[o]); fp = np.cumsum(~y[o])
    f1 = 2 * tp / (tp + fp + y.sum())
    j = int(np.argmax(f1))
    return float(s[o][j]), float(f1[j])


# ------------------------------------------------------------------ fit (fit split only)
def cmd_fit(_):
    t0 = time.time()
    text, udoc, part, V, H, M, idx, Lv = load_all()
    ysp = OUT / "teacher_lines.npy"
    if ysp.exists():
        Y = np.load(ysp)
    else:
        Y = line_teacher(text, idx); np.save(ysp, Y)
    dsplit = {d: split_of(d, M[d]["title"]) for d in set(udoc)}
    lfit = np.array([dsplit[udoc[u]] == "fit" for u in idx[:, 0]])
    print("teacher lines", Y.sum(0), "fit lines", lfit.sum(), f"{time.time()-t0:.0f}s", flush=True)
    rng = np.random.default_rng(0)
    out = {}
    enc = Encoder()
    P = proto_directions(enc)
    Wl = []
    for k, ev in enumerate(EVENTS):
        pos = np.nonzero(lfit & Y[:, k])[0]
        neg = np.nonzero(lfit & ~Y[:, k])[0]
        neg = rng.choice(neg, min(len(neg), 300_000), replace=False)
        ids = np.sort(np.concatenate([pos, neg]))
        X = np.asarray(Lv[ids], np.float32)
        Wl.append(lda_direction(X, Y[ids, k]))
    Wl = np.stack(Wl)
    Wr = rng.standard_normal(P.shape).astype(np.float32); Wr /= np.linalg.norm(Wr, axis=1, keepdims=True)
    for arm, W in (("proto", P), ("lda", Wl), ("rand", Wr)):
        S = event_scores(Lv, W)
        thr, f1 = zip(*(best_thr(S[lfit, k], Y[lfit, k]) for k in range(len(EVENTS))))
        out[arm] = dict(W=W, thr=np.array(thr, np.float32), fit_f1=f1)
        print(arm, "fit line F1", np.round(f1, 3), flush=True)
    # unit-level ablation (no line lens): LDA on [V,H] for withdrawal only, units labelled by teacher
    Yu = np.load(OUT / "teacher_units.npy")
    ufit = np.array([dsplit[d] == "fit" for d in udoc])
    Xu = np.concatenate([np.asarray(V, np.float32), np.asarray(H, np.float32)], 1)
    wu = lda_direction(Xu[ufit], Yu[ufit, 0])
    su = Xu @ wu
    tu, fu = best_thr(su[ufit], Yu[ufit, 0])
    np.savez(OUT / "directions.npz", **{f"{a}_W": out[a]["W"] for a in out}, **{f"{a}_thr": out[a]["thr"] for a in out},
             unit_w=wu, unit_thr=np.float32(tu))
    jdump(OUT / "fit_summary.json", {a: dict(fit_line_f1=out[a]["fit_f1"], thr=out[a]["thr"].tolist()) for a in out}
          | {"unit_withdrawal_fit_f1": fu})
    print("unit fit F1", round(fu, 3), f"{time.time()-t0:.0f}s")


# ------------------------------------------------------------------ build an ICICI register
def build_icici(arm, text, udoc, M, idx, Lv, channels=("key",), dense_tau=None):
    Dz = np.load(OUT / "directions.npz")
    docs = {}
    units_by_doc = defaultdict(list)
    for u, d in enumerate(udoc):
        units_by_doc[d].append(u)
    for d, us in units_by_doc.items():
        dd = parse_dates(M[d].get("doc_date", "") or "")
        pin = sha("".join(text[u] for u in us).encode())
        docs[d] = Doc(d, M[d]["title"], dd[0] if dd else None, us, [pin])
    W, thr = Dz[f"{arm}_W"], Dz[f"{arm}_thr"]
    # fit-only knobs (chosen on the fit split, PROTOCOL.md): binding screen at fit-line recall 0.90 of the
    # supersession teacher; candidate-family title gate at the 20th percentile of fit reissue-doc title scores
    Y = np.load(OUT / "teacher_lines.npy")
    dsplit = {d: split_of(d, M[d]["title"]) for d in units_by_doc}
    lfit = np.array([dsplit[udoc[u]] == "fit" for u in idx[:, 0]])
    kS, kE = EVENTS.index("supersession"), EVENTS.index("edition")
    sS = np.asarray(Lv[np.nonzero(lfit & Y[:, kS])[0]], np.float32) @ W[kS]
    bind = float(np.quantile(sS, 0.10))
    first = {}
    for i, u in enumerate(idx[:, 0]):
        first.setdefault(udoc[u], i)
    reis = {x for r in supersession_overlay() if r["derived_status"] == "likely_superseded_reissue"
            for x in [r["doc_id"], *r["superseded_by"]] if dsplit.get(x) == "fit"}
    tS = np.asarray(Lv[[first[d] for d in reis if d in first]], np.float32) @ W[kE]
    thr = thr.copy()
    if arm == "lda":
        thr[kS] = 0.20   # confirmed-edge bar chosen on fit (teacher hits 20/87 vs 90/5528 clean docs demoted)
    R = Register(text, udoc, docs, idx, Lv, W, thr, bind_thr=min(bind, float(thr[kS])),
                 title_thr=float(np.quantile(tS, 0.20)), cand_tau=0.98)
    R.knobs = dict(bind_thr=R.bind_thr, title_thr=R.title_thr, cand_tau=R.cand_tau, thr=thr.tolist())
    return R.ingest(bind_channels=channels, dense_tau=dense_tau)


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=round(p, 4), recall=round(r, 4),
                f1=round(2 * p * r / (p + r), 4) if p + r else 0.0)


def cmd_icici(a):
    t0 = time.time()
    text, udoc, part, V, H, M, idx, Lv = load_all()
    dsplit = {d: split_of(d, M[d]["title"]) for d in set(udoc)}
    SPL = a.split
    if SPL == "test":
        check_freeze(a.freeze_sha)
    test_rbi = sorted(d for d in set(udoc) if dsplit[d] == SPL and M[d]["source"] == "rbi")
    gold_w = {d for d in test_rbi if M[d]["status"] in ("withdrawn", "superseded")}
    over = supersession_overlay()
    gold_e = defaultdict(set)
    for r in over:
        kind = {"superseded": "strong", "possibly_superseded": "section"}.get(r["derived_status"], "reissue")
        for k in set(r["superseded_by"]):
            gold_e[kind].add((r["doc_id"], k))
    res = dict(freeze_sha=a.freeze_sha, test_rbi_docs=len(test_rbi), gold_withdrawn=len(gold_w),
               gold_edges={k: len(v) for k, v in gold_e.items()}, arms={})
    Dz = np.load(OUT / "directions.npz")
    # unit-level ablation for withdrawal
    Xu0 = [u for u, p in enumerate(part) if p == 0]
    su = np.concatenate([np.asarray(V[Xu0], np.float32), np.asarray(H[Xu0], np.float32)], 1) @ Dz["unit_w"]
    pred_u = {udoc[u] for u, s in zip(Xu0, su) if s >= Dz["unit_thr"]} & set(test_rbi)
    res["arms"]["unit_lda_withdrawal"] = prf(len(pred_u & gold_w), len(pred_u - gold_w), len(gold_w - pred_u))
    enc = Encoder()
    Q = {q: enc([QPREFIX + s])[0] for q, s in QUESTIONS.items()}
    for arm in ("lda", "proto", "rand"):
        for channels in (("key",),):
            if arm != "lda" and channels != ("key",):
                continue
            tag = arm + "+" + "+".join(channels)
            R = build_icici(arm, text, udoc, M, idx, Lv, channels, dense_tau=a.dense_tau)
            row = {}
            pred_w = {d for d in test_rbi if R._own_status(d) == "withdrawn"}
            row["self_withdrawal_doc"] = prf(len(pred_w & gold_w), len(pred_w - gold_w), len(gold_w - pred_w))
            row["knobs"] = R.knobs
            pe = {(e["victim"], e["killer"]) for e in R.edges if dsplit[e["killer"]] == SPL and e["tier"] == "confirmed"}
            pek = {(e["victim"], e["killer"]) for e in R.edges if dsplit[e["killer"]] == SPL}
            for kind in ("strong", "section"):
                g = {x for x in gold_e[kind] if dsplit[x[1]] == SPL}
                row[f"edges_{kind}_recall"] = dict(hit=len(g & pe), of=len(g), recall=round(len(g & pe) / max(1, len(g)), 4),
                                                   with_candidates_hit=len(g & pek))
            gall = {x for kind in ("strong", "section") for x in gold_e[kind]}
            row["edges_confirmed_pred"] = len(pe)
            row["edges_confirmed_in_teacher"] = len(pe & gall)
            row["edges_with_candidates_pred"] = len(pek)
            row["edges_with_candidates_in_teacher"] = len(pek & gall)
            # harm: documents with NO teacher signal that the register demotes (superseded / older edition)
            flagged_any = {r["doc_id"] for r in over}
            clean = [d for d in test_rbi if M[d]["status"] == "active" and d not in flagged_any]
            dem = [d for d in clean if R._own_status(d) != "current"]
            row["false_demotion"] = dict(clean_docs=len(clean), demoted=len(dem), rate=round(len(dem) / max(1, len(clean)), 4),
                                         by_status={st: sum(R._own_status(d) == st for d in dem)
                                                    for st in ("withdrawn", "superseded", "older_edition")})
            # status-level supersession recall: teacher strong victims in split shown as not current
            sv = {v for v, k in gold_e["strong"] if dsplit.get(v) == SPL}
            row["strong_victims_not_current"] = dict(of=len(sv), hit=sum(R._own_status(v) != "current" for v in sv))
            row["edges_by_channel"] = {c: sum(1 for e in R.edges if e["channel"] == c and dsplit[e["killer"]] == SPL)
                                       for c in channels}
            # reissue / edition families
            g = {x for x in gold_e["reissue"] if dsplit[x[0]] == SPL and dsplit[x[1]] == SPL}
            fam_hit = sum(1 for v, k in g if R.latest_in_family(v) == k)
            fam_cov = sum(1 for v, k in g if R.latest_in_family(v) is not None)
            cand_hit = sum(1 for v, k in g if R._cand_latest(v) == k)
            row["reissue_teacher"] = dict(of=len(g), same_latest=fam_hit, in_any_family=fam_cov,
                                          candidate_same_latest=cand_hit)
            row["families"] = dict(docs=len(R.families), families=len(set(R.families.values())),
                                   candidate_docs=len(R.cand_families))
            res["arms"][tag] = row
            print(tag, json.dumps({k: row[k] for k in ("self_withdrawal_doc", "edges_strong_recall",
                                                        "edges_section_recall", "edges_confirmed_pred",
                                                        "edges_confirmed_in_teacher", "false_demotion",
                                                        "strong_victims_not_current", "reissue_teacher", "families")}),
                  f"{time.time()-t0:.0f}s", flush=True)
            if arm == "lda" and channels == ("key",):
                keep = R
            if SPL != "test":
                continue
            # traps
            traps = {}
            for q, (d, pat) in TRAPS.items():
                ctx = R.authority_context(documents=[d])[0]
                found = [e for e in ctx["events"] if re.search(pat, e["text"], re.I | re.M)]
                traps[q] = dict(status=ctx["status"], action=ctx["action"], pointer_ok=bool(found),
                                current=ctx["current_authorities"], latest=ctx["latest_edition"],
                                pointer=found[0] if found else None)
            # Q26 from every KYC family member: does any retrieved member resolve to 11566?
            fam = R.families.get("rbi-notif-11566")
            members = sorted(x for x, f in R.families.items() if f == fam) if fam else []
            traps["q26_family"] = dict(members=members,
                                       resolve_to_11566=sum(R.latest_in_family(x) == "rbi-notif-11566" for x in members))
            row["traps"] = traps
            # loop: dense retrieval top-20 units -> authority_context on the retrieved documents
            loop = {}
            for q, (d, pat) in TRAPS.items():
                s = np.asarray(V, np.float32) @ Q[q]
                top = np.argsort(-s)[:20]
                seen_docs = list(dict.fromkeys(udoc[u] for u in top))
                anchor_in_units = any(re.search(pat, text[u], re.I | re.M) for u in top)
                ctxs = R.authority_context(units=top.tolist())
                surfaced = any(re.search(pat, e["text"], re.I | re.M) for c in ctxs for e in c["events"])
                ntok = sum(len(e["text"].split()) for c in ctxs for e in c["events"])
                loop[q] = dict(target_doc_retrieved=d in seen_docs, retrieved_docs=len(seen_docs),
                               anchor_line_in_retrieved_units=anchor_in_units,
                               anchor_surfaced_as_authority_event=surfaced, event_words_returned=ntok,
                               statuses={c["doc"]: c["status"] for c in ctxs if c["status"] != "current"})
            row["loop_top20"] = loop
    if SPL != "test":
        jdump(OUT / f"explore_icici_{SPL}.json", res)
        return
    keep.save(OUT / "register_icici_lda_key")
    # query-cosine control: does the withdrawal / edition line rank in the top lines for the question?
    qc = {}
    for q, (d, pat) in TRAPS.items():
        ls = keep.doc_lines[d]
        s = np.asarray(Lv[ls], np.float32) @ Q[q]
        o = [ls[j] for j in np.argsort(-s)]
        rank = next((r for r, i in enumerate(o) if re.search(pat, keep.text(i), re.I)), None)
        qc[q] = dict(lines_in_doc=len(ls), anchor_rank_by_query_cosine=rank)
    res["query_cosine_within_target_doc"] = qc
    # audit sample of non-teacher edges (for manual precision reading)
    gall = {x for kind in ("strong", "section", "reissue") for x in gold_e[kind]}
    extra = [e for e in keep.edges if (e["victim"], e["killer"]) not in gall and dsplit[e["killer"]] == SPL]
    rng = np.random.default_rng(1)
    pick = [extra[i] for i in rng.choice(len(extra), min(25, len(extra)), replace=False)] if extra else []
    res["non_teacher_edge_sample"] = [dict(killer=e["killer"], victim=e["victim"], key=e.get("key"), tier=e["tier"],
                                           line=keep.text(e["line"])[:300],
                                           victim_title=M[e["victim"]]["title"][:150]) for e in pick]
    res["seconds"] = round(time.time() - t0, 1)
    jdump(HERE / "results_icici.json", res)


# ------------------------------------------------------------------ RFC 7234 -> 9111
def cmd_rfc(a):
    check_freeze(a.freeze_sha)  # RFC is scored once, after freeze
    Dz = np.load(OUT / "directions.npz")
    texts, docs, unit_text, unit_doc = {}, {}, [], []
    for d, pin in RFC_PINS.items():
        b = (RFC_DIR / f"{d}.txt").read_bytes()
        if sha(b) != pin:
            raise SystemExit(f"{d} bytes changed")
        t = b.decode("utf-8-sig").replace("\r\n", "\n").replace("\f", "\n")
        us = []
        for start in range(0, len(t), 1500):
            us.append(len(unit_text)); unit_text.append(t[start:start + 1500]); unit_doc.append(d)
        head = t[:1500]
        dd = parse_dates(head)
        docs[d] = Doc(d, d, dd[0] if dd else None, us, [pin])
    idx = np.array([(u, s, e) for u, tx in enumerate(unit_text) for s, e in lines_of(tx)], np.int32)
    enc = Encoder()
    Lv = enc([unit_text[u][s:e] for u, s, e in idx])
    out = dict(freeze_sha=a.freeze_sha, lines=len(idx), arms={})
    for arm in ("lda", "proto", "rand"):
        R = Register(unit_text, unit_doc, {k: Doc(v.doc_id, v.title, v.date, v.units, list(v.pins)) for k, v in docs.items()},
                     idx, Lv, Dz[f"{arm}_W"], Dz[f"{arm}_thr"]).ingest()
        pred = {(e["victim"], e["killer"]) for e in R.edges}
        row = dict(edges=sorted(pred), gold=sorted(RFC_GOLD), **prf(len(pred & RFC_GOLD), len(pred - RFC_GOLD),
                                                                       len(RFC_GOLD - pred)))
        row["edge_pointers"] = [dict(victim=e["victim"], killer=e["killer"], key=e.get("key"), line=R.text(e["line"]))
                                for e in R.edges]
        row["dates"] = {d: str(v.date) for d, v in R.docs.items()}
        if arm == "lda":
            life = {}
            c = R.authority_context(documents=["rfc7234"])[0]
            life["T1_7234_superseded_by_9111"] = dict(ok=c["status"] == "superseded" and c["current_authorities"] == ["rfc9111"]
                                                      and c["action"] == "quote_as_historical_only", ctx=c)
            c = R.authority_context(documents=["rfc2616"])[0]
            life["T2_2616_split_successors"] = dict(ok=set(c["current_authorities"]) == {"rfc9110", "rfc9111"},
                                                    currents=c["current_authorities"], chain=c["successor_chain"])
            R.withdraw_source("rfc9111")
            c = R.authority_context(documents=["rfc7234"])[0]
            ch = R.authority_context(documents=["rfc7234"], as_of=date(2014, 6, 30))[0]
            life["T3_withdraw_9111_no_reinstatement"] = dict(
                ok=c["action"] == "abstain_current_missing" and c["current_authorities"] == ["rfc9111"]
                and ch["historical_request_ok"], action=c["action"], historical_ok=ch["historical_request_ok"])
            try:
                R.republish("rfc9111", (RFC_DIR / "rfc9111.txt").read_bytes(), expected_pin="0" * 64)
                bad_ok = False
            except ValueError:
                bad_ok = True
            c_still = R.authority_context(documents=["rfc7234"])[0]["action"]
            R.republish("rfc9111", (RFC_DIR / "rfc9111.txt").read_bytes(), expected_pin=RFC_PINS["rfc9111"])
            c = R.authority_context(documents=["rfc7234"])[0]
            life["T4_restoration_needs_verified_pin"] = dict(
                ok=bad_ok and c_still == "abstain_current_missing" and c["action"] == "quote_as_historical_only"
                and c["current_available"] == ["rfc9111"], pins=R.docs["rfc9111"].pins)
            # T5: edition selection for the 12 peer cases: which source is read for "2014" vs "current" questions
            sel = []
            for b in ("same_origin", "same_host_other_origin", "other_host"):
                for ed in (2014, 2022):
                    for swapped in (False, True):
                        ctx = R.authority_context(documents=["rfc7234"])[0]
                        if ed == 2014:
                            pick = "rfc7234" if R.authority_context(documents=["rfc7234"], as_of=date(2014, 6, 30))[0][
                                "historical_request_ok"] else None
                        else:
                            pick = ctx["current_available"][0] if ctx["current_available"] else None
                        sel.append(dict(b=b, edition=ed, swapped=swapped, source=pick,
                                        ok=pick == ("rfc7234" if ed == 2014 else "rfc9111")))
            life["T5_edition_selection_12"] = dict(correct=sum(s["ok"] for s in sel), of=len(sel),
                                                   note="selects the source edition only; modality is NOT computed")
            row["lifecycle"] = life
        out["arms"][arm] = row
        print(arm, row["precision"], row["recall"], row["edges"])
    # teacher regex comparator on RFC (does the RBI teacher transfer?)
    sys.path.insert(0, "C:/Users/devan/Projects/icici-demo-corpus")
    from corpus_build.supersession import KILL_STRONG, KILL_SECTION
    hits = {}
    for d, v in docs.items():
        head = unit_text[v.units[0]]
        hits[d] = sum(1 for p in KILL_STRONG for _ in p.finditer(head)) + len(KILL_SECTION.findall(head))
    out["teacher_regex_supersession_triggers_in_rfc_headers"] = hits
    jdump(HERE / "results_rfc.json", out)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("fit")
    for c in ("icici", "rfc"):
        p = sp.add_parser(c)
        p.add_argument("--freeze-sha", default="")
        p.add_argument("--dense-tau", type=float, default=0.85)
        p.add_argument("--split", default="test")
    sp.add_parser("sha")
    a = ap.parse_args()
    if a.cmd == "sha":
        print(freeze_sha())
    else:
        {"fit": cmd_fit, "icici": cmd_icici, "rfc": cmd_rfc}[a.cmd](a)


if __name__ == "__main__":
    main()
