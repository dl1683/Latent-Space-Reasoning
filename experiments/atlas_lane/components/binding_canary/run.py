"""Canonical runner for the binding canary.

    python run.py freeze   # build FIT + DEV corpora, encode, publish R, fit calibration, write FREEZE.json
    python run.py score    # verify FREEZE hashes, score every arm on DEV, write results.json

CPU only (4 threads, shared CPU lock). No training, no GPU, no held-out data.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
A = HERE.parents[1]
SUTRA = Path("C:/Users/devan/Projects/AI Moonshots/moonshot-sutra")
DATA = Path("C:/Users/devan/lsr_atlas_data/binding_canary")
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(A / "bench")); sys.path.insert(0, str(SUTRA))
import canary as C  # noqa: E402
from lexical import STOP, TOKEN  # noqa: E402  (lane's matched lexical definition)

FIT_SEED, DEV_SEED, FIT_N, DEV_N = 101, 202, 4, 12
BUDGETS = (4, 8)
THETA = 0.5
CRITERIA = {
    "arms": "bound = bound composition, context-free name-span identity, closed-form FIT LDA relation map, identity = min(name-span compat, cascaded head-word compat); "
            "bound_meanid = name-span identity only (diagnostic); "
            "bound_raw = same with raw relation-span cosine (schema-free diagnostic, not in P1-P4); "
            "unbound = bound's channels with identity replaced by unit membership (P^T W PP^T W P)",
    "P1_binding": "bound pre-open accuracy on trap needs exceeds unbound by >= 0.25 and exact McNemar p < 0.05 on trap+empty",
    "P2_causal_R": "R-off pre-open = 0; R-on minus sham_endpoint pre-open >= 0.50; restore reproduces R-on outputs byte-identically",
    "P3_exact_parity": "bound pre-open >= exact_key - 0.05 on norm-alias needs",
    "P4_loop_value": "bound post-open accuracy at B=4 on non-empty needs >= best iterative flat arm at B=4 - 0.05",
    "factor_limit": "any distractor factor with pre-open false-positive rate > 0.25 of needs is reported as a failed factor",
}
FILES = ("canary.py", "run.py")


# --------------------------------------------------------------------------- utilities

def cpu_lock():
    from astra.tools.cpu_lock import try_acquire_cpu_lock
    for _ in range(120):
        # Not a timing benchmark: GPU overlap tolerated; still excludes other CPU benchmark owners.
        if try_acquire_cpu_lock("lsr_binding_canary", allow_gpu_overlap=True):
            return
        time.sleep(30)
    raise SystemExit("CPU lock busy for 60 min")


def release():
    from astra.tools.cpu_lock import release_cpu_lock
    release_cpu_lock()


def file_hashes():
    out = {f: C.sha((HERE / f).read_bytes()) for f in FILES}
    out["bound_readout.py"] = C.sha((A / "e2e_helpers" / "bound_readout.py").read_bytes())
    return out


def mcnemar(a, b):
    """Exact two-sided sign test on discordant pairs (a wins, b wins)."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.toks = [self.tok(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = np.mean([len(t) for t in self.toks])
        df = {}
        for t in self.toks:
            for w in set(t):
                df[w] = df.get(w, 0) + 1
        N = len(docs)
        self.idf = {w: math.log(1 + (N - n + .5) / (n + .5)) for w, n in df.items()}

    @staticmethod
    def tok(text):
        return [m.group().casefold() for m in TOKEN.finditer(text)
                if len(m.group()) >= 2 and m.group().casefold() not in STOP]

    def scores(self, q):
        qs = set(self.tok(q))
        out = np.zeros(len(self.toks))
        for i, t in enumerate(self.toks):
            L = len(t)
            for w in qs:
                f = t.count(w)
                if f:
                    out[i] += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
        return out


# --------------------------------------------------------------------------- reader (exact, authoritative)

def compose(c, need, opened):
    """Perfect source reader over OPENED sentences only: valid bound chains -> answer entity set."""
    rows = [c.sents[s] for s in opened if c.sents[s]["row"]]
    ent = lambda o: c.occs[o]["ent"]
    valid = lambda s, p: (s["row"]["pred"] == p and s["row"]["mod"] == "must"
                          and c.docs[s["doc"]]["code"] == need["code"] and c.docs[s["doc"]]["edition"] == 2)
    bridges = {ent(s["row"]["tail"]): s for s in rows if valid(s, need["p1"]) and ent(s["row"]["head"]) == need["seed_ent"]}
    ans = {ent(s["row"]["tail"]) for s in rows if valid(s, need["p2"]) and ent(s["row"]["head"]) in bridges}
    return ans, bridges


# --------------------------------------------------------------------------- arms

class Flat:
    def __init__(self, c, pub, enc):
        self.c, self.enc = c, enc
        texts = [c.docs[s["doc"]]["header"] + " " + s["text"] for s in c.sents]
        self.bm25 = BM25(texts)
        self.sv = pub["sent_vec"]

    def rank(self, kind, q):
        if kind == "bm25":
            return list(np.argsort(-self.bm25.scores(q), kind="stable"))
        dense = list(np.argsort(-(self.sv @ self.enc.sentence([q], query=True)[0]), kind="stable"))
        if kind == "dense":
            return dense
        bm = self.rank("bm25", q)
        if kind == "union":
            out, seen = [], set()
            for a, b in zip(bm, dense):
                for x in (a, b):
                    if x not in seen:
                        seen.add(x); out.append(x)
            return out
        rr = {}
        for r in (bm, dense):
            for i, x in enumerate(r):
                rr[x] = rr.get(x, 0) + 1 / (60 + i + 1)
        return sorted(rr, key=lambda x: (-rr[x], x))

    def oneshot(self, kind, need, B):
        return [int(x) for x in self.rank(kind, need["question"])[:B]]

    def iterative(self, kind, need, B):
        """Harness loop: hop-1 call, read, form follow-up calls from opened bridges, same total budget."""
        opened = []
        def take(rank, k):
            for x in rank:
                if k <= 0:
                    break
                if int(x) not in opened:
                    opened.append(int(x)); k -= 1
        take(self.rank(kind, need["hop1_query"]), B // 2)
        _, bridges = compose(self.c, need, opened)
        left = B - len(opened)
        if not bridges:
            take(self.rank(kind, need["question"]), left)
            return opened
        bl = list(bridges.values())
        for i, s in enumerate(bl):
            surf = self.c.occs[s["row"]["tail"]]["surface"]
            q = f"Under edition 2 of the {need['code']}, what must the {surf} {need['p2']}?"
            take(self.rank(kind, q), left // len(bl) + (1 if i < left % len(bl) else 0))
        return opened


def open_paths(paths, B):
    opened = []
    for p in paths:
        for w in (p.w1, p.w2):
            if w not in opened and len(opened) < B:
                opened.append(w)
        if len(opened) >= B:
            break
    return opened


def pre_open(c, paths, theta):
    return {c.occs[p.target]["ent"] for p in paths if p.score >= theta}


# --------------------------------------------------------------------------- phases

def build(enc):
    fit = C.build_corpus(FIT_SEED, FIT_N)
    dev = C.build_corpus(DEV_SEED, DEV_N, exclude=fit)
    words = lambda c: {w.casefold() for s in c.ents.values() for w in s.replace("-", " ").split()} - {x for x in C.NOUNS} - {"housing"}
    assert not words(fit) & words(dev), "fit/dev name overlap"
    fit_pub = C.publish(fit, enc, DATA)
    dev_pub = C.publish(dev, enc, DATA)
    return fit, dev, fit_pub, dev_pub


def freeze():
    cpu_lock()
    try:
        t0 = time.time()
        enc = C.Encoder()
        fit, dev, fit_pub, dev_pub = build(enc)
        cal = C.Calibration.fit(fit, fit_pub, enc)
        (HERE / "calibration.json").write_text(json.dumps(cal.maps, indent=1))
        frz = {"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "files": file_hashes(),
               "fit": {"seed": FIT_SEED, "n_per_cell": FIT_N, "seal": fit.seal(), "pin": fit_pub["pin"],
                       "needs": len(fit.needs), "sents": len(fit.sents)},
               "dev": {"seed": DEV_SEED, "n_per_cell": DEV_N, "seal": dev.seal(), "pin": dev_pub["pin"],
                       "needs": len(dev.needs), "sents": len(dev.sents), "rows": int(len(dev_pub["row_sid"]))},
               "encoder": {"model": enc.MODEL, "pin": enc.pin},
               "calibration_sha256": C.sha(cal.maps), "theta": THETA, "budgets": BUDGETS, "criteria": CRITERIA,
               "build_seconds": round(time.time() - t0, 1)}
        frz["sha256"] = C.sha(frz)
        (HERE / "FREEZE.json").write_text(json.dumps(frz, indent=1))
        print(json.dumps(cal.maps, indent=1)); print("frozen", frz["sha256"])
    finally:
        release()


def score():
    frz = json.loads((HERE / "FREEZE.json").read_text())
    body = {k: v for k, v in frz.items() if k != "sha256"}
    assert C.sha(body) == frz["sha256"], "FREEZE.json edited"
    assert file_hashes() == frz["files"], "code changed after freeze"
    cal = C.Calibration(json.loads((HERE / "calibration.json").read_text()))
    assert C.sha(cal.maps) == frz["calibration_sha256"]
    cpu_lock()
    try:
        enc = C.Encoder()
        assert enc.pin == frz["encoder"]["pin"]
        dev = C.build_corpus(DEV_SEED, DEV_N, exclude=C.build_corpus(FIT_SEED, FIT_N))
        assert dev.seal() == frz["dev"]["seal"]
        path = DATA / f"pub_{DEV_SEED}.npz"
        pub = C.load_publication(path, {"corpus": dev.seal(), "encoder": enc.pin})
        assert pub["pin"] == frz["dev"]["pin"]
        _score(dev, pub, enc, cal, path, frz)
    finally:
        release()


def _score(c, pub, enc, cal, path, frz):
    needs = c.needs
    t0 = time.time(); probes = C.probe_vectors(needs, enc); t_probe = time.time() - t0
    nrow = len(pub["row_sid"])
    rng = np.random.default_rng(7)
    # primary latent arm = bound, fixed-schema closed-form relation map (rel_lda); bound_raw = schema-free cosine
    views = {
        "bound": (pub, "bound", "rel_lda", "head"),
        "bound_meanid": (pub, "bound", "rel_lda", "mean"),
        "bound_raw": (pub, "bound", "rel", "head"),
        "unbound": (pub, "unbound", "rel_lda", "head"),
        "R_off": (C.without_rows(pub, keep=np.array([], dtype=int)), "bound", "rel_lda", "head"),
        "sham_endpoint": (C.without_rows(pub, perm_tail=rng.permutation(nrow)), "bound", "rel_lda", "head"),
        "sham_relation": (C.without_rows(pub, perm_rel=rng.permutation(nrow)), "bound", "rel_lda", "head"),
    }
    per_need, cost = {n["id"]: {} for n in needs}, {}

    def record(arm, n, B, opened, pre=None, extra=None):
        ans, _ = compose(c, n, opened)
        gold = set(n["gold"])
        row = {"post": ans == gold, "chain": set(n["gold_witnesses"]) <= set(opened), "opened": len(opened)}
        if pre is not None:
            row["pre"] = pre == gold
            row["fp_factors"] = sorted({n["factor_of"].get(e, "other") for e in pre - gold})
        if extra:
            row.update(extra)
        per_need[n["id"]][f"{arm}@{B}"] = row

    graph_paths = {}
    for arm, (view, mode, rel, ident) in views.items():
        t0, visits = time.time(), 0
        for k, n in enumerate(needs):
            probe = {kk: probes[kk][k] for kk in ("seed", "rel1", "rel2", "scope")}
            paths, v, status = C.two_hop(view, probe, cal, mode=mode, rel=rel, ident=ident)
            visits += v
            graph_paths[(arm, n["id"])] = [(p.w1, p.w2, p.target, round(p.score, 6)) for p in paths]
            for B in BUDGETS:
                record(arm, n, B, open_paths(paths, B), pre_open(c, paths, THETA), {"status": status})
        cost[arm] = {"seconds": round(time.time() - t0, 3), "visits": visits}
    # restore: R-off view then reload the sealed publication from disk under the same pin
    restored = C.load_publication(path, {"corpus": c.seal(), "encoder": enc.pin})
    rest = []
    for k, n in enumerate(needs):
        probe = {kk: probes[kk][k] for kk in ("seed", "rel1", "rel2", "scope")}
        paths, _, _ = C.two_hop(restored, probe, cal, mode="bound")
        rest.append([(p.w1, p.w2, p.target, round(p.score, 6)) for p in paths])
    restore_identical = C.sha(rest) == C.sha([graph_paths[("bound", n["id"])] for n in needs])
    # exact-key symbolic reference on the same admitted rows
    t0 = time.time()
    for n in needs:
        paths = C.exact_two_hop(c, n, [int(s) for s in pub["row_sid"]])
        for B in BUDGETS:
            record("exact_key", n, B, open_paths(paths, B), pre_open(c, paths, THETA))
    cost["exact_key"] = {"seconds": round(time.time() - t0, 3)}
    # flat arms, one-shot and iterative harness loop
    flat = Flat(c, pub, enc)
    for kind in ("bm25", "dense", "union", "rrf"):
        for mode in ("oneshot", "iter"):
            t0 = time.time()
            for n in needs:
                for B in BUDGETS:
                    opened = (flat.oneshot if mode == "oneshot" else flat.iterative)(kind, n, B)
                    record(f"{kind}_{mode}", n, B, opened)
            cost[f"{kind}_{mode}"] = {"seconds": round(time.time() - t0, 3)}

    # aggregate
    arms = sorted({k for r in per_need.values() for k in r})
    nonempty = [n for n in needs if n["gold"]]
    agg = {}
    for a in arms:
        rows = [per_need[n["id"]][a] for n in needs]
        ne = [per_need[n["id"]][a] for n in nonempty]
        d = {"post_nonempty": sum(r["post"] for r in ne), "chain_nonempty": sum(r["chain"] for r in ne),
             "n_nonempty": len(ne), "mean_opened": round(float(np.mean([r["opened"] for r in rows])), 2)}
        if "pre" in rows[0]:
            d["pre_all"] = sum(r["pre"] for r in rows); d["n_all"] = len(rows)
            for v in C.VARIANTS:
                d[f"pre_{v}"] = sum(per_need[n["id"]][a]["pre"] for n in needs if n["variant"] == v)
            for al in C.ALIASES:
                d[f"pre_{al}"] = sum(per_need[n["id"]][a]["pre"] for n in needs if n["alias"] == al)
                d[f"post_{al}"] = sum(per_need[n["id"]][a]["post"] for n in nonempty if n["alias"] == al)
            fp = {}
            for r in rows:
                for f in r["fp_factors"]:
                    fp[f] = fp.get(f, 0) + 1
            d["fp_factors"] = fp
        agg[a] = d

    def pre(a, subset):
        return [per_need[n["id"]][f"{a}@4"]["pre"] for n in subset]
    trap = [n for n in needs if n["variant"] == "trap"]
    te = [n for n in needs if n["variant"] in ("trap", "empty")]
    norm = [n for n in needs if n["alias"] == "norm"]
    b_te, u_te = pre("bound", te), pre("unbound", te)
    p1_gap = (sum(pre("bound", trap)) - sum(pre("unbound", trap))) / len(trap)
    p1_p = mcnemar(sum(x and not y for x, y in zip(b_te, u_te)), sum(y and not x for x, y in zip(b_te, u_te)))
    n_all = len(needs)
    p2_gap = (agg["bound@4"]["pre_all"] - agg["sham_endpoint@4"]["pre_all"]) / n_all
    p3_gap = (sum(pre("bound", norm)) - sum(pre("exact_key", norm))) / len(norm)
    best_iter = max((agg[f"{k}_iter@4"]["post_nonempty"], k) for k in ("bm25", "dense", "union", "rrf"))
    p4_gap = (agg["bound@4"]["post_nonempty"] - best_iter[0]) / len(nonempty)
    b_ne = [per_need[n["id"]]["bound@4"]["post"] for n in nonempty]
    i_ne = [per_need[n["id"]][f"{best_iter[1]}_iter@4"]["post"] for n in nonempty]
    p4_p = mcnemar(sum(x and not y for x, y in zip(b_ne, i_ne)), sum(y and not x for x, y in zip(b_ne, i_ne)))
    failed_factors = {f: k for f, k in agg["bound@4"]["fp_factors"].items() if k / n_all > 0.25}
    verdict = {
        "P1_binding": {"gap_trap": round(p1_gap, 3), "mcnemar_p_trap_empty": p1_p, "pass": p1_gap >= .25 and p1_p < .05},
        "P2_causal_R": {"R_off_pre": agg["R_off@4"]["pre_all"], "gap_vs_sham_endpoint": round(p2_gap, 3),
                        "restore_identical": restore_identical,
                        "pass": agg["R_off@4"]["pre_all"] == 0 and p2_gap >= .5 and restore_identical},
        "P3_exact_parity": {"gap_norm": round(p3_gap, 3), "pass": p3_gap >= -.05},
        "P4_loop_value": {"best_iter_arm": best_iter[1], "gap": round(p4_gap, 3), "mcnemar_p": p4_p, "pass": p4_gap >= -.05},
        "failed_factors": failed_factors,
    }
    cost["probe_encode_seconds"] = round(t_probe, 3)
    cost["R_bytes"] = int(sum(pub[k].nbytes for k in ("row_sid", "row_head", "row_tail", "row_rel", "row_scope")))
    cost["occ_bank_bytes"] = int(pub["occ_vec"].nbytes + pub["occ_unit"].nbytes)
    res = {"freeze_sha256": frz["sha256"], "verdict": verdict, "agg": agg, "cost": cost,
           "per_need": per_need, "paths_bound_top5": {n["id"]: graph_paths[("bound", n["id"])][:5] for n in needs}}
    (HERE / "results.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"verdict": verdict, "cost": cost}, indent=1))
    for a in arms:
        print(a, json.dumps({k: v for k, v in agg[a].items() if k != "fp_factors"}), agg[a].get("fp_factors", ""))


if __name__ == "__main__":
    {"freeze": freeze, "score": score}[sys.argv[1]]()
