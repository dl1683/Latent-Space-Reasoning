"""Astra WSP Technique #2: Whitened Preservation-Constrained Contrastive Routing Metric Ablation.

Pure CPU, ~20 seconds! Strictly document- and title-disjoint split on MuSiQue 2-hop
(400 train -> 100 unseen eval in 8,192-doc pool) + zero-shot leave-one-domain-out
transfer to code_lsr_experiments (692 files, 120 Python cross-file import bridges).

Compares ALL required falsification controls:
  1. identity_centered     : standard centered cosine
  2. whitening_only        : shrinkage whitening W0 alone (Theta = 0)
  3. matched_rank_random   : W0 + matched-rank/norm random Delta_W_src
  4. symmetric_psd         : whitened + symmetric low-rank Theta
  5. wsp_contrastive_dir   : whitened + directed low-rank Delta_W_src = Q Theta^T P^T W0 (r=16)
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import time

import numpy as np

from atlas.benchmarks.gate1_multidomain import ENC_ROOT, MUSIQUE_PATH, _load_enc_corpus
from atlas.wsp import WspContrastiveMetric

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parents[2]


def _topk_recall(S_src: np.ndarray, S_dst: np.ndarray, pairs: list[tuple[int, int]], k: int = 16) -> tuple[int, float]:
    """Evaluate exact MIPS top-k bridge recall for (src, dst) pairs."""
    hits = 0
    # Batch by unique src nodes
    by_src: dict[int, list[int]] = {}
    for u, v in pairs:
        by_src.setdefault(u, []).append(v)
    src_list = sorted(by_src.keys())
    Q = S_src[src_list]
    scores = Q @ S_dst.T  # [U, N]
    for row_i, u in enumerate(src_list):
        scores[row_i, u] = -1e9
        top = set(np.argpartition(-scores[row_i], k)[:k].tolist())
        for v in by_src[u]:
            if v in top:
                hits += 1
    return hits, hits / max(len(pairs), 1)


def main() -> int:
    t0 = time.perf_counter()
    dim = 256  # Astra's recommended start dimension (fast, low-variance whitening)
    enc_dir = ENC_ROOT / "musique_dev_full"
    docs = []
    source_to_doc, sha_to_doc = {}, {}
    with (enc_dir / "docs.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            docs.append(row)
            source_to_doc[row["source"]] = row["doc_idx"]
            sha_to_doc.setdefault(row["sha256"], row["doc_idx"])

    all_q = []
    with MUSIQUE_PATH.open(encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            if not q.get("answerable") or not q["id"].startswith("2hop__"):
                continue
            p_map = {}
            ok = True
            for p in q["paragraphs"]:
                src = f"musique_ans_v1.0_dev.jsonl#{q['id']}/paragraphs/{p['idx']}/paragraph_text"
                d_idx = source_to_doc.get(src) or sha_to_doc.get(
                    hashlib.sha256(p["paragraph_text"].encode("utf-8")).hexdigest()
                )
                if d_idx is None:
                    ok = False
                    break
                p_map[p["idx"]] = d_idx
            if not ok:
                continue
            decomp = q.get("question_decomposition", [])
            if len(decomp) != 2:
                continue
            h1, h2 = decomp[0].get("paragraph_support_idx"), decomp[1].get("paragraph_support_idx")
            if h1 not in p_map or h2 not in p_map or h1 == h2:
                continue
            all_q.append({
                "h1": p_map[h1],
                "h2": p_map[h2],
                "offered": list(p_map.values()),
                "t1": next(p["title"] for p in q["paragraphs"] if p["idx"] == h1).lower(),
                "t2": next(p["title"] for p in q["paragraphs"] if p["idx"] == h2).lower(),
            })

    eval_q = all_q[:100]
    eval_docs = {d for q in eval_q for d in q["offered"]}
    eval_titles = {q["t1"] for q in eval_q} | {q["t2"] for q in eval_q}
    train_q = [
        q for q in all_q[100:]
        if q["h1"] not in eval_docs and q["h2"] not in eval_docs
        and q["t1"] not in eval_titles and q["t2"] not in eval_titles
    ][:450]
    print(f"Disjoint split (d={dim}): {len(train_q)} train | {len(eval_q)} held-out eval", flush=True)

    # 1. Load training docs ONLY (fit whitening & contrastive basis strictly inside train split!)
    tr_doc_ids = sorted({d for q in train_q for d in q["offered"]})
    tr_d2i = {d: i for i, d in enumerate(tr_doc_ids)}
    _, _, Z_tr, _ = _load_enc_corpus(enc_dir, tr_doc_ids, dim=dim)

    # Build hard-negative triples (i, p, n) where n is topically closest non-supporting neighbor!
    mu_tr = Z_tr.mean(axis=0, keepdims=True)
    Z_tr_c = Z_tr - mu_tr
    Z_tr_c /= np.maximum(np.linalg.norm(Z_tr_c, axis=1, keepdims=True), 1e-12)
    S_tr = Z_tr_c @ Z_tr_c.T
    np.fill_diagonal(S_tr, -2.0)

    src_list, pos_list, neg_list = [], [], []
    pres_a, pres_b = [], []
    for q in train_q:
        u, v = tr_d2i[q["h1"]], tr_d2i[q["h2"]]
        # Top-4 topical hard negatives for u (excluding v)
        top_n = np.argpartition(-S_tr[u], 6)[:6]
        negs = [int(n) for n in top_n if int(n) != v][:4]
        for n_i in negs:
            src_list.append(u); pos_list.append(v); neg_list.append(n_i)
        # Preservation control pairs: keep ordinary top-1 semantic neighbor score stable
        if negs:
            pres_a.append(u); pres_b.append(negs[0])

    t_fit = time.perf_counter()
    m_dir = WspContrastiveMetric.fit_closed_form(
        Z_tr,
        np.array(src_list),
        np.array(pos_list),
        np.array(neg_list),
        preserve_pairs=(np.array(pres_a), np.array(pres_b)),
        rank=16,
        shrinkage=0.15,
        margin=1.5,
        lam=15.0,
        beta_preserve=20.0,
        symmetric=False,
    )
    fit_ms = (time.perf_counter() - t_fit) * 1000.0
    m_sym = WspContrastiveMetric.fit_closed_form(
        Z_tr,
        np.array(src_list),
        np.array(pos_list),
        np.array(neg_list),
        preserve_pairs=(np.array(pres_a), np.array(pres_b)),
        rank=16,
        shrinkage=0.15,
        margin=1.5,
        lam=15.0,
        beta_preserve=20.0,
        symmetric=True,
    )
    print(f"Fitted closed-form WspContrastiveMetric (r=16, {len(src_list)} triples) in {fit_ms:.1f} ms", flush=True)

    # Matched-rank & matched-Frobenius-norm random update control
    rng = np.random.default_rng(20261202)
    delta_true = m_dir.W_src - m_dir.W0
    norm_true = float(np.linalg.norm(delta_true))
    A_r = rng.standard_normal((dim, 16)).astype(np.float32)
    B_r = rng.standard_normal((16, dim)).astype(np.float32)
    delta_rand = A_r @ B_r
    delta_rand *= norm_true / max(float(np.linalg.norm(delta_rand)), 1e-9)
    W_src_rand = m_dir.W0 + delta_rand

    # 2. Evaluate on HELD-OUT 100 MuSiQue 2-hop questions in 8,192-doc pool
    others = sorted(
        (d["doc_idx"] for d in docs if d["doc_idx"] not in eval_docs),
        key=lambda i: hashlib.sha256(f"gate1:{docs[i]['doc_id']}".encode()).hexdigest(),
    )
    pool_docs = sorted(eval_docs) + others[: max(0, 8192 - len(eval_docs))]
    pool_docs = pool_docs[:8192]
    d2p = {d: i for i, d in enumerate(pool_docs)}
    _, _, Z_ev, _ = _load_enc_corpus(enc_dir, pool_docs, dim=dim)
    ev_pairs = [(d2p[q["h1"]], d2p[q["h2"]]) for q in eval_q]

    # Centered baseline (using train mu_tr for strict zero leakage!)
    Z_ev_c = Z_ev - m_dir.mu[None, :]
    Z_ev_c /= np.maximum(np.linalg.norm(Z_ev_c, axis=1, keepdims=True), 1e-12)
    Z_ev_w = (Z_ev - m_dir.mu[None, :]) @ m_dir.W0.T
    Z_ev_rand_s = (Z_ev - m_dir.mu[None, :]) @ W_src_rand.T

    # Hard-negative win rate on held-out eval pairs (does h2 beat closest topical distractor?)
    S_ev_base = Z_ev_c @ Z_ev_c.T
    np.fill_diagonal(S_ev_base, -2.0)
    ev_hard_negs = []
    for u, v in ev_pairs:
        top2 = np.argpartition(-S_ev_base[u], 3)[:3]
        neg = next(int(x) for x in top2 if int(x) != v)
        ev_hard_negs.append((u, v, neg))

    def _eval_domain(Z_dom, pairs_dom, hard_negs=None):
        Zc = Z_dom - m_dir.mu[None, :]
        Zc /= np.maximum(np.linalg.norm(Zc, axis=1, keepdims=True), 1e-12)
        Zw = (Z_dom - m_dir.mu[None, :]) @ m_dir.W0.T
        Zrs = (Z_dom - m_dir.mu[None, :]) @ W_src_rand.T

        arms = {
            "identity_centered": (Zc, Zc),
            "whitening_only": (Zw, Zw),
            "matched_rank_random": (Zrs, Zw),
            "symmetric_psd": (m_sym.transform_src(Z_dom), m_sym.transform_dst(Z_dom)),
            "wsp_contrastive_dir": (m_dir.transform_src(Z_dom), m_dir.transform_dst(Z_dom)),
        }
        out = {}
        for name, (Ss, Sd) in arms.items():
            h16, r16 = _topk_recall(Ss, Sd, pairs_dom, k=16)
            h32, r32 = _topk_recall(Ss, Sd, pairs_dom, k=32)
            row = {"recall_at_16": f"{h16}/{len(pairs_dom)} ({100*r16:.1f}%)", "recall_at_32": f"{h32}/{len(pairs_dom)} ({100*r32:.1f}%)"}
            if hard_negs is not None:
                wins = sum(
                    float(np.dot(Ss[u], Sd[v])) > float(np.dot(Ss[u], Sd[n]))
                    for u, v, n in hard_negs
                )
                row["hard_neg_win_rate"] = f"{wins}/{len(hard_negs)} ({100*wins/len(hard_negs):.1f}%)"
            out[name] = row
        return out

    res_musique = _eval_domain(Z_ev, ev_pairs, ev_hard_negs)

    # 3. Zero-shot leave-one-domain-out transfer to code_lsr_experiments (692 files, 120 import bridges!)
    code_dir = ENC_ROOT / "code_lsr_experiments"
    c_docs = [json.loads(l) for l in (code_dir / "docs.jsonl").open(encoding="utf-8")]
    _, c_units, Z_code, _ = _load_enc_corpus(code_dir, list(range(len(c_docs))), dim=dim, pool_mode="mean")
    py_defs: dict[str, list[int]] = {}
    py_idxs = [i for i, d in enumerate(c_docs) if d["source"].endswith(".py")]
    for i in py_idxs:
        stem = Path(c_docs[i]["source"]).stem
        if len(stem) >= 6 and stem != "__init__":
            py_defs.setdefault(stem, []).append(i)
    code_pairs = []
    for i in py_idxs:
        for m in re.finditer(r"^\s*(?:from\s+[\w\.]+\s+import\s+([\w]+)|import\s+([\w\.]+))", c_units[i].text, re.M):
            sym = (m.group(1) or m.group(2) or "").split(".")[-1]
            if sym in py_defs and len(py_defs[sym]) == 1 and py_defs[sym][0] != i:
                code_pairs.append((i, py_defs[sym][0]))
    code_pairs = sorted(set(code_pairs))
    res_code = _eval_domain(Z_code, code_pairs)

    receipt = {
        "benchmark": "astra_wsp2_whitened_contrastive_metric",
        "dim": dim,
        "rank": 16,
        "fit_ms": round(fit_ms, 2),
        "train_triples": len(src_list),
        "musique_heldout_8192": res_musique,
        "code_zero_shot_transfer": res_code,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    out_p = ROOT / "atlas/benchmarks/results/wsp2_contrastive_metric_receipt.json"
    out_p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("\n=== ASTRA WSP #2: WHITENED CONTRASTIVE DIRECTED ROUTING METRIC RECEIPT ===")
    print(json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
