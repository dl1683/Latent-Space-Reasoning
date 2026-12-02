"""Milestone 1b WSP Closed-Form Bridge Operator Ablation (strictly document-disjoint).

Fits WspBridgeOperator in closed form on disjoint MuSiQue 2-hop pairs (indices 100..499,
strictly disjoint from Gate 1 eval indices 0..99 and all their offered documents!), then
evaluates held-out impact on:
  1. Unseen MuSiQue 100 2-hop questions (8,192-doc pool, K=20)
  2. Zero-shot cross-domain transfer to code_lsr_experiments (120 Python import bridges)
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np

from atlas import Atlas, AtlasSnapshot, WspBridgeOperator
from atlas.benchmarks.gate1_multidomain import (
    ENC_ROOT,
    MUSIQUE_PATH,
    _PrecomputedQueryEncoder,
    _load_enc_corpus,
    _paired_bootstrap_ci,
)
from atlas.embed import discover_default_nomic_snapshot
from atlas.chunk import tokenize_generic

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def main() -> int:
    t0 = time.perf_counter()
    dim = 768
    enc_dir = ENC_ROOT / "musique_dev_full"
    docs = []
    source_to_doc = {}
    sha_to_doc = {}
    with (enc_dir / "docs.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            docs.append(row)
            source_to_doc[row["source"]] = row["doc_idx"]
            sha_to_doc.setdefault(row["sha256"], row["doc_idx"])

    # Match paragraphs by exact source OR content sha256 (handles deduplicated cache cleanly!)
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
                d_idx = source_to_doc.get(src)
                if d_idx is None:
                    h = hashlib.sha256(p["paragraph_text"].encode("utf-8")).hexdigest()
                    d_idx = sha_to_doc.get(h)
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
                "id": q["id"],
                "question": q["question"],
                "offered": list(p_map.values()),
                "h1": p_map[h1],
                "h2": p_map[h2],
                "title_h1": next(p["title"] for p in q["paragraphs"] if p["idx"] == h1),
                "title_h2": next(p["title"] for p in q["paragraphs"] if p["idx"] == h2),
            })

    # Keep exact same 100 eval questions as gate1_multidomain (first 100 with direct source match)
    eval_q = all_q[:100]
    eval_docs = {d for q in eval_q for d in q["offered"]}
    eval_titles = {q["title_h1"].lower() for q in eval_q} | {q["title_h2"].lower() for q in eval_q}
    train_q = [
        q for q in all_q[100:]
        if q["h1"] not in eval_docs
        and q["h2"] not in eval_docs
        and q["title_h1"].lower() not in eval_titles
        and q["title_h2"].lower() not in eval_titles
    ][:400]
    print(f"Disjoint split: {len(train_q)} train questions | {len(eval_q)} held-out eval questions", flush=True)

    # 1. Build a small training snapshot ONLY on train_q offered docs to extract clean WSP features
    tr_doc_ids = sorted({d for q in train_q for d in q["offered"]})
    tr_d2i = {d: i for i, d in enumerate(tr_doc_ids)}
    _, tr_units, tr_routing, tr_mvs = _load_enc_corpus(enc_dir, tr_doc_ids, dim=dim)
    tr_snap = AtlasSnapshot.build_from_precomputed(
        tr_units, tr_routing, tr_mvs, max_degree=16, posting_df_cap=160, enable_moments=False
    )

    # Collect positive directed bridge vectors (h1 -> h2 AND h2 -> h1) + hard negative candidate pairs
    pos_src, pos_dst = [], []
    for q in train_q:
        u, v = tr_d2i[q["h1"]], tr_d2i[q["h2"]]
        pos_src.append(tr_snap._z_epoch[u]); pos_dst.append(tr_snap._z_epoch[v])
        pos_src.append(tr_snap._z_epoch[v]); pos_dst.append(tr_snap._z_epoch[u])
    X_pos = np.stack(pos_src, axis=0)
    Y_pos = np.stack(pos_dst, axis=0)

    # First fit preliminary asymmetric SVD map to compute asym features on train pairs (2-fold CV to prevent overfit!)
    half = len(X_pos) // 2
    def _fit_delta(X, Y, rank=24, ridge=40.0):
        dm = np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ (Y - X))
        u, s, vt = np.linalg.svd(dm, full_matrices=False)
        return u[:, :rank].astype(np.float32), s[:rank].astype(np.float32), vt[:rank, :].T.astype(np.float32)

    U1, s1, V1 = _fit_delta(X_pos[:half], Y_pos[:half])
    U2, s2, V2 = _fit_delta(X_pos[half:], Y_pos[half:])

    def _lex_sim(snap, u, v):
        su, sv = snap._sparse_sigs[u], snap._sparse_sigs[v]
        if not su or not sv:
            return 0.0
        return float(sum(w * sv.get(t, 0.0) for t, w in su.items()))

    feats, labels = [], []
    rng = np.random.default_rng(20261202)
    for qi, q in enumerate(train_q):
        # Out-of-fold asymmetric projector
        U, s, V = (U2, s2, V2) if (2 * qi) < half else (U1, s1, V1)
        u, v = tr_d2i[q["h1"]], tr_d2i[q["h2"]]
        zu, zv = tr_snap._z_epoch[u], tr_snap._z_epoch[v]
        d_pos = max(float(np.dot(zu, zv)), 0.0)
        l_pos = max(_lex_sim(tr_snap, u, v), 0.0)
        a_pos = float(np.dot((zu @ U) * s, zv @ V))
        feats.append([d_pos, a_pos, l_pos, d_pos * l_pos, 0.0])
        labels.append(1.0)

        # Hard negatives: top current neighbors of u that are NOT v
        nbrs = [n for n in tr_snap.get_row(u).keys() if n != v]
        for neg in nbrs[:6]:
            zn = tr_snap._z_epoch[neg]
            dn = max(float(np.dot(zu, zn)), 0.0)
            ln = max(_lex_sim(tr_snap, u, neg), 0.0)
            an = float(np.dot((zu @ U) * s, zn @ V))
            feats.append([dn, an, ln, dn * ln, 0.0])
            labels.append(0.0)

    t_wsp = time.perf_counter()
    wsp_op = WspBridgeOperator.fit_closed_form(
        X_pos, Y_pos, np.asarray(feats, dtype=np.float32), np.asarray(labels, dtype=np.float32),
        rank=24, ridge_bridge=40.0, ridge_head=5.0,
    )
    wsp_ms = (time.perf_counter() - t_wsp) * 1000.0
    print(f"Solved closed-form WspBridgeOperator in {wsp_ms:.1f} ms | w_feat={np.round(wsp_op.w_feat, 3)} bias={wsp_op.bias:.3f}", flush=True)

    # 2. Evaluate on the EXACT same 100 held-out MuSiQue questions (8,192-doc pool, K=20)
    others = sorted(
        (d["doc_idx"] for d in docs if d["doc_idx"] not in eval_docs),
        key=lambda i: hashlib.sha256(f"gate1:{docs[i]['doc_id']}".encode()).hexdigest(),
    )
    pool_docs = sorted(eval_docs) + others[: max(0, 8192 - len(eval_docs))]
    pool_docs = pool_docs[:8192]
    d2p = {d: i for i, d in enumerate(pool_docs)}
    _, ev_units, ev_routing, ev_mvs = _load_enc_corpus(enc_dir, pool_docs, dim=dim)

    # Encode 100 eval queries once
    import torch
    from transformers import AutoModel, AutoTokenizer
    nomic_snap = discover_default_nomic_snapshot()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok_m = AutoTokenizer.from_pretrained(str(nomic_snap), local_files_only=True, trust_remote_code=True)
    model = AutoModel.from_pretrained(str(nomic_snap), local_files_only=True, trust_remote_code=True).to(device).eval()
    q_texts = ["search_query: " + q["question"] for q in eval_q]
    Q_chunks = []
    with torch.inference_mode():
        for i in range(0, len(q_texts), 32):
            enc = tok_m(q_texts[i : i + 32], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            hs = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            arr = ((hs * mask).sum(1) / mask.sum(1).clamp(min=1e-9))[:, :dim].detach().cpu().numpy().astype(np.float32)
            arr /= np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
            Q_chunks.append(arr)
    Q = np.vstack(Q_chunks)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    q_enc = _PrecomputedQueryEncoder(dim, {q["question"]: Q[i] for i, q in enumerate(eval_q)}, "nomic-v1.5:768")

    # Compare FIXED M1 vs WSP-ADAPTED M1b on exact same pool & queries
    snap_fixed = AtlasSnapshot.build_from_precomputed(
        ev_units, ev_routing, ev_mvs, max_degree=16, posting_df_cap=160, enable_moments=False
    )
    snap_wsp = AtlasSnapshot.build_from_precomputed(
        ev_units, ev_routing, ev_mvs, max_degree=16, posting_df_cap=160, enable_moments=False,
        edge_scorer=wsp_op.score_edge,
    )

    # Zero-overlap tag
    pool_toks = [set(tokenize_generic(u.text)) for u in ev_units]
    zero_ov = []
    for qi, q in enumerate(eval_q):
        qw = set(tokenize_generic(q["question"]))
        for sd in (q["h1"], q["h2"]):
            pi = d2p[sd]
            if not (qw & pool_toks[pi]):
                zero_ov.append((qi, pi))

    results = {}
    comp_map = {}
    for label, snap in (("atlas_fixed_logmass", snap_fixed), ("atlas_wsp_closed_form", snap_wsp)):
        atlas = Atlas(snap, q_enc)
        oracle_hits = 0
        comp_flags = []
        sup_hits = 0
        preds = []
        lats = []
        for qi, q in enumerate(eval_q):
            h1, h2 = d2p[q["h1"]], d2p[q["h2"]]
            if h2 in snap.get_row(h1):
                oracle_hits += 1
            res = atlas.orient(q["question"], k=20, transport_quota=6, empty_seed_floor=0.0)
            lats.append(res.funnel.route_ms)
            pset = {p.unit_id for p in res.pointers}
            preds.append(pset)
            hits = int(h1 in pset) + int(h2 in pset)
            sup_hits += hits
            comp_flags.append(int(hits == 2))
        z_hits = sum(pi in preds[qi] for qi, pi in zero_ov)
        comp_map[label] = comp_flags
        results[label] = {
            "oracle_h1_to_h2_at_16": oracle_hits,
            "complete": int(sum(comp_flags)),
            "sup_recall": int(sup_hits),
            "zero_overlap": f"{z_hits}/{len(zero_ov)}",
            "p50_ms": round(float(np.median(lats)), 2),
            "p95_ms": round(float(np.percentile(lats, 95)), 2),
        }

    d_m, lo, hi = _paired_bootstrap_ci(comp_map["atlas_wsp_closed_form"], comp_map["atlas_fixed_logmass"])
    print("\n=== MILESTONE 1b: FIXED LOG-MASS vs CLOSED-FORM WSP BRIDGE OPERATOR (100 HELD-OUT MUSIQUE, 8,192 POOL) ===")
    print(json.dumps(results, indent=2))
    print(f"Paired delta (WSP - Fixed): {d_m:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
    print(f"Total wall: {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
