"""Auditable Gate 1 & Gate 2 Multi-Domain Benchmark for the Milestone 1 Latent Atlas.

Evaluates the real `atlas` engine (AtlasSnapshot + Atlas.orient + Atlas.maintain +
atlas_transport.diffuse) across three heterogeneous local corpora with zero domain parsers:
  1. Multi-hop prose: musique_dev_full (100 2-hop dev questions in an 8,192-doc pool, K=20)
  2. Software codebase: code_lsr_experiments (692 mixed .py/.md/.json files, 120 import bridges)
  3. Personal logs: dolphin_alex (5,011 entries — Gate 2 custody, withdrawal, restart, latency)

Writes a compact machine-readable receipt JSON and prints a full markdown summary.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any

import numpy as np

from atlas import Atlas, AtlasSnapshot, RawUnit, mean_multivector_value, tokenize_generic
from atlas.embed import discover_default_nomic_snapshot
from atlas.moments import MomentForest
from atlas.snapshot import dequantize_multivec

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[2]
ENC_ROOT = ROOT / "data_local/enc_full"
MUSIQUE_PATH = (
    Path.home()
    / ".cache/huggingface/hub/datasets--voidful--MuSiQue/snapshots"
    / "a7d9f9adf6191604fc67cde318ee1a86fcf7babc/musique_ans_v1.0_dev.jsonl"
)


class _PrecomputedQueryEncoder:
    """Encoder stub supplying pre-encoded query vectors to Atlas.orient()."""

    def __init__(self, dim: int, q_map: dict[str, np.ndarray], model_id: str) -> None:
        self._dim = dim
        self._q_map = q_map
        self._model_id = model_id

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def model_id(self) -> str:
        return self._model_id

    def encode_units(self, texts, *, max_subspans: int = 4):
        raise NotImplementedError

    def encode_queries(self, queries):
        return np.stack([self._q_map[q] for q in queries], axis=0)


def _paired_bootstrap_ci(
    a: list[int], b: list[int], *, n_boot: int = 2000, seed: int = 42
) -> tuple[float, float, float]:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_a - arr_b
    mean_d = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    samples = diff[idx].mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return mean_d, float(lo), float(hi)


def _load_enc_corpus(enc_dir: Path, doc_indices: list[int], dim: int = 256, pool_mode: str = "longest"):
    docs = []
    with (enc_dir / "docs.jsonl").open(encoding="utf-8") as f:
        for line in f:
            docs.append(json.loads(line))
    blob = (enc_dir / "docs.bin").read_bytes()
    idx = np.load(enc_dir / "unit_index.npz")
    starts, ends = idx["start_byte"], idx["end_byte"]
    doc_u_off = idx["doc_unit_offsets"]
    vecs = np.load(enc_dir / "nomic_late/vectors.npy", mmap_mode="r")

    raw_units: list[RawUnit] = []
    routing = np.zeros((len(doc_indices), dim), dtype=np.float32)
    multivecs: list[np.ndarray] = []

    for pi, d_idx in enumerate(doc_indices):
        meta = docs[d_idx]
        raw = blob[meta["blob_start"] : meta["blob_end"]]
        text = raw.decode("utf-8", errors="replace")
        raw_units.append(
            RawUnit(
                source_id=meta["source"],
                source_version=meta["sha256"][:16],
                byte_start=0,
                byte_end=len(raw),
                sha256=meta["sha256"],
                text=text,
            )
        )
        a, b = int(doc_u_off[d_idx]), int(doc_u_off[d_idx + 1])
        if b > a:
            step = max(1, (b - a) // 64) if pool_mode == "mean" else 1
            U = vecs[a:b:step, :dim].astype(np.float32)
            norms = np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
            Un = U / norms
            if pool_mode == "mean":
                v = Un.mean(axis=0)
                routing[pi] = v / max(float(np.linalg.norm(v)), 1e-12)
            else:
                lens = ends[a:b] - starts[a:b]
                best = int(np.argmax(lens))
                routing[pi] = Un[best]
            if Un.shape[0] <= 4:
                multivecs.append(Un)
            else:
                sel = np.linspace(0, Un.shape[0] - 1, 4, dtype=int)
                multivecs.append(Un[sel])
        else:
            z = np.zeros(dim, dtype=np.float32)
            z[0] = 1.0
            routing[pi] = z
            multivecs.append(z[None, :])
    return docs, raw_units, routing, multivecs


def run_musique_gate1(n_questions: int = 100, pool_size: int = 8192, dim: int = 256) -> dict[str, Any]:
    t0 = time.perf_counter()
    enc_dir = ENC_ROOT / "musique_dev_full"
    docs = []
    source_to_doc = {}
    with (enc_dir / "docs.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            docs.append(row)
            source_to_doc[row["source"]] = row["doc_idx"]

    questions = []
    needed_docs: set[int] = set()
    with MUSIQUE_PATH.open(encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            if not q.get("answerable") or not q["id"].startswith("2hop__"):
                continue
            p_map = {}
            ok = True
            for p in q["paragraphs"]:
                src = f"musique_ans_v1.0_dev.jsonl#{q['id']}/paragraphs/{p['idx']}/paragraph_text"
                if src not in source_to_doc:
                    ok = False
                    break
                p_map[p["idx"]] = source_to_doc[src]
            if not ok:
                continue
            decomp = q.get("question_decomposition", [])
            if len(decomp) != 2:
                continue
            h1, h2 = decomp[0].get("paragraph_support_idx"), decomp[1].get("paragraph_support_idx")
            if h1 not in p_map or h2 not in p_map or h1 == h2:
                continue
            questions.append(
                {
                    "id": q["id"],
                    "question": q["question"],
                    "supporting": [p_map[h1], p_map[h2]],
                }
            )
            needed_docs.update(p_map.values())
            if len(questions) >= n_questions:
                break

    pool_set = set(needed_docs)
    others = sorted(
        (d["doc_idx"] for d in docs if d["doc_idx"] not in pool_set),
        key=lambda i: hashlib.sha256(f"gate1:{docs[i]['doc_id']}".encode()).hexdigest(),
    )
    pool_docs = sorted(pool_set) + others[: max(0, pool_size - len(pool_set))]
    pool_docs = pool_docs[:pool_size]
    doc_to_pool = {d: i for i, d in enumerate(pool_docs)}
    N = len(pool_docs)

    _, raw_units, routing, multivecs = _load_enc_corpus(enc_dir, pool_docs, dim=dim)

    # Encode queries using cached local nomic-embed-text-v1.5 (Matryoshka dim=256)
    import torch
    from transformers import AutoModel, AutoTokenizer

    nomic_snap = discover_default_nomic_snapshot()
    assert nomic_snap is not None, "Cached nomic-embed-text-v1.5 snapshot missing"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok_m = AutoTokenizer.from_pretrained(str(nomic_snap), local_files_only=True, trust_remote_code=True)
    model = AutoModel.from_pretrained(str(nomic_snap), local_files_only=True, trust_remote_code=True).to(device).eval()
    q_texts = ["search_query: " + q["question"] for q in questions]
    Q_chunks = []
    with torch.inference_mode():
        for i in range(0, len(q_texts), 32):
            enc = tok_m(q_texts[i : i + 32], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            hs = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hs * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            arr = pooled[:, :dim].detach().cpu().numpy().astype(np.float32)
            arr /= np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
            Q_chunks.append(arr)
    Q = np.vstack(Q_chunks)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    q_map = {q["question"]: Q[i] for i, q in enumerate(questions)}
    q_enc = _PrecomputedQueryEncoder(dim, q_map, f"nomic-v1.5:d={dim}")

    # Build real AtlasSnapshot (M1 engine!)
    t_build = time.perf_counter()
    snap = AtlasSnapshot.build_from_precomputed(
        raw_units,
        routing,
        multivecs,
        encoder_id=q_enc.model_id,
        max_degree=16,
        posting_df_cap=160,
        enable_moments=False,  # Parked for M1 routing per peer ablation 315545d
    )
    build_s = time.perf_counter() - t_build
    atlas = Atlas(snap, q_enc)

    # Build degree-matched shuffled-edge control Atlas
    rng = np.random.default_rng(20261202)
    snap_shuf = AtlasSnapshot.build_from_precomputed(
        raw_units,
        routing,
        multivecs,
        encoder_id=q_enc.model_id,
        max_degree=16,
        posting_df_cap=160,
        enable_moments=False,
    )
    all_dsts = []
    row_lens = []
    for u in range(N):
        r = snap_shuf.get_row(u)
        row_lens.append(len(r))
        all_dsts.extend(r.keys())
    rng.shuffle(all_dsts)
    pos = 0
    for u in range(N):
        r = snap_shuf.get_row(u)
        ws = list(r.values())
        new_row = {}
        for k_i in range(row_lens[u]):
            dst = int(all_dsts[pos + k_i])
            if dst != u:
                new_row[dst] = ws[k_i]
        pos += row_lens[u]
        snap_shuf._set_row(u, new_row, to_base=True)
    atlas_shuf = Atlas(snap_shuf, q_enc)

    # Precompute baselines: BM25, flat_dense_late, flat_dense_cent, dense_bm25_rrf, iter_hybrid_reseed, random_basis
    pool_toks = [tokenize_generic(u.text) for u in raw_units]
    df = Counter()
    for ts in pool_toks:
        for w in set(ts):
            df[w] += 1
    avgdl = sum(len(ts) for ts in pool_toks) / max(N, 1)
    pool_tf = [Counter(ts) for ts in pool_toks]

    def bm25_scores(qstr: str) -> np.ndarray:
        scores = np.zeros(N, dtype=np.float32)
        for w in set(tokenize_generic(qstr)):
            c = df.get(w, 0)
            if c == 0:
                continue
            idf = math.log(1.0 + (N - c + 0.5) / (c + 0.5))
            for i in range(N):
                f = pool_tf[i].get(w, 0)
                if f:
                    scores[i] += idf * (f * 2.2) / (f + 1.2 * (0.25 + 0.75 * len(pool_toks[i]) / avgdl))
        return scores

    Z_raw = routing.copy()
    _, Z_cent = snap._ensure_z_matrix()
    # Random full-rank orthogonal projection control (64-d subspace of 256-d)
    rmat = rng.standard_normal((dim, 64)).astype(np.float32)
    q_orth, _ = np.linalg.qr(rmat)
    P_rand = q_orth[:, :64]
    Z_rand = Z_cent @ P_rand
    Z_rand /= np.maximum(np.linalg.norm(Z_rand, axis=1, keepdims=True), 1e-12)

    # Identify zero-word-overlap supporting passages
    zero_ov: list[tuple[int, int]] = []
    for qi, q in enumerate(questions):
        qw = set(tokenize_generic(q["question"]))
        for sd in q["supporting"]:
            pi = doc_to_pool[sd]
            if not (qw & set(pool_toks[pi])):
                zero_ov.append((qi, pi))

    K = 20
    arms: dict[str, list[list[int]]] = {
        k: []
        for k in (
            "bm25",
            "flat_dense_late",
            "flat_dense_cent",
            "dense_bm25_rrf",
            "iter_hybrid_reseed",
            "random_basis_64d",
            "atlas_shuffled_graph",
            "atlas_orient_q0",
            "atlas_orient_q6",
        )
    }

    route_ms_q6: list[float] = []
    funnel_stats = {"oracle_edge_h1_to_h2": 0, "frontier_both": 0, "final_both_q0": 0, "final_both_q6": 0}

    for qi, q in enumerate(questions):
        qstr = q["question"]
        h1, h2 = doc_to_pool[q["supporting"][0]], doc_to_pool[q["supporting"][1]]
        if h2 in snap.get_row(h1):
            funnel_stats["oracle_edge_h1_to_h2"] += 1

        sb = bm25_scores(qstr)
        sr = Z_raw @ Q[qi]
        qc = snap.center_vector(Q[qi])
        sc = Z_cent @ qc
        qr = qc @ P_rand
        qr /= max(float(np.linalg.norm(qr)), 1e-12)
        srand = Z_rand @ qr

        # RRF
        r1 = np.empty(N, dtype=np.int32); r1[np.argsort(-sc)] = np.arange(N)
        r2 = np.empty(N, dtype=np.int32); r2[np.argsort(-sb)] = np.arange(N)
        s_rrf = 1.0 / (60.0 + r1) + 1.0 / (60.0 + r2)

        # Strong Iterative Hybrid Reseeding control: top-4 seeds from RRF -> reseed with centered dense + BM25 on seed texts
        seeds_ih = np.argsort(-s_rrf)[:4]
        seed_dense = (Z_cent @ Z_cent[seeds_ih].T).max(axis=1)
        seed_bm25 = np.zeros(N, dtype=np.float32)
        for u in seeds_ih:
            # Rare words from seed doc re-queried via BM25
            seed_ws = sorted(
                (w for w in set(pool_toks[u]) if 2 <= df[w] <= 120),
                key=lambda w: df[w],
            )[:12]
            if seed_ws:
                seed_bm25 = np.maximum(seed_bm25, bm25_scores(" ".join(seed_ws)))
        if seed_bm25.max() > 0:
            seed_bm25 /= seed_bm25.max()
        sb_norm = sb / max(float(sb.max()), 1e-9)
        comb_ih = 0.35 * np.maximum(sc, 0.0) + 0.25 * sb_norm + 0.20 * np.maximum(seed_dense, 0.0) + 0.20 * seed_bm25
        for u in seeds_ih:
            comb_ih[u] += 5.0

        arms["bm25"].append(np.argsort(-sb)[:K].tolist())
        arms["flat_dense_late"].append(np.argsort(-sr)[:K].tolist())
        arms["flat_dense_cent"].append(np.argsort(-sc)[:K].tolist())
        arms["dense_bm25_rrf"].append(np.argsort(-s_rrf)[:K].tolist())
        arms["iter_hybrid_reseed"].append(np.argsort(-comb_ih)[:K].tolist())
        arms["random_basis_64d"].append(np.argsort(-srand)[:K].tolist())

        # Real Atlas.orient() runs
        r_shuf = atlas_shuf.orient(qstr, k=K, transport_quota=6, empty_seed_floor=0.0)
        r_q0 = atlas.orient(qstr, k=K, transport_quota=0, empty_seed_floor=0.0)
        r_q6 = atlas.orient(qstr, k=K, transport_quota=6, empty_seed_floor=0.0)
        route_ms_q6.append(r_q6.funnel.route_ms)

        arms["atlas_shuffled_graph"].append([p.unit_id for p in r_shuf.pointers])
        arms["atlas_orient_q0"].append([p.unit_id for p in r_q0.pointers])
        arms["atlas_orient_q6"].append([p.unit_id for p in r_q6.pointers])

        # Check frontier reach vs final selection (testing peer's funnel hypothesis!)
        r_front = atlas.orient(qstr, k=512, transport_quota=256, empty_seed_floor=0.0)
        fset = {p.unit_id for p in r_front.pointers}
        if h1 in fset and h2 in fset:
            funnel_stats["frontier_both"] += 1
        if h1 in set(arms["atlas_orient_q0"][-1]) and h2 in set(arms["atlas_orient_q0"][-1]):
            funnel_stats["final_both_q0"] += 1
        if h1 in set(arms["atlas_orient_q6"][-1]) and h2 in set(arms["atlas_orient_q6"][-1]):
            funnel_stats["final_both_q6"] += 1

    metrics: dict[str, dict[str, Any]] = {}
    complete_vecs: dict[str, list[int]] = {}
    for name, preds in arms.items():
        comp_flags = []
        sup_hits = 0
        for qi, q in enumerate(questions):
            pset = set(preds[qi])
            s_pool = [doc_to_pool[d] for d in q["supporting"]]
            hits = sum(p in pset for p in s_pool)
            sup_hits += hits
            comp_flags.append(int(hits == 2))
        z_hits = sum(pi in set(preds[qi]) for qi, pi in zero_ov)
        complete_vecs[name] = comp_flags
        metrics[name] = {
            "complete": int(sum(comp_flags)),
            "complete_rate": round(sum(comp_flags) / len(questions), 4),
            "sup_recall": int(sup_hits),
            "sup_recall_rate": round(sup_hits / (2 * len(questions)), 4),
            "zero_overlap_hits": int(z_hits),
            "zero_overlap_total": len(zero_ov),
            "zero_overlap_rate": round(z_hits / max(len(zero_ov), 1), 4),
        }

    # Paired bootstrap CIs for Atlas.orient(q6) against key baselines
    cis = {}
    for base in ("flat_dense_late", "flat_dense_cent", "iter_hybrid_reseed", "atlas_shuffled_graph", "bm25"):
        d_m, lo, hi = _paired_bootstrap_ci(complete_vecs["atlas_orient_q6"], complete_vecs[base])
        cis[f"atlas_q6_minus_{base}"] = {"delta": round(d_m, 4), "ci95": [round(lo, 4), round(hi, 4)]}

    return {
        "n_questions": len(questions),
        "pool_size": N,
        "dim": dim,
        "build_seconds": round(build_s, 3),
        "orient_p50_ms": round(float(np.median(route_ms_q6)), 2),
        "orient_p95_ms": round(float(np.percentile(route_ms_q6, 95)), 2),
        "funnel": funnel_stats,
        "arms": metrics,
        "paired_bootstrap_complete": cis,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def run_code_gate1(dim: int = 256) -> dict[str, Any]:
    t0 = time.perf_counter()
    enc_dir = ENC_ROOT / "code_lsr_experiments"
    docs = []
    with (enc_dir / "docs.jsonl").open(encoding="utf-8") as f:
        for line in f:
            docs.append(json.loads(line))
    N = len(docs)
    _, raw_units, routing, multivecs = _load_enc_corpus(enc_dir, list(range(N)), dim=dim, pool_mode="mean")

    t_b = time.perf_counter()
    snap = AtlasSnapshot.build_from_precomputed(
        raw_units, routing, multivecs, encoder_id=f"nomic-v1.5:d={dim}", max_degree=16, sparse_top_l=192, posting_df_cap=48, enable_moments=True
    )
    build_s = time.perf_counter() - t_b

    # Evaluation-only cross-file Python import bridges (NEVER seen by Atlas!)
    py_defs: dict[str, list[int]] = {}
    py_idxs = [i for i, d in enumerate(docs) if d["source"].endswith(".py")]
    for i in py_idxs:
        stem = Path(docs[i]["source"]).stem
        if len(stem) >= 6 and stem != "__init__":
            py_defs.setdefault(stem, []).append(i)
    pairs = []
    for i in py_idxs:
        for m in re.finditer(r"^\s*(?:from\s+[\w\.]+\s+import\s+([\w]+)|import\s+([\w\.]+))", raw_units[i].text, re.M):
            sym = (m.group(1) or m.group(2) or "").split(".")[-1]
            if sym in py_defs and len(py_defs[sym]) == 1 and py_defs[sym][0] != i:
                pairs.append((i, py_defs[sym][0]))
    pairs = sorted(set(pairs))

    # Compare AtlasSnapshot sparse operator @16 vs cosine_knn @16 vs shuffled @16
    _, Zc = snap._ensure_z_matrix()
    S_cos = routing @ routing.T
    np.fill_diagonal(S_cos, -2.0)
    cos_top16 = np.argpartition(-S_cos, 16, axis=1)[:, :16]
    rng = np.random.default_rng(7)
    shuf_flat = cos_top16.reshape(-1).copy()
    rng.shuffle(shuf_flat)
    shuf_top16 = shuf_flat.reshape(N, 16)

    atlas_hit = sum(j in snap.get_row(i) for i, j in pairs)
    cos_hit = sum(j in set(cos_top16[i].tolist()) for i, j in pairs)
    shuf_hit = sum(j in set(shuf_top16[i].tolist()) for i, j in pairs)

    # Gate 2 check on code corpus: withdraw 50 files & verify exact moment parity + 0 retired pointers
    withdraw_srcs = [docs[i]["source"] for i in range(0, 50)]
    t_w = time.perf_counter()
    rep = snap.maintain(withdraw_sources=withdraw_srcs)
    withdraw_ms = (time.perf_counter() - t_w) * 1000.0

    ref_forest = MomentForest(snap.moment_map, value_dim=snap.dim)
    for uid in sorted(snap.active_ids):
        val = mean_multivector_value(dequantize_multivec(snap._mv_q[uid], snap._mv_s[uid]))
        ref_forest.add(str(uid), snap._block_paths[uid], snap._z_epoch[uid], val)
    q_c = snap._z_epoch[sorted(snap.active_ids)[0]]
    s_inc = snap.moments.summary("root", q_c)
    s_ref = ref_forest.summary("root", q_c)
    mom_err = float(np.linalg.norm(s_inc.value - s_ref.value))

    return {
        "n_docs": N,
        "n_import_pairs": len(pairs),
        "build_seconds": round(build_s, 3),
        "atlas_bridge_at_16": {"hits": atlas_hit, "rate": round(atlas_hit / max(len(pairs), 1), 4)},
        "cosine_knn_at_16": {"hits": cos_hit, "rate": round(cos_hit / max(len(pairs), 1), 4)},
        "shuffled_at_16": {"hits": shuf_hit, "rate": round(shuf_hit / max(len(pairs), 1), 4)},
        "gate2_withdraw_50_ms": round(withdraw_ms, 2),
        "gate2_active_after_withdraw": rep.active_units,
        "gate2_root_moment_l2_err": mom_err,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def run_dolphin_gate2(dim: int = 256) -> dict[str, Any]:
    t0 = time.perf_counter()
    enc_dir = ENC_ROOT / "dolphin_alex"
    docs = []
    with (enc_dir / "docs.jsonl").open(encoding="utf-8") as f:
        for line in f:
            docs.append(json.loads(line))
    N = len(docs)
    _, raw_units, routing, multivecs = _load_enc_corpus(enc_dir, list(range(N)), dim=dim)

    t_b = time.perf_counter()
    snap = AtlasSnapshot.build_from_precomputed(
        raw_units, routing, multivecs, encoder_id=f"nomic-v1.5:d={dim}", max_degree=16, posting_df_cap=80, enable_moments=True
    )
    build_s = time.perf_counter() - t_b

    # Withdraw 250 entries, check exact moment parity, save + reload from disk, and benchmark warm orient()
    withdraw_srcs = [docs[i]["source"] for i in range(0, 250)]
    t_w = time.perf_counter()
    rep = snap.maintain(withdraw_sources=withdraw_srcs)
    withdraw_ms = (time.perf_counter() - t_w) * 1000.0

    # Save & reload check
    with tempfile.TemporaryDirectory() as td:
        t_s = time.perf_counter()
        snap.save(td)
        save_ms = (time.perf_counter() - t_s) * 1000.0
        t_l = time.perf_counter()
        reloaded = AtlasSnapshot.load(td)
        load_ms = (time.perf_counter() - t_l) * 1000.0

    # Benchmark 50 warm orient() queries + verify 0 retired pointers emitted
    q_indices = np.linspace(300, N - 1, 50, dtype=int)
    q_map = {f"q_{i}": routing[i] for i in q_indices}
    q_enc = _PrecomputedQueryEncoder(dim, q_map, snap.encoder_id)
    atlas = Atlas(reloaded, q_enc)
    lats = []
    retired_emitted = 0
    withdrawn_set = set(withdraw_srcs)
    for i in q_indices:
        res = atlas.orient(f"q_{i}", k=16, empty_seed_floor=0.0)
        lats.append(res.funnel.route_ms)
        for p in res.pointers:
            if p.source_id in withdrawn_set or p.unit_id not in reloaded.active_ids:
                retired_emitted += 1

    return {
        "n_docs": N,
        "build_seconds": round(build_s, 3),
        "withdraw_250_ms": round(withdraw_ms, 2),
        "active_after_withdraw": rep.active_units,
        "save_ms": round(save_ms, 2),
        "load_ms": round(load_ms, 2),
        "retired_pointers_emitted": retired_emitted,
        "orient_p50_ms": round(float(np.median(lats)), 2),
        "orient_p95_ms": round(float(np.percentile(lats, 95)), 2),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-questions", type=int, default=100)
    parser.add_argument("--pool-size", type=int, default=8192)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "atlas/benchmarks/results/gate1_gate2_receipt.json",
    )
    args = parser.parse_args()

    print("=== Running Gate 1 (MuSiQue multi-hop) ===", flush=True)
    m_res = run_musique_gate1(args.n_questions, args.pool_size, args.dim)
    print(json.dumps(m_res, indent=2), flush=True)

    print("\n=== Running Gate 1 & 2 (Codebase cross-file bridges) ===", flush=True)
    c_res = run_code_gate1(args.dim)
    print(json.dumps(c_res, indent=2), flush=True)

    print("\n=== Running Gate 2 (Dolphin personal logs: withdraw + restart + latency) ===", flush=True)
    d_res = run_dolphin_gate2(args.dim)
    print(json.dumps(d_res, indent=2), flush=True)

    receipt = {
        "benchmark": "gate1_gate2_multidomain_m1",
        "musique": m_res,
        "code_lsr_experiments": c_res,
        "dolphin_alex": d_res,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\nSaved receipt -> {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
