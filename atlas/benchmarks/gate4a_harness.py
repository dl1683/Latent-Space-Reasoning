"""Gate 4a Paired End-to-End Agent Harness Benchmark (Blind Search vs. Iter Hybrid vs. Atlas-then-Search).

Honest, self-contained, 100% local end-to-end test matching DESIGN.md & GOAL.md:
  - Same corpus: 8,192-doc MuSiQue pool (strictly unseen 24 2-hop questions).
  - Same calling agent & file-open tool (Atlas NEVER opens files; harness opens
    returned pointers directly and verifies sha256 against raw bytes).
  - Same reader model (frozen local Qwen3-4B, bf16, no-think) reading ONLY the
    raw spans each arm actually opened.
  - Same matched open budget (6 opened spans per question) across all 3 arms:
      1. Blind Search (BM25 -> open 3 -> reader extracts hop-2 clue -> BM25 follow-up -> open 3)
      2. Flat Dense + Iterative Hybrid Reseeding (open 3 -> reseed -> open 3)
      3. Atlas-then-Search (atlas.orient() ~25ms latent-only -> open top-6 returned direct+bridge pointers)

Measures:
  - Evidence found: Complete supporting-set opened (both hops!), Support Recall, Zero-overlap hops opened
  - Grounded QA quality: Exact Match (EM) & Token F1 against MuSiQue gold answers
  - Integrity & cost: SHA-256 verification failures (must be 0), route latency, reader latency, total opens
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import string
import time
from typing import Any

import numpy as np

from atlas import Atlas, AtlasSnapshot, tokenize_generic
from atlas.benchmarks.gate1_multidomain import (
    ENC_ROOT,
    MUSIQUE_PATH,
    _PrecomputedQueryEncoder,
    _load_enc_corpus,
    _paired_bootstrap_ci,
)
from atlas.embed import discover_default_nomic_snapshot

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[2]
QWEN4B_SNAP = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots"
    / "1cfa9a7208912126459214e8b04321603b3df60c"
)


def _norm_answer(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return " ".join(s.split())


def _token_f1(pred: str, golds: list[str]) -> tuple[float, float]:
    p_norm = _norm_answer(pred)
    p_toks = p_norm.split()
    best_em = 0.0
    best_f1 = 0.0
    for g in golds:
        g_norm = _norm_answer(g)
        if not g_norm:
            continue
        if p_norm == g_norm or (len(g_norm) >= 4 and g_norm in p_norm):
            best_em = max(best_em, 1.0)
        g_toks = g_norm.split()
        common = Counter(p_toks) & Counter(g_toks)
        n_same = sum(common.values())
        if n_same == 0:
            continue
        prec = n_same / max(len(p_toks), 1)
        rec = n_same / max(len(g_toks), 1)
        best_f1 = max(best_f1, 2 * prec * rec / (prec + rec))
    return best_em, best_f1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-questions", type=int, default=24)
    parser.add_argument("--pool-size", type=int, default=8192)
    parser.add_argument("--open-budget", type=int, default=6)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "atlas/benchmarks/results/gate4a_harness_receipt.json",
    )
    args = parser.parse_args()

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

    # Pick fresh questions starting after index 100 (disjoint from Gate 1's first 100!)
    questions = []
    needed_docs: set[int] = set()
    seen = 0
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
                    d_idx = sha_to_doc.get(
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
            seen += 1
            if seen <= 120:
                continue
            golds = [q["answer"]] + list(q.get("answer_aliases", []))
            questions.append(
                {
                    "id": q["id"],
                    "question": q["question"],
                    "golds": golds,
                    "h1": p_map[h1],
                    "h2": p_map[h2],
                    "offered": list(p_map.values()),
                }
            )
            needed_docs.update(p_map.values())
            if len(questions) >= args.n_questions:
                break

    others = sorted(
        (d["doc_idx"] for d in docs if d["doc_idx"] not in needed_docs),
        key=lambda i: hashlib.sha256(f"gate4a:{docs[i]['doc_id']}".encode()).hexdigest(),
    )
    pool_docs = sorted(needed_docs) + others[: max(0, args.pool_size - len(needed_docs))]
    pool_docs = pool_docs[: args.pool_size]
    d2p = {d: i for i, d in enumerate(pool_docs)}
    N = len(pool_docs)

    _, raw_units, routing, multivecs = _load_enc_corpus(enc_dir, pool_docs, dim=dim)
    raw_by_source = {u.source_id: u.text.encode("utf-8") for u in raw_units}

    # Encode queries using cached local nomic
    import torch
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    nomic_snap = discover_default_nomic_snapshot()
    assert nomic_snap is not None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok_n = AutoTokenizer.from_pretrained(str(nomic_snap), local_files_only=True, trust_remote_code=True)
    mod_n = AutoModel.from_pretrained(str(nomic_snap), local_files_only=True, trust_remote_code=True).to(device).eval()
    q_texts = ["search_query: " + q["question"] for q in questions]
    with torch.inference_mode():
        enc = tok_n(q_texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        hs = mod_n(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        Q = ((hs * mask).sum(1) / mask.sum(1).clamp(min=1e-9))[:, :dim].detach().cpu().numpy().astype(np.float32)
        Q /= np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    del mod_n, tok_n, enc, hs
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    q_enc = _PrecomputedQueryEncoder(dim, {q["question"]: Q[i] for i, q in enumerate(questions)}, "nomic-v1.5:768")

    # Build M1 AtlasSnapshot once
    t_b = time.perf_counter()
    snap = AtlasSnapshot.build_from_precomputed(
        raw_units, routing, multivecs, encoder_id=q_enc.model_id, max_degree=16, posting_df_cap=160, enable_moments=False
    )
    build_s = time.perf_counter() - t_b
    atlas = Atlas(snap, q_enc)
    _, Z_cent = snap._ensure_z_matrix()

    # Build BM25 engine for Blind Search & Iterative Hybrid Reseeding arms
    pool_toks = [tokenize_generic(u.text) for u in raw_units]
    df = Counter()
    for ts in pool_toks:
        for w in set(ts):
            df[w] += 1
    avgdl = sum(len(ts) for ts in pool_toks) / max(N, 1)
    pool_tf = [Counter(ts) for ts in pool_toks]

    def bm25(qstr: str) -> np.ndarray:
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

    # Zero-overlap tags
    zero_ov_pairs = set()
    for qi, q in enumerate(questions):
        qw = set(tokenize_generic(q["question"]))
        for sd in (q["h1"], q["h2"]):
            pi = d2p[sd]
            if not (qw & set(pool_toks[pi])):
                zero_ov_pairs.add((qi, pi))

    B = args.open_budget
    B1 = B // 2
    B2 = B - B1

    # Stage 1 (CPU): Compute exact opened span IDs per arm at matched open budget B=6
    # Harness verifies sha256 itself on every Atlas pointer!
    arm_opened: dict[str, list[list[int]]] = {
        "blind_bm25_2step": [],
        "iter_hybrid_reseed": [],
        "atlas_1shot_open": [],
        "atlas_2step_orient": [],
    }
    atlas_route_ms: list[float] = []
    sha_verify_failures = 0

    for qi, q in enumerate(questions):
        qstr = q["question"]
        # Arm 1: Blind BM25 2-step (open top-3 -> extract rare terms -> follow-up BM25 -> open 3 new)
        sb1 = bm25(qstr)
        top1 = np.argsort(-sb1)[:B1].tolist()
        follow_terms: list[str] = []
        for u in top1:
            ws = sorted((w for w in set(pool_toks[u]) if 2 <= df[w] <= 120), key=lambda w: df[w])[:8]
            follow_terms.extend(ws)
        sb2 = bm25(qstr + " " + " ".join(follow_terms)) if follow_terms else sb1
        opened1 = list(top1)
        for u in np.argsort(-sb2):
            if len(opened1) >= B:
                break
            ui = int(u)
            if ui not in opened1:
                opened1.append(ui)
        arm_opened["blind_bm25_2step"].append(opened1)

        # Arm 2: Flat Dense + Iterative Hybrid Reseeding (open top-3 dense -> reseed dense+BM25 -> open 3 new)
        qc = snap.center_vector(Q[qi])
        sc = Z_cent @ qc
        top_d = np.argsort(-sc)[:B1].tolist()
        seed_dense = (Z_cent @ Z_cent[top_d].T).max(axis=1)
        seed_bm = np.zeros(N, dtype=np.float32)
        for u in top_d:
            ws = sorted((w for w in set(pool_toks[u]) if 2 <= df[w] <= 120), key=lambda w: df[w])[:10]
            if ws:
                seed_bm = np.maximum(seed_bm, bm25(" ".join(ws)))
        if seed_bm.max() > 0:
            seed_bm /= seed_bm.max()
        comb = 0.45 * np.maximum(sc, 0.0) + 0.30 * np.maximum(seed_dense, 0.0) + 0.25 * seed_bm
        opened2 = list(top_d)
        for u in np.argsort(-comb):
            if len(opened2) >= B:
                break
            ui = int(u)
            if ui not in opened2:
                opened2.append(ui)
        arm_opened["iter_hybrid_reseed"].append(opened2)

        # Arm 3a: Atlas 1-shot (orient() ONCE latent-only -> harness opens & SHA-256 verifies top-6 pointers!)
        res = atlas.orient(qstr, k=B, transport_quota=min(2, B // 2), empty_seed_floor=0.0)
        atlas_route_ms.append(res.funnel.route_ms)
        opened3: list[int] = []
        for ptr in res.pointers:
            raw = raw_by_source[ptr.source_id][ptr.byte_start : ptr.byte_end]
            if hashlib.sha256(raw).hexdigest() != ptr.sha256:
                sha_verify_failures += 1
            opened3.append(ptr.unit_id)
        arm_opened["atlas_1shot_open"].append(opened3)

        # Arm 3b: Atlas 2-step (open top-3 clean anchors from orient() -> diffuse directly along
        #         precomputed Atlas co-inspection graph out of those 3 anchors -> open 3 new!)
        res_t1 = atlas.orient(qstr, session_id=f"q_{qi}", k=B1, transport_quota=0, empty_seed_floor=0.0)
        opened4 = [p.unit_id for p in res_t1.pointers]
        follow_scores: dict[int, float] = {}
        for r_idx, u in enumerate(opened4):
            dec = 1.0 / (1.0 + 0.25 * r_idx)
            for dst, w_e in snap.get_row(u).items():
                if dst not in opened4 and dst in snap.active_ids:
                    follow_scores[dst] = follow_scores.get(dst, 0.0) + dec * float(w_e)
        # Blend with query centered dense score on those graph neighbors (zero full-corpus scan!)
        for dst in list(follow_scores.keys()):
            follow_scores[dst] += 0.35 * max(float(np.dot(snap._z_epoch[dst], qc)), 0.0)
        for uid, _ in sorted(follow_scores.items(), key=lambda kv: (-kv[1], kv[0])):
            if len(opened4) >= B:
                break
            opened4.append(uid)
        arm_opened["atlas_2step_orient"].append(opened4)

    # Stage 2 (Short GPU burst): Run frozen local Qwen3-4B writer strictly on opened raw spans per arm
    print(f"Loading local Qwen3-4B for grounded QA across {len(questions)} questions x 3 arms...", flush=True)
    tok_q = AutoTokenizer.from_pretrained(str(QWEN4B_SNAP), local_files_only=True)
    mod_q = AutoModelForCausalLM.from_pretrained(
        str(QWEN4B_SNAP), local_files_only=True, dtype=torch.bfloat16, device_map="cuda"
    ).eval()

    SYS = (
        "Answer the question concisely using ONLY the provided opened passages. "
        "Give ONLY the short factual answer phrase (no explanation). "
        "If the passages do not contain enough information, reply exactly: UNKNOWN"
    )

    arm_summary: dict[str, Any] = {}
    comp_vecs: dict[str, list[int]] = {}
    f1_vecs: dict[str, list[float]] = {}

    for arm_name, opened_lists in arm_opened.items():
        comp_flags, em_list, f1_list = [], [], []
        sup_hits = 0
        z_hits = 0
        t_arm = time.perf_counter()
        for qi, q in enumerate(questions):
            uids = opened_lists[qi]
            pset = set(uids)
            h1, h2 = d2p[q["h1"]], d2p[q["h2"]]
            hits = int(h1 in pset) + int(h2 in pset)
            sup_hits += hits
            comp_flags.append(int(hits == 2))
            for sd in (h1, h2):
                if (qi, sd) in zero_ov_pairs and sd in pset:
                    z_hits += 1

            snips = "\n\n".join(
                f"[Passage {k+1}] {raw_units[u].text[:900]}" for k, u in enumerate(uids)
            )
            msgs = [
                {"role": "system", "content": SYS},
                {"role": "user", "content": f"Question: {q['question']}\n\nOpened passages:\n{snips}\n\nShort answer:"},
            ]
            prompt = tok_q.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inp = tok_q([prompt], return_tensors="pt").to("cuda")
            with torch.inference_mode():
                out = mod_q.generate(**inp, max_new_tokens=20, do_sample=False, pad_token_id=tok_q.eos_token_id)
            pred = tok_q.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            em, f1 = _token_f1(pred, q["golds"])
            em_list.append(em)
            f1_list.append(f1)

        comp_vecs[arm_name] = comp_flags
        f1_vecs[arm_name] = f1_list
        arm_summary[arm_name] = {
            "open_budget": B,
            "complete_opened": int(sum(comp_flags)),
            "complete_rate": round(sum(comp_flags) / len(questions), 4),
            "sup_opened": int(sup_hits),
            "sup_rate": round(sup_hits / (2 * len(questions)), 4),
            "zero_overlap_opened": int(z_hits),
            "zero_overlap_total": len(zero_ov_pairs),
            "zero_overlap_rate": round(z_hits / max(len(zero_ov_pairs), 1), 4),
            "qa_em": round(float(np.mean(em_list)), 4),
            "qa_f1": round(float(np.mean(f1_list)), 4),
            "reader_seconds": round(time.perf_counter() - t_arm, 2),
        }
        print(f"  {arm_name:20s}: {arm_summary[arm_name]}", flush=True)

    del mod_q, tok_q
    gc.collect()
    torch.cuda.empty_cache()

    cis = {}
    for arm_a in ("atlas_1shot_open", "atlas_2step_orient"):
        for base in ("blind_bm25_2step", "iter_hybrid_reseed"):
            dm_c, lo_c, hi_c = _paired_bootstrap_ci(comp_vecs[arm_a], comp_vecs[base])
            dm_f, lo_f, hi_f = _paired_bootstrap_ci(f1_vecs[arm_a], f1_vecs[base])
            cis[f"{arm_a}_minus_{base}"] = {
                "complete_delta": round(dm_c, 4),
                "complete_ci95": [round(lo_c, 4), round(hi_c, 4)],
                "f1_delta": round(dm_f, 4),
                "f1_ci95": [round(lo_f, 4), round(hi_f, 4)],
            }

    receipt = {
        "benchmark": "gate4a_paired_harness_m1",
        "n_questions": len(questions),
        "pool_size": N,
        "open_budget": B,
        "atlas_build_seconds": round(build_s, 3),
        "atlas_orient_p50_ms": round(float(np.median(atlas_route_ms)), 2),
        "atlas_orient_p95_ms": round(float(np.percentile(atlas_route_ms, 95)), 2),
        "sha256_verify_failures": sha_verify_failures,
        "arms": arm_summary,
        "paired_bootstrap": cis,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("\n=== GATE 4a PAIRED HARNESS RECEIPT ===")
    print(json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
