"""Frozen staged SMOKE D2-v4 evaluation for the NEXT-NEED component.

Stages:
  freeze        Write FREEZE.json pinning all code, protocol, data, labels, caches & model files.
  stage1_cpu    Run all zero-LLM latent arms + flat/lexical/shuffled controls on SMOKE (CPU).
  run_gpu_all   Queued GPU job (main worker, batch tag aof, <=4 GB VRAM, thermal_pace=82C):
                (1) verifies live Nomic query-encoder parity on all 72 cached SMOKE queries;
                (2) encodes the 4 fixed corpus-agnostic perspective vectors;
                (3) executes LLM multi-interp (c2), LLM follow-up (a1/a2), shuffled-witness
                    control, and hybrids (h1/h2/h3) across 2-step & 3-step loops at U in
                    {20, 50, 100} and equal_tokens=2048;
                (4) runs full Round-2 + SMOKE + Loong scoring with paired & source-clustered CIs.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"
os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
    TOKENIZERS_PARALLELISM="false",
)

HERE = Path(__file__).resolve().parent
ATLAS = HERE.parents[1]
REPO = HERE.parents[3]
SUTRA = Path("C:/Users/devan/Projects/AI Moonshots/moonshot-sutra")
sys.path[:0] = [
    str(REPO),
    str(ATLAS / "reader"),
    str(ATLAS / "bench"),
    str(ATLAS / "probes/space"),
    str(ATLAS / "probes/envelope"),
    str(SUTRA),
]

import numpy as np
import psutil

import smoke
import reader as reader_mod
import score_round2 as r2
import p10 as p10_mod
from encode import SPECS, local_path
from lexical import TOKEN, words
from schema import checked

smoke.np = np

from experiments.atlas_lane.components.next_need import (
    BM25Index,
    ClaudeCLIBackend,
    CorpusBank,
    DEFAULT_MODEL,
    NextNeedQuery,
    NextNeedResult,
    PERSPECTIVE_PROMPTS,
    ReadUnit,
    next_needs,
    paired_comparison,
    run_retrieval_loop,
    score_open_ledger_round2,
    score_open_ledger_smoke,
    summarize_round2_rows,
    summarize_smoke_rows,
    tie_ranks_from_keys,
)

DATA_OUT = smoke.DATA / "components/next_need"
FREEZE_PATH = HERE / "FREEZE.json"
PROTOCOL_PATH = HERE / "PROTOCOL.md"
P10_SHA = "8675c302de0f7f25b0a0b4fd881082364e9a9b7a982b3e20bfc75b7f1644260a"
P10_DIR = smoke.DATA / "probes/envelope" / P10_SHA
NOMIC_CODE = "7710840340a098cfb869c4f65e87cf2b1b70caca"
UNIT_BUDGETS = (20, 50, 100)
TOKEN_BUDGET = 2048
RAM_LIMIT = 57.5e9
SEED = 371


def _guard_ram() -> None:
    if psutil.virtual_memory().used >= RAM_LIMIT:
        raise MemoryError("Host RAM hard guard reached 57.5 GB")


def _platform() -> dict[str, Any]:
    return {
        "python": sys.version,
        **{k: metadata.version(k) for k in ("numpy", "torch", "transformers", "tokenizers", "psutil")},
    }


def _write_json_overwrite(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    tmp.replace(path)


def freeze_files() -> list[Path]:
    files: list[Path] = [
        HERE / "core.py",
        HERE / "llm.py",
        HERE / "loop.py",
        HERE / "adapter.py",
        HERE / "__init__.py",
        HERE / "test_next_need.py",
        HERE / "eval_smoke.py",
        PROTOCOL_PATH,
        smoke.SMOKE,
        smoke.PANEL_FREEZE,
        *r2.LABEL_FILES.values(),
        smoke.HERE / "smoke.py",
        smoke.HERE / "score_round2.py",
        smoke.HERE / "reader.py",
        smoke.SPACE / "encode.py",
        smoke.BENCH / "lexical.py",
        smoke.BENCH / "schema.py",
        ATLAS / "probes/envelope/FREEZE.json",
        P10_DIR / "ENCODING.json",
        REPO / "experiments/memory/verified_source_tool.py",
    ]
    for name in (*smoke.PANELS, "loong_paper"):
        files.extend((
            smoke.D2 / f"{name}.json",
            smoke.D2_V3 / f"{name}.json",
            smoke.D2_V3 / f"pointer-nomic-{name}.json",
            *smoke.vector_paths(name),
            P10_DIR / f"{name}-nomic-late.npy",
        ))
    nomic_root = local_path("nomic")
    for part in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"):
        files.append(nomic_root / part)
    nomic_code = nomic_root.parents[2] / "models--nomic-ai--nomic-bert-2048/snapshots" / NOMIC_CODE
    for part in ("configuration_hf_nomic_bert.py", "modeling_hf_nomic_bert.py"):
        files.append(nomic_code / part)
    for part in ("tokenizer.json", "tokenizer_config.json"):
        files.append(reader_mod.LAYA / "tokenizer" / part)
    return files


def do_freeze() -> str:
    if FREEZE_PATH.exists():
        raise FileExistsError(f"{FREEZE_PATH} already exists; remove or bump version explicitly if intentional")
    files = freeze_files()
    hashes = {str(p.resolve()): smoke.digest(p) for p in files}
    payload = {
        "stage": "next_need_smoke_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "panels": list(smoke.PANELS),
        "descriptive_panels": ["loong_paper"],
        "unit_budgets": list(UNIT_BUDGETS),
        "token_budget": TOKEN_BUDGET,
        "encoder": SPECS["nomic"],
        "llm_model": DEFAULT_MODEL,
        "p10_late_freeze_sha256": P10_SHA,
        "runtime": _platform(),
        "sha256": hashes,
    }
    smoke.write_json(FREEZE_PATH, payload)
    sha = smoke.digest(FREEZE_PATH)
    print(f"FREEZE_SHA256={sha}", flush=True)
    return sha


def verify_freeze(expected_sha: str) -> dict[str, Any]:
    smoke.check_hash(FREEZE_PATH, expected_sha)
    manifest = smoke.read_json(FREEZE_PATH)
    for path_str, digest in manifest["sha256"].items():
        smoke.check_hash(Path(path_str), digest)
    return manifest


def load_panel_bundle(name: str, tokenizer: Any) -> dict[str, Any]:
    """Load verified D2-v4 panel, isolated & P10 late Nomic banks, BM25, and labels."""
    panel, vectors, queries = smoke.input_panel(name)
    enc = smoke.read_json(P10_DIR / "ENCODING.json")
    if enc["freeze_sha256"] != P10_SHA:
        raise ValueError("P10 freeze mismatch")
    late_path = P10_DIR / f"{name}-nomic-late.npy"
    smoke.check_hash(late_path, enc["by_panel"][name]["nomic"]["variants"]["late"]["sha256"])
    late = np.load(late_path, allow_pickle=False)
    if late.shape != vectors.shape or late.dtype != np.float16:
        raise ValueError(f"{name}: late bank shape/dtype mismatch")
    late = smoke.normalized(late.astype(np.float32))

    keys = r2.unit_keys(panel)
    tie_rank = tie_ranks_from_keys(keys)
    bm25_idx = BM25Index([u["text"] for u in panel["units"]], TOKEN, words)
    bank = CorpusBank(vectors=vectors, tie_rank=tie_rank, late_vectors=late, bm25=bm25_idx)
    evaluator = r2.EvidenceEvaluator(panel, tokenizer)

    smoke_manifest = smoke.read_json(smoke.SMOKE)
    if name in smoke.PANELS:
        smoke_entries = smoke_manifest[name]["tasks"]
        r2_entries = list(r2.sufficient_needs(name, smoke_entries, panel))
    else:
        smoke_entries = []
        r2_entries = []
        unit_idx = {u["id"]: i for i, u in enumerate(panel["units"])}
        bags = [words(u["text"]) for u in panel["units"]]
        for idx, t in enumerate(panel["tasks"]):
            qw = words(t["question"])
            needs = []
            groups_map = defaultdict(list)
            for gi, g in enumerate(t["groups"]):
                uids = [unit_idx[uid] for uid in g["units"]]
                needs.append({
                    "label": f"{gi+1}. {g['label']}",
                    "alternatives": [[u] for u in uids],
                    "authority": False,
                    "zero_overlap": bool(uids) and all(not (qw & bags[u]) for u in uids),
                })
                groups_map["localized"].append(uids)
                groups_map["source"].append(uids)
            r2_entries.append({"index": idx, "id": t["id"], "needs": needs})
            smoke_entries.append({"index": idx, "id": t["id"], "groups": dict(groups_map)})

    # Source-document connected components for source-clustered bootstrap CIs.
    clusters = _source_clusters(r2_entries, panel)

    return {
        "name": name,
        "panel": panel,
        "bank": bank,
        "queries": queries,
        "evaluator": evaluator,
        "r2_entries": r2_entries,
        "smoke_entries": smoke_entries,
        "clusters": clusters,
    }


def _source_clusters(entries: list[dict[str, Any]], panel: dict[str, Any]) -> list[int]:
    """Group tasks that share any gold source document into connected components."""
    units = panel["units"]
    parent = list(range(len(entries)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    doc_owner: dict[str, int] = {}
    for i, entry in enumerate(entries):
        docs = {units[u]["document_id"] for need in entry["needs"] for alt in need["alternatives"] for u in alt}
        for d in docs:
            if d in doc_owner:
                union(i, doc_owner[d])
            else:
                doc_owner[d] = i
    roots = [find(i) for i in range(len(entries))]
    remap = {r: k for k, r in enumerate(sorted(set(roots)))}
    return [remap[r] for r in roots]


def _icici_revision_audit(bundle: dict[str, Any], ledgers: list[Any]) -> dict[str, Any]:
    """Check whether any completed ICICI task satisfies needs across distinct doc IDs marked withdrawn/superseded."""
    if bundle["name"] != "icici_rehearsal":
        return {}
    panel = bundle["panel"]
    units = panel["units"]
    sources = panel["sources"]
    flagged = []
    for entry, led in zip(bundle["r2_entries"], ledgers, strict=True):
        opened_set = set(led.opened)
        sat_docs = []
        all_sat = True
        for need in entry["needs"]:
            if not need["alternatives"]:
                all_sat = False
                continue
            hit_alt = next((alt for alt in need["alternatives"] if all(u in opened_set for u in alt)), None)
            if hit_alt is None:
                all_sat = False
            else:
                sat_docs.append({units[u]["document_id"] for u in hit_alt})
        if all_sat and len(sat_docs) >= 2:
            union_docs = set().union(*sat_docs)
            titles = {d: sources[d]["title"] for d in union_docs}
            if any("withdraw" in t.casefold() or "supersed" in t.casefold() for t in titles.values()):
                flagged.append({"id": entry["id"], "docs": sorted(union_docs)})
    return {"completed_with_withdrawal_title_docs": flagged}


def _deranged_index(n: int) -> list[int]:
    """Deterministic derangement pi(i) != i (fixed shift +1 mod n, zero self-maps)."""
    if n <= 1:
        return list(range(n))
    return [(i + 1) % n for i in range(n)]


class QueryEmbeddingCache:
    """Disk-backed cache of Nomic v1.5 query embeddings (exact encode.py parity)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.vectors: dict[str, np.ndarray] = {}
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                keys = z["keys"].tolist()
                arr = z["vectors"].astype(np.float32)
                for k, v in zip(keys, arr, strict=True):
                    self.vectors[str(k)] = v

    @staticmethod
    def key(text: str) -> str:
        return sha256(text.encode("utf-8")).hexdigest()

    def get(self, text: str) -> np.ndarray | None:
        return self.vectors.get(self.key(text))

    def missing(self, texts: list[str]) -> list[str]:
        seen = set()
        out = []
        for t in texts:
            k = self.key(t)
            if k not in self.vectors and k not in seen:
                seen.add(k)
                out.append(t)
        return out

    def add(self, texts: list[str], arrays: np.ndarray) -> None:
        for t, v in zip(texts, arrays, strict=True):
            self.vectors[self.key(t)] = np.asarray(v, dtype=np.float32)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(self.vectors.keys())
        arr = np.stack([self.vectors[k] for k in keys], axis=0).astype(np.float16) if keys else np.zeros((0, 768), dtype=np.float16)
        tmp = self.path.with_suffix(".tmp.npz")
        with tmp.open("wb") as f:
            np.savez(f, keys=np.array(keys), vectors=arr)
        tmp.replace(self.path)

    def embed_cached(self, texts: list[str]) -> np.ndarray:
        out = []
        for t in texts:
            v = self.get(t)
            if v is None:
                raise KeyError(f"Unencoded query text missing from cache: {t[:60]!r}")
            out.append(v)
        return np.stack(out, axis=0)


class LiveNomicGPU:
    """Strict queued GPU encoder matching ``probes/space/encode.py`` Nomic v1.5."""

    def __init__(self) -> None:
        import torch
        from encode import encode as enc_fn, load as load_fn
        from astra.tools import gpu_queue
        from astra.tools.thermal_guard import thermal_pace

        ancestors = {p.pid for p in psutil.Process().parents()} | {os.getpid()}
        if not os.environ.get("ASTRA_QUEUE_OUTCOME") or not any(
            row and row["worker"] == "main" and row.get("child_pid") in ancestors
            for row in gpu_queue.claim_rows()
        ):
            raise RuntimeError("GPU encoding must run through gpu_queue --worker main")
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        torch.cuda.set_per_process_memory_fraction(4.5e9 / torch.cuda.get_device_properties(0).total_memory)
        thermal_pace(target_c=82, sync_cuda=False)
        t0 = time.monotonic()
        self.tok, self.model = load_fn("nomic")
        self.load_s = time.monotonic() - t0
        self.enc_fn = enc_fn
        self.torch = torch
        self.thermal_pace = thermal_pace
        self.total_queries = 0
        self.total_tokens = 0
        self.total_s = 0.0

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)
        _guard_ram()
        with self.torch.inference_mode():
            res, cost = self.enc_fn("nomic", self.tok, self.model, texts, query=True)
        self.total_queries += len(texts)
        self.total_tokens += int(cost["tokens"])
        self.total_s += float(cost["seconds"])
        self.thermal_pace(target_c=82, sync_cuda=False)
        return smoke.normalized(res["mean"].astype(np.float32))

    def peak_reserved_bytes(self) -> int:
        return int(self.torch.cuda.max_memory_reserved())


def evaluate_arm_on_bundle(
    bundle: dict[str, Any],
    *,
    arm_name: str,
    step_fn_factory: Any,
    steps: int,
    budget_units: int | None,
    budget_tokens: int | None,
    retrieval_mode: str = "dense",
    fusion: str = "round_robin",
    include_text: bool = False,
) -> dict[str, Any]:
    panel = bundle["panel"]
    bank: CorpusBank = bundle["bank"]
    ev = bundle["evaluator"]
    units = panel["units"]
    sources = panel["sources"]

    def make_ru(uid: int, step_idx: int) -> ReadUnit:
        lv = None if bank.late_vectors is None else bank.late_vectors[uid]
        if include_text:
            u = units[uid]
            return ReadUnit(
                index=uid,
                vector=bank.vectors[uid],
                late_vector=lv,
                text=u["text"],
                source=sources[u["document_id"]]["title"],
                step=step_idx,
            )
        return ReadUnit(index=uid, vector=bank.vectors[uid], late_vector=lv, text=None, source=None, step=step_idx)

    r2_rows, sm_rows, ledgers = [], [], []
    for task_pos, (r2_e, sm_e) in enumerate(zip(bundle["r2_entries"], bundle["smoke_entries"], strict=True)):
        _guard_ram()
        step_fn = step_fn_factory(task_pos, r2_e)
        led = run_retrieval_loop(
            bank=bank,
            step_fn=step_fn,
            read_unit_factory=make_ru,
            budget_units=budget_units,
            budget_tokens=budget_tokens,
            steps=steps,
            retrieval_mode=retrieval_mode,
            fusion=fusion,
            cost_fn=ev.cost,
        )
        ledgers.append(led)
        r2_rows.append(score_open_ledger_round2(led, r2_e))
        sm_rows.append(score_open_ledger_smoke(led, sm_e))

    out = {
        "arm": arm_name,
        "steps": steps,
        "budget": f"U={budget_units}" if budget_units is not None else f"tok={budget_tokens}",
        "retrieval_mode": retrieval_mode,
        "fusion": fusion,
        "round2_summary": summarize_round2_rows(r2_rows),
        "smoke_summary": summarize_smoke_rows(sm_rows),
        "per_task_round2": r2_rows,
        "per_task_smoke": sm_rows,
    }
    if bundle["name"] == "icici_rehearsal":
        out["icici_revision_audit"] = _icici_revision_audit(bundle, ledgers)
    return out


def build_latent_arm_specs(
    bundle: dict[str, Any],
    *,
    perspective_vecs: np.ndarray | None = None,
) -> dict[str, tuple[Any, str, str, tuple[int, ...]]]:
    """Return map: arm_name -> (step_fn_factory, retrieval_mode, fusion, allowed_steps)."""
    panel = bundle["panel"]
    bank: CorpusBank = bundle["bank"]
    queries = bundle["queries"]
    n_tasks = len(bundle["r2_entries"])
    derange = _deranged_index(n_tasks)

    # Precompute Step-1 top-10 read units per task for the shuffled-anchor control.
    s1_top: dict[int, list[ReadUnit]] = {}
    for pos, entry in enumerate(bundle["r2_entries"]):
        q = queries[entry["index"]]
        scores = bank.vectors @ q
        top_idx = np.lexsort((bank.tie_rank, -scores))[:12]
        s1_top[pos] = [ReadUnit(index=int(u), vector=bank.vectors[int(u)], step=1) for u in top_idx]

    def flat_factory(task_pos: int, entry: dict[str, Any]):
        q = queries[entry["index"]]
        qtxt = panel["tasks"][entry["index"]]["question"]
        return lambda step, reads, prev: NextNeedResult(
            "flat", step, (NextNeedQuery(1, "original", qtxt, q, 1.0, (), "original"),), {"used_text": False}
        )

    def flat_late_factory(task_pos: int, entry: dict[str, Any]):
        q = queries[entry["index"]]
        return lambda step, reads, prev: NextNeedResult(
            "flat_late", step, (NextNeedQuery(1, "original_late", None, q, 1.0, (), "late", bank="late"),), {"used_text": False}
        )

    def static_iso_late_factory(task_pos: int, entry: dict[str, Any]):
        q = queries[entry["index"]]
        return lambda step, reads, prev: NextNeedResult(
            "static_iso_late",
            step,
            (
                NextNeedQuery(1, "original", None, q, 1.0, (), "iso", bank="isolated"),
                NextNeedQuery(2, "original_late", None, q, 1.0, (), "late", bank="late"),
            ),
            {"used_text": False},
        )

    def latent_mode_factory(mode: str, *, max_q: int = 6, step1_mode: str = "flat", cfg: dict | None = None, replay_step2: bool = False):
        def factory(task_pos: int, entry: dict[str, Any]):
            q = queries[entry["index"]]
            cache_s2: list[NextNeedResult] = []

            def step_fn(step: int, reads, prev):
                if step == 1:
                    if step1_mode == "flat":
                        return next_needs("", [], mode="flat", task_vector=q)
                    return next_needs(
                        "",
                        [],
                        mode=step1_mode,
                        task_vector=q,
                        max_queries=max_q,
                        corpus_mean=bank.corpus_mean,
                        perspective_vectors=perspective_vecs,
                        step=1,
                        config=cfg,
                    )
                if replay_step2 and step >= 3 and cache_s2:
                    return cache_s2[0]
                res = next_needs(
                    "",
                    reads,
                    mode=mode,
                    task_vector=q,
                    max_queries=max_q,
                    corpus_mean=bank.corpus_mean,
                    perspective_vectors=perspective_vecs,
                    step=step,
                    config=cfg,
                )
                if replay_step2 and step == 2:
                    cache_s2.append(res)
                return res

            return step_fn

        return factory

    def shuffled_anchors_factory(task_pos: int, entry: dict[str, Any]):
        q = queries[entry["index"]]
        donor_reads = s1_top[derange[task_pos]]

        def step_fn(step: int, reads, prev):
            if step == 1:
                return next_needs("", [], mode="flat", task_vector=q)
            return next_needs(
                "",
                donor_reads,
                mode="latent_bridge",
                task_vector=q,
                max_queries=6,
                corpus_mean=bank.corpus_mean,
                step=step,
            )

        return step_fn

    specs: dict[str, tuple[Any, str, str, tuple[int, ...]]] = {
        "flat_dense": (flat_factory, "dense", "round_robin", (1,)),
        "split_flat": (flat_factory, "dense", "round_robin", (2, 3)),
        "bm25": (flat_factory, "bm25", "round_robin", (1,)),
        "dense_bm25_rrf": (flat_factory, "dense_bm25_rrf", "round_robin", (1,)),
        "flat_late": (flat_late_factory, "dense", "round_robin", (1,)),
        "static_iso_late_interleave": (static_iso_late_factory, "dense", "round_robin", (1,)),
        "b0_naive_span_residual": (latent_mode_factory("naive_span_residual", max_q=1), "dense", "round_robin", (2, 3)),
        "b1_latent_residual": (latent_mode_factory("latent_residual", max_q=1), "dense", "round_robin", (2, 3)),
        "b2_anchor_only": (latent_mode_factory("latent_anchor_only", max_q=6), "dense", "round_robin", (2, 3)),
        "b2_latent_bridge": (latent_mode_factory("latent_bridge", max_q=6), "dense", "round_robin", (2, 3)),
        "b2_latent_bridge_rrf_ablation": (latent_mode_factory("latent_bridge", max_q=6), "dense", "cross_query_rrf", (2,)),
        "b2_shuffled_anchors": (shuffled_anchors_factory, "dense", "round_robin", (2, 3)),
        "b2_step2_replay_3step": (latent_mode_factory("latent_bridge", max_q=6, replay_step2=True), "dense", "round_robin", (3,)),
        "b3_latent_orth_bridge": (latent_mode_factory("latent_orth_bridge", max_q=6), "dense", "round_robin", (2, 3)),
        "b4_latent_dual_bank": (latent_mode_factory("latent_dual_bank", max_q=6, step1_mode="latent_dual_bank"), "dense", "round_robin", (2, 3)),
        "c1_random_perspectives": (latent_mode_factory("random_perspective_control", max_q=5, step1_mode="random_perspective_control"), "dense", "round_robin", (1,)),
    }
    if perspective_vecs is not None:
        specs["c1_multi_interp_latent"] = (
            latent_mode_factory("multi_interp_latent", max_q=5, step1_mode="multi_interp_latent"),
            "dense",
            "round_robin",
            (1,),
        )
        specs["c1_multi_interp_latent_plus_b2"] = (
            latent_mode_factory("latent_bridge", max_q=6, step1_mode="multi_interp_latent"),
            "dense",
            "round_robin",
            (2, 3),
        )
    return specs


def _batch_llm_and_encode(
    bundles: dict[str, dict[str, Any]],
    backend: ClaudeCLIBackend,
    qcache: QueryEmbeddingCache,
    gpu_enc: LiveNomicGPU,
    *,
    llm_workers: int = 6,
) -> dict[str, Any]:
    """Run all LLM arms (c2, a1, a2, a1_shuffled_witness, h1, h2, h3) in batched waves.

    Each wave runs parallel Claude Haiku CLI calls (cached on disk), then encodes all
    newly generated query strings in ONE fast GPU batch, then scores exact loops.
    """
    results: dict[str, dict[str, Any]] = defaultdict(dict)
    llm_stats = {"calls": 0, "cached_calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "failures": 0}

    def track_meta(meta: dict[str, Any]) -> None:
        llm_stats["calls"] += int(meta.get("llm_calls", 0))
        llm_stats["cached_calls"] += int(bool(meta.get("llm_cached", False)))
        llm_stats["input_tokens"] += int(meta.get("llm_input_tokens", 0))
        llm_stats["output_tokens"] += int(meta.get("llm_output_tokens", 0))
        llm_stats["cost_usd"] += float(meta.get("llm_cost_usd", 0.0))

    def ensure_encoded(texts: list[str]) -> None:
        miss = qcache.missing(texts)
        if miss:
            vecs = gpu_enc.encode_queries(miss)
            qcache.add(miss, vecs)
            qcache.save()

    # ------------------------------------------------------------------
    # Wave 1: (c2) LLM Multiple Interpretations for every task (step 1)
    # ------------------------------------------------------------------
    interp_by_task: dict[tuple[str, str], NextNeedResult] = {}
    wave1_jobs = [
        (pname, bundle["panel"]["tasks"][e["index"]]["question"], e["id"], bundle["queries"][e["index"]])
        for pname, bundle in bundles.items()
        for e in bundle["r2_entries"]
    ]

    def _run_c2(job):
        pname, question, tid, qvec = job
        res = next_needs(
            question,
            [],
            mode="multi_interp_llm",
            task_vector=qvec,
            max_queries=5,
            llm_fn=backend,
            embed_fn=None,
            step=1,
        )
        return pname, tid, res

    print(f"[LLM Wave 1] Generating (c2) multi-interpretations for {len(wave1_jobs)} tasks...", flush=True)
    with ThreadPoolExecutor(max_workers=llm_workers) as pool:
        for pname, tid, res in pool.map(_run_c2, wave1_jobs):
            interp_by_task[(pname, tid)] = res
            track_meta(res.meta)

    c2_texts = [q.query_text for res in interp_by_task.values() for q in res.queries if q.query_text and q.vector is None]
    ensure_encoded(c2_texts)

    # Attach encoded vectors to c2 results
    def attach_vecs(res: NextNeedResult) -> NextNeedResult:
        new_qs = []
        for q in res.queries:
            if q.vector is not None:
                new_qs.append(q)
            else:
                assert q.query_text is not None
                v = qcache.get(q.query_text)
                assert v is not None
                new_qs.append(
                    NextNeedQuery(q.rank, q.kind, q.query_text, v, q.weight, q.anchor_indices, q.rationale, q.bank)
                )
        return NextNeedResult(res.mode, res.step, tuple(new_qs), res.meta)

    for k in list(interp_by_task):
        interp_by_task[k] = attach_vecs(interp_by_task[k])

    # Score (c2) 1-shot & (h2) c2 + b2_latent_bridge across ALL budgets (zero extra LLM calls!)
    for pname, bundle in bundles.items():
        bank: CorpusBank = bundle["bank"]
        queries = bundle["queries"]

        def c2_factory(task_pos, entry, pn=pname):
            res1 = interp_by_task[(pn, entry["id"])]
            return lambda step, reads, prev: res1

        def h2_factory(task_pos, entry, pn=pname):
            res1 = interp_by_task[(pn, entry["id"])]
            q = queries[entry["index"]]

            def step_fn(step, reads, prev):
                if step == 1:
                    return res1
                return next_needs(
                    "",
                    reads,
                    mode="latent_bridge",
                    task_vector=q,
                    max_queries=5,  # Matched 5 query-slot cap!
                    corpus_mean=bank.corpus_mean,
                    step=step,
                )

            return step_fn

        for b_key, bu, bt in [("U=20", 20, None), ("U=50", 50, None), ("U=100", 100, None), (f"tok={TOKEN_BUDGET}", None, TOKEN_BUDGET)]:
            results[pname][f"c2_multi_interp_llm|s1|{b_key}"] = evaluate_arm_on_bundle(
                bundle, arm_name="c2_multi_interp_llm", step_fn_factory=c2_factory, steps=1,
                budget_units=bu, budget_tokens=bt, retrieval_mode="dense",
            )
            results[pname][f"c2_multi_interp_llm_rrf|s1|{b_key}"] = evaluate_arm_on_bundle(
                bundle, arm_name="c2_multi_interp_llm_rrf", step_fn_factory=c2_factory, steps=1,
                budget_units=bu, budget_tokens=bt, retrieval_mode="dense_bm25_rrf",
            )
            for st in (2, 3):
                results[pname][f"h2_interp_plus_latent|s{st}|{b_key}"] = evaluate_arm_on_bundle(
                    bundle, arm_name="h2_interp_plus_latent", step_fn_factory=h2_factory, steps=st,
                    budget_units=bu, budget_tokens=bt, retrieval_mode="dense",
                )
        print(f"  Scored c2 & h2 on {pname}", flush=True)

    # ------------------------------------------------------------------
    # Helper to run batched multi-step LLM arms cleanly (2-step & 3-step)
    # ------------------------------------------------------------------
    def run_llm_multistep_arm(
        arm_name: str,
        *,
        step1_kind: str,  # "flat" or "c2"
        followup_mode: str,  # "llm_followup" or "llm_plus_latent"
        steps: int,
        budget_units: int | None,
        budget_tokens: int | None,
        retrieval_mode: str = "dense",
        shuffle_witnesses: bool = False,
        max_witnesses: int = 10,
    ) -> None:
        b_key = f"U={budget_units}" if budget_units is not None else f"tok={budget_tokens}"
        print(f"[LLM Multi-Step] {arm_name} | steps={steps} | {b_key} | ret={retrieval_mode}...", flush=True)

        # Maintain per-task loop state across steps so we batch LLM + GPU encode cleanly per step!
        from experiments.atlas_lane.components.next_need.loop import (
            OpenLedger,
            combine_query_rankings,
            _stream_unique_candidates,
            token_schedule,
            unit_schedule,
        )

        sched = unit_schedule(budget_units, steps) if budget_units is not None else token_schedule(int(budget_tokens), steps)
        states: list[dict[str, Any]] = []
        for pname, bundle in bundles.items():
            panel = bundle["panel"]
            bank: CorpusBank = bundle["bank"]
            queries = bundle["queries"]
            derange = _deranged_index(len(bundle["r2_entries"]))
            for pos, (r2_e, sm_e) in enumerate(zip(bundle["r2_entries"], bundle["smoke_entries"], strict=True)):
                states.append({
                    "pname": pname,
                    "bundle": bundle,
                    "pos": pos,
                    "donor_pos": derange[pos],
                    "r2_e": r2_e,
                    "sm_e": sm_e,
                    "question": panel["tasks"][r2_e["index"]]["question"],
                    "qvec": queries[r2_e["index"]],
                    "ledger": OpenLedger(),
                    "seen": set(),
                    "read_units": [],
                    "prev_queries": [],
                    "cum_tok_cap": 0,
                })

        by_panel_states: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for st in states:
            by_panel_states[st["pname"]].append(st)

        def apply_step_opening(st: dict[str, Any], res: NextNeedResult, step_idx: int, allowance: int) -> None:
            bundle = st["bundle"]
            panel = bundle["panel"]
            bank: CorpusBank = bundle["bank"]
            ev = bundle["evaluator"]
            units = panel["units"]
            sources = panel["sources"]
            led: OpenLedger = st["ledger"]
            led.llm_calls += int(res.meta.get("llm_calls", 0))
            led.llm_input_tokens += int(res.meta.get("llm_input_tokens", 0))
            led.llm_output_tokens += int(res.meta.get("llm_output_tokens", 0))
            led.llm_cost_usd += float(res.meta.get("llm_cost_usd", 0.0))
            led.encode_calls += int(res.meta.get("encode_calls", 0))
            led.num_queries_executed += len(res.queries)
            for q in res.queries:
                if q.query_text:
                    st["prev_queries"].append(q.query_text)
            rankings, dots = combine_query_rankings(res.queries, bank, retrieval_mode=retrieval_mode, fusion="round_robin")
            led.dot_products += dots
            opened_now = 0
            if budget_units is not None:
                for uid in _stream_unique_candidates(rankings, st["seen"]):
                    st["seen"].add(uid)
                    led.opened.append(uid)
                    led.step_of[uid] = step_idx
                    sb, db, dt = ev.cost(uid)
                    led.source_bytes += int(sb)
                    led.delivered_bytes += int(db)
                    led.delivered_tokens += int(dt)
                    u = units[uid]
                    lv = None if bank.late_vectors is None else bank.late_vectors[uid]
                    st["read_units"].append(
                        ReadUnit(uid, bank.vectors[uid], u["text"], sources[u["document_id"]]["title"], step=step_idx, late_vector=lv)
                    )
                    opened_now += 1
                    if opened_now >= allowance:
                        break
            else:
                st["cum_tok_cap"] += allowance
                for uid in _stream_unique_candidates(rankings, st["seen"]):
                    sb, db, dt = ev.cost(uid)
                    if led.delivered_tokens + int(dt) > st["cum_tok_cap"]:
                        break
                    st["seen"].add(uid)
                    led.opened.append(uid)
                    led.step_of[uid] = step_idx
                    led.source_bytes += int(sb)
                    led.delivered_bytes += int(db)
                    led.delivered_tokens += int(dt)
                    u = units[uid]
                    lv = None if bank.late_vectors is None else bank.late_vectors[uid]
                    st["read_units"].append(
                        ReadUnit(uid, bank.vectors[uid], u["text"], sources[u["document_id"]]["title"], step=step_idx, late_vector=lv)
                    )
                    opened_now += 1
            led.step_counts.append(opened_now)

        # Step 1
        for st in states:
            if step1_kind == "flat":
                res1 = NextNeedResult(
                    "flat", 1, (NextNeedQuery(1, "original", st["question"], st["qvec"], 1.0, (), "original"),), {"used_text": False}
                )
            else:
                res1 = interp_by_task[(st["pname"], st["r2_e"]["id"])]
            apply_step_opening(st, res1, 1, sched[0])

        # Steps 2..steps
        for step_idx in range(2, steps + 1):
            allowance = sched[step_idx - 1]

            def _call_followup(st: dict[str, Any]):
                rus = (
                    by_panel_states[st["pname"]][st["donor_pos"]]["read_units"]
                    if shuffle_witnesses
                    else st["read_units"]
                )
                return next_needs(
                    st["question"],
                    rus,
                    mode=followup_mode,
                    task_vector=st["qvec"],
                    max_queries=5,
                    previous_queries=tuple(st["prev_queries"]),
                    llm_fn=backend,
                    embed_fn=None,
                    step=step_idx,
                    config={"max_witnesses": max_witnesses, "max_chars_per_unit": 450},
                )

            with ThreadPoolExecutor(max_workers=llm_workers) as pool:
                step_results = list(pool.map(_call_followup, states))
            for res in step_results:
                track_meta(res.meta)
            need_enc = [
                q.query_text
                for res in step_results
                for q in res.queries
                if q.query_text and q.vector is None
            ]
            ensure_encoded(need_enc)
            for st, res in zip(states, step_results, strict=True):
                apply_step_opening(st, attach_vecs(res), step_idx, allowance)

        # Score per panel
        for pname, pstates in by_panel_states.items():
            r2_rows = [score_open_ledger_round2(st["ledger"], st["r2_e"]) for st in pstates]
            sm_rows = [score_open_ledger_smoke(st["ledger"], st["sm_e"]) for st in pstates]
            out = {
                "arm": arm_name,
                "steps": steps,
                "budget": b_key,
                "retrieval_mode": retrieval_mode,
                "fusion": "round_robin",
                "round2_summary": summarize_round2_rows(r2_rows),
                "smoke_summary": summarize_smoke_rows(sm_rows),
                "per_task_round2": r2_rows,
                "per_task_smoke": sm_rows,
            }
            if pname == "icici_rehearsal":
                out["icici_revision_audit"] = _icici_revision_audit(bundles[pname], [st["ledger"] for st in pstates])
            results[pname][f"{arm_name}|s{steps}|{b_key}"] = out

    # Primary & secondary LLM matrix:
    # (a1) llm_followup (dense): 2-step & 3-step at U=20, U=50, U=100, and tok=2048
    for bu, bt, mw in [(20, None, 10), (50, None, 12), (100, None, 12), (None, TOKEN_BUDGET, 10)]:
        run_llm_multistep_arm("a1_llm_followup", step1_kind="flat", followup_mode="llm_followup", steps=2, budget_units=bu, budget_tokens=bt, retrieval_mode="dense", max_witnesses=mw)
        run_llm_multistep_arm("a1_llm_followup", step1_kind="flat", followup_mode="llm_followup", steps=3, budget_units=bu, budget_tokens=bt, retrieval_mode="dense", max_witnesses=mw)

    # (a2) llm_followup_rrf (dense+bm25 RRF): 2-step & 3-step at U=20, U=50, U=100, tok=2048
    for bu, bt, mw in [(20, None, 10), (50, None, 12), (100, None, 12), (None, TOKEN_BUDGET, 10)]:
        run_llm_multistep_arm("a2_llm_followup_rrf", step1_kind="flat", followup_mode="llm_followup", steps=2, budget_units=bu, budget_tokens=bt, retrieval_mode="dense_bm25_rrf", max_witnesses=mw)
        run_llm_multistep_arm("a2_llm_followup_rrf", step1_kind="flat", followup_mode="llm_followup", steps=3, budget_units=bu, budget_tokens=bt, retrieval_mode="dense_bm25_rrf", max_witnesses=mw)

    # (a1_shuffled_witness) witness-ablation control at primary U=20 (2-step)
    run_llm_multistep_arm("a1_shuffled_witness", step1_kind="flat", followup_mode="llm_followup", steps=2, budget_units=20, budget_tokens=None, retrieval_mode="dense", shuffle_witnesses=True, max_witnesses=10)

    # (h1) c2 + a1 (multi-interp + LLM follow-up): 2-step & 3-step at U=20, U=50, U=100, tok=2048
    for bu, bt, mw in [(20, None, 10), (50, None, 12), (100, None, 12), (None, TOKEN_BUDGET, 10)]:
        run_llm_multistep_arm("h1_interp_plus_llm", step1_kind="c2", followup_mode="llm_followup", steps=2, budget_units=bu, budget_tokens=bt, retrieval_mode="dense", max_witnesses=mw)
        run_llm_multistep_arm("h1_interp_plus_llm", step1_kind="c2", followup_mode="llm_followup", steps=3, budget_units=bu, budget_tokens=bt, retrieval_mode="dense", max_witnesses=mw)

    # (h3) a1 + b2 (interleaved LLM follow-up + latent bridge, matched 5-slot cap): 2-step & 3-step at U=20, U=50, U=100, tok=2048
    for bu, bt, mw in [(20, None, 10), (50, None, 12), (100, None, 12), (None, TOKEN_BUDGET, 10)]:
        run_llm_multistep_arm("h3_llm_plus_latent", step1_kind="flat", followup_mode="llm_plus_latent", steps=2, budget_units=bu, budget_tokens=bt, retrieval_mode="dense", max_witnesses=mw)
        run_llm_multistep_arm("h3_llm_plus_latent", step1_kind="flat", followup_mode="llm_plus_latent", steps=3, budget_units=bu, budget_tokens=bt, retrieval_mode="dense", max_witnesses=mw)

    return {"by_panel": dict(results), "llm_stats": llm_stats}


def run_latent_suite(
    bundles: dict[str, dict[str, Any]],
    *,
    perspective_vecs: np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    by_panel: dict[str, dict[str, Any]] = defaultdict(dict)
    budgets = [("U=20", 20, None), ("U=50", 50, None), ("U=100", 100, None), (f"tok={TOKEN_BUDGET}", None, TOKEN_BUDGET)]
    for pname, bundle in bundles.items():
        specs = build_latent_arm_specs(bundle, perspective_vecs=perspective_vecs)
        for arm_name, (factory, ret_mode, fusion, step_list) in specs.items():
            for st in step_list:
                for b_key, bu, bt in budgets:
                    key = f"{arm_name}|s{st}|{b_key}"
                    by_panel[pname][key] = evaluate_arm_on_bundle(
                        bundle,
                        arm_name=arm_name,
                        step_fn_factory=factory,
                        steps=st,
                        budget_units=bu,
                        budget_tokens=bt,
                        retrieval_mode=ret_mode,
                        fusion=fusion,
                        include_text=False,
                    )
        print(f"  Finished latent suite on {pname} ({len(by_panel[pname])} cells)", flush=True)
    return dict(by_panel)


def compute_pooled_and_paired(
    all_by_panel: dict[str, dict[str, Any]],
    bundles: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Pool the 3 canonical SMOKE panels (72 tasks) and compute paired comparisons vs controls."""
    smoke_panels = list(smoke.PANELS)
    all_keys = sorted(set.intersection(*(set(all_by_panel[p].keys()) for p in smoke_panels)))
    pooled_summary: dict[str, Any] = {}
    paired_vs_flat: dict[str, Any] = {}
    paired_vs_rrf: dict[str, Any] = {}

    # Build global source-cluster IDs across the 3 SMOKE panels.
    global_clusters: list[int] = []
    offset = 0
    for p in smoke_panels:
        cs = bundles[p]["clusters"]
        global_clusters.extend([c + offset for c in cs])
        offset += (max(cs) + 1) if cs else 0

    for key in all_keys:
        arm, st_str, b_key = key.split("|")
        r2_rows = [row for p in smoke_panels for row in all_by_panel[p][key]["per_task_round2"]]
        sm_rows = [row for p in smoke_panels for row in all_by_panel[p][key]["per_task_smoke"]]
        pooled_summary[key] = {
            "arm": arm,
            "steps": int(st_str[1:]),
            "budget": b_key,
            "round2_pooled": summarize_round2_rows(r2_rows),
            "smoke_pooled": summarize_smoke_rows(sm_rows),
            "by_panel_round2": {p: all_by_panel[p][key]["round2_summary"] for p in smoke_panels},
            "by_panel_smoke": {p: all_by_panel[p][key]["smoke_summary"] for p in smoke_panels},
        }
        flat_key = f"flat_dense|s1|{b_key}"
        rrf_key = f"dense_bm25_rrf|s1|{b_key}"
        if flat_key in all_keys and key != flat_key:
            ctrl_rows = [row for p in smoke_panels for row in all_by_panel[p][flat_key]["per_task_round2"]]
            paired_vs_flat[key] = paired_comparison(r2_rows, ctrl_rows, clusters=global_clusters, seed=SEED)
        if rrf_key in all_keys and key != rrf_key:
            ctrl_rows = [row for p in smoke_panels for row in all_by_panel[p][rrf_key]["per_task_round2"]]
            paired_vs_rrf[key] = paired_comparison(r2_rows, ctrl_rows, clusters=global_clusters, seed=SEED)

    # Extra direct diagnostic pairs (feedback isolation):
    extra_pairs: dict[str, Any] = {}
    for cand_k, ctrl_k, label in [
        ("b2_latent_bridge|s2|U=20", "b2_shuffled_anchors|s2|U=20", "b2_vs_shuffled_U20_s2"),
        ("b2_latent_bridge|s2|U=50", "b2_shuffled_anchors|s2|U=50", "b2_vs_shuffled_U50_s2"),
        ("b2_latent_bridge|s2|U=20", "b2_anchor_only|s2|U=20", "b2_vs_anchor_only_U20_s2"),
        ("b2_latent_bridge|s3|U=20", "b2_step2_replay_3step|s3|U=20", "b2_s3_vs_step2_replay_U20"),
        ("b4_latent_dual_bank|s2|U=20", "static_iso_late_interleave|s1|U=20", "b4_vs_static_iso_late_U20"),
        ("b4_latent_dual_bank|s2|U=100", "static_iso_late_interleave|s1|U=100", "b4_vs_static_iso_late_U100"),
        ("c1_multi_interp_latent|s1|U=20", "c1_random_perspectives|s1|U=20", "c1_vs_random_persp_U20"),
        ("a1_llm_followup|s2|U=20", "c2_multi_interp_llm|s1|U=20", "a1_s2_vs_c2_no_witness_U20"),
        ("a1_llm_followup|s2|U=20", "a1_shuffled_witness|s2|U=20", "a1_s2_vs_shuffled_witness_U20"),
        ("a1_llm_followup|s3|U=20", "a1_llm_followup|s2|U=20", "a1_s3_vs_a1_s2_U20"),
        ("h1_interp_plus_llm|s2|U=20", "c2_multi_interp_llm|s1|U=20", "h1_s2_vs_c2_U20"),
        ("h1_interp_plus_llm|s3|U=20", "h1_interp_plus_llm|s2|U=20", "h1_s3_vs_h1_s2_U20"),
        ("h2_interp_plus_latent|s2|U=20", "c2_multi_interp_llm|s1|U=20", "h2_s2_vs_c2_U20"),
        ("h3_llm_plus_latent|s2|U=20", "a1_llm_followup|s2|U=20", "h3_s2_vs_a1_s2_U20"),
    ]:
        if cand_k in all_keys and ctrl_k in all_keys:
            r_c = [row for p in smoke_panels for row in all_by_panel[p][cand_k]["per_task_round2"]]
            r_b = [row for p in smoke_panels for row in all_by_panel[p][ctrl_k]["per_task_round2"]]
            extra_pairs[label] = paired_comparison(r_c, r_b, clusters=global_clusters, seed=SEED)

    return {
        "pooled_72": pooled_summary,
        "paired_vs_flat_dense": paired_vs_flat,
        "paired_vs_dense_bm25_rrf": paired_vs_rrf,
        "diagnostic_pairs": extra_pairs,
    }


def stage1_cpu(expected_sha: str) -> None:
    verify_freeze(expected_sha)
    t0 = time.monotonic()
    tokenizer = reader_mod.load_tokenizer()
    bundles = {name: load_panel_bundle(name, tokenizer) for name in (*smoke.PANELS, "loong_paper")}
    persp_path = DATA_OUT / "perspectives_nomic.npy"
    persp = np.load(persp_path, allow_pickle=False).astype(np.float32) if persp_path.exists() else None
    by_panel = run_latent_suite(bundles, perspective_vecs=persp)
    agg = compute_pooled_and_paired(by_panel, bundles)
    out_dir = DATA_OUT / expected_sha[:16]
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json_overwrite(
        out_dir / "stage1_latent_summary.json",
        {
            "freeze_sha256": expected_sha,
            "wall_s": round(time.monotonic() - t0, 3),
            "gpu_s": 0.0,
            "training_tokens": 0,
            "loong_descriptive": {k: v["round2_summary"] for k, v in by_panel["loong_paper"].items()},
            **agg,
        },
    )
    print(f"Stage 1 CPU latent suite done in {time.monotonic()-t0:.2f}s -> {out_dir / 'stage1_latent_summary.json'}", flush=True)
    for key in (
        "flat_dense|s1|U=20",
        "dense_bm25_rrf|s1|U=20",
        "b0_naive_span_residual|s2|U=20",
        "b1_latent_residual|s2|U=20",
        "b2_anchor_only|s2|U=20",
        "b2_latent_bridge|s2|U=20",
        "b2_shuffled_anchors|s2|U=20",
        "b2_latent_bridge|s3|U=20",
        "b3_latent_orth_bridge|s2|U=20",
        "b4_latent_dual_bank|s2|U=20",
        "static_iso_late_interleave|s1|U=20",
    ):
        row = agg["pooled_72"][key]["round2_pooled"]
        p_d = agg["paired_vs_flat_dense"].get(key, {})
        print(
            f"  {key:38s}: comp={row['complete']:2d}/72 hits={row['hits']:3d}/182 zo={row['zero_overlap']:2d} auth={row['authority']:2d} "
            f"delta={p_d.get('complete_delta', 0):+d} ({p_d.get('wins', 0)}W/{p_d.get('losses', 0)}L)",
            flush=True,
        )


def run_gpu_all(expected_sha: str) -> None:
    verify_freeze(expected_sha)
    t0 = time.monotonic()
    tokenizer = reader_mod.load_tokenizer()
    bundles = {name: load_panel_bundle(name, tokenizer) for name in (*smoke.PANELS, "loong_paper")}

    gpu_enc = LiveNomicGPU()

    # 1. Live Nomic query-encoder parity check against all 72 cached SMOKE task queries!
    parity_rows = []
    for pname in smoke.PANELS:
        b = bundles[pname]
        q_texts = [b["panel"]["tasks"][e["index"]]["question"] for e in b["r2_entries"]]
        cached_q = np.stack([b["queries"][e["index"]] for e in b["r2_entries"]], axis=0)
        live_q = gpu_enc.encode_queries(q_texts)
        cos = (cached_q * live_q).sum(axis=1)
        # Check exact top-20 rank overlap
        bank: CorpusBank = b["bank"]
        top20_match = 0
        for i in range(len(q_texts)):
            r_c = np.lexsort((bank.tie_rank, -(bank.vectors @ cached_q[i])))[:20]
            r_l = np.lexsort((bank.tie_rank, -(bank.vectors @ live_q[i])))[:20]
            top20_match += int(np.array_equal(r_c, r_l))
        parity_rows.append({
            "panel": pname,
            "n": len(q_texts),
            "min_cos": float(cos.min()),
            "mean_cos": float(cos.mean()),
            "exact_top20_matches": top20_match,
        })
        print(f"[Parity] {pname}: min_cos={cos.min():.6f} mean_cos={cos.mean():.6f} exact_top20={top20_match}/{len(q_texts)}", flush=True)
        if float(cos.min()) < 0.998:
            raise RuntimeError(f"Live Nomic query parity failed on {pname}: min_cos={cos.min()}")

    # 2. Encode the 4 fixed corpus-agnostic perspective vectors
    persp_texts = [desc for _, desc in PERSPECTIVE_PROMPTS]
    persp_vecs = gpu_enc.encode_queries(persp_texts)
    persp_path = DATA_OUT / "perspectives_nomic.npy"
    persp_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(persp_path, persp_vecs.astype(np.float32), allow_pickle=False)

    # 3. Full latent suite (including c1_multi_interp_latent now that perspectives are encoded!)
    print("[Stage 1+2] Running full latent suite...", flush=True)
    latent_by_panel = run_latent_suite(bundles, perspective_vecs=persp_vecs)

    # 4. Full LLM + Hybrid suite on the 3 SMOKE panels + Loong descriptive panel
    qcache = QueryEmbeddingCache(DATA_OUT / "query_embeddings_nomic.npz")
    backend = ClaudeCLIBackend(model=DEFAULT_MODEL, cache_dir=DATA_OUT / "llm_cache")
    llm_out = _batch_llm_and_encode(bundles, backend, qcache, gpu_enc, llm_workers=6)

    # Merge latent + LLM per-panel results
    merged: dict[str, dict[str, Any]] = {}
    for pname in bundles:
        merged[pname] = {**latent_by_panel[pname], **llm_out["by_panel"].get(pname, {})}

    agg = compute_pooled_and_paired(merged, bundles)
    out_dir = DATA_OUT / expected_sha[:16]
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt = {
        "freeze_sha256": expected_sha,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.monotonic() - t0, 3),
        "training_tokens": 0,
        "gpu_encoder": {
            "model": SPECS["nomic"],
            "load_s": round(gpu_enc.load_s, 3),
            "encode_s": round(gpu_enc.total_s, 3),
            "queries_encoded": gpu_enc.total_queries,
            "tokens_encoded": gpu_enc.total_tokens,
            "peak_cuda_reserved_bytes": gpu_enc.peak_reserved_bytes(),
        },
        "live_query_parity": parity_rows,
        "llm_stats": llm_out["llm_stats"],
        "loong_descriptive": {k: v["round2_summary"] for k, v in merged["loong_paper"].items()},
        "icici_revision_audits": {
            k: v.get("icici_revision_audit", {})
            for k, v in merged["icici_rehearsal"].items()
            if v.get("icici_revision_audit")
        },
        **agg,
    }
    _write_json_overwrite(out_dir / "full_smoke_results.json", receipt)
    # Also save compact per-task traces for deeper error analysis
    _write_json_overwrite(
        out_dir / "full_smoke_per_task.json",
        {
            p: {k: {"round2": v["per_task_round2"], "smoke": v["per_task_smoke"]} for k, v in cells.items()}
            for p, cells in merged.items()
        },
    )
    if os.environ.get("ASTRA_QUEUE_OUTCOME"):
        Path(os.environ["ASTRA_QUEUE_OUTCOME"]).write_text(f"ran {out_dir / 'full_smoke_results.json'}\n", encoding="utf-8")
    print(f"DONE full SMOKE evaluation in {time.monotonic()-t0:.1f}s -> {out_dir / 'full_smoke_results.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "verify", "stage1_cpu", "run_gpu_all"))
    parser.add_argument("--freeze-sha")
    args = parser.parse_args()
    if args.stage == "freeze":
        do_freeze()
    elif args.stage == "verify":
        if not args.freeze_sha:
            parser.error("verify requires --freeze-sha")
        verify_freeze(args.freeze_sha)
        print("FREEZE VERIFIED OK", flush=True)
    elif args.stage == "stage1_cpu":
        if not args.freeze_sha:
            parser.error("stage1_cpu requires --freeze-sha")
        smoke.cpu_guard(lambda: stage1_cpu(args.freeze_sha), allow_gpu_overlap=True)
    elif args.stage == "run_gpu_all":
        if not args.freeze_sha:
            parser.error("run_gpu_all requires --freeze-sha")
        run_gpu_all(args.freeze_sha)


if __name__ == "__main__":
    main()
