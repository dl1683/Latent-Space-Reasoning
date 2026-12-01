"""Frozen staged SMOKE D2-v4 evaluation for the NEXT-NEED component (0 GPU-h, CPU FP32 Nomic).

Stages:
  freeze      Write FREEZE.json pinning all code, protocol, data, labels, caches & model files.
  verify      Verify FREEZE.json and every pinned SHA-256 digest.
  stage1_cpu  Parity-check CPU FP32 Nomic against all 72 cached SMOKE queries (min_cos >= 0.999),
              encode the 4 fixed corpus-agnostic perspective vectors, and score all zero-LLM latent
              arms + flat/lexical/shuffled/replay controls across U in {20, 50, 100} and tok=2048.
  run_all     Run Stage 1 (all latent/flat arms) + batched Claude Haiku LLM arms (owner's simplest
              single-query follow-up a0 + matched no-witness control, multi-query follow-up a1/a2,
              shuffled-witness control, multi-interp c2, and hybrids h1/h2/h3), scoring both the
              full 72-task SMOKE panel and the strictly pilot-source-disjoint SMOKE slice.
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
import threading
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
from encode import MAX_TOKENS, PREFIXES, SPECS, local_path
from lexical import TOKEN, words

smoke.np = np

from experiments.atlas_lane.components.next_need import (
    BM25Index,
    ClaudeCLIBackend,
    CorpusBank,
    DEFAULT_MODEL,
    NextNeedQuery,
    NextNeedResult,
    OpenLedger,
    PERSPECTIVE_PROMPTS,
    ReadUnit,
    combine_query_rankings,
    next_needs,
    paired_comparison,
    run_retrieval_loop,
    score_open_ledger_round2,
    score_open_ledger_smoke,
    summarize_round2_rows,
    summarize_smoke_rows,
    tie_ranks_from_keys,
    token_schedule,
    unit_schedule,
)
from experiments.atlas_lane.components.next_need.loop import _stream_unique_candidates

DATA_OUT = smoke.DATA / "components/next_need"
FREEZE_PATH = HERE / "FREEZE.json"
PROTOCOL_PATH = HERE / "PROTOCOL.md"
P10_SHA = "8675c302de0f7f25b0a0b4fd881082364e9a9b7a982b3e20bfc75b7f1644260a"
P10_DIR = smoke.DATA / "probes/envelope" / P10_SHA
NOMIC_CODE = "7710840340a098cfb869c4f65e87cf2b1b70caca"
UNIT_BUDGETS = (20, 50, 100)
TOKEN_BUDGET = 2048
RAM_ADMIT_LIMIT = 50.0e9
RAM_HARD_LIMIT = 57.5e9
DECLARED_PEAK_BYTES = 4.0e9
SEED = 371


def _admit_ram() -> None:
    vm = psutil.virtual_memory()
    used = vm.total - vm.available
    if used + DECLARED_PEAK_BYTES > RAM_ADMIT_LIMIT:
        raise MemoryError(
            f"Host RAM admission refused: used={used/1e9:.2f}GB + declared={DECLARED_PEAK_BYTES/1e9:.1f}GB > 50 GB"
        )


def _guard_ram() -> None:
    vm = psutil.virtual_memory()
    if (vm.total - vm.available) >= RAM_HARD_LIMIT:
        raise MemoryError("Host RAM hard guard reached 57.5 GB")


def _platform() -> dict[str, Any]:
    return {
        "python": sys.version,
        **{k: metadata.version(k) for k in ("numpy", "torch", "transformers", "tokenizers", "psutil")},
    }


def _write_json_overwrite(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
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
    for part in (
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.txt",
    ):
        files.append(nomic_root / part)
    nomic_code = nomic_root.parents[2] / "models--nomic-ai--nomic-bert-2048/snapshots" / NOMIC_CODE
    for part in ("configuration_hf_nomic_bert.py", "modeling_hf_nomic_bert.py"):
        files.append(nomic_code / part)
    for part in ("tokenizer.json", "tokenizer_config.json"):
        files.append(reader_mod.LAYA / "tokenizer" / part)
    return files


def do_freeze(allow_update: bool = False) -> str:
    if FREEZE_PATH.exists() and not allow_update:
        raise FileExistsError(f"{FREEZE_PATH} already exists; pass --update explicitly if intentional")
    files = freeze_files()
    hashes = {str(p.resolve()): smoke.digest(p) for p in files}
    payload = {
        "stage": "next_need_smoke_v2b_transport",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "panels": list(smoke.PANELS),
        "descriptive_panels": ["loong_paper"],
        "unit_budgets": list(UNIT_BUDGETS),
        "token_budget": TOKEN_BUDGET,
        "encoder": SPECS["nomic"],
        "encoder_device": "cpu_fp32_4threads",
        "llm_model": DEFAULT_MODEL,
        "llm_disable_thinking": True,
        "p10_late_freeze_sha256": P10_SHA,
        "runtime": _platform(),
        "sha256": hashes,
    }
    _write_json_overwrite(FREEZE_PATH, payload)
    sha = smoke.digest(FREEZE_PATH)
    print(f"FREEZE_SHA256={sha}", flush=True)
    return sha


def verify_freeze(expected_sha: str) -> dict[str, Any]:
    smoke.check_hash(FREEZE_PATH, expected_sha)
    manifest = smoke.read_json(FREEZE_PATH)
    for path_str, digest in manifest["sha256"].items():
        smoke.check_hash(Path(path_str), digest)
    return manifest


def _task_gold_docs(entry: dict[str, Any], panel: dict[str, Any]) -> set[str]:
    units = panel["units"]
    docs = {units[u]["document_id"] for need in entry["needs"] for alt in need["alternatives"] for u in alt}
    if not docs:
        task_row = panel["tasks"][entry["index"]]
        docs = {doc for g in task_row.get("groups", ()) for doc in g.get("docs", ())}
    return docs


def _pilot_disjoint_mask(name: str, r2_entries: list[dict[str, Any]], panel: dict[str, Any]) -> dict[str, Any]:
    """Identify SMOKE tasks whose gold documents have zero overlap with non-SMOKE dev tasks."""
    smoke_ids = {e["id"] for e in r2_entries}
    non_smoke_docs: set[str] = set()
    for t in panel["tasks"]:
        if t["id"] not in smoke_ids:
            for g in t.get("groups", ()):
                non_smoke_docs.update(g.get("docs", ()))
    disjoint_ids = []
    overlapping_ids = []
    for e in r2_entries:
        gdocs = _task_gold_docs(e, panel)
        if gdocs.isdisjoint(non_smoke_docs):
            disjoint_ids.append(e["id"])
        else:
            overlapping_ids.append(e["id"])
    return {
        "panel": name,
        "total_tasks": len(r2_entries),
        "disjoint_tasks": len(disjoint_ids),
        "overlapping_tasks": len(overlapping_ids),
        "disjoint_ids": disjoint_ids,
        "overlapping_ids": overlapping_ids,
    }


def _source_clusters(entries: list[dict[str, Any]], panel: dict[str, Any]) -> list[int]:
    """Group tasks that share any gold source document into connected components."""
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
        for d in _task_gold_docs(entry, panel):
            if d in doc_owner:
                union(i, doc_owner[d])
            else:
                doc_owner[d] = i
    roots = [find(i) for i in range(len(entries))]
    remap = {r: k for k, r in enumerate(sorted(set(roots)))}
    return [remap[r] for r in roots]


def source_disjoint_derangement(entries: list[dict[str, Any]], panel: dict[str, Any]) -> tuple[list[int], int]:
    """Deterministic derangement minimizing shared gold documents between task i and donor pi(i)."""
    n = len(entries)
    if n <= 1:
        return list(range(n)), 0
    doc_sets = [_task_gold_docs(e, panel) for e in entries]
    # Build bipartite preference: prefer disjoint gold-doc donors first, deterministic cyclic order.
    used: set[int] = set()
    perm = [-1] * n
    # Process tasks with most gold-doc conflicts first for exact disjoint matching.
    conflict_order = sorted(
        range(n),
        key=lambda i: (-sum(1 for j in range(n) if j != i and not doc_sets[i].isdisjoint(doc_sets[j])), i),
    )
    for i in conflict_order:
        candidates = [(i + k) % n for k in range(1, n)]
        pick = next((j for j in candidates if j not in used and doc_sets[i].isdisjoint(doc_sets[j])), None)
        if pick is None:
            pick = min(
                (j for j in candidates if j not in used),
                key=lambda j: (len(doc_sets[i] & doc_sets[j]), (j - i) % n),
            )
        perm[i] = pick
        used.add(pick)
    shared = sum(1 for i, j in enumerate(perm) if not doc_sets[i].isdisjoint(doc_sets[j]))
    return perm, shared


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

    clusters = _source_clusters(r2_entries, panel)
    derange, derange_shared = source_disjoint_derangement(r2_entries, panel)
    disjoint_info = _pilot_disjoint_mask(name, r2_entries, panel)

    return {
        "name": name,
        "panel": panel,
        "bank": bank,
        "queries": queries,
        "evaluator": evaluator,
        "r2_entries": r2_entries,
        "smoke_entries": smoke_entries,
        "clusters": clusters,
        "derange": derange,
        "derange_shared_doc_pairs": derange_shared,
        "pilot_disjoint": disjoint_info,
    }


def _icici_authority_coverage_audit(bundle: dict[str, Any], ledgers: list[OpenLedger]) -> dict[str, Any]:
    """Audit ICICI tasks where authority needs were satisfied vs missed."""
    if bundle["name"] != "icici_rehearsal":
        return {}
    sat_auth_tasks = []
    miss_auth_tasks = []
    for entry, led in zip(bundle["r2_entries"], ledgers, strict=True):
        opened_set = set(led.opened)
        auth_needs = [n for n in entry["needs"] if n["authority"]]
        if not auth_needs:
            continue
        ok = all(
            any(alt and all(u in opened_set for u in alt) for alt in n["alternatives"])
            for n in auth_needs
        )
        (sat_auth_tasks if ok else miss_auth_tasks).append(entry["id"])
    return {
        "authority_tasks_complete": len(sat_auth_tasks),
        "authority_tasks_total": len(sat_auth_tasks) + len(miss_auth_tasks),
        "completed_authority_ids": sat_auth_tasks,
        "missed_authority_ids": miss_auth_tasks,
    }


class QueryEmbeddingCache:
    """Float32 disk-backed cache of Nomic v1.5 query embeddings pinned to encoder/prefix/dtype."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.provenance = f"{SPECS['nomic'][0]}@{SPECS['nomic'][1]}|{PREFIXES['nomic'][1]}|max={MAX_TOKENS}|fp32"
        self.vectors: dict[str, np.ndarray] = {}
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                keys = z["keys"].tolist()
                arr = z["vectors"].astype(np.float32)
                for k, v in zip(keys, arr, strict=True):
                    self.vectors[str(k)] = v

    def key(self, text: str) -> str:
        return sha256(f"{self.provenance}\0{text}".encode("utf-8")).hexdigest()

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
        arr = (
            np.stack([self.vectors[k] for k in keys], axis=0).astype(np.float32)
            if keys
            else np.zeros((0, 768), dtype=np.float32)
        )
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp.npz")
        with tmp.open("wb") as f:
            np.savez(f, keys=np.array(keys), vectors=arr)
        tmp.replace(self.path)


class LiveNomicCPU:
    """Zero-GPU-h, 4-thread CPU FP32 Nomic v1.5 query encoder matching probes/space/encode.py."""

    def __init__(self, batch_size: int = 32) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        _admit_ram()
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        t0 = time.monotonic()
        path = local_path("nomic")
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.tok.padding_side = "right"
        self.model = AutoModel.from_pretrained(
            path,
            local_files_only=True,
            dtype=torch.float32,
            trust_remote_code=True,
            code_revision=NOMIC_CODE,
        ).eval()
        self.load_s = time.monotonic() - t0
        self.torch = torch
        self.batch_size = int(batch_size)
        self.prefix = PREFIXES["nomic"][1]
        self.total_queries = 0
        self.total_tokens = 0
        self.total_s = 0.0

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)
        _guard_ram()
        t0 = time.monotonic()
        order = sorted(range(len(texts)), key=lambda i: (len(texts[i]), i))
        out = np.empty((len(texts), 768), dtype=np.float32)
        toks_total = 0
        with self.torch.inference_mode():
            for start in range(0, len(order), self.batch_size):
                _guard_ram()
                idxs = order[start : start + self.batch_size]
                batch = self.tok(
                    [self.prefix + texts[i] for i in idxs],
                    padding=True,
                    truncation=True,
                    max_length=MAX_TOKENS,
                    return_tensors="pt",
                )
                mask = batch["attention_mask"]
                toks_total += int(mask.sum().item())
                hidden = self.model(**batch).last_hidden_state
                m = mask.unsqueeze(-1).float()
                pooled = (hidden.float() * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
                vecs = self.torch.nn.functional.normalize(pooled, dim=-1).numpy().astype(np.float32)
                out[idxs] = vecs
        if not np.isfinite(out).all():
            raise RuntimeError("Non-finite query embedding from LiveNomicCPU")
        dt = time.monotonic() - t0
        self.total_queries += len(texts)
        self.total_tokens += toks_total
        self.total_s += dt
        return out


def verify_cpu_nomic_parity(bundles: dict[str, dict[str, Any]], enc: LiveNomicCPU) -> list[dict[str, Any]]:
    """Verify live CPU FP32 Nomic matches all 72 cached GPU SMOKE queries (min_cos >= 0.999)."""
    parity_rows = []
    for pname in smoke.PANELS:
        b = bundles[pname]
        q_texts = [b["panel"]["tasks"][e["index"]]["question"] for e in b["r2_entries"]]
        cached_q = np.stack([b["queries"][e["index"]] for e in b["r2_entries"]], axis=0)
        live_q = enc.encode_queries(q_texts)
        cos = (cached_q * live_q).sum(axis=1)
        bank: CorpusBank = b["bank"]
        top20_match = 0
        for i in range(len(q_texts)):
            r_c = np.lexsort((bank.tie_rank, -(bank.vectors @ cached_q[i])))[:20]
            r_l = np.lexsort((bank.tie_rank, -(bank.vectors @ live_q[i])))[:20]
            top20_match += int(np.array_equal(r_c, r_l))
        row = {
            "panel": pname,
            "n": len(q_texts),
            "min_cos": float(cos.min()),
            "mean_cos": float(cos.mean()),
            "exact_top20_matches": top20_match,
        }
        parity_rows.append(row)
        print(
            f"[Parity CPU-FP32 vs GPU-cached] {pname}: min_cos={row['min_cos']:.6f} "
            f"mean_cos={row['mean_cos']:.6f} exact_top20={top20_match}/{len(q_texts)}",
            flush=True,
        )
        if row["min_cos"] < 0.999:
            raise RuntimeError(f"Live CPU Nomic query parity failed on {pname}: min_cos={row['min_cos']}")
    return parity_rows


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
) -> dict[str, Any]:
    bank: CorpusBank = bundle["bank"]
    ev = bundle["evaluator"]

    def make_ru(uid: int, step_idx: int) -> ReadUnit:
        lv = None if bank.late_vectors is None else bank.late_vectors[uid]
        return ReadUnit(
            index=uid,
            vector=bank.vectors[uid],
            late_vector=lv,
            text=None,
            source=None,
            step=step_idx,
            tie_key=int(bank.tie_rank[uid]),
        )

    r2_rows, sm_rows, ledgers = [], [], []
    for task_pos, (r2_e, sm_e) in enumerate(zip(bundle["r2_entries"], bundle["smoke_entries"], strict=True)):
        _guard_ram()
        step_fn = step_fn_factory(task_pos, r2_e, steps, budget_units, budget_tokens)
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
        out["icici_authority_audit"] = _icici_authority_coverage_audit(bundle, ledgers)
    return out


def build_latent_arm_specs(
    bundle: dict[str, Any],
    *,
    perspective_vecs: np.ndarray,
) -> dict[str, tuple[Any, str, str, tuple[int, ...]]]:
    """Return map: arm_name -> (step_fn_factory, retrieval_mode, fusion, allowed_steps)."""
    panel = bundle["panel"]
    bank: CorpusBank = bundle["bank"]
    queries = bundle["queries"]
    ev = bundle["evaluator"]
    derange = bundle["derange"]

    # Cache exact flat_dense rankings per task so shuffled_anchors gets exact matched-schedule donor prefixes.
    flat_rankings: list[np.ndarray] = []
    for entry in bundle["r2_entries"]:
        q = queries[entry["index"]]
        flat_rankings.append(np.lexsort((bank.tie_rank, -(bank.vectors @ q))))

    def donor_prefix_reads(donor_pos: int, steps: int, budget_units: int | None, budget_tokens: int | None) -> list[ReadUnit]:
        rk = flat_rankings[donor_pos]
        if budget_units is not None:
            k1 = unit_schedule(budget_units, steps)[0]
            chosen = [int(u) for u in rk[:k1]]
        else:
            assert budget_tokens is not None
            cap1 = token_schedule(budget_tokens, steps)[0]
            chosen = []
            tot = 0
            for u in rk:
                _, _, dt = ev.cost(int(u))
                if tot + int(dt) > cap1:
                    break
                tot += int(dt)
                chosen.append(int(u))
        return [
            ReadUnit(index=u, vector=bank.vectors[u], step=1, tie_key=int(bank.tie_rank[u]))
            for u in chosen
        ]

    def flat_factory(task_pos, entry, steps, bu, bt):
        q = queries[entry["index"]]
        qtxt = panel["tasks"][entry["index"]]["question"]
        return lambda step, reads, prev: NextNeedResult(
            "flat", step, (NextNeedQuery(1, "original", qtxt, q, 1.0, (), "original"),), {"used_text": False}
        )

    def flat_late_factory(task_pos, entry, steps, bu, bt):
        q = queries[entry["index"]]
        return lambda step, reads, prev: NextNeedResult(
            "flat_late", step, (NextNeedQuery(1, "original_late", None, q, 1.0, (), "late", bank="late"),), {"used_text": False}
        )

    def static_iso_late_factory(task_pos, entry, steps, bu, bt):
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
        def factory(task_pos, entry, steps, bu, bt):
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

    def shuffled_anchors_factory(task_pos, entry, steps, bu, bt):
        q = queries[entry["index"]]
        donor_reads = donor_prefix_reads(derange[task_pos], steps, bu, bt)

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

    return {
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
        "c1_multi_interp_latent": (latent_mode_factory("multi_interp_latent", max_q=5, step1_mode="multi_interp_latent"), "dense", "round_robin", (1,)),
        "c1_multi_interp_latent_plus_b2": (latent_mode_factory("latent_bridge", max_q=6, step1_mode="multi_interp_latent"), "dense", "round_robin", (2, 3)),
    }


def run_latent_suite(
    bundles: dict[str, dict[str, Any]],
    *,
    perspective_vecs: np.ndarray,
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
                    )
        print(f"  Finished latent suite on {pname} ({len(by_panel[pname])} cells)", flush=True)
    return dict(by_panel)


def _batch_llm_and_encode(
    bundles: dict[str, dict[str, Any]],
    backend: ClaudeCLIBackend,
    qcache: QueryEmbeddingCache,
    cpu_enc: LiveNomicCPU,
    *,
    llm_workers: int = 8,
) -> dict[str, Any]:
    """Run all LLM arms in crisp batched waves with transient-only text readout and CPU encoding."""
    results: dict[str, dict[str, Any]] = defaultdict(dict)
    llm_stats = {
        "logical_calls": 0,
        "live_calls": 0,
        "cached_calls": 0,
        "failed_attempts": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "thinking_tokens": 0,
        "live_cost_usd": 0.0,
        "replayed_cost_usd": 0.0,
    }
    smoke_names = list(smoke.PANELS)
    all_names = list(bundles.keys())

    def track_meta(meta: dict[str, Any]) -> None:
        calls = int(meta.get("llm_calls", 0))
        cached = bool(meta.get("llm_cached", False))
        llm_stats["logical_calls"] += calls
        llm_stats["cached_calls"] += int(cached) if calls else 0
        llm_stats["live_calls"] += int(not cached) if calls else 0
        llm_stats["failed_attempts"] += int(meta.get("llm_failed_attempts", 0))
        llm_stats["input_tokens"] += int(meta.get("llm_input_tokens", 0))
        llm_stats["output_tokens"] += int(meta.get("llm_output_tokens", 0))
        llm_stats["thinking_tokens"] += int(meta.get("llm_thinking_tokens", 0))
        llm_stats["live_cost_usd"] += float(meta.get("llm_cost_usd", 0.0))
        llm_stats["replayed_cost_usd"] += float(meta.get("llm_replayed_cost_usd", 0.0))

    def ensure_encoded(texts: list[str]) -> int:
        miss = qcache.missing(texts)
        if miss:
            vecs = cpu_enc.encode_queries(miss)
            qcache.add(miss, vecs)
            qcache.save()
        return len(miss)

    def attach_vecs(res: NextNeedResult) -> tuple[NextNeedResult, int]:
        new_qs = []
        attached = 0
        for q in res.queries:
            if q.vector is not None:
                new_qs.append(q)
            else:
                assert q.query_text is not None
                v = qcache.get(q.query_text)
                assert v is not None
                attached += 1
                new_qs.append(
                    NextNeedQuery(q.rank, q.kind, q.query_text, v, q.weight, q.anchor_indices, q.rationale, q.bank)
                )
        return NextNeedResult(res.mode, res.step, tuple(new_qs), res.meta), attached

    # ------------------------------------------------------------------
    # Wave 1: (c2) LLM Multiple Interpretations for all 80 tasks (step 1)
    # ------------------------------------------------------------------
    interp_by_task: dict[tuple[str, str], NextNeedResult] = {}
    wave1_jobs = [
        (pname, bundles[pname]["panel"]["tasks"][e["index"]]["question"], e["id"], bundles[pname]["queries"][e["index"]])
        for pname in all_names
        for e in bundles[pname]["r2_entries"]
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
    for k in list(interp_by_task):
        interp_by_task[k], _ = attach_vecs(interp_by_task[k])

    # Score (c2) 1-shot dense + RRF & (h2) c2 + b2_latent_bridge across ALL budgets (0 extra LLM calls!)
    for pname in all_names:
        bundle = bundles[pname]
        bank: CorpusBank = bundle["bank"]
        queries = bundle["queries"]

        def c2_factory(task_pos, entry, steps, bu, bt, pn=pname):
            res1 = interp_by_task[(pn, entry["id"])]
            return lambda step, reads, prev: res1

        def h2_factory(task_pos, entry, steps, bu, bt, pn=pname):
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
                    max_queries=5,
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
    # Batched multi-step LLM loop runner (transient text readout only!)
    # ------------------------------------------------------------------
    def run_llm_multistep_arm(
        arm_name: str,
        *,
        panel_names: list[str],
        step1_kind: str,  # "flat" or "c2"
        followup_mode: str,  # "llm_followup_simple", "llm_followup_no_witness", "llm_followup", "llm_plus_latent"
        steps: int,
        budget_units: int | None,
        budget_tokens: int | None,
        retrieval_mode: str = "dense",
        shuffle_witnesses: bool = False,
        max_witnesses: int = 10,
        max_queries: int = 5,
        include_original: bool = True,
        drop_original_after_llm: bool = False,
    ) -> None:
        b_key = f"U={budget_units}" if budget_units is not None else f"tok={budget_tokens}"
        t_arm = time.monotonic()
        print(
            f"[LLM Multi-Step] {arm_name} | panels={len(panel_names)} | s{steps} | {b_key} | ret={retrieval_mode}...",
            flush=True,
        )
        sched = unit_schedule(budget_units, steps) if budget_units is not None else token_schedule(int(budget_tokens), steps)
        states: list[dict[str, Any]] = []
        for pname in panel_names:
            bundle = bundles[pname]
            panel = bundle["panel"]
            queries = bundle["queries"]
            derange = bundle["derange"]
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
                    "opened_steps": [],  # list of (uid, step_idx) ONLY — zero persistent text!
                    "prev_queries": [],
                    "cum_tok_cap": 0,
                })

        by_panel_states: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for st in states:
            by_panel_states[st["pname"]].append(st)

        def materialize_transient_reads(bundle: dict[str, Any], opened_steps: list[tuple[int, int]], need_text: bool) -> list[ReadUnit]:
            """Resolve verified text transiently ONLY for LLM prompt creation, never stored in state."""
            bank: CorpusBank = bundle["bank"]
            units = bundle["panel"]["units"]
            sources = bundle["panel"]["sources"]
            out = []
            for uid, step_idx in opened_steps:
                lv = None if bank.late_vectors is None else bank.late_vectors[uid]
                if need_text:
                    u = units[uid]
                    out.append(
                        ReadUnit(
                            index=uid,
                            vector=bank.vectors[uid],
                            late_vector=lv,
                            text=u["text"],
                            source=sources[u["document_id"]]["title"],
                            step=step_idx,
                            tie_key=int(bank.tie_rank[uid]),
                        )
                    )
                else:
                    out.append(
                        ReadUnit(
                            index=uid,
                            vector=bank.vectors[uid],
                            late_vector=lv,
                            text=None,
                            source=None,
                            step=step_idx,
                            tie_key=int(bank.tie_rank[uid]),
                        )
                    )
            return out

        def apply_step_opening(st: dict[str, Any], res: NextNeedResult, step_idx: int, allowance: int, extra_enc: int = 0) -> None:
            t_s = time.monotonic()
            bundle = st["bundle"]
            bank: CorpusBank = bundle["bank"]
            ev = bundle["evaluator"]
            led: OpenLedger = st["ledger"]
            led.llm_calls += int(res.meta.get("llm_calls", 0))
            led.llm_input_tokens += int(res.meta.get("llm_input_tokens", 0))
            led.llm_output_tokens += int(res.meta.get("llm_output_tokens", 0))
            led.llm_thinking_tokens += int(res.meta.get("llm_thinking_tokens", 0))
            led.llm_cost_usd += float(res.meta.get("llm_cost_usd", 0.0))
            led.llm_replayed_cost_usd += float(res.meta.get("llm_replayed_cost_usd", 0.0))
            led.encode_calls += int(res.meta.get("encode_calls", 0)) + extra_enc
            led.num_queries_executed += len(res.queries)
            for q in res.queries:
                if q.query_text:
                    st["prev_queries"].append(q.query_text)
                    led.queries_executed.append(q.query_text)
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
                    st["opened_steps"].append((uid, step_idx))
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
                    st["opened_steps"].append((uid, step_idx))
                    opened_now += 1
            led.step_counts.append(opened_now)
            led.wall_s += float(res.meta.get("wall_s", 0.0)) + (time.monotonic() - t_s)

        # Step 1
        for st in states:
            if step1_kind == "flat":
                res1 = NextNeedResult(
                    "flat",
                    1,
                    (NextNeedQuery(1, "original", st["question"], st["qvec"], 1.0, (), "original"),),
                    {"used_text": False},
                )
            else:
                res1 = interp_by_task[(st["pname"], st["r2_e"]["id"])]
            apply_step_opening(st, res1, 1, sched[0])

        # Steps 2..steps
        for step_idx in range(2, steps + 1):
            allowance = sched[step_idx - 1]
            # Snapshot opened_steps before step execution so shuffled witnesses see exact matched donor step state.
            donor_snap = {
                pname: [list(s["opened_steps"]) for s in pstates]
                for pname, pstates in by_panel_states.items()
            }

            def _call_followup(st: dict[str, Any]):
                src_opened = (
                    donor_snap[st["pname"]][st["donor_pos"]]
                    if shuffle_witnesses
                    else st["opened_steps"]
                )
                need_txt = followup_mode != "llm_followup_no_witness"
                # Transient text resolution — discarded immediately when this call returns.
                rus = materialize_transient_reads(st["bundle"], src_opened, need_text=need_txt)
                cfg: dict[str, Any] = {
                    "max_witnesses": max_witnesses,
                    "max_chars_per_unit": 450,
                    "include_original": include_original,
                }
                if followup_mode in ("llm_followup_simple", "llm_followup_no_witness"):
                    cfg["max_queries"] = max_queries
                res = next_needs(
                    st["question"],
                    rus,
                    mode=followup_mode,
                    task_vector=st["qvec"],
                    max_queries=max_queries,
                    previous_queries=tuple(st["prev_queries"]),
                    llm_fn=backend,
                    embed_fn=None,
                    corpus_mean=st["bundle"]["bank"].corpus_mean,
                    step=step_idx,
                    config=cfg,
                )
                if drop_original_after_llm:
                    gen_only = tuple(
                        NextNeedQuery(i, q.kind, q.query_text, q.vector, q.weight, q.anchor_indices, q.rationale, q.bank)
                        for i, q in enumerate((q for q in res.queries if q.kind != "original"), start=1)
                    )
                    if gen_only:
                        res = NextNeedResult(res.mode + "_pure", res.step, gen_only, res.meta)
                return res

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
                res_vec, n_att = attach_vecs(res)
                apply_step_opening(st, res_vec, step_idx, allowance, extra_enc=n_att)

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
                out["icici_authority_audit"] = _icici_authority_coverage_audit(bundles[pname], [st["ledger"] for st in pstates])
            results[pname][f"{arm_name}|s{steps}|{b_key}"] = out
        print(
            f"  Done {arm_name}|s{steps}|{b_key} in {time.monotonic()-t_arm:.1f}s "
            f"(live_calls={llm_stats['live_calls']} cached={llm_stats['cached_calls']} live_usd=${llm_stats['live_cost_usd']:.3f})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # (a0) Owner's SIMPLEST loop (~10:15): 1 query follow-up after reading
    #      + exact matched no-witness control!
    # ------------------------------------------------------------------
    run_llm_multistep_arm("a0_simple_single_followup", panel_names=all_names, step1_kind="flat", followup_mode="llm_followup_simple", steps=2, budget_units=20, budget_tokens=None, max_witnesses=10, max_queries=1, include_original=False)
    run_llm_multistep_arm("a0_simple_single_followup", panel_names=smoke_names, step1_kind="flat", followup_mode="llm_followup_simple", steps=3, budget_units=20, budget_tokens=None, max_witnesses=10, max_queries=1, include_original=False)
    for bu, bt, mw in [(50, None, 12), (100, None, 12), (None, TOKEN_BUDGET, 10)]:
        run_llm_multistep_arm("a0_simple_single_followup", panel_names=smoke_names, step1_kind="flat", followup_mode="llm_followup_simple", steps=2, budget_units=bu, budget_tokens=bt, max_witnesses=mw, max_queries=1, include_original=False)

    # Matched no-witness control for a0 (same prompt/schedule/1-query budget, zero excerpts)
    for bu, bt in [(20, None), (50, None), (100, None), (None, TOKEN_BUDGET)]:
        run_llm_multistep_arm("a0_simple_no_witness", panel_names=smoke_names, step1_kind="flat", followup_mode="llm_followup_no_witness", steps=2, budget_units=bu, budget_tokens=bt, max_witnesses=0, max_queries=1, include_original=False)
    run_llm_multistep_arm("a0_simple_no_witness", panel_names=smoke_names, step1_kind="flat", followup_mode="llm_followup_no_witness", steps=3, budget_units=20, budget_tokens=None, max_witnesses=0, max_queries=1, include_original=False)

    # Simplest 1-query follow-up over dense+BM25 RRF
    for bu, mw in [(20, 10), (50, 12), (100, 12)]:
        run_llm_multistep_arm("a0_simple_single_rrf", panel_names=smoke_names, step1_kind="flat", followup_mode="llm_followup_simple", steps=2, budget_units=bu, budget_tokens=None, retrieval_mode="dense_bm25_rrf", max_witnesses=mw, max_queries=1, include_original=False)

    # ------------------------------------------------------------------
    # (a1) Multi-query LLM follow-up (hedged + pure ablation + shuffled witness)
    # ------------------------------------------------------------------
    run_llm_multistep_arm("a1_llm_followup", panel_names=all_names, step1_kind="flat", followup_mode="llm_followup", steps=2, budget_units=20, budget_tokens=None, max_witnesses=10, max_queries=5, include_original=True)
    run_llm_multistep_arm("a1_llm_followup", panel_names=smoke_names, step1_kind="flat", followup_mode="llm_followup", steps=3, budget_units=20, budget_tokens=None, max_witnesses=10, max_queries=5, include_original=True)
    for bu, bt, mw in [(50, None, 12), (100, None, 12), (None, TOKEN_BUDGET, 10)]:
        run_llm_multistep_arm("a1_llm_followup", panel_names=smoke_names, step1_kind="flat", followup_mode="llm_followup", steps=2, budget_units=bu, budget_tokens=bt, max_witnesses=mw, max_queries=5, include_original=True)

    # Pure 4-query LLM follow-up (no original anchor in step 2 — 100% cache reuse from a1!)
    for bu, bt, mw in [(20, None, 10), (50, None, 12), (100, None, 12), (None, TOKEN_BUDGET, 10)]:
        run_llm_multistep_arm("a1_llm_followup_pure", panel_names=smoke_names, step1_kind="flat", followup_mode="llm_followup", steps=2, budget_units=bu, budget_tokens=bt, max_witnesses=mw, max_queries=5, include_original=True, drop_original_after_llm=True)

    # Source-disjoint matched-schedule shuffled-witness control for a1 at primary U=20 s2
    run_llm_multistep_arm("a1_shuffled_witness", panel_names=smoke_names, step1_kind="flat", followup_mode="llm_followup", steps=2, budget_units=20, budget_tokens=None, shuffle_witnesses=True, max_witnesses=10, max_queries=5, include_original=True)

    # (a2) Multi-query LLM follow-up over dense+BM25 RRF
    for bu, mw in [(20, 10), (50, 12), (100, 12)]:
        run_llm_multistep_arm("a2_llm_followup_rrf", panel_names=smoke_names, step1_kind="flat", followup_mode="llm_followup", steps=2, budget_units=bu, budget_tokens=None, retrieval_mode="dense_bm25_rrf", max_witnesses=mw, max_queries=5, include_original=True)

    # (h1) Multi-interp step 1 + LLM follow-up step 2/3
    run_llm_multistep_arm("h1_interp_plus_llm", panel_names=smoke_names, step1_kind="c2", followup_mode="llm_followup", steps=2, budget_units=20, budget_tokens=None, max_witnesses=10, max_queries=5, include_original=True)
    run_llm_multistep_arm("h1_interp_plus_llm", panel_names=smoke_names, step1_kind="c2", followup_mode="llm_followup", steps=3, budget_units=20, budget_tokens=None, max_witnesses=10, max_queries=5, include_original=True)

    # (h3) Interleaved LLM follow-up + latent bridge (100% cache reuse from a1 at step 2!)
    for bu, bt, mw in [(20, None, 10), (50, None, 12), (100, None, 12), (None, TOKEN_BUDGET, 10)]:
        run_llm_multistep_arm("h3_llm_plus_latent", panel_names=smoke_names, step1_kind="flat", followup_mode="llm_plus_latent", steps=2, budget_units=bu, budget_tokens=bt, max_witnesses=mw, max_queries=5, include_original=True)
    run_llm_multistep_arm("h3_llm_plus_latent", panel_names=smoke_names, step1_kind="flat", followup_mode="llm_plus_latent", steps=3, budget_units=20, budget_tokens=None, max_witnesses=10, max_queries=5, include_original=True)

    return {"by_panel": dict(results), "llm_stats": llm_stats}


def compute_pooled_and_paired(
    all_by_panel: dict[str, dict[str, Any]],
    bundles: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Pool the 3 SMOKE panels (72 tasks) AND strictly pilot-source-disjoint slice."""
    smoke_panels = list(smoke.PANELS)
    all_keys = sorted(set.intersection(*(set(all_by_panel[p].keys()) for p in smoke_panels)))
    pooled_summary: dict[str, Any] = {}
    disjoint_summary: dict[str, Any] = {}
    paired_vs_flat: dict[str, Any] = {}
    paired_vs_rrf: dict[str, Any] = {}
    disjoint_paired_vs_flat: dict[str, Any] = {}

    global_clusters: list[int] = []
    disjoint_flags: list[bool] = []
    offset = 0
    for p in smoke_panels:
        cs = bundles[p]["clusters"]
        global_clusters.extend([c + offset for c in cs])
        offset += (max(cs) + 1) if cs else 0
        dj_set = set(bundles[p]["pilot_disjoint"]["disjoint_ids"])
        disjoint_flags.extend([e["id"] in dj_set for e in bundles[p]["r2_entries"]])
    disjoint_clusters = [c for c, ok in zip(global_clusters, disjoint_flags, strict=True) if ok]

    for key in all_keys:
        arm, st_str, b_key = key.split("|")
        r2_rows = [row for p in smoke_panels for row in all_by_panel[p][key]["per_task_round2"]]
        sm_rows = [row for p in smoke_panels for row in all_by_panel[p][key]["per_task_smoke"]]
        dj_rows = [row for row, ok in zip(r2_rows, disjoint_flags, strict=True) if ok]
        pooled_summary[key] = {
            "arm": arm,
            "steps": int(st_str[1:]),
            "budget": b_key,
            "round2_pooled": summarize_round2_rows(r2_rows),
            "smoke_pooled": summarize_smoke_rows(sm_rows),
            "by_panel_round2": {p: all_by_panel[p][key]["round2_summary"] for p in smoke_panels},
            "by_panel_smoke": {p: all_by_panel[p][key]["smoke_summary"] for p in smoke_panels},
        }
        disjoint_summary[key] = {
            "arm": arm,
            "steps": int(st_str[1:]),
            "budget": b_key,
            "round2_disjoint": summarize_round2_rows(dj_rows),
        }
        flat_key = f"flat_dense|s1|{b_key}"
        rrf_key = f"dense_bm25_rrf|s1|{b_key}"
        if flat_key in all_keys and key != flat_key:
            ctrl_rows = [row for p in smoke_panels for row in all_by_panel[p][flat_key]["per_task_round2"]]
            paired_vs_flat[key] = paired_comparison(r2_rows, ctrl_rows, clusters=global_clusters, seed=SEED)
            dj_ctrl = [row for row, ok in zip(ctrl_rows, disjoint_flags, strict=True) if ok]
            disjoint_paired_vs_flat[key] = paired_comparison(dj_rows, dj_ctrl, clusters=disjoint_clusters, seed=SEED)
        if rrf_key in all_keys and key != rrf_key:
            ctrl_rows = [row for p in smoke_panels for row in all_by_panel[p][rrf_key]["per_task_round2"]]
            paired_vs_rrf[key] = paired_comparison(r2_rows, ctrl_rows, clusters=global_clusters, seed=SEED)

    extra_pairs: dict[str, Any] = {}
    for cand_k, ctrl_k, label in [
        ("b2_latent_bridge|s2|U=20", "b2_shuffled_anchors|s2|U=20", "b2_vs_shuffled_U20_s2"),
        ("b2_latent_bridge|s2|U=50", "b2_shuffled_anchors|s2|U=50", "b2_vs_shuffled_U50_s2"),
        ("b2_latent_bridge|s2|U=20", "b2_anchor_only|s2|U=20", "b2_vs_anchor_only_U20_s2"),
        ("b2_latent_bridge|s3|U=20", "b2_step2_replay_3step|s3|U=20", "b2_s3_vs_step2_replay_U20"),
        ("b4_latent_dual_bank|s2|U=20", "static_iso_late_interleave|s1|U=20", "b4_vs_static_iso_late_U20"),
        ("b4_latent_dual_bank|s2|U=100", "static_iso_late_interleave|s1|U=100", "b4_vs_static_iso_late_U100"),
        ("c1_multi_interp_latent|s1|U=20", "c1_random_perspectives|s1|U=20", "c1_vs_random_persp_U20"),
        ("a0_simple_single_followup|s2|U=20", "a0_simple_no_witness|s2|U=20", "a0_s2_vs_no_witness_U20"),
        ("a0_simple_single_followup|s3|U=20", "a0_simple_no_witness|s3|U=20", "a0_s3_vs_no_witness_U20"),
        ("a0_simple_single_followup|s2|U=50", "a0_simple_no_witness|s2|U=50", "a0_s2_vs_no_witness_U50"),
        ("a0_simple_single_followup|s2|tok=2048", "a0_simple_no_witness|s2|tok=2048", "a0_s2_vs_no_witness_tok2048"),
        ("a0_simple_single_followup|s3|U=20", "a0_simple_single_followup|s2|U=20", "a0_s3_vs_a0_s2_U20"),
        ("a1_llm_followup|s2|U=20", "a0_simple_single_followup|s2|U=20", "a1_s2_vs_a0_simple_U20"),
        ("a1_llm_followup|s2|U=20", "a1_llm_followup_pure|s2|U=20", "a1_hedged_vs_pure_U20"),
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
        "pilot_disjoint_slice": {
            "count": int(sum(disjoint_flags)),
            "by_panel": {p: bundles[p]["pilot_disjoint"] for p in smoke_panels},
            "summary": disjoint_summary,
            "paired_vs_flat_dense": disjoint_paired_vs_flat,
        },
        "derangement_audit": {p: bundles[p]["derange_shared_doc_pairs"] for p in bundles},
        "paired_vs_flat_dense": paired_vs_flat,
        "paired_vs_dense_bm25_rrf": paired_vs_rrf,
        "diagnostic_pairs": extra_pairs,
    }


def _print_key_table(agg: dict[str, Any], keys: list[str]) -> None:
    for key in keys:
        if key not in agg["pooled_72"]:
            continue
        row = agg["pooled_72"][key]["round2_pooled"]
        dj = agg["pilot_disjoint_slice"]["summary"][key]["round2_disjoint"]
        dj_n = agg["pilot_disjoint_slice"]["count"]
        p_d = agg["paired_vs_flat_dense"].get(key, {})
        print(
            f"  {key:40s}: comp={row['complete']:2d}/72 (disjoint {dj['complete']:2d}/{dj_n}) "
            f"hits={row['hits']:3d}/182 zo={row['zero_overlap']:2d} auth={row['authority']:2d} "
            f"d={p_d.get('complete_delta', 0):+d} ({p_d.get('wins', 0)}W/{p_d.get('losses', 0)}L p={p_d.get('sign_test_p_two_sided', 1.0):.3f})",
            flush=True,
        )


def stage1_cpu(expected_sha: str) -> None:
    verify_freeze(expected_sha)
    _admit_ram()
    t0 = time.monotonic()
    tokenizer = reader_mod.load_tokenizer()
    bundles = {name: load_panel_bundle(name, tokenizer) for name in (*smoke.PANELS, "loong_paper")}
    cpu_enc = LiveNomicCPU()
    parity_rows = verify_cpu_nomic_parity(bundles, cpu_enc)
    persp_vecs = cpu_enc.encode_queries([desc for _, desc in PERSPECTIVE_PROMPTS])
    by_panel = run_latent_suite(bundles, perspective_vecs=persp_vecs)
    agg = compute_pooled_and_paired(by_panel, bundles)
    out_dir = DATA_OUT / expected_sha[:16]
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json_overwrite(
        out_dir / "stage1_latent_summary.json",
        {
            "freeze_sha256": expected_sha,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "wall_s": round(time.monotonic() - t0, 3),
            "gpu_s": 0.0,
            "training_tokens": 0,
            "cpu_encoder": {
                "model": SPECS["nomic"],
                "device": "cpu_fp32_4threads",
                "load_s": round(cpu_enc.load_s, 3),
                "encode_s": round(cpu_enc.total_s, 3),
                "queries_encoded": cpu_enc.total_queries,
                "tokens_encoded": cpu_enc.total_tokens,
            },
            "live_query_parity": parity_rows,
            "loong_descriptive": {k: v["round2_summary"] for k, v in by_panel["loong_paper"].items()},
            **agg,
        },
    )
    print(f"Stage 1 CPU latent suite done in {time.monotonic()-t0:.2f}s -> {out_dir / 'stage1_latent_summary.json'}", flush=True)
    _print_key_table(
        agg,
        [
            "flat_dense|s1|U=20",
            "split_flat|s2|U=20",
            "dense_bm25_rrf|s1|U=20",
            "flat_late|s1|U=20",
            "static_iso_late_interleave|s1|U=20",
            "b0_naive_span_residual|s2|U=20",
            "b1_latent_residual|s2|U=20",
            "b2_anchor_only|s2|U=20",
            "b2_latent_bridge|s2|U=20",
            "b2_shuffled_anchors|s2|U=20",
            "b2_latent_bridge|s3|U=20",
            "b2_step2_replay_3step|s3|U=20",
            "b3_latent_orth_bridge|s2|U=20",
            "b4_latent_dual_bank|s2|U=20",
            "c1_multi_interp_latent|s1|U=20",
            "c1_random_perspectives|s1|U=20",
        ],
    )


def run_all(expected_sha: str, llm_workers: int = 8) -> None:
    verify_freeze(expected_sha)
    _admit_ram()
    t0 = time.monotonic()
    tokenizer = reader_mod.load_tokenizer()
    bundles = {name: load_panel_bundle(name, tokenizer) for name in (*smoke.PANELS, "loong_paper")}
    cpu_enc = LiveNomicCPU()
    parity_rows = verify_cpu_nomic_parity(bundles, cpu_enc)

    # Encode the 4 fixed corpus-agnostic perspective vectors inside the frozen run
    persp_vecs = cpu_enc.encode_queries([desc for _, desc in PERSPECTIVE_PROMPTS])

    print("[Stage 1] Running full zero-LLM latent suite...", flush=True)
    latent_by_panel = run_latent_suite(bundles, perspective_vecs=persp_vecs)

    print("[Stage 2] Running batched LLM + Hybrid suite (CPU FP32 query encoding, 0 GPU-h)...", flush=True)
    qcache = QueryEmbeddingCache(DATA_OUT / "query_embeddings_nomic_fp32.npz")
    backend = ClaudeCLIBackend(model=DEFAULT_MODEL, cache_dir=DATA_OUT / "llm_eval_cache")
    llm_out = _batch_llm_and_encode(bundles, backend, qcache, cpu_enc, llm_workers=llm_workers)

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
        "gpu_s": 0.0,
        "training_tokens": 0,
        "cpu_encoder": {
            "model": SPECS["nomic"],
            "device": "cpu_fp32_4threads",
            "load_s": round(cpu_enc.load_s, 3),
            "encode_s": round(cpu_enc.total_s, 3),
            "queries_encoded": cpu_enc.total_queries,
            "tokens_encoded": cpu_enc.total_tokens,
        },
        "live_query_parity": parity_rows,
        "llm_stats": llm_out["llm_stats"],
        "loong_descriptive": {k: v["round2_summary"] for k, v in merged["loong_paper"].items()},
        "icici_authority_audits": {
            k: v.get("icici_authority_audit", {})
            for k, v in merged["icici_rehearsal"].items()
            if v.get("icici_authority_audit")
        },
        **agg,
    }
    _write_json_overwrite(out_dir / "full_smoke_results.json", receipt)
    _write_json_overwrite(
        out_dir / "full_smoke_per_task.json",
        {
            p: {k: {"round2": v["per_task_round2"], "smoke": v["per_task_smoke"]} for k, v in cells.items()}
            for p, cells in merged.items()
        },
    )
    print(f"\nDONE full SMOKE evaluation in {time.monotonic()-t0:.1f}s -> {out_dir / 'full_smoke_results.json'}", flush=True)
    _print_key_table(
        agg,
        [
            "flat_dense|s1|U=20",
            "dense_bm25_rrf|s1|U=20",
            "b2_latent_bridge|s2|U=20",
            "b2_shuffled_anchors|s2|U=20",
            "b2_latent_bridge|s3|U=20",
            "c1_multi_interp_latent|s1|U=20",
            "c2_multi_interp_llm|s1|U=20",
            "a0_simple_single_followup|s2|U=20",
            "a0_simple_no_witness|s2|U=20",
            "a0_simple_single_followup|s3|U=20",
            "a0_simple_single_rrf|s2|U=20",
            "a1_llm_followup|s2|U=20",
            "a1_llm_followup_pure|s2|U=20",
            "a1_shuffled_witness|s2|U=20",
            "a1_llm_followup|s3|U=20",
            "a2_llm_followup_rrf|s2|U=20",
            "h1_interp_plus_llm|s2|U=20",
            "h1_interp_plus_llm|s3|U=20",
            "h2_interp_plus_latent|s2|U=20",
            "h3_llm_plus_latent|s2|U=20",
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "verify", "stage1_cpu", "run_all"))
    parser.add_argument("--freeze-sha")
    parser.add_argument("--llm-workers", type=int, default=12)
    parser.add_argument("--update", action="store_true")
    args = parser.parse_args()
    if args.stage == "freeze":
        do_freeze(allow_update=args.update)
    elif args.stage == "verify":
        if not args.freeze_sha:
            parser.error("verify requires --freeze-sha")
        verify_freeze(args.freeze_sha)
        print("FREEZE VERIFIED OK", flush=True)
    elif args.stage == "stage1_cpu":
        if not args.freeze_sha:
            parser.error("stage1_cpu requires --freeze-sha")
        stage1_cpu(args.freeze_sha)
    elif args.stage == "run_all":
        if not args.freeze_sha:
            parser.error("run_all requires --freeze-sha")
        run_all(args.freeze_sha, llm_workers=args.llm_workers)


if __name__ == "__main__":
    main()
