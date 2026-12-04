"""Stage-B falsification benchmark: trained world-state (G, P) + set-witness router on MuSiQue shared pools.

Builds stratified, strictly disjoint shared pools from the cached voidful/MuSiQue Ans v1.0
train/dev JSONL (the test file is never opened). Each pool holds Q=8 questions (4 two-hop,
2 three-hop, 2 four-hop) and ALL their candidate paragraphs, deduplicated by normalized
(title, body) with canonical row ids = rank of the sorted normalized key (independent of
source order). Dev pools share no normalized title, body or question text with each other; train
pools share none with any dev pool (train pools may overlap each other). Model inputs are only
`title + "\\n" + text` passages and the question text: answers, decompositions, support flags
and per-question candidate membership never reach an encoder or model.

Six arms at exact budget B: joint_set (slot_interact, B witnesses), single_mixture,
pooled_G (no slot interaction, but still corpus-wide passes), independent_source (per-title
two-pass G/P with a fixed row-count-weighted slotwise G mean), flat_dense (cosine top-B over D),
and bm25 (Okapi over the same pool). The four learned arms start from cloned identical weights
and see the same pool order.
Primary evaluation disables null selection so every arm returns exactly B unique handles;
native abstention is reported separately. Causal/serving controls on joint_set: avg_mix,
swapped_G, zeroed_G, shuffled_pool, fp16_artifact (NumPy route from a persisted
WorldStateArtifact, D unavailable). Paired pool-level bootstrap CIs and a pre-registered verdict
are written to an atomic JSON receipt.

CPU only (encoding is hard-pinned to CPU float32; at least 2 dev pools). Example (fast hash smoke):

    python -m atlas.benchmarks.train_world_state_musique --encoder hash --n-train-pools 2 \\
        --n-dev-pools 2 --epochs 2 --dim 64 --n-slots 16 --out data_local/smoke_ws_musique.json
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import time
import unicodedata
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from atlas.benchmarks.musique_gate1_pilot import STOPWORDS_PATH, TOKEN_RE, _load_stopwords
from atlas.embed import (
    HashingEncoder,
    LocalTransformerEncoder,
    discover_default_bge_snapshot,
    discover_default_qwen_embedding_snapshot,
)
from atlas.world_state import (
    CompiledWorldState,
    FORMAT,
    SetWitnessRouter,
    WorldStateArtifact,
    WorldStateCompiler,
    assign_witnesses,
    export_numpy_router,
    grouped_step_gradients,
    hungarian_set_loss,
    module_digest,
)

# ---------------------------------------------------------------- pre-registered protocol constants
HOP_QUOTA = {4: 2, 3: 2, 2: 4}  # questions per pool by hop count; filled hardest stratum first
FREQ_EXPONENT = 2  # question packing score = sum over its normalized titles/bodies of freq^2 (ascending)
NULL_DISABLED = -1e9  # finite null score that never beats a real handle -> exactly B handles
ADVANCE_MARGIN = 0.05  # joint_set must beat every comparator by >= 5 pp all-support hit@B
MIN_BRIDGE_POOLS = 2  # a single bridge-bearing dev pool can never trigger ADVANCE
MIN_DEV_POOLS = 2  # swapped_G needs a second pool's G
N_BOOT = 2000
BM25_K1, BM25_B = 1.2, 0.75
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
QWEN_QUERY_PREFIX = "Instruct: Given a multi-hop question, retrieve all passages needed to answer it.\nQuery: "
ACTIVATED_SLOT_RULE = "slot k is activated iff max_b alpha[b, k] >= 1/K"
P_REACH_RULE = "gold handle has nonzero FP16 posting mass (sum_l P_val[i, l] > 0)"
REF_RE = re.compile(r"#(\d+)")
METRICS = ("all_support_hit_at_B", "support_recall_at_B", "depth_ge_2_recall",
           "zero_overlap_recall", "bridge_intersection_recall")
LEARNED = ("joint_set", "single_mixture", "pooled_G", "independent_source")
COMPARATORS = ("single_mixture", "pooled_G", "independent_source", "flat_dense", "bm25")


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold()
    return " ".join(re.sub(r"\W+", " ", s).split())


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def discover_musique() -> tuple[Path, Path]:
    """(train, dev) Ans v1.0 JSONL from the HF hub cache. The test split is never touched."""
    base = Path.home() / ".cache/huggingface/hub/datasets--voidful--MuSiQue/snapshots"
    for snap in sorted(p for p in base.glob("*") if p.is_dir()):
        train, dev = snap / "musique_ans_v1.0_train.jsonl", snap / "musique_ans_v1.0_dev.jsonl"
        if train.is_file() and dev.is_file():
            return train, dev
    raise FileNotFoundError(f"cached voidful/MuSiQue Ans v1.0 train+dev not found under {base}")


# ---------------------------------------------------------------- dataset parsing + packing


@dataclass(frozen=True)
class Question:
    qid: str
    hops: int
    text: str
    norm_text: str
    paragraphs: tuple[tuple[str, str], ...]  # raw (title, body) candidates
    gold: tuple[tuple[tuple[str, str], int], ...]  # (normalized key, hop depth) per required handle
    title_keys: frozenset[str]
    body_keys: frozenset[str]


def _step_depths(decomp: Sequence[dict[str, Any]]) -> list[int]:
    """Hop depth from #n references: 1 if no reference, else 1 + max depth of referenced prior hops."""
    depths: list[int] = []
    for j, step in enumerate(decomp):
        refs = [int(m) for m in REF_RE.findall(str(step["question"]))]
        if any(r < 1 or r > j for r in refs):
            raise ValueError(f"hop {j + 1} references a non-prior hop: {refs}")
        depths.append(1 + max((depths[r - 1] for r in refs), default=0))
    return depths


def _parse(record: dict[str, Any]) -> Question | str:
    """Question, or a skip reason. Support flags/decomposition are only used to build gold labels."""
    decomp = record.get("question_decomposition") or []
    hops = len(decomp)
    if hops not in HOP_QUOTA or not str(record["id"]).startswith(f"{hops}hop"):
        return "hop_mismatch"
    paras = record.get("paragraphs") or []
    by_idx = {int(p["idx"]): p for p in paras}
    if len(by_idx) != len(paras):
        return "duplicate_candidate_idx"
    key = lambda p: (_norm(p["title"]), _norm(p["paragraph_text"]))  # noqa: E731
    try:
        depths = _step_depths(decomp)
    except ValueError:
        return "bad_hop_reference"
    # raw local-idx cross-check BEFORE any normalized-key remapping/deduplication
    if {int(p["idx"]) for p in paras if p.get("is_supporting") is True} != \
            {int(step["paragraph_support_idx"]) for step in decomp}:
        return "support_flag_mismatch"
    step_keys: dict[tuple[str, str], int] = {}
    for step, depth in zip(decomp, depths):
        p = by_idx.get(int(step["paragraph_support_idx"]))
        if p is None or p.get("is_supporting") is not True:
            return "support_flag_mismatch"
        k = key(p)
        if k in step_keys:
            return "collapsed_gold"  # two hops resolve to one canonical paragraph
        step_keys[k] = depth
    if {key(p) for p in paras if p.get("is_supporting") is True} != set(step_keys):
        return "support_flag_mismatch"
    return Question(
        qid=str(record["id"]), hops=hops, text=str(record["question"]), norm_text=_norm(record["question"]),
        paragraphs=tuple((str(p["title"]), str(p["paragraph_text"])) for p in paras),
        gold=tuple(sorted(step_keys.items())),
        title_keys=frozenset(_norm(p["title"]) for p in paras),
        body_keys=frozenset(_norm(p["paragraph_text"]) for p in paras),
    )


def _load_split(path: Path) -> tuple[list[Question], dict[str, int]]:
    out: list[Question] = []
    skips: Counter[str] = Counter()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            q = _parse(json.loads(line))
            if isinstance(q, str):
                skips[q] += 1
            else:
                out.append(q)
    return out, dict(sorted(skips.items()))


def _ranked_by_hop(questions: Sequence[Question]) -> dict[int, list[Question]]:
    """Per-stratum candidates sorted ascending by sum of (normalized title/body question-frequency)^2."""
    ft: Counter[str] = Counter(t for q in questions for t in q.title_keys)
    fb: Counter[str] = Counter(b for q in questions for b in q.body_keys)
    score = {q.qid: sum(ft[t] ** FREQ_EXPONENT for t in q.title_keys) + sum(fb[b] ** FREQ_EXPONENT for b in q.body_keys)
             for q in questions}
    return {h: sorted((q for q in questions if q.hops == h), key=lambda q: (score[q.qid], q.qid)) for h in HOP_QUOTA}


def _pack(
    ranked: dict[int, list[Question]], n_pools: int, banned_titles: set[str], banned_bodies: set[str],
    banned_qtext: set[str], label: str, mutually_disjoint: bool,
) -> list[list[Question]]:
    """Greedy deterministic packing; a question joins the open pool iff none of its normalized titles,
    bodies or question text appears in the banned sets or (if mutually_disjoint) in any closed pool.
    Overlap inside the open pool is allowed; each question is used at most once."""
    used_t, used_b, used_q = set(banned_titles), set(banned_bodies), set(banned_qtext)
    ptr = {h: 0 for h in HOP_QUOTA}
    pools: list[list[Question]] = []
    for p in range(n_pools):
        chosen: list[Question] = []
        for h, quota in HOP_QUOTA.items():
            lst, got = ranked[h], 0
            while got < quota:
                if ptr[h] >= len(lst):
                    raise RuntimeError(f"{label}: stratum {h}-hop exhausted at pool {p} ({len(pools)} pools packed)")
                q = lst[ptr[h]]
                ptr[h] += 1  # a candidate overlapping a closed pool can never become admissible again
                if q.title_keys & used_t or q.body_keys & used_b or q.norm_text in used_q:
                    continue
                chosen.append(q)
                got += 1
        if mutually_disjoint:
            for q in chosen:
                used_t |= q.title_keys
                used_b |= q.body_keys
                used_q.add(q.norm_text)
        pools.append(chosen)
    return pools


@dataclass
class Pool:
    pool_id: str
    texts: list[str]  # canonical row order; retriever input "title\ntext"
    keys: list[tuple[str, str]]
    qids: list[str]
    qtexts: list[str]
    hops: list[int]
    gold: list[list[int]]  # canonical rows per question (singleton gold groups)
    depth: list[list[int]]
    zero_overlap: list[list[bool]]
    n_candidates: int

    @property
    def titles(self) -> set[str]:
        return {k[0] for k in self.keys}

    @property
    def bodies(self) -> set[str]:
        return {k[1] for k in self.keys}


def _source_rows(pool: Pool) -> list[torch.Tensor]:
    """Rows grouped by normalized MuSiQue title, the dataset's source identity."""
    by_title: dict[str, list[int]] = {}
    for row, (title, _) in enumerate(pool.keys):
        by_title.setdefault(title, []).append(row)
    return [torch.as_tensor(by_title[title], dtype=torch.long) for title in sorted(by_title)]


def _content_tokens(text: str, stop: set[str]) -> list[str]:
    return [t for t in (m.casefold() for m in TOKEN_RE.findall(text)) if t not in stop]


def _build_pool(pool_id: str, qs: Sequence[Question], stop: set[str]) -> Pool:
    raw: dict[tuple[str, str], list[str]] = {}
    n_cand = 0
    for q in qs:
        for title, body in q.paragraphs:
            raw.setdefault((_norm(title), _norm(body)), []).append(f"{title}\n{body}")
            n_cand += 1
    keys = sorted(raw)
    row = {k: i for i, k in enumerate(keys)}
    texts = [min(raw[k]) for k in keys]  # order-independent representative
    tok = [set(_content_tokens(t, stop)) for t in texts]
    gold, depth, zero = [], [], []
    for q in qs:
        qt = set(_content_tokens(q.text, stop))
        g = [row[k] for k, _ in q.gold]
        gold.append(g)
        depth.append([d for _, d in q.gold])
        zero.append([not (qt & tok[i]) for i in g])
    return Pool(pool_id, texts, keys, [q.qid for q in qs], [q.text for q in qs], [q.hops for q in qs],
                gold, depth, zero, n_cand)


def _overlap_audit(dev: Sequence[Pool], train: Sequence[Pool]) -> dict[str, int]:
    def pairwise(pools: Sequence[Pool]) -> int:
        n = 0
        for i in range(len(pools)):
            for j in range(i + 1, len(pools)):
                n += len(pools[i].titles & pools[j].titles) + len(pools[i].bodies & pools[j].bodies)
        return n

    def pairwise_qtext(pools: Sequence[Pool]) -> int:
        qt = [{_norm(t) for t in p.qtexts} for p in pools]
        return sum(len(qt[i] & qt[j]) for i in range(len(qt)) for j in range(i + 1, len(qt)))

    dev_t = set().union(*(p.titles for p in dev))
    dev_b = set().union(*(p.bodies for p in dev))
    audit = {
        "dev_vs_dev_title_or_body_overlap": pairwise(dev),
        "dev_vs_dev_question_text_overlap": pairwise_qtext(dev),
        "train_vs_dev_title_overlap": sum(len(p.titles & dev_t) for p in train),
        "train_vs_dev_body_overlap": sum(len(p.bodies & dev_b) for p in train),
        "train_vs_dev_question_text_overlap": len({_norm(t) for p in train for t in p.qtexts}
                                                  & {_norm(t) for p in dev for t in p.qtexts}),
    }
    bad = {k: v for k, v in audit.items() if v}
    if bad:
        raise AssertionError(f"pool disjointness violated: {bad}")
    audit["train_vs_train_title_or_body_overlap_reported_only"] = pairwise(train)  # allowed: no dev leakage
    return audit


def _manifest_sha(pools: Sequence[Pool]) -> str:
    m = [{"pool_id": p.pool_id, "qids": p.qids, "passages": [_sha256_text(t) for t in p.texts]} for p in pools]
    return _sha256_text(json.dumps(m, sort_keys=True, separators=(",", ":")))


# ---------------------------------------------------------------- embeddings


def _make_encoder(kind: str, dim: int | None, batch: int) -> Any:
    """Encoders are hard-pinned to CPU so cached vectors can never mix CPU and GPU numerics."""
    if kind == "hash":
        return HashingEncoder(dim=dim or 256)
    if kind == "bge":
        if dim not in (None, 384):
            raise ValueError("bge runs at its native 384-d")
        snap = discover_default_bge_snapshot()
        if snap is None:
            raise FileNotFoundError("bge-small-en-v1.5 snapshot not cached")
        return LocalTransformerEncoder(snap, dim=384, device="cpu", batch_size=batch, max_length=512,
                                       doc_prefix="", query_prefix=BGE_QUERY_PREFIX, pooling="cls", matryoshka=True)
    snap = discover_default_qwen_embedding_snapshot()
    if snap is None:
        raise FileNotFoundError("Qwen3-Embedding-0.6B snapshot not cached")
    return LocalTransformerEncoder(snap, dim=dim or 1024, device="cpu", batch_size=batch, max_length=512,
                                   doc_prefix="", query_prefix=QWEN_QUERY_PREFIX, pooling="last_token",
                                   matryoshka=True)


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    tmp = path.with_name(f"{path.name}.tmp-{uuid.uuid4().hex}")
    try:
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _embed_cached(
    encoder: Any, passages: list[str], queries: list[str], cache: Path, binding: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Deduplicated passage/query vectors keyed by text sha256, cached atomically and bound to `binding`."""
    p_sha, q_sha = [_sha256_text(t) for t in passages], [_sha256_text(t) for t in queries]
    bind = {**binding, "passages_sha256": _sha256_text("\n".join(p_sha)), "queries_sha256": _sha256_text("\n".join(q_sha))}
    timing: dict[str, Any] = {"cache_path": str(cache), "n_unique_passages": len(passages), "n_unique_queries": len(queries)}
    if cache.is_file():
        t0 = time.perf_counter()
        with np.load(cache, allow_pickle=False) as z:
            if json.loads(bytes(z["binding"]).decode("utf-8")) == bind:
                P, Q = np.array(z["P"]), np.array(z["Q"])
                timing.update(cache_hit=True, cache_load_s=time.perf_counter() - t0)
                return dict(zip(p_sha, P)), dict(zip(q_sha, Q)), timing
    t0 = time.perf_counter()
    P = encoder.encode_units(passages, max_subspans=1)[0].astype(np.float32)
    t1 = time.perf_counter()
    Q = encoder.encode_queries(queries).astype(np.float32)
    t2 = time.perf_counter()
    cache.parent.mkdir(parents=True, exist_ok=True)
    _atomic_npz(cache, P=P, Q=Q, binding=np.frombuffer(json.dumps(bind, sort_keys=True).encode("utf-8"), np.uint8))
    timing.update(cache_hit=False, cold_passage_encode_s=t1 - t0, query_encode_s=t2 - t1)
    return dict(zip(p_sha, P)), dict(zip(q_sha, Q)), timing


# ---------------------------------------------------------------- baselines


class _BM25:
    """Okapi BM25 over one pool's retriever inputs (pinned \\w+ tokens, casefold, pinned stoplist)."""

    def __init__(self, texts: Sequence[str], stop: set[str]) -> None:
        self.stop = stop
        docs = [Counter(_content_tokens(t, stop)) for t in texts]
        self.n = len(docs)
        dl = np.array([sum(d.values()) for d in docs], dtype=np.float64)
        self.norm = BM25_K1 * (1 - BM25_B + BM25_B * dl / max(dl.mean(), 1e-9))
        df: Counter[str] = Counter(t for d in docs for t in d)
        self.idf = {t: math.log(1 + (self.n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.post: dict[str, list[tuple[int, int]]] = {}
        for i, d in enumerate(docs):
            for t, tf in d.items():
                self.post.setdefault(t, []).append((i, tf))

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.n)
        for t in set(_content_tokens(query, self.stop)):
            for i, tf in self.post.get(t, ()):
                s[i] += self.idf[t] * tf * (BM25_K1 + 1) / (tf + self.norm[i])
        return s


def _top_rows(scores: np.ndarray, B: int) -> np.ndarray:
    return np.lexsort((np.arange(scores.size), -scores))[:B]


# ---------------------------------------------------------------- training


def _init_arms(dim: int, args: argparse.Namespace) -> dict[str, tuple[WorldStateCompiler, SetWitnessRouter]]:
    with torch.device("cpu"):
        torch.manual_seed(args.seed)
        comp = WorldStateCompiler(dim, args.n_slots, args.link_budget, args.n_heads, slot_interact=True)
        router = SetWitnessRouter(dim, args.budget, args.n_heads)
        pooled = WorldStateCompiler(dim, args.n_slots, args.link_budget, args.n_heads, slot_interact=False)
        missing, unexpected = pooled.load_state_dict(comp.state_dict(), strict=False)
        if missing or any(not k.startswith("mixer.") for k in unexpected):
            raise AssertionError(f"pooled_G init clone mismatch: missing={missing} unexpected={unexpected}")
        single = SetWitnessRouter(dim, args.budget, args.n_heads, single_mixture=True)
        single.load_state_dict(router.state_dict())
        arms = {
            "joint_set": (comp, router),
            "single_mixture": (copy.deepcopy(comp), single),
            "pooled_G": (pooled, copy.deepcopy(router)),
            "independent_source": (copy.deepcopy(comp), copy.deepcopy(router)),
        }
        ref_c, ref_r = comp.state_dict(), router.state_dict()
        for name, (c, r) in arms.items():
            for k, v in c.state_dict().items():
                if not torch.equal(v, ref_c[k]):
                    raise AssertionError(f"{name}: compiler tensor {k} differs at init")
            for k, v in r.state_dict().items():
                if not torch.equal(v, ref_r[k]):
                    raise AssertionError(f"{name}: router tensor {k} differs at init")
        return arms


def _compile_factorized(
    comp: WorldStateCompiler,
    D: torch.Tensor,
    source_rows: Sequence[torch.Tensor],
    chunk_size: int,
    *,
    checkpoint_chunks: bool = False,
) -> tuple[CompiledWorldState, list[CompiledWorldState], torch.Tensor, list[int], list[float]]:
    """Compile each title independently; pool G only after each source's G/P is complete.

    The shared compiler weights and slot identities are retained. G uses a fixed
    row-count-weighted slotwise mean; every P row is still computed from its own source's
    G, so no other source can alter that row's posting assignment.
    """
    groups = [torch.as_tensor(rows, dtype=torch.long, device=D.device).reshape(-1) for rows in source_rows]
    if not groups or any(rows.numel() == 0 for rows in groups):
        raise ValueError("factorized compilation needs nonempty source groups")
    row_cat = torch.cat(groups)
    expected = torch.arange(D.shape[0], dtype=torch.long, device=D.device)
    if row_cat.numel() != D.shape[0] or not torch.equal(torch.sort(row_cat).values, expected):
        raise ValueError("source groups must partition the D rows exactly once")

    parts = [
        comp.compile(D.index_select(0, rows), chunk_size, checkpoint_chunks=checkpoint_chunks)
        for rows in groups
    ]
    lengths = [int(rows.numel()) for rows in groups]
    weights = [n / D.shape[0] for n in lengths]
    G = sum((part.G * weight for part, weight in zip(parts, weights)), torch.zeros_like(parts[0].G))
    order = torch.argsort(row_cat)
    P_idx = torch.cat([part.P_idx for part in parts], dim=0).index_select(0, order)
    P_val = torch.cat([part.P_val for part in parts], dim=0).index_select(0, order)
    return CompiledWorldState(G, P_idx, P_val), parts, order, lengths, weights


def _factorized_grouped_step_gradients(
    comp: WorldStateCompiler,
    router: SetWitnessRouter,
    D: torch.Tensor,
    source_rows: Sequence[torch.Tensor],
    questions: Sequence[tuple[torch.Tensor, Sequence[Sequence[int]]]],
    *,
    chunk_size: int,
) -> list[float]:
    """Train a factorized source compiler with the same shared-pool grouped objective."""
    compiled, parts, order, lengths, weights = _compile_factorized(comp, D, source_rows, chunk_size)
    G_leaf = compiled.G.detach().requires_grad_(True)
    P_val_leaf = compiled.P_val.detach().requires_grad_(True)
    losses: list[float] = []
    for q, groups in questions:
        alpha, null = router(q, G_leaf)
        loss = hungarian_set_loss(router.handle_logits(alpha, compiled.P_idx, P_val_leaf), null, groups)
        loss.backward()
        losses.append(float(loss.detach()))

    G_cot = G_leaf.grad if G_leaf.grad is not None else torch.zeros_like(G_leaf)
    P_cot = P_val_leaf.grad if P_val_leaf.grad is not None else torch.zeros_like(P_val_leaf)
    cat_cot = P_cot.index_select(0, torch.argsort(order))
    P_cots = list(torch.split(cat_cot, lengths, dim=0))
    outputs = [part.G for part in parts] + [part.P_val for part in parts]
    cotangents = [G_cot * weight for weight in weights] + P_cots
    torch.autograd.backward(outputs, cotangents)
    return losses


def _train(
    comp: WorldStateCompiler, router: SetWitnessRouter, data: Sequence[tuple[torch.Tensor, list, list[torch.Tensor]]],
    args: argparse.Namespace, *, factorized: bool = False,
) -> list[float]:
    params = list(comp.parameters()) + list(router.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    comp.train(), router.train()
    curve = []
    for epoch in range(args.epochs):
        order = np.random.default_rng(args.seed + epoch).permutation(len(data))  # identical across arms
        losses: list[float] = []
        for i in order:
            D, questions, source_rows = data[i]
            opt.zero_grad(set_to_none=True)
            if factorized:
                losses += _factorized_grouped_step_gradients(
                    comp, router, D, source_rows, questions, chunk_size=args.chunk_size
                )
            else:
                losses += grouped_step_gradients(comp, router, D, questions, chunk_size=args.chunk_size)
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            opt.step()
        curve.append(float(np.mean(losses)))
    comp.eval(), router.eval()
    return curve


# ---------------------------------------------------------------- evaluation


@torch.no_grad()
def _route(router: SetWitnessRouter, q: torch.Tensor, G: torch.Tensor, Pi: torch.Tensor, Pv: torch.Tensor, B: int,
           native: bool = False) -> tuple[np.ndarray, Any, np.ndarray, np.ndarray]:
    alpha, null = router(q, G)
    s = router.handle_logits(alpha, Pi, Pv).cpu().numpy()
    prim = assign_witnesses(s, np.full(B, NULL_DISABLED))
    if prim.rows.size != B or np.unique(prim.rows).size != B:
        raise AssertionError(f"primary eval returned {prim.rows.size} handles, expected {B} unique")
    nat = assign_witnesses(s, null.cpu().numpy()) if native else None
    return prim.rows, nat, alpha.cpu().numpy(), s


def _tallies(pools: Sequence[Pool], retrieved: list[list[set[int]]]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per-pool (numerator, denominator) for every metric."""
    n = len(pools)
    t = {m: (np.zeros(n), np.zeros(n)) for m in METRICS}

    def add(m: str, p: int, num: float) -> None:
        t[m][0][p] += num
        t[m][1][p] += 1

    for p, pool in enumerate(pools):
        for qi, gold in enumerate(pool.gold):
            R = retrieved[p][qi]
            hit = [g in R for g in gold]
            add("all_support_hit_at_B", p, float(all(hit)))
            add("support_recall_at_B", p, sum(hit) / len(hit))
            for h, d, z in zip(hit, pool.depth[qi], pool.zero_overlap[qi]):
                if d >= 2:
                    add("depth_ge_2_recall", p, float(h))
                if z:
                    add("zero_overlap_recall", p, float(h))
                if d >= 2 and z:
                    add("bridge_intersection_recall", p, float(h))
    return t


def _summary(t: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
    out = {}
    for m, (num, den) in t.items():
        out[m] = {"value": float(num.sum() / den.sum()) if den.sum() else None, "numerator": float(num.sum()),
                  "denominator": int(den.sum()), "contributing_pools": int((den > 0).sum())}
    return out


def _paired_bootstrap(a: dict, b: dict, seed: int) -> dict[str, Any]:
    n = next(iter(a.values()))[0].size
    idx = np.random.default_rng(seed).integers(0, n, size=(N_BOOT, n))
    out = {}
    for m in METRICS:
        (na, den), (nb, den_b) = a[m], b[m]
        if not np.array_equal(den, den_b):
            raise AssertionError("paired arms must share denominators")
        if not den.sum():
            out[m] = {"delta": None, "ci95": None, "valid_resamples": 0}
            continue
        d = den[idx].sum(1)
        ok = d > 0
        deltas = (na[idx].sum(1)[ok] - nb[idx].sum(1)[ok]) / d[ok]
        out[m] = {"delta": float((na.sum() - nb.sum()) / den.sum()),
                  "ci95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
                  "valid_resamples": int(ok.sum())}
    return out


def _verdict(cis: dict[str, dict[str, Any]], bridge_contributing_pools: int) -> dict[str, Any]:
    reasons, advance = [], True
    if bridge_contributing_pools < MIN_BRIDGE_POOLS:
        advance = False
        reasons.append(f"bridge_contributing_pools={bridge_contributing_pools} (need >= {MIN_BRIDGE_POOLS})")
    for c in COMPARATORS:
        r = cis[c]["all_support_hit_at_B"]
        if r["delta"] is None or r["delta"] < ADVANCE_MARGIN or r["ci95"][0] <= 0:
            advance = False
            reasons.append(f"all_support vs {c}: delta={r['delta']}, ci95={r['ci95']} (need >= {ADVANCE_MARGIN} and lower > 0)")
    for c in ("flat_dense", "bm25", "independent_source"):
        r = cis[c]["bridge_intersection_recall"]
        if r["ci95"] is None or r["ci95"][0] <= 0:
            advance = False
            reasons.append(f"bridge_intersection vs {c}: delta={r['delta']}, ci95={r['ci95']} (need lower > 0)")
    base = [cis[c]["all_support_hit_at_B"] for c in ("flat_dense", "bm25")]
    worse = any(r["ci95"] is not None and r["ci95"][1] < 0 for r in base)
    no_gain = all(r["delta"] is not None and r["delta"] <= 0 for r in base)
    verdict = "ADVANCE" if advance else ("KILL/DIAGNOSE" if worse or no_gain else "INCONCLUSIVE")
    rule = (f"ADVANCE iff joint_set beats every comparator {list(COMPARATORS)} by >= {ADVANCE_MARGIN} all-support hit@B "
            "with lower 95% CI > 0 AND bridge_intersection lower 95% CI > 0 vs flat_dense, bm25, and independent_source AND >= "
            f"{MIN_BRIDGE_POOLS} dev pools contribute bridge_intersection denominators; KILL/DIAGNOSE iff "
            "all-support upper 95% CI < 0 vs flat_dense or bm25, or point delta <= 0 vs both; else INCONCLUSIVE")
    return {"verdict": verdict, "rule": rule, "failed_conditions": reasons}


def _json_clean(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _json_clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _ms(xs: Sequence[float]) -> dict[str, float | None]:
    return {"median_ms": float(np.median(xs) * 1e3) if xs else None, "n": len(xs)}


# ---------------------------------------------------------------- main run


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.device != "cpu":
        raise ValueError(f"encoding is CPU-only; got --device {args.device!r}")
    if args.n_dev_pools < MIN_DEV_POOLS:
        raise ValueError(f"--n-dev-pools must be >= {MIN_DEV_POOLS} (swapped_G control); got {args.n_dev_pools}")
    torch.set_num_threads(args.threads)
    with torch.device("cpu"):
        return _run_cpu(args)


def _run_cpu(args: argparse.Namespace) -> dict[str, Any]:
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    stop, stop_sha = _load_stopwords(STOPWORDS_PATH)
    train_path, dev_path = discover_musique()
    B = args.budget

    # -- pools
    t0 = time.perf_counter()
    dev_qs, dev_skips = _load_split(dev_path)
    train_qs, train_skips = _load_split(train_path)
    dev_groups = _pack(_ranked_by_hop(dev_qs), args.n_dev_pools, set(), set(), set(), "dev", True)
    dev_pools = [_build_pool(f"dev-{i:03d}", g, stop) for i, g in enumerate(dev_groups)]
    dev_gold_source_counts = [
        [len({pool.keys[row][0] for row in gold}) for gold in pool.gold]
        for pool in dev_pools
    ]
    if any(count < 2 for pool_counts in dev_gold_source_counts for count in pool_counts):
        raise AssertionError("every dev question must require support from at least two distinct normalized titles")
    dev_t = set().union(*(p.titles for p in dev_pools))
    dev_b = set().union(*(p.bodies for p in dev_pools))
    dev_qt = {q.norm_text for g in dev_groups for q in g}
    train_groups = _pack(_ranked_by_hop(train_qs), args.n_train_pools, dev_t, dev_b, dev_qt, "train", False)
    train_pools = [_build_pool(f"train-{i:03d}", g, stop) for i, g in enumerate(train_groups)]
    audit = _overlap_audit(dev_pools, train_pools)  # asserted zero before any training
    if min(len(p.texts) for p in dev_pools + train_pools) < B:
        raise AssertionError("every pool must hold at least B handles")
    manifest_sha = _manifest_sha(train_pools + dev_pools)
    pack_s = time.perf_counter() - t0

    # -- embeddings
    encoder = _make_encoder(args.encoder, args.dim, args.encode_batch)
    dim = int(encoder.dim)
    passages = sorted({t for p in train_pools + dev_pools for t in p.texts}, key=_sha256_text)
    queries = sorted({t for p in train_pools + dev_pools for t in p.qtexts}, key=_sha256_text)
    cache = Path(args.cache_npz) if args.cache_npz else out.parent / f"ws_musique_emb_{args.encoder}_d{dim}_{manifest_sha[:16]}.npz"
    binding = {"encoder_id": encoder.model_id, "dim": dim, "device": "cpu", "dtype": "float32", "max_subspans": 1,
               "pool_manifest_sha256": manifest_sha}
    pvec, qvec, embed_timing = _embed_cached(encoder, passages, queries, cache, binding)
    if hasattr(encoder, "close") and getattr(encoder, "_model", None) is not None:
        encoder.close()

    def tensors(pool: Pool) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        D = torch.from_numpy(np.stack([pvec[_sha256_text(t)] for t in pool.texts]))
        return D, [torch.from_numpy(qvec[_sha256_text(t)]) for t in pool.qtexts], _source_rows(pool)

    train_data = []
    for p in train_pools:
        D, qs, source_rows = tensors(p)
        train_data.append((D, [(q, [[g] for g in gold]) for q, gold in zip(qs, p.gold)], source_rows))
    dev_tensors = [tensors(p) for p in dev_pools]

    # -- train all learned arms from identical initial weights
    arms = _init_arms(dim, args)
    init_digest = {k: (module_digest(c), module_digest(r)) for k, (c, r) in arms.items()}
    curves, train_s = {}, {}
    for name, (comp, router) in arms.items():
        t0 = time.perf_counter()
        curves[name] = _train(comp, router, train_data, args, factorized=name == "independent_source")
        train_s[name] = time.perf_counter() - t0

    # -- evaluate
    n_dev = len(dev_pools)
    retrieved: dict[str, list[list[set[int]]]] = {}
    native: dict[str, dict[str, float]] = {}
    route_ms: dict[str, list[float]] = {}
    compile_ms: dict[str, list[float]] = {}
    compiled: dict[str, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
    margins: list[tuple[float, float]] = []
    for name, (comp, router) in arms.items():
        retrieved[name], route_ms[name], compile_ms[name], compiled[name] = [], [], [], []
        n_ret, n_abs = [], []
        for p, (D, qs, source_rows) in enumerate(dev_tensors):
            t0 = time.perf_counter()
            with torch.no_grad():
                cws = (
                    _compile_factorized(comp, D, source_rows, args.chunk_size)[0]
                    if name == "independent_source" else comp.compile(D, args.chunk_size)
                )
            compile_ms[name].append(time.perf_counter() - t0)
            compiled[name].append(cws)
            rows_p = []
            for q in qs:
                t0 = time.perf_counter()
                rows, nat, _, s = _route(router, q, cws.G, cws.P_idx, cws.P_val, B, native=True)
                route_ms[name].append(time.perf_counter() - t0)
                if name == "joint_set":  # near-ties make shuffle/FP16 set parity uninformative
                    top = np.sort(s.max(axis=0))[::-1]
                    margins.append((float(top[B - 1] - top[B]), float(top[0] - top[-1])))
                rows_p.append(set(rows.tolist()))
                n_ret.append(nat.rows.size)
                n_abs.append(nat.n_abstain)
            retrieved[name].append(rows_p)
        native[name] = {"mean_returned": float(np.mean(n_ret)), "abstention_rate": float(np.sum(n_abs) / (B * len(n_abs))),
                        "questions_with_any_abstain": float(np.mean(np.asarray(n_abs) > 0))}
    for name in ("flat_dense", "bm25"):
        retrieved[name], route_ms[name] = [], []
        for pool, (D, qs, _) in zip(dev_pools, dev_tensors):
            Dn = D.numpy()
            Dn = Dn / np.maximum(np.linalg.norm(Dn, axis=1, keepdims=True), 1e-12)
            bm = _BM25(pool.texts, stop) if name == "bm25" else None
            rows_p = []
            for q, qt in zip(qs, pool.qtexts):
                t0 = time.perf_counter()
                s = bm.scores(qt) if bm else Dn @ (q.numpy() / max(float(np.linalg.norm(q.numpy())), 1e-12))
                rows_p.append(set(_top_rows(s, B).tolist()))
                route_ms[name].append(time.perf_counter() - t0)
            retrieved[name].append(rows_p)

    # -- causal and serving controls on joint_set
    comp, router = arms["joint_set"]
    avg_router = copy.deepcopy(router)
    avg_router.single_mixture = True
    ctrl: dict[str, list[list[set[int]]]] = {k: [] for k in ("joint_set_avg_mix", "swapped_G", "zeroed_G", "shuffled_pool", "fp16_artifact")}
    shuffle_parity, shuffle_dG = [], []
    art_stats: dict[str, list[float]] = {k: [] for k in ("artifact_bytes", "artifact_file_bytes", "dense_fp16_bytes",
                                                          "fp32_fp16_jaccard", "activated_slots",
                                                          "postings_traversed_per_query", "activated_slot_postings_bound",
                                                          "activated_slot_postings_bound_frac", "route_ms")}
    p_reach, slot_reach = [], []
    nrouter = export_numpy_router(router)
    rng = np.random.default_rng(args.seed + 7)
    for p, (pool, (D, qs, _)) in enumerate(zip(dev_pools, dev_tensors)):
        G, Pi, Pv = compiled["joint_set"][p]
        G_swap = compiled["joint_set"][(p + 1) % n_dev].G
        perm = rng.permutation(D.shape[0])
        with torch.no_grad():
            cs = comp.compile(D[torch.from_numpy(perm)], args.chunk_size)
        shuffle_dG.append(float((cs.G - G).abs().max()))
        # shuffled row j is canonical row perm[j]: permute postings back to canonical handle order so
        # assign_witnesses breaks ties by canonical handle id exactly as the unshuffled route does
        inv = torch.from_numpy(np.argsort(perm))
        Pi_sh, Pv_sh = cs.P_idx[inv], cs.P_val[inv]
        art = WorldStateArtifact(
            G=G.numpy().astype(np.float16), P_idx=Pi.numpy().astype(np.uint16), P_val=Pv.numpy().astype(np.float16),
            unit_ids=np.arange(D.shape[0], dtype=np.int64), active_mask=np.ones(D.shape[0], dtype=np.bool_),
            meta={"format": FORMAT, "pool_id": pool.pool_id, "encoder_id": binding["encoder_id"],
                  "compiler_digest": module_digest(comp)},
        )
        art_path = out.parent / f"{out.stem}.fp16_artifact.{pool.pool_id}.{uuid.uuid4().hex}.npz"
        try:
            art.save(art_path)
            art_stats["artifact_file_bytes"].append(art_path.stat().st_size)
            art = WorldStateArtifact.load(art_path)
        finally:
            art_path.unlink(missing_ok=True)
        art_stats["artifact_bytes"].append(art.nbytes)
        art_stats["dense_fp16_bytes"].append(D.shape[0] * D.shape[1] * 2)
        P_mass = art.P_val.astype(np.float32)
        K = art.G.shape[0]
        slot_count = np.bincount(art.P_idx[P_mass > 0].astype(np.int64), minlength=K)
        traversed = int(art.posting_matrix().nnz)  # stored CSR entries touched by every P @ alpha^T multiply
        rows = {k: [] for k in ctrl}
        for qi, q in enumerate(qs):
            rows["joint_set_avg_mix"].append(set(_route(avg_router, q, G, Pi, Pv, B)[0].tolist()))
            rows["swapped_G"].append(set(_route(router, q, G_swap, Pi, Pv, B)[0].tolist()))
            rows["zeroed_G"].append(set(_route(router, q, torch.zeros_like(G), Pi, Pv, B)[0].tolist()))
            r_sh = set(_route(router, q, cs.G, Pi_sh, Pv_sh, B)[0].tolist())
            rows["shuffled_pool"].append(r_sh)
            shuffle_parity.append(r_sh == retrieved["joint_set"][p][qi])
            t0 = time.perf_counter()
            alpha, _ = nrouter.forward(q.numpy(), art.G.astype(np.float32))
            s = nrouter.handle_logits(alpha, art)
            r16 = assign_witnesses(s, np.full(B, NULL_DISABLED), art.unit_ids).unit_ids
            art_stats["route_ms"].append((time.perf_counter() - t0) * 1e3)
            r16 = set(r16.tolist())
            rows["fp16_artifact"].append(r16)
            r32 = retrieved["joint_set"][p][qi]
            art_stats["fp32_fp16_jaccard"].append(len(r16 & r32) / len(r16 | r32))
            act = alpha.max(axis=0) >= 1.0 / K
            art_stats["activated_slots"].append(int(act.sum()))
            bound = int(slot_count[act].sum())  # potential pruning bound only; NOT postings traversed
            art_stats["postings_traversed_per_query"].append(traversed)
            art_stats["activated_slot_postings_bound"].append(bound)
            art_stats["activated_slot_postings_bound_frac"].append(bound / max(int((P_mass > 0).sum()), 1))
            for g in pool.gold[qi]:
                live = P_mass[g] > 0
                p_reach.append(bool(live.any()))
                slot_reach.append(bool(np.any(act[art.P_idx[g][live].astype(np.int64)])))
        for k in ctrl:
            ctrl[k].append(rows[k])

    # -- metrics, bootstrap, verdict
    tallies = {k: _tallies(dev_pools, v) for k, v in {**retrieved, **ctrl}.items()}
    cis = {c: _paired_bootstrap(tallies["joint_set"], tallies[c], args.seed + i) for i, c in enumerate(COMPARATORS)}
    control_cis = {c: _paired_bootstrap(tallies["joint_set"], tallies[c], args.seed + 100 + i)
                   for i, c in enumerate(ctrl) if c != "fp16_artifact"}
    bridge_pools = int((tallies["joint_set"]["bridge_intersection_recall"][1] > 0).sum())
    verdict = {**_verdict(cis, bridge_pools), "bridge_contributing_pools": bridge_pools}
    js = _summary(tallies["joint_set"])["all_support_hit_at_B"]["value"]
    fp16 = _summary(tallies["fp16_artifact"])["all_support_hit_at_B"]["value"]

    receipt = {
        "benchmark": "stage_b_world_state_musique",
        "protocol": {
            "budget_B": B, "hop_quota_per_pool": HOP_QUOTA, "questions_per_pool": sum(HOP_QUOTA.values()),
            "packing": f"ascending sum of normalized title/body question-frequency^{FREQ_EXPONENT}, ties by qid; greedy, "
                       "hardest stratum first; asserted 0 title/body/question-text overlap across dev pools and "
                       "train vs dev "
                       "(train pools may share paragraphs with each other)",
            "normalization": "NFKC, casefold, \\W+ -> single space",
            "canonical_ids": "rank of sorted (norm_title, norm_body); representative text = lexicographic min",
            "retriever_input": "title + '\\n' + paragraph_text",
            "hop_depth": "1 if no #n reference, else 1 + max depth of referenced prior hops",
            "lexical_overlap": {"tokenizer": TOKEN_RE.pattern, "casefold": True, "stopwords": STOPWORDS_PATH.name,
                                "stopwords_sha256": stop_sha, "count": len(stop)},
            "primary_null": NULL_DISABLED, "bm25": {"k1": BM25_K1, "b": BM25_B, "idf": "log(1 + (N - df + .5)/(df + .5))"},
            "bootstrap": {"unit": "dev pool", "resamples": N_BOOT, "paired": True, "ci": "percentile 95%"},
            "activated_slot_rule": ACTIVATED_SLOT_RULE, "p_reach_rule": P_REACH_RULE,
            "independent_source_control": {
                "source_key": "normalized MuSiQue title",
                "compiler": "run both passes independently per title with shared weights; compute each P row from its own source G",
                "G_aggregate": "fixed slotwise mean weighted by source handle count, applied only after per-source G/P compilation",
                "stored_bytes_and_reader_budget": "same K, L, reader, and exact B as joint_set",
            },
            "model_inputs": "passage retriever inputs + question text only (no answers, decompositions, flags, membership)",
        },
        "args": vars(args),
        "dataset": {
            "train_file": train_path.name, "train_sha256": _sha256_file(train_path),
            "dev_file": dev_path.name, "dev_sha256": _sha256_file(dev_path), "test_file_read": False,
            "parsed": {"train": len(train_qs), "dev": len(dev_qs)}, "skipped": {"train": train_skips, "dev": dev_skips},
            "pool_manifest_sha256": manifest_sha, "overlap_audit": audit, "pack_s": pack_s,
            "pools": [{"pool_id": p.pool_id, "n_handles": len(p.texts), "n_candidates": p.n_candidates,
                       "qids": p.qids, "gold_rows": p.gold, "gold_distinct_title_counts": dev_gold_source_counts[i],
                       "depth": p.depth, "zero_overlap": p.zero_overlap}
                      for i, p in enumerate(dev_pools)],
            "train_pool_handles": {"mean": float(np.mean([len(p.texts) for p in train_pools])),
                                   "min": min(len(p.texts) for p in train_pools), "max": max(len(p.texts) for p in train_pools)},
        },
        "embedding": {**binding, "encoder": args.encoder, **embed_timing},
        "training": {"init_digests_compiler_router": init_digest, "loss_curves": curves, "train_s": train_s,
                     "steps_per_arm": args.epochs * len(train_pools),
                     "independent_source_compile_calls": {
                         "train": args.epochs * sum(len(groups) for _, _, groups in train_data),
                         "dev": sum(len(source_rows) for _, _, source_rows in dev_tensors),
                     }},
        "timing": {"compile_per_pool": {k: _ms(v) for k, v in compile_ms.items()},
                   "warm_route_per_query": {k: _ms(v) for k, v in route_ms.items()}},
        "arms": {k: _summary(tallies[k]) for k in (*LEARNED, "flat_dense", "bm25")},
        "native_abstention": native,
        "paired_bootstrap_joint_set_minus": cis,
        "controls": {
            "metrics": {k: _summary(tallies[k]) for k in ctrl},
            "paired_bootstrap_joint_set_minus": control_cis,
            "shuffled_pool": {"handle_set_parity_rate": float(np.mean(shuffle_parity)), "max_abs_dG": max(shuffle_dG)},
            "joint_set_score_margins": {
                "rule": "per query over max-over-witness handle logits: B-th minus (B+1)-th, and max minus min",
                "boundary_gap_median": float(np.median([m[0] for m in margins])),
                "spread_median": float(np.median([m[1] for m in margins])),
            },
            "fp16_artifact": {
                "artifact_bytes_mean": float(np.mean(art_stats["artifact_bytes"])),
                "artifact_file_bytes_mean": float(np.mean(art_stats["artifact_file_bytes"])),
                "dense_D_fp16_bytes_mean": float(np.mean(art_stats["dense_fp16_bytes"])),
                "bytes_ratio_artifact_over_dense_fp16": float(np.sum(art_stats["artifact_bytes"]) / np.sum(art_stats["dense_fp16_bytes"])),
                "fp32_vs_fp16_all_support_delta": None if js is None or fp16 is None else fp16 - js,
                "fp32_vs_fp16_set_jaccard_mean": float(np.mean(art_stats["fp32_fp16_jaccard"])),
                "p_reachability": float(np.mean(p_reach)), "activated_slot_reach": float(np.mean(slot_reach)),
                "gold_handles": len(p_reach),
                "activated_slots_mean": float(np.mean(art_stats["activated_slots"])),
                "postings_traversed_per_query_mean": float(np.mean(art_stats["postings_traversed_per_query"])),
                "postings_traversed_rule": "CSR nnz of P traversed by each full P @ alpha^T multiply (no slot pruning)",
                "activated_slot_postings_bound_mean": float(np.mean(art_stats["activated_slot_postings_bound"])),
                "activated_slot_postings_bound_frac_of_live_mean":
                    float(np.mean(art_stats["activated_slot_postings_bound_frac"])),
                "activated_slot_postings_bound_rule": "live postings in activated slots; a pruning bound, not traversed",
                "numpy_route_ms_median": float(np.median(art_stats["route_ms"])),
                "D_available_at_route": False,
            },
        },
        "verdict": verdict,
    }
    receipt = _json_clean(receipt)
    tmp = out.with_name(f"{out.name}.tmp-{uuid.uuid4().hex}")
    try:
        tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
        os.replace(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return receipt


def _print_report(r: dict[str, Any]) -> None:
    print(f"pools: dev={len(r['dataset']['pools'])} train_steps/arm={r['training']['steps_per_arm']} "
          f"overlap_audit={r['dataset']['overlap_audit']}")
    print(f"{'arm':<20}" + "".join(f"{m[:22]:>24}" for m in METRICS))
    rows = {**r["arms"], **r["controls"]["metrics"]}
    for name, ms in rows.items():
        cells = []
        for m in METRICS:
            v = ms[m]
            cells.append(f"{'-' if v['value'] is None else f'{v['value']:.3f}'} ({v['denominator']})".rjust(24))
        print(f"{name:<20}" + "".join(cells))
    for c, d in r["paired_bootstrap_joint_set_minus"].items():
        a, b = d["all_support_hit_at_B"], d["bridge_intersection_recall"]
        print(f"joint_set - {c:<15} all_support {a['delta']} ci95={a['ci95']} | bridge {b['delta']} ci95={b['ci95']}")
    print(f"VERDICT: {r['verdict']['verdict']}")
    for reason in r["verdict"]["failed_conditions"]:
        print(f"  - {reason}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--encoder", choices=("bge", "qwen", "hash"), default="bge")
    ap.add_argument("--device", default="cpu", choices=("cpu",), help="encoder device (CPU-only, hard-pinned)")
    ap.add_argument("--dim", type=int, default=None, help="hash/qwen dim (bge is native 384)")
    ap.add_argument("--encode-batch", type=int, default=32)
    ap.add_argument("--cache-npz", default=None, help="embedding cache (default: next to --out, keyed by manifest)")
    ap.add_argument("--n-train-pools", type=int, default=40)
    ap.add_argument("--n-dev-pools", type=int, default=16)
    ap.add_argument("--n-slots", type=int, default=128)
    ap.add_argument("--link-budget", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--budget", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--chunk-size", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--out", default="data_local/world_state_musique.json")
    args = ap.parse_args()
    if args.n_dev_pools < MIN_DEV_POOLS:
        ap.error(f"--n-dev-pools must be >= {MIN_DEV_POOLS} (swapped_G control)")
    _print_report(run(args))


if __name__ == "__main__":
    main()
