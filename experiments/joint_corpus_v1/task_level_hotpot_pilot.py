"""Exploratory task-level comparison of the frozen joint atlas and strong search.

This pilot uses the ten deterministic NanoHotpotQA holdout questions, the
immutable rank-128 Atlas generation, one shared local Qwen3-0.6B planner and
answerer, and byte-verified reads. It does not refit the Atlas. The sample is
small and has previously appeared in retrieval diagnostics, so results are
descriptive only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import string
import tempfile
import time
import unicodedata
from typing import Any, Mapping

import numpy as np
import torch

from experiments.joint_corpus_v1.atlas import CorpusAtlas
from experiments.joint_corpus_v1.embedder import Qwen3TextEmbedder, fingerprint_tokenizer
from experiments.joint_corpus_v1.harness_loop import (
    EpisodeBudget,
    FrozenObligationManifest,
    JointCorpusSession,
    load_pinned_cached_sources,
)
from experiments.joint_corpus_v1.atlas_eval import _load_cached_embeddings
from experiments.joint_corpus_v1.train_eval import (
    DEFAULT_EMBEDDER_PATH,
    _load_mteb,
    _load_nano_hotpot,
)


DEFAULT_ATLAS_ROOT = Path(tempfile.gettempdir()) / "lsr_joint_corpus_atlas_v2"
DEFAULT_CACHE_DIR = Path(tempfile.gettempdir()) / "lsr_joint_corpus_v2_cache"
DEFAULT_WRITER_PATH = (
    Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3-0.6B"
    / "snapshots" / "c1899de289a04d12100db370d81485cdf75e47ca"
)
DEFAULT_ANSWERS = (
    Path(tempfile.gettempdir()) / "lsr_joint_corpus_hotpot_eval"
    / "hotpot_dev_distractor_v1.json"
)
DEFAULT_GENERATION_ID = "1796153342441053800-2ee12c40c1fe"
HOT_POT_DEV_SHA256 = "4e9ecb5c8d3b719f624d66b60f8d56bf227f03914f5f0753d6fa1b359d7104ea"
HOT_POT_DEV_SOURCE = "https://github.com/hotpotqa/hotpot"
HOT_POT_DEV_MIRROR = (
    "https://huggingface.co/datasets/RAGLAB/data/resolve/main/"
    "eval_datasets/HotPotQA/hotpot_dev_distractor_v1.json"
)
DATASET_ORDER = ("scifact", "nfcorpus", "nano_hotpotqa", "arguana")
TOOL_CALL_CAP = 14
TOTAL_CALL_CAP = 16
EVIDENCE_TOKEN_CAP = 8192
MODEL_TOKEN_CAP = 16384
PLAN_OUTPUT_CAP = 128
ANSWER_OUTPUT_CAP = 1024
SEARCH_CANDIDATES_PER_VIEW = 6
SEARCH_READ_CAP = 7
RRF_DEPTH = 100
RRF_K = 60
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")


@dataclass(frozen=True)
class HotpotTask:
    task_id: str
    question: str
    answer: str
    qrel_doc_ids: tuple[str, ...]
    support_titles: tuple[str, ...]
    task_type: str
    difficulty: str


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_normalize(text: str) -> str:
    value = unicodedata.normalize("NFKC", text).casefold()
    return "".join(character for character in value if character.isalnum())


def load_hotpot_tasks(answer_file: str | Path, nano_data=None) -> tuple[list[HotpotTask], dict]:
    """Join the NanoHotpotQA task IDs to the official HotpotQA answer labels."""
    path = Path(answer_file)
    if not path.is_file():
        raise FileNotFoundError(f"HotpotQA answer file not found: {path}")
    file_hash = _sha256_file(path)
    if file_hash != HOT_POT_DEV_SHA256:
        raise ValueError("HotpotQA dev file checksum differs from the reviewed source file")
    if nano_data is None:
        nano_data = _load_nano_hotpot()
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("HotpotQA dev file must contain a JSON list")
    by_id = {str(row.get("_id", "")): row for row in rows if isinstance(row, Mapping)}
    if len(by_id) != len(rows):
        raise ValueError("HotpotQA dev file has missing or duplicate task IDs")
    chunks = {chunk.chunk_id: chunk.text for chunk in nano_data.chunks}

    tasks = []
    for task_id in nano_data.query_ids("test"):
        row = by_id.get(task_id)
        if row is None:
            raise ValueError(f"NanoHotpotQA test ID is missing from HotpotQA dev: {task_id}")
        question = str(row.get("question", "")).strip()
        if not question or question != nano_data.queries[task_id].strip():
            raise ValueError(f"HotpotQA question text does not match NanoHotpotQA ID {task_id}")
        qrel_doc_ids = tuple(doc_id for doc_id, _ in nano_data.qrels.get(task_id, ()))
        if len(qrel_doc_ids) != 2 or any(doc_id not in chunks for doc_id in qrel_doc_ids):
            raise ValueError(f"expected two in-corpus qrel sources for task {task_id}")
        context = row.get("context")
        support_facts = row.get("supporting_facts")
        if not isinstance(context, list) or not isinstance(support_facts, list):
            raise ValueError(f"HotpotQA task {task_id} is missing context or support annotations")
        context_text = {
            str(item[0]): " ".join(str(sentence) for sentence in item[1])
            for item in context if isinstance(item, list) and len(item) == 2
        }
        support_titles = tuple(sorted({str(item[0]) for item in support_facts
                                       if isinstance(item, list) and len(item) == 2}))
        if len(support_titles) != 2:
            raise ValueError(f"expected two official support titles for task {task_id}")
        matched_titles = []
        for doc_id in qrel_doc_ids:
            source_text = _source_normalize(chunks[doc_id])
            matches = [title for title, text in context_text.items()
                       if _source_normalize(text) == source_text]
            if len(matches) != 1 or matches[0] not in support_titles:
                raise ValueError(f"qrel source does not uniquely match an official support paragraph: {task_id}")
            matched_titles.append(matches[0])
        if set(matched_titles) != set(support_titles):
            raise ValueError(f"qrel sources do not cover both official support titles: {task_id}")
        tasks.append(HotpotTask(
            task_id=task_id,
            question=question,
            answer=str(row.get("answer", "")),
            qrel_doc_ids=qrel_doc_ids,
            support_titles=support_titles,
            task_type=str(row.get("type", "")),
            difficulty=str(row.get("level", "")),
        ))
    if len(tasks) != len(nano_data.query_ids("test")) or not tasks:
        raise ValueError("HotpotQA task join is incomplete")
    return tasks, {
        "answer_file_sha256": file_hash,
        "official_answer_file_rows": len(rows),
        "nano_hotpotqa_revision": nano_data.revision,
        "nano_hotpotqa_corpus_rows": len(nano_data.chunks),
        "nano_hotpotqa_query_rows": len(nano_data.queries),
        "nano_hotpotqa_train_queries": len(nano_data.query_ids("train")),
        "nano_hotpotqa_test_queries": len(tasks),
        "split": "deterministic SHA256(query_id)[0] mod 5; not an official HotpotQA split",
        "qrel_support_paragraph_identity_matches": sum(len(t.qrel_doc_ids) for t in tasks),
    }


def normalize_hotpot_answer(text: str) -> str:
    """HotpotQA-style lowercase, punctuation/article removal, and whitespace fix."""
    value = text.lower()
    value = "".join(character for character in value if character not in string.punctuation)
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    return " ".join(value.split())


def score_answer(prediction: str, reference: str) -> dict[str, float | int]:
    pred = normalize_hotpot_answer(prediction).split()
    gold = normalize_hotpot_answer(reference).split()
    common = sum(min(pred.count(token), gold.count(token)) for token in set(pred))
    if not pred or not gold:
        f1 = float(pred == gold)
    elif common == 0:
        f1 = 0.0
    else:
        precision = common / len(pred)
        recall = common / len(gold)
        f1 = 2.0 * precision * recall / (precision + recall)
    return {"exact_match": int(pred == gold), "token_f1": f1}


def fallback_queries(question: str) -> list[str]:
    variants = [question.strip(), f"evidence for {question.strip()}",
                f"supporting details for {question.strip()}"]
    result = []
    for value in variants:
        value = value[:240].strip()
        if value.casefold() not in {item.casefold() for item in result}:
            result.append(value)
    suffix = 1
    while len(result) < 3:
        candidate = f"{question.strip()[:220]} source {suffix}"
        suffix += 1
        if candidate.casefold() not in {item.casefold() for item in result}:
            result.append(candidate)
    return result[:3]


def parse_query_plan(text: str, question: str) -> tuple[list[str], bool]:
    """Accept one strict JSON query roster; use a marked deterministic fallback."""
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            payload = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, Mapping):
            values = payload.get("queries")
            if (isinstance(values, list) and len(values) == 3
                    and all(isinstance(item, str) and 1 <= len(item.strip()) <= 240
                            for item in values)
                    and len({item.strip().casefold() for item in values}) == 3):
                return [item.strip() for item in values], True
    return fallback_queries(question), False


def _normalized_manifest_file_names(files: Mapping[str, Any]) -> set[str]:
    """Normalize JSON path keys written by POSIX or Windows hosts."""
    return {str(file_name).replace("\\", "/") for file_name in files}


def _load_pinned_datasets(atlas: CorpusAtlas, cache_dir: Path) -> dict:
    manifests = atlas.metadata.get("dataset_manifests")
    cache_manifests = atlas.metadata.get("dataset_embedding_caches")
    if not isinstance(manifests, Mapping) or not isinstance(cache_manifests, Mapping):
        raise ValueError("Atlas must bind data revisions and embedding cache manifests")
    datasets = {}
    for name in DATASET_ORDER:
        manifest = manifests.get(name)
        cache_manifest = cache_manifests.get(name)
        if not isinstance(manifest, Mapping) or not isinstance(cache_manifest, Mapping):
            raise ValueError(f"Atlas generation is missing the {name} cache pin")
        revision = str(manifest.get("revision", ""))
        if name == "nano_hotpotqa":
            data = _load_nano_hotpot(revision=revision)
        else:
            # Atlas manifests are JSON written on Windows, so normalize separators
            # before selecting the pinned qrel splits.
            file_names = _normalized_manifest_file_names(
                dict(manifest.get("files_sha256", {}))
            )
            train_split = "train" if "qrels/train.jsonl" in file_names else "test"
            test_split = "test" if "qrels/test.jsonl" in file_names else train_split
            data = _load_mteb(name, train_split, test_split, revision=revision)
        execution_manifest = cache_manifest.get("execution_manifest")
        if not isinstance(execution_manifest, Mapping) or not _load_cached_embeddings(
            data, cache_dir=cache_dir, execution_manifest=dict(execution_manifest),
        ):
            raise FileNotFoundError(f"pinned cached embeddings are unavailable for {name}")
        datasets[name] = data
    return datasets


class BM25Index:
    """Small deterministic BM25 index used as the lexical half of RRF."""

    def __init__(self, documents: list[str]) -> None:
        self.document_count = len(documents)
        self.lengths: list[int] = []
        document_frequency: Counter[str] = Counter()
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for index, text in enumerate(documents):
            counts = Counter(match.group().casefold() for match in TOKEN_PATTERN.finditer(text))
            self.lengths.append(sum(counts.values()))
            document_frequency.update(counts.keys())
            for token, frequency in counts.items():
                self.postings[token].append((index, frequency))
        self.average_length = sum(self.lengths) / max(self.document_count, 1)
        self.scales = np.asarray([
            1.2 * (0.25 + 0.75 * length / max(self.average_length, 1.0))
            for length in self.lengths
        ], dtype=np.float32)
        self.idf = {
            token: math.log1p((self.document_count - df + 0.5) / (df + 0.5))
            for token, df in document_frequency.items()
        }

    def score(self, query: str) -> np.ndarray:
        scores = np.zeros(self.document_count, dtype=np.float32)
        for token in sorted({match.group().casefold() for match in TOKEN_PATTERN.finditer(query)}):
            weight = self.idf.get(token)
            if weight is None:
                continue
            for index, frequency in self.postings[token]:
                scores[index] += weight * 2.2 * frequency / (frequency + self.scales[index])
        return scores


class DenseBM25RRFBackend:
    """Pinned exact dense plus BM25 reciprocal-rank fusion for the search control."""

    def __init__(self, vectors, records, locators, bm25: BM25Index, device: str) -> None:
        self.vectors = torch.as_tensor(vectors, dtype=torch.float32, device=device)
        self.records = list(records)
        self.locators = locators
        self.bm25 = bm25
        self.device = device
        self.current_query = ""
        self.chunk_ids = [str(row["chunk_id"]) for row in self.records]
        self.collections = dict(Counter(str(row["collection"]) for row in self.records))

    def __call__(self, query_vector: torch.Tensor, candidate_count: int) -> dict:
        if not self.current_query.strip():
            raise ValueError("dense+BM25 route needs the current query text")
        query = torch.as_tensor(query_vector, dtype=torch.float32, device=self.device)
        dense = (self.vectors @ query).detach().cpu().numpy()
        lexical = self.bm25.score(self.current_query)
        dense_order = np.lexsort((np.asarray(self.chunk_ids), -dense))[:RRF_DEPTH]
        lexical_order = np.lexsort((np.asarray(self.chunk_ids), -lexical))[:RRF_DEPTH]
        fused: dict[int, float] = defaultdict(float)
        for rank, index in enumerate(dense_order, start=1):
            fused[int(index)] += 1.0 / (RRF_K + rank)
        for rank, index in enumerate(lexical_order, start=1):
            fused[int(index)] += 1.0 / (RRF_K + rank)
        order = sorted(fused, key=lambda index: (-fused[index], self.chunk_ids[index]))
        candidates = []
        collection_counts: Counter[str] = Counter()
        for index in order[:candidate_count]:
            record = self.records[index]
            collection = str(record["collection"])
            chunk_id = str(record["chunk_id"])
            locator = self.locators.get((collection, chunk_id))
            if locator is None:
                raise ValueError(f"search backend row is outside pinned source map: {chunk_id}")
            candidates.append({
                **dict(locator),
                "rank": len(candidates) + 1,
                "approximate_similarity": float(dense[index]),
                "rrf_score": float(fused[index]),
            })
            collection_counts[collection] += 1
        return {
            "atlas": {"source_count": len(self.records), "collections": self.collections},
            "likely_collections": dict(collection_counts),
            "area_collection_mix": {},
            "area_collection_mix_interpretation": "No latent area inference; candidates came from dense plus BM25 RRF.",
            "matching_latent_areas": [],
            "coarse_source_candidates": candidates,
            "coverage_signal": {},
        }


class CachedQueryEmbedder:
    """Preserve the pinned encoder identity while batching query encoding."""

    def __init__(self, base: Qwen3TextEmbedder) -> None:
        self.base = base
        self.tokenizer = base.tokenizer
        self.model_path = base.model_path
        self.model_id = base.model_id
        self.width = base.width
        self.max_length = base.max_length
        self.cache: dict[str, np.ndarray] = {}

    def query_text(self, value: str) -> str:
        return self.base.query_text(value)

    def add(self, values: list[str]) -> None:
        missing = list(dict.fromkeys(value for value in values if value not in self.cache))
        if not missing:
            return
        encoded = np.asarray(self.base.encode(missing, query=True), dtype=np.float32)
        if encoded.ndim != 2 or encoded.shape != (len(missing), self.width):
            raise ValueError("query embedder returned an unexpected vector shape")
        for text, vector in zip(missing, encoded, strict=True):
            self.cache[text] = vector

    def encode(self, values: list[str], *, query: bool) -> list[np.ndarray]:
        if not query:
            return self.base.encode(values, query=False)
        missing = [value for value in values if value not in self.cache]
        if missing:
            raise KeyError("query vectors must be batch-encoded and pinned before routing")
        return [self.cache[value] for value in values]


def _build_orientation_context(view: Mapping[str, Any], reads: list[dict]) -> str:
    orientation = view.get("orientation", {})
    lines = [str(orientation.get("text", ""))]
    lines.append("Latent area composition (uncalibrated routing hints):")
    for area in orientation.get("latent_areas", []):
        lines.append(json.dumps({
            "slot_id": area.get("slot_id"),
            "collection_chunk_counts": area.get("collection_chunk_counts", {}),
            "supporting_source_count": area.get("supporting_source_count"),
        }, ensure_ascii=True, sort_keys=True))
    if reads:
        lines.append("Exact pinned map-reference passages (inspect as evidence, not as map claims):")
        lines.extend(
            f"[M{index}] collection={item.get('collection')} source={item.get('source_id')}\n{item['text']}"
            for index, item in enumerate(reads, start=1)
        )
    return "\n".join(line for line in lines if line)


def _build_planner_messages(question: str, orientation_context: str) -> list[dict[str, str]]:
    system = (
        "Plan searches only; do not answer the task. Return exactly one JSON object with a "
        "queries array of three distinct short searches. Do not invent evidence or claim absence."
    )
    body = f"Question: {question}"
    if orientation_context:
        body += (
            "\n\nAtlas orientation, an uncalibrated routing hint rather than evidence:\n"
            + orientation_context
        )
    body += "\n\nReturn exactly: {\"queries\":[\"...\",\"...\",\"...\"]}"
    return [{"role": "system", "content": system}, {"role": "user", "content": body}]


def _render_answer_prompt(question: str, orientation_context: str, reads: list[dict]) -> list[dict[str, str]]:
    system = (
        "Use the exact opened source passages to answer the question. The atlas orientation is routing "
        "context, not proof; do not rely on map claims unless the opened passages support them. "
        "Solve carefully and return the shortest correct answer, with no extra explanation after it."
    )
    body = f"Question: {question}"
    if orientation_context:
        body += "\n\nAtlas orientation (not evidence):\n" + orientation_context
    body += "\n\nVerified opened passages:\n"
    if reads:
        body += "\n\n".join(
            f"[E{index:02d}] collection={item.get('collection')} source={item.get('source_id')}\n{item['text']}"
            for index, item in enumerate(reads, start=1)
        )
    else:
        body += "No source text was opened."
    return [{"role": "system", "content": system}, {"role": "user", "content": body}]


def _format_messages(tokenizer, messages: list[dict[str, str]], *, thinking: bool) -> str:
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking,
    )


def _extract_final_answer(raw: str, *, thinking: bool) -> tuple[str, bool]:
    """Never score or persist an unfinished private reasoning trace as an answer."""
    if not thinking:
        return raw.strip(), True
    marker = "</think>"
    if marker not in raw:
        return "", False
    return raw.rsplit(marker, 1)[-1].strip(), True


def _map_context_visible(orientation_context: str, serialized_prompt: str) -> bool:
    """Require the whole map block, not a generic marker, in the writer input."""
    return bool(orientation_context) and orientation_context in serialized_prompt


def _generate_batches(model, tokenizer, prompts: list[str], *, max_new_tokens: int,
                      thinking: bool, device: str, batch_size: int) -> list[dict]:
    outputs = []
    tokenizer.padding_side = "left"
    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start:start + batch_size]
        batch = tokenizer(
            batch_prompts, return_tensors="pt", padding=True, truncation=False,
            add_special_tokens=False,
        ).to(device)
        with torch.inference_mode():
            generated = model.generate(
                **batch,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        generated_tokens = generated[:, batch["input_ids"].shape[1]:]
        for index in range(len(batch_prompts)):
            token_ids = generated_tokens[index].tolist()
            count = len(token_ids)
            if tokenizer.eos_token_id in token_ids:
                count = token_ids.index(tokenizer.eos_token_id) + 1
            raw = tokenizer.decode(generated_tokens[index, :count], skip_special_tokens=True).strip()
            final, complete_thinking = _extract_final_answer(raw, thinking=thinking)
            outputs.append({
                "raw": raw,
                "text": final,
                "new_tokens": count,
                "complete_thinking": complete_thinking,
            })
    return outputs


def _read_map_examples(session: JointCorpusSession, view: dict, *, limit: int = 3) -> list[dict]:
    references = [reference for area in view["orientation"]["latent_areas"]
                  for reference in area["representative_sources"]]
    reads = []
    for reference in references[:limit]:
        result = session.read_exact(str(reference["handle"]))
        if result.get("status") == "VERIFIED_SOURCE_BYTES" and isinstance(result.get("text"), str):
            reads.append(result)
    return reads


def _read_search_candidates(session: JointCorpusSession, routes: list[dict], *, limit: int) -> list[dict]:
    reads = []
    seen: set[tuple[str, str]] = set()
    attempts = 0
    for depth in range(SEARCH_CANDIDATES_PER_VIEW):
        for route in routes:
            candidates = route.get("candidates", [])
            if depth >= len(candidates) or attempts >= limit:
                continue
            candidate = candidates[depth]
            key = (str(candidate.get("collection", "")), str(candidate.get("chunk_id", "")))
            if key in seen:
                continue
            seen.add(key)
            attempts += 1
            result = session.read_exact(str(candidate["handle"]))
            if result.get("status") == "VERIFIED_SOURCE_BYTES" and isinstance(result.get("text"), str):
                reads.append(result)
        if attempts >= limit:
            break
    return reads


def _make_manifest(task_id: str) -> FrozenObligationManifest:
    return FrozenObligationManifest.from_payload({
        "schema": "lsr-joint-corpus-obligations-v1",
        "task_id": task_id,
        "obligations": [{"id": "primary-evidence", "required": True, "alternatives": []}],
    })


def _make_budget(token_count, tokenizer_fingerprint: str) -> EpisodeBudget:
    return EpisodeBudget(
        max_total_calls=TOTAL_CALL_CAP,
        max_tool_calls=TOOL_CALL_CAP,
        max_evidence_tokens=EVIDENCE_TOKEN_CAP,
        max_total_model_tokens=MODEL_TOKEN_CAP,
        tokenizer_fingerprint=tokenizer_fingerprint,
        _token_count=token_count,
    )


def _prepare_episode(task: HotpotTask, *, arm: str, atlas: CorpusAtlas,
                     sources, embedder: CachedQueryEmbedder, backend: DenseBM25RRFBackend,
                     token_count, tokenizer_fingerprint: str) -> dict:
    budget = _make_budget(token_count, tokenizer_fingerprint)
    manifest = _make_manifest(task.task_id)
    map_session = None
    orientation_context = ""
    map_reads = []
    if arm == "atlas_then_search":
        map_session = JointCorpusSession(
            atlas, sources, embedder, obligation_manifest=manifest, budget=budget,
        )
        view = map_session.route_view(
            query=task.question,
            view_id="atlas-orientation",
            relation="rewrite",
            obligation_id="primary-evidence",
            candidate_count=0,
            orientation_area_count=3,
            examples_per_area=1,
        )
        map_reads = _read_map_examples(map_session, view, limit=3)
        orientation_context = _build_orientation_context(view, map_reads)
    search_session = JointCorpusSession(
        atlas,
        sources,
        embedder,
        obligation_manifest=manifest,
        route_backend=backend,
        route_backend_fingerprint="qwen3-embedding-0.6b-dense-bm25-rrf-v1",
        route_backend_cost_profile={
            "provider_model_calls_per_route": 0,
            "provider_tokens_per_route": 0,
            "compute_device": "cuda Qwen embeddings; local CPU BM25/RRF",
        },
        budget=budget,
    )
    planner_messages = _build_planner_messages(task.question, orientation_context)
    return {
        "task": task,
        "arm": arm,
        "budget": budget,
        "map_session": map_session,
        "search_session": search_session,
        "backend": backend,
        "map_reads": map_reads,
        "orientation_context": orientation_context,
        "planner_messages": planner_messages,
        "planner_prompt": None,
        "planner_queries": None,
        "planner_valid": None,
        "search_reads": [],
        "final_messages": None,
        "final_prompt": None,
        "answer_output": None,
    }


def _count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def _reserve_prompt(run: dict, tokenizer, prompt: str, max_output_tokens: int) -> int:
    input_tokens = _count_tokens(tokenizer, prompt)
    run["budget"].reserve_model_call(
        input_tokens=input_tokens, max_output_tokens=max_output_tokens,
    )
    return input_tokens


def _route_queries(run: dict, queries: list[str]) -> None:
    session = run["search_session"]
    backend = run["backend"]
    routes = []
    for index, query in enumerate(queries):
        backend.current_query = query
        view_id = f"search-{index + 1}"
        routes.append(session.route_view(
            query=query,
            view_id=view_id,
            relation="rewrite" if index == 0 else "disambiguation",
            obligation_id="primary-evidence",
            parent_view_id=f"search-{index}" if index else None,
            candidate_count=SEARCH_CANDIDATES_PER_VIEW,
            orientation_area_count=1,
            examples_per_area=1,
        ))
    # Both arms get the same three search routes and seven exact-source reads.
    # The Atlas arm's orientation route and representative reads are additional
    # measured overhead, not a subtraction from the downstream search allowance.
    run["search_reads"] = _read_search_candidates(session, routes, limit=SEARCH_READ_CAP)
    run["search_routes"] = routes


def _evidence_recall(task: HotpotTask, reads: list[dict]) -> float:
    gold = {f"nano_hotpotqa:{doc_id}" for doc_id in task.qrel_doc_ids}
    found = {str(item.get("source_id")) for item in reads
             if item.get("collection") == "nano_hotpotqa"}
    return len(gold.intersection(found)) / max(len(gold), 1)


def _source_read_receipts(reads: list[dict], lane: str, tokenizer, *,
                          planner_visible: bool, writer_visible: bool) -> list[dict]:
    receipts = []
    for item in reads:
        text = item.get("text")
        if item.get("status") != "VERIFIED_SOURCE_BYTES" or not isinstance(text, str):
            raise ValueError("pilot result contains a non-verified source read")
        encoded = text.encode("utf-8")
        receipts.append({
            "lane": lane,
            "planner_visible": planner_visible,
            "writer_visible": writer_visible,
            "collection": item.get("collection"),
            "source_id": item.get("source_id"),
            "source_uri": item.get("source_uri"),
            "revision": item.get("revision"),
            "start_byte": item.get("start_byte"),
            "end_byte": item.get("end_byte"),
            "span_sha256": item.get("span_sha256"),
            "text_sha256": hashlib.sha256(encoded).hexdigest(),
            "text_utf8_bytes": len(encoded),
            "text_tokens": _count_tokens(tokenizer, text),
        })
    return receipts


def _make_arm_result(run: dict, prediction: str, reference: str, tokenizer) -> dict:
    task = run["task"]
    all_reads = [*run["map_reads"], *run["search_reads"]]
    scores = score_answer(prediction, reference)
    budget = run["budget"].receipt()
    map_prompt_present = _map_context_visible(run["writer_map_context"], run["final_prompt"])
    map_planner_present = _map_context_visible(run["orientation_context"], run["planner_prompt"])
    if run["arm"] == "atlas_then_search" and run["map_to_writer"] and not map_prompt_present:
        raise ValueError("Atlas map did not reach the final answer prompt")
    if run["arm"] == "atlas_then_search" and not run["map_to_writer"] and map_prompt_present:
        raise ValueError("hidden-map writer condition unexpectedly received Atlas orientation")
    if run["arm"] == "atlas_then_search" and not map_planner_present:
        raise ValueError("Atlas map did not reach the planner prompt")
    if run["arm"] == "search_only" and map_prompt_present:
        raise ValueError("search-only arm unexpectedly received Atlas orientation")
    if run["arm"] == "search_only" and map_planner_present:
        raise ValueError("search-only arm unexpectedly received Atlas orientation")
    if (budget["tool_calls"] > TOOL_CALL_CAP or budget["model_calls"] != 2
            or budget["tool_calls"] + budget["model_calls"] > TOTAL_CALL_CAP
            or budget["delivered_evidence_tokens"] > EVIDENCE_TOKEN_CAP
            or budget["model_input_output_tokens"] > MODEL_TOKEN_CAP
            or not budget["episode_valid"]):
        raise ValueError(f"episode violated its matched budget: {budget}")
    sessions = [run["search_session"]]
    if run["map_session"] is not None:
        sessions.insert(0, run["map_session"])
    read_receipts = [
        *_source_read_receipts(
            run["map_reads"], "atlas_map", tokenizer,
            planner_visible=True, writer_visible=run["map_to_writer"],
        ),
        *_source_read_receipts(
            run["search_reads"], "search", tokenizer,
            planner_visible=False, writer_visible=True,
        ),
    ]
    read_evidence_tokens = {
        lane: sum(int(item.get("delivered_evidence_tokens", 0)) for item in reads)
        for lane, reads in (("atlas_map", run["map_reads"]), ("search", run["search_reads"]))
    }
    qrel_ids = {f"nano_hotpotqa:{doc_id}" for doc_id in task.qrel_doc_ids}
    map_support_ids = sorted({str(item.get("source_id")) for item in run["map_reads"]}
                             .intersection(qrel_ids))
    search_support_ids = sorted({str(item.get("source_id")) for item in run["search_reads"]}
                                .intersection(qrel_ids))
    return {
        "prediction": prediction,
        **scores,
        "support_qrel_recall": _evidence_recall(task, all_reads),
        "search_only_support_qrel_recall": _evidence_recall(task, run["search_reads"]),
        "writer_visible_support_qrel_recall": _evidence_recall(task, run["writer_reads"]),
        "map_qrel_support_source_ids": map_support_ids,
        "search_qrel_support_source_ids": search_support_ids,
        "verified_source_reads": len(all_reads),
        "map_reference_reads": len(run["map_reads"]),
        "search_evidence_reads": len(run["search_reads"]),
        "search_evidence_read_cap": SEARCH_READ_CAP,
        "planner_queries": run["planner_queries"],
        "planner_json_valid": run["planner_valid"],
        "planner_input_sha256": hashlib.sha256(run["planner_prompt"].encode("utf-8")).hexdigest(),
        "planner_input_tokens": run["planner_input_tokens"],
        "planner_output_tokens": run["planner_output_tokens"],
        "final_input_sha256": hashlib.sha256(run["final_prompt"].encode("utf-8")).hexdigest(),
        "final_input_tokens": run["answer_input_tokens"],
        "final_output_tokens": run["answer_output"]["new_tokens"],
        "atlas_map_visible_in_planner_input": map_planner_present,
        "atlas_map_visible_in_final_input": map_prompt_present,
        "atlas_map_to_writer": run["map_to_writer"],
        "map_context_sha256": (
            hashlib.sha256(run["orientation_context"].encode("utf-8")).hexdigest()
            if run["orientation_context"] else None
        ),
        "map_context_chars": len(run["orientation_context"]),
        "map_context_standalone_tokens": _count_tokens(tokenizer, run["orientation_context"]),
        "map_delivered_evidence_tokens": read_evidence_tokens["atlas_map"],
        "search_delivered_evidence_tokens": read_evidence_tokens["search"],
        "verified_source_read_receipts": read_receipts,
        "answer_complete": bool(run["answer_output"]["complete_thinking"]),
        "search_route_calls": len(run["search_routes"]),
        "route_compute_seconds": sum(float(session.route_compute_seconds) for session in sessions),
        "budget": budget,
        "source_snapshot_sha256": run["search_session"].sources.snapshot_sha256,
        "route_backend_fingerprint": run["search_session"].route_backend_fingerprint,
    }


def run_pilot(*, answer_file: Path, atlas_root: Path, generation_id: str,
              cache_dir: Path, embedder_path: Path, writer_path: Path,
              output_path: Path, device: str = "cuda", limit: int | None = None,
              hide_map_from_writer: bool = False) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    start = time.perf_counter()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    atlas = CorpusAtlas.load(atlas_root, generation_id=generation_id, device="cpu")
    sources = load_pinned_cached_sources(atlas)
    datasets = _load_pinned_datasets(atlas, cache_dir)
    tasks, data_identity = load_hotpot_tasks(
        answer_file, nano_data=datasets["nano_hotpotqa"],
    )
    if limit is not None:
        tasks = tasks[:limit]
    if not tasks:
        raise ValueError("no HotpotQA tasks selected")

    vector_by_key: dict[tuple[str, str], np.ndarray] = {}
    text_by_key: dict[tuple[str, str], str] = {}
    for name, data in datasets.items():
        for chunk, vector in zip(data.chunks, data.document_vectors, strict=True):
            chunk_id = f"{name}:{chunk.chunk_id}"
            key = (name, chunk_id)
            vector_by_key[key] = vector
            text_by_key[key] = chunk.text
    records = list(atlas.records)
    record_keys = [(str(row["collection"]), str(row["chunk_id"])) for row in records]
    if len(set(record_keys)) != len(record_keys) or set(record_keys) != set(vector_by_key):
        raise ValueError("Atlas row IDs do not align exactly with the pinned embedding caches")
    vectors = np.stack([vector_by_key[key] for key in record_keys]).astype(np.float32, copy=False)
    # Share one pinned GPU matrix across all episode backends instead of
    # retaining a full corpus copy for each task and comparison arm.
    vector_tensor = torch.as_tensor(vectors, dtype=torch.float32, device=device)
    texts = [text_by_key[key] for key in record_keys]
    bm25 = BM25Index(texts)

    writer_tokenizer = AutoTokenizer.from_pretrained(writer_path, local_files_only=True)
    writer_tokenizer.padding_side = "left"
    token_counter = lambda text: _count_tokens(writer_tokenizer, text)
    writer_tokenizer_fingerprint = fingerprint_tokenizer(writer_tokenizer)
    base_embedder = Qwen3TextEmbedder(
        embedder_path,
        device=device,
        batch_size=16,
        max_length=int(atlas.metadata["embedding_space"]["max_length"]),
        local_files_only=True,
    )
    embedder = CachedQueryEmbedder(base_embedder)
    embedder.add([task.question for task in tasks])

    locators = sources.locators
    runs = []
    for task in tasks:
        for arm in ("search_only", "atlas_then_search"):
            backend = DenseBM25RRFBackend(vector_tensor, records, locators, bm25, device)
            runs.append(_prepare_episode(
                task,
                arm=arm,
                atlas=atlas,
                sources=sources,
                embedder=embedder,
                backend=backend,
                token_count=token_counter,
                tokenizer_fingerprint=writer_tokenizer_fingerprint,
            ))

    writer_model = AutoModelForCausalLM.from_pretrained(
        writer_path,
        dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
        low_cpu_mem_usage=True,
        local_files_only=True,
        attn_implementation="sdpa",
    ).to(device).eval()
    for run in runs:
        prompt = _format_messages(writer_tokenizer, run["planner_messages"], thinking=False)
        run["planner_prompt"] = prompt
        run["planner_input_tokens"] = _reserve_prompt(run, writer_tokenizer, prompt, PLAN_OUTPUT_CAP)
    planner_outputs = _generate_batches(
        writer_model,
        writer_tokenizer,
        [run["planner_prompt"] for run in runs],
        max_new_tokens=PLAN_OUTPUT_CAP,
        thinking=False,
        device=device,
        batch_size=4,
    )
    all_plan_queries = []
    for run, generated in zip(runs, planner_outputs, strict=True):
        task = run["task"]
        queries, valid = parse_query_plan(generated["text"], task.question)
        run["planner_queries"] = queries
        run["planner_valid"] = valid
        run["planner_output_tokens"] = generated["new_tokens"]
        run["backend"].current_query = ""
        run["budget"].record_model_usage(
            input_tokens=run["planner_input_tokens"], output_tokens=generated["new_tokens"],
        )
        all_plan_queries.extend(queries)
    embedder.add(all_plan_queries)

    for run in runs:
        _route_queries(run, run["planner_queries"])
        all_reads = [*run["map_reads"], *run["search_reads"]]
        run["map_to_writer"] = not (
            hide_map_from_writer and run["arm"] == "atlas_then_search"
        )
        run["writer_map_context"] = (
            run["orientation_context"] if run["map_to_writer"] else ""
        )
        run["writer_reads"] = (
            all_reads if run["map_to_writer"] else list(run["search_reads"])
        )
        run["final_messages"] = _render_answer_prompt(
            run["task"].question, run["writer_map_context"], run["writer_reads"],
        )
        run["final_prompt"] = _format_messages(
            writer_tokenizer, run["final_messages"], thinking=True,
        )
        run["answer_input_tokens"] = _reserve_prompt(
            run, writer_tokenizer, run["final_prompt"], ANSWER_OUTPUT_CAP,
        )

    answer_outputs = _generate_batches(
        writer_model,
        writer_tokenizer,
        [run["final_prompt"] for run in runs],
        max_new_tokens=ANSWER_OUTPUT_CAP,
        thinking=True,
        device=device,
        batch_size=2,
    )
    for run, generated in zip(runs, answer_outputs, strict=True):
        run["answer_output"] = {key: value for key, value in generated.items() if key != "raw"}
        run["budget"].record_model_usage(
            input_tokens=run["answer_input_tokens"], output_tokens=generated["new_tokens"],
        )

    by_task: dict[str, dict[str, dict]] = defaultdict(dict)
    for run in runs:
        task = run["task"]
        result = _make_arm_result(
            run, run["answer_output"]["text"], task.answer, writer_tokenizer,
        )
        by_task[task.task_id][run["arm"]] = result
    task_rows = []
    for task in tasks:
        arms = by_task[task.task_id]
        base = arms["search_only"]
        atlas_result = arms["atlas_then_search"]
        task_rows.append({
            "task_id": task.task_id,
            "task_type": task.task_type,
            "difficulty": task.difficulty,
            "search_only": base,
            "atlas_then_search": atlas_result,
            "paired_delta_f1_atlas_minus_search": atlas_result["token_f1"] - base["token_f1"],
            "paired_delta_em_atlas_minus_search": atlas_result["exact_match"] - base["exact_match"],
        })
    baseline_scores = [row["search_only"]["token_f1"] for row in task_rows]
    atlas_scores = [row["atlas_then_search"]["token_f1"] for row in task_rows]
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        cuda_peak_allocated_bytes = int(torch.cuda.max_memory_allocated())
    else:
        cuda_peak_allocated_bytes = None
    del writer_model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    result = {
        "schema": "lsr-joint-corpus-hotpot-task-level-pilot-v1",
        "experiment_code_sha256": _sha256_file(Path(__file__)),
        "interpretation": (
            "Exploratory fixed-search task-level pilot. Same local planner/answerer, frozen rank-128 Atlas, "
            "pinned NanoHotpotQA corpus, dense+BM25 RRF search, call/evidence/model-token caps. "
            "Not confirmatory: ten deterministic test queries have appeared in earlier retrieval diagnostics."
        ),
        "dataset": data_identity,
        "answer_labels": {
            "source": HOT_POT_DEV_SOURCE,
            "download_mirror": HOT_POT_DEV_MIRROR,
            "format": "official HotpotQA dev distractor v1.1 JSON",
        },
        "atlas": {
            "generation_id": generation_id,
            "atlas_manifest_sha256": hashlib.sha256(
                json.dumps(atlas.metadata, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest(),
            "source_snapshot_sha256": sources.snapshot_sha256,
            "source_count": len(atlas.records),
            "fitting": "none; loaded frozen generation",
        },
        "models": {
            "writer_model": "Qwen/Qwen3-0.6B",
            "writer_snapshot": writer_path.name,
            "writer_model_bytes": (writer_path / "model.safetensors").stat().st_size,
            "writer_tokenizer_fingerprint": writer_tokenizer_fingerprint,
            "query_embedder": str(atlas.metadata["embedding_space"].get("model")),
            "query_embedder_snapshot": str(atlas.metadata["embedding_space"].get("snapshot")),
            "generation": {"planner_thinking": False, "answer_thinking": True,
                           "planner_max_new_tokens": PLAN_OUTPUT_CAP,
                           "answer_max_new_tokens": ANSWER_OUTPUT_CAP,
                           "sampling": False},
        },
        "arms": {
            "search_only": {
                "planner_input": "task question only",
                "search_backend": "exact Qwen dense plus BM25 reciprocal-rank fusion",
                "search_reads_max": SEARCH_READ_CAP,
                "atlas_map_in_final_writer": False,
            },
            "atlas_then_search": {
                "planner_input": "task question plus Atlas orientation and up to three byte-verified map references",
                "search_backend": "the same exact Qwen dense plus BM25 reciprocal-rank fusion",
                "map_references_max": 3,
                "search_reads_max": SEARCH_READ_CAP,
                "atlas_map_in_final_writer": not hide_map_from_writer,
            },
        },
        "writer_map_mode": "planner_and_writer" if not hide_map_from_writer else "planner_only",
        "limits_and_estimand": {
            "total_tool_calls": TOOL_CALL_CAP,
            "total_calls_including_model": TOTAL_CALL_CAP,
            "exact_evidence_tokens": EVIDENCE_TOKEN_CAP,
            "model_input_plus_output_tokens": MODEL_TOKEN_CAP,
            "writer_calls_per_arm": 2,
            "search_estimand": (
                f"fixed search allowance: both arms receive three search routes and up to {SEARCH_READ_CAP} "
                "verified source reads; Atlas orientation routing and up to three map references "
                "are additional overhead reported separately"
            ),
        },
        "compute": {
            "device": device,
            "cuda_peak_allocated_bytes": cuda_peak_allocated_bytes,
            "elapsed_seconds": time.perf_counter() - start,
        },
        "n": len(task_rows),
        "summary": {
            "search_only_mean_hotpot_token_f1": float(np.mean(baseline_scores)),
            "atlas_then_search_mean_hotpot_token_f1": float(np.mean(atlas_scores)),
            "mean_paired_delta_f1": float(np.mean(np.asarray(atlas_scores) - np.asarray(baseline_scores))),
            "search_only_exact_matches": int(sum(row["search_only"]["exact_match"] for row in task_rows)),
            "atlas_then_search_exact_matches": int(sum(row["atlas_then_search"]["exact_match"] for row in task_rows)),
            "atlas_f1_wins_ties_losses": [
                sum(row["paired_delta_f1_atlas_minus_search"] > 1e-12 for row in task_rows),
                sum(abs(row["paired_delta_f1_atlas_minus_search"]) <= 1e-12 for row in task_rows),
                sum(row["paired_delta_f1_atlas_minus_search"] < -1e-12 for row in task_rows),
            ],
            "search_only_mean_support_qrel_recall": float(np.mean([
                row["search_only"]["support_qrel_recall"] for row in task_rows
            ])),
            "atlas_then_search_mean_support_qrel_recall": float(np.mean([
                row["atlas_then_search"]["support_qrel_recall"] for row in task_rows
            ])),
            "all_budgets_valid": all(
                row[arm]["budget"]["episode_valid"]
                for row in task_rows for arm in ("search_only", "atlas_then_search")
            ),
            "all_atlas_final_prompts_include_map": all(
                row["atlas_then_search"]["atlas_map_visible_in_final_input"] for row in task_rows
            ),
            "atlas_writer_visibility_matches_mode": all(
                row["atlas_then_search"]["atlas_map_visible_in_final_input"]
                == (not hide_map_from_writer) for row in task_rows
            ),
            "all_atlas_planner_prompts_include_map": all(
                row["atlas_then_search"]["atlas_map_visible_in_planner_input"] for row in task_rows
            ),
            "equal_search_route_counts": all(
                row["search_only"]["search_route_calls"]
                == row["atlas_then_search"]["search_route_calls"] == 3
                for row in task_rows
            ),
            "equal_search_read_caps": all(
                row["search_only"]["search_evidence_read_cap"]
                == row["atlas_then_search"]["search_evidence_read_cap"] == SEARCH_READ_CAP
                for row in task_rows
            ),
            "answer_completion_counts": {
                arm: sum(row[arm]["answer_complete"] for row in task_rows)
                for arm in ("search_only", "atlas_then_search")
            },
            "no_search_final_prompts_include_map": not any(
                row["search_only"]["atlas_map_visible_in_final_input"] for row in task_rows
            ),
        },
        "tasks": task_rows,
        "elapsed_seconds": time.perf_counter() - start,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", type=Path, default=DEFAULT_ANSWERS)
    parser.add_argument("--atlas-root", type=Path, default=DEFAULT_ATLAS_ROOT)
    parser.add_argument("--generation-id", default=DEFAULT_GENERATION_ID)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--embedder", type=Path, default=DEFAULT_EMBEDDER_PATH)
    parser.add_argument("--writer", type=Path, default=DEFAULT_WRITER_PATH)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int, help="small preflight subset; omitted runs all ten tasks")
    parser.add_argument(
        "--hide-map-from-writer", action="store_true",
        help="diagnostic ablation: planner sees Atlas, final writer receives only exact search reads",
    )
    args = parser.parse_args(argv)
    if args.output.resolve() == Path(__file__).resolve():
        raise ValueError("result output may not overwrite the experiment runner")
    result = run_pilot(
        answer_file=args.answers,
        atlas_root=args.atlas_root,
        generation_id=args.generation_id,
        cache_dir=args.cache_dir,
        embedder_path=args.embedder,
        writer_path=args.writer,
        output_path=args.output,
        device=args.device,
        limit=args.limit,
        hide_map_from_writer=args.hide_map_from_writer,
    )
    print(json.dumps({"summary": result["summary"], "n": result["n"],
                      "elapsed_seconds": result["elapsed_seconds"],
                      "output": str(args.output)}, ensure_ascii=True, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
