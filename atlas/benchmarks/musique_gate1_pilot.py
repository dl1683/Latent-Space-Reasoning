"""Run the pinned MuSiQue full-dev public multi-hop routing pilot.

The input is the official ``musique_ans_v1.0_dev.jsonl`` release file. It is
deduplicated into one corpus-wide paragraph set; each query keeps all annotated
supporting passages. The shared pilot runner compares equal ten-open controls
and logs candidate-union -> selected-edge -> transport-frontier -> final-support
losses for a true and degree-preserving shuffled graph.

No qrels are used to build vectors, the centroid index, or graph edges. This is
one public-domain Gate 1 receipt, not the complete three-domain Gate 1 or Gate 4.

Run with 24-thread CPU BLAS after building the CUDA embedding cache:

    python -m atlas.benchmarks.musique_gate1_pilot --input <musique_ans_v1.0_dev.jsonl> --embeddings <cache.npz> --output <result.json>
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

from atlas.benchmarks.embed_musique import (
    DATASET_ID,
    DATASET_LICENSE,
    DATASET_RELEASE,
    DATASET_SOURCE,
    MODEL_ID,
    MODEL_REVISION,
    QUERY_INSTRUCTION,
    _sha256_file,
)
from atlas.benchmarks.joint_multihop_router_core import _normalize_rows, run_on_inputs


EXPECTED_QUESTIONS = 2417
STOPWORDS_PATH = Path(__file__).with_name("english_stopwords_sklearn_1_9_1.txt")
TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


def _record_documents_and_supports(
    input_path: Path,
) -> tuple[list[dict[str, Any]], list[str], list[str], list[str], list[str], dict[str, set[int]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    document_ids: list[str] = []
    document_texts: list[str] = []
    document_row: dict[str, int] = {}
    query_ids: list[str] = []
    query_texts: list[str] = []
    supports: dict[str, set[int]] = defaultdict(set)
    candidate_counts: Counter[int] = Counter()
    support_counts: Counter[int] = Counter()
    hop_counts: Counter[int] = Counter()
    qrel_rows = 0
    with input_path.open("r", encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            records.append(record)
            query_id = str(record["id"])
            if query_id in supports:
                raise ValueError(f"duplicate MuSiQue query ID: {query_id}")
            query_ids.append(query_id)
            query_texts.append(str(record["question"]))
            paragraphs = record.get("paragraphs", [])
            candidate_counts[len(paragraphs)] += 1
            if not paragraphs:
                raise ValueError(f"MuSiQue query {query_id} has no candidate paragraphs")
            for paragraph in paragraphs:
                text = f"{paragraph['title']}\n{paragraph['paragraph_text']}"
                document_id = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if document_id not in document_row:
                    document_row[document_id] = len(document_ids)
                    document_ids.append(document_id)
                    document_texts.append(text)
                if paragraph.get("is_supporting") is True:
                    supports[query_id].add(document_row[document_id])
                    qrel_rows += 1
            expected_supports = len(record.get("question_decomposition", []))
            if len(supports[query_id]) != expected_supports:
                raise ValueError(f"support set disagrees with hop decomposition for {query_id}")
            support_counts[len(supports[query_id])] += 1
            hop_counts[expected_supports] += 1
    if len(records) != EXPECTED_QUESTIONS:
        raise ValueError(f"expected {EXPECTED_QUESTIONS} MuSiQue-Ans dev questions")

    source_sha256 = _sha256_file(input_path)
    source_metadata = {
        "input_file": input_path.name,
        "input_file_bytes": input_path.stat().st_size,
        "input_file_sha256": source_sha256,
        "candidate_paragraph_count_distribution": {
            str(count): frequency for count, frequency in sorted(candidate_counts.items())
        },
        "hop_count_distribution": {
            str(count): frequency for count, frequency in sorted(hop_counts.items())
        },
        "support_count_distribution": {
            str(count): frequency for count, frequency in sorted(support_counts.items())
        },
        "qrel_rows": qrel_rows,
    }
    return (
        records,
        document_ids,
        document_texts,
        query_ids,
        query_texts,
        dict(supports),
        source_metadata,
    )


def _load_stopwords(path: Path) -> tuple[set[str], str]:
    if not path.is_file():
        raise FileNotFoundError(f"pinned English stopword snapshot is missing: {path}")
    words = {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    if len(words) != 318:
        raise ValueError("pinned scikit-learn 1.9.1 English stopword count changed")
    return words, _sha256_file(path)


def _zero_overlap_supports(
    query_ids: list[str],
    query_texts: list[str],
    document_texts: list[str],
    supports: dict[str, set[int]],
    stopwords: set[str],
) -> dict[str, set[int]]:
    def content_tokens(text: str) -> set[str]:
        return {token.casefold() for token in TOKEN_RE.findall(text) if token.casefold() not in stopwords}

    document_tokens = [content_tokens(text) for text in document_texts]
    result: dict[str, set[int]] = {}
    for query_id, query_text in zip(query_ids, query_texts):
        query_tokens = content_tokens(query_text)
        result[query_id] = {
            document_id
            for document_id in supports[query_id]
            if not query_tokens.intersection(document_tokens[document_id])
        }
    return result


def _load_inputs(input_path: Path, embedding_path: Path) -> dict[str, Any]:
    (
        _records,
        document_ids,
        document_texts,
        query_ids,
        query_texts,
        supports,
        source_metadata,
    ) = _record_documents_and_supports(input_path)
    source_sha256 = source_metadata["input_file_sha256"]
    with np.load(embedding_path, allow_pickle=False) as cache:
        cached_document_ids = [str(value) for value in cache["document_ids"].tolist()]
        cached_query_ids = [str(value) for value in cache["query_ids"].tolist()]
        document_vectors = np.asarray(cache["document_vectors"], dtype=np.float32)
        query_vectors = np.asarray(cache["query_vectors"], dtype=np.float32)
        embedding_manifest = json.loads(str(cache["manifest_json"].item()))
    if embedding_manifest.get("schema") != "musique-qwen-embedding-cache-v1":
        raise ValueError("embedding cache schema is unknown")
    if (
        embedding_manifest.get("dataset_id") != DATASET_ID
        or embedding_manifest.get("input_file_sha256") != source_sha256
        or embedding_manifest.get("model_id") != MODEL_ID
        or embedding_manifest.get("model_revision") != MODEL_REVISION
        or embedding_manifest.get("query_instruction") != QUERY_INSTRUCTION
    ):
        raise ValueError("embedding cache does not match the pinned MuSiQue/model protocol")
    if cached_document_ids != document_ids or cached_query_ids != query_ids:
        raise ValueError("embedding cache order differs from the pinned source JSONL")
    if document_vectors.shape != (len(document_ids), 1024):
        raise ValueError("document vector shape differs from the pinned paragraph union")
    if query_vectors.shape != (len(query_ids), 1024):
        raise ValueError("query vector shape differs from the pinned query list")

    stopwords, stopword_sha256 = _load_stopwords(STOPWORDS_PATH)
    zero_supports = _zero_overlap_supports(
        query_ids, query_texts, document_texts, supports, stopwords
    )
    dataset_revision = f"{DATASET_RELEASE};source_sha256={source_sha256}"
    source_hashes = {input_path.name: source_sha256}
    return {
        "dataset_id": DATASET_ID,
        "dataset_revision": dataset_revision,
        "dataset_license": DATASET_LICENSE,
        "qrels_sha256": source_sha256,
        "source_hashes": source_hashes,
        "document_ids": document_ids,
        "document_texts": document_texts,
        "document_hashes": document_ids,
        "document_vectors": _normalize_rows(document_vectors),
        "query_ids": query_ids,
        "query_texts": query_texts,
        "query_vectors": _normalize_rows(query_vectors),
        "supports": supports,
        "zero_overlap_supports": zero_supports,
        "zero_overlap_definition": (
            "a positive supporting passage with no case-folded Unicode word token in common with the query after removing the pinned 318-word scikit-learn 1.9.1 ENGLISH_STOP_WORDS set; the passage title is included"
        ),
        "task_scope": (
            "full MuSiQue-Ans v1.0 dev 2-4 hop retrieval pilot; all 2,417 questions share one deduplicated, query-blind 21,100-paragraph corpus"
        ),
        "embedding_manifest": embedding_manifest,
        "embedding_sha256": _sha256_file(embedding_path),
        "qrel_rows": source_metadata["qrel_rows"],
        "source_metadata": source_metadata,
        "stopword_metadata": {
            "source": "scikit-learn 1.9.1 ENGLISH_STOP_WORDS",
            "count": len(stopwords),
            "sha256": stopword_sha256,
        },
        "official_source": DATASET_SOURCE,
        "license_source": "https://github.com/StonyBrookNLP/musique",
    }


def run(input_path: Path, embedding_path: Path, *, seed: int = 481516) -> dict[str, Any]:
    inputs = _load_inputs(input_path, embedding_path)
    result = run_on_inputs(inputs, seed=seed)
    result["dataset"].update({
        "official_source": inputs["official_source"],
        "license_source": inputs["license_source"],
        "source_metadata": inputs["source_metadata"],
        "zero_overlap_stopword_snapshot": inputs["stopword_metadata"],
    })
    result["protocol"]["zero_overlap_stopword_snapshot"] = inputs["stopword_metadata"]
    result["scope"]["not_claimed"].extend([
        "code or personal-log domain transfer",
        "persistent revision maintenance, restart, or atomic manifest behavior",
    ])
    result["scope"]["official_dataset_context"] = (
        "MuSiQue is constructed by composing single-hop questions; this pilot measures support retrieval, not answer generation or reader competence"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=481516)
    args = parser.parse_args()
    result = run(args.input, args.embeddings, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "pin_id": result["pin_id"],
        "dataset": result["dataset"],
        "arms": result["arms"],
        "paired": result["paired_query_bootstrap_contrasts"],
        "graph_funnel_true": result["graph_funnel_true"],
        "transport_true": result["transport_true"],
    }, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
