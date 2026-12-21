"""Paired public-TRAIN encoder comparison with explicit lifecycle costs.

This is a new CosQA + 2Wiki diagnostic, not a replay of the unpinned historical
identifier-free 0/12 experiment. It compares native-width BGE-small and Qwen3
embeddings on exactly the same ordered inputs, using each model's documented
retrieval profile. The CUDA path requires the repository's guarded admission.

Self-test without models, datasets, optional dependencies, or GPU:

    python -m atlas.benchmarks.compact_encoder_compare --self-test-only

Real runs require explicit local TRAIN data and exact cached model snapshots.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import contextlib
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Iterable, Sequence

import numpy as np

from atlas.embed import BGE_QUERY_PREFIX, LocalTransformerEncoder


SCHEMA = "lsr-compact-encoder-paired-v2"
UPDATE_RANK_CONTROL_STATES = (
    "original_batched",
    "unchanged_singleton",
    "repeated_singleton",
    "edited_singleton",
)
MAX_LENGTH = 256
QWEN_QUERY_PREFIX = "Instruct: Given a query, retrieve relevant passages that answer the query\nQuery: "
UPDATE_MARKER = "\n[LSR compact encoder comparison: deterministic synthetic source revision 1]"
K = 8

MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "bge": {
        "repo": "BAAI/bge-small-en-v1.5",
        "cache_dir": "models--BAAI--bge-small-en-v1.5",
        "revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        "dimension": 384,
        "pooling": "cls",
        "query_prefix": BGE_QUERY_PREFIX,
        "document_prefix": "",
        "matryoshka": False,
    },
    "qwen": {
        "repo": "Qwen/Qwen3-Embedding-0.6B",
        "cache_dir": "models--Qwen--Qwen3-Embedding-0.6B",
        "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        "dimension": 1024,
        "pooling": "last_token",
        "query_prefix": QWEN_QUERY_PREFIX,
        "document_prefix": "",
        "matryoshka": True,
    },
}

# File OIDs from each exact Hugging Face commit tree. For ordinary Git files,
# the expected OID is Git's SHA-1 over ``blob <size>\0<content>``. For LFS
# files, the expected OID is the content SHA-256 from the LFS pointer. This
# lets the runner authenticate cached bytes offline instead of trusting only
# the snapshot directory name.
MODEL_HUB_FILE_MANIFESTS: dict[str, dict[str, tuple[int, str]]] = {
    "bge": {
        ".gitattributes": (1519, "git: a6344aac8c09253b3b630fb776ae94478aa0275b"),
        "1_Pooling/config.json": (190, "git: 1da070f0993788c8851a652170ff013aa54dd519"),
        "config_sentence_transformers.json": (124, "git: dcb0c0d97d09b930d13600b1a773ddb27e441aab"),
        "config.json": (743, "git: 3992bf890728a92476c700e6e657fd696eb94160"),
        "model.safetensors": (133466304, "lfs: 3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad"),
        "modules.json": (349, "git: 952a9b81c0bfd99800fabf352f69c7ccd46c5e43"),
        "onnx/model.onnx": (133093490, "lfs: 828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35"),
        "pytorch_model.bin": (133508397, "lfs: 84868a67d847f7f37d1df745b73a4c20b5bc0a797c87a23b265f8a0131728b88"),
        "README.md": (94783, "git: 8b8567d75ffa619486d9590cb0eb76d66ad46c49"),
        "sentence_bert_config.json": (52, "git: ea85692bff64b0d1917833c31ddbca8ab10f5455"),
        "special_tokens_map.json": (125, "git: a8b3208c2884c4efb86e49300fdd3dc877220cdf"),
        "tokenizer.json": (711396, "git: 688882a79f44442ddc1f60d70334a7ff5df0fb47"),
        "tokenizer_config.json": (366, "git: 37fca74771bc76a8e01178ce3a6055a0995f8093"),
        "vocab.txt": (231508, "git: fb140275c155a9c7c5a3b3e0e77a9e839594a938"),
    },
    "qwen": {
        ".gitattributes": (1570, "git: 52373fe24473b1aa44333d318f578ae6bf04b49b"),
        "1_Pooling/config.json": (313, "git: b6291baabbc39f9792d6759883a47d7d5bd0fbcf"),
        "config_sentence_transformers.json": (215, "git: 76aef3ade63553ebb698fe3c2a3264040ed093f8"),
        "config.json": (727, "git: cef2749ee93607b8f9a58ec72f4f6bfaf874e71d"),
        "generation_config.json": (117, "git: d46f1983345269c582611bbedb3ca0a13f8e5f7b"),
        "merges.txt": (1671853, "git: 31349551d90c7606f325fe0f11bbb8bd5fa0d7c7"),
        "model.safetensors": (1191586416, "lfs: 0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd"),
        "modules.json": (349, "git: 952a9b81c0bfd99800fabf352f69c7ccd46c5e43"),
        "README.md": (17237, "git: 00a82ea60dfb1d8aed899c16e2b4f12673cd2f79"),
        "tokenizer.json": (11423705, "lfs: def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a"),
        "tokenizer_config.json": (9706, "git: 7345216a0785dc7086e8c245b2a9d3896ce2b756"),
        "vocab.json": (2776833, "git: 4783fe10ac3adce15ac8f358ef5462739852c569"),
    },
}
MODEL_REQUIRED_HUB_FILES = {
    "bge": {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.txt"},
    "qwen": {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"},
}


def _model_hub_manifest_digest(model: str) -> str:
    profile = MODEL_PROFILES[model]
    files = MODEL_HUB_FILE_MANIFESTS[model]
    return _digest({"repository": profile["repo"], "revision": profile["revision"], "files": files})


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _normal_query(query: str) -> str:
    return " ".join(query.casefold().split())


def _source_id(value: str | bytes) -> str:
    raw = value if isinstance(value, bytes) else value.encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _query_id(dataset: str, ordinal: int, query: str, gold: Iterable[str]) -> str:
    return _digest([dataset, ordinal, hashlib.sha256(query.encode("utf-8")).hexdigest(), sorted(gold)])


def _cosqa_panel(root: Path) -> dict[str, Any]:
    """Reproduce the pinned code_panel corpus while retaining original query IDs.

    The first 160 distinct positive source relations remain visible as relation
    cases. Their source-query groups additionally receive every positive source
    for that query ID that occurs in the frozen 512-document candidate pool.
    """
    from atlas.benchmarks.embedding_code_transfer import _read
    from atlas.benchmarks.native_musique_navigation import _source

    train = _read(root, "train")
    queries = {r["_id"]: r["text"] for r in _read(root, "queries")}
    corpus = {r["_id"]: r for r in _read(root, "corpus")}
    positives = [r for r in train if r["score"] == 1]
    positives.sort(key=lambda row: hashlib.sha256(row["query-id"].encode()).digest())

    data: dict[str, bytes] = {}
    changed: set[str] = set()
    relation_cases: list[dict[str, Any]] = []
    selected_query_ids: list[str] = []
    selected_query_id_set: set[str] = set()
    for row in positives:
        query_id = str(row["query-id"])
        query = queries[query_id]
        if not query.strip():
            continue
        doc = corpus[row["corpus-id"]]
        if doc["title"]:
            raise ValueError("expected the pinned titleless CoIR code panel")
        key, safe, altered = _source(dict(title="", paragraph_text=doc["text"]), False)
        if key in data:
            continue
        data[key] = safe
        if altered:
            changed.add(key)
        if len(relation_cases) < 160:
            relation_cases.append({"query_id": query_id, "query": query, "gold": {key}})
            if query_id not in selected_query_id_set:
                selected_query_id_set.add(query_id)
                selected_query_ids.append(query_id)
        if len(data) == 512:
            break
    if len(data) != 512 or len(relation_cases) != 160:
        raise ValueError(f"expected 512 code docs and 160 relation cases, got {len(data)} / {len(relation_cases)}")

    all_positive_by_query: dict[str, set[str]] = defaultdict(set)
    for row in positives:
        query_id = str(row["query-id"])
        doc = corpus[row["corpus-id"]]
        key, _, _ = _source(dict(title="", paragraph_text=doc["text"]), False)
        all_positive_by_query[query_id].add(key)

    query_groups = []
    for query_id in selected_query_ids:
        gold_in_pool = all_positive_by_query[query_id] & data.keys()
        if not gold_in_pool:
            raise ValueError("selected CosQA query has no positive source in the frozen candidate pool")
        query_groups.append({
            "group_id": "qid:" + hashlib.sha256(query_id.encode()).hexdigest(),
            "query_id_sha256": hashlib.sha256(query_id.encode()).hexdigest(),
            "query": queries[query_id],
            "gold": set(gold_in_pool),
            "positive_sources_all_train": len(all_positive_by_query[query_id]),
            "positive_sources_in_pool": len(gold_in_pool),
        })

    # Exact normalized question text can also repeat under different query IDs.
    # Preserve both query-ID groups and an exact-text aggregation below.
    cases = []
    for index, row in enumerate(relation_cases):
        cases.append({
            "case_id": _query_id("cosqa_relation", index, row["query"], row["gold"]),
            "query_id_sha256": hashlib.sha256(row["query_id"].encode()).hexdigest(),
            "query": row["query"],
            "gold": set(row["gold"]),
        })
    return _make_panel("cosqa_code", data, cases, changed, query_groups,
                       metadata={
                           "dataset": "CoIR-Retrieval/CosQA",
                           "split": "train",
                           "snapshot": "bc5efb7e9d437246ce393ed19d772e08e4a79535",
                           "input_file_sha256": {
                               "train": "0565c6779ce3fe10c4f66a8fd258b5ca6b4124c511081a611331884624c3f475",
                               "corpus": "ae1ad54bfe4fdb73f203b9b85b400be8dbc5d84db2ca1bfa8fd9866f8d13980b",
                               "queries": "052b54069b0553ea89e61a15bdce26f35265adeec337c0d9b7e30c2d4d1e1d30",
                           },
                            "selection": "positive relations sorted by SHA256(query-id); first 512 distinct pre-redaction source keys; first 160 distinct-source relation rows",
                            "source_key_semantics": "opaque key hashes the original title/body bytes before redaction; source_bytes_sha256 separately hashes the actual sanitized bytes",
                           "label_scope": "full distinct positive-source set for selected query ID, intersected with the frozen 512-document candidate pool",
                       })


def _wiki_panel(wiki_train: Path, musique_train: Path) -> dict[str, Any]:
    from atlas.benchmarks.embedding_2wiki import TRAIN as WIKI_TRAIN, panel
    from atlas.benchmarks.native_musique_navigation import TRAIN as MUSIQUE_TRAIN

    if _sha256_file(wiki_train) != WIKI_TRAIN:
        raise ValueError("2Wiki TRAIN file is not the pinned train shard")
    if _sha256_file(musique_train) != MUSIQUE_TRAIN:
        raise ValueError("MuSiQue exclusion file is not the pinned TRAIN source")
    data, raw_cases, changed = panel(wiki_train, musique_train, replication=False)
    if len(raw_cases) != 80 or len(data) != 800:
        raise ValueError(f"expected 80 eligible unique 2Wiki queries / 800 paragraphs, got {len(raw_cases)} / {len(data)}")
    cases = []
    seen_normalized: set[str] = set()
    for index, (query, gold) in enumerate(raw_cases):
        normalized = _normal_query(query)
        if not normalized or normalized in seen_normalized:
            raise ValueError("2Wiki first panel contains a duplicate/empty normalized question")
        seen_normalized.add(normalized)
        cases.append({"case_id": _query_id("2wiki", index, query, gold), "query": query, "gold": set(gold)})
    groups = []
    for row in cases:
        groups.append({
            "group_id": "text:" + hashlib.sha256(_normal_query(row["query"]).encode()).hexdigest(),
            "query": row["query"],
            "gold": set(row["gold"]),
            "positive_sources_all_train": len(row["gold"]),
            "positive_sources_in_pool": len(row["gold"]),
        })
    return _make_panel("wiki_2hop", data, cases, changed, groups,
                       metadata={
                           "dataset": "framolfese/2WikiMultihopQA",
                           "split": "train",
                           "snapshot": "73ef86d097d97c56bf2fc96db34d5abfc6156cef",
                           "train_file_sha256": WIKI_TRAIN,
                           "overlap_exclusion": {
                               "dataset": "StonyBrookNLP/MuSiQue-Ans",
                               "split": "train source used by tracked selector's development exclusion",
                               "file_sha256": MUSIQUE_TRAIN,
                           },
                           "selection": "first 80 eligible rows among 2048 lowest SHA256 2Wiki IDs; replication=False; title/body/question overlap with pinned MuSiQue development exclusion removed",
                           "label_scope": "unchanged supporting paragraphs from each selected row",
                       })


def _make_panel(name: str, data: dict[str, bytes], cases: list[dict[str, Any]],
                changed: set[str], groups: list[dict[str, Any]], *, metadata: dict[str, Any]) -> dict[str, Any]:
    ordered_ids = sorted(data)
    source_hashes = [[key, hashlib.sha256(data[key]).hexdigest()] for key in ordered_ids]
    normalized_groups: dict[str, list[int]] = defaultdict(list)
    for i, case in enumerate(cases):
        normalized_groups[hashlib.sha256(_normal_query(case["query"]).encode()).hexdigest()].append(i)
        if not case["gold"] or not case["gold"].issubset(data.keys()):
            raise ValueError(f"{name} case has missing/out-of-pool gold source")
    case_manifest = [
        [case["case_id"], hashlib.sha256(case["query"].encode()).hexdigest(), sorted(case["gold"])]
        for case in cases
    ]
    group_manifest = [
        [group["group_id"], hashlib.sha256(group["query"].encode()).hexdigest(), sorted(group["gold"]),
         group["positive_sources_all_train"], group["positive_sources_in_pool"]]
        for group in groups
    ]
    input_digest = _digest({"name": name, "sources": source_hashes, "cases": case_manifest,
                            "groups": group_manifest, "changed": sorted(changed), "metadata": metadata})
    exact_text_group_sizes = sorted((len(ix) for ix in normalized_groups.values()), reverse=True)
    return {
        "name": name,
        "data": data,
        "ordered_ids": ordered_ids,
        "texts": [data[key].decode("utf-8") for key in ordered_ids],
        "cases": cases,
        "groups": groups,
        "changed": set(changed),
        "metadata": metadata,
        "input_digest": input_digest,
        "source_bytes_sha256": _digest(source_hashes),
        "query_gold_sha256": _digest(case_manifest),
        "query_groups_sha256": _digest(group_manifest),
        "query_group_count": len(groups),
        "exact_normalized_query_group_count": len(normalized_groups),
        "repeated_exact_query_groups": sum(size > 1 for size in exact_text_group_sizes),
        "cases_in_repeated_exact_query_groups": sum(size for size in exact_text_group_sizes if size > 1),
        "changed_source_count": len(changed),
    }


def _validate_snapshot_path(path: Path, model: str) -> Path:
    profile = MODEL_PROFILES[model]
    if (not path.is_dir() or path.name != profile["revision"] or path.parent.name != "snapshots"
            or path.parent.parent.name != profile["cache_dir"]):
        raise ValueError(f"{model} snapshot must be the exact {profile['repo']} cache snapshot at pinned revision")
    return path


def _hash_hub_manifest_file(path: Path, expected_bytes: int, expected_oid: str) -> tuple[str, str]:
    sha256 = hashlib.sha256()
    git_blob_sha1 = hashlib.sha1()
    with path.open("rb") as source:
        initial = os.fstat(source.fileno())
        if initial.st_size != expected_bytes:
            raise ValueError(f"pinned model file has unexpected size: {path}")
        git_blob_sha1.update(f"blob {expected_bytes}\0".encode("ascii"))
        observed_bytes = 0
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            observed_bytes += len(block)
            sha256.update(block)
            git_blob_sha1.update(block)
        final = os.fstat(source.fileno())
    if observed_bytes != expected_bytes or final.st_size != initial.st_size:
        raise ValueError(f"pinned model file changed while hashing: {path}")
    digest256 = sha256.hexdigest()
    digest_git = git_blob_sha1.hexdigest()
    expected_kind, separator, expected_hex = expected_oid.partition(": ")
    if not separator:
        raise ValueError("internal error in pinned Hub file manifest")
    actual = digest256 if expected_kind == "lfs" else digest_git if expected_kind == "git" else ""
    if not actual or actual != expected_hex:
        raise ValueError(f"pinned model file content differs from Hub manifest: {path}")
    return digest256, actual


def _snapshot_inventory(path: Path, model: str) -> dict[str, Any]:
    path = _validate_snapshot_path(path, model)
    files = [p for p in path.rglob("*") if p.is_file()]
    if not files:
        raise ValueError(f"empty model snapshot: {path}")
    manifest = MODEL_HUB_FILE_MANIFESTS[model]
    file_rows = []
    for p in sorted(files):
        relative_path = p.relative_to(path).as_posix()
        expected = manifest.get(relative_path)
        if expected is None:
            raise ValueError(f"model snapshot contains a file absent from the pinned Hub commit: {relative_path}")
        expected_bytes, expected_oid = expected
        digest256, verified_oid = _hash_hub_manifest_file(p, expected_bytes, expected_oid)
        file_rows.append({"relative_path": relative_path, "bytes": expected_bytes,
                          "sha256": digest256, "hub_oid": verified_oid,
                          "hub_oid_kind": expected_oid.partition(":")[0]})
    present = {row["relative_path"] for row in file_rows}
    missing = MODEL_REQUIRED_HUB_FILES[model] - present
    if missing:
        raise ValueError(f"model snapshot lacks required files from its pinned Hub commit: {sorted(missing)}")
    inventory_digest = _digest([[row["relative_path"], row["bytes"], row["sha256"]] for row in file_rows])
    manifest_url = (f"https://huggingface.co/api/models/{MODEL_PROFILES[model]['repo']}"
                    f"/tree/{MODEL_PROFILES[model]['revision']}?recursive=true&expand=true")
    return {"repository": MODEL_PROFILES[model]["repo"], "revision": MODEL_PROFILES[model]["revision"],
            "hub_manifest_url": manifest_url, "hub_manifest_sha256": _model_hub_manifest_digest(model),
            "file_count": len(file_rows), "snapshot_logical_file_bytes": sum(row["bytes"] for row in file_rows),
            "inventory_sha256": inventory_digest, "files": file_rows}


def _source_provenance() -> dict[str, Any]:
    repo = Path(__file__).resolve().parents[2]
    rels = ("atlas/benchmarks/compact_encoder_compare.py", "atlas/benchmarks/embedding_code_transfer.py",
            "atlas/benchmarks/embedding_2wiki.py", "atlas/benchmarks/native_musique_navigation.py",
            "atlas/benchmarks/_output_guard.py", "atlas/embed.py", "atlas/gpu_guard.py", "atlas/__main__.py",
            "atlas/chunk.py")
    files = {rel: _sha256_file(repo / rel) for rel in rels}
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True,
                          text=True).stdout.strip()
    return {"repository_head": head, "runner_sha256": files["atlas/benchmarks/compact_encoder_compare.py"],
            "source_files_sha256": files, "source_bundle_sha256": _digest(files)}


def _new_output_dir(path: Path) -> None:
    from atlas.benchmarks._output_guard import fresh_untracked_output_path

    try:
        safe_path = fresh_untracked_output_path(path)
        safe_path.mkdir(parents=True, exist_ok=False)
    except (FileExistsError, ValueError) as exc:
        raise ValueError(f"refusing unsafe or existing benchmark output path {path}: {exc}") from exc


def _json_write_new(path: Path, value: Any) -> int:
    raw = (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    with path.open("xb") as target:
        target.write(raw)
        target.flush()
        os.fsync(target.fileno())
    return len(raw)


def _file_identity(file_obj: Any) -> tuple[int, int, int]:
    stat = os.fstat(file_obj.fileno())
    if not stat.st_ino:
        raise ValueError("filesystem does not expose a stable file identity for vector-row updates")
    return int(stat.st_dev), int(stat.st_ino), int(stat.st_size)


def _npy_memmap_from_open_handle(file_obj: Any) -> np.memmap:
    version = np.lib.format.read_magic(file_obj)
    if version == (1, 0):
        shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(file_obj)
    elif version == (2, 0):
        shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(file_obj)
    elif version == (3, 0):
        shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(file_obj)
    else:
        raise ValueError(f"unsupported NPY version for vector-row update: {version}")
    return np.memmap(file_obj, dtype=dtype, mode="r+", offset=file_obj.tell(), shape=shape,
                     order="F" if fortran_order else "C")


def _process_memory() -> dict[str, Any]:
    """Return process RSS in explicit units; unknown platform units stay null."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error())
        return {"current_rss_bytes": int(counters.WorkingSetSize),
                "peak_rss_bytes": int(counters.PeakWorkingSetSize), "unit": "bytes",
                "source": "Windows PROCESS_MEMORY_COUNTERS working set; isolated per-model child process"}
    try:
        import resource
        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        scale = 1 if sys.platform == "darwin" else 1024 if sys.platform.startswith("linux") else None
        if scale is None:
            return {"current_rss_bytes": None, "peak_rss_bytes": None, "unit": None,
                    "source": "ru_maxrss unit unknown on this platform"}
        current = None
        if sys.platform.startswith("linux"):
            fields = Path("/proc/self/statm").read_text(encoding="ascii").split()
            current = int(fields[1]) * os.sysconf("SC_PAGE_SIZE")
        return {"current_rss_bytes": current, "peak_rss_bytes": peak * scale, "unit": "bytes",
                "source": "resource.ru_maxrss with platform-specific conversion"}
    except (ImportError, OSError, ValueError, IndexError):
        return {"current_rss_bytes": None, "peak_rss_bytes": None, "unit": None,
                "source": "RSS unavailable on this platform"}


def _device_guard(device: str):
    """CUDA uses mandatory cross-process admission and thermal/RAM monitoring."""
    if not device.startswith("cuda"):
        return contextlib.nullcontext(None)

    @contextlib.contextmanager
    def guarded():
        from atlas.gpu_guard import GpuThermalGuard, cuda_admission
        with cuda_admission(device) as gpu_index:  # bridge lease is required by the default guard
            with GpuThermalGuard(
                gpu_index=gpu_index, max_temp_c=76.0, soft_temp_c=72.0, resume_temp_c=65.0,
                max_burst_seconds=90.0, require_ac=True,
                max_ram_gib=56.0, pace_ram_gib=52.0, resume_ram_gib=50.0,
            ) as guard:
                yield guard
    return guarded()


def _model_encoder(model: str, snapshot: Path, device: str, batch_size: int, guard: Any) -> LocalTransformerEncoder:
    profile = MODEL_PROFILES[model]
    checkpoint = None if guard is None else lambda label: guard.checkpoint(label)
    return LocalTransformerEncoder(
        snapshot,
        dim=profile["dimension"],
        device=device,
        batch_size=batch_size,
        max_length=MAX_LENGTH,
        doc_prefix=profile["document_prefix"],
        query_prefix=profile["query_prefix"],
        trust_remote_code=False,
        matryoshka=profile["matryoshka"],
        pooling=profile["pooling"],
        profile=f"compact-encoder-compare:{model}@{profile['revision']}",
        checkpoint_fn=checkpoint,
    )


def _token_counts(encoder: LocalTransformerEncoder, texts: Sequence[str], *, query_side: bool) -> dict[str, Any]:
    tok = encoder._tok
    prefix = encoder._query_prefix if query_side else encoder._doc_prefix
    lengths = [len(tok.encode(prefix + text, add_special_tokens=True)) for text in texts]
    return {"items": len(lengths), "max_length_tokens": MAX_LENGTH,
            "truncated_items": sum(n > MAX_LENGTH for n in lengths),
            "max_untruncated_tokens": max(lengths, default=0),
            "p50_untruncated_tokens": float(np.percentile(lengths, 50)) if lengths else 0.0,
            "p95_untruncated_tokens": float(np.percentile(lengths, 95)) if lengths else 0.0}


def _sync(encoder: LocalTransformerEncoder) -> None:
    if str(encoder._device).startswith("cuda"):
        encoder._torch.cuda.synchronize(encoder._device)


def _encode_documents(encoder: LocalTransformerEncoder, texts: Sequence[str], batch_size: int,
                      guard: Any) -> tuple[np.ndarray, float, float, float]:
    encode_seconds = 0.0
    pacing_seconds = 0.0
    chunks = []
    for i in range(0, len(texts), batch_size):
        started = time.perf_counter()
        chunk = encoder.encode_units(texts[i:i + batch_size], max_subspans=1)[0]
        encode_seconds += time.perf_counter() - started
        chunks.append(chunk)
        if guard is not None:
            started = time.perf_counter()
            guard.pace()
            pacing_seconds += time.perf_counter() - started
    concatenate_started = time.perf_counter()
    result = np.concatenate(chunks, axis=0) if chunks else np.empty((0, encoder.dim), dtype=np.float32)
    concatenate_seconds = time.perf_counter() - concatenate_started
    return result, encode_seconds, pacing_seconds, concatenate_seconds


def _validate_update_vectors(batch_vector: np.ndarray, unchanged_singleton: np.ndarray,
                             repeated_singleton: np.ndarray, updated_singleton: np.ndarray
                             ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vectors = [np.asarray(value, dtype=np.float32) for value in
               (batch_vector, unchanged_singleton, repeated_singleton, updated_singleton)]
    if any(value.ndim != 1 or value.shape != vectors[0].shape for value in vectors):
        raise ValueError("update diagnostic vectors must be one-dimensional with matching shapes")
    if any(not np.isfinite(value).all() for value in vectors):
        raise ValueError("update diagnostic vectors must be finite")
    return vectors[0], vectors[1], vectors[2], vectors[3]


def _update_vector_diagnostics_from_validated(
        vectors: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], *,
        updated_input_truncated: bool) -> dict[str, Any]:
    batch, baseline, repeated, updated = vectors
    batch64, baseline64, repeated64, updated64 = (value.astype(np.float64, copy=False) for value in vectors)
    batch_to_singleton_l2 = float(np.linalg.norm(baseline64 - batch64))
    repeat_singleton_l2 = float(np.linalg.norm(repeated64 - baseline64))
    edit_l2 = float(np.linalg.norm(updated64 - baseline64))
    edit_changed = not np.array_equal(updated, baseline)
    persisted_row_l2 = float(np.linalg.norm(updated64 - batch64))
    persisted_row_changed = not np.array_equal(updated, batch)
    edit_exceeds_repeat = edit_l2 > repeat_singleton_l2
    interpretable = bool(not updated_input_truncated and persisted_row_changed and edit_changed and edit_exceeds_repeat)
    return {
        "batch_to_singleton_l2_delta": batch_to_singleton_l2,
        "repeat_singleton_l2_delta": repeat_singleton_l2,
        "edited_vs_unchanged_singleton_l2_delta": edit_l2,
        "edit_embedding_changed_vs_unchanged_singleton": edit_changed,
        "edit_delta_exceeds_observed_repeat_drift": edit_exceeds_repeat,
        "persisted_row_l2_delta_from_batched_vector": persisted_row_l2,
        "persisted_row_changed_vs_batched_vector": persisted_row_changed,
        "post_update_quality_interpretable": interpretable,
    }


def _update_vector_diagnostics(batch_vector: np.ndarray, unchanged_singleton: np.ndarray,
                               repeated_singleton: np.ndarray, updated_singleton: np.ndarray,
                               *, updated_input_truncated: bool) -> dict[str, Any]:
    return _update_vector_diagnostics_from_validated(
        _validate_update_vectors(batch_vector, unchanged_singleton, repeated_singleton, updated_singleton),
        updated_input_truncated=updated_input_truncated,
    )


def _rank(doc_ids: Sequence[str], doc_vectors: np.ndarray, query_vector: np.ndarray, k: int = K) -> tuple[list[str], np.ndarray]:
    if doc_vectors.ndim != 2 or query_vector.ndim != 1 or doc_vectors.shape[1] != query_vector.shape[0]:
        raise ValueError("query/document vector shape mismatch")
    scores = np.asarray(doc_vectors @ query_vector, dtype=np.float32)
    if not np.isfinite(scores).all():
        raise ValueError("non-finite cosine scores")
    order = np.lexsort((np.asarray(doc_ids, dtype=str), -scores))[:min(k, len(doc_ids))]
    return [str(doc_ids[int(i)]) for i in order], scores


def _rank_with_replacement(
        doc_ids: Sequence[str], doc_vectors: np.ndarray, query_vector: np.ndarray,
        target_id: str, replacement_vector: np.ndarray, k: int = K) -> tuple[list[str], np.ndarray]:
    """Rank a scratch copy after replacing one document row in memory."""
    if (doc_vectors.ndim != 2 or query_vector.ndim != 1 or
            doc_vectors.shape[1] != query_vector.shape[0] or len(doc_ids) != doc_vectors.shape[0]):
        raise ValueError("query/document vector shape mismatch")
    replacement = np.asarray(replacement_vector, dtype=np.float32)
    if replacement.ndim != 1 or replacement.shape[0] != doc_vectors.shape[1]:
        raise ValueError("replacement document vector shape mismatch")
    target_index = next((i for i, doc_id in enumerate(doc_ids) if doc_id == target_id), None)
    if target_index is None:
        raise ValueError("replacement target is absent from the document IDs")
    scratch = np.array(doc_vectors, dtype=np.float32, copy=True)
    scratch[target_index] = replacement
    return _rank(doc_ids, scratch, query_vector, k)


def _target_rank_from_scores(doc_ids: Sequence[str], scores: np.ndarray, target_id: str) -> int:
    """Return one-based rank under descending float32 score and ascending ID ties."""
    if scores.ndim != 1 or len(doc_ids) != scores.shape[0]:
        raise ValueError("rank score/document ID shape mismatch")
    target_index = next((i for i, doc_id in enumerate(doc_ids) if doc_id == target_id), None)
    if target_index is None:
        raise ValueError("rank target is absent from the document IDs")
    target_score = scores[target_index]
    if not np.isfinite(scores).all():
        raise ValueError("non-finite cosine scores")
    ids = np.asarray(doc_ids, dtype=str)
    ahead = np.count_nonzero(scores > target_score)
    tied_ahead = np.count_nonzero((scores == target_score) & (ids < str(target_id)))
    return 1 + int(ahead) + int(tied_ahead)


def _metric_row(case: dict[str, Any], top_ids: Sequence[str], changed: set[str]) -> dict[str, Any]:
    gold = set(case["gold"])
    hits = set(top_ids) & gold - changed
    group_id = case.get("group_id") or case.get("query_id_sha256")
    if case.get("group_id"):
        group_id = str(case["group_id"])
    elif case.get("query_id_sha256"):
        group_id = "qid:" + str(case["query_id_sha256"])
    else:
        group_id = "text:" + hashlib.sha256(_normal_query(case["query"]).encode()).hexdigest()
    return {"case_id": case["case_id"],
            "query_group_id": group_id,
            "query_sha256": hashlib.sha256(case["query"].encode()).hexdigest(),
            "gold_source_count": len(gold), "changed_gold_source_count": len(gold & changed),
            "labeled_source_recall_at8": bool(hits),
            "support_recall_at8": len(hits) / len(gold),
            "full_support_at8": len(hits) == len(gold)}


def _summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0, "labeled_source_recall_at8": None, "mean_support_recall_at8": None,
                "full_support_at8": None}
    return {"count": len(rows),
            "labeled_source_recall_at8": float(np.mean([r["labeled_source_recall_at8"] for r in rows])),
            "mean_support_recall_at8": float(np.mean([r["support_recall_at8"] for r in rows])),
            "full_support_at8": float(np.mean([r["full_support_at8"] for r in rows]))}


def _group_rows(panel: dict[str, Any], case_top: dict[str, list[str]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    text_by_group: dict[str, str] = {}
    if panel["name"] == "cosqa_code":
        for group in panel["groups"]:
            qid = group["query_id_sha256"]
            related = [case for case in panel["cases"] if case["query_id_sha256"] == qid]
            if not related:
                raise ValueError("CosQA query group has no relation case")
            row = _metric_row({"case_id": group["group_id"], "group_id": group["group_id"],
                               "query": group["query"], "gold": group["gold"]},
                              case_top[related[0]["case_id"]], panel["changed"])
            row["group_id"] = group["group_id"]
            row["positive_sources_all_train"] = group["positive_sources_all_train"]
            row["positive_sources_in_pool"] = group["positive_sources_in_pool"]
            row["candidate_pool_positive_coverage"] = (group["positive_sources_in_pool"] /
                                                       group["positive_sources_all_train"])
            rows.append(row)
            text_by_group[group["group_id"]] = group["query"]
    else:
        for case in panel["cases"]:
            row = _metric_row(case, case_top[case["case_id"]], panel["changed"])
            row["group_id"] = "text:" + hashlib.sha256(_normal_query(case["query"]).encode()).hexdigest()
            rows.append(row)
            text_by_group[row["group_id"]] = case["query"]
    by_text: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        text_id = "text:" + hashlib.sha256(_normal_query(text_by_group[row["group_id"]]).encode()).hexdigest()
        by_text[text_id].append(row)
    text_rows = []
    for group_id, values in sorted(by_text.items()):
        text_rows.append({
            "group_id": group_id,
            "member_query_id_groups": len(values),
            "aggregation": "macro-average over member query-ID groups",
            "labeled_source_recall_at8": float(np.mean([r["labeled_source_recall_at8"] for r in values])),
            "support_recall_at8": float(np.mean([r["support_recall_at8"] for r in values])),
            "full_support_at8": float(np.mean([r["full_support_at8"] for r in values])),
        })
    return rows, text_rows


def _latency_summary(values: Sequence[float]) -> dict[str, float | int]:
    a = np.asarray(values, dtype=np.float64)
    return {"count": int(a.size), "mean_ms": float(a.mean() * 1000) if a.size else 0.0,
            "p50_ms": float(np.percentile(a, 50) * 1000) if a.size else 0.0,
            "p95_ms": float(np.percentile(a, 95) * 1000) if a.size else 0.0,
            "max_ms": float(a.max() * 1000) if a.size else 0.0}


def _load_panels(cosqa_root: Path, wiki_train: Path, musique_train: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    started = time.perf_counter()
    cosqa = _cosqa_panel(cosqa_root)
    wiki = _wiki_panel(wiki_train, musique_train)
    stats = {"panel_prepare_seconds": time.perf_counter() - started,
             "panel_count": 2,
             "total_documents": sum(len(p["ordered_ids"]) for p in (cosqa, wiki)),
             "total_cases": sum(len(p["cases"]) for p in (cosqa, wiki))}
    return [cosqa, wiki], stats


def _run_model(model: str, snapshot: Path, panels: list[dict[str, Any]], panel_stats: dict[str, Any],
               output_dir: Path, *, device: str, batch_size: int,
               expected_source_bundle_sha256: str, source_preflight_seconds: float) -> dict[str, Any]:
    run_started = time.perf_counter()
    profile = MODEL_PROFILES[model]
    with _device_guard(device) as guard:
        admission_pacing_seconds = 0.0
        if guard is not None:
            guard.checkpoint("before_snapshot_fingerprint", force_poll=True)
            pace_started = time.perf_counter()
            guard.pace()
            admission_pacing_seconds += time.perf_counter() - pace_started
        # Content hashes bind the exact cache files used by this receipt; keep this inside guarded CUDA admission.
        fingerprint_started = time.perf_counter()
        inventory = _snapshot_inventory(snapshot, model)
        artifact_fingerprint_seconds = time.perf_counter() - fingerprint_started
        encoder = _model_encoder(model, snapshot, device, batch_size, guard)
        try:
            torch_module = None
            if str(device).startswith("cuda"):
                import torch as torch_module
                if not torch_module.cuda.is_available():
                    raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA device")
                if not torch_module.cuda.is_bf16_supported():
                    raise RuntimeError("CUDA device does not support BF16; refusing a mismatched profile")
                guard.checkpoint("before_model_load", force_poll=True)
                pace_started = time.perf_counter()
                guard.pace()
                admission_pacing_seconds += time.perf_counter() - pace_started
                # Reset before lazy loading so the peak includes resident model weights and workspaces.
                torch_module.cuda.reset_peak_memory_stats(device)
            load_started = time.perf_counter()
            encoder._ensure_loaded()
            if not str(device).startswith("cuda"):
                # Transformers may load the checkpoint's native dtype on CPU when dtype="auto" is
                # implicit. This diagnostic's CPU arm is defined as FP32, so normalize it before
                # the load/setup timer stops and before any measured encoding begins.
                encoder._model.to(dtype=encoder._torch.float32)
            _sync(encoder)
            model_load_seconds = time.perf_counter() - load_started
            post_load_verification_started = time.perf_counter()
            post_load_inventory = _snapshot_inventory(snapshot, model)
            if post_load_inventory["inventory_sha256"] != inventory["inventory_sha256"]:
                raise ValueError("pinned model snapshot contents changed during model loading")
            post_load_artifact_verification_seconds = time.perf_counter() - post_load_verification_started
            if guard is not None:
                guard.checkpoint("after_model_load", force_poll=True)
                pace_started = time.perf_counter()
                guard.pace()
                admission_pacing_seconds += time.perf_counter() - pace_started
            torch = encoder._torch
            actual_precision = str(next(encoder._model.parameters()).dtype)
            floating_parameter_dtypes = {str(parameter.dtype) for parameter in encoder._model.parameters()
                                         if parameter.is_floating_point()}
            actual_hidden_size = int(getattr(encoder._model.config, "hidden_size", -1))
            if actual_hidden_size != profile["dimension"] or encoder._proj is not None:
                raise ValueError(f"{model} native hidden size/projection mismatch: hidden={actual_hidden_size}, "
                                 f"target={profile['dimension']}, projection={encoder._proj is not None}")
            if str(device).startswith("cuda") and actual_precision != "torch.bfloat16":
                raise RuntimeError(f"CUDA encoder loaded as {actual_precision}, expected BF16")
            if str(device).startswith("cuda") and floating_parameter_dtypes != {"torch.bfloat16"}:
                raise RuntimeError(f"CUDA encoder has mixed floating parameter dtypes: {sorted(floating_parameter_dtypes)}")
            if not str(device).startswith("cuda") and floating_parameter_dtypes != {"torch.float32"}:
                raise RuntimeError(f"CPU encoder has mixed or reduced floating parameter dtypes: "
                                   f"{sorted(floating_parameter_dtypes)}")

            results: dict[str, Any] = {}
            total_vector_file_bytes = 0
            total_vector_write_seconds = 0.0
            query_latencies: list[float] = []
            total_query_encoding_seconds = 0.0
            total_search_seconds = 0.0
            total_query_pacing_seconds = 0.0
            total_mac = 0
            total_retrievals = 0
            total_doc_encoding_seconds = 0.0
            total_doc_pacing_seconds = 0.0
            total_doc_concatenate_seconds = 0.0
            document_tokenization_scan_seconds = 0.0
            query_tokenization_scan_seconds = 0.0
            model_outputs: dict[str, dict[str, Any]] = {}
            vectors_by_panel: dict[str, np.ndarray] = {}
            vector_paths: dict[str, Path] = {}
            vector_file_identities: dict[str, tuple[int, int, int]] = {}

            for panel in panels:
                docs = panel["texts"]
                doc_token_started = time.perf_counter()
                doc_token_stats = _token_counts(encoder, docs, query_side=False)
                document_token_scan_seconds = time.perf_counter() - doc_token_started
                query_token_started = time.perf_counter()
                query_token_stats = _token_counts(encoder, [case["query"] for case in panel["cases"]], query_side=True)
                query_token_scan_seconds = time.perf_counter() - query_token_started
                document_tokenization_scan_seconds += document_token_scan_seconds
                query_tokenization_scan_seconds += query_token_scan_seconds
                vectors, encode_seconds, doc_pacing_seconds, concatenate_seconds = _encode_documents(
                    encoder, docs, batch_size, guard)
                total_doc_encoding_seconds += encode_seconds
                total_doc_pacing_seconds += doc_pacing_seconds
                total_doc_concatenate_seconds += concatenate_seconds
                if vectors.shape != (len(panel["ordered_ids"]), profile["dimension"]):
                    raise ValueError(f"{model} unexpected document vector shape {vectors.shape}")
                if not np.isfinite(vectors).all():
                    raise ValueError("document embeddings contain non-finite values")
                vector_path = output_dir / f"{panel['name']}_documents.npy"
                write_started = time.perf_counter()
                with vector_path.open("xb") as target:
                    np.save(target, vectors, allow_pickle=False)
                    target.flush()
                    os.fsync(target.fileno())
                    vector_file_identity = _file_identity(target)
                vector_write_seconds = time.perf_counter() - write_started
                vector_paths[panel["name"]] = vector_path
                vector_file_identities[panel["name"]] = vector_file_identity
                vectors_by_panel[panel["name"]] = vectors
                vector_file_bytes = vector_path.stat().st_size
                total_vector_file_bytes += vector_file_bytes
                total_vector_write_seconds += vector_write_seconds

                # One untimed warm-up is explicit and never cached for a measured request.
                warmup_started = time.perf_counter()
                _ = encoder.encode_queries([panel["cases"][0]["query"]])
                if guard is not None:
                    guard.pace()
                warmup_seconds = time.perf_counter() - warmup_started
                rows = []
                case_top: dict[str, list[str]] = {}
                case_metrics = []
                case_query_encode_seconds = []
                case_search_seconds = []
                panel_pacing_seconds = 0.0
                for case in panel["cases"]:
                    query_started = time.perf_counter()
                    qv = encoder.encode_queries([case["query"]])[0]
                    _sync(encoder)
                    query_encode_seconds = time.perf_counter() - query_started
                    search_started = time.perf_counter()
                    top_ids, _scores = _rank(panel["ordered_ids"], vectors, qv, K)
                    search_seconds = time.perf_counter() - search_started
                    total_query_encoding_seconds += query_encode_seconds
                    total_search_seconds += search_seconds
                    total_retrievals += 1
                    total_mac += len(panel["ordered_ids"]) * profile["dimension"]
                    query_latencies.append(query_encode_seconds + search_seconds)
                    case_query_encode_seconds.append(query_encode_seconds * 1000)
                    case_search_seconds.append(search_seconds * 1000)
                    case_top[case["case_id"]] = top_ids
                    case_metrics.append(_metric_row(case, top_ids, panel["changed"]))
                    if guard is not None:
                        pace_started = time.perf_counter()
                        guard.pace()
                        paced = time.perf_counter() - pace_started
                        panel_pacing_seconds += paced
                        total_query_pacing_seconds += paced

                query_group_metrics, exact_text_group_metrics = _group_rows(panel, case_top)
                for row in case_metrics:
                    row["query_encode_ms"] = case_query_encode_seconds[len(rows)]
                    row["dense_search_and_sort_ms"] = case_search_seconds[len(rows)]
                    rows.append(row)
                group_coverage = None
                if panel["name"] == "cosqa_code" and query_group_metrics:
                    group_coverage = {
                        "selected_query_id_groups": len(query_group_metrics),
                        "positive_sources_all_train": sum(g["positive_sources_all_train"] for g in query_group_metrics),
                        "positive_sources_in_candidate_pool": sum(g["positive_sources_in_pool"] for g in query_group_metrics),
                        "candidate_pool_positive_coverage": (
                            sum(g["positive_sources_in_pool"] for g in query_group_metrics) /
                            sum(g["positive_sources_all_train"] for g in query_group_metrics)
                        ),
                    }
                model_outputs[panel["name"]] = {
                    "input_digest": panel["input_digest"],
                    "source_bytes_sha256": panel["source_bytes_sha256"],
                    "query_gold_sha256": panel["query_gold_sha256"],
                    "query_groups_sha256": panel["query_groups_sha256"],
                    "metadata": panel["metadata"],
                    "documents": len(panel["ordered_ids"]),
                    "relation_case_count": len(case_metrics),
                    "query_group_count": len(query_group_metrics),
                    "exact_normalized_query_group_count": panel["exact_normalized_query_group_count"],
                    "exact_normalized_text_group_count": len(exact_text_group_metrics),
                    "repeated_exact_query_groups": panel["repeated_exact_query_groups"],
                    "cases_in_repeated_exact_query_groups": panel["cases_in_repeated_exact_query_groups"],
                    "changed_source_count": panel["changed_source_count"],
                    "cosqa_candidate_pool_positive_coverage": group_coverage,
                    "tokenization": {"documents": doc_token_stats, "queries": query_token_stats,
                                     "document_tokenization_scan_seconds_excluded_from_inference": document_token_scan_seconds,
                                     "query_tokenization_scan_seconds_excluded_from_inference": query_token_scan_seconds,
                                     "warmup_queries": 1, "warmup_seconds": warmup_seconds,
                                     "query_vector_cache": False},
                    "build": {"document_encode_seconds": encode_seconds,
                              "document_vector_concatenate_seconds": concatenate_seconds,
                              "guard_pacing_seconds": doc_pacing_seconds,
                              "vector_file_write_flush_seconds": vector_write_seconds,
                              "vector_file_bytes": vector_file_bytes,
                              "vector_payload_bytes": int(vectors.nbytes),
                              "document_tokenization_scan_seconds": document_token_scan_seconds,
                              "post_load_document_pipeline_component_sum_seconds": (document_token_scan_seconds +
                                  encode_seconds + concatenate_seconds + doc_pacing_seconds + vector_write_seconds)},
                    "query": {"request_count": len(case_metrics),
                              "latency_ms_including_query_encode_dense_rank_sort": _latency_summary(query_latencies[-len(case_metrics):]),
                              "query_encode_seconds": float(sum(case_query_encode_seconds) / 1000),
                              "dense_search_and_sort_seconds": float(sum(case_search_seconds) / 1000),
                              "guard_pacing_seconds_excluded_from_query_latency": panel_pacing_seconds,
                              "search_macs": len(case_metrics) * len(panel["ordered_ids"]) * profile["dimension"],
                              "ranking": "float32 cosine dot; full deterministic lexsort by score descending then SHA document ID"},
                    "relation_case_metrics": case_metrics,
                    "relation_case_summary": _summary(case_metrics),
                    "query_id_group_metrics": query_group_metrics,
                    "query_id_group_summary": _summary(query_group_metrics),
                    "exact_normalized_text_group_metrics": exact_text_group_metrics,
                    "exact_normalized_text_group_summary": _summary(exact_text_group_metrics),
                }

            # Fixed synthetic edit in both panels; then score the same first 8 query cases post-update.
            update_records = {}
            post_update_query_latencies: list[float] = []
            post_update_search_macs = 0
            post_update_control_rank_seconds = 0.0
            post_update_control_rank_macs = 0
            post_update_control_matrix_copy_bytes = 0
            post_update_control_rank_comparisons = 0
            post_update_pacing_seconds = 0.0
            for panel in panels:
                update_index = 0
                update_id = panel["ordered_ids"][update_index]
                updated_text = panel["texts"][update_index] + UPDATE_MARKER
                batch_vector = vectors_by_panel[panel["name"]][update_index].copy()
                control_started = time.perf_counter()
                unchanged_vectors, unchanged_encode_seconds, unchanged_pacing_seconds, unchanged_concat_seconds = (
                    _encode_documents(encoder, [panel["texts"][update_index]], 1, guard))
                repeated_vectors, repeat_encode_seconds, repeat_pacing_seconds, repeat_concat_seconds = (
                    _encode_documents(encoder, [panel["texts"][update_index]], 1, guard))
                control_total_seconds = time.perf_counter() - control_started
                unchanged_singleton = unchanged_vectors[0].copy()
                repeated_singleton = repeated_vectors[0].copy()
                update_started = time.perf_counter()
                original_token_stats = _token_counts(encoder, [panel["texts"][update_index]], query_side=False)
                updated_token_stats = _token_counts(encoder, [updated_text], query_side=False)
                update_vectors, update_encode_seconds, update_pacing_seconds, update_concatenate_seconds = _encode_documents(
                    encoder, [updated_text], 1, guard)
                validated_update_vectors = _validate_update_vectors(
                    batch_vector, unchanged_singleton, repeated_singleton, update_vectors[0],
                )
                update_write_started = time.perf_counter()
                with vector_paths[panel["name"]].open("r+b") as target:
                    if _file_identity(target) != vector_file_identities[panel["name"]]:
                        raise ValueError("benchmark vector output was replaced before the measured row update")
                    mapped = _npy_memmap_from_open_handle(target)
                    mapped[update_index] = validated_update_vectors[3]
                    mapped.flush()
                    mapped._mmap.close()
                    del mapped
                    target.flush()
                    os.fsync(target.fileno())
                update_write_seconds = time.perf_counter() - update_write_started
                vectors_by_panel[panel["name"]][update_index] = validated_update_vectors[3]
                update_total_seconds = time.perf_counter() - update_started
                vector_diagnostics_started = time.perf_counter()
                vector_diagnostics = _update_vector_diagnostics_from_validated(
                    validated_update_vectors,
                    updated_input_truncated=updated_token_stats["truncated_items"] > 0,
                )
                vector_diagnostic_seconds = time.perf_counter() - vector_diagnostics_started
                update_records[panel["name"]] = {
                    "source_key": update_id,
                    "changed_document_count": 1,
                    "event": "append fixed synthetic revision marker; re-encode and replace one dense-vector row",
                    "updated_source_bytes_sha256": _source_id(panel["data"][update_id] + UPDATE_MARKER.encode("utf-8")),
                    "encode_seconds": update_encode_seconds,
                    "concatenate_seconds": update_concatenate_seconds,
                    "guard_pacing_seconds": update_pacing_seconds,
                    "row_write_and_fsync_seconds": update_write_seconds,
                    "vector_file_identity_checked": True,
                    "total_seconds": update_total_seconds,
                    "logical_vector_bytes_written": int(validated_update_vectors[3].nbytes),
                    "original_input_tokens": original_token_stats["max_untruncated_tokens"],
                    "updated_input_tokens": updated_token_stats["max_untruncated_tokens"],
                    "original_input_truncated": original_token_stats["truncated_items"] > 0,
                    "updated_input_truncated": updated_token_stats["truncated_items"] > 0,
                    "unchanged_singleton_control_count": 2,
                    "unchanged_singleton_control_encode_seconds": (unchanged_encode_seconds +
                                                                     repeat_encode_seconds),
                    "unchanged_singleton_control_guard_pacing_seconds": (unchanged_pacing_seconds +
                                                                           repeat_pacing_seconds),
                    "unchanged_singleton_control_concatenate_seconds": (unchanged_concat_seconds +
                                                                          repeat_concat_seconds),
                    "unchanged_singleton_control_total_seconds_excluded_from_edit_timer": control_total_seconds,
                    "update_vector_diagnostic_seconds_excluded_from_edit_timer": vector_diagnostic_seconds,
                    **vector_diagnostics,
                    "post_update_quality_scope": (
                        "eight fixed cases only; the eligibility flag checks an untruncated update whose stored "
                        "row differs from the original batched vector and whose singleton edit exceeds observed "
                        "unchanged-singleton repeat drift. That vector gate is not by itself evidence that a "
                        "retrieval change was caused by the edit. The same queries and corpus are also scored "
                        "with the original batched, unchanged singleton, repeated singleton, and edited singleton "
                        "target rows."
                    ),
                    "post_update_quality_cases": 0,
                    "post_update_source_in_top8_count": 0,
                    "post_update_control_case_count": 0,
                    "post_update_control_rank_state_order": list(UPDATE_RANK_CONTROL_STATES),
                    "post_update_control_rank_seconds": 0.0,
                    "post_update_control_search_macs": 0,
                    "edit_plus_singleton_controls_and_vector_diagnostics_seconds": (control_total_seconds +
                                                                                     update_total_seconds +
                                                                                     vector_diagnostic_seconds),
                }
                selected = panel["cases"][:8]
                updated_rows = []
                control_rows = []
                panel_control_rank_seconds = 0.0
                panel_control_rank_macs = 0
                panel_control_matrix_copy_bytes = 0
                panel_control_rank_comparisons = 0
                panel_case_top = {}
                for case in selected:
                    q_start = time.perf_counter()
                    qv = encoder.encode_queries([case["query"]])[0]
                    _sync(encoder)
                    q_seconds = time.perf_counter() - q_start
                    search_start = time.perf_counter()
                    top_ids, edited_scores = _rank(
                        panel["ordered_ids"], vectors_by_panel[panel["name"]], qv, K,
                    )
                    search_seconds = time.perf_counter() - search_start
                    post_update_query_latencies.append(q_seconds + search_seconds)
                    post_update_search_macs += len(panel["ordered_ids"]) * profile["dimension"]
                    panel_case_top[case["case_id"]] = top_ids
                    if update_id in top_ids:
                        update_records[panel["name"]]["post_update_source_in_top8_count"] += 1
                    row = _metric_row(case, top_ids, panel["changed"])
                    row["query_encode_ms"] = q_seconds * 1000
                    row["dense_search_and_sort_ms"] = search_seconds * 1000
                    updated_rows.append(row)
                    state_metrics = {
                        "edited_singleton": {
                            key: row[key] for key in (
                                "labeled_source_recall_at8", "support_recall_at8", "full_support_at8"
                            )
                        },
                    }
                    rank_started = time.perf_counter()
                    edited_rank = _target_rank_from_scores(panel["ordered_ids"], edited_scores, update_id)
                    panel_control_rank_seconds += time.perf_counter() - rank_started
                    panel_control_rank_comparisons += 3 * len(panel["ordered_ids"])
                    target_ranks = {"edited_singleton": edited_rank}
                    target_in_top8 = {"edited_singleton": target_ranks["edited_singleton"] <= K}
                    for state, replacement in zip(
                            UPDATE_RANK_CONTROL_STATES[:3], validated_update_vectors[:3]):
                        control_rank_started = time.perf_counter()
                        control_top_ids, control_scores = _rank_with_replacement(
                            panel["ordered_ids"], vectors_by_panel[panel["name"]], qv,
                            update_id, replacement, K,
                        )
                        panel_control_rank_macs += len(panel["ordered_ids"]) * profile["dimension"]
                        panel_control_matrix_copy_bytes += len(panel["ordered_ids"]) * profile["dimension"] * 8
                        target_ranks[state] = _target_rank_from_scores(
                            panel["ordered_ids"], control_scores, update_id,
                        )
                        panel_control_rank_seconds += time.perf_counter() - control_rank_started
                        panel_control_rank_comparisons += 3 * len(panel["ordered_ids"])
                        control_metric = _metric_row(case, control_top_ids, panel["changed"])
                        state_metrics[state] = {
                            key: control_metric[key] for key in (
                                "labeled_source_recall_at8", "support_recall_at8", "full_support_at8"
                            )
                        }
                        target_in_top8[state] = target_ranks[state] <= K
                    control_rows.append({
                        "case_id": case["case_id"],
                        "query_sha256": hashlib.sha256(case["query"].encode()).hexdigest(),
                        "target_source_key": update_id,
                        "target_in_top8_by_state": {
                            state: target_in_top8[state] for state in UPDATE_RANK_CONTROL_STATES
                        },
                        "target_rank_by_state": {
                            state: target_ranks[state] for state in UPDATE_RANK_CONTROL_STATES
                        },
                        "quality_metrics_by_state": {
                            state: state_metrics[state] for state in UPDATE_RANK_CONTROL_STATES
                        },
                    })
                    if guard is not None:
                        pace_start = time.perf_counter()
                        guard.pace()
                        post_update_pacing_seconds += time.perf_counter() - pace_start
                model_outputs[panel["name"]]["post_update_case_metrics"] = updated_rows
                model_outputs[panel["name"]]["post_update_summary"] = _summary(updated_rows)
                model_outputs[panel["name"]]["post_update_control_case_metrics"] = control_rows
                update_records[panel["name"]]["post_update_quality_cases"] = len(updated_rows)
                update_records[panel["name"]]["post_update_control_case_count"] = len(control_rows)
                update_records[panel["name"]]["post_update_control_rank_seconds"] = panel_control_rank_seconds
                update_records[panel["name"]]["post_update_control_search_macs"] = panel_control_rank_macs
                update_records[panel["name"]]["post_update_control_matrix_copy_bytes"] = panel_control_matrix_copy_bytes
                update_records[panel["name"]]["post_update_control_scratch_peak_bytes"] = (
                    len(panel["ordered_ids"]) * profile["dimension"] * 4
                )
                update_records[panel["name"]]["post_update_control_rank_comparisons"] = panel_control_rank_comparisons
                post_update_control_rank_seconds += panel_control_rank_seconds
                post_update_control_rank_macs += panel_control_rank_macs
                post_update_control_matrix_copy_bytes += panel_control_matrix_copy_bytes
                post_update_control_rank_comparisons += panel_control_rank_comparisons

            rss = _process_memory()
            cuda_peak = int(torch.cuda.max_memory_allocated(device)) if str(device).startswith("cuda") else 0
            guard_summary = None if guard is None else guard.summary()
            runtime_versions = {}
            for package in ("torch", "transformers", "tokenizers", "pyarrow"):
                try:
                    runtime_versions[package] = importlib.metadata.version(package)
                except importlib.metadata.PackageNotFoundError:
                    runtime_versions[package] = None
            actual_device_name = torch.cuda.get_device_name(device) if str(device).startswith("cuda") else platform.processor()
            model_identity_fingerprint_started = time.perf_counter()
            encoder_id = encoder.model_id
            model_identity_fingerprint_seconds = time.perf_counter() - model_identity_fingerprint_started
            post_run_verification_started = time.perf_counter()
            post_run_inventory = _snapshot_inventory(snapshot, model)
            if post_run_inventory["inventory_sha256"] != inventory["inventory_sha256"]:
                raise ValueError("pinned model snapshot contents changed during benchmark execution")
            post_run_artifact_verification_seconds = time.perf_counter() - post_run_verification_started
        finally:
            encoder.close()

    source_provenance = _source_provenance()
    if source_provenance["source_bundle_sha256"] != expected_source_bundle_sha256:
        raise ValueError("runner/helper source files changed during the benchmark; refusing a mixed-source receipt")
    receipt = {
        "schema": SCHEMA,
        "status": "complete",
        "scope": "new paired public TRAIN diagnostic; not the historical identifier-free 0/12 experiment; no answer-quality or whole-system efficiency claim",
        "model": model,
        "model_profile": {**profile, "max_length_tokens": MAX_LENGTH, "device": device,
                          "precision": actual_precision, "encoder_model_id": encoder_id,
                          "native_dimension_policy": "model-native width; no cross-model projection"},
        "model_artifact": inventory,
        "model_artifact_verification": {
            "pinned_hub_commit_manifest_checked_before_and_after_model_use": True,
            "content_inventory_stable_across_load_and_run": True,
            "remaining_limit": "loader opens files by path; an adversarial mutate-and-restore during loading is not excluded by before/after hashing",
        },
        "source_provenance": source_provenance,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "libraries": runtime_versions, "device_name": actual_device_name,
                        "batch_size": batch_size, "query_batch_size": 1,
                        "query_cache": False, "one_query_warmup_per_panel": True},
        "panel_prepare": panel_stats,
        "panels": model_outputs,
        "model_load_seconds": model_load_seconds,
        "aggregate_costs": {
            "cold_build_component_sum_seconds": (panel_stats["panel_prepare_seconds"] +
                                                  model_load_seconds + total_doc_encoding_seconds +
                                                  total_doc_pacing_seconds + total_doc_concatenate_seconds +
                                                  total_vector_write_seconds + document_tokenization_scan_seconds +
                                                  post_load_artifact_verification_seconds +
                                                  artifact_fingerprint_seconds + admission_pacing_seconds +
                                                  model_identity_fingerprint_seconds + source_preflight_seconds),
            "cold_build_component_sum_excludes_unlisted_wall_gaps": True,
            "source_provenance_preflight_seconds": source_preflight_seconds,
            "artifact_fingerprint_seconds": artifact_fingerprint_seconds,
            "post_load_artifact_verification_seconds": post_load_artifact_verification_seconds,
            "model_identity_fingerprint_seconds": model_identity_fingerprint_seconds,
            "post_run_artifact_verification_seconds": post_run_artifact_verification_seconds,
            "guard_admission_load_and_pre_document_pacing_seconds": admission_pacing_seconds,
            "panel_parse_and_overlap_selection_seconds": panel_stats["panel_prepare_seconds"],
            "document_encode_seconds": total_doc_encoding_seconds,
            "document_vector_concatenate_seconds": total_doc_concatenate_seconds,
            "document_guard_pacing_seconds": total_doc_pacing_seconds,
            "document_tokenization_scan_seconds_excluded_from_inference": document_tokenization_scan_seconds,
            "query_tokenization_scan_seconds_excluded_from_inference": query_tokenization_scan_seconds,
            "query_tokenization_scan_seconds_excluded_from_cold_build_and_inference": query_tokenization_scan_seconds,
            "vector_file_write_flush_seconds": total_vector_write_seconds,
            "vector_file_bytes": total_vector_file_bytes,
            "vector_payload_bytes": sum(len(p["ordered_ids"]) * profile["dimension"] * 4 for p in panels),
            "query_count": total_retrievals,
            "query_encode_seconds": total_query_encoding_seconds,
            "dense_search_and_sort_seconds": total_search_seconds,
            "query_and_post_update_latency_scope": ("For CUDA runs, per-query intervals include model encoding, "
                                                    "CUDA synchronization, one inline in-memory guard checkpoint "
                                                    "per encode batch, and dense ranking/sort. CPU intervals include "
                                                    "model encoding and dense ranking/sort. Guard pacing is excluded "
                                                    "and reported separately. The asynchronous GPU/RAM watchdog runs "
                                                    "concurrently, so its host overhead is not isolated from "
                                                    "model-phase wall time. GPU power/joules are periodic guard "
                                                    "telemetry summarized before post-run artifact verification and "
                                                    "encoder cleanup, not a complete-process energy measurement."),
            "inline_guard_checkpoint_enabled": guard is not None,
            "query_latency_ms_including_encode_and_rank_sort": _latency_summary(query_latencies),
            "query_search_macs": total_mac,
            "synthetic_single_document_edit_per_panel": update_records,
            "post_update_query_count": len(post_update_query_latencies),
            "post_update_query_latency_ms_including_encode_dense_rank_sort": _latency_summary(post_update_query_latencies),
            "post_update_query_search_macs": post_update_search_macs,
            "post_update_control_rank_search_seconds": post_update_control_rank_seconds,
            "post_update_control_rank_search_macs": post_update_control_rank_macs,
            "post_update_control_matrix_copy_bytes": post_update_control_matrix_copy_bytes,
            "post_update_control_scratch_peak_bytes": max(
                len(panel["ordered_ids"]) * profile["dimension"] * 4 for panel in panels
            ),
            "post_update_control_rank_comparisons": post_update_control_rank_comparisons,
            "post_update_control_rank_scope": (
                "three additional same-query full-corpus score/rank passes per fixed case, plus exact target-rank "
                "checks for all four states; diagnostic only, outside post-update query latency. Matrix copy "
                "logical bytes count one full FP32 read and write per scratch copy, and scratch peak is one panel."
            ),
            "post_update_guard_pacing_seconds": post_update_pacing_seconds,
            "model_snapshot_logical_file_bytes": inventory["snapshot_logical_file_bytes"],
            "model_snapshot_physical_disk_bytes_measured": False,
            "rss": rss,
            "peak_cuda_allocated_bytes": cuda_peak,
            "gpu_guard_summary": guard_summary,
            "model_phase_wall_seconds_excluding_panel_preparation": time.perf_counter() - run_started,
            "scope_note": "Dense vector-table replacement only; excludes graph/ANN build, search-engine indexes, application/tool overhead and physical storage traffic. Logical vector bytes are not measured device/DRAM traffic. The update appends a fixed synthetic marker, scores the same first eight requests per panel after the edit, and is not a natural update distribution.",
        },
    }
    receipt_bytes = _json_write_new(output_dir / "receipt.json", receipt)
    receipt["receipt_file_bytes"] = receipt_bytes
    return receipt


def _paired_metric(qwen: Sequence[dict[str, Any]], bge: Sequence[dict[str, Any]], field: str,
                   id_field: str) -> dict[str, Any]:
    left_ids = [row[id_field] for row in qwen]
    right_ids = [row[id_field] for row in bge]
    if not left_ids or not right_ids:
        raise ValueError(f"paired rows are empty for {field}")
    if len(set(left_ids)) != len(left_ids) or len(set(right_ids)) != len(right_ids):
        raise ValueError(f"paired rows contain duplicate {id_field} values for {field}")
    left = {row[id_field]: float(row[field]) for row in qwen}
    right = {row[id_field]: float(row[field]) for row in bge}
    if left.keys() != right.keys():
        raise ValueError(f"paired rows differ for {field}")
    diffs = [left[key] - right[key] for key in sorted(left)]
    wins = sum(x > 1e-12 for x in diffs)
    losses = sum(x < -1e-12 for x in diffs)
    return {"metric": field, "units": "query rows; grouped rows weight exact-query groups equally",
            "count": len(diffs), "qwen_mean_minus_bge_mean": float(np.mean(diffs)) if diffs else 0.0,
            "qwen_win_tie_loss": {"win": wins, "tie": len(diffs) - wins - losses, "loss": losses}}


def _validate_model_receipt(model: str, receipt: dict[str, Any], expected_source_bundle_sha256: str) -> None:
    if receipt.get("schema") != SCHEMA or receipt.get("status") != "complete" or receipt.get("model") != model:
        raise ValueError(f"{model} child receipt has wrong schema, status, or model identity")
    expected_profile = MODEL_PROFILES[model]
    actual_profile = receipt.get("model_profile", {})
    for field in ("repo", "revision", "dimension", "pooling", "query_prefix", "document_prefix", "matryoshka"):
        if actual_profile.get(field) != expected_profile[field]:
            raise ValueError(f"{model} child receipt has an unexpected model profile field: {field}")
    if actual_profile.get("max_length_tokens") != MAX_LENGTH:
        raise ValueError(f"{model} child receipt has an unexpected max-length setting")
    encoder_id = actual_profile.get("encoder_model_id")
    if not isinstance(encoder_id, str) or f"compact-encoder-compare:{model}@{expected_profile['revision']}" not in encoder_id:
        raise ValueError(f"{model} child receipt lacks its content-bound encoder identity")
    artifact = receipt.get("model_artifact", {})
    if (artifact.get("repository") != expected_profile["repo"] or
            artifact.get("revision") != expected_profile["revision"] or
            artifact.get("hub_manifest_sha256") != _model_hub_manifest_digest(model) or
            not isinstance(artifact.get("inventory_sha256"), str) or
            len(artifact["inventory_sha256"]) != 64 or
            any(ch not in "0123456789abcdef" for ch in artifact["inventory_sha256"])):
        raise ValueError(f"{model} child receipt has an unverified model artifact pin")
    provenance = receipt.get("source_provenance", {})
    if provenance.get("source_bundle_sha256") != expected_source_bundle_sha256:
        raise ValueError(f"{model} child receipt does not match the parent-pinned source bundle")
    panels = receipt.get("panels", {})
    expected_panels = {
        "cosqa_code": {"documents": 512, "relation_case_count": 160},
        "wiki_2hop": {"documents": 800, "relation_case_count": 80},
    }
    if set(panels) != set(expected_panels):
        raise ValueError(f"{model} child receipt has an unexpected panel roster")
    for name, expected in expected_panels.items():
        panel = panels[name]
        if any(panel.get(field) != value for field, value in expected.items()):
            raise ValueError(f"{model} child receipt has unexpected counts for {name}")
        if (not isinstance(panel.get("input_digest"), str) or len(panel["input_digest"]) != 64 or
                any(ch not in "0123456789abcdef" for ch in panel["input_digest"])):
            raise ValueError(f"{model} child receipt lacks an input digest for {name}")
        expected_rows = {
            "relation_case_metrics": expected["relation_case_count"],
            "query_id_group_metrics": panel.get("query_group_count"),
            "exact_normalized_text_group_metrics": panel.get("exact_normalized_text_group_count"),
            "post_update_case_metrics": 8,
            "post_update_control_case_metrics": 8,
        }
        for collection, count in expected_rows.items():
            rows = panel.get(collection)
            if not isinstance(rows, list) or not rows or len(rows) != count:
                raise ValueError(f"{model} child receipt has incomplete {collection} for {name}")
        for collection in ("relation_case_metrics", "post_update_case_metrics"):
            for row in panel[collection]:
                digest = row.get("query_sha256")
                if (not isinstance(digest, str) or len(digest) != 64 or
                        any(ch not in "0123456789abcdef" for ch in digest)):
                    raise ValueError(f"{model} {collection} has an invalid query digest for {name}")
        if name == "wiki_2hop" and panel.get("query_group_count") != 80:
            raise ValueError("2Wiki receipt must contain all 80 eligible unique query groups")
        main_case_ids = [row.get("case_id") for row in panel["relation_case_metrics"][:8]]
        post_case_ids = [row.get("case_id") for row in panel["post_update_case_metrics"]]
        control_case_ids = [row.get("case_id") for row in panel["post_update_control_case_metrics"]]
        if (post_case_ids != main_case_ids or control_case_ids != main_case_ids or
                any(not isinstance(case_id, str) for case_id in main_case_ids)):
            raise ValueError(f"{model} post-update cases are not the first eight paired panel cases for {name}")
        for row in panel["post_update_control_case_metrics"]:
            if (not isinstance(row.get("query_sha256"), str) or len(row["query_sha256"]) != 64 or
                    any(ch not in "0123456789abcdef" for ch in row["query_sha256"]) or
                    not isinstance(row.get("target_source_key"), str)):
                raise ValueError(f"{model} post-update control row lacks query/target identity for {name}")
            main_row = next(item for item in panel["relation_case_metrics"][:8]
                            if item["case_id"] == row["case_id"])
            post_row = next(item for item in panel["post_update_case_metrics"]
                            if item["case_id"] == row["case_id"])
            if (row["query_sha256"] != main_row.get("query_sha256") or
                    row["query_sha256"] != post_row.get("query_sha256")):
                raise ValueError(f"{model} post-update control query differs from the frozen case for {name}")
            top8 = row.get("target_in_top8_by_state")
            ranks = row.get("target_rank_by_state")
            metrics = row.get("quality_metrics_by_state")
            if (not isinstance(top8, dict) or set(top8) != set(UPDATE_RANK_CONTROL_STATES) or
                    any(not isinstance(value, bool) for value in top8.values()) or
                    not isinstance(ranks, dict) or set(ranks) != set(UPDATE_RANK_CONTROL_STATES) or
                    any(isinstance(value, bool) or not isinstance(value, int) or value < 1 or
                        value > expected["documents"] for value in ranks.values()) or
                    any(top8[state] != (ranks[state] <= K) for state in UPDATE_RANK_CONTROL_STATES) or
                    not isinstance(metrics, dict) or set(metrics) != set(UPDATE_RANK_CONTROL_STATES)):
                raise ValueError(f"{model} post-update control states are incomplete for {name}")
            for state in UPDATE_RANK_CONTROL_STATES:
                values = metrics[state]
                if (not isinstance(values, dict) or
                        not isinstance(values.get("labeled_source_recall_at8"), bool) or
                        not isinstance(values.get("full_support_at8"), bool) or
                        isinstance(values.get("support_recall_at8"), bool) or
                        not isinstance(values.get("support_recall_at8"), (int, float)) or
                        not np.isfinite(float(values["support_recall_at8"])) or
                        not 0.0 <= float(values["support_recall_at8"]) <= 1.0):
                    raise ValueError(f"{model} post-update control metrics are invalid for {name}")
            if metrics["edited_singleton"] != {
                    key: post_row[key] for key in (
                        "labeled_source_recall_at8", "support_recall_at8", "full_support_at8"
                    )}:
                raise ValueError(f"{model} edited control metrics differ from post-update results for {name}")
    updates = receipt.get("aggregate_costs", {}).get("synthetic_single_document_edit_per_panel", {})
    if set(updates) != set(expected_panels):
        raise ValueError(f"{model} child receipt has an unexpected synthetic update panel roster")
    for name, update in updates.items():
        if not isinstance(update, dict):
            raise ValueError(f"{model} child receipt has an invalid update record for {name}")
        if (not isinstance(update.get("post_update_quality_interpretable"), bool) or
                not isinstance(update.get("updated_input_truncated"), bool) or
                not isinstance(update.get("edit_embedding_changed_vs_unchanged_singleton"), bool) or
                not isinstance(update.get("edit_delta_exceeds_observed_repeat_drift"), bool) or
                not isinstance(update.get("persisted_row_changed_vs_batched_vector"), bool) or
                isinstance(update.get("post_update_source_in_top8_count"), bool) or
                not isinstance(update.get("post_update_source_in_top8_count"), int) or
                not 0 <= update.get("post_update_source_in_top8_count") <= 8 or
                isinstance(update.get("unchanged_singleton_control_count"), bool) or
                update.get("unchanged_singleton_control_count") != 2 or
                update.get("post_update_control_rank_state_order") != list(UPDATE_RANK_CONTROL_STATES) or
                isinstance(update.get("post_update_control_case_count"), bool) or
                update.get("post_update_control_case_count") != 8 or
                not isinstance(update.get("source_key"), str) or
                not isinstance(update.get("updated_source_bytes_sha256"), str) or
                len(update["updated_source_bytes_sha256"]) != 64):
            raise ValueError(f"{model} child receipt lacks update quality eligibility for {name}")
        nonnegative_update_metrics = (
            "batch_to_singleton_l2_delta", "repeat_singleton_l2_delta",
            "edited_vs_unchanged_singleton_l2_delta", "persisted_row_l2_delta_from_batched_vector",
            "unchanged_singleton_control_encode_seconds", "unchanged_singleton_control_guard_pacing_seconds",
            "unchanged_singleton_control_concatenate_seconds",
            "unchanged_singleton_control_total_seconds_excluded_from_edit_timer",
            "update_vector_diagnostic_seconds_excluded_from_edit_timer", "total_seconds",
            "edit_plus_singleton_controls_and_vector_diagnostics_seconds",
            "post_update_control_rank_seconds",
        )
        if any(isinstance(update.get(field), bool) or not isinstance(update.get(field), (int, float)) or
               not np.isfinite(float(update[field])) or float(update[field]) < 0.0
               for field in nonnegative_update_metrics):
            raise ValueError(f"{model} child receipt has invalid update diagnostics or timing for {name}")
        n = expected_panels[name]["documents"]
        d = expected_profile["dimension"]
        expected_control_macs = 3 * 8 * n * d
        expected_control_copy_bytes = 3 * 8 * n * d * 8
        expected_control_scratch_bytes = n * d * 4
        expected_target_rank_comparisons = 4 * 8 * n * 3
        if (isinstance(update.get("post_update_control_search_macs"), bool) or
                update.get("post_update_control_search_macs") != expected_control_macs or
                isinstance(update.get("post_update_control_matrix_copy_bytes"), bool) or
                update.get("post_update_control_matrix_copy_bytes") != expected_control_copy_bytes or
                isinstance(update.get("post_update_control_scratch_peak_bytes"), bool) or
                update.get("post_update_control_scratch_peak_bytes") != expected_control_scratch_bytes or
                isinstance(update.get("post_update_control_rank_comparisons"), bool) or
                update.get("post_update_control_rank_comparisons") != expected_target_rank_comparisons):
            raise ValueError(f"{model} child receipt has invalid post-update control search cost for {name}")
        if any(row["target_source_key"] != update["source_key"]
               for row in receipt["panels"][name]["post_update_control_case_metrics"]):
            raise ValueError(f"{model} post-update control target differs from the update record for {name}")
        edited_top8_count = sum(
            row["target_in_top8_by_state"]["edited_singleton"]
            for row in receipt["panels"][name]["post_update_control_case_metrics"]
        )
        if update["post_update_source_in_top8_count"] != edited_top8_count:
            raise ValueError(f"{model} post-update edited top-8 count differs from control rows for {name}")
        delta_exceeds_repeat = (update["edited_vs_unchanged_singleton_l2_delta"] >
                                update["repeat_singleton_l2_delta"])
        if update["edit_delta_exceeds_observed_repeat_drift"] != delta_exceeds_repeat:
            raise ValueError(f"{model} child receipt has inconsistent edit/repeat deltas for {name}")
        if (update["edit_embedding_changed_vs_unchanged_singleton"] !=
                (update["edited_vs_unchanged_singleton_l2_delta"] > 0.0) or
                update["persisted_row_changed_vs_batched_vector"] !=
                (update["persisted_row_l2_delta_from_batched_vector"] > 0.0)):
            raise ValueError(f"{model} child receipt has inconsistent update change flags/deltas for {name}")
        expected_interpretable = (not update["updated_input_truncated"] and
                                  update["persisted_row_changed_vs_batched_vector"] and
                                  update["edit_embedding_changed_vs_unchanged_singleton"] and
                                  delta_exceeds_repeat)
        if update["post_update_quality_interpretable"] != expected_interpretable:
            raise ValueError(f"{model} child receipt has inconsistent update quality eligibility for {name}")
    aggregate = receipt.get("aggregate_costs", {})
    expected_aggregate_control_macs = sum(
        3 * 8 * expected_panels[name]["documents"] * expected_profile["dimension"]
        for name in expected_panels
    )
    expected_aggregate_control_copy_bytes = sum(
        3 * 8 * expected_panels[name]["documents"] * expected_profile["dimension"] * 8
        for name in expected_panels
    )
    expected_aggregate_scratch_bytes = max(
        expected_panels[name]["documents"] * expected_profile["dimension"] * 4
        for name in expected_panels
    )
    expected_aggregate_rank_comparisons = sum(
        4 * 8 * expected_panels[name]["documents"] * 3 for name in expected_panels
    )
    expected_aggregate_rank_seconds = sum(
        float(updates[name]["post_update_control_rank_seconds"]) for name in expected_panels
    )
    if (aggregate.get("post_update_control_rank_search_macs") != expected_aggregate_control_macs or
            aggregate.get("post_update_control_matrix_copy_bytes") != expected_aggregate_control_copy_bytes or
            aggregate.get("post_update_control_scratch_peak_bytes") != expected_aggregate_scratch_bytes or
            aggregate.get("post_update_control_rank_comparisons") != expected_aggregate_rank_comparisons or
            isinstance(aggregate.get("post_update_control_rank_search_seconds"), bool) or
            not isinstance(aggregate.get("post_update_control_rank_search_seconds"), (int, float)) or
            abs(float(aggregate["post_update_control_rank_search_seconds"])-expected_aggregate_rank_seconds) > 1e-6):
        raise ValueError(f"{model} child receipt has inconsistent aggregate post-update control costs")
    environment = receipt.get("environment", {})
    device = actual_profile.get("device")
    expected_precision = "torch.bfloat16" if isinstance(device, str) and device.startswith("cuda") else "torch.float32"
    if device not in ("cpu", "cuda", "cuda:0") or actual_profile.get("precision") != expected_precision:
        raise ValueError(f"{model} child receipt has an unsupported device or precision pairing")
    batch_size = environment.get("batch_size")
    if (not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1 or
            environment.get("query_batch_size") != 1 or environment.get("query_cache") is not False or
            environment.get("one_query_warmup_per_panel") is not True):
        raise ValueError(f"{model} child receipt has an unexpected execution configuration")
    if not isinstance(environment.get("device_name"), str) or not isinstance(environment.get("platform"), str):
        raise ValueError(f"{model} child receipt lacks a host/device identity")


def _build_paired(models: dict[str, dict[str, Any]], expected_source_bundle_sha256: str) -> dict[str, Any]:
    if set(models) != {"bge", "qwen"}:
        raise ValueError("paired comparison requires exactly one BGE and one Qwen child receipt")
    bge, qwen = models["bge"], models["qwen"]
    _validate_model_receipt("bge", bge, expected_source_bundle_sha256)
    _validate_model_receipt("qwen", qwen, expected_source_bundle_sha256)
    common_settings = ("device", "precision", "max_length_tokens")
    if any(bge["model_profile"].get(key) != qwen["model_profile"].get(key) for key in common_settings):
        raise ValueError("BGE/Qwen receipts do not use a matched device/precision/max-length configuration")
    if bge["environment"].get("batch_size") != qwen["environment"].get("batch_size"):
        raise ValueError("BGE/Qwen receipts do not use a matched document batch size")
    if any(bge["environment"].get(key) != qwen["environment"].get(key)
           for key in ("python", "platform", "device_name")):
        raise ValueError("BGE/Qwen receipts were not produced in the same runtime environment")
    panel_names = set(bge.get("panels", {}))
    if not panel_names or panel_names != set(qwen.get("panels", {})):
        raise ValueError("BGE/Qwen panel sets are empty or differ; refusing paired comparison")
    bge_digests = {name: row["input_digest"] for name, row in bge["panels"].items()}
    qwen_digests = {name: row["input_digest"] for name, row in qwen["panels"].items()}
    if bge_digests != qwen_digests:
        raise ValueError("BGE/Qwen panel input digests differ; refusing paired comparison")
    for name in sorted(panel_names):
        bge_panel, qwen_panel = bge["panels"][name], qwen["panels"][name]
        for collection in ("relation_case_metrics", "post_update_case_metrics",
                           "post_update_control_case_metrics"):
            def query_map(panel: dict[str, Any]) -> list[tuple[str, str]]:
                return [(row["case_id"], row["query_sha256"]) for row in panel[collection]]

            if query_map(bge_panel) != query_map(qwen_panel):
                raise ValueError(f"BGE/Qwen {collection} query mapping differs for panel {name}")
    bge_source = bge.get("source_provenance", {}).get("source_bundle_sha256")
    qwen_source = qwen.get("source_provenance", {}).get("source_bundle_sha256")
    if not bge_source or bge_source != qwen_source:
        raise ValueError("BGE/Qwen runner/helper source provenance differs; refusing paired comparison")
    bge_updates = bge.get("aggregate_costs", {}).get("synthetic_single_document_edit_per_panel", {})
    qwen_updates = qwen.get("aggregate_costs", {}).get("synthetic_single_document_edit_per_panel", {})
    if set(bge_updates) != panel_names or set(qwen_updates) != panel_names:
        raise ValueError("BGE/Qwen update records do not cover exactly the paired panels")

    def update_pins(rows: dict[str, Any]) -> dict[str, Any]:
        return {name: {"source_key": value["source_key"],
                       "updated_source_bytes_sha256": value["updated_source_bytes_sha256"]}
                for name, value in rows.items()}

    if not bge_updates or update_pins(bge_updates) != update_pins(qwen_updates):
        raise ValueError("BGE/Qwen synthetic update source/input digests differ; refusing paired comparison")
    comparisons = {}
    for name in bge["panels"]:
        comparisons[name] = {}
        for collection, id_field in (("relation_case_metrics", "case_id"),
                                     ("query_id_group_metrics", "group_id"),
                                     ("exact_normalized_text_group_metrics", "group_id"),
                                     ("post_update_case_metrics", "case_id")):
            qrows, brows = qwen["panels"][name][collection], bge["panels"][name][collection]
            if not qrows or not brows:
                raise ValueError(f"paired {collection} rows are empty for panel {name}")
            metrics = [
                _paired_metric(qrows, brows, field, id_field)
                for field in ("labeled_source_recall_at8", "support_recall_at8", "full_support_at8")
            ]
            if collection == "post_update_case_metrics":
                eligible_by_model = {
                    "bge": bge_updates[name]["post_update_quality_interpretable"],
                    "qwen": qwen_updates[name]["post_update_quality_interpretable"],
                }
                comparisons[name][collection] = {
                    "interpretation": "paired_quality_diagnostic" if all(eligible_by_model.values()) else "cost_only",
                    "quality_eligible_by_model": eligible_by_model,
                    "per_model_case_count": {"bge": len(brows), "qwen": len(qrows)},
                    "metrics": metrics if all(eligible_by_model.values()) else None,
                }
            else:
                comparisons[name][collection] = metrics
        comparisons[name]["post_update_control_case_metrics"] = {
            "interpretation": (
                "same-query, same-corpus per-model controls for the synthetic edit; these expose batch-shape "
                "and singleton-repeat rank changes and are not a between-model win/loss aggregate"
            ),
            "case_count_per_model": {
                "bge": len(bge["panels"][name]["post_update_control_case_metrics"]),
                "qwen": len(qwen["panels"][name]["post_update_control_case_metrics"]),
            },
            "per_model": {
                "bge": bge["panels"][name]["post_update_control_case_metrics"],
                "qwen": qwen["panels"][name]["post_update_control_case_metrics"],
            },
        }
    return {"schema": SCHEMA + ".paired", "status": "complete", "input_digests_match": True,
            "source_bundle_sha256": bge_source, "synthetic_update_source_digests_match": True,
            "panel_input_digests": bge_digests, "comparisons": comparisons,
            "interpretation": "Paired public TRAIN retrieval diagnostic. Case rows may be dependent; query-ID and exact-normalized-query groups are reported separately. Native model widths and model file sizes differ; these are product-profile comparisons, not equal-parameter/equal-index comparisons."}


def _self_test() -> None:
    # Stable score-tie order uses opaque IDs, not insertion order.
    ids = ["b", "a", "c"]
    vectors = np.asarray([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
    top, _ = _rank(ids, vectors, np.asarray([1, 0], dtype=np.float32), 2)
    assert top == ["a", "b"]
    case = {"case_id": "case", "query": "q", "gold": {"a", "c"}}
    row = _metric_row(case, top, set())
    assert row["labeled_source_recall_at8"] is True
    assert row["support_recall_at8"] == 0.5 and row["full_support_at8"] is False
    one = _metric_row({"case_id": "one", "query": "q", "gold": {"a"}}, top, set())
    assert one["full_support_at8"] is True
    summary = _summary([row, one])
    assert summary["count"] == 2 and summary["labeled_source_recall_at8"] == 1.0
    left = [{"case_id": "a", "support_recall_at8": 1.0}]
    right = [{"case_id": "a", "support_recall_at8": 0.0}]
    paired = _paired_metric(left, right, "support_recall_at8", "case_id")
    assert paired["qwen_win_tie_loss"] == {"win": 1, "tie": 0, "loss": 0}
    with contextlib.ExitStack() as stack:
        import tempfile
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        out = tmp / "fresh"
        _new_output_dir(out)
        try:
            _new_output_dir(out)
        except ValueError:
            pass
        else:
            raise AssertionError("output guard accepted an existing path")
    try:
        _paired_metric([{"case_id": "a", "support_recall_at8": 1}],
                       [{"case_id": "b", "support_recall_at8": 1}], "support_recall_at8", "case_id")
    except ValueError:
        pass
    else:
        raise AssertionError("paired comparison accepted different case IDs")
    print("compact_encoder_compare self-test: PASS", flush=True)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test-only", action="store_true")
    parser.add_argument("--model", choices=("bge", "qwen", "both"))
    parser.add_argument("--cosqa-root", type=Path)
    parser.add_argument("--wiki-train", type=Path)
    parser.add_argument("--musique-train", type=Path)
    parser.add_argument("--bge-snapshot", type=Path)
    parser.add_argument("--qwen-snapshot", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda", "cuda:0"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--expected-source-bundle-sha256", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.self_test_only:
        return args
    missing = [name for name in ("model", "cosqa_root", "wiki_train", "musique_train", "device", "output_dir")
               if getattr(args, name) is None]
    if args.model in ("bge", "both") and args.bge_snapshot is None:
        missing.append("bge_snapshot")
    if args.model in ("qwen", "both") and args.qwen_snapshot is None:
        missing.append("qwen_snapshot")
    if missing:
        parser.error("real runs require explicit " + ", ".join("--" + name.replace("_", "-") for name in missing))
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not args.output_dir.is_absolute():
        parser.error("--output-dir must be an absolute, new path")
    return args


def _child_command(args: argparse.Namespace, model: str, out: Path, expected_source_bundle_sha256: str) -> list[str]:
    command = [sys.executable, "-m", "atlas.benchmarks.compact_encoder_compare", "--model", model,
               "--cosqa-root", str(args.cosqa_root), "--wiki-train", str(args.wiki_train),
               "--musique-train", str(args.musique_train), "--device", args.device,
               "--batch-size", str(args.batch_size), "--output-dir", str(out),
               "--expected-source-bundle-sha256", expected_source_bundle_sha256]
    if args.bge_snapshot is not None:
        command.extend(("--bge-snapshot", str(args.bge_snapshot)))
    if args.qwen_snapshot is not None:
        command.extend(("--qwen-snapshot", str(args.qwen_snapshot)))
    return command


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.self_test_only:
        _self_test()
        return 0
    main_started = time.perf_counter()
    source_preflight_started = time.perf_counter()
    initial_source_provenance = _source_provenance()
    source_preflight_seconds = time.perf_counter() - source_preflight_started
    expected_source_bundle_sha256 = initial_source_provenance["source_bundle_sha256"]
    if args.expected_source_bundle_sha256 and args.expected_source_bundle_sha256 != expected_source_bundle_sha256:
        raise SystemExit("runner/helper source changed after the parent pinned the benchmark bundle")
    if args.model == "both":
        _new_output_dir(args.output_dir)
        model_receipts: dict[str, dict[str, Any]] = {}
        for model in ("bge", "qwen"):
            out = args.output_dir / model
            result = subprocess.run(_child_command(args, model, out, expected_source_bundle_sha256), check=False)
            if result.returncode:
                raise SystemExit(f"{model} child exited {result.returncode}; prior receipts are preserved")
            model_receipts[model] = json.loads((out / "receipt.json").read_text(encoding="utf-8"))
        paired = _build_paired(model_receipts, expected_source_bundle_sha256)
        paired["paired_execution_costs"] = {
            "parent_source_provenance_preflight_seconds": source_preflight_seconds,
            "parent_end_to_end_wall_seconds_before_paired_receipt": time.perf_counter() - main_started,
        }
        _json_write_new(args.output_dir / "paired.json", paired)
        print(json.dumps({"status": "complete", "models": ["bge", "qwen"],
                          "paired_input_digests_match": paired["input_digests_match"],
                          "output_dir": str(args.output_dir)}, sort_keys=True), flush=True)
        return 0

    model = args.model
    snapshot = args.bge_snapshot if model == "bge" else args.qwen_snapshot
    _validate_snapshot_path(snapshot, model)
    _new_output_dir(args.output_dir)
    panels, panel_stats = _load_panels(args.cosqa_root, args.wiki_train, args.musique_train)
    if _source_provenance()["source_bundle_sha256"] != expected_source_bundle_sha256:
        raise SystemExit("runner/helper source changed during panel preparation; refusing to start model work")
    receipt = _run_model(model, snapshot, panels, panel_stats, args.output_dir,
                         device=args.device, batch_size=args.batch_size,
                         expected_source_bundle_sha256=expected_source_bundle_sha256,
                         source_preflight_seconds=source_preflight_seconds)
    print(json.dumps({"status": "complete", "model": model,
                      "input_digests": {name: row["input_digest"] for name, row in receipt["panels"].items()},
                      "output_dir": str(args.output_dir)}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
