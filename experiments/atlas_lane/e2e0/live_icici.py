"""Serve the complete approved ICICI split using the precomputed isolated BGE bank."""
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys
from threading import Lock
from time import monotonic

import numpy as np

from orientation import NEIGHBOURS
from stage0 import ATLAS, KEY_MATERIAL, digest, guard, read, words
from schema import allowed

sys.path.insert(0, str(ATLAS))
from precompute.precompute import (ENCODER_SETTINGS, ICICI_ROOT, load_encoder_model,
                                  local_model_path, l2_normalize)

TASK_ROOT = ATLAS / "tasks/icici"
LEXICAL_DOCS = 128
DENSE_ROWS = 256
SPAN_BYTES = 760


def json_lines(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def frozen_assets(root):
    metadata = read(root / "meta.json")
    bank = root / "bge_isolated"
    audit = read(bank / "meta.json")
    expected = {
        root / "docs.bin": metadata["docs_bin_sha256"],
        root / "docs.jsonl": metadata["docs_jsonl_sha256"],
        root / "unit_index.npz": metadata["unit_index_sha256"],
        root / "roster.jsonl": metadata["roster_sha256"],
        bank / "vectors.npy": audit["array_sha256"],
        TASK_ROOT / "tasks.jsonl": read(TASK_ROOT / "MANIFEST.json")["tasks_sha256"],
    }
    if (audit["status"] != "complete" or audit["roster_sha256"] != metadata["roster_sha256"]
            or audit["docs_bin_sha256"] != metadata["docs_bin_sha256"]
            or audit["settings"] != ENCODER_SETTINGS["bge_isolated"]):
        raise ValueError("ICICI bank is incomplete or pinned to different corpus/encoder inputs")
    for path, expected_sha in expected.items():
        if digest(path) != expected_sha:
            raise ValueError(f"Input does not match its upstream pin: {path}")
    snapshot = local_model_path("bge")
    return [*expected, Path(__file__), ATLAS / "precompute/precompute.py", root / "meta.json",
            bank / "meta.json", TASK_ROOT / "MANIFEST.json", ICICI_ROOT / "manifest.jsonl",
            ICICI_ROOT / "supersession.jsonl", *(snapshot / name for name in (
                "model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json",
                "special_tokens_map.json", "vocab.txt"))]


class ICICIEncoder:
    def __init__(self, base):
        self.torch = base.torch
        self.thermal_pace = base.thermal_pace
        self.tok, self.model = load_encoder_model("bge")
        self.torch.set_num_threads(4)
        self.settings = ENCODER_SETTINGS["bge_isolated"]
        self.lock = Lock()
        self.cache = {}
        self.queries, self.tokens, self.seconds = 0, 0, 0.0

    def __call__(self, query):
        with self.lock, self.torch.inference_mode():
            guard()
            if query not in self.cache:
                start = monotonic()
                batch = self.tok(self.settings["query_prefix"] + query, return_tensors="pt",
                                 truncation=True, max_length=self.settings["max_length"])
                hidden = self.model(**batch.to("cuda")).last_hidden_state[:, 0]
                self.cache[query] = l2_normalize(hidden).to(self.torch.float16).flatten()
                self.torch.cuda.synchronize()
                self.queries += 1
                self.tokens += int(batch["input_ids"].shape[-1])
                self.seconds += monotonic() - start
            return self.cache[query]


class ICICIWorld:
    def __init__(self, root):
        import torch
        self.torch = torch
        self.lock = Lock()
        self.documents = json_lines(root / "docs.jsonl")
        stages = read(root / "meta.json")
        self.by_id = {item["doc_id"]: i for i, item in enumerate(self.documents)}
        options = {row["doc_id"]: row for row in json_lines(ICICI_ROOT / "manifest.jsonl")}
        updates = {row["doc_id"]: row for row in json_lines(ICICI_ROOT / "supersession.jsonl")}
        approved = {doc_id for doc_id, row in options.items() if row.get("text_path")
                    and allowed(ICICI_ROOT / row["text_path"])
                    and not any(value in row.get("title", "").casefold()
                                for value in ("confirm", "holdout", "sealed"))}
        if not approved <= self.by_id.keys():
            raise ValueError("Precomputed ICICI bank is missing approved source objects")
        self.enabled = np.zeros(stages["units"], dtype=bool)
        self.envelope = {}
        self.blob = np.memmap(root / "docs.bin", dtype=np.uint8, mode="r")
        with np.load(root / "unit_index.npz", allow_pickle=False) as unit:
            self.document = unit["doc_idx"]
            self.starts = unit["start_byte"]
            self.ends = unit["end_byte"]
        self.fts = sqlite3.connect(":memory:", check_same_thread=False)
        self.fts.execute("CREATE VIRTUAL TABLE flat USING fts5(title, body, content='')")
        for i, doc in enumerate(self.documents):
            doc_id = doc["doc_id"]
            if doc_id not in approved:
                continue
            guard()
            source, derived = options[doc_id], updates.get(doc_id, {})
            status = source["status"]
            if derived.get("derived_status") and derived["derived_status"] != status:
                status = f"{status}; {derived['derived_status']} (derived)"
            self.envelope[doc_id] = {"id": doc_id, "title": " ".join(source["title"].split()),
                                    "date": source["doc_date"].strip(), "status": status,
                                    "type": source.get("collection") or source.get("source") or "document"}
            self.enabled[doc["unit_start"]:doc["unit_end"]] = True
            self.fts.execute("INSERT INTO flat(rowid, title, body) VALUES (?,?,?)", (
                i + 1, source["title"] + " " + (source.get("ref_no") or ""),
                self._document_bytes(doc).decode("utf-8")))
        self.fts.commit()
        self.vectors = self._load_vectors(root / "bge_isolated/vectors.npy")
        print(f"ICICI bank ready: {len(self.envelope)} documents / {self.enabled.sum()} eligible units", flush=True)

    def _load_vectors(self, path):
        vectors = np.load(path, mmap_mode="r", allow_pickle=False)
        if vectors.shape != (len(self.enabled), 384) or vectors.dtype != np.float16:
            raise ValueError("Unexpected complete ICICI vector bank shape or dtype")
        output = self.torch.empty(vectors.shape, dtype=self.torch.float16, device="cuda")
        for start in range(0, len(vectors), 200_000):
            guard()
            block = vectors[start:start + 200_000].copy()
            output[start:start + len(block)].copy_(self.torch.from_numpy(block))
        return output

    def _document_bytes(self, doc):
        return self.blob[doc["blob_start"]:doc["blob_end"]].tobytes()

    def _dense(self, vector):
        with self.torch.inference_mode():
            values = self.torch.mm(self.vectors, vector[:, None], out_dtype=self.torch.float32)
            scores = values.flatten().cpu().numpy()
        scores[~self.enabled] = -np.inf
        return scores, np.argsort(-scores, kind="stable")

    def neighbourhood(self, query, vector):
        with self.lock:
            _, dense = self._dense(vector)
            rows = dense[:NEIGHBOURS]
            with self.torch.inference_mode():
                vectors = self.vectors[self.torch.as_tensor(rows, device="cuda")].float().cpu().numpy()
        return rows, vectors

    def order(self, arm, query, vector):
        if arm != "search":
            raise ValueError(f"Unknown ICICI search arm {arm}")
        with self.lock:
            scores, dense = self._dense(vector)
            terms = sorted(words(query))
            lexical = self.fts.execute(
                "SELECT rowid FROM flat WHERE flat MATCH ? ORDER BY bm25(flat, 3.0, 1.0), rowid LIMIT ?",
                (" OR ".join(f'"{term}"' for term in terms), LEXICAL_DOCS),
            ).fetchall() if terms else []
        dense_rank = np.empty(len(dense), dtype=np.int32)
        dense_rank[dense] = np.arange(len(dense), dtype=np.int32)
        candidates = set(map(int, dense[:DENSE_ROWS]))
        doc_rank = {}
        for index, (doc_row,) in enumerate(lexical):
            doc_idx = doc_row - 1
            doc_rank[doc_idx] = index
            doc = self.documents[doc_idx]
            lo, hi = doc["unit_start"], doc["unit_end"]
            candidates.update(int(lo + row) for row in np.argsort(-scores[lo:hi], kind="stable")[:2])

        def fusion(row):
            value = 1 / (61 + int(dense_rank[row]))
            if int(self.document[row]) in doc_rank:
                value += 1 / (61 + doc_rank[int(self.document[row])])
            return -value, row

        order, anchors = [], {}
        for row in sorted(candidates, key=fusion):
            doc = int(self.document[row])
            start = int(self.starts[row])
            prior = anchors.setdefault(doc, [])
            if all(abs(start - anchor) >= SPAN_BYTES // 2 for anchor in prior):
                prior.append(start)
                order.append(row)
        return order

    def location(self, row):
        doc_id = self.documents[self.document[row]]["doc_id"]
        return dict(self.envelope[doc_id], pointer=f"{doc_id}@{self.starts[row]}–{self.ends[row]}")

    def open(self, row, handle, *, max_source_bytes=None):
        if not self.enabled[row]:
            raise ValueError("An excluded ICICI row reached source readout")
        doc = self.documents[self.document[row]]
        if max_source_bytes is not None and doc["bytes"] > max_source_bytes:
            return None, 0
        raw = self._document_bytes(doc)
        if sha256(raw).hexdigest() != doc["sha256"]:
            raise ValueError(f"Pinned ICICI document changed: {doc['doc_id']}")
        lo, hi = doc["unit_start"], doc["unit_end"]
        start, stop = int(self.starts[row]), int(self.ends[row])
        if handle != "map":
            width = max(0, SPAN_BYTES - (stop - start)) // 2
            left = lo + int(np.searchsorted(self.starts[lo:row + 1], start - width))
            right = row + int(np.searchsorted(self.ends[row:hi], stop + width, side="right")) - 1
            start, stop = int(self.starts[left]), int(self.ends[right])
        span = raw[start:stop]
        text = span.decode("utf-8")
        if KEY_MATERIAL.search(text):
            raise ValueError("Excluded content in ICICI readout")
        meta = self.envelope[doc["doc_id"]]
        return ({"ref": handle, "source": meta["title"], "document_id": doc["doc_id"],
                 "date": meta["date"], "status": meta["status"], "text": text,
                 "version": doc["sha256"], "span_sha256": sha256(span).hexdigest(),
                 "offset": [start, stop]}, doc["bytes"])


def icici_tasks(world):
    """Build independent evidence cards from source bytes, without task answer keys."""
    tasks = []
    for item in json_lines(TASK_ROOT / "tasks.jsonl"):
        terms = words(item["question"])
        packet = []
        for group in item["evidence"]:
            cards = []
            for doc_id in group["ids"]:
                doc = world.documents[world.by_id[doc_id]]
                raw = world._document_bytes(doc)
                if doc_id not in world.envelope or sha256(raw).hexdigest() != doc["sha256"]:
                    raise ValueError(f"Independent ICICI evidence pin mismatch: {doc_id}")
                lo, hi = doc["unit_start"], doc["unit_end"]

                def overlap(row):
                    start, stop = world.starts[row], world.ends[row]
                    return len(words(raw[start:stop].decode("utf-8")) & terms)

                best = max(range(lo, hi), key=overlap)
                card, _ = world.open(best, f"Source-{len(cards) + 1}")
                cards.append((overlap(best), card))
            cards.sort(key=lambda item: -item[0])
            packet.append({"group": group["label"], "mode": group["mode"],
                           "document_count": len(cards), "source_samples": [card for _, card in cards[:3]]})
        if not packet:
            packet.append({"scope": "The task has no independently labelled in-scope source."})
        tasks.append({"id": item["id"], "question": item["question"], "panel": "icici_full",
                      "needs": [], "packet": packet})
    return tasks
