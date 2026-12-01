"""Shared Atlas data, identities and evaluation math for D2 P7–P9."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import math
import os
import re
import sys

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "4"

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = Path("C:/Users/devan/lsr_atlas_data")
WORK = DATA / "probes/extract_decide"
PANELS = DATA / "probes/space/d2-v3"
SUTRA = Path("C:/Users/devan/Projects/AI Moonshots/moonshot-sutra")
sys.path.insert(0, str(SUTRA))

NAMES = ("musique_eval80", "icici_rehearsal", "dolphin_alex", "loong_paper")
VECTORS = ("doc-last.npy", "query-last.npy")
MODELS = {
    "gliner": ("urchade/gliner_medium-v2.1", "40ec419335d09393f298636f471328b722c6da9e", "Apache-2.0"),
    "glirel": ("jackboyla/glirel-large-v0", "40a523e12a8432d6da364cf2a195a28755ff04d3", "CC-BY-NC-SA-4.0"),
    "relex": ("knowledgator/gliner-relex-base-v1.0", "e6a880049a19c5cc222a7a479c32e84b0d8cdd9a", "Apache-2.0"),
    "laya": ("convaiinnovations/laya-typed-decisions", "a4c1ed4979ae6b81cff21b926a801b5b8b4597a3", "Apache-2.0"),
}
ENTITY_TYPES = ["person", "organization", "location", "event", "publication", "product", "law or policy",
                "official document", "date", "identifier", "financial process", "job title"]
RELATION_TYPES = ["member of", "worked for", "located in", "part of", "created by", "authored by",
                  "parent of", "spouse of", "followed by", "happened on", "named after", "same as",
                  "cites", "requires", "governed by", "applies to", "replaces", "withdraws", "effective on"]
DENSE_ENCODER = "qwenembed"
WRITE = {"encoding": "utf-8", "newline": "\n"}


def hash_file(path):
    with Path(path).open("rb") as stream:
        from hashlib import file_digest
        return file_digest(stream, "sha256").hexdigest()


def identity(obj):
    return sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def put(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", **WRITE) as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=1, allow_nan=False)
        stream.write("\n")
    tmp.replace(path)


def verify(expected, manifest_name="FREEZE.json"):
    path = HERE / manifest_name
    if hash_file(path) != expected:
        raise ValueError("Incorrect freeze digest")
    manifest = load(path)
    for location, digest in manifest["sha256"].items():
        if hash_file(path.parent / location) != digest:
            raise ValueError(f"Changed input: {location}")
    return manifest


def verify_models(manifest, arm):
    model = manifest["models"][arm]
    for path, digest in model["files"].items():
        if hash_file(path) != digest:
            raise RuntimeError(f"Model file changed: {path}")


def require_main_queue():
    import psutil
    from astra.tools import gpu_queue

    ancestors = {p.pid for p in psutil.Process().parents()} | {os.getpid()}
    if not os.environ.get("ASTRA_QUEUE_OUTCOME") or not any(
        row and row["worker"] == "main" and row.get("child_pid") in ancestors for row in gpu_queue.claim_rows()
    ):
        raise RuntimeError("GPU work requires a main-worker queue claim")
    os.environ["HF_HUB_OFFLINE"] = "1"


def source(name):
    return load(PANELS / f"{name}.json")


def cache_path(name):
    root = DATA / "enc" / name / DENSE_ENCODER
    rows = [path.parent for path in root.glob("*/meta.json")]
    if len(rows) != 1:
        raise RuntimeError(f"Expected one pinned {name}/{DENSE_ENCODER} cache")
    return rows[0]


def dense(name, panel):
    root = cache_path(name)
    meta = load(root / "meta.json")
    expected = [identity([x["text"] for x in panel["units"]]),
                identity([x["question"] for x in panel["tasks"]])]
    if meta["input_ids"] != expected:
        raise ValueError(f"Vector ordering mismatch for {name}")
    arrays = []
    for leaf in VECTORS:
        path = root / leaf
        if hash_file(path) != meta["vector_sha256"][leaf]:
            raise ValueError(f"Vector bytes changed: {path}")
        arrays.append(norm(np.load(path, allow_pickle=False)))
    return arrays


def norm(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def partitions(panel):
    ids = {u["id"]: i for i, u in enumerate(panel["units"])}
    by_doc = defaultdict(list)
    unit_words = []
    for i, u in enumerate(panel["units"]):
        by_doc[u["document_id"]].append(i)
        unit_words.append(words(u["text"]))
    tasks = []
    for t in panel["tasks"]:
        query_terms = words(t["question"])
        localized = [[ids[x] for x in g["units"]] for g in t["groups"]]
        all_docs = [[i for d in g["docs"] for i in by_doc[d]] for g in t["groups"]]
        zero = [[i for i in g if not query_terms & unit_words[i]] for g in localized]
        tasks.append((localized, all_docs, zero))
    return tasks


def guard_ram(peak_gb):
    import psutil
    if psutil.virtual_memory().used + peak_gb * 1e9 > 50e9:
        raise RuntimeError("Host RAM admission >50 GB")


def hard_ram():
    import psutil
    if psutil.virtual_memory().used >= 57.5e9:
        raise RuntimeError("Host RAM guard at 57.5 GB")


def keep_all_threshold(calibration, target):
    """Return None for an always-open split-conformal rule."""
    k = math.floor(round((1.0 - target) * (len(calibration) + 1), 12))
    if k == 0:
        return None
    return float(np.partition(calibration, k - 1)[k - 1])


# Exact P1 tokenization from research-review 1ae9ee9.
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
STOP = frozenset("""a an and are as at be been being but by can could did do does doing for
from had has have how i if in into is it its may me might more most must my no of on once
or our out over same shall she should so some than that the their them then there these
they this those to too under up us very via was we were what when where which who whom
why will with would you your he his her him not about before after all any only also""".split())


def words(text):
    return {m.group().casefold() for m in TOKEN.finditer(text)
            if len(m.group()) >= 2 and m.group().casefold() not in STOP}
