"""Resumable GPU precompute for full Atlas corpora (BGE isolated, Nomic isolated, Nomic late).

No new probes, no scoring, zero SGD. Stages immutable full-corpus snapshots and exact source-span
rosters under C:/Users/devan/lsr_atlas_data/enc_full/<corpus>/, then encodes banks in resumable
<=15-minute chunks through gpu_queue main with thermal_pace(target_c=82).
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gc
from hashlib import file_digest, sha256
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "4"
os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
    TOKENIZERS_PARALLELISM="false",
)

HERE = Path(__file__).resolve().parent
ATLAS = HERE.parent
LSR_REPO = ATLAS.parents[1]
SUTRA_REPO = Path("C:/Users/devan/Projects/AI Moonshots/moonshot-sutra")
PROJECTS = Path("C:/Users/devan/Projects")
DATA_ROOT = Path("C:/Users/devan/lsr_atlas_data")
ENC_FULL = DATA_ROOT / "enc_full"
HUB = Path.home() / ".cache/huggingface/hub"
DOLPHIN_ROOT = PROJECTS / "benchmarks/dolphinbench"
ICICI_ROOT = Path("C:/corpus-data/icici-demo")
MANIFEST_PATH = HERE / "MANIFEST.json"

sys.path[:0] = [str(ATLAS / "bench"), str(SUTRA_REPO)]
from loaders import MUSIQUE_DEV_SHA256, dolphin, icici_document, json_lines  # noqa: E402
from schema import Document, KEY_MATERIAL, allowed, checked, evidence_units  # noqa: E402

import numpy as np  # noqa: E402
import psutil  # noqa: E402

RAM_HARD_LIMIT = 57.5e9
VRAM_CAP_BYTES = 5.5e9

# Exact model revisions and settings pinned by P1 (A/probes/space/encode.py) and P10 (A/probes/envelope/p10.py).
MODEL_SPECS = {
    "bge": {
        "repo": "BAAI/bge-small-en-v1.5",
        "revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        "code_revision": None,
        "dtype": "bfloat16",
        "doc_prefix": "",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "dim": 384,
        "max_positions": 512,
    },
    "nomic": {
        "repo": "nomic-ai/nomic-embed-text-v1.5",
        "revision": "e9b6763023c676ca8431644204f50c2b100d9aab",
        "code_revision": "7710840340a098cfb869c4f65e87cf2b1b70caca",
        "dtype": "bfloat16",
        "doc_prefix": "search_document: ",
        "query_prefix": "search_query: ",
        "dim": 768,
        "max_positions": 2048,
    },
}

ENCODER_SETTINGS = {
    "bge_isolated": {
        "model": "bge",
        "mode": "isolated",
        "repo": MODEL_SPECS["bge"]["repo"],
        "revision": MODEL_SPECS["bge"]["revision"],
        "code_revision": None,
        "model_dtype": "bfloat16",
        "doc_prefix": "",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "pooling": "cls",
        "max_length": 256,
        "truncation": True,
        "padding_side": "right",
        "normalization": "l2_fp32",
        "output_dtype": "float16",
        "dim": 384,
        "max_batch_size": 256,
        "max_batch_tokens": 16384,
        "slice_units": 200000,
    },
    "nomic_isolated": {
        "model": "nomic",
        "mode": "isolated",
        "repo": MODEL_SPECS["nomic"]["repo"],
        "revision": MODEL_SPECS["nomic"]["revision"],
        "code_revision": MODEL_SPECS["nomic"]["code_revision"],
        "model_dtype": "bfloat16",
        "doc_prefix": "search_document: ",
        "query_prefix": "search_query: ",
        "pooling": "mean",
        "max_length": 256,
        "truncation": True,
        "padding_side": "right",
        "normalization": "l2_fp32",
        "output_dtype": "float16",
        "dim": 768,
        "max_batch_size": 256,
        "max_batch_tokens": 8192,
        "slice_units": 25000,
    },
    "nomic_late": {
        "model": "nomic",
        "mode": "late",
        "repo": MODEL_SPECS["nomic"]["repo"],
        "revision": MODEL_SPECS["nomic"]["revision"],
        "code_revision": MODEL_SPECS["nomic"]["code_revision"],
        "model_dtype": "bfloat16",
        "doc_prefix": "search_document: ",
        "query_prefix": "search_query: ",
        "pooling": "late_span_mean",
        "max_positions": 2048,
        "halo_fraction": "1/8",
        "padding_side": "right",
        "normalization": "l2_fp32",
        "output_dtype": "float16",
        "dim": 768,
        "max_batch_windows": 32,
        "max_batch_tokens": 8192,
        "slice_target_windows": 500,
    },
}

CORPORA = (
    "dolphin_alex",
    "dolphin_morgan",
    "dolphin_riley",
    "musique_dev_full",
    "code_sutra_tools",
    "code_lsr_experiments",
    "icici_full",
)

ENCODERS = ("bge_isolated", "nomic_isolated", "nomic_late")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path: Path) -> str:
    with checked(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def json_sha256(obj) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(raw).hexdigest()


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent, prefix=".tmp_", suffix=".json", delete=False
    ) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def read_json(path: Path) -> dict:
    return json.loads(checked(path).read_text(encoding="utf-8-sig"))


def check_ram_guard() -> None:
    if psutil.virtual_memory().used >= RAM_HARD_LIMIT:
        raise MemoryError(f"Host RAM hard guard reached: {psutil.virtual_memory().used / 1e9:.2f} GB >= 57.5 GB")


def local_model_path(model_key: str) -> Path:
    spec = MODEL_SPECS[model_key]
    return checked(HUB / ("models--" + spec["repo"].replace("/", "--")) / "snapshots" / spec["revision"])


def runtime_versions() -> dict:
    pkgs = ("numpy", "torch", "transformers", "tokenizers", "psutil")
    out = {"python": sys.version.split()[0]}
    for pkg in pkgs:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


# ---------------------------------------------------------------------------
# Corpus loaders (full corpora, strictly obeying allowed/checked/KEY_MATERIAL)
# ---------------------------------------------------------------------------

def iter_dolphin_docs(persona: str):
    corpus = next(dolphin(DOLPHIN_ROOT, (persona,)))
    for doc in corpus.documents.values():
        if KEY_MATERIAL.search(doc.text):
            raise ValueError(f"Private material detected in dolphin/{persona}/{doc.id}")
        yield doc


def iter_musique_dev_docs():
    matches = sorted((HUB / "datasets--voidful--MuSiQue/snapshots").glob("*/musique_ans_v1.0_dev.jsonl"))
    if not matches:
        raise FileNotFoundError("MuSiQue dev snapshot not found in HF hub cache")
    path = checked(matches[0])
    if file_sha256(path) != MUSIQUE_DEV_SHA256:
        raise ValueError(f"Unexpected MuSiQue dev snapshot sha256: {path}")
    seen = set()
    for row in json_lines(path):
        paragraphs = {p["idx"]: p for p in row["paragraphs"]}
        if len(paragraphs) != len(row["paragraphs"]):
            raise ValueError(f"{row['id']}: duplicate paragraph index")
        for p in paragraphs.values():
            body = p["paragraph_text"]
            title = p["title"]
            key = sha256((title + "\n" + body).encode("utf-8")).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            if not body.strip() or KEY_MATERIAL.search(body):
                continue
            yield Document(key, body, f"{path.name}#{row['id']}/paragraphs/{p['idx']}/paragraph_text", title)


def iter_codebase_docs(repo: Path, subdir: str):
    root = checked(repo / subdir, repo)
    tracked = subprocess.check_output(["git", "-C", str(repo), "ls-files", subdir], text=True).splitlines()
    for rel_repo in sorted(tracked):
        rel_repo = rel_repo.strip()
        if not rel_repo:
            continue
        path = repo / rel_repo
        if not allowed(path) or not path.is_file():
            continue
        try:
            resolved = checked(path, root)
        except ValueError:
            continue
        try:
            body = resolved.read_bytes().decode("utf-8-sig")
        except UnicodeError:
            continue
        if not body.strip() or KEY_MATERIAL.search(body):
            continue
        rel = resolved.relative_to(root).as_posix()
        yield Document(rel, body, rel, resolved.stem)


def iter_icici_full_docs():
    manifest_path = checked(ICICI_ROOT / "manifest.jsonl", ICICI_ROOT)
    rows = sorted(json_lines(manifest_path), key=lambda r: r["doc_id"])
    seen_ids = set()
    for row in rows:
        doc_id = row["doc_id"]
        if doc_id in seen_ids:
            raise ValueError(f"Duplicate ICICI doc_id: {doc_id}")
        seen_ids.add(doc_id)
        if not row.get("text_path") or not allowed(ICICI_ROOT / row["text_path"]):
            continue
        try:
            doc = icici_document(ICICI_ROOT, row)
        except (FileNotFoundError, UnicodeError):
            continue
        if not doc.text.strip() or KEY_MATERIAL.search(doc.text):
            continue
        yield doc


def corpus_spec(name: str):
    if name.startswith("dolphin_"):
        persona = name.split("_", 1)[1]
        return dict(
            source_root=str(DOLPHIN_ROOT),
            git_head=None,
            turn=True,
            unitizer="schema.evidence_units(turn=True)",
            loader=lambda: iter_dolphin_docs(persona),
        )
    if name == "musique_dev_full":
        matches = sorted((HUB / "datasets--voidful--MuSiQue/snapshots").glob("*/musique_ans_v1.0_dev.jsonl"))
        return dict(
            source_root=str(matches[0]) if matches else "",
            git_head=None,
            turn=False,
            unitizer="schema.evidence_units(turn=False)",
            loader=iter_musique_dev_docs,
        )
    if name == "code_sutra_tools":
        head = subprocess.check_output(["git", "-C", str(SUTRA_REPO), "rev-parse", "HEAD"], text=True).strip()
        return dict(
            source_root=str(SUTRA_REPO / "astra/tools"),
            git_head=head,
            turn=False,
            unitizer="schema.evidence_units(turn=False)",
            loader=lambda: iter_codebase_docs(SUTRA_REPO, "astra/tools"),
        )
    if name == "code_lsr_experiments":
        head = subprocess.check_output(["git", "-C", str(LSR_REPO), "rev-parse", "HEAD"], text=True).strip()
        return dict(
            source_root=str(LSR_REPO / "experiments"),
            git_head=head,
            turn=False,
            unitizer="schema.evidence_units(turn=False)",
            loader=lambda: iter_codebase_docs(LSR_REPO, "experiments"),
        )
    if name == "icici_full":
        return dict(
            source_root=str(ICICI_ROOT),
            git_head=None,
            turn=False,
            unitizer="schema.evidence_units(turn=False)",
            loader=iter_icici_full_docs,
        )
    raise ValueError(f"Unknown corpus: {name}")


# ---------------------------------------------------------------------------
# Staging: immutable corpus snapshot + exact span roster + fast binary index
# ---------------------------------------------------------------------------

def stage_corpus(name: str, *, force: bool = False) -> dict:
    cdir = ENC_FULL / name
    meta_path = cdir / "meta.json"
    if meta_path.exists() and not force:
        meta = read_json(meta_path)
        for key, fn in (
            ("docs_bin_sha256", "docs.bin"),
            ("docs_jsonl_sha256", "docs.jsonl"),
            ("roster_sha256", "roster.jsonl"),
            ("unit_index_sha256", "unit_index.npz"),
        ):
            if file_sha256(cdir / fn) != meta[key]:
                raise ValueError(f"{name}: staged artifact hash mismatch for {fn}")
        print(f"[stage] {name}: verified existing ({meta['documents']} docs, {meta['units']} units, roster={meta['roster_sha256'][:12]})", flush=True)
        return meta

    spec = corpus_spec(name)
    cdir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    docs_bin_tmp = cdir / ".tmp_docs.bin"
    docs_jsonl_tmp = cdir / ".tmp_docs.jsonl"
    roster_tmp = cdir / ".tmp_roster.jsonl"
    index_tmp = cdir / ".tmp_unit_index.npz"

    doc_blob_offsets = [0]
    doc_unit_offsets = [0]
    u_doc_idx = []
    u_start = []
    u_end = []
    u_start_byte = []
    u_end_byte = []

    docs_bin_hasher = sha256()
    docs_jsonl_hasher = sha256()
    roster_hasher = sha256()

    doc_count = 0
    unit_count = 0
    blob_pos = 0
    seen_doc_ids = set()

    try:
        with (
            docs_bin_tmp.open("wb") as f_bin,
            docs_jsonl_tmp.open("wb") as f_docs,
            roster_tmp.open("wb") as f_roster,
        ):
            for doc in spec["loader"]():
                check_ram_guard()
                if doc.id in seen_doc_ids:
                    raise ValueError(f"{name}: duplicate doc_id {doc.id}")
                units = list(evidence_units(doc, turn=spec["turn"]))
                if not units:
                    continue
                seen_doc_ids.add(doc.id)
                doc_bytes = doc.text.encode("utf-8")
                doc_sha = sha256(doc_bytes).hexdigest()
                blob_start = blob_pos
                blob_end = blob_start + len(doc_bytes)
                f_bin.write(doc_bytes)
                docs_bin_hasher.update(doc_bytes)
                blob_pos = blob_end

                doc_row = {
                    "doc_idx": doc_count,
                    "doc_id": doc.id,
                    "source": doc.source,
                    "title": doc.title,
                    "blob_start": blob_start,
                    "blob_end": blob_end,
                    "bytes": len(doc_bytes),
                    "sha256": doc_sha,
                    "unit_start": unit_count,
                    "unit_end": unit_count + len(units),
                }
                dline = (json.dumps(doc_row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                f_docs.write(dline)
                docs_jsonl_hasher.update(dline)

                # O(N) exact UTF-8 byte offset cursor verified against doc_bytes
                cursor_char = 0
                cursor_byte = 0
                text = doc.text
                for u in units:
                    if u.start < cursor_char:
                        # Defensive fallback if spans ever overlapped (not possible for evidence_units)
                        start_byte = len(text[: u.start].encode("utf-8"))
                    else:
                        cursor_byte += len(text[cursor_char : u.start].encode("utf-8"))
                        start_byte = cursor_byte
                    raw = text[u.start : u.end].encode("utf-8")
                    end_byte = start_byte + len(raw)
                    cursor_char = u.end
                    cursor_byte = end_byte

                    if text[u.start : u.end] != u.text or doc_bytes[start_byte:end_byte] != raw:
                        raise ValueError(f"{name}: exact span verification failed on {u.id}")
                    span_sha = sha256(raw).hexdigest()
                    urow = {
                        "idx": unit_count,
                        "id": u.id,
                        "doc_idx": doc_count,
                        "document_id": u.document_id,
                        "source": u.source,
                        "start": u.start,
                        "end": u.end,
                        "start_byte": start_byte,
                        "end_byte": end_byte,
                        "span_sha256": span_sha,
                    }
                    rline = (json.dumps(urow, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                    f_roster.write(rline)
                    roster_hasher.update(rline)

                    u_doc_idx.append(doc_count)
                    u_start.append(u.start)
                    u_end.append(u.end)
                    u_start_byte.append(start_byte)
                    u_end_byte.append(end_byte)
                    unit_count += 1

                doc_count += 1
                doc_blob_offsets.append(blob_pos)
                doc_unit_offsets.append(unit_count)
                if doc_count % 4000 == 0:
                    print(f"[stage] {name}: {doc_count} docs, {unit_count} units ({time.monotonic() - started:.1f}s)", flush=True)

        with index_tmp.open("wb") as f_idx:
            np.savez(
                f_idx,
                doc_idx=np.asarray(u_doc_idx, dtype=np.int32),
                start=np.asarray(u_start, dtype=np.int32),
                end=np.asarray(u_end, dtype=np.int32),
                start_byte=np.asarray(u_start_byte, dtype=np.int32),
                end_byte=np.asarray(u_end_byte, dtype=np.int32),
                doc_unit_offsets=np.asarray(doc_unit_offsets, dtype=np.int32),
                doc_blob_offsets=np.asarray(doc_blob_offsets, dtype=np.int64),
            )
        index_sha = file_sha256(index_tmp)

        docs_bin_tmp.replace(cdir / "docs.bin")
        docs_jsonl_tmp.replace(cdir / "docs.jsonl")
        roster_tmp.replace(cdir / "roster.jsonl")
        index_tmp.replace(cdir / "unit_index.npz")

        meta = {
            "corpus": name,
            "source_root": spec["source_root"],
            "git_head": spec["git_head"],
            "unitizer": spec["unitizer"],
            "documents": doc_count,
            "units": unit_count,
            "total_bytes": blob_pos,
            "docs_bin_sha256": docs_bin_hasher.hexdigest(),
            "docs_jsonl_sha256": docs_jsonl_hasher.hexdigest(),
            "roster_sha256": roster_hasher.hexdigest(),
            "unit_index_sha256": index_sha,
            "stage_wall_s": round(time.monotonic() - started, 3),
            "created_utc": utc_now(),
        }
        atomic_write_json(meta_path, meta)
        print(
            f"[stage] {name}: DONE {doc_count} docs, {unit_count} units, {blob_pos / 1e6:.2f} MB "
            f"in {meta['stage_wall_s']:.2f}s roster={meta['roster_sha256'][:12]}",
            flush=True,
        )
        return meta
    finally:
        for p in (docs_bin_tmp, docs_jsonl_tmp, roster_tmp, index_tmp):
            p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Fast staged corpus reader (O(1) byte slices, low RAM)
# ---------------------------------------------------------------------------

class StagedCorpus:
    def __init__(self, name: str):
        self.name = name
        self.dir = ENC_FULL / name
        self.meta = read_json(self.dir / "meta.json")
        # Verify staged hashes before encoding
        for key, fn in (
            ("docs_bin_sha256", "docs.bin"),
            ("unit_index_sha256", "unit_index.npz"),
            ("roster_sha256", "roster.jsonl"),
        ):
            if file_sha256(self.dir / fn) != self.meta[key]:
                raise ValueError(f"{name}: staged {fn} sha256 mismatch")
        self.blob = (self.dir / "docs.bin").read_bytes()
        with np.load(self.dir / "unit_index.npz", allow_pickle=False) as idx:
            self.doc_idx = idx["doc_idx"]
            self.start = idx["start"]
            self.end = idx["end"]
            self.start_byte = idx["start_byte"]
            self.end_byte = idx["end_byte"]
            self.doc_unit_offsets = idx["doc_unit_offsets"]
            self.doc_blob_offsets = idx["doc_blob_offsets"]
        if len(self.doc_idx) != self.meta["units"] or len(self.doc_unit_offsets) != self.meta["documents"] + 1:
            raise ValueError(f"{name}: unit_index shape mismatch")

    def doc_text(self, d: int) -> str:
        lo = int(self.doc_blob_offsets[d])
        hi = int(self.doc_blob_offsets[d + 1])
        return self.blob[lo:hi].decode("utf-8")

    def unit_texts(self, u_lo: int, u_hi: int) -> list[str]:
        blob = self.blob
        doc_idx = self.doc_idx
        doc_blob = self.doc_blob_offsets
        sb = self.start_byte
        eb = self.end_byte
        out = []
        for u in range(u_lo, u_hi):
            base = int(doc_blob[int(doc_idx[u])])
            out.append(blob[base + int(sb[u]) : base + int(eb[u])].decode("utf-8"))
        return out


# ---------------------------------------------------------------------------
# GPU queue admission & model loading
# ---------------------------------------------------------------------------

def require_main_queue_claim() -> None:
    from astra.tools import gpu_queue

    ancestors = {p.pid for p in psutil.Process().parents()} | {os.getpid()}
    if not os.environ.get("ASTRA_QUEUE_OUTCOME") or not any(
        row and row["worker"] == "main" and row.get("child_pid") in ancestors
        for row in gpu_queue.claim_rows()
    ):
        raise RuntimeError("GPU precompute requires an active gpu_queue --worker main claim")


def load_encoder_model(model_key: str):
    import torch
    from transformers import AutoModel, AutoTokenizer

    spec = MODEL_SPECS[model_key]
    path = local_model_path(model_key)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tok.padding_side = "right"
    kwargs = {}
    if spec["code_revision"]:
        kwargs.update(trust_remote_code=True, code_revision=spec["code_revision"])
    model = AutoModel.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16, **kwargs)
    model = model.to("cuda").eval()
    # Native-size canary (including full late window length for nomic)
    if not tok.is_fast or model.config.max_position_embeddings < spec["max_positions"]:
        raise ValueError(f"{model_key}: fast tokenizer or max_position_embeddings unavailable")
    seed = tok("test", add_special_tokens=False)["input_ids"][0]
    with torch.inference_mode():
        for length in (32, spec["max_positions"]):
            sample = torch.tensor([[tok.cls_token_id] + [seed] * (length - 2) + [tok.sep_token_id]], device="cuda")
            hidden = model(input_ids=sample, attention_mask=torch.ones_like(sample)).last_hidden_state
            if hidden.shape != (1, length, spec["dim"]) or not bool(torch.isfinite(hidden).all()):
                raise ValueError(f"{model_key}: canary failed at length={length}")
            del hidden
    return tok, model


def mean_pool(values, mask):
    mask = mask.reshape(*mask.shape, *([1] * (values.ndim - mask.ndim))).float()
    return (values.float() * mask).sum(1) / mask.sum(1).clamp_min(1)


def l2_normalize(x):
    import torch
    return torch.nn.functional.normalize(x.float(), dim=-1)


# ---------------------------------------------------------------------------
# Resumable bank encoding (isolated and late)
# ---------------------------------------------------------------------------

def close_memmap(mm) -> None:
    if mm is None:
        return
    try:
        mm.flush()
    except Exception:
        pass
    backing = getattr(mm, "_mmap", None)
    if backing is not None:
        backing.close()


def open_or_create_part(part_path: Path, shape: tuple[int, int], resume: bool):
    part_path.parent.mkdir(parents=True, exist_ok=True)
    if resume:
        if not part_path.exists():
            raise FileNotFoundError(f"Resume requested by progress.json, but {part_path} is missing")
        mm = np.lib.format.open_memmap(part_path, mode="r+")
        if mm.shape != shape or mm.dtype != np.float16:
            close_memmap(mm)
            raise ValueError(f"Corrupt partial memmap {part_path}: shape={mm.shape}, dtype={mm.dtype}")
        return mm
    return np.lib.format.open_memmap(part_path, mode="w+", dtype=np.float16, shape=shape)


def verify_and_finalize_bank(
    corpus_meta: dict,
    encoder: str,
    bank_dir: Path,
    part_path: Path,
    progress: dict,
) -> dict:
    n_units = corpus_meta["units"]
    dim = ENCODER_SETTINGS[encoder]["dim"]
    mm = np.lib.format.open_memmap(part_path, mode="r")
    try:
        if mm.shape != (n_units, dim) or mm.dtype != np.float16:
            raise ValueError(f"Final array shape/dtype mismatch: {mm.shape} {mm.dtype}")
        # Streaming verification in 250K-row chunks (<800 MB peak RAM)
        step = 250000
        min_norm = float("inf")
        max_norm = 0.0
        for lo in range(0, n_units, step):
            check_ram_guard()
            hi = min(n_units, lo + step)
            block = np.asarray(mm[lo:hi], dtype=np.float32)
            if not np.isfinite(block).all():
                raise ValueError(f"Non-finite values found in rows {lo}:{hi}")
            norms = np.linalg.norm(block, axis=1)
            lo_n, hi_n = float(norms.min()), float(norms.max())
            if lo_n < 0.99 or hi_n > 1.01:
                raise ValueError(f"Invalid vector norms in rows {lo}:{hi}: [{lo_n:.5f}, {hi_n:.5f}]")
            min_norm = min(min_norm, lo_n)
            max_norm = max(max_norm, hi_n)
    finally:
        close_memmap(mm)
        del mm
        gc.collect()

    array_sha = file_sha256(part_path)
    array_bytes = part_path.stat().st_size
    final_path = bank_dir / "vectors.npy"
    part_path.replace(final_path)

    total_wall = float(progress["encode_wall_s"])
    attended = int(progress["attended_tokens"])
    meta = {
        "status": "complete",
        "corpus": corpus_meta["corpus"],
        "encoder": encoder,
        "documents": corpus_meta["documents"],
        "units": n_units,
        "roster_sha256": corpus_meta["roster_sha256"],
        "docs_bin_sha256": corpus_meta["docs_bin_sha256"],
        "settings": ENCODER_SETTINGS[encoder],
        "settings_sha256": json_sha256(ENCODER_SETTINGS[encoder]),
        "array_path": str(final_path.as_posix()),
        "array_sha256": array_sha,
        "array_shape": [n_units, dim],
        "array_dtype": "float16",
        "array_bytes": array_bytes,
        "norm_range": [round(min_norm, 6), round(max_norm, 6)],
        "throughput": {
            "units_per_s": round(n_units / max(total_wall, 1e-6), 2),
            "tokens_per_s": round(attended / max(total_wall, 1e-6), 2),
            "encode_wall_s": round(total_wall, 3),
            "attended_tokens": attended,
            "at_token_limit": int(progress.get("at_token_limit", 0)),
            "late_windows": int(progress.get("late_windows", 0)),
            "windowed_documents": int(progress.get("windowed_documents", 0)),
            "source_tokens": int(progress.get("source_tokens", 0)),
            "units_over_isolated_cap": int(progress.get("units_over_isolated_cap", 0)),
            "peak_allocated_bytes": int(progress.get("peak_allocated_bytes", 0)),
            "peak_reserved_bytes": int(progress.get("peak_reserved_bytes", 0)),
            "chunk_count": len(progress.get("chunks", [])),
            "training_tokens": 0,
        },
        "chunks": progress.get("chunks", []),
        "runtime": runtime_versions(),
        "completed_utc": utc_now(),
    }
    atomic_write_json(bank_dir / "meta.json", meta)
    (bank_dir / "progress.json").unlink(missing_ok=True)
    return meta


def encode_isolated_slice(tok, model, settings: dict, texts: list[str], thermal_pace, deadline: float | None = None):
    import torch

    prefix = settings["doc_prefix"]
    max_len = settings["max_length"]
    max_bs = settings["max_batch_size"]
    max_toks = settings["max_batch_tokens"]
    pooling = settings["pooling"]
    dim = settings["dim"]

    n = len(texts)
    out = np.empty((n, dim), dtype=np.float16)
    attended = 0
    at_limit = 0
    done = 0
    t0 = time.monotonic()

    # Tokenize in 8192-unit blocks, sort each block by exact token length for minimal padding waste.
    # Check deadline between every micro-block (~1.5s BGE, ~25s Nomic) so --max-seconds is tightly honored.
    micro = 8192
    with torch.inference_mode():
        for m_lo in range(0, n, micro):
            if done > 0 and deadline is not None and time.monotonic() >= deadline:
                break
            check_ram_guard()
            m_hi = min(n, m_lo + micro)
            raw_texts = [prefix + texts[i] for i in range(m_lo, m_hi)] if prefix else texts[m_lo:m_hi]
            enc = tok(raw_texts, padding=False, truncation=True, max_length=max_len, verbose=False)
            id_lists = enc["input_ids"]
            mask_lists = enc["attention_mask"]
            type_lists = enc.get("token_type_ids")
            order = sorted(range(len(id_lists)), key=lambda k: (len(id_lists[k]), k))
            pos = 0
            while pos < len(order):
                check_ram_guard()
                count = 1
                while pos + count < len(order) and count < max_bs:
                    next_len = len(id_lists[order[pos + count]])
                    if (count + 1) * next_len > max_toks:
                        break
                    count += 1
                batch_k = order[pos : pos + count]
                pad_input = {
                    "input_ids": [id_lists[k] for k in batch_k],
                    "attention_mask": [mask_lists[k] for k in batch_k],
                }
                if type_lists is not None:
                    pad_input["token_type_ids"] = [type_lists[k] for k in batch_k]
                features = tok.pad(pad_input, padding=True, return_tensors="pt").to("cuda")
                mask = features["attention_mask"]
                lengths = mask.sum(dim=1)
                attended += int(lengths.sum())
                at_limit += int((lengths == max_len).sum())
                hidden = model(**features).last_hidden_state
                pooled = hidden[:, 0] if pooling == "cls" else mean_pool(hidden, mask)
                vecs = l2_normalize(pooled).to(torch.float16).cpu().numpy()
                for row_idx, k in enumerate(batch_k):
                    out[m_lo + k] = vecs[row_idx]
                thermal_pace(target_c=82, sync_cuda=False)
                pos += count
            done = m_hi

    return out[:done], {
        "attended_tokens": attended,
        "at_token_limit": at_limit,
        "seconds": time.monotonic() - t0,
        "done_units": done,
    }


def build_late_windows_for_docs(tok, corpus: StagedCorpus, doc_lo: int, doc_hi: int, settings: dict):
    prefix_ids = tok(settings["doc_prefix"], add_special_tokens=False)["input_ids"]
    if tok.num_special_tokens_to_add() != 2 or tok.cls_token_id is None or tok.sep_token_id is None:
        raise ValueError("Unexpected special token layout for late chunking")
    max_pos = settings["max_positions"]
    usable = max_pos - len(prefix_ids) - 2
    halo = usable // 8
    core = usable - 2 * halo

    u_lo = int(corpus.doc_unit_offsets[doc_lo])
    u_hi = int(corpus.doc_unit_offsets[doc_hi])
    n_local = u_hi - u_lo
    coverage = np.zeros(n_local, dtype=np.int32)
    scheduled = []
    stats = Counter()

    for d in range(doc_lo, doc_hi):
        check_ram_guard()
        text = corpus.doc_text(d)
        du_lo = int(corpus.doc_unit_offsets[d])
        du_hi = int(corpus.doc_unit_offsets[d + 1])
        if du_lo == du_hi:
            continue
        encoded = tok(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        tokens, offsets = encoded["input_ids"], encoded["offset_mapping"]
        if not offsets:
            raise ValueError(f"{corpus.name} doc {d}: empty token output")
        starts, ends = zip(*offsets, strict=True)
        # Fast O(T) monotonicity check
        if any(starts[j] > starts[j + 1] or ends[j] > ends[j + 1] for j in range(len(starts) - 1)):
            raise ValueError(f"{corpus.name} doc {d}: nonmonotonic tokenizer offsets")
        core_size = len(tokens) if len(tokens) <= usable else core
        stats["documents"] += 1
        stats["windowed_documents"] += int(len(tokens) > usable)
        stats["source_tokens"] += len(tokens)
        pieces = defaultdict(list)
        for u in range(du_lo, du_hi):
            local_i = u - u_lo
            ustart = int(corpus.start[u])
            uend = int(corpus.end[u])
            a = bisect_right(ends, ustart)
            b = bisect_left(starts, uend)
            if a >= b or starts[a] < ustart or ends[b - 1] > uend:
                raise ValueError(
                    f"{corpus.name} doc {d} unit {u}: empty or crossed tokenizer boundary "
                    f"(span=[{ustart},{uend}), a={a}, b={b})"
                )
            coverage[local_i] = b - a
            stats["units_over_isolated_cap"] += int(b - a + len(prefix_ids) + 2 > 256)
            for st in range(a // core_size * core_size, b, core_size):
                pieces[st].append((local_i, max(a, st), min(b, st + core_size)))
        for st, spans in pieces.items():
            lo = max(st - halo, 0)
            hi = min(len(tokens), st + core_size + halo)
            ids = [tok.cls_token_id, *prefix_ids, *tokens[lo:hi], tok.sep_token_id]
            if len(ids) > max_pos:
                raise ValueError("Window exceeds encoder position allowance")
            shift = len(prefix_ids) + 1 - lo
            scheduled.append((ids, [(i, a + shift, b + shift) for i, a, b in spans]))
            stats["attended_tokens"] += len(ids)

    if not (coverage > 0).all():
        raise ValueError("Missing units in scheduled late token states")
    stats["late_windows"] = len(scheduled)
    scheduled.sort(key=lambda job: len(job[0]))
    return u_lo, u_hi, scheduled, coverage, stats


def encode_late_windows(tok, model, settings: dict, windows, coverage, thermal_pace):
    import torch

    dim = settings["dim"]
    max_bw = settings["max_batch_windows"]
    max_toks = settings["max_batch_tokens"]
    totals = np.zeros((len(coverage), dim), dtype=np.float32)
    seen = np.zeros_like(coverage)
    offset = 0
    t0 = time.monotonic()

    with torch.inference_mode():
        while offset < len(windows):
            check_ram_guard()
            length = len(windows[offset][0])
            count = min(max_bw, max(1, max_toks // length))
            count = min(count, len(windows) - offset)
            while count > 1 and count * len(windows[offset + count - 1][0]) > max_toks:
                count -= 1
            batch = windows[offset : offset + count]
            features = tok.pad({"input_ids": [ids for ids, _ in batch]}, padding=True, return_tensors="pt").to("cuda")
            hidden = model(**features).last_hidden_state
            if hidden.shape != (*features["input_ids"].shape, dim):
                raise ValueError("Encoder failed to emit one hidden state per token")
            scan = torch.nn.functional.pad(hidden.float().cumsum(1), (0, 0, 1, 0))
            batch_row, unit_ids, left, right = zip(
                *((row, i, a, b) for row, (_, spans) in enumerate(batch) for i, a, b in spans),
                strict=True,
            )
            ix, a, b = torch.tensor((batch_row, left, right), device="cuda").unbind(0)
            np.add.at(totals, list(unit_ids), (scan[ix, b] - scan[ix, a]).cpu().numpy())
            np.add.at(seen, list(unit_ids), np.subtract(right, left))
            thermal_pace(target_c=82, sync_cuda=False)
            offset += count

    if not np.array_equal(seen, coverage):
        raise ValueError("Missing or duplicate contextual tokens at late pooling")
    means = totals / seen[:, None].astype(np.float32)
    norms = np.linalg.norm(means, axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Invalid late pooled vector norm")
    out = (means / norms).astype(np.float16)
    return out, time.monotonic() - t0


def encode_bank_chunk(
    corpus: StagedCorpus,
    encoder: str,
    tok,
    model,
    deadline: float,
    step_label: str,
    thermal_pace,
) -> tuple[str, dict]:
    import torch

    settings = ENCODER_SETTINGS[encoder]
    settings_sha = json_sha256(settings)
    bank_dir = ENC_FULL / corpus.name / encoder
    meta_path = bank_dir / "meta.json"
    part_path = bank_dir / "vectors.npy.part"
    prog_path = bank_dir / "progress.json"

    if meta_path.exists():
        meta = read_json(meta_path)
        if (
            meta.get("status") == "complete"
            and meta.get("roster_sha256") == corpus.meta["roster_sha256"]
            and meta.get("settings_sha256") == settings_sha
            and (bank_dir / "vectors.npy").exists()
        ):
            print(f"[encode] {corpus.name}/{encoder}: already complete, skipping", flush=True)
            return "cached", meta

    n_units = corpus.meta["units"]
    n_docs = corpus.meta["documents"]
    dim = settings["dim"]

    if prog_path.exists():
        progress = read_json(prog_path)
        if (
            progress.get("roster_sha256") != corpus.meta["roster_sha256"]
            or progress.get("settings_sha256") != settings_sha
        ):
            raise ValueError(f"{corpus.name}/{encoder}: progress.json mismatches current roster or settings")
        resume = True
    else:
        progress = {
            "corpus": corpus.name,
            "encoder": encoder,
            "roster_sha256": corpus.meta["roster_sha256"],
            "settings_sha256": settings_sha,
            "next_unit": 0,
            "next_doc": 0,
            "total_units": n_units,
            "total_docs": n_docs,
            "encode_wall_s": 0.0,
            "attended_tokens": 0,
            "at_token_limit": 0,
            "late_windows": 0,
            "windowed_documents": 0,
            "source_tokens": 0,
            "units_over_isolated_cap": 0,
            "peak_allocated_bytes": 0,
            "peak_reserved_bytes": 0,
            "chunks": [],
        }
        resume = False

    mm = open_or_create_part(part_path, (n_units, dim), resume=resume)
    chunk_started = time.monotonic()
    chunk_units_start = progress["next_unit"]
    chunk_tokens = 0
    chunk_windows = 0
    torch.cuda.reset_peak_memory_stats()

    try:
        if settings["mode"] == "isolated":
            slice_units = settings["slice_units"]
            while progress["next_unit"] < n_units:
                if progress["next_unit"] > chunk_units_start and time.monotonic() >= deadline:
                    break
                u_lo = progress["next_unit"]
                u_hi = min(n_units, u_lo + slice_units)
                texts = corpus.unit_texts(u_lo, u_hi)
                vecs, stats = encode_isolated_slice(tok, model, settings, texts, thermal_pace, deadline=deadline)
                u_done_hi = u_lo + stats["done_units"]
                mm[u_lo:u_done_hi] = vecs
                mm.flush()
                progress["next_unit"] = u_done_hi
                progress["encode_wall_s"] += stats["seconds"]
                progress["attended_tokens"] += stats["attended_tokens"]
                progress["at_token_limit"] += stats["at_token_limit"]
                progress["peak_allocated_bytes"] = max(
                    progress["peak_allocated_bytes"], int(torch.cuda.max_memory_allocated())
                )
                progress["peak_reserved_bytes"] = max(
                    progress["peak_reserved_bytes"], int(torch.cuda.max_memory_reserved())
                )
                chunk_tokens += stats["attended_tokens"]
                atomic_write_json(prog_path, progress)
                rate = stats["done_units"] / max(stats["seconds"], 1e-6)
                print(
                    f"[encode] {corpus.name}/{encoder}: units {u_lo}..{u_done_hi}/{n_units} "
                    f"({100.0 * u_done_hi / n_units:.1f}%) {stats['seconds']:.1f}s ({rate:.0f} u/s)",
                    flush=True,
                )
                if u_done_hi < u_hi:
                    break
        else:
            # Late chunking: slice by whole documents so every unit's windows lie strictly within one slice.
            # Cap slice window budget at 250 (~45-60s) so --max-seconds is tightly honored without changing settings_sha256.
            target_bytes = min(int(settings["slice_target_windows"]), 250) * 5000
            max_slice_units = 75000
            while progress["next_doc"] < n_docs:
                if progress["next_unit"] > chunk_units_start and time.monotonic() >= deadline:
                    break
                d_lo = progress["next_doc"]
                d_hi = d_lo
                acc_bytes = 0
                acc_units = 0
                while d_hi < n_docs:
                    d_bytes = int(corpus.doc_blob_offsets[d_hi + 1] - corpus.doc_blob_offsets[d_hi])
                    d_units = int(corpus.doc_unit_offsets[d_hi + 1] - corpus.doc_unit_offsets[d_hi])
                    if d_hi > d_lo and (acc_bytes + d_bytes > target_bytes or acc_units + d_units > max_slice_units):
                        break
                    acc_bytes += d_bytes
                    acc_units += d_units
                    d_hi += 1

                t_slice = time.monotonic()
                u_lo, u_hi, windows, coverage, wstats = build_late_windows_for_docs(tok, corpus, d_lo, d_hi, settings)
                if u_lo != progress["next_unit"]:
                    raise ValueError(f"Unit offset drift: expected {progress['next_unit']}, got {u_lo}")
                vecs, gpu_s = encode_late_windows(tok, model, settings, windows, coverage, thermal_pace)
                slice_wall = time.monotonic() - t_slice
                mm[u_lo:u_hi] = vecs
                mm.flush()
                progress["next_doc"] = d_hi
                progress["next_unit"] = u_hi
                progress["encode_wall_s"] += slice_wall
                progress["attended_tokens"] += int(wstats["attended_tokens"])
                progress["late_windows"] += int(wstats["late_windows"])
                progress["windowed_documents"] += int(wstats["windowed_documents"])
                progress["source_tokens"] += int(wstats["source_tokens"])
                progress["units_over_isolated_cap"] += int(wstats["units_over_isolated_cap"])
                progress["peak_allocated_bytes"] = max(
                    progress["peak_allocated_bytes"], int(torch.cuda.max_memory_allocated())
                )
                progress["peak_reserved_bytes"] = max(
                    progress["peak_reserved_bytes"], int(torch.cuda.max_memory_reserved())
                )
                chunk_tokens += int(wstats["attended_tokens"])
                chunk_windows += int(wstats["late_windows"])
                atomic_write_json(prog_path, progress)
                rate = (u_hi - u_lo) / max(slice_wall, 1e-6)
                print(
                    f"[encode] {corpus.name}/{encoder}: docs {d_lo}..{d_hi}/{n_docs} "
                    f"units {u_lo}..{u_hi}/{n_units} ({100.0 * u_hi / n_units:.1f}%) "
                    f"wins={wstats['late_windows']} total={slice_wall:.1f}s gpu={gpu_s:.1f}s ({rate:.0f} u/s)",
                    flush=True,
                )
    finally:
        close_memmap(mm)
        del mm
        gc.collect()

    chunk_elapsed = time.monotonic() - chunk_started
    done_units = progress["next_unit"] - chunk_units_start
    if done_units > 0:
        progress["chunks"].append(
            {
                "step": step_label,
                "units_encoded": done_units,
                "unit_range": [chunk_units_start, progress["next_unit"]],
                "attended_tokens": chunk_tokens,
                "late_windows": chunk_windows,
                "wall_s": round(chunk_elapsed, 3),
                "units_per_s": round(done_units / max(chunk_elapsed, 1e-6), 2),
                "utc": utc_now(),
            }
        )
        atomic_write_json(prog_path, progress)

    if progress["next_unit"] == n_units and (settings["mode"] == "isolated" or progress["next_doc"] == n_docs):
        meta = verify_and_finalize_bank(corpus.meta, encoder, bank_dir, part_path, progress)
        print(
            f"[encode] {corpus.name}/{encoder}: COMPLETE {n_units} units, "
            f"{meta['throughput']['units_per_s']:.1f} u/s, sha256={meta['array_sha256'][:12]}",
            flush=True,
        )
        return "complete", meta
    return "partial", progress


def run_encode_job(targets: list[tuple[str, str]], max_seconds: float, step_label: str) -> None:
    import torch
    from astra.tools.thermal_guard import thermal_pace

    require_main_queue_claim()
    check_ram_guard()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(VRAM_CAP_BYTES / torch.cuda.get_device_properties(0).total_memory)

    job_start = time.monotonic()
    deadline = job_start + max_seconds
    loaded_model_key = None
    tok = model = None
    loaded_corpus_name = None
    corpus = None
    outcomes = []

    try:
        for corpus_name, encoder in targets:
            if outcomes and time.monotonic() >= deadline:
                break
            bank_dir = ENC_FULL / corpus_name / encoder
            bank_meta = bank_dir / "meta.json"
            corpus_meta_path = ENC_FULL / corpus_name / "meta.json"
            if bank_meta.exists() and corpus_meta_path.exists():
                m = read_json(bank_meta)
                cm = read_json(corpus_meta_path)
                if (
                    m.get("status") == "complete"
                    and m.get("roster_sha256") == cm.get("roster_sha256")
                    and m.get("settings_sha256") == json_sha256(ENCODER_SETTINGS[encoder])
                    and (bank_dir / "vectors.npy").exists()
                ):
                    outcomes.append(f"{corpus_name}/{encoder}=cached")
                    continue

            model_key = ENCODER_SETTINGS[encoder]["model"]
            if loaded_model_key != model_key:
                if model is not None:
                    del model, tok
                    gc.collect()
                    torch.cuda.empty_cache()
                t_load = time.monotonic()
                tok, model = load_encoder_model(model_key)
                loaded_model_key = model_key
                print(f"[encode] loaded {model_key} in {time.monotonic() - t_load:.2f}s", flush=True)

            if loaded_corpus_name != corpus_name:
                if corpus is not None:
                    del corpus
                    gc.collect()
                corpus = StagedCorpus(corpus_name)
                loaded_corpus_name = corpus_name

            status, payload = encode_bank_chunk(corpus, encoder, tok, model, deadline, step_label, thermal_pace)
            if status == "complete":
                outcomes.append(f"{corpus_name}/{encoder}=complete")
            elif status == "cached":
                outcomes.append(f"{corpus_name}/{encoder}=cached")
            else:
                outcomes.append(f"{corpus_name}/{encoder}=partial({payload['next_unit']}/{payload['total_units']})")
                break
    finally:
        if model is not None:
            del model, tok
        if corpus is not None:
            del corpus
        gc.collect()
        torch.cuda.empty_cache()

    rebuild_manifest()
    outcome_line = (
        f"cached {MANIFEST_PATH}"
        if all(x.endswith("=cached") for x in outcomes) and outcomes
        else f"ran {MANIFEST_PATH} | " + ", ".join(outcomes)
    )
    Path(os.environ["ASTRA_QUEUE_OUTCOME"]).write_text(outcome_line[:490] + "\n", encoding="utf-8")
    print(f"[encode] job finished in {time.monotonic() - job_start:.1f}s: {outcome_line}", flush=True)


# ---------------------------------------------------------------------------
# Manifest builder & P1/P10 parity verifier
# ---------------------------------------------------------------------------

def rebuild_manifest() -> dict:
    corpora_info = {}
    banks = []
    for cname in CORPORA:
        cmeta_path = ENC_FULL / cname / "meta.json"
        if cmeta_path.exists():
            corpora_info[cname] = read_json(cmeta_path)
        for enc in ENCODERS:
            bdir = ENC_FULL / cname / enc
            mpath = bdir / "meta.json"
            ppath = bdir / "progress.json"
            if mpath.exists():
                m = read_json(mpath)
                banks.append(
                    {
                        "corpus": cname,
                        "encoder": enc,
                        "status": m["status"],
                        "documents": m["documents"],
                        "units": m["units"],
                        "roster_sha256": m["roster_sha256"],
                        "roster_path": str((ENC_FULL / cname / "roster.jsonl").as_posix()),
                        "array_path": m["array_path"],
                        "array_sha256": m["array_sha256"],
                        "array_shape": m["array_shape"],
                        "array_dtype": m["array_dtype"],
                        "array_bytes": m["array_bytes"],
                        "settings": m["settings"],
                        "throughput": m["throughput"],
                    }
                )
            elif ppath.exists():
                p = read_json(ppath)
                banks.append(
                    {
                        "corpus": cname,
                        "encoder": enc,
                        "status": "in_progress",
                        "documents": p["total_docs"],
                        "units": p["total_units"],
                        "encoded_units": p["next_unit"],
                        "roster_sha256": p["roster_sha256"],
                        "roster_path": str((ENC_FULL / cname / "roster.jsonl").as_posix()),
                        "array_path": str((bdir / "vectors.npy").as_posix()),
                        "array_sha256": None,
                        "settings": ENCODER_SETTINGS[enc],
                    }
                )
    manifest = {
        "schema_version": 1,
        "updated_utc": utc_now(),
        "data_root": str(ENC_FULL.as_posix()),
        "encoders": ENCODER_SETTINGS,
        "corpora": corpora_info,
        "banks": banks,
    }
    atomic_write_json(MANIFEST_PATH, manifest)
    return manifest


def verify_parity() -> dict:
    """Compare enc_full/dolphin_alex against frozen P1 and P10 reference banks."""
    d2_v3 = DATA_ROOT / "probes/space/d2-v3"
    d2_v4 = DATA_ROOT / "probes/space/d2-v4"
    p10_dir = DATA_ROOT / "probes/envelope/8675c302de0f7f25b0a0b4fd881082364e9a9b7a982b3e20bfc75b7f1644260a"

    panel_v3 = read_json(d2_v3 / "dolphin_alex.json")
    panel_v4 = read_json(d2_v4 / "dolphin_alex.json")
    roster_rows = [json.loads(l) for l in (ENC_FULL / "dolphin_alex/roster.jsonl").read_text(encoding="utf-8").splitlines()]
    if [r["id"] for r in roster_rows] != [u["id"] for u in panel_v4["units"]]:
        raise ValueError("dolphin_alex roster IDs do not match d2-v4 panel")

    v3_idx = {u["id"]: i for i, u in enumerate(panel_v3["units"])}
    remap_v3 = [v3_idx[r["id"]] for r in roster_rows]

    def cos_stats(a_path: Path, b_path: Path, remap=None):
        a = np.load(a_path, allow_pickle=False).astype(np.float32)
        b = np.load(b_path, allow_pickle=False).astype(np.float32)
        if remap is not None:
            b = b[remap]
        if a.shape != b.shape:
            raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
        a = a / np.linalg.norm(a, axis=-1, keepdims=True)
        b = b / np.linalg.norm(b, axis=-1, keepdims=True)
        cos = (a * b).sum(axis=-1)
        max_abs = float(np.abs(a - b).max())
        return {
            "rows": int(a.shape[0]),
            "dim": int(a.shape[1]),
            "min_cos": round(float(cos.min()), 6),
            "mean_cos": round(float(cos.mean()), 6),
            "p01_cos": round(float(np.percentile(cos, 1)), 6),
            "max_abs_diff": round(max_abs, 6),
        }

    bge_ptr = Path(read_json(d2_v3 / "pointer-bge-dolphin_alex.json")["path"]) / "doc-cls.npy"
    nomic_ptr = Path(read_json(d2_v3 / "pointer-nomic-dolphin_alex.json")["path"]) / "doc-mean.npy"
    late_ref = p10_dir / "dolphin_alex-nomic-late.npy"

    results = {
        "bge_isolated_vs_p1": cos_stats(ENC_FULL / "dolphin_alex/bge_isolated/vectors.npy", bge_ptr, remap_v3),
        "nomic_isolated_vs_p1": cos_stats(ENC_FULL / "dolphin_alex/nomic_isolated/vectors.npy", nomic_ptr, remap_v3),
        "nomic_late_vs_p10": cos_stats(ENC_FULL / "dolphin_alex/nomic_late/vectors.npy", late_ref, None),
    }
    print(json.dumps(results, indent=2), flush=True)
    for k, v in results.items():
        if v["min_cos"] < 0.999:
            raise ValueError(f"Parity check FAILED on {k}: min_cos={v['min_cos']}")
    return results


# ---------------------------------------------------------------------------
# Queue submission helper (uses gpu_queue.authority_lock and active aof tag)
# ---------------------------------------------------------------------------

def enqueue_job(targets_spec: str, step_label: str, *, max_seconds: int = 720, ram_gb: int = 10, note: str = "") -> str:
    from astra.tools import gpu_queue

    log_dir = ENC_FULL / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    safe_step = "".join(c if c.isalnum() or c in "-_" else "_" for c in step_label)
    log_path = log_dir / f"{safe_step}.queue.log"
    script = str(Path(__file__).resolve())
    cmd = (
        f'[ram_gb={ram_gb}] astra\\tools\\venv_triton\\Scripts\\python.exe -B -u '
        f'"{script}" encode --targets {targets_spec} --max-seconds {max_seconds} --step {step_label} '
        f'> "{log_path}" 2>&1'
    )
    header = (
        f"# --- aof (2026-11-30): LSR full precompute {step_label} "
        f"(submitted 2026-12-01), main, <=5.5 GB VRAM, {ram_gb} GB host RAM, zero SGD"
        + (f" — {note}" if note else "")
        + " ---"
    )
    with gpu_queue.authority_lock():
        qpath = Path(gpu_queue.QUEUE)
        existing = qpath.read_text(encoding="utf-8-sig")
        sep = "\n\n" if existing and not existing.endswith("\n\n") else ""
        with qpath.open("a", encoding="utf-8", newline="\n") as f:
            f.write(f"{sep}{header}\n{cmd}\n")
    print(f"[enqueue] queued {step_label} -> {log_path}", flush=True)
    print(f"[enqueue] cmd: {cmd}", flush=True)
    return cmd


def parse_targets(spec: str) -> list[tuple[str, str]]:
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        corpus_name, encoder = item.split(":", 1)
        if corpus_name not in CORPORA:
            raise ValueError(f"Unknown corpus in target: {corpus_name}")
        if encoder not in ENCODERS:
            raise ValueError(f"Unknown encoder in target: {encoder}")
        out.append((corpus_name, encoder))
    if not out:
        raise ValueError("Empty targets list")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_stage = sub.add_parser("stage")
    p_stage.add_argument("--corpora", default=",".join(CORPORA))
    p_stage.add_argument("--force", action="store_true")

    p_enc = sub.add_parser("encode")
    p_enc.add_argument("--targets", required=True, help="Comma-separated corpus:encoder pairs")
    p_enc.add_argument("--max-seconds", type=float, default=660.0)
    p_enc.add_argument("--step", required=True)

    p_enq = sub.add_parser("enqueue")
    p_enq.add_argument("--targets", required=True)
    p_enq.add_argument("--step", required=True)
    p_enq.add_argument("--max-seconds", type=int, default=660)
    p_enq.add_argument("--ram-gb", type=int, default=10)
    p_enq.add_argument("--note", default="")

    sub.add_parser("manifest")
    sub.add_parser("parity")

    args = parser.parse_args()
    if args.cmd == "stage":
        for name in [c.strip() for c in args.corpora.split(",") if c.strip()]:
            stage_corpus(name, force=args.force)
        rebuild_manifest()
    elif args.cmd == "encode":
        run_encode_job(parse_targets(args.targets), args.max_seconds, args.step)
    elif args.cmd == "enqueue":
        parse_targets(args.targets)  # validate before writing to queue.txt
        enqueue_job(args.targets, args.step, max_seconds=args.max_seconds, ram_gb=args.ram_gb, note=args.note)
    elif args.cmd == "manifest":
        m = rebuild_manifest()
        print(f"Manifest written: {len(m['corpora'])} corpora, {len(m['banks'])} banks", flush=True)
    elif args.cmd == "parity":
        verify_parity()


if __name__ == "__main__":
    main()
