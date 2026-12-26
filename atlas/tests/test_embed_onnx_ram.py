"""Encoder choice for a living index, and the ONNX session's memory and vector-reuse behaviour on CPU."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import pytest

from atlas import embed
from atlas.embed import HashingEncoder, _encoder_fingerprint, make_bge_onnx_encoder, resolve_living_encoder_spec
from atlas.engine import Atlas
from atlas.snapshot import AtlasSnapshot

REPO = Path(__file__).resolve().parents[2]
HASH_INDEX = {"encoder_id": HashingEncoder(dim=64, seed=7).model_id, "dim": 64}


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A home folder without any model."""
    for name in (embed.BGE_ONNX_ENV, "HF_HOME", "HF_HUB_CACHE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(embed, "_BGE_CHECKS", {})
    return tmp_path


@pytest.fixture
def loads(monkeypatch):
    """Stands in for loading a model: any file whose header looks right works. Lists what was loaded."""
    seen = []
    monkeypatch.setattr(embed, "_why_unusable", lambda model: seen.append(model) or "")
    return seen


def install(home, model=b"\x08\x08 model", tokenizer=b'{"model": {}}'):
    path = home / ".cache/atlas/bge_small_int8/model.onnx"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(model)
    (path.parent / "tokenizer.json").write_bytes(tokenizer)
    return path


# --- which encoder ---------------------------------------------------------------------------

def test_a_local_model_counts_only_with_a_usable_tokenizer(home, monkeypatch, loads):
    assert not embed.has_local_bge_onnx()
    path = install(home)
    assert embed.has_local_bge_onnx()
    for broken in ({"model": b""}, {"model": b"version https://git-lfs"}, {"tokenizer": b"{"}, {"tokenizer": b"{}"}):
        install(home, **broken)
        assert not embed.has_local_bge_onnx(), broken
    install(home)
    (path.parent / "tokenizer.json").unlink()
    assert not embed.has_local_bge_onnx()
    install(home)
    monkeypatch.setenv(embed.BGE_ONNX_ENV, str(home / "missing.onnx"))  # a named model is never replaced by another
    assert not embed.has_local_bge_onnx()


def test_a_quantized_export_in_the_hugging_face_cache_is_found_last(home, monkeypatch, loads):
    snapshot = home / ".cache/huggingface/hub" / embed.BGE_ONNX_REPO / "snapshots/abc"
    cached = snapshot / "onnx/model_quantized.onnx"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"\x08\x08 model")
    assert embed.local_bge_onnx() is None  # no tokenizer yet
    (snapshot / "tokenizer.json").write_bytes(b'{"model": {}}')
    assert embed.local_bge_onnx() == cached and make_bge_onnx_encoder(cached)._tok_path == snapshot / "tokenizer.json"
    assert resolve_living_encoder_spec(None, None).onnx_model == cached
    installed = install(home)
    assert embed.local_bge_onnx() == installed
    monkeypatch.setenv(embed.BGE_ONNX_ENV, str(home / "missing.onnx"))
    assert embed.local_bge_onnx() is None


def test_looking_for_a_model_imports_no_other_runtime_and_opens_no_connection(tmp_path):
    code = ("import socket, sys\n"
            "def refuse(*a, **k): raise AssertionError('network')\n"
            "socket.socket.connect = socket.getaddrinfo = refuse\n"
            "from atlas import embed\n"
            "spec = embed.resolve_living_encoder_spec(None, None)\n"
            "print(embed.has_local_bge_onnx(), spec.encoder_mode,"
            " [m for m in ('onnxruntime', 'torch', 'huggingface_hub') if m in sys.modules])")
    environ = {k: v for k, v in os.environ.items() if k not in (embed.BGE_ONNX_ENV, "HF_HOME", "HF_HUB_CACHE")}
    for installed in (False, True):
        if installed:
            install(tmp_path)
        done = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60,
                              env={**environ, "HOME": str(tmp_path), "USERPROFILE": str(tmp_path)})
        assert done.stdout.strip() == ("False hash ['onnxruntime']" if installed else "False hash []"), done.stderr


def test_a_model_that_does_not_load_is_checked_once_and_never_chosen(home, monkeypatch):
    path, made, make = install(home, model=b"\x08"), [], embed.make_bge_onnx_encoder
    monkeypatch.setattr(embed, "make_bge_onnx_encoder", lambda model, **kw: made.append(model) or make(model, **kw))
    assert embed.local_bge_onnx() == path  # by its header alone it is one
    for _ in range(3):
        assert not embed.has_local_bge_onnx()
        spec = resolve_living_encoder_spec(None, None)
        assert (spec.encoder_mode, spec.dim, spec.onnx_model) == ("hash", 256, None)
        assert str(path) in spec.reason and "cannot be used" in spec.reason and "failed to load" in spec.reason
    assert made == [path]
    with pytest.raises(FileNotFoundError, match="cannot be used"):  # asked for, so not replaced by hashing either
        resolve_living_encoder_spec(None, {"encoder": "onnx"})
    install(home, model=b"\x08\x08")  # another file is another question
    assert not embed.has_local_bge_onnx() and made == [path, path]


def test_a_broken_model_does_not_hide_a_working_one(home, monkeypatch):
    broken, snapshot = install(home), home / ".cache/huggingface/hub" / embed.BGE_ONNX_REPO / "snapshots/abc"
    good = snapshot / "onnx/model_quantized.onnx"
    good.parent.mkdir(parents=True)
    good.write_bytes(b"\x08 good")
    (snapshot / "tokenizer.json").write_bytes(b'{"model": {}}')
    monkeypatch.setattr(embed, "_why_unusable", lambda model: "it is damaged" if model == broken else "")
    assert resolve_living_encoder_spec(None, None).onnx_model == good


def test_fresh_index_uses_options_then_the_local_model_then_hashing(home, loads):
    spec = resolve_living_encoder_spec(None, None)
    assert (spec.encoder_mode, spec.dim, spec.read_only) == ("hash", 256, False)
    for options in ({"encoder": "onnx"}, {"onnx_model": str(home / "missing.onnx")}):
        with pytest.raises(FileNotFoundError):  # asked for by name: never replaced by hashing
            resolve_living_encoder_spec(None, options)
    with pytest.raises(ValueError, match="unknown encoder"):
        resolve_living_encoder_spec(None, {"encoder": "other"})
    path = install(home)
    for options in (None, {}, {"encoder": None, "onnx_model": None}, {"encoder": "onnx"}, {"onnx_model": str(path)}):
        spec = resolve_living_encoder_spec(None, options)
        assert (spec.encoder_mode, spec.dim, spec.onnx_model, spec.read_only) == ("onnx", 384, path, False)
    assert resolve_living_encoder_spec(None, {"encoder": "hash", "onnx_model": str(path)}).encoder_mode == "hash"


def test_existing_index_keeps_its_encoder_or_becomes_read_only(home):
    path = install(home)
    built = {"encoder_id": make_bge_onnx_encoder(path, dim=128).model_id, "dim": 128}

    def resolved(manifest, options=None):
        spec = resolve_living_encoder_spec(manifest, options)
        assert (spec.encoder_id, spec.dim) == (manifest["encoder_id"], manifest["dim"]) and spec.reason
        assert spec.read_only == (spec.encoder_mode == "lexical")
        return spec.encoder_mode

    for options in (None, {"encoder": "onnx"}, {"onnx_model": str(path)}):  # a local model never upgrades it
        assert resolved(HASH_INDEX, options) == "hash"
        assert resolved(built, options) == "onnx"
    assert resolved(built, {"encoder": "hash"}) == "lexical"
    assert resolved(built, {"onnx_model": str(home / "missing.onnx")}) == "lexical"
    assert resolved({"encoder_id": "hf:some-model:d=384", "dim": 384}) == "lexical"
    install(home, model=b"\x08\x08 another export")
    assert resolved(built) == "lexical"
    path.unlink()
    assert resolved(built) == "lexical"
    with pytest.raises(ValueError, match="dim"):
        resolve_living_encoder_spec({"encoder_id": built["encoder_id"]}, None)


# --- the real model, when this machine has it ------------------------------------------------

@pytest.fixture(scope="module")
def bge_model():
    model = embed.local_bge_onnx()
    if model is None:
        pytest.skip(f"no local bge_small_int8 model (set {embed.BGE_ONNX_ENV})")
    return model


def document(edit=0):
    """Eight sections, one unit each; `edit` changes only the first."""
    words = "Storage keeps every record until the retention policy removes it. " * 12
    return "\n\n".join(f"## Section {n}\n\nRevision {edit if n == 0 else 0} of part {n}. {words}" for n in range(8)).encode()


def edits_after_a_cold_build(encoder, index, monkeypatch):
    """Build, save and reopen an index, then edit one section twice, reopening it after each commit as a daemon does.
    Returns the unit count of the edited file and, per edit, the (batch size, texts) of every model pass."""
    sources = [("a.md", document()), ("b.md", b"# Billing\n\nInvoices are sent on the first of the month.\n")]
    Atlas(AtlasSnapshot.build_from_sources(sources, encoder, max_subspans=1, max_degree=0), encoder).save(index)
    encoder.set_batch_size(1)
    encoder.supports_singleton_reuse()
    passes, run = [], encoder._run_batch_raw
    monkeypatch.setattr(encoder, "_run_batch_raw", lambda *a: passes.append((a[-1], len(a[5]))) or run(*a))
    seen = []
    for edit in (1, 2):
        atlas = Atlas.load(index, encoder, mmap=True)
        passes.clear()
        atlas.maintain(add_or_edit_sources=[("a.md", document(edit))], persist_dir=index)
        seen.append(list(passes))
    return len(atlas.snapshot.source_to_units["a.md"]), seen


def test_the_real_model_is_chosen_after_loading_it_once(bge_model, monkeypatch):
    monkeypatch.setenv(embed.BGE_ONNX_ENV, str(bge_model))
    monkeypatch.setattr(embed, "_BGE_CHECKS", {})
    assert embed.has_local_bge_onnx()
    monkeypatch.setattr(embed, "make_bge_onnx_encoder", None)  # a second load would fail
    spec = resolve_living_encoder_spec(None, None)
    assert (spec.encoder_mode, spec.dim, spec.onnx_model) == ("onnx", 384, bge_model)


def test_the_session_keeps_no_arena_and_returns_the_same_bytes(bge_model):
    import onnxruntime as ort

    enc = make_bge_onnx_encoder(bge_model)
    texts = [f"Policy {n}: " + "records are kept for seven years. " * (n + 1) for n in range(16)]
    digest = lambda vectors: hashlib.sha256(vectors.tobytes()).hexdigest()
    query, batch = digest(enc.encode_queries(["how long are records kept"])), digest(enc.encode(texts))
    so = enc.session_options
    assert (so.enable_cpu_mem_arena, so.enable_mem_pattern) == (False, False)

    default = ort.SessionOptions()  # the same session, with the runtime's default memory settings
    default.intra_op_num_threads, default.inter_op_num_threads = so.intra_op_num_threads, 1
    default.execution_mode = so.execution_mode
    assert default.enable_cpu_mem_arena and default.enable_mem_pattern
    session = ort.InferenceSession(str(bge_model), sess_options=default, providers=["CPUExecutionProvider"])
    run = lambda xs, prefix: digest(enc._run_batch_raw(
        session, enc._tok, enc._inputs, enc._out_name, enc._pad_id, xs, prefix, 16))
    assert run(["how long are records kept"], embed.BGE_QUERY_PREFIX) == query
    assert run(texts, embed.BGE_DOC_PREFIX) == batch


def test_a_living_index_reuses_every_unchanged_unit_from_its_first_edit(bge_model, tmp_path, monkeypatch):
    encoder = embed.make_living_onnx_encoder(resolve_living_encoder_spec(None, {"onnx_model": str(bge_model)}))
    units, seen = edits_after_a_cold_build(encoder, tmp_path / "index", monkeypatch)
    assert units == 8 and seen == [[(1, 1)], [(1, 1)]]


def test_an_index_built_in_batches_encodes_the_whole_file_on_every_edit(bge_model, tmp_path, monkeypatch):
    """Such a build has no reuse keys and an edit never starts them, which is why a living index is not built so."""
    encoder = make_bge_onnx_encoder(bge_model, batch_size=16)
    assert _encoder_fingerprint(encoder) is None
    units, seen = edits_after_a_cold_build(encoder, tmp_path / "index", monkeypatch)
    assert units == 8 and seen == [[(1, units)], [(1, units)]]
    assert _encoder_fingerprint(encoder) is not None
