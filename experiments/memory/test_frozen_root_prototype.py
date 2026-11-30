from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from experiments.memory.corpus_binding_journal import JournaledCorpusWorkspace, _frame_digest
from experiments.memory.corpus_bindings import BindingMention, CorpusBindingMemory
from experiments.memory.frozen_root_prototype import (
    FrozenRootLimits, freeze_root_manifest, open_frozen_root_prototype,
)
from experiments.memory.native_workspace import NativeWorkspace
from experiments.memory.task_evidence import TaskWorld
from experiments.memory.test_native_publication import _LIMIT, _RUNTIME, _world
from experiments.memory.verified_source_tool import VerifiedSourceTool


def _frozen_fixture(tmp_path):
    fixture_root = tmp_path / "fixture"
    fixture_root.mkdir()
    reader, native_memory, _, _, _, _ = _world(fixture_root)
    versions = {source: version.sha256 for source, version in native_memory._scope.manifest.items()}
    records = dict(zip(
        (letter * 32 for letter in "abcde"),
        ("écho".encode(), b"blue", b"side", b".", b""),
        strict=True,
    ))
    source_root = tmp_path / "source-store"
    leaves = source_root / "leaves"
    leaves.mkdir(parents=True)
    for source, raw in records.items():
        assert sha256(raw).hexdigest() == versions[source]
        (leaves / f"{versions[source]}.txt").write_bytes(raw)

    def encode(_raw):
        return (BindingMention("entry", np.array([1.0, 0.0]), 0.9),)

    frame = CorpusBindingMemory.prepare(
        ("entry",), np.array([[1.0, 0.0]]), {}, {}, encode=encode,
        encoder_version="frozen-root-public-fixture-v1", min_similarity=0.9, gap=0.05,
    )
    corpus_path = tmp_path / "corpus.sqlite"
    corpus_workspace = JournaledCorpusWorkspace(corpus_path, frame, create=True)
    corpus = corpus_workspace.publish(
        corpus_workspace.prepare_changes(corpus_workspace.snapshot(), records),
    )

    native_workspace = NativeWorkspace.create(
        tmp_path / "native", reader, native_memory, runtime_sha256=_RUNTIME,
        max_bytes=_LIMIT,
    )
    native_pin = native_workspace.head()
    native_memory = native_workspace.attach(reader, pin=native_pin)
    spans = tuple(
        span for source in sorted(versions) for span in native_memory.source_spans(source)
    )
    task_world = TaskWorld(VerifiedSourceTool(source_root, versions), spans, bindings=corpus)
    limits = FrozenRootLimits(
        max_corpus_file_bytes=2 * 1024 * 1024,
        max_corpus_events=16,
        max_corpus_payload_bytes=2 * 1024 * 1024,
        max_source_verification_bytes=2 * 1024 * 1024,
        max_native_files=4096,
        max_native_read_bytes=16 * 1024 * 1024,
        max_native_numeric_bytes=16 * 1024 * 1024,
        max_native_logical_rows=1_000_000,
        max_native_row_references=1_000_000,
        max_native_history_rows=4096,
        max_native_replay_units=100_000_000,
    )
    manifest = freeze_root_manifest(
        corpus, _frame_digest(frame).hex(), task_world, native_pin, native_memory, reader,
        runtime_sha256=_RUNTIME, latent_steps=2, limits=limits,
    )
    return {
        "source_root": source_root,
        "corpus_empty": frame,
        "corpus_path": corpus_path,
        "native_workspace": native_workspace,
        "reader": reader,
        "corpus": corpus,
        "task_world": task_world,
        "manifest": manifest,
    }


def _tree_digest(paths):
    result = {}
    for label, root in paths.items():
        for path in sorted(root.rglob("*")):
            if path.is_file():
                result[f"{label}/{path.relative_to(root).as_posix()}"] = sha256(path.read_bytes()).hexdigest()
    return result


def test_frozen_root_opens_exact_children_or_refuses_the_whole_view(tmp_path, monkeypatch):
    fixture = _frozen_fixture(tmp_path)
    manifest = fixture["manifest"]
    created_workspace = fixture["native_workspace"]
    paths = {
        "sources": fixture["source_root"],
        "corpus": fixture["corpus_path"].parent,
        "native": created_workspace._directory,
    }
    before = _tree_digest(paths)

    def forbidden_head(*_args, **_kwargs):
        raise AssertionError("frozen-root open must not resolve the latest native head")

    monkeypatch.setattr(NativeWorkspace, "_head", forbidden_head)
    workspace = NativeWorkspace(
        created_workspace._directory, runtime_sha256=_RUNTIME, max_bytes=_LIMIT, pinned_only=True,
    )
    with pytest.raises(ValueError, match="pinned-only"):
        workspace.head()

    opened = open_frozen_root_prototype(
        manifest.to_record(), corpus_path=fixture["corpus_path"],
        corpus_empty=fixture["corpus_empty"], source_root=fixture["source_root"],
        native_workspace=workspace, reader=fixture["reader"],
    )
    assert opened.view is not None
    assert opened.receipt.status == "opened"
    assert opened.view.corpus.journal_sha256 == fixture["corpus"].journal_sha256
    assert opened.view.task_world.pin == fixture["task_world"].pin
    assert opened.view.native_task_pin._sha256 == manifest.native_task_pin_sha256
    assert opened.receipt.source_bytes_read + opened.receipt.source_bytes_verified <= (
        opened.receipt.source_bytes_reserved
    )
    assert _tree_digest(paths) == before

    missing_pin = manifest.to_record()
    del missing_pin["native_pin"]
    refused_missing = open_frozen_root_prototype(
        missing_pin, corpus_path=fixture["corpus_path"],
        corpus_empty=fixture["corpus_empty"], source_root=fixture["source_root"],
        native_workspace=workspace, reader=fixture["reader"],
    )
    assert refused_missing.view is None
    assert refused_missing.receipt.status == "refused_manifest"
    assert _tree_digest(paths) == before

    mismatched_native_pin = replace(
        manifest, native_pin=replace(manifest.native_pin, revision=manifest.native_pin.revision + 1),
    )
    refused_native = open_frozen_root_prototype(
        mismatched_native_pin.to_record(), corpus_path=fixture["corpus_path"],
        corpus_empty=fixture["corpus_empty"], source_root=fixture["source_root"],
        native_workspace=workspace, reader=fixture["reader"],
    )
    assert refused_native.view is None
    assert refused_native.receipt.status == "refused_native_open"
    assert _tree_digest(paths) == before

    mismatched_corpus_pin = replace(manifest, corpus_revision=manifest.corpus_revision + 1)
    refused_corpus = open_frozen_root_prototype(
        mismatched_corpus_pin.to_record(), corpus_path=fixture["corpus_path"],
        corpus_empty=fixture["corpus_empty"], source_root=fixture["source_root"],
        native_workspace=workspace, reader=fixture["reader"],
    )
    assert refused_corpus.view is None
    assert refused_corpus.receipt.status == "refused_corpus_preflight"
    assert _tree_digest(paths) == before

    mismatched_corpus_digest = replace(manifest, corpus_journal_sha256="0" * 64)
    refused_digest = open_frozen_root_prototype(
        mismatched_corpus_digest.to_record(), corpus_path=fixture["corpus_path"],
        corpus_empty=fixture["corpus_empty"], source_root=fixture["source_root"],
        native_workspace=workspace, reader=fixture["reader"],
    )
    assert refused_digest.view is None
    assert refused_digest.receipt.status == "refused_corpus_preflight"
    assert refused_digest.receipt.corpus_receipt.status == "refused_journal_digest"
    assert _tree_digest(paths) == before

    payload_limited = replace(
        manifest, limits=replace(manifest.limits, max_corpus_payload_bytes=0),
    )
    refused_payload = open_frozen_root_prototype(
        payload_limited.to_record(), corpus_path=fixture["corpus_path"],
        corpus_empty=fixture["corpus_empty"], source_root=fixture["source_root"],
        native_workspace=workspace, reader=fixture["reader"],
    )
    assert refused_payload.view is None
    assert refused_payload.receipt.status == "refused_corpus_preflight"
    assert refused_payload.receipt.corpus_receipt.status == "refused_payload"
    assert _tree_digest(paths) == before

    total_source_bytes = sum(
        (fixture["source_root"] / "leaves" / f"{digest}.txt").stat().st_size
        for _, digest in manifest.source_versions
    )
    constrained = replace(
        manifest,
        limits=replace(manifest.limits, max_source_verification_bytes=total_source_bytes),
    )
    refused_budget = open_frozen_root_prototype(
        constrained.to_record(), corpus_path=fixture["corpus_path"],
        corpus_empty=fixture["corpus_empty"], source_root=fixture["source_root"],
        native_workspace=workspace, reader=fixture["reader"],
    )
    assert refused_budget.view is None
    assert refused_budget.receipt.status == "refused_corpus_preflight"
    assert _tree_digest(paths) == before


def test_source_changed_after_size_preflight_is_bounded_and_reported(tmp_path, monkeypatch):
    fixture = _frozen_fixture(tmp_path)
    manifest = fixture["manifest"]
    _, digest = manifest.source_versions[0]
    leaf = fixture["source_root"] / "leaves" / f"{digest}.txt"
    original_bytes = leaf.read_bytes()
    original_open = Path.open

    def grow_before_open(path, mode="r", *args, **kwargs):
        if path == leaf and mode == "rb":
            with open(path, "ab") as handle:
                handle.write(b"x")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", grow_before_open)
    created_workspace = fixture["native_workspace"]
    workspace = NativeWorkspace(
        created_workspace._directory, runtime_sha256=_RUNTIME, max_bytes=_LIMIT, pinned_only=True,
    )
    opened = open_frozen_root_prototype(
        manifest.to_record(), corpus_path=fixture["corpus_path"],
        corpus_empty=fixture["corpus_empty"], source_root=fixture["source_root"],
        native_workspace=workspace, reader=fixture["reader"],
    )
    monkeypatch.setattr(Path, "open", original_open)
    assert opened.view is None
    assert opened.receipt.status == "refused_corpus_preflight"
    assert opened.receipt.source_bytes_read == 0
    assert opened.receipt.source_bytes_verified == 0
    assert opened.receipt.source_bytes_reserved > 0
    assert leaf.read_bytes() == original_bytes + b"x"


def test_same_size_source_digest_mismatch_reports_bytes_read(tmp_path):
    fixture = _frozen_fixture(tmp_path)
    manifest = fixture["manifest"]
    _, digest = manifest.source_versions[0]
    leaf = fixture["source_root"] / "leaves" / f"{digest}.txt"
    original_bytes = leaf.read_bytes()
    changed_bytes = bytes((original_bytes[0] ^ 1,)) + original_bytes[1:]
    leaf.write_bytes(changed_bytes)
    after_external_change = _tree_digest({
        "sources": fixture["source_root"],
        "corpus": fixture["corpus_path"].parent,
        "native": fixture["native_workspace"]._directory,
    })
    created_workspace = fixture["native_workspace"]
    workspace = NativeWorkspace(
        created_workspace._directory, runtime_sha256=_RUNTIME, max_bytes=_LIMIT, pinned_only=True,
    )

    opened = open_frozen_root_prototype(
        manifest.to_record(), corpus_path=fixture["corpus_path"],
        corpus_empty=fixture["corpus_empty"], source_root=fixture["source_root"],
        native_workspace=workspace, reader=fixture["reader"],
    )
    assert opened.view is None
    assert opened.receipt.status == "refused_corpus_preflight"
    assert opened.receipt.source_bytes_read == len(changed_bytes)
    assert opened.receipt.source_bytes_verified == 0
    assert _tree_digest({
        "sources": fixture["source_root"],
        "corpus": fixture["corpus_path"].parent,
        "native": workspace._directory,
    }) == after_external_change
