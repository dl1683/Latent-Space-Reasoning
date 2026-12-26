"""Engine custody: exact pointers, no withdrawn source ever served, atomic maintenance and faithful reload."""
import base64
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

from atlas import Atlas, AtlasSnapshot, HashingEncoder, chunk_bytes
from atlas.core_read_session import CoreReadSession, StaleCoreGeneration
from atlas.custody import Pin, Publication
from atlas.snapshot import SnapshotConflict

QUERIES = ("ledger beta_1", "vault tk_2_1", "refund quota")


def corpus(n=30):
    topics = ("ledger", "vault", "routing", "telemetry", "refund", "quota")
    return [(f"doc_{i:02d}.txt", f"Record {i} covers {topics[i % 6]} subsystem beta_{i % 7} with token "
             f"tk_{i % 5}_{i % 3} and shared marker mk_{i % 4}.".encode()) for i in range(n)]


def build(sources, dim=96, **kw):
    enc = HashingEncoder(dim=dim, seed=5)
    return Atlas(AtlasSnapshot.build_from_sources(sources, enc, **kw), enc)


def served(atlas, query, k=8):
    return [(p.source_id, p.sha256) for p in atlas.orient(query, k=k, empty_seed_floor=0.0).pointers]


def test_chunks_tile_the_file_with_exact_hashes():
    raw = (b"Section 1\n\n" + b"Alpha beta gamma delta. " * 40 + b"\n\ndef foo(x):\n    return x\n" + b"NoSpaces" * 200)
    units, cursor = chunk_bytes("doc.txt", raw, min_bytes=200, max_bytes=600), 0
    for u in units:
        assert (u.byte_start, u.sha256) == (cursor, hashlib.sha256(raw[u.byte_start:u.byte_end]).hexdigest())
        cursor = u.byte_end
    assert len(units) >= 3 and cursor == len(raw)


def test_cuts_never_split_a_character_and_accept_other_encodings():
    for raw in ("\u65e5\u672c\u8a9e\u30c6\u30ad\u30b9\u30c8".encode() * 900, "\U0001f600\u00e9".encode() * 900, "caf\u00e9 ".encode("latin-1") * 900):
        units = chunk_bytes("doc.txt", raw)
        assert len(units) > 1 and units[0].byte_start == 0 and units[-1].byte_end == len(raw)
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        assert "".join(raw[u.byte_start:u.byte_end].decode("utf-8") for u in units) == raw.decode("utf-8")


def test_two_hop_bridge_reaches_a_source_sharing_no_query_words():
    atlas = build([("intro.md", b"Project Zephyr uses internal routing identifier routekey_417_omega for all telemetry."),
                   ("vault.md", b"Routing identifier routekey_417_omega terminates exclusively inside the Frankfurt cold vault."),
                   *((f"noise_{i}.md", f"Quarterly newsletter {i} on cafeteria menus and parking passes.".encode())
                     for i in range(20))], dim=256)
    found = {p.source_id for p in atlas.orient("What telemetry details belong to Project Zephyr?", k=8,
                                               transport_quota=4).pointers}
    assert {"intro.md", "vault.md"} <= found


def test_withdrawal_during_orient_never_emits_the_retired_source():
    atlas = build([("secret.txt", b"Hyperion launch code omega_delta_991 stored here."),
                   ("public.txt", b"Public launch calendar and observatory schedule.")])
    assert "secret.txt" in dict(served(atlas, "Hyperion launch code omega_delta_991"))
    once, done = atlas._orient_once, []

    def racing(*args, **kw):
        result = once(*args, **kw)
        if not done:
            done.append(atlas.maintain(withdraw_sources=["secret.txt"]))  # commits while orient is in flight
        return result

    atlas._orient_once = racing
    assert "secret.txt" not in dict(served(atlas, "Hyperion launch code omega_delta_991")) and done


def test_withdrawn_versions_never_revive():
    atlas = build([*corpus(12), ("policy_v1.txt", b"Standard refund window is 30 days.")])
    atlas.maintain(add_or_edit_sources=[("policy_v2.txt", b"Amendment: refund window is 14 days.")],
                   withdraw_sources=["policy_v1.txt", "doc_00.txt"])
    atlas.maintain(withdraw_sources=["policy_v2.txt"])
    atlas.maintain(rotate_epoch=True)
    gone = {"policy_v1.txt", "policy_v2.txt", "doc_00.txt"}
    assert not gone & atlas.snapshot.active_source_ids()
    for query in ("Standard refund window days", *QUERIES):
        assert not gone & dict(served(atlas, query, k=12)).keys()


def test_reload_serves_the_pinned_generation(tmp_path):
    atlas = build(corpus(), dense_storage="int8")
    pinned = Atlas(atlas.snapshot.freeze(), atlas.encoder)
    expected = [served(pinned, q) for q in QUERIES]
    atlas.maintain(add_or_edit_sources=[("new.txt", b"Novel ledger vault.")], withdraw_sources=["doc_01.txt"])
    assert [served(pinned, q) for q in QUERIES] == expected  # a frozen pin ignores later maintenance
    pinned.snapshot.save(tmp_path)
    assert [served(Atlas.load(tmp_path, atlas.encoder), q) for q in QUERIES] == expected
    column = tmp_path / json.loads((tmp_path / "manifest.json").read_text("utf-8"))["arrays_dir"] / "mu_epoch.npy"
    mu = np.load(column)
    mu[1] = np.nan
    np.save(column, mu)
    with pytest.raises(ValueError, match="mu_epoch.npy"):
        AtlasSnapshot.load(tmp_path)


def test_serving_never_decodes_the_maintenance_tables_and_an_edit_decodes_them_exactly(tmp_path):
    atlas, stores = build(corpus()), ("_lxs_store", "_tsc_store", "_postings_store")
    atlas.save(tmp_path)
    loaded = Atlas.load(tmp_path, atlas.encoder)
    for query in QUERIES:
        for route in ({}, {"evidence_set": True, "fusion_mode": "bounded_rrf"}, {"lazy_anchors": True}):
            options = {"k": 8, "hybrid_bm25": True, **route}
            assert loaded.orient(query, **options).pointers == atlas.orient(query, **options).pointers
    serving = loaded.head().payload._generation
    assert not [s for s in stores for snap in (loaded.snapshot, serving) if vars(snap)[s] is not None]

    change = {"add_or_edit_sources": [("doc_03.txt", b"Edited vault quota.")], "withdraw_sources": ["doc_01.txt"]}
    for a in (atlas, loaded):
        a.maintain(**change)
    old, new = atlas.snapshot, loaded.snapshot
    assert (old.postings, +old._term_source_counts, old.source_to_units) == (
        new.postings, +new._term_source_counts, new.source_to_units)
    np.testing.assert_allclose(old._live_x_sum, new._live_x_sum, rtol=0, atol=1e-9)
    assert "doc_01.txt" in serving.source_to_units and vars(serving)["_postings_store"] is None  # the old view is intact

    columns = tmp_path / json.loads((tmp_path / "manifest.json").read_text("utf-8"))["arrays_dir"]
    for name, bad in (("sig_posted", lambda a: a[:-1]), ("term_src_counts", lambda a: a.astype(np.int32))):
        good = np.load(columns / f"{name}.npy")
        np.save(columns / f"{name}.npy", bad(good))
        with pytest.raises(ValueError, match=name):
            AtlasSnapshot.load(tmp_path)
        np.save(columns / f"{name}.npy", good)


def test_failed_maintenance_leaves_the_head_untouched():
    class Broken(HashingEncoder):
        def encode_units(self, *args, **kw):
            raise RuntimeError("encoder failed")

    atlas = build(corpus(6))
    head, before = atlas.head(), [served(atlas, q) for q in QUERIES]
    atlas.encoder = Broken(dim=96, seed=5)
    with pytest.raises(RuntimeError, match="encoder failed"):
        atlas.maintain(add_or_edit_sources=[("doc_01.txt", b"edited content")], withdraw_sources=["doc_02.txt"])
    atlas.encoder = HashingEncoder(dim=96, seed=5)
    assert atlas.head() is head and [served(atlas, q) for q in QUERIES] == before


def test_stale_writer_cannot_restore_a_withdrawn_source(tmp_path):
    build(corpus(6)).save(tmp_path)
    first, second = (Atlas.load(tmp_path, HashingEncoder(dim=96, seed=5)) for _ in range(2))
    first.maintain(withdraw_sources=["doc_00.txt"], persist_dir=tmp_path)
    with pytest.raises(SnapshotConflict):
        second.maintain(add_or_edit_sources=[("late.txt", b"late writer")], persist_dir=tmp_path)
    assert AtlasSnapshot.load(tmp_path).active_source_ids() == {f"doc_{i:02d}.txt" for i in range(1, 6)}


def test_a_read_session_binds_exact_bytes_to_one_generation(tmp_path):
    files = dict(corpus(6))
    build(files.items()).save(tmp_path)
    atlas = Atlas.load(tmp_path, HashingEncoder(dim=96, seed=5))
    found = atlas.orient("ledger beta_1", k=4, empty_seed_floor=0.0)
    session = CoreReadSession(atlas, found, lambda sid, version, start, end: files[sid][start:end], calls=3)
    first, second, third = found.pointers[:3]

    start, raw = session.read(first)
    assert raw == files[first.source_id][start:first.byte_end] and hashlib.sha256(raw).hexdigest() == first.sha256
    [receipt] = session.core_opened
    head = atlas.head().payload
    assert (receipt["source_id"], receipt["sha256"], receipt["epoch_id"], receipt["data_version"]) == (
        first.source_id, first.sha256, head.epoch_id, head.data_version)
    assert (receipt["snapshot_lineage_id"], receipt["loaded_manifest_sha256"]) == (
        head.snapshot_lineage_id, hashlib.sha256((tmp_path / "manifest.json").read_bytes()).hexdigest())

    files[second.source_id] = files[second.source_id].upper()  # the file no longer holds the indexed bytes
    with pytest.raises(ValueError, match="unverified pointer range"):
        session.read(second)
    assert len(session.core_opened) == session.calls == 1 and session.attempted_calls == 2

    atlas.maintain(withdraw_sources=[first.source_id], persist_dir=tmp_path)
    for use in (lambda: session.read(third), lambda: session.core_opened, lambda: session.orient("vault"),
                lambda: CoreReadSession(atlas, found, lambda *_: b"")):
        with pytest.raises(StaleCoreGeneration):
            use()


def test_private_keys_never_reach_the_encoder_or_vocabulary():
    seen = []

    class Spy(HashingEncoder):
        def encode_units(self, texts, *args, **kw):
            seen.extend(texts)
            return super().encode_units(texts, *args, **kw)

    b64 = base64.b64encode(random.Random(11).randbytes(600)).decode()
    lines = [b64[i:i + 64] for i in range(0, len(b64), 64)]
    pem = "\n".join(["rotation notes walrusbeacon", "-----BEGIN PRIVATE KEY-----", *lines, "-----END PRIVATE KEY-----"])
    snap = AtlasSnapshot.build_from_sources([("ops/key.md", pem.encode()), *corpus(4)], Spy(dim=64), tokenizer_version=3)
    text = " ".join([*map(str, seen), *snap._vocab]).lower()
    assert "walrusbeacon" in text
    assert not [ln for ln in lines if any(ln[i:i + 8].lower() in text for i in range(len(ln) - 7))]


def test_repeated_churn_during_a_read_abstains():
    pub = Publication(Pin(0, 0, ("a",)))
    r = pub.read(lambda pin: pub.publish(pin, Pin(0, pin.version + 1, ())) and "must not escape")
    assert (r.version, r.value, r.partial, r.attempts) == (2, None, True, 2)


def test_concurrent_writers_commit_exactly_one():
    old, barrier = Pin(0, 0, ()), Barrier(2)
    pub = Publication(old)

    def write(value):
        barrier.wait(timeout=5)
        return pub.publish(old, Pin(0, 1, (value,)))

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(write, "ab")) == [False, True]
    assert pub.head().version == 1
