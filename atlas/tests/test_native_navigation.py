"""Exercise the public caller with real Atlas persistence and no model."""
from dataclasses import replace
import hashlib

import pytest

from atlas.benchmarks.native_session import bind_navigation
from atlas.engine import Atlas


def test_external_replay_reuses_one_encoding_across_budgets(monkeypatch):
    from unittest.mock import Mock
    import torch
    from atlas.benchmarks import embedding_musique as replay

    data = {f"s{i:02d}": f"port passage {i}".encode() for i in range(20)}
    cases = [("port", {"s00", "s01"}), ("inland", {"s18", "s19"})]
    monkeypatch.setattr(replay, "_panel", lambda *a, **kw: (data, cases, set()))
    docs = Mock(return_value=torch.eye(20))
    queries = Mock(side_effect=[torch.eye(20)[0], torch.eye(20)[19]])
    report = replay.replay(None, docs, queries, plan_discount=.125)
    docs.assert_called_once_with(tuple(d.decode() for d in data.values()))
    assert queries.call_count == 2
    for budget, cap in (("8/8192", 8), ("16/16384", 16)):
        arms = report[budget]["arms"]
        assert arms["joint"]["opens"] <= cap * len(cases)
        assert arms["joint_two_pass"]["opens"] <= cap * len(cases)
        base = arms["two_pass" if cap == 8 else "phrase_reserved"]
        assert arms["joint_capped"]["opens"] <= base["opens"]
        assert arms["joint_capped"]["bytes"] <= base["bytes"]
        assert arms["joint_plan_capped"]["opens"] <= base["opens"]
        assert arms["joint_plan_capped"]["bytes"] <= base["bytes"]
        assert arms["joint_static"]["all_complete"] == arms["joint"]["all_complete"]
        assert "joint_static" in report[budget]["joint_comparisons"]["joint_plan"]
        pairs = report[budget]["joint_comparisons"]["joint_two_pass"]["centered_two_pass"]
        assert pairs["wins"] - pairs["losses"] == (
            arms["joint_two_pass"]["all_complete"] - arms["centered_two_pass"]["all_complete"])


def test_transfer_panel_excludes_shared_questions_titles_and_distractors(tmp_path):
    from atlas.benchmarks.embedding_2wiki import _select, panel
    from atlas.benchmarks.native_musique_navigation import _support_components

    def record(q, distractor, body):
        return dict(question=q, context=dict(title=[q + " east", q + " west", distractor],
                                            sentences=[[q, "east"], [q, "west"], [body]]),
                    supporting_facts=dict(title=[q + " west", q + " east", q + " east"]))

    previous = {"old": b"North\nBody text"}
    questions = [("Earlier question", set())]
    rows = [record(" earlier QUESTION ", "first", "alpha"),
            record("a", "NORTH", "beta"), record("b", "third", "body   TEXT"),
            record("c", "fourth", "delta"), record("d", " FOURTH ", "epsilon"),
            record("e", "sixth", "DELTA"), record("f", "last", "final")]
    data, cases, changed = _select(rows, previous, questions, 2)
    assert [q for q, _ in cases] == ["c", "f"]
    later, remaining, altered = _select(rows, previous, questions, 1, skip=1)
    assert remaining == cases[1:] and len(later) == 3 and not altered
    assert later.keys() <= data.keys() and not later.keys() & cases[0][1]
    with pytest.raises(ValueError, match="insufficient disjoint"):
        _select(rows, previous, questions, 1, skip=2)
    assert not changed and len(data) == 6 and len(_support_components(cases)) == 2
    for question, support in cases:
        assert {data[n].decode().splitlines()[0] for n in support} == {
            question + " east", question + " west"}
    with pytest.raises(ValueError, match="insufficient disjoint"):
        _select(rows, previous, questions, 3)
    wrong = tmp_path / "other.parquet"
    wrong.write_bytes(b"wrong split")
    with pytest.raises(ValueError, match="pinned"):
        panel(wrong, None)


def test_refinement_replay_charges_reads_and_reuses_only_identical_prompts(monkeypatch):
    from unittest.mock import Mock
    import torch
    from atlas.benchmarks import embedding_musique as replay

    data = {f"s{i:02d}": f"port passage {i}".encode() for i in range(20)}
    data["s01"] = b"inland town"

    def panel(*args, first_hops, development):
        assert development
        first_hops.append("s00")
        return data, [("port", {"s00", "s01"})], set()

    monkeypatch.setattr(replay, "_panel", panel)
    docs = Mock(return_value=torch.eye(20))
    query = Mock(return_value=torch.eye(20)[0])
    follow = Mock(return_value=torch.eye(20)[1])
    policies = ("immediate", "deferred", "second", "both", *replay.BridgeIndex.policies)
    reports = replay.replay_refinement(None, docs, query, follow, projection_rank=20,
                                       budgets=(6, 8, 16), policies=policies)
    docs.assert_called_once()
    query.assert_called_once_with("port")
    prompts = [call.args[0] for call in follow.call_args_list]
    assert len(prompts) == len(set(prompts))
    assert any("\n\n" in text for text in prompts)
    for k, report in reports.items():
        assert report["gap_questions"] == 1
        arms = report["arms"]
        base = arms["phrase_reserved" if k == 16 else "two_pass"]
        assert len(arms) == 1 + 2 * len(policies)
        paired = report["support_sensitivity"]["joint_then_centered_mixed_bridge"]
        assert paired["centered_mixed_bridge"]["leave_one_out_net"] is None
        for arm in arms.values():
            assert arm["opens"] <= base["opens"] <= k
            assert arm["bytes"] <= base["bytes"]
            assert arm["gap_questions_complete"] == arm["all_complete"] <= arm["disjoint_complete"]
        both = arms["joint_then_centered_both"]
        wins, losses = both["centered_both_wins_losses"]
        assert wins - losses == both["all_complete"] - arms["centered_both"]["all_complete"]
    first = []
    sources, cases, changes = panel(first_hops=first, development=True)
    crossed = replay._replay_panel(sources, cases, changes, first, docs, query, follow, 20,
                                   ("mixed_bridge",), (8,), attribution=True)[8]["arms"]
    assert len(crossed) == 9
    for view, mode in (("CCC", "centered"), ("JJJ", "joint_then_centered")):
        original = reports[8]["arms"][mode + "_mixed_bridge"]
        for field in ("opens", "bytes", "all_complete", "complete"):
            assert crossed[view][field] == original[field]
    assert crossed["CCC"]["CJC_wins_losses"] == crossed["CJC"]["CCC_wins_losses"][::-1]


def test_bridge_postings_keep_exact_tokens_and_large_span_ids():
    from atlas.benchmarks.embedding_bridge import _Postings, _key

    keys = [("a", "b"), ("a b",), ("a\0b",), ("港", "bay")]
    for count in (65536, 65537):
        entries = {_key(key): [i, count - 1] for i, key in enumerate(keys)}
        entries[_key(("once",))] = [0]
        index = _Postings(entries, count)
        for i, key in enumerate(keys):
            assert index.get(key).tolist() == [i, count - 1]
        for key in (("a",), ("once",), ("港", "bay", "town")):
            assert index.get(key) is None
    assert _Postings({}, 1).get(("missing",)) is None


def test_mixed_bridge_uses_two_verified_leads_and_respects_budget(tmp_path):
    from unittest.mock import Mock
    import torch
    from atlas.benchmarks.embedding_bridge import BridgeIndex
    from atlas.benchmarks.native_session import bind_embeddings
    from atlas.benchmarks.verified_opens import OpenLedger

    data = {"a": b"alpha", "b": b"beta", "c": b"alpha beta", "d": b"noise"}
    paths = {key: tmp_path / key for key in data}
    for key, path in paths.items():
        path.write_bytes(data[key])
    atlas = Atlas()
    directory = tmp_path / "index"
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    vectors = torch.eye(4)
    vectors[2, :2] = .1
    rank = bind_embeddings(atlas, directory, data, lambda _: vectors, mode="raw", int8=True)
    with pytest.raises(ValueError, match="source changed"):
        BridgeIndex(rank, dict(data, c=b"wrong"))
    bridge = BridgeIndex(rank, data)
    query = lambda q: [1., .9, 0., .5]
    follow = Mock(return_value=[0., 0., 0., 1.])
    ledger = OpenLedger(paths, 3, 19)
    stream = bridge.read("q", ledger, query, follow, stream=True)
    assert [next(stream)[1], next(stream)[1]] == [b"alpha", b"beta"]
    follow.assert_not_called()
    assert [raw for _, raw in stream] == [b"alpha beta"]
    assert (ledger.calls, ledger.verified, ledger.bytes_read) == (3, 3, 19)
    follow.assert_called_once_with("q\nAlready read passage:\nalpha")
    for question, budget, policy in (("q", 14, "mixed_bridge"), ("alpha", 19, "mixed_bridge"),
                                     ("q", 19, "probe")):
        pairs = bridge.read(question, OpenLedger(paths, 3, budget), query, follow, policy=policy)
        assert [raw for _, raw in pairs] == [b"alpha", b"beta", b"noise"]
    paths["b"].write_bytes(b"oops")
    follow.reset_mock()
    with pytest.raises(RuntimeError, match="unverified"):
        bridge.read("q", OpenLedger(paths, 3, 19), query, follow)
    follow.assert_not_called()
    atlas.maintain(add_or_edit_sources=[("a", b"changed")], persist_dir=directory)
    with pytest.raises(RuntimeError, match="generation changed"):
        bridge.read("q", OpenLedger(paths, 3, 19), query, follow)


def test_embedding_plan_preserves_query_and_only_discounts_selected_spans(tmp_path):
    import torch
    from atlas.benchmarks.native_session import bind_embeddings

    data = {"a": b"first-long", "b": b"next", "c": b"last"}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    vectors = torch.tensor([[1., 0.], [1., 0.], [0., 1.]])
    query = torch.tensor([1., .9])
    for options in ({}, {"int8": True}, {"int8": True, "projection_rank": 2}):
        rank = bind_embeddings(atlas, tmp_path, data, lambda _: vectors, mode="raw", **options)
        a, b, c = rank(query)
        assert rank.plan(query, max_opens=2, max_bytes=14, discount=0) == (a, b)
        assert rank.plan(query, max_opens=2, max_bytes=14) == (a, c)
        assert rank.plan(query, max_opens=3, max_bytes=8) == (b, c)
        assert rank.plan(query, max_opens=3, max_bytes=8, candidate_limit=2) == (b, c)
        assert rank.plan(query, max_opens=2, max_bytes=14, candidate_limit=2) == (a, b)
        assert rank.plan(query, max_opens=2, max_bytes=14, candidate_limit=3) == (a, c)
        with pytest.raises(ValueError, match="candidate"):
            rank.plan(query, max_opens=2, max_bytes=14, candidate_limit=True)
        assert rank.plan(query, max_opens=3, max_bytes=3) == ()
        assert rank.plan(query, max_opens=6, max_bytes=18) == (a, c, b)
        assert rank(query) == (a, b, c)
        for bad in (float("nan"), -1, True, 1.1):
            with pytest.raises(ValueError, match="discount"):
                rank.plan(query, max_opens=2, max_bytes=14, discount=bad)
        with pytest.raises(ValueError, match="limits"):
            rank.plan(query, max_opens=0, max_bytes=14)
    assert torch.equal(query, torch.tensor([1., .9]))


def test_packed_embedding_projection_matches_low_rank_dot_products():
    import torch
    from atlas.benchmarks.native_value_index import PackedEmbeddings

    gen = torch.Generator().manual_seed(137)
    rows = torch.randn(80, 96, generator=gen)
    rows[0] = 0
    query = torch.randn(96, generator=gen)
    basis = torch.linalg.svd(rows, full_matrices=False).Vh[:24]
    for rank in (None, 24):
        packed = PackedEmbeddings(rows, rank)
        expected = rows @ query if rank is None else (rows @ basis.T) @ (basis @ query)
        actual = packed.scores(query)
        assert actual[0] == 0
        assert (actual - expected).norm() < .02 * expected.norm()
        assert packed.tensor_bytes == (80 * 100 if rank is None else 80 * 28 + 24 * 100)
    for rank in (True, 0, -1, 81):
        with pytest.raises(ValueError, match="projection rank"):
            PackedEmbeddings(rows, rank)


@pytest.mark.parametrize("options", [{}, {"int8": True}, {"int8": True, "projection_rank": 2}])
def test_query_free_overview_partitions_snapshot_and_bounds_routing(tmp_path, options):
    import torch
    from atlas.benchmarks.native_session import bind_embeddings, restore_embeddings

    atlas = Atlas()
    data = {f"s{i}": f"topic {i}".encode() for i in range(7)}
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    vectors = torch.tensor([[1., .01*i] if i < 4 else [.01*i, 1.] for i in range(7)])
    rank = bind_embeddings(atlas, tmp_path, data, lambda _: vectors, mode="raw", **options)
    blob, receipt = rank.export(runtime_sha256="a"*64)
    restored = restore_embeddings(atlas, tmp_path, blob, receipt=receipt, runtime_sha256="a"*64)
    view = restored.overview(regions=2)
    assert view.regions == rank.overview(regions=2).regions
    assert sorted(r.spans for r in view.regions) == [3, 4]
    all_pointers = []
    for region in view.regions:
        members = view.members(region)
        assert region.representative in members
        assert region.spans == region.sources == len(members)
        all_pointers.extend(members)
    assert len(all_pointers) == len(set(all_pointers)) == 7
    q = vectors[-1]
    region = view.route(q)[0]
    assert region.representative.source_id in {"s4", "s5", "s6"}
    caps = dict(max_opens=2, max_bytes=14)
    shortlist = view.plan(q, visit=1, **caps)
    assert len(shortlist) == 2 and set(shortlist) <= set(view.members(region))
    assert view.plan(q, visit=2, **caps) == restored.plan(q, **caps)
    if "projection_rank" in options:
        routed = view.route(q, probe_dims=2)
        assert restored(q, k=1)[0] in view.members(routed[0])
        assert set(view.plan(q, visit=1, probe_dims=2, **caps)) <= set(view.members(routed[0]))
        assert view.plan(q, visit=2, probe_dims=1, **caps) == restored.plan(q, **caps)
    else:
        with pytest.raises(ValueError, match="projection"):
            view.route(q, probe_dims=1)
    for bad in (0, 3, True):
        with pytest.raises(ValueError, match="probe_dims"):
            view.plan(q, visit=2, probe_dims=bad, **caps)
    assert not view.plan(q, visit=1, max_opens=2, max_bytes=3)
    for n in (0, 8, True):
        with pytest.raises(ValueError):
            restored.overview(regions=n)
        with pytest.raises(ValueError):
            view.plan(q, visit=n, **caps)
    flat = bind_embeddings(atlas, tmp_path, data, lambda _: torch.ones_like(vectors), mode="raw")
    assert not flat.overview(regions=2).plan(q, visit=1, **caps)
    assert not flat.plan(q, candidate_limit=1, **caps)
    atlas.maintain(add_or_edit_sources=[("s0", b"updated")])
    for action in (lambda: view.regions, lambda: view.members(region), lambda: view.route(q),
                   lambda: view.plan(q, visit=1, **caps)):
        with pytest.raises(RuntimeError, match="generation changed"):
            action()


def test_restored_embedding_reader_stops_on_verified_bytes_and_rejects_edits(tmp_path):
    from unittest.mock import Mock
    import torch
    from atlas.benchmarks.native_session import bind_embeddings, restore_embeddings
    from atlas.benchmarks.verified_opens import OpenLedger, read_ranked

    data = {"a": b"one", "b": b"two", "c": b"three"}
    paths = {name: tmp_path / name for name in data}
    for name, path in paths.items():
        path.write_bytes(data[name])
    atlas = Atlas()
    directory = tmp_path / "index"
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    original = bind_embeddings(atlas, directory, data, lambda _: torch.eye(3), mode="raw", int8=True)
    blob, receipt = original.export(runtime_sha256="a"*64)
    rank = restore_embeddings(atlas, directory, blob, receipt=receipt, runtime_sha256="a"*64)
    encode = Mock(return_value=[3., 2., 1.])
    read = rank.evidence_reader(encode, candidate_limit=3)
    assert read("q", OpenLedger(paths, 0, 99)) == ()
    encode.assert_not_called()
    ledger = OpenLedger(paths, 3, 99)
    pairs = read("q", ledger, stop=lambda opened: opened[-1][1] == b"two")
    assert tuple(raw for _, raw in pairs) == (b"one", b"two")
    assert (ledger.calls, ledger.verified, ledger.bytes_read) == (2, 2, 6)
    encode.assert_called_once_with("q")
    with pytest.raises(ValueError, match="fresh"):
        read("q", ledger)
    with pytest.raises(TypeError, match="boolean"):
        read("q", OpenLedger(paths, 3, 99), stop=lambda _: 1)
    follow = Mock()
    read_ranked(OpenLedger(paths, 3, 99), "q", lambda _: (pairs[0][0],), follow=follow, stop=lambda _: True)
    follow.assert_not_called()
    paths["b"].write_bytes(b"bad")
    rejected = OpenLedger(paths, 3, 99)
    seen = []

    def observe(opened):
        seen.append(opened)
        return False

    with pytest.raises(RuntimeError, match="unverified"):
        read("q", rejected, stop=observe)
    assert seen == [pairs[:1]]
    assert (rejected.calls, rejected.rejected, rejected.bytes_read) == (2, 1, 6)

    def edit(_):
        atlas.maintain(add_or_edit_sources=[("c", b"edited")])
        return True

    with pytest.raises(RuntimeError, match="generation changed"):
        read("q", OpenLedger(paths, 3, 99), stop=edit)


def test_restored_embedding_reader_can_refine_once_with_remaining_budget(tmp_path):
    from unittest.mock import Mock
    import torch
    from atlas.benchmarks.native_session import bind_embeddings, restore_embeddings
    from atlas.benchmarks.verified_opens import OpenLedger

    data = {"a": b"lead", "b": b"noise", "c": b"evidence", "d": b"other"}
    paths = {name: tmp_path / name for name in data}
    for name, path in paths.items():
        path.write_bytes(data[name])
    atlas = Atlas()
    directory = tmp_path / "index"
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    vectors = torch.tensor([[1., 0.], [.9, .1], [0., 1.], [.1, .7]])
    original = bind_embeddings(atlas, directory, data, lambda _: vectors, mode="raw", int8=True)
    blob, receipt = original.export(runtime_sha256="a"*64)
    rank = restore_embeddings(atlas, directory, blob, receipt=receipt, runtime_sha256="a"*64)
    encode = Mock(side_effect=lambda text: [1., 0.] if text == "initial" else [0., 1.])
    read = rank.evidence_reader(encode, candidate_limit=2, discount=0)

    def names(pairs):
        return tuple(p.source_id for p, _ in pairs)

    assert names(read("initial", OpenLedger(paths, 2, 30))) == ("a", "b")
    encode.reset_mock()

    def refine(question, opened):
        assert question == "initial"
        assert names(opened) == ("a",)
        assert opened[0][1] == b"lead"
        return "bridge"

    steering = Mock(side_effect=refine)
    ledger = OpenLedger(paths, 2, 30)
    assert names(read("initial", ledger, refine=steering)) == ("a", "c")
    assert (ledger.calls, ledger.verified, ledger.bytes_read) == (2, 2, 12)
    assert [call.args[0] for call in encode.call_args_list] == ["initial", "bridge"]
    steering.assert_called_once()

    ledger = OpenLedger(paths, 4, 30)
    assert names(read("initial", ledger, refine=refine, interleave=True)) == ("a", "c", "b", "d")
    assert (ledger.calls, ledger.verified, ledger.bytes_read) == (4, 4, 22)
    with pytest.raises(ValueError, match="interleave"):
        read("initial", OpenLedger(paths, 4, 30), interleave=True)
    assert names(read("initial", OpenLedger(paths, 4, 30), refine=lambda *_: "initial",
                      interleave=True)) == ("a", "b", "d")

    encode.reset_mock()
    assert names(read("initial", OpenLedger(paths, 2, 30), refine=lambda *_: None)) == ("a", "b")
    encode.assert_called_once_with("initial")
    steering.reset_mock()
    assert names(read("initial", OpenLedger(paths, 2, 30), stop=lambda _: True,
                      refine=steering)) == ("a",)
    steering.assert_not_called()
    assert names(read("initial", OpenLedger(paths, 1, 30), refine=steering)) == ("a",)
    steering.assert_not_called()

    # A previous pointer must not occupy the only remaining shortlist slot.
    narrow = rank.evidence_reader(encode, candidate_limit=1, discount=0)
    assert names(narrow("initial", OpenLedger(paths, 2, 30),
                        refine=lambda *_: "initial")) == ("a", "b")
    with pytest.raises(ValueError, match="nonempty query"):
        read("initial", OpenLedger(paths, 2, 30), refine=lambda *_: "")

    def invalidate(*_):
        atlas.maintain(add_or_edit_sources=[("a", b"changed")], persist_dir=directory)
        return "bridge"

    encode.reset_mock()
    with pytest.raises(RuntimeError, match="generation changed"):
        read("initial", OpenLedger(paths, 2, 30), refine=invalidate)
    encode.assert_called_once_with("initial")


def test_writer_restart_reuses_only_current_vectors_and_rejects_stale_state(tmp_path):
    from unittest.mock import Mock
    import torch
    from safetensors.torch import load, save
    from atlas.benchmarks.embedding_snapshot import EmbeddingWriter, _receipt
    from atlas.benchmarks.native_session import bind_embeddings, restore_embeddings

    atlas = Atlas()
    data = {"a": b"north", "b": b"south", "c": b"north", "d": b"west"}
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)

    def vectors(spans):
        return torch.tensor([list(hashlib.sha256(s.encode()).digest()) for s in spans], dtype=torch.float32)

    encode = Mock(side_effect=vectors)
    options = dict(mode="joint_then_centered", int8=True, projection_rank=2)
    runtime = "b" * 64
    writer = EmbeddingWriter(atlas, tmp_path, encode)
    original, _ = writer.bind(data, **options)
    blob, receipt = writer.export_cache(runtime_sha256=runtime)
    assert load(blob)["vectors"].shape == (3, 32)
    writer.clear()
    with pytest.raises(ValueError, match="bind"):
        writer.export_cache(runtime_sha256=runtime)
    loaded = Atlas.load(tmp_path, atlas.encoder)
    encode.reset_mock()

    def restore(payload=blob, proof=receipt, digest=runtime):
        return EmbeddingWriter.restore_cache(loaded, tmp_path, encode, payload,
                                             receipt=proof, runtime_sha256=digest)

    with pytest.raises(ValueError, match="trusted receipt"):
        restore(blob[:-1])
    with pytest.raises(ValueError, match="trusted receipt"):
        restore(digest="c" * 64)
    with pytest.raises(ValueError, match="trusted receipt"):
        restore_embeddings(loaded, tmp_path, blob, receipt=receipt, runtime_sha256=runtime)
    invalid = save({"vectors": torch.ones(4, 32)})
    with pytest.raises(ValueError, match="layout"):
        restore(invalid, _receipt(invalid, original._binding.digest, runtime, writer=True))
    invalid = save({"vectors": torch.zeros(3, 32)})
    with pytest.raises(ValueError, match="vectors"):
        restore(invalid, _receipt(invalid, original._binding.digest, runtime, writer=True))
    resumed = restore()
    with pytest.raises(ValueError, match="runtime"):
        resumed.export_cache(runtime_sha256="c" * 64)
    unchanged, work = resumed.bind(data, **options)
    assert work.encoded == 0 and work.reused == 3 and work.duplicates == 1
    assert unchanged.export(runtime_sha256=runtime) == original.export(runtime_sha256=runtime)
    encode.assert_not_called()
    loaded.maintain(add_or_edit_sources=[("a", b"east")], withdraw_sources=["d"], persist_dir=tmp_path)
    with pytest.raises(ValueError, match="trusted receipt"):
        restore()
    with pytest.raises(RuntimeError, match="generation changed"):
        resumed.export_cache(runtime_sha256=runtime)
    data["a"] = b"east"
    del data["d"]
    current, _ = resumed.bind(data, **options)
    encode.assert_called_once_with(("east",))
    rebuilt = bind_embeddings(loaded, tmp_path, data, vectors, **options)
    assert current.export(runtime_sha256=runtime) == rebuilt.export(runtime_sha256=runtime)
    after = load(resumed.export_cache(runtime_sha256=runtime)[0])["vectors"]
    assert not any(torch.equal(row, vectors(["west"])[0]) for row in after)


def test_embedding_writer_reuses_content_and_recomputes_global_context(tmp_path):
    import torch
    from atlas.benchmarks.embedding_snapshot import EmbeddingWriter, EmbeddingWork
    from atlas.benchmarks.native_session import bind_embeddings

    atlas = Atlas()
    data = {"a": b"north coast", "b": b"west", "c": b"west", "d": b"inland"}
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    seen = []

    def encode(spans):
        seen.append(spans)
        return torch.tensor([list(hashlib.sha256(t.encode()).digest()) for t in spans], dtype=torch.float32)

    opts = dict(int8=True, projection_rank=2)
    writer = EmbeddingWriter(atlas, tmp_path, encode)
    old, work = writer.bind(data, **opts)
    assert seen == [("north coast", "west", "inland")]
    assert work == EmbeddingWork(4, 0, 3, 1, 3 * 32 * 4)
    data["c"] = b"west coast"
    atlas.maintain(add_or_edit_sources=[("c", data["c"])], persist_dir=tmp_path)
    updated, work = writer.bind(data, **opts)
    assert seen[1:] == [("west coast",)]
    assert work == EmbeddingWork(4, 3, 1, 0, 4 * 32 * 4)
    with pytest.raises(RuntimeError, match="generation changed"):
        old(torch.ones(32))
    rebuilt = bind_embeddings(atlas, tmp_path, data, encode, **opts)
    assert updated.export(runtime_sha256="a"*64) == rebuilt.export(runtime_sha256="a"*64)
    data.pop("a")
    atlas.maintain(withdraw_sources=["a"], persist_dir=tmp_path)
    seen.clear()
    current, work = writer.bind(data, **opts)
    assert not seen and work == EmbeddingWork(3, 3, 0, 0, 3 * 32 * 4)
    assert {p.source_id for p in current(torch.ones(32))} == set(data)
    with pytest.raises(ValueError, match="unverified"):
        writer.bind(dict(data, c=b"wrong"), **opts)
    assert not seen
    assert writer.bind(data, **opts)[1].encoded == 3
    writer.clear()
    assert writer.bind(data, **opts)[1].encoded == 3


@pytest.mark.parametrize("options", [{}, {"int8": True}, {"int8": True, "projection_rank": 2}])
def test_external_embedding_restore_keeps_rank_and_cross_source_links(tmp_path, monkeypatch, options):
    import torch
    from atlas.benchmarks import native_session as session

    data = {"a": b"coast", "b": b"west coast", "c": b"town"}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    vectors = torch.tensor([[1., 0., 0.], [1., .2, 0.], [0., 0., 1.]])
    original = session.bind_embeddings(atlas, tmp_path, data, lambda _: vectors, **options)
    first = original(vectors[0])[0]
    neighbors = original.neighbors(first)
    assert neighbors and all(p.source_id != first.source_id for p in neighbors)
    runtime = "a" * 64
    blob, receipt = original.export(runtime_sha256=runtime)
    loaded = Atlas.load(tmp_path, atlas.encoder)

    def restore(payload=blob, digest=runtime):
        return session.restore_embeddings(loaded, tmp_path, payload, receipt=receipt, runtime_sha256=digest)

    with monkeypatch.context() as guard:
        guard.setattr(session, "_verified_sources", lambda *a: pytest.fail("replayed source text"))
        guard.setattr(torch.linalg, "svd", lambda *a, **kw: pytest.fail("refitted projection"))
        restored = restore()
        assert restored.tensor_bytes == original.tensor_bytes
        assert restored.neighbors(first) == neighbors
        assert restored.plan(vectors[0], max_opens=2, max_bytes=100) == original.plan(
            vectors[0], max_opens=2, max_bytes=100)
        with pytest.raises(TypeError, match="pointer"):
            restored.neighbors(first.unit_id)
        with pytest.raises(ValueError):
            restored.neighbors(replace(first, sha256="0" * 64))
        assert all(restored(q) == original(q) for q in vectors)
        with pytest.raises(ValueError, match="trusted receipt"):
            restore(blob[:-1])
        with pytest.raises(ValueError, match="trusted receipt"):
            restore(digest="b" * 64)
    atlas.maintain(add_or_edit_sources=[("b", b"edit")], persist_dir=tmp_path)
    with pytest.raises(RuntimeError, match="generation changed"):
        restored.neighbors(first)
    with pytest.raises(RuntimeError, match="generation changed"):
        restored.plan(vectors[0], max_opens=2, max_bytes=100)
    with pytest.raises(RuntimeError, match="generation changed"):
        restored.export(runtime_sha256=runtime)
    with pytest.raises(ValueError, match="trusted receipt"):
        session.restore_embeddings(atlas, tmp_path, blob, receipt=receipt, runtime_sha256=runtime)


def test_verified_stream_resumes_without_replaying_or_reading_ahead(tmp_path):
    from itertools import islice
    from unittest.mock import Mock
    import torch
    from atlas.benchmarks.native_session import bind_embeddings
    from atlas.benchmarks.verified_opens import OpenLedger

    data = {"a": b"one", "b": b"two", "c": b"three", "d": b"four"}
    paths = {name: tmp_path / name for name in data}
    for name, path in paths.items():
        path.write_bytes(data[name])
    directory = tmp_path / "index"
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    rank = bind_embeddings(atlas, directory, data, lambda _: torch.eye(4), mode="raw")
    encode = Mock(side_effect=lambda q: [4., 3., 2., 1.] if q == "q" else [1., 2., 3., 4.])
    read = rank.evidence_reader(encode)
    refine = Mock(return_value="bridge")
    ledger = OpenLedger(paths, 4, 30)
    pending = read("q", ledger, stream=True, refine=refine, interleave=True)
    encode.assert_not_called()
    first = next(pending)
    assert ledger.calls == 1 and first[1] == b"one"
    refine.assert_not_called()
    middle = tuple(islice(pending, 2))
    assert [raw for _, raw in middle] == [b"four", b"two"]
    assert (ledger.calls, ledger.bytes_read) == (3, 10)
    refine.assert_called_once_with("q", (first,))
    assert [raw for _, raw in pending] == [b"three"]
    assert ledger.verified == 4
    assert encode.call_count == 2

    for action in ("close", "reuse", "edit"):
        ledger = OpenLedger(paths, 4, 30)
        pending = read("q", ledger, stream=True, refine=refine)
        next(pending)
        if action == "close":
            pending.close()
        elif action == "reuse":
            ledger.open("a", 0, 3, first[0].sha256)
            with pytest.raises(RuntimeError, match="ledger changed"):
                next(pending)
        else:
            atlas.maintain(add_or_edit_sources=[("b", b"edited")], persist_dir=directory)
            with pytest.raises(RuntimeError, match="generation changed"):
                next(pending)
        assert ledger.calls == (2 if action == "reuse" else 1)
        assert refine.call_count == 1


def test_shared_projection_changes_only_verified_refinements(tmp_path, monkeypatch):
    from unittest.mock import Mock
    import torch
    from safetensors.torch import load, save
    from atlas.benchmarks.embedding_snapshot import _receipt
    from atlas.benchmarks.native_session import bind_embeddings, restore_embeddings
    from atlas.benchmarks.verified_opens import OpenLedger

    data = {"a": b"bay harbor", "b": b"bay harbor west", "c": b"town", "d": b"field"}
    paths = {name: tmp_path / name for name in data}
    for name, path in paths.items():
        path.write_bytes(data[name])
    atlas = Atlas()
    directory = tmp_path / "index"
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    encode = Mock(return_value=torch.eye(4))
    options = dict(mode="joint_then_centered", int8=True)
    with pytest.raises(ValueError, match="projection_rank"):
        bind_embeddings(atlas, directory, data, encode, **options)
    fit = Mock(wraps=torch.linalg.svd)
    monkeypatch.setattr(torch.linalg, "svd", fit)
    rank = bind_embeddings(atlas, directory, data, encode, projection_rank=4, **options)
    encode.assert_called_once()
    runtime = "b" * 64
    blob, receipt = rank.export(runtime_sha256=runtime)
    restored = restore_embeddings(atlas, directory, blob, receipt=receipt, runtime_sha256=runtime)
    fit.assert_called_once()
    assert rank.tensor_bytes == restored.tensor_bytes == 4 * 4 + 3 * 4 * (4 + 4)
    query = [1., 0., .2, 0.]
    for arm in (rank, restored):
        read = arm.evidence_reader(lambda _: query)
        fixed = read("q", OpenLedger(paths, 2, 50))
        refined = read("q", OpenLedger(paths, 2, 50), refine=lambda q, opened: q, interleave=True)
        assert [p.source_id for p, _ in fixed] == ["a", "b"]
        assert [p.source_id for p, _ in refined] == ["a", "c"]

    tensors = load(blob)
    tensors["follow_scales"][0] = 0
    malformed = save(tensors)
    with pytest.raises(ValueError, match="packed embedding"):
        restore_embeddings(atlas, directory, malformed, runtime_sha256=runtime,
                           receipt=_receipt(malformed, rank._binding.digest, runtime))


def test_external_embedding_harness_verifies_snapshot_and_vector_contract(tmp_path):
    import torch
    from atlas.benchmarks.native_session import bind_embeddings

    data = {"z": b"north", "a": b"west coast", "b": b"coast harbor"}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    received = []

    def encode(spans):
        received.append(spans)
        return torch.eye(3)

    rank = bind_embeddings(atlas, tmp_path, data, encode)
    assert rank([0., 1., 0.], k=1)[0].source_id == "b"
    assert rank([0., 0., 2.], k=1)[0].source_id == "z"
    assert received == [("west coast", "coast harbor", "north")]
    packed = bind_embeddings(atlas, tmp_path, data, encode, int8=True, projection_rank=2)
    assert packed.tensor_bytes == 3 * 4 + 3 * (2 + 4) + 2 * (3 + 4)
    assert packed([0., 1., 0.], k=1)[0].source_id == "b"
    with pytest.raises(ValueError, match="int8"):
        bind_embeddings(atlas, tmp_path, data, encode, projection_rank=2)
    for invalid in ([0., 0., 0.], [1., float("nan"), 1.], [1., 0.], [0, 1, 0]):
        with pytest.raises(ValueError):
            rank(invalid)
    for mode in ("raw", "centered"):
        control = bind_embeddings(atlas, tmp_path, data, encode, mode=mode)
        assert control([1., 0., 0.], k=1)[0].source_id == "a"
    with pytest.raises(ValueError):
        bind_embeddings(atlas, tmp_path, data, lambda _: torch.eye(2))
    with pytest.raises(ValueError, match="unverified"):
        bind_embeddings(atlas, tmp_path, dict(data, b=b"edited"), encode)
    atlas.maintain(add_or_edit_sources=[("a", b"changed")])
    with pytest.raises(RuntimeError, match="generation changed"):
        rank([1., 0., 0.])
    with pytest.raises(RuntimeError, match="generation changed"):
        packed([1., 0., 0.])


def test_joint_values_receive_incoming_context_in_pointer_order():
    from types import SimpleNamespace
    import torch
    from scipy.sparse import csr_matrix
    from atlas.benchmarks.native_value_index import ValueIndex

    index = SimpleNamespace(pointers=("a", "b", "c", "d"))
    # b and d point at a, but d has no covered vector. c is isolated.
    graph = SimpleNamespace(index=index, links=csr_matrix(([.8, .2], ([1, 3], [0, 0])), shape=(4, 4)))
    rows = torch.eye(3)
    table = ValueIndex.from_centered(("b", "c", "a"), rows, torch.zeros(3))
    joint = table.joint(graph)
    assert joint.center is table.center
    assert torch.equal(rows, torch.eye(3)) and torch.equal(joint.rows[:2], rows[:2])
    assert torch.allclose(joint.rows[2], torch.nn.functional.normalize(rows[2] + .4 * rows[0], dim=0))
    with pytest.raises(ValueError, match="cover"):
        ValueIndex.from_centered(("b", "c", "other"), rows, table.center).joint(graph)


def test_phrase_graph_routes_from_fifth_seed_within_original_budget(tmp_path, monkeypatch):
    from atlas.benchmarks import native_musique_navigation as replay

    data = {f"s{i:02d}": f"harbor unique{i} word{i} token{i}".encode() for i in range(16)}
    data["s04"] = b"harbor crimson ferry pier"
    data["target"] = b"crimson ferry pier"
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    navigate = bind_navigation(atlas, tmp_path, data, phrase_graph=True)
    options = dict(method="phrase_reserved", max_opens=16, max_bytes=16384)
    base = navigate("harbor", method="two_pass", max_opens=16, max_bytes=16384)
    row = navigate("harbor", **options)
    assert len(base) == len(row) == len(set(row)) == 16
    assert row[:12] == base[:12]
    assert all(p.source_id != "target" for p in base)
    assert row[12].source_id == "target"
    assert sum(p.byte_end - p.byte_start for p in row) <= sum(p.byte_end - p.byte_start for p in base)
    assert not navigate("absent", **options)
    assert not navigate("harbor", **(options | {"max_bytes": 1}))
    with pytest.raises(ValueError, match="phrase_graph"):
        navigate("harbor", ranked=base, **options)
    atlas.maintain(add_or_edit_sources=[("target", b"changed")])
    with pytest.raises(RuntimeError, match="generation changed"):
        navigate("harbor", **options)
    monkeypatch.setattr(replay, "_panel", lambda *a, **kw: (data, [("harbor", {"target", "s04"})], set()))
    with pytest.raises(ValueError, match="phrase graph"):
        replay.run(None, phrase_graph=True)
    report = replay.run(None, development=True, phrase_graph=True, prefix_diagnostics=True)
    cap = report["prefix_completion"]["caps"]["16/16384"]
    assert cap["phrase_reserved"]["paired"]["two_pass"] == [1, 0]
    assert {"unigram_reserved", "shuffled_phrase_reserved"} <= cap.keys()


def test_paired_follow_counts_passage_overlap_for_helpful_and_unjudged_hits():
    from atlas.benchmarks.native_evidence_competition import _paired_follow

    # The passage adds one required span and also displaces the other.
    counts = _paired_follow([0], [1, *range(2, 17), 0], [1, 2, 3, 4], [0, 1], [0, 1], [2])
    assert counts["new_required"] == counts["required_in_passage_rank"] == 1
    assert counts["new_unjudged"] == counts["crowded_new_unjudged"] == 14
    assert counts["unjudged_in_passage_rank"] == counts["crowded_in_passage_rank"] == 2
    assert counts["crowded"] == counts["blend_gains"] == 1
    assert not counts["before"] and not counts["after"]
    assert _paired_follow([0], [0, 1], [1], [0], [0, 1], [2])["blend_losses"] == 1


def test_candidate_competition_matches_all_source_subsets():
    from collections import namedtuple
    from itertools import product
    from atlas.benchmarks.native_evidence_competition import completion_curve

    Pointer = namedtuple("Pointer", "source_id part")
    ranked = [Pointer(name, i) for i, name in enumerate("axnyxzbz")]
    required, negative = {ranked[0], ranked[6]}, {ranked[2]}
    # At k=5 both x spans fit together, but x plus y does not.
    for k in (2, 3, 4, 5, 6, 7):
        curve = completion_curve(ranked, required, negative, k)
        for p, actual in zip((0, .25, .5, .75, 1), curve, strict=True):
            expected = 0.
            for bits in product((0, 1), repeat=3):
                extra = {name for name, keep in zip("xyz", bits) if keep}
                visible = [r for r in ranked if r in required | negative or r.source_id in extra]
                if required.issubset(visible[:k]):
                    expected += p ** sum(bits) * (1 - p) ** (3 - sum(bits))
            assert actual == pytest.approx(expected)
    assert not completion_curve(ranked[:6], required, negative).any()


def test_verified_follow_up_charges_first_span_and_rejects_tampering(tmp_path):
    from atlas.benchmarks.verified_opens import OpenLedger, follow_verified

    data = {"first": b"ferry terminal", "next": b"terminal at the pier", "tail": b"unused passage"}
    paths = {n: tmp_path / n for n in data}
    for n, f in paths.items():
        f.write_bytes(data[n])
    atlas = Atlas()
    directory = tmp_path / "index"
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    navigate = bind_navigation(atlas, directory, data)
    pointers = {p.source_id: p for p in atlas.snapshot.pointers}
    seed = pointers["first"]
    seen = []

    def rank(text):
        seen.append(text)
        return [seed, pointers["next"], pointers["next"], pointers["tail"]]

    for condition in (False, True):
        ledger = OpenLedger(paths, 3, len(data["first"] + data["next"]))
        opened = follow_verified(ledger, seed, "where?", rank, navigate, condition=condition)
        assert [raw for _, raw in opened] == [data["first"], data["next"]]
        assert ledger.verified == ledger.calls == 2
        assert ledger.bytes_read == ledger.max_bytes
    assert seen == ["where?", "where?\nAlready read passage:\nferry terminal"]
    assert len(follow_verified(OpenLedger(paths, 1, 100), seed, "where?", rank, navigate)) == 1
    assert len(follow_verified(OpenLedger(paths, 3, 100), seed, "where?", lambda _: (), navigate)) == 1
    paths["first"].write_bytes(b"wrong terminal")
    with pytest.raises(RuntimeError, match="unverified"):
        follow_verified(OpenLedger(paths, 3, 100), seed, "where?", rank, navigate)
    assert len(seen) == 2


def test_reserved_harness_charges_once_and_checks_the_bound_generation(tmp_path):
    from atlas.benchmarks.verified_opens import OpenLedger, follow_reserved

    data = {f"base{i:02}": b"ferry route" for i in range(16)}
    data.update(extra=b"new harbor!", large=b"longer harbor passage " * 3)
    paths = {n: tmp_path / n for n in data}
    for name, path in paths.items():
        path.write_bytes(data[name])
    atlas = Atlas()
    directory = tmp_path / "index"
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    navigate = bind_navigation(atlas, directory, data)
    baseline = navigate("ferry", method="two_pass", max_bytes=16384, max_opens=16)
    assert len(baseline) == 16
    pointers = {p.source_id: p for p in atlas.snapshot.pointers}
    extra = pointers["extra"]
    prompts = []

    def rank(text):
        prompts.append(text)
        return (baseline[0], pointers["large"], extra, extra)

    ledger = OpenLedger(paths, 16, 16384)
    opened = follow_reserved(ledger, "ferry", rank, navigate)
    assert prompts == ["ferry\nAlready read passage:\nferry route"]
    assert tuple(p for p, _ in opened) == (*baseline[:12], extra, *baseline[12:15])
    assert ledger.calls == ledger.verified == 16
    assert ledger.bytes_read == 16 * len(b"ferry route")
    with pytest.raises(ValueError, match="fresh"):
        follow_reserved(ledger, "ferry", rank, navigate)
    short = follow_reserved(OpenLedger(paths, 12, 16384), "ferry", rank, navigate)
    assert len(short) == 12 and len(prompts) == 1
    unchanged = follow_reserved(OpenLedger(paths, 16, 16384), "ferry", lambda _: (), navigate)
    assert tuple(p for p, _ in unchanged) == baseline
    paths[baseline[0].source_id].write_bytes(b"wrong route")
    with pytest.raises(RuntimeError, match="unverified"):
        follow_reserved(OpenLedger(paths, 16, 16384), "ferry", rank, navigate)
    assert len(prompts) == 1
    paths[baseline[0].source_id].write_bytes(b"ferry route")

    def edit(text):
        assert text == "ferry"
        atlas.maintain(add_or_edit_sources=[("extra", b"changed")])
        return (extra,)

    ledger = OpenLedger(paths, 16, 16384)
    with pytest.raises(RuntimeError, match="generation changed"):
        follow_reserved(ledger, "ferry", edit, navigate, condition=False)
    assert ledger.calls == ledger.verified == 12


def test_resident_evidence_reader_binds_budget_and_rejects_retired_reads(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from atlas.benchmarks.native_session import NativeSession, _verified_sources
    from atlas.benchmarks.verified_opens import OpenLedger
    from atlas.custody import Pin

    data = {f"base{i:02}": b"ferry route" for i in range(16)}
    data["extra"] = b"new harbor!"
    paths = {n: tmp_path / n for n in data}
    for name, path in paths.items():
        path.write_bytes(data[name])
    atlas = Atlas()
    directory = tmp_path / "index"
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    binding, _ = _verified_sources(atlas, directory, data, True)
    extra = next(p for p in atlas.snapshot.pointers if p.source_id == "extra")
    session = NativeSession(None, None, None, max_total_tokens=8192)

    def publish(version, binding):
        old = session._worlds.head()
        world = SimpleNamespace(version=version, binding=binding)
        assert session._worlds.publish(old, Pin(old.epoch, old.version + 1, world))

    publish("unranked", binding)
    with pytest.raises(ValueError, match="enable_ranking"):
        session.evidence_reader(version="unranked")
    binding = binding._replace(value_index=object())
    publish("first", binding)
    session.rank = Mock(return_value=(extra,))
    read = session.evidence_reader(version="first")
    ledger = OpenLedger(paths, 16, 16384)
    opened = read("ferry", ledger)
    assert opened[12] == (extra, data["extra"])
    assert ledger.calls == ledger.verified == 16
    assert ledger.bytes_read == 16 * len(data["extra"])
    session.rank.assert_called_once_with("ferry\nAlready read passage:\nferry route", version="first", k=16)
    with pytest.raises(ValueError, match="fresh"):
        read("ferry", ledger)

    again = Mock(return_value=(extra,))
    session.rank_with_followup = Mock(return_value=((), again))
    weighted = session.evidence_reader(version="first", gamma=2., gate_weighted=True)
    assert len(weighted("ferry", OpenLedger(paths, 12, 16384))) == 12
    session.rank_with_followup.assert_not_called()
    assert weighted("ferry", OpenLedger(paths, 16, 16384)) == opened
    session.rank_with_followup.assert_called_once_with("ferry", version="first", gamma=2., gate_weighted=True, k=16)
    again.assert_called_once_with("ferry\nAlready read passage:\nferry route")

    class RetireOnLastRead(OpenLedger):
        def open(self, *args):
            raw = super().open(*args)
            if self.calls == self.max_calls:
                session.invalidate()
            return raw

    ledger = RetireOnLastRead(paths, 16, 16384)
    with pytest.raises(RuntimeError, match="retired"):
        read("ferry", ledger)
    assert ledger.calls == ledger.verified == 16
    publish("replacement", binding)
    unused = OpenLedger(paths, 12, 16384)
    with pytest.raises(RuntimeError, match="retired"):
        weighted("ferry", unused)
    assert unused.calls == 0
    replacement = session.evidence_reader(version="replacement")

    class EditOnFirstRead(OpenLedger):
        def open(self, *args):
            raw = super().open(*args)
            atlas.maintain(add_or_edit_sources=[("extra", b"changed")])
            return raw

    interrupted = EditOnFirstRead(paths, 12, 16384)
    with pytest.raises(RuntimeError, match="generation changed"):
        replacement("ferry", interrupted)
    assert interrupted.calls == interrupted.verified == 1


def test_latent_evidence_without_lexical_overlap_or_a_follow_index(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from atlas.benchmarks.native_session import NativeSession, _verified_sources
    from atlas.benchmarks.verified_opens import OpenLedger
    from atlas.custody import Pin

    data = {"a": b"passenger vessel departure", "b": b"wharf", "c": b"pier"}
    paths = {n: tmp_path / n for n in data}
    for name, path in paths.items():
        path.write_bytes(data[name])
    atlas = Atlas()
    directory = tmp_path / "index"
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    binding, _ = _verified_sources(atlas, directory, data, True)
    binding = binding._replace(value_index=object())
    a, b, c = sorted(atlas.snapshot.pointers, key=lambda p: p.source_id)
    session = NativeSession(None, None, None, max_total_tokens=8192)
    question = "Where can I board a ferry?"
    session.rank = Mock(return_value=(a, b, b, c))

    def publish(version, source):
        pin = session._worlds.head()
        world = SimpleNamespace(version=version, binding=source)
        assert session._worlds.publish(pin, Pin(pin.epoch, pin.version + 1, world))

    publish("both", binding)
    reserved = session.evidence_reader(version="both")
    fallback = session.evidence_reader(version="both", strategy="reserved_or_latent")
    assert reserved(question, OpenLedger(paths, 16, 16384)) == ()
    assert fallback("wharf", OpenLedger(paths, 1, 5)) == ((b, data["b"]),)
    session.rank.assert_not_called()
    ledger = OpenLedger(paths, 2, 9)
    assert fallback(question, ledger) == ((b, data["b"]), (c, data["c"]))
    session.rank.assert_called_once_with(question, version="both", k=16)
    assert ledger.calls == ledger.verified == 2 and ledger.bytes_read == 9
    assert ledger.budget_denied == 0

    publish("direct", binding._replace(follow_index=None))
    with pytest.raises(ValueError, match="enable_follow"):
        session.evidence_reader(version="direct")
    direct = session.evidence_reader(version="direct", strategy="latent")
    assert direct(question, OpenLedger(paths, 0, 9)) == ()
    assert session.rank.call_count == 1
    assert direct(question, OpenLedger(paths, 1, 5)) == ((b, data["b"]),)
    session.rank.return_value = ()
    assert direct("wharf", OpenLedger(paths, 1, 5)) == ()
    session.rank.return_value = (b, replace(c, data_version=c.data_version + 1))
    unused = OpenLedger(paths, 1, 5)
    with pytest.raises(RuntimeError, match="generation"):
        direct(question, unused)
    assert unused.calls == 0
    session.rank.return_value = (b,)
    paths["b"].write_bytes(b"wrong")
    with pytest.raises(RuntimeError, match="unverified"):
        direct(question, unused)
    assert unused.rejected == 1

    follow = session.evidence_reader(version="direct", strategy="latent_follow")
    session.rank.reset_mock()
    with pytest.raises(RuntimeError, match="unverified"):
        follow(question, OpenLedger(paths, 2, 9))
    assert session.rank.call_count == 1
    paths["b"].write_bytes(data["b"])
    session.rank.reset_mock()
    session.rank.side_effect = [(a, b), (b, a, c, c)]
    ledger = OpenLedger(paths, 3, 9)
    assert follow(question, ledger) == ((b, data["b"]), (c, data["c"]))
    assert ledger.verified == ledger.calls == 2 and ledger.bytes_read == 9
    prompt = question + "\nAlready read passage:\nwharf"
    assert [call.args for call in session.rank.call_args_list] == [(question,), (prompt,)]
    session.rank.side_effect = [(b,), (b,), (), (a,), (b, c), ()]
    assert follow(question, OpenLedger(paths, 1, 9)) == ((b, data["b"]),)
    assert follow(question, OpenLedger(paths, 2, 5)) == ((b, data["b"]),)
    assert follow(question, OpenLedger(paths, 2, 9)) == ()
    assert follow(question, OpenLedger(paths, 2, 9)) == ()
    assert follow(question, OpenLedger(paths, 2, 9)) == ((b, data["b"]),)

    search = Mock(return_value=iter((b, a, c)))
    with pytest.raises(ValueError, match="callable"):
        session.evidence_reader(version="direct", strategy="latent_search")
    with pytest.raises(ValueError, match="callable"):
        session.evidence_reader(version="direct", strategy="latent", search=search)
    hybrid = session.evidence_reader(version="direct", strategy="latent_search", search=search)
    session.rank.reset_mock()
    session.rank.side_effect = [(a, b), (b,), (), (b,), (b,)]
    ledger = OpenLedger(paths, 2, 9)
    assert hybrid(question, ledger) == ((b, data["b"]), (c, data["c"]))
    session.rank.assert_called_once_with(question, version="direct", k=16)
    assert ledger.verified == 2 and ledger.bytes_read == 9
    assert hybrid(question, OpenLedger(paths, 1, 9)) == ((b, data["b"]),)
    assert hybrid(question, OpenLedger(paths, 2, 9)) == ()
    search.assert_called_once_with(prompt)
    search.return_value = iter((c, replace(b, data_version=b.data_version + 1)))
    ledger = OpenLedger(paths, 2, 9)
    with pytest.raises(RuntimeError, match="generation"):
        hybrid(question, ledger)
    assert ledger.calls == 1
    search.return_value = (c,) * 17
    with pytest.raises(ValueError, match="at most 16"):
        hybrid(question, OpenLedger(paths, 2, 9))

    again = Mock(return_value=(c,))
    session.rank_with_followup = Mock(return_value=((b,), again))
    biased = session.evidence_reader(version="direct", strategy="latent_follow", gamma=1., gate_weighted=True)
    assert biased(question, OpenLedger(paths, 2, 9)) == ((b, data["b"]), (c, data["c"]))
    session.rank_with_followup.assert_called_once_with(question, version="direct", gamma=1., gate_weighted=True, k=16)
    again.assert_called_once_with(prompt)
    again.return_value = (replace(c, data_version=c.data_version + 1),)
    ledger = OpenLedger(paths, 2, 9)
    with pytest.raises(RuntimeError, match="generation"):
        biased(question, ledger)
    assert ledger.calls == 1

    def retire(_):
        publish("next", binding)
        return (c,)

    again.side_effect = retire
    ledger = OpenLedger(paths, 2, 9)
    with pytest.raises(RuntimeError, match="retired"):
        biased(question, ledger)
    assert ledger.calls == 1


def test_value_neighbors_exclude_entire_source_and_abstain_on_zero_signal():
    import torch
    from atlas.benchmarks.native_value_index import ValueIndex
    from atlas.snapshot import Pointer

    pointers = tuple(Pointer(i, source, "v", i, i + 1, "hash", 1, 1)
                     for i, source in enumerate(("a", "a", "b", "c", "d", "e")))
    rows = torch.zeros(6, 1024)
    rows[:, :2] = torch.tensor([[1, 0], [1, 0], [1, 1], [1, -1], [-4, 0], [0, 0]])
    index = ValueIndex(pointers, rows)
    assert index.neighbors(pointers[0], 1) == pointers[2:3]
    assert index.neighbors(pointers[0], 20) == pointers[2:4]
    assert index.neighbors(pointers[-1], 3) == ()
    with pytest.raises(ValueError, match="generation"):
        index.neighbors(replace(pointers[0], data_version=2), 1)
    with pytest.raises(ValueError, match="positive"):
        index.neighbors(pointers[0], True)


def test_disjoint_question_rescues_require_all_sources_and_keep_the_main_denominator():
    from atlas.benchmarks.native_musique_navigation import _grade

    data = {"a": b"harbor", "b": b"tram", "c": b"closed", "d": b"harbor terminal"}
    cases = [("harbor", {"a", "b"})] * 3 + [("harbor", {"a", "c"}), ("harbor", {"a", "d"})]

    def read(names):
        return {n: [(0, len(data[n]))] for n in names}, sum(len(data[n]) for n in names), len(names)

    results = dict(two_pass=list(map(read, ("a", "ab", "", "a", "a"))),
                   bm25=[read("a")] * 5,
                   matched=list(map(read, ("ab", "b", "a", "ac", "ad"))))
    report = _grade(results, data, cases, {"c"})
    gap = report["disjoint_questions"]
    assert report["questions"] == 5 and report["arms"]["matched"]["all_complete"] == 2
    assert gap["questions"] == gap["with_bm25_read"] == 3
    assert gap["changed_excluded"] == 1
    assert gap["arms"]["two_pass"]["missing_only_disjoint"] == 1
    assert gap["arms"]["matched"] == dict(complete=1, missing_only_disjoint=1, wins=1, losses=1)


def test_navigation(tmp_path):
    data = {"one": b"Where does the ferry depart? Follow the waterfront path.",
            "two": b"Historic waterfront path leads to the harbor terminal.",
            "three": b"The terminal is beside a public library."}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    with pytest.raises(ValueError, match="unverified"):
        bind_navigation(atlas, tmp_path, dict(data, one=b"changed"))
    navigate = bind_navigation(atlas, tmp_path, data)
    query = "ferry"
    limit = sum(map(len, data.values()))
    hits = navigate(query, max_bytes=limit)
    assert hits[0].source_id == "one"
    assert any(p.source_id == "two" for p in hits)
    assert len({p.unit_id for p in hits}) == len(hits)
    for p in hits:
        assert hashlib.sha256(data[p.source_id][p.byte_start:p.byte_end]).hexdigest() == p.sha256
    for method in ("local", "region", "bm25"):
        for cap in (1, len(data["one"]), limit):
            row = navigate(query, max_bytes=cap, method=method)
            assert sum(p.byte_end - p.byte_start for p in row) <= cap
    assert not navigate("zzzzzzzzzzzz", max_bytes=limit)
    assert navigate(query, max_bytes=limit, method="bm25", linked=False) == hits[:1]
    expanded = navigate(ranked=hits[:1], max_bytes=limit, max_opens=2)
    assert [p.source_id for p in expanded] == ["one", "two"]
    assert expanded == navigate(query, method="bm25", max_bytes=limit)
    assert navigate(ranked=hits, max_bytes=limit, max_opens=1) == hits[:1]
    assert navigate(ranked=hits[::-1] * 2, linked=False, max_bytes=limit) == hits[::-1]
    assert not navigate(ranked=(), max_bytes=limit)
    with pytest.raises(ValueError, match="generation"):
        navigate(ranked=[hits[0], replace(hits[0], sha256="0" * 64)], max_opens=1, max_bytes=limit)
    with pytest.raises(ValueError):
        navigate(query, ranked=hits, max_bytes=limit)
    with pytest.raises(ValueError):
        navigate(query, max_opens=0, max_bytes=limit)
    with pytest.raises(ValueError):
        navigate(query, max_bytes=True)
    atlas.maintain(add_or_edit_sources=[("three", b"Replaced.")])
    with pytest.raises(RuntimeError, match="generation changed"):
        navigate(query, max_bytes=limit)


def test_paired_navigation_rewards_a_shared_term_and_missing_query_word(tmp_path):
    data = {"anchor": b"lighthouse lighthouse lantern beacon maritime",
            "other": b"maritime coast history chart records",
            "bridge": b"lantern maritime village harbor coast",
            "distractor": b"beacon lighthouse tower ancient island"}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    navigate = bind_navigation(atlas, tmp_path, data)
    q = "lighthouse beacon coast"
    opts = dict(method="paired", max_bytes=1024)
    row = navigate(q, max_opens=2, **opts)
    assert [p.source_id for p in row] == ["anchor", "bridge"]
    assert navigate(q, max_opens=1, **opts) == row[:1]
    assert navigate("zzzzzz", max_opens=2, **opts) == ()
    with pytest.raises(ValueError, match="directional"):
        navigate(q, max_opens=2, linked=True, **opts)


def test_whole_paragraph_coverage():
    from atlas.benchmarks.native_musique_navigation import _complete

    assert _complete([(3, 7), (0, 4), (7, 11)], 11)
    assert not _complete([(0, 4), (5, 11)], 11)
    assert not _complete([(0, 10)], 11)


def test_blind_tail_headroom_charges_actual_spend_and_retained_supports(tmp_path):
    from atlas.benchmarks.native_follow import FollowIndex, NavigationIndex
    from atlas.benchmarks.native_musique_navigation import _tail_headroom

    data = {str(i): f"paragraph {i:02}".encode() for i in range(17)}
    data["large"] = b"longer than two tail paragraphs together"
    paths = {n: tmp_path / n for n in data}
    for n, f in paths.items():
        f.write_bytes(data[n])
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()))
    index = NavigationIndex(FollowIndex(atlas.snapshot.pointers, data))
    pointers = {p.source_id: p for p in index.pointers}
    base = tuple(pointers[str(i)] for i in range(14))
    cases = [("q", s) for s in ({"1"}, {"2", "13"}, {"12", "14"}, {"large"},
                                {"14", "15", "16"}, {"14", "15"}, {"3"})]
    rows = [base] * 5 + [base[:12] + (pointers["large"],), base]
    eligible = [({"12": [(0, len(data["12"]))]}, 12, 1)] * len(rows)
    assert _tail_headroom(paths, index, data, cases, {"3"}, rows, eligible) == {
        "repairable_beyond_order": 1,
        "protected": 1, "at_risk": 1, "repairable": 1, "needs_2": 1,
        "byte_cap": 1, "both_caps": 1, "open_cap": 1, "changed": 1}


def test_reach_counts_unique_candidates_and_separates_new_evidence_from_reranking(tmp_path):
    from types import SimpleNamespace
    from atlas.benchmarks.native_musique_navigation import _grade, _read, _reach

    data = {str(i): f"paragraph {i}".encode() for i in range(66)}
    paths = {n: tmp_path / n for n in data}
    for n, f in paths.items():
        f.write_bytes(data[n])
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()))
    ptrs = sorted(atlas.snapshot.pointers, key=lambda p: int(p.source_id))
    index = SimpleNamespace(pointers=ptrs, _pair_order=lambda *a, **kw: [0, 0, *range(1, 65)])
    cases = [("ferry", {str(i)}) for i in (63, 64, 65)]
    pools = _reach(paths, index, cases)
    results = {"reader": [_read(paths, [ptrs[i]]) for i in (63, 64, 65)]}
    report = _grade(results, data, cases, set(), pools=pools)
    assert [v["all_complete"] for v in report["selection_ceilings"].values()] == [1, 2, 3]
    assert report["arms"]["reader"]["sets_beyond_64"] == 2
    assert report["arms"]["reader"]["sets_beyond_order"] == 1
    assert report["arms"]["reader"]["disjoint_beyond_order"] == 1
    assert _grade(results, data, cases, {"65"}, pools=pools)["arms"]["reader"]["beyond_order"] == 0
    with pytest.raises(ValueError, match="fit"):
        _reach(paths, index, [("ferry", set(data))])


def test_first_hop_oracle_charges_seed_and_grades_other_evidence_separately(tmp_path):
    from atlas.benchmarks.native_follow import FollowIndex, NavigationIndex
    from atlas.benchmarks.native_musique_navigation import _first_hop_rows, _grade, _read

    data = {"start": b"lighthouse harbor", "next": b"harbor pier",
            **{f"other{i}": b"ferry schedule" for i in range(16)}}
    paths = {name: tmp_path / name for name in data}
    for name, path in paths.items():
        path.write_bytes(data[name])
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()))
    index = NavigationIndex(FollowIndex(atlas.snapshot.pointers, data))
    blind = index.shortlist("ferry", 16384, "two_pass", False, max_opens=16)
    fixed, expanded = _first_hop_rows(index, "ferry", "start", blind)
    assert len(fixed) == len(expanded) == 16
    assert fixed[0] == expanded[0] and fixed[0].source_id == "start"
    results = {name: [_read(paths, row)] for name, row in
               (("two_pass", blind), ("oracle_fixed", fixed), ("oracle_expanded", expanded))}
    report = _grade(results, data, [("ferry", {"start", "next"})], set(), ["start"])
    assert report["remaining_disjoint"] == 1
    assert report["arms"]["oracle_fixed"]["remaining_complete"] == 0
    assert report["arms"]["oracle_expanded"]["remaining_disjoint_complete"] == 1
    assert report["arms"]["oracle_expanded"]["oracle_fixed_wins_losses"] == [1, 0]


def test_second_pass_can_reach_a_span_without_question_words(tmp_path):
    data = {"seed": b"ferry departure pier lighthouse",
            "direct": b"ferry timetable terminal",
            "pair": b"pier timetable weather",
            "bridge": b"lighthouse harbor records",
            "later": b"market garden lighthouse"}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    navigate = bind_navigation(atlas, tmp_path, data)
    opts = dict(method="two_pass", max_bytes=512, max_opens=4)
    hits = navigate("ferry departure timetable", **opts)
    assert [p.source_id for p in hits] == ["seed", "direct", "pair", "bridge"]
    assert not navigate("zzzzzz", **opts)
    assert not navigate("ferry departure timetable", ranked=(), **opts)
    # A disjoint external seed must stay first, even with no lexical route.
    row = navigate("zzzzzz", ranked=[hits[3], hits[3], hits[1]], **opts)
    assert row[:2] == (hits[3], hits[1])
    assert len(set(row)) == len(row)
    with pytest.raises(ValueError, match="generation"):
        navigate("ferry", ranked=[*hits, replace(hits[0], byte_end=1)], **opts)


def test_training_separation_removes_whole_records_even_for_shared_distractors():
    from atlas.benchmarks.native_musique_navigation import _separate_records

    def record(key, title, text, question):
        return dict(id=key, question=question, paragraphs=[
            dict(title=key, paragraph_text=key, is_supporting=True),
            dict(title=title, paragraph_text=text, is_supporting=False)])

    reserved = [record("a", "Ferry pier", "Shared passage", "What time?")]
    fresh = record("b", "Harbor", "Other", "Where?")
    records = [fresh, record("c", " FERRY   Pier", "Other", "When?"),
               record("d", "Port", "shared\nPassage", "How?"),
               record("e", "Pier", "New", "what TIME?"), *reserved]
    assert list(_separate_records(records, reserved)) == [fresh]


def test_development_split_excludes_replay_and_filters_fit_and_foreign(tmp_path, monkeypatch):
    import json
    from atlas.benchmarks import native_musique_navigation as replay

    ids = sorted(map(str, range(849)), key=lambda i: hashlib.sha256(i.encode()).digest())
    rows = []
    for i, key in enumerate(ids):
        # 136 early records share a distractor with validation. Their
        # non-overlapping paragraphs can still supply the foreign control.
        title = " T768 " if 512 <= i < 648 else f"d{i}"
        rows.append(dict(id=key, question=f"Q{i}", answer="response", paragraphs=[
            dict(idx=0, title=f"t{i}", paragraph_text=f"body {i}", is_supporting=True),
            dict(idx=1, title=title, paragraph_text=f"other {i}", is_supporting=False)]))
    path = tmp_path / "train.jsonl"
    path.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in reversed(rows)))
    monkeypatch.setattr(replay, "TRAIN", hashlib.sha256(path.read_bytes()).hexdigest())
    pool = {}
    fit, train, _, _ = replay._panel(path, 0, development=True, training=True)
    val, cases, _ = replay._panel(path, 0, development=True, foreign_pool=pool)
    assert [q for q, _ in train] == [f"Q{i}" for i in range(648, 768)]
    assert [q for q, _ in cases] == [f"Q{i}" for i in range(768, 848)]
    assert not set(fit) & set(val) and not set(pool) & (set(fit) | set(val))
    assert set(pool.values()) == {f"t{i}\nbody {i}".encode() for i in range(512, 648)} | {
        b"t848\nbody 848", b"d848\nother 848"}
    with pytest.raises(ValueError, match="panel 0"):
        replay._panel(path, 1, development=True)


def test_training_panel_keeps_unjudged_documents_out_of_negatives(monkeypatch):
    from atlas.benchmarks import native_musique_navigation as replay

    data = {"a": b"first document", "b": b"second document", "c": b"unjudged", "d": b"redacted"}
    cases = [("first question", {"a"}), ("changed question", {"d"})]
    supervision = [("answer", {"b", "d"}), ("other answer", {"c"})]
    monkeypatch.setattr(replay, "_panel", lambda *args, **kw: (data, cases, {"d"}, supervision))
    docs, pairs, plan = replay.training_panel(None, 0, temperature=.1, weight=1.)
    assert docs == [v.decode() for v in data.values()]
    assert pairs == [("first question", "answer")]
    assert {p.source_id for p in plan.pointers} == set(data)
    positives, negatives = plan.labels["first question"]
    assert {p.source_id for p in positives} == {"a"}
    assert {p.source_id for p in negatives} == {"b"}


def test_first_read_preference_preserves_all_required_evidence(monkeypatch):
    from atlas.benchmarks import native_musique_navigation as replay

    data = {"a": b"harbor", "b": b"junction", "c": b"distractor"}
    cases = [("harbor", {"a", "b"}), ("harbor junction", {"a", "b"})]
    supervision = [("answer", {"c"})] * 2
    monkeypatch.setattr(replay, "_panel", lambda *args, **kw: (data, cases, set(), supervision))
    options = dict(temperature=.1, weight=1., development=True, follow=True)
    docs, examples, base = replay.training_panel(None, 0, **options)
    assert base.preferred is None
    _, _, bounded = replay.training_panel(None, 0, budget_loss=True, **options)
    assert bounded.labels == base.labels and base.read_limits is None
    assert bounded.read_limits["harbor"] == (16, None)
    count, seed = bounded.read_limits[examples[1][0]]
    assert count == 15 and seed.source_id == "a"
    with pytest.raises(ValueError, match="unrestricted"):
        replay.training_panel(None, 0, budget_loss=True, reserved_targets="outside_prefix", **options)
    for mode, source in (("complete", "b"), ("reverse", "a")):
        actual, pairs, plan = replay.training_panel(None, 0, lead_preference=mode, **options)
        assert (actual, pairs, plan.labels) == (docs, examples, base.labels)
        assert set(plan.preferred) == {"harbor"}
        assert [p.source_id for p in plan.preferred["harbor"]] == [source]
    with pytest.raises(ValueError, match="development"):
        replay.training_panel(None, 0, temperature=.1, weight=1., lead_preference="complete")


def test_mask_only_initial_distractors_that_complete_a_missing_source(monkeypatch):
    from atlas.benchmarks import native_musique_navigation as replay

    data = {"a": b"harbor", "b": b"junction", "c": b"freight junction", "d": b"stadium"}
    cases = [("harbor", {"a", "b"}), ("harbor junction", {"a", "b"})]
    supervision = [("answer", {"c", "d"})] * 2
    monkeypatch.setattr(replay, "_panel", lambda *args, **kw: (data, cases, set(), supervision))
    opts = dict(temperature=.1, weight=1., development=True, follow=True)
    docs, examples, base = replay.training_panel(None, 0, **opts)
    for mode in ("rescue", "random"):
        actual, pairs, plan = replay.training_panel(None, 0, mask_leads=mode, **opts)
        assert (docs, examples, base.pointers) == (actual, pairs, plan.pointers)
        assert plan.labels["harbor"][0] == base.labels["harbor"][0]
        assert len(plan.labels["harbor"][1]) == 1
        if mode == "rescue":
            assert plan.labels["harbor"][1][0].source_id == "d"
        for question in set(base.labels) - {"harbor"}:
            assert plan.labels[question] == base.labels[question]
    supervision[0] = ("answer", {"c"})
    _, _, kept = replay.training_panel(None, 0, mask_leads="rescue", **opts)
    assert kept.labels["harbor"][1][0].source_id == "c"
    with pytest.raises(ValueError, match="development"):
        replay.training_panel(None, 0, temperature=.1, weight=1., mask_leads="rescue")


def test_reserved_fit_changes_only_protected_follow_positives(monkeypatch):
    from atlas.benchmarks import native_musique_navigation as replay

    data = {str(i): f"harbor terminal {i:02d}".encode() for i in range(20)}
    atlas = replay.Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()))
    index = replay.NavigationIndex(replay.FollowIndex(tuple(atlas.snapshot.pointers), data))
    row = index.shortlist("harbor", 16384, "two_pass", False, max_opens=16)
    first, protected, tail, rival = (row[i].source_id for i in (0, 1, 12, 14))
    missing = next(iter(set(data) - {p.source_id for p in row}))
    cases = [("harbor", {first, protected, tail, missing}), ("harbor harbor", {first, protected})]
    supervision = [("answer", {rival})] * 2
    monkeypatch.setattr(replay, "_panel", lambda *args, **kw: (data, cases, set(), supervision))
    options = dict(temperature=.1, weight=1., follow=True)
    docs, pairs, base = replay.training_panel(None, 0, reserved_targets="all_unread", **options)
    other, same, fit = replay.training_panel(None, 0, reserved_targets="outside_prefix", **options)
    assert (docs, pairs, base.pointers) == (other, same, fit.pointers)
    assert len(pairs) == 3 and pairs[-1][0] == "harbor harbor"
    prompt = pairs[1][0]
    assert prompt == replay.follow_prompt("harbor", data[first])
    assert base.labels["harbor"] == fit.labels["harbor"]
    assert base.labels[prompt][1] == fit.labels[prompt][1]
    assert {p.source_id for p in base.labels[prompt][0]} == {protected, tail, missing}
    assert {p.source_id for p in fit.labels[prompt][0]} == {tail, missing}
    with pytest.raises(ValueError, match="follow=True"):
        replay.training_panel(None, 0, temperature=.1, weight=1., reserved_targets="outside_prefix")


def test_training_follow_pairs_match_serving_and_exclude_only_the_open_pointer(monkeypatch, tmp_path):
    from atlas.benchmarks import native_musique_navigation as replay
    from atlas.benchmarks.verified_opens import OpenLedger, follow_verified

    data = {"a": b"harbor terminal", "b": b"cargo manifest", "c": b"rail junction",
            "d": b"signal tower", "e": b"timber merchant"}
    cases = [(q, {"a", "b"}) for q in ("harbor", "signal", "timber", "absentzzz")]
    supervision = [("answer", {"c", "d"}) for _ in cases]
    monkeypatch.setattr(replay, "_panel", lambda *args, **kw: (data, cases, set(), supervision))
    docs, pairs, plan = replay.training_panel(None, 0, temperature=.1, weight=1., follow=True)
    assert docs == [v.decode() for v in data.values()]
    assert len(pairs) == 7
    assert pairs[-1] == ("absentzzz", "answer")
    paths = {n: tmp_path / n for n in data}
    for n, path in paths.items():
        path.write_bytes(data[n])
    index = replay.NavigationIndex(replay.FollowIndex(plan.pointers, data))
    for i, name in enumerate(("a", "d", "e")):
        question = cases[i][0]
        seed = next(p for p in plan.pointers if p.source_id == name)
        observed = []
        follow_verified(OpenLedger(paths, 16, 16384), seed, question,
                        lambda text: observed.append(text) or (),
                        lambda **kw: index.shortlist(None, method=None, **kw))
        assert pairs[2*i:2*i+2] == [(question, "answer"), (observed[0], "answer")]
        before = plan.labels[question]
        assert plan.labels[observed[0]] == tuple(tuple(p for p in row if p != seed) for row in before)


def test_common_seed_pairs_preserve_opposite_swaps_and_disjoint_passage_identity():
    from atlas.benchmarks.native_musique_navigation import _grade

    data = {"a": b"ferry", "b": b"port", "c": b"coast", "d": b"light"}
    cases = [("ferry", {"a", "b", "c"})] * 5
    def row(names):
        return ({n: [(0, len(data[n]))] for n in names}, sum(len(data[n]) for n in names), len(names))

    full, left, right, empty = map(row, ("abc", "ab", "ac", ""))
    base = [full, left, left, right, empty]
    arm = "read_matched_reserved"
    refs = ("two_pass", "read_foreign_reserved", "read_off_reserved",
            "read_bm25_reserved", "seed_matched_reserved")
    results = {ref: base for ref in refs}
    results[arm] = [right, full, right, full, empty]
    seeds = ["a", "a", "a", "d", None]
    report = _grade(results, data, cases, set(), seed_sources=seeds)
    paired = report["reserved_by_seed"][arm]
    assert set(paired) == set(refs)
    for strata in paired.values():
        assert strata["support_seed"] == dict(questions=3, wins=1, losses=1, both=0, neither=1,
                                              disjoint=6, gained=2, lost=2, retained=2)
        assert strata["other_seed"]["wins"] == 1
        assert strata["no_seed"]["neither"] == 1
    results["oracle_expanded"] = results[arm]
    paired = _grade(results, data, cases, set(), seed_sources=seeds)["reserved_by_seed"][arm]
    assert "two_pass" not in paired
    assert paired["oracle_expanded"]["support_seed"]["both"] == 1


def test_prose_replay_counts_abstentions_and_reuses_rankings(monkeypatch):
    from unittest.mock import Mock
    from atlas.benchmarks import native_musique_navigation as replay

    data = {"one": b"ferry crossing", "two": b"departure schedule", "three": b"crossing schedule"}
    cases = [("ferry", {"one"}), ("departure", {"two"})]
    monkeypatch.setattr(replay, "_panel", lambda *args: (data, cases, set()))
    session = Mock()

    def load(atlas, directory, sources, *, enable_ranking):
        assert enable_ranking and sources == data
        assert directory.is_dir()
        pointers = {p.source_id: p for p in atlas.snapshot.pointers}
        session.rank.side_effect = [(), (pointers["one"],), (), (pointers["two"],)]
        return "version"

    session.load_atlas.side_effect = load
    arms = replay.run(None, session=session)["arms"]
    assert arms["off"]["abstentions"] == arms["off_two_pass"]["abstentions"] == 2
    assert arms["matched"]["off_wins_losses"] == [2, 0]
    assert arms["matched_two_pass"]["off_two_pass_wins_losses"] == [2, 0]
    session.load_atlas.assert_called_once()
    assert [call.kwargs["use_slots"] for call in session.rank.call_args_list] == [False, True] * 2
    session.invalidate.assert_called_once()
    session.load_atlas.side_effect = RuntimeError("failed load")
    with pytest.raises(RuntimeError, match="failed load"):
        replay.run(None, session=session)
    assert session.invalidate.call_count == 2


def test_latent_follow_replay_separates_seed_choice_from_conditioning(monkeypatch):
    from unittest.mock import Mock
    from atlas.benchmarks import native_musique_navigation as replay

    data = {"a": b"wharf", "b": b"pier", "c": b"harbor"}
    cases = [("first", {"a", "b"}), ("second", {"a", "b"}), ("third", {"a", "b"})]
    monkeypatch.setattr(replay, "_panel", lambda *args, **kw: (data, cases, set()))
    session = Mock()

    def load(atlas, directory, sources, *, enable_ranking):
        a, b, c = sorted(atlas.snapshot.pointers, key=lambda p: p.source_id)
        # Different first hits, identical first hits, then off abstains.
        session.rank.side_effect = [(c,), (a,), (a,), (a, b), (b,),
                                    (a,), (c,), (a,), (b,),
                                    (), (a,), (b,)]
        session.follow.side_effect = [(a,), (b,), (), (b,)]
        return "version"

    session.load_atlas.side_effect = load
    opts = dict(session=session, latent_follow=True, development=True, prefix_diagnostics=True,
                short_budget_replay=True)
    report = replay.run(None, **opts)
    arms = report["arms"]
    assert arms["adaptive_matched"]["all_complete"] == 3
    assert arms["adaptive_matched"]["opens"] == 6
    assert arms["adaptive_matched"]["bytes"] == 27
    assert arms["adaptive_matched"]["shared_matched_wins_losses"] == [2, 0]
    assert arms["shared_matched"]["shared_off_wins_losses"] == [1, 0]
    assert arms["shared_matched"]["abstentions"] == 1
    assert [call.args[0].source_id for call in session.follow.call_args_list] == ["c", "a", "a", "a"]
    assert all(call.kwargs == dict(version="version", method="value", k=16)
               for call in session.follow.call_args_list)
    assert arms["adaptive_value"]["all_complete"] == 2
    assert arms["adaptive_matched"]["adaptive_value_wins_losses"] == [1, 0]
    assert arms["shared_matched"]["shared_value_wins_losses"] == [1, 0]
    assert arms["shared_value"]["abstentions"] == arms["shared_lexical"]["abstentions"] == 1
    assert arms["adaptive_lexical"]["opens"] == 3
    assert arms["adaptive_query_only"]["opens"] == 3
    assert arms["adaptive_bm25"]["adaptive_query_only_wins_losses"] == [0, 0]
    assert arms["shared_query_only"]["abstentions"] == 1
    assert report["prefix_completion"]["first_complete"]["adaptive_matched"]["adaptive_value"]["both"] == 2
    assert report["prefix_completion"]["first_complete"]["adaptive_matched"]["matched"]["left_only"] == 3
    short = report["short_budget_replay"]
    assert short["questions"] == 3 and short["max_opens"] == 8 and short["max_bytes"] == 8192
    assert short["arms"]["matched"]["all_complete"] == 0
    assert short["arms"]["off"]["abstentions"] == 1
    assert "adaptive_matched" not in short["arms"]
    assert session.rank.call_count == 12
    prompts = [c.args[0] for c in session.rank.call_args_list]
    assert prompts[3:5] == ["first\nAlready read passage:\nwharf", "first\nAlready read passage:\nharbor"]
    for override in ({"session": None}, {"oracle": True}, {"development": False}):
        with pytest.raises(ValueError, match="latent follow"):
            replay.run(None, **(opts | override))
    session.load_atlas.assert_called_once()


def test_feedback_coverage_never_unions_two_partial_top_16_lists():
    from atlas.benchmarks.native_musique_navigation import _feedback_coverage, run

    missing = {0: {"a", "b"}, 1: {"a"}, 2: {"c"}, 3: {"d"}}
    rows = {0: ({"a"}, {"b"}, set()), 1: ({"a"}, {"a"}, set()),
            2: (set(), set(), {"c"}), 4: ({"d"}, {"d"}, {"d"})}
    report = _feedback_coverage({"read_matched": rows}, missing)["read_matched"]
    assert report["required_sets"] == {"000": 1, "110": 1, "001": 1}
    assert report["missing_pointers"] == {"100": 1, "010": 1, "110": 1, "001": 1}
    assert report["calls"] == 4 and report["skipped_repairable"] == 1
    with pytest.raises(ValueError, match="capped"):
        _feedback_coverage({"off": {0: (set(range(17)), set(), set())}}, missing)
    with pytest.raises(ValueError, match="blind reach"):
        run(None, reach=True, step_diagnostics=True)


def test_paired_feedback_compares_same_question_without_crediting_control_unions():
    from atlas.benchmarks.native_musique_navigation import _paired_feedback

    a, b, both, empty = {"a"}, {"b"}, {"a", "b"}, set()
    required = dict.fromkeys(range(6), both)
    matched = {0: (a, b, empty), 1: (both, b, a), 2: (a, b, both),
               3: (both, a, both), 4: (a, a, a), 5: (a, b, empty)}
    off = dict.fromkeys(required, (a, empty, empty))
    foreign = {**off, 1: (empty, b, empty), 2: (empty, empty, both)}
    fitted = {i: off[i] for i in range(5)}
    report = _paired_feedback(dict(matched=matched, off=off, foreign=foreign,
                                   trained_off=fitted, read_matched=matched, read_off=foreign), required)
    assert report["matched"] == dict(
        controls=["off", "foreign", "trained_off"], paired=5, skipped=1,
        counts=dict(split_across_steps={"absent_from_control_union": 1},
                    lost_by_pooling={"across_control_lists": 1},
                    pooled_only={"single_control_list": 1},
                    pooled_and_step={"absent_from_control_union": 1},
                    incomplete={"absent_from_control_union": 1}))
    assert report["read_matched"]["paired"] == 6
    assert report["read_matched"]["counts"]["split_across_steps"] == {"absent_from_control_union": 2}


def test_proposal_drift_distinguishes_partial_support_selection_and_verified_rescue():
    from collections import namedtuple
    from types import SimpleNamespace
    from atlas.benchmarks.native_musique_navigation import _proposal_drift

    Pointer = namedtuple("Pointer", "source_id part")
    a, b = Pointer("a", 0), Pointer("a", 1)
    index = SimpleNamespace(pointers=(a, b))
    cases = [("question", {"a"})] * 4
    proposed, results = {}, {}
    for arm in ("matched", "off", "foreign"):
        label = "read_" + arm + "_reserved"
        proposed["seed_" + arm + "_reserved"] = [{a, b}] * 3 + [{a}]
        proposed[label] = ([{a}, {a, b}, {a}, {b}] if arm == "matched"
                           else [{a, b}, {a}, {a}, {a}])
        results[label] = [({"a": [(0, 1)]}, 1, 1)] * 4
    results["read_matched_reserved"][3] = ({"a": [(0, 1), (1, 2)]}, 2, 2)
    args = (index, {"a": b"ab"}, cases, set(), ["d"] * 4, [{"d"}] * 4,
            {i: {b} for i in range(4)}, proposed, results)
    group = _proposal_drift(*args)["distractor"]
    assert group["shared_before"] == dict(supports=3, lost_only_matched=1, kept_only_matched=1, lost_all=1)
    assert group["arms"]["matched"] == dict(before=3, after=1, lost=2, gained=0, before_possible=3,
                                             missing_from_pool=2, lost_in_selection=1, verified_rescue=1)
    proposed["read_matched_reserved"][3] = {a}
    with pytest.raises(RuntimeError, match="missing from candidate pool"):
        _proposal_drift(*args)


def test_blind_follow_conditions_only_on_shared_verified_seed(monkeypatch):
    from unittest.mock import Mock
    from atlas.benchmarks import native_musique_navigation as replay

    data = {"start": b"ferry lighthouse", "end": b"lighthouse harbor"}
    cases = [("ferry", {"start", "end"}), ("unknownzzz", {"start", "end"})]
    monkeypatch.setattr(replay, "_panel", lambda *args: (data, cases, set()))
    session = Mock()

    def load(atlas, *args, **kwargs):
        end = next(p for p in atlas.snapshot.pointers if p.source_id == "end")
        session.rank.side_effect = lambda q, **kw: (end,) if "lighthouse" in q and kw["use_slots"] else ()
        return "version"

    session.load_atlas.side_effect = load
    report = replay.run(None, session=session, follow=True)
    assert "proposal_drift" not in report
    assert report["seed_counts"] == {"support_seed": 1, "no_seed": 1}
    paired = report["reserved_by_seed"]["read_matched_reserved"]["two_pass"]
    assert paired["no_seed"]["neither"] == 1
    assert paired["support_seed"]["questions"] == 1
    arms = report["arms"]
    assert arms["read_matched"]["support_seed_all_complete"] == 1
    assert arms["read_matched"]["no_seed_all_complete"] == 0
    assert arms["read_matched"]["seed_matched_wins_losses"] == [1, 0]
    assert arms["read_matched"]["read_off_wins_losses"] == [1, 0]
    assert arms["read_matched"]["opens"] == 2
    assert arms["read_matched"]["abstentions"] == 1
    assert arms["seed_matched"]["opens"] == 1
    assert report["reserved_baseline"] == "two_pass"
    assert report["reserved_rank_counts"]["read_matched_reserved"]["proposed"] == 1
    assert report["reserved_rank_counts"]["read_matched_reserved"]["eligible"] == 0
    assert arms["read_matched_reserved"]["two_pass_wins_losses"] == [0, 0]
    assert arms["read_matched_reserved"]["seed_matched_reserved_wins_losses"] == [0, 0]
    assert [c.args[0] for c in session.rank.call_args_list] == [
        "ferry", "ferry\nAlready read passage:\nferry lighthouse"] * 2 + ["unknownzzz"] * 2



def test_reserved_follow_spends_only_actual_blind_budget():
    from atlas.benchmarks.native_follow import FollowIndex, NavigationIndex
    from atlas.benchmarks.native_musique_navigation import _reserved_follow_row

    data = {f"base{i:02}": b"ferry route" for i in range(16)}
    data.update(extra=b"new harbor!", large=b"longer harbor passage " * 3)
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()))
    pointers = {p.source_id: p for p in atlas.snapshot.pointers}
    index = NavigationIndex(FollowIndex(tuple(pointers.values()), data))
    base = tuple(pointers[f"base{i:02}"] for i in range(16))
    extra, large = pointers["extra"], pointers["large"]
    assert _reserved_follow_row(index, base, ()) == base
    assert _reserved_follow_row(index, base, (base[0], extra, extra)) == (
        *base[:12], extra, *base[12:15])
    assert _reserved_follow_row(index, base, (large,)) == base
    assert _reserved_follow_row(index, base[:10], (extra,)) == base[:10]
    assert _reserved_follow_row(index, (), (extra,)) == ()
    with pytest.raises(ValueError, match="generation"):
        _reserved_follow_row(index, base, (replace(extra, sha256="0" * 64),))


def test_state_specific_follow():
    from atlas.benchmarks.native_musique_navigation import _state_specific_follow

    arms = ("two_pass", "seed_matched_reserved", "read_matched_reserved",
            "read_off_reserved", "read_foreign_reserved")
    # Pairwise wins can arise on different questions, so neither is jointly unique.
    # Third question is genuinely matched-only; fourth regresses from both controls.
    bits = [(0, 0, 1, 0, 1), (0, 0, 1, 1, 0), (0, 0, 1, 0, 0),
            (1, 1, 0, 1, 1), (0, 0, 0, 0, 0)]
    successes = dict(zip(arms, zip(*bits)))
    hits = {arm: [({"a", "b"} if x else {"a"}) for x in successes[arm]] for arm in arms}
    report = _state_specific_follow(["other_seed"] * 4 + ["no_seed"], successes, hits)
    assert report["other_seed"] == dict(
        questions=4, matched_only=1, controls_only=1, matched_only_beyond_blind=1,
        conditioned_matched_only_rescue=1, conditioned_matched_regression=1,
        rescue_beyond_control_union=1, rescue_within_control_union=0,
        conditioned_regression_both_controls_complete=1,
        blind_regression=1, supports_only_matched=1, supports_both_controls_not_matched=1)
    assert report["no_seed"]["questions"] == 1
    assert not any(v for k, v in report["no_seed"].items() if k != "questions")
    assert _state_specific_follow([], {"two_pass": []}, {}) == {}
    # Different controls each find a different required support. Neither completes,
    # but their union does. Do not claim matched discovers a new source.
    hits[arms[3]][2] = {"a"}
    hits[arms[4]][2] = {"b"}
    updated = _state_specific_follow(["other_seed"] * 5, successes, hits)["other_seed"]
    assert updated["supports_only_matched"] == updated["rescue_beyond_control_union"] == 0
    assert updated["rescue_within_control_union"] == 1


def test_exclusive_reads_merges_partial_intervals_and_includes_trained_reader():
    from atlas.benchmarks.native_musique_navigation import _grade

    def row(*spans):
        hits = {"a": [(0, 2)]}
        if spans:
            hits["b"] = list(spans)
        return hits, 2 + sum(r - l for l, r in spans), 1 + len(spans)

    missing, full = row(), row((0, 4))
    left, right, gap = row((0, 2)), row((2, 4)), row((3, 4))
    data = {"a": b"aa", "b": b"bbbb"}
    cases = [("question", {"a", "b"})] * 5
    arms = {"two_pass": [missing] * 4 + [full],
            "read_matched_reserved": [full] * 4 + [missing],
            "read_off_reserved": [missing, left, left, missing, full],
            "read_foreign_reserved": [missing, gap, right, missing, full],
            "read_trained_off_reserved": [missing, left, missing, full, full],
            "read_matched": [full] * 5}
    report = _grade(arms, data, cases, set(), seed_sources=["a"] * 5)
    counts = report["exclusive_reads"]
    assert "read_matched" not in counts
    assert counts["read_matched_reserved"] == dict(
        sole_complete=3, unseen_source=1, unseen_bytes_only=1, covered_by_union=1, sole_miss=1)
    assert "exclusive_reads" not in _grade(arms, data, cases, set(), first_hops=["a"] * 5,
                                           seed_sources=["a"] * 5)


def test_verified_rescues_split_discovery_from_combining_control_hits():
    from atlas.benchmarks.native_musique_navigation import _grade

    def row(names):
        return {n: [(0, 2)] for n in names}, 2 * len(names), len(names)

    data = {"a": b"aa", "b": b"bb", "c": b"cc"}
    cases = [("question", {"a", "b"})] * 3
    arms = {"two_pass": [row("a")] * 3, "seed_matched_reserved": [row("a"), row("a"), row("ab")],
            "read_matched_reserved": [row("ab"), row("ab"), row("a")],
            "read_off_reserved": [row("a"), row("a"), row("ab")],
            "read_foreign_reserved": [row("b"), row("a"), row("ab")]}
    # Touching only part of b cannot count as a complete verified support.
    arms["read_foreign_reserved"][1] = ({"a": [(0, 2)], "b": [(0, 1)]}, 3, 2)
    report = _grade(arms, data, cases, set(), seed_sources=["c"] * 3)
    counts = report["state_specific_follow"]["other_seed"]
    assert counts["conditioned_matched_only_rescue"] == 2
    assert counts["rescue_beyond_control_union"] == counts["rescue_within_control_union"] == 1
    assert counts["conditioned_regression_both_controls_complete"] == 1
    del arms["read_foreign_reserved"]
    assert "state_specific_follow" not in _grade(arms, data, cases, set(), seed_sources=["c"] * 3)




def test_support_sensitivity_links_transitive_reuse_and_detects_reversal():
    from atlas.benchmarks.native_musique_navigation import _support_components, _support_sensitivity

    cases = [("q", s) for s in ({"a"}, {"b"}, {"a", "b"}, {"c"}, {"d"})]
    groups = _support_components(cases)
    assert sorted(sorted(g) for g in groups) == [[0, 1, 2], [3], [4]]
    assert _support_sensitivity(groups, [1, 1, 1, 0, 1], [0, 0, 0, 1, 1]) == dict(
        positive=1, negative=1, leave_one_out_net=[-1, 3])


def test_verified_prefix_completion_counts_read_order_and_byte_cost(tmp_path):
    from collections import namedtuple
    from atlas.benchmarks.native_musique_navigation import _completion_cost, _prefix_completion, _read

    P = namedtuple("P", "source_id byte_start byte_end sha256 unit_id")
    data = {"a": b"a"*400, "b": b"b"*400, "d": b"d"*3000}
    paths = {n: tmp_path / n for n in data}
    for n, path in paths.items():
        path.write_bytes(data[n])

    def ptr(n, s, e):
        return P(n, s, e, hashlib.sha256(data[n][s:e]).hexdigest(), (n, s, e))

    a0, a1, overlap, b, d = (ptr("a", 0, 200), ptr("a", 200, 400), ptr("a", 100, 300),
                             ptr("b", 0, 400), ptr("d", 0, 3000))
    quick = _read(paths, [a0, a1, b, d])
    slow = _read(paths, [d, a0, a1, b])
    gap = _read(paths, [a0, overlap, b])
    empty = _read(paths, [])
    support = {"a", "b"}
    assert quick == ({"a": [(0, 200), (200, 400)], "b": [(0, 400)], "d": [(0, 3000)]}, 3800, 4)
    assert _completion_cost(quick, support, data, set()) == (3, 800)
    assert _completion_cost(slow, support, data, set()) == (4, 3800)
    assert _completion_cost(gap, support, data, set()) is None
    assert _completion_cost(empty, support, data, set()) is None
    assert _completion_cost(quick, support, data, {"a"}) is None
    assert _completion_cost(_read(paths, [d, a0, a1, b], budget=2048), support, data, set()) is None
    results = {"matched": [quick, slow, gap], "two_pass": [slow, quick, empty], "off": [slow, slow, empty]}
    report = _prefix_completion(results, data, [("q", support)]*3, set())
    assert report["questions"] == 3
    groups = report["support_components"]
    assert groups["sizes"] == [3]
    assert groups["caps"]["4/2048"]["matched"]["off"] == dict(
        positive=1, negative=0, leave_one_out_net=None)
    assert report["caps"]["4/2048"]["matched"] == {"complete": 1, "paired": {"two_pass": [1, 1], "off": [1, 0]}}
    assert report["caps"]["16/16384"]["matched"]["complete"] == 2
    assert report["caps"]["16/16384"]["matched"]["paired"]["two_pass"] == [0, 0]
    exact = report["first_complete"]["matched"]["two_pass"]
    assert exact == dict(left_only=0, right_only=0, neither=1, both=2,
                         cheaper=1, costlier=1, equal=0, tradeoff=0)
    rows = {"read_matched": [quick], "read_off": [slow], "read_foreign": [empty],
            "read_trained_off": [quick], "read_matched_pause": [slow], "off": [quick]}
    follow = _prefix_completion(rows, data, [("q", support)], set())
    paired = follow["caps"]["4/2048"]["read_matched"]["paired"]
    assert paired["read_off"] == [1, 0] and paired["off"] == [0, 0]
    same = follow["first_complete"]["read_matched"]
    assert "off" not in same and same["read_off"]["cheaper"] == 1
    assert same["read_foreign"]["left_only"] == same["read_trained_off"]["equal"] == 1
    assert same["read_matched_pause"]["cheaper"] == 1
    paths["a"].write_bytes(b"z"*400)
    with pytest.raises(RuntimeError, match="unverified"):
        _read(paths, [a0])


def test_paired_completion_does_not_trade_bytes_for_opens_or_drop_misses():
    from atlas.benchmarks.native_musique_navigation import _paired_costs

    costs = _paired_costs([(2, 900), (4, 800), (3, 800), (4, 900), None],
                          [(3, 800), (3, 900), (4, 800), (4, 800), (1, 50)])
    assert costs == dict(left_only=0, right_only=1, neither=0, both=4,
                         cheaper=1, costlier=1, equal=0, tradeoff=2)


def test_short_budget_reallocates_two_pass_reads(tmp_path):
    from atlas.benchmarks.native_follow import FollowIndex, NavigationIndex
    from atlas.benchmarks.native_musique_navigation import _short_budget_rows

    terms = ("cedar", "birch", "maple", "willow", "spruce", "poplar", "oak", "elm")
    data = {f"seed{i}": f"navigation {word}".encode() for i, word in enumerate(terms)}
    data.update({f"follow{i}": f"{word} evidence".encode() for i, word in enumerate(terms)})
    paths = {name: tmp_path / name for name in data}
    for name, path in paths.items():
        path.write_bytes(data[name])
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()))
    index = NavigationIndex(FollowIndex(atlas.snapshot.pointers, data))
    long = index.shortlist("navigation", 16384, "two_pass", False, max_opens=16)
    assert len(long) >= 8 and all(p.source_id.startswith("seed") for p in long[:8])
    seeds = index.shortlist("navigation", 16384, "bm25", False, max_opens=16)
    rows = _short_budget_rows(paths, index, "navigation", {"matched": seeds, "off": ()})
    intervals, size, opens = rows["two_pass"]
    assert any(name.startswith("follow") for name in intervals)
    assert opens <= 8 and size <= 8192
    assert rows["matched_two_pass"] == rows["two_pass"]
    assert rows["matched"] == rows["bm25"]
    assert rows["off"] == rows["off_two_pass"] == ({}, 0, 0)
    name = next(n for n in intervals if n.startswith("follow"))
    paths[name].write_bytes(b"x" * len(data[name]))
    with pytest.raises(RuntimeError, match="unverified"):
        _short_budget_rows(paths, index, "navigation", {})
