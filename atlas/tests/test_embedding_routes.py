from collections import namedtuple
from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch

from atlas.benchmarks.embedding_routes import RouteTable


def fixture():
    pointer = namedtuple("Pointer", "source_id byte_start byte_end sha256 unit_id")
    words = "apple banana cherry orange carrot mango peach pear".split()
    data = {str(i): word.encode() for i, word in enumerate(words)}
    data["8"] = " ".join(words).encode()
    pointers = tuple(pointer(n, 0, len(raw), sha256(raw).hexdigest(), n)
                     for n, raw in reversed(tuple(data.items())))
    state = {"stale": False}

    def validate():
        if state["stale"]:
            raise RuntimeError("stale snapshot")

    def rows(value):
        codes = torch.tensor([[value, 0]] * len(data), dtype=torch.int8)
        return SimpleNamespace(documents=SimpleNamespace(codes=codes, scales=torch.ones(len(data))))

    rank = SimpleNamespace(_pointers=pointers, _rows=rows(2), _binding=SimpleNamespace(validate=validate),
                           _follow=SimpleNamespace(_rows=rows(1)), _query=lambda vector: vector)
    return rank, data, state


def test_whole_source_reader_verifies_siblings_and_rejects_edits(tmp_path):
    from atlas.benchmarks.embedding_conditional_routes import WholeSourceReader
    from atlas.benchmarks.verified_opens import OpenLedger
    from atlas.engine import Atlas

    atlas = Atlas()
    raw = b"Here is a sentence. " * 150
    atlas.maintain(add_or_edit_sources=[("x", raw)], persist_dir=tmp_path / "index")
    pointers = tuple(atlas.snapshot.pointers)
    assert len(pointers) > 1
    rank = SimpleNamespace(_pointers=pointers, _binding=SimpleNamespace(validate=lambda: None))
    reader = WholeSourceReader(rank)
    path = tmp_path / "x"
    path.write_bytes(raw)
    paths = {"x": path}
    ledger = OpenLedger(paths, len(pointers), len(raw))
    pairs = reader.read(ledger, "query", pointers[-1:])
    assert b"".join(text for _, text in pairs) == raw
    assert (ledger.calls, ledger.bytes_read) == (len(pointers), len(raw))
    path.write_bytes(b"!" + raw[1:])
    with pytest.raises(RuntimeError):
        reader.read(OpenLedger(paths, len(pointers), len(raw)), "query", pointers[-1:])


def test_whole_plan_charges_every_span_or_skips_the_source():
    from atlas.benchmarks.embedding_conditional_routes import whole_plan

    pointer = namedtuple("Span", "source_id byte_start byte_end")
    a, b, c = pointer("a", 0, 2), pointer("a", 2, 5), pointer("b", 0, 1)
    sources = {"a": (b, a), "b": (c,)}
    assert whole_plan([b, c], sources, calls=2, budget=5) == (a, b)
    assert whole_plan([b, a, c], sources, calls=3, budget=4) == (c,)
    assert whole_plan([b, c], sources, calls=1, budget=6) == (c,)
    assert whole_plan([c, b, a], sources, calls=3, budget=6) == (c, a, b)
    with pytest.raises(ValueError, match="source map"):
        whole_plan([a], {"a": (a, c)}, calls=2, budget=3)


def test_conditional_routes_use_unexplained_direction_and_validate():
    from scipy.sparse import csr_matrix
    from atlas.benchmarks.embedding_conditional_routes import ConditionalRoutes

    rank, _, state = fixture()
    p = rank._pointers
    graph = SimpleNamespace(index=SimpleNamespace(pointers=p),
                            links=csr_matrix(([.7, .3], ([3, 3], [4, 5])), shape=(9, 9)))
    rank._rows.documents.codes[5] = torch.tensor([0, 1])
    rank._follow._rows.documents.codes[4] = torch.tensor([0, 1])
    routes = ConditionalRoutes(rank, graph)
    query = torch.tensor([1., 1.])
    assert routes.propose(query, p[:4], mode="plain") == p[4:6]
    assert routes.propose(query, p[:4], mode="center") == (p[4],)
    assert routes.propose(query, p[:4]) == (p[5],)
    assert routes.propose(query, p[:4], mode="permuted") == (p[4],)
    assert not routes.propose(torch.tensor([1., 0.]), p[:4])
    with pytest.raises(ValueError, match="unknown lead"):
        routes.propose(query, (*p[:3], None))
    state["stale"] = True
    with pytest.raises(RuntimeError, match="stale"):
        routes.propose(query, p[:4])


def test_five_destinations_survive_three_exclusions_and_reordered_pointers():
    rank, data, state = fixture()
    table = RouteTable(rank, data)
    assert table.table_bytes == 30 * len(data)
    assert not table._scores.flags.writeable and not table._ids.flags.writeable
    assert all(i not in row for i, row in enumerate(table._ids))
    p = rank._pointers
    vector = torch.tensor([1., 0.])
    seeds = (p[0], *(p[i] for i in table._ids[0, :3]))
    data.clear()
    assert table.propose(vector, seeds) == tuple(p[i] for i in table._ids[0, 3:])
    late = (*seeds[1:], seeds[0])
    assert table.propose(vector, late) == ()
    assert table.propose(vector, late, voters=4) == table.propose(vector, seeds)
    with pytest.raises(ValueError, match="voters"):
        table.propose(vector, late, voters=3)
    assert table.propose(-vector, seeds) == ()
    with pytest.raises(ValueError, match="four distinct"):
        table.propose(vector, seeds[:3] + seeds[:1])
    with pytest.raises(ValueError):
        table.propose(vector, seeds[:3] + (p[0]._replace(unit_id="foreign"),))
    state["stale"] = True
    with pytest.raises(RuntimeError, match="stale"):
        table.propose(vector, seeds)


def test_no_context_gain_and_changed_source():
    rank, data, _ = fixture()
    rank._rows = rank._follow._rows
    vector = torch.tensor([1., 0.])
    seeds = rank._pointers[:4]
    assert RouteTable(rank, data).propose(vector, seeds) == ()
    assert len(RouteTable(rank, data, mode="weighted").propose(vector, seeds)) == 2
    data["0"] = b"different"
    with pytest.raises(ValueError, match="span"):
        RouteTable(rank, data)


def test_capacity_checks_both_orders_without_reusing_seeds():
    from atlas.benchmarks.embedding_route_capacity import _capacity

    Pointer = namedtuple("Pointer", "source_id")
    a, b, c, d = map(Pointer, "abcd")
    seen = []

    def verify(extra):
        seen.append(extra)
        return extra == (c, b)

    pools = {"one": (a, b, d), "both": (a, b, c, d)}
    assert _capacity((a,), pools, set("abc"), verify) == {"one": False, "both": True}
    assert () in seen and (b, c) in seen
    assert all(a not in row and d not in row for row in seen)


def test_context_ranker_real_binding_and_route_integration(tmp_path):
    from atlas.benchmarks.embedding_context_rows import bind_context_rows, build_context_routes
    from atlas.engine import Atlas

    _, data, _ = fixture()
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    local = torch.eye(len(data))
    joint = local + local.roll(1, 0) * .5
    rank = bind_context_rows(atlas, tmp_path, data, lambda _: local, lambda _: joint)
    vector = local[0]
    seeds = rank._follow(vector, k=4)
    for table in (build_context_routes(rank), build_context_routes(rank, mode="centered"),
                  RouteTable(rank, data, mode="weighted")):
        assert table.table_bytes == 30 * len(data)
        assert not set(table.propose(vector, seeds)).intersection(seeds)
        with pytest.raises(ValueError, match="combined export"):
            table.export(runtime_sha256="a" * 64)


@pytest.mark.parametrize("mode", ["weighted", "delta", "links"])
def test_private_round_trip_without_rebuilding_graph(tmp_path, monkeypatch, mode):
    from atlas.benchmarks import embedding_routes as routes
    from atlas.benchmarks.native_session import bind_embeddings
    from atlas.engine import Atlas

    _, data, _ = fixture()
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    rank = bind_embeddings(atlas, tmp_path, data, lambda texts: torch.eye(len(texts)),
                           mode="joint_then_centered", int8=True, projection_rank=6)
    table = RouteTable(rank, data, mode=mode)
    runtime = "a" * 64
    embeddings, blob, proof = table.export(runtime_sha256=runtime)
    assert len(blob) == table.table_bytes + 1
    loaded = Atlas.load(tmp_path, atlas.encoder)
    monkeypatch.setattr(routes, "PhraseGraph", lambda *_: pytest.fail("rebuilt graph"))

    def restore(payload=blob, vectors=embeddings, digest=runtime):
        return RouteTable.restore(loaded, tmp_path, vectors, payload, receipt=proof, runtime_sha256=digest)

    recovered = restore()
    assert not recovered._ids.flags.writeable and not recovered._scores.flags.writeable
    for vector in torch.eye(len(data)):
        seeds = rank(vector, k=4)
        assert recovered.ranker(vector, k=4) == seeds
        assert recovered.propose(vector, seeds) == table.propose(vector, seeds)
        assert recovered.propose(vector, seeds, voters=4) == table.propose(vector, seeds, voters=4)
    with pytest.raises(ValueError, match="receipt"):
        restore(blob[:-1])
    with pytest.raises(ValueError, match="receipt"):
        restore(vectors=embeddings[:-1])
    with pytest.raises(ValueError, match="receipt"):
        restore(digest="b" * 64)
    atlas.maintain(add_or_edit_sources=[("0", b"changed")], persist_dir=tmp_path)
    with pytest.raises(RuntimeError, match="generation changed"):
        recovered.propose(vector, seeds)
    with pytest.raises(ValueError, match="receipt"):
        RouteTable.restore(atlas, tmp_path, embeddings, blob, receipt=proof, runtime_sha256=runtime)
