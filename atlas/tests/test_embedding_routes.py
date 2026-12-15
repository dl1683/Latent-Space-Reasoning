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
