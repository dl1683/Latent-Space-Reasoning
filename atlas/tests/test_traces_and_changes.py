"""Passive co-access and the per-source detail of the change history, over a real index."""
import copy

import pytest

from atlas import ram_guard, traces
from atlas.embed import HashingEncoder
from atlas.engine import Atlas
from atlas.traces import ChangeJournal, Generation, TraceError, TraceStore, UnitRef, make_ptr_id

BODY = "".join(f"Line {i} of the {{0}} ledger is settled.\n" for i in range(1, 9))


class Index:
    def __init__(self, root):
        self.root, self.dir = root / "corpus", root / "index"
        self.root.mkdir()
        for name in "abcd":
            (self.root / f"{name}.md").write_bytes(BODY.format(name).encode())
        self.atlas = Atlas.from_directory(self.root, encoder=HashingEncoder(dim=64), atlas_dir=self.dir)
        self.store, self.journal = TraceStore(self.gen), ChangeJournal(self.gen)

    gen = property(lambda self: Generation.of(self.atlas.snapshot))
    census = property(lambda self: self.atlas.snapshot.source_census)

    def pointers(self):
        cursor, found = self.gen.cursor, {}
        for sid, units in self.atlas.snapshot.source_to_units.items():
            found[sid] = [make_ptr_id(cursor, int(u)) for u in units]
        return found

    def change(self, edits=(), withdraw=(), **details):
        before, old = self.census, self.pointers()
        self.atlas.maintain(add_or_edit_sources=[(s, d.encode()) for s, d in dict(edits).items()],
                            withdraw_sources=withdraw, persist_dir=self.dir)
        if details.pop("pointers", False):
            details |= {"retired_ptr_ids": old, "current_ptr_ids": self.pointers()}
        self.journal.record_transition(self.gen, before, self.census, **details)
        self.store.on_corpus_delta(self.gen, self.census, active_unit_ids=self.atlas.snapshot.active_ids)
        return old


@pytest.fixture
def index(tmp_path):
    return Index(tmp_path)


def test_opens_link_sources_of_one_session_once_per_flush(index):
    store, gen = index.store, index.gen
    for sid in ("b.md", "a.md", "b.md"):
        assert store.buffer_coaccess(gen, sid, session="one")
    assert store.buffer_coaccess(gen, "c.md", session="two")
    assert not store.coaccess_edges and store.logical_tick == 0  # nothing counts until it is flushed
    store.buffer_coaccess(gen, "gone.md", session="one")
    assert store.flush_coaccess(gen, index.census) == 1
    assert store.coaccess_edges == {"a.md\0b.md": [traces.ALPHA_SLOW, 1]} and not store.units
    assert store.flush_coaccess(gen, index.census) == 0 and store.logical_tick == 1  # the buffer was emptied
    store.save(index.dir)
    assert TraceStore.load(index.dir, gen).coaccess_edges == store.coaccess_edges
    index.change({"a.md": BODY.format("new")})
    assert not store.coaccess_edges  # evidence about the old bytes goes with them


def test_opens_of_another_generation_or_of_a_withheld_path_never_count(index):
    store, old = index.store, index.gen
    store.buffer_coaccess(old, "b.md")
    store.buffer_coaccess(old, "c.md")
    index.change({"a.md": BODY.format("new")})
    assert store.flush_coaccess(index.gen, index.census) == 0  # b.md and c.md did not change, but the generation did
    assert not store.buffer_coaccess(old, "b.md")
    assert not store.buffer_coaccess(index.gen, "keys/sk_live_abcdef1234567890.md")
    store.buffer_coaccess(index.gen, "b.md")
    store.buffer_coaccess(index.gen, "c.md")
    assert store.flush_coaccess(old, index.census) == 0 == store.flush_coaccess(index.gen, index.census)
    assert not store.coaccess_edges and store.trace_rerank is False


def test_the_open_buffer_is_bounded_and_never_saved(index, monkeypatch):
    monkeypatch.setattr(traces, "MAX_EVENT_UNITS", 2)
    monkeypatch.setattr(traces, "MAX_BUFFERED_SESSIONS", 2)
    store, gen, empty = index.store, index.gen, index.store._encode()
    for sid in ("a.md", "b.md", "a.md", "c.md"):
        store.buffer_coaccess(gen, sid, session="s1")
    assert [*store._opened["s1"]] == ["a.md", "c.md"]  # b.md was opened longest ago
    for session in ("s2", "s1", "s3"):
        store.buffer_coaccess(gen, "d.md", session=session)
    assert [*store._opened] == ["s1", "s3"] and store._encode() == empty
    twin = copy.deepcopy(store)
    twin.flush_coaccess(gen, index.census)
    assert len(store._opened) == 2 and twin.coaccess_edges


def test_history_says_where_each_source_changed_and_which_pointers_it_retired(index):
    start, lines = index.gen.cursor, BODY.format("a").splitlines(True)
    old = index.change({"a.md": "".join([*lines[:1], "Changed.\n", *lines[2:]]), "b.md": BODY.format("new"), "e.md": "New.\n"},
                       withdraw=["c.md"], pointers=True, changed_locators={"b.md": ["pdf:page=3", (4, 5)], "d.md": [(1, 1)]})
    new = index.pointers()
    index.journal.save(index.dir)
    (step,) = ChangeJournal.load(index.dir, index.gen).query_since(start)["transitions"]
    assert step["changed_locators"] == [{"source_id": "a.md", "locators": [[2, 2]]},
                                        {"source_id": "b.md", "locators": ["pdf:page=3", [4, 5]]}]  # d.md did not change
    ids = lambda found, *sids: [{"source_id": s, "ptr_ids": found[s]} for s in sids]
    assert step["retired_ptr_ids"] == ids(old, "a.md", "b.md", "c.md")
    assert step["current_ptr_ids"] == ids(new, "a.md", "b.md", "e.md")
    (step,) = index.journal.query_since(start, paths=["c.md"])["transitions"]
    assert (step["changed_locators"], step["retired_ptr_ids"], step["current_ptr_ids"]) == ([], ids(old, "c.md"), [])


def test_what_is_not_known_is_unknown_and_never_cut_short(index):
    start = index.gen.cursor
    index.change({"a.md": BODY.format("x")}, changed_locators={"a.md": "unknown"})
    many = [[n, n] for n in range(1, traces.MAX_LOCATORS + 2)]
    index.change({"a.md": BODY.format("y")}, changed_locators={"a.md": many}, retired_ptr_ids={})
    first, second = index.journal.query_since(start)["transitions"]
    unknown = [{"source_id": "a.md", "locators": "unknown"}]
    assert first["changed_locators"] == second["changed_locators"] == unknown
    assert first["retired_ptr_ids"] == first["current_ptr_ids"] == second["current_ptr_ids"] == "unknown"
    assert second["retired_ptr_ids"] == [{"source_id": "a.md", "ptr_ids": "unknown"}]
    held = copy.deepcopy(index.journal.transitions)
    for bad in ({"changed_locators": {"a.md": [[3, 1]]}}, {"changed_locators": {"a.md": "page 3"}},
                {"retired_ptr_ids": {"a.md": ["p_1"]}}):
        with pytest.raises(TraceError):
            index.change({"a.md": BODY.format(repr(bad))}, **bad)
        assert index.journal.transitions == held
        index.journal.generation = index.gen  # the refused step is not under test


def test_a_history_saved_without_these_details_still_loads_and_answers(index):
    start = index.gen.cursor
    index.change({"b.md": BODY.format("b") + "More.\n"})
    for step in index.journal.transitions:
        for name in traces._STEP_DETAILS:
            del step[name]
    index.journal.save(index.dir)
    old = ChangeJournal.load(index.dir, index.gen)
    (step,) = old.query_since(start)["transitions"]
    assert old.load_status == "ok" and step["changed_locators"] == [{"source_id": "b.md", "locators": [[9, 9]]}]
    assert step["retired_ptr_ids"] == step["current_ptr_ids"] == "unknown"


def test_an_oversized_step_gives_up_its_details_before_itself(index, monkeypatch):
    index.change({"a.md": BODY.format("x"), "b.md": BODY.format("y")}, pointers=True)
    monkeypatch.setattr(traces, "MAX_SIDECAR_BYTES", len(index.journal._encode()) - 1)
    index.journal.save(index.dir)
    (step,) = ChangeJournal.load(index.dir, index.gen).query_since()["transitions"]
    assert [m["source_id"] for m in step["modified"]] == ["a.md", "b.md"] and step["retired_ptr_ids"] == "unknown"


def test_a_confirmation_counts_only_for_what_that_session_opened_in_this_generation(index):
    store = index.store

    def confirm(*sids, event="e", **more):
        census, snap = index.census, index.atlas.snapshot
        refs = [UnitRef(s, uid, census[s]["occurrence_id"], snap.pointers[uid].sha256, census[s]["content_sha256"])
                for s in sids for uid in [snap.source_to_units[s][0]]]
        return store.record("confirmed", refs, event_id=event, gen_cursor=index.gen.cursor, **more)

    untouched = store._encode()
    assert store.buffer_coaccess(index.gen, "a.md", session="one") and store.buffer_coaccess(index.gen, "b.md", session="two")
    for session, unopened in (("one", ["b.md"]), ("two", ["a.md"]), ("three", ["a.md", "b.md"]), ("", ["a.md", "b.md"])):
        receipt = confirm("b.md", "a.md", session=session)
        assert (receipt["status"], receipt["unopened"]) == ("unverified", unopened)
    assert store._encode() == untouched  # no edge, no access, and the event was not used up
    store.buffer_coaccess(index.gen, "b.md", session="one")
    store.flush_coaccess(index.gen, index.census)  # emptying the buffer does not forget what was opened
    store.coaccess_edges.clear()
    assert copy.deepcopy(store).verified_opens("one") == {"a.md", "b.md"}
    assert confirm("a.md", "b.md", session="one")["status"] == "recorded" and [*store.coaccess_edges] == ["a.md\0b.md"]
    assert confirm("a.md", "b.md", session="one")["status"] == "duplicate"
    index.change({"d.md": BODY.format("new")})
    assert confirm("a.md", "b.md", event="later", session="one")["status"] == "unverified"  # opened, but in another generation
    assert confirm("a.md", "c.md", event="vouched", verified_opens=["a.md", "c.md"])["status"] == "recorded"
    assert "a.md\0c.md" in store.coaccess_edges
    store.save(index.dir)
    assert not TraceStore.load(index.dir, index.gen).verified_opens("one")


def test_what_a_session_opened_is_remembered_within_bounds(index, monkeypatch):
    monkeypatch.setattr(traces, "MAX_VERIFIED_OPENS", 2)
    monkeypatch.setattr(traces, "MAX_BUFFERED_SESSIONS", 2)
    for session, sid in (("s1", "a.md"), ("s1", "b.md"), ("s1", "a.md"), ("s1", "c.md"), ("s2", "d.md"), ("s1", "c.md"), ("s3", "d.md")):
        index.store.buffer_coaccess(index.gen, sid, session=session)
    assert index.store._verified == {"s1": {"a.md": None, "c.md": None}, "s3": {"d.md": None}}


def test_a_step_too_large_to_save_leaves_a_gap_and_not_an_empty_history(index, monkeypatch):
    start = index.gen.cursor
    index.change({f"{n:03}.md": "New.\n" for n in range(60)}, pointers=True)
    big = index.gen.cursor
    monkeypatch.setattr(traces, "MAX_SIDECAR_BYTES", 700)
    index.journal.save(index.dir)
    for journal in (index.journal, ChangeJournal.load(index.dir, index.gen)):
        assert journal.load_status in ("new", "ok") and journal.transitions == [{"from_cursor": start, "to_cursor": big, "gap": True}]
        for since in ("", start):
            answer = journal.query_since(since)
            assert (answer["history_status"], answer["summary"], answer["transitions"]) == ("history_unavailable", None, [])
        assert journal.query_since(big)["history_status"] == "ok"  # nothing has happened since then
    monkeypatch.undo()
    index.change({"a.md": BODY.format("x")})
    assert index.journal.query_since(start)["history_status"] == "history_unavailable"
    assert [m["source_id"] for m in index.journal.query_since(big)["summary"]["modified"]] == ["a.md"]


# --- memory admission ------------------------------------------------------------------------

@pytest.mark.parametrize("total, used, env, refusal", [
    (64, 55, {}, "52.00 GiB before"), (63.4, 52, {}, "52.00 GiB before"), (63.4, 51, {}, None), (68, 55, {}, "52.00 GiB before"),
    (96, 80, {}, None), (128, 120, {}, None), (128, 126.5, {}, "2.00 GiB reserve"), (8, 6.4, {}, None), (8, 7.5, {}, "1.00 GiB reserve"),
    (64, 55, {"ATLAS_MAX_HOST_RAM_GIB": "60"}, None), (128, 80, {"ATLAS_MAX_HOST_RAM_GIB": "60"}, "60.00 GiB before"),
    (64, 40, {"LSR_CPU_RAM_FLOOR_GIB": "30"}, "30.00 GiB reserve"), (64, 40, {"ATLAS_RAM_RESERVE_GIB": "4", "LSR_CPU_RAM_FLOOR_GIB": "30"}, None),
    (8, 7.2, {"ATLAS_RAM_RESERVE_GIB": "0.5"}, None), (64, 10, {"ATLAS_RAM_RESERVE_GIB": "some"}, "finite positive"),
    (64, 10, {"LSR_CPU_RAM_FLOOR_GIB": "-1"}, "finite positive")])
def test_memory_limits_follow_the_host_unless_they_are_given(monkeypatch, total, used, env, refusal):
    for name in (ram_guard.MAX_HOST_RAM_ENV, *ram_guard.RAM_RESERVE_ENVS):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(ram_guard, "_host_ram_bytes", lambda: (int(total * 2**30), int((total - used) * 2**30)))
    if refusal is None:
        return ram_guard.admit_host_ram_allocation(100 * 2**20, "a test")
    with pytest.raises((RuntimeError, ValueError), match=refusal):
        ram_guard.admit_host_ram_allocation(100 * 2**20, "a test")


def test_dense_host_admission_uses_adaptive_ram_guard(monkeypatch):
    from atlas.snapshot import _admit_dense_host_bytes

    for name in (ram_guard.MAX_HOST_RAM_ENV, *ram_guard.RAM_RESERVE_ENVS):
        monkeypatch.delenv(name, raising=False)
    # 8 GiB consumer laptop with 1.5 GiB free: adaptive 1.0 GiB reserve admits a 100 MiB allocation.
    monkeypatch.setattr(ram_guard, "_host_ram_bytes", lambda: (8 * 2**30, int(1.5 * 2**30)))
    _admit_dense_host_bytes(100 * 2**20, "dense reload")
    # 96 GiB server with 80 GiB used: no 52 GiB workstation cap blocks it.
    monkeypatch.setattr(ram_guard, "_host_ram_bytes", lambda: (96 * 2**30, 16 * 2**30))
    _admit_dense_host_bytes(100 * 2**20, "dense reload")
    # Below adaptive reserve: fails closed with MemoryError.
    monkeypatch.setattr(ram_guard, "_host_ram_bytes", lambda: (8 * 2**30, int(0.9 * 2**30)))
    with pytest.raises(MemoryError, match="1.00 GiB reserve"):
        _admit_dense_host_bytes(100 * 2**20, "dense reload")
    # Unreadable telemetry: fails closed with MemoryError.
    monkeypatch.setattr(ram_guard, "_host_ram_bytes", lambda: (_ for _ in ()).throw(RuntimeError("unreadable")))
    with pytest.raises(MemoryError, match="unreadable"):
        _admit_dense_host_bytes(100 * 2**20, "dense reload")
