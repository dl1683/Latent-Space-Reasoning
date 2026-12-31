"""A search of one kind of file ranks only files of that kind. Exact copies in files of two kinds share one place in a
ranking: which of them holds it, and what a list is cut to, must not depend on files that the filter leaves out."""
from dataclasses import replace

import numpy as np
import pytest

from atlas import engine
from atlas.engine import Atlas
from atlas.mcp_living import _is_secret_path, modality_of
from atlas.mcp_orient import AtlasBackend
from atlas.snapshot import AtlasSnapshot, is_withheld_path
from atlas.tests.test_v2e import ask, encoder, names, world

BODY = "def settle_invoice(order):\n    return ledger.post(order.total)\n"
RIVAL = "def settle_invoice_batch(orders):\n    return [ledger.post(o.total) for o in orders]\n"
NOTES = {f"n{i}.md": f"Memo {i}: parking and travel plan of wing {i}.\n" for i in range(12)}
WORDS, NO_WORD = "settle_invoice ledger", "zebra quasar"  # no file has a word of the second, so only vectors rank for it
PAIRS = [("a.txt", "z.py"), ("z.py", "a.txt"), ("a.py", "z.txt"), ("z.txt", "a.py")]  # in the order they are indexed
KINDS = {"code": ".py", "text": (".txt", ".md")}
of_kind = lambda kind: lambda sid: modality_of(sid) == kind


def ranked(backend, query, k, kind=None, *, per_source=2):
    more = {} if kind is None else {"source_filter": of_kind(kind)}
    return backend.orient(query, k=k, hop2_quota=0, max_per_source=per_source, **more)[0]


sources = lambda found: [p.source_id for p in found.pointers]


@pytest.mark.parametrize("words_only", [False, True], ids=["hybrid", "words"])
@pytest.mark.parametrize("pair", PAIRS, ids="+".join)
def test_a_copy_of_the_kind_asked_for_is_found(pair, words_only):
    b = world({**dict.fromkeys(pair, BODY), "rival.py": RIVAL, "rival.txt": RIVAL, **NOTES}, words_only=words_only)
    assert len(set(pair) & set(sources(ranked(b.backend, WORDS, 20)))) == 1  # without a filter the copies share one place
    for kind, ending in KINDS.items():
        copy = next(s for s in pair if s.endswith(ending))
        for k in (1, 5):  # at 1, the rival of the same kind would take the only place
            found = names(ask(b, WORDS, k, modality=kind))
            assert found[0] == copy and all(s.endswith(ending) for s in found), (kind, k)
        assert sources(ranked(b.backend, WORDS, 1, kind)) == [copy]


@pytest.mark.parametrize("pair", PAIRS, ids="+".join)
def test_a_copy_is_found_by_meaning_alone(pair):
    b = world({**dict.fromkeys(pair, BODY), "rival.py": RIVAL, "rival.txt": RIVAL, **NOTES})
    bm25 = b.backend.atlas._bm25_for(b.pin)
    assert not bm25.top(NO_WORD, 20)  # the search for words, which adds what a filter left room for, cannot help
    for kind, ending in KINDS.items():
        copy = next(s for s in pair if s.endswith(ending))
        assert copy in names(ask(b, NO_WORD, 20, modality=kind))
        # As if there were no other files: a place is neither taken by one nor lost to one.
        whole = sources(ranked(b.backend, NO_WORD, 40, kind))
        assert copy in whole and all(s.endswith(ending) for s in whole)
        for k in (1, 2, 3):
            assert len(sources(ranked(b.backend, NO_WORD, k, kind))) == min(k, len(whole))


@pytest.mark.parametrize("options", [
    {"evidence_set": True, "lexical_only": True}, {"evidence_set": True, "hybrid_bm25": True}, {"hybrid_bm25": True}, {},
    {"evidence_set": True, "hybrid_bm25": True, "fusion_mode": "tail_lift", "tail_sources": 4}], ids=repr)
def test_no_other_route_returns_a_file_that_is_left_out(options):
    b = world({**dict.fromkeys(("a.txt", "z.py"), BODY), "rival.py": RIVAL, **NOTES})
    backend = AtlasBackend(b.backend.atlas, **options)
    for query in (WORDS, NO_WORD):
        for kind, ending in KINDS.items():
            for k in (1, 20):
                found = ranked(backend, query, k, kind)
                assert all(s.endswith(ending) for s in (*sources(found), *found.candidate_tail)), (query, kind, k)
    assert "z.py" in sources(ranked(backend, WORDS, 5, "code")) and "a.txt" in sources(ranked(backend, WORDS, 5, "text"))


def test_bridges_of_code_are_code_however_many_notes_are_nearer():
    said = ["ledger posting reconciles voucher totals", "voucher totals feed the audit report", "audit report flags the holdback release"]
    notes = {f"t{i:02}.md": f"{said[i % 2]} memo {i} {said[(i + 1) % 2]}\n" for i in range(60)}
    code = {f"c{i:02}.py": f"def f{i}():\n    '''{said[i % 3]}'''\n    return {i}\n" for i in range(12)}
    b = world({**notes, **code})
    query = "ledger posting voucher"
    found = ask(b, query, 4, modality="code", include_bridges=True)
    assert len(names(found)) == 4 and all(s.endswith(".py") for s in names(found))
    assert found["bridges"] and all(bridge["locator"].split(":")[0].endswith(".py") for bridge in found["bridges"])
    near = {p.unit_id for p in b.pin.pointers.values() if p.source_id.endswith(".py")}
    assert all(int(ptr.rsplit("_", 1)[1]) in near for bridge in found["bridges"] for ptr in bridge["near"])


@pytest.mark.parametrize("anchor_of", ["c00.py", "t00.md"])
@pytest.mark.parametrize("storage", ["fp32", "int8"])
def test_a_row_is_cut_to_the_nearest_of_the_kind(storage, anchor_of):
    said = ["ledger posting reconciles voucher totals", "voucher totals feed the audit report", "audit report flags the holdback release"]
    files = {**{f"t{i:02}.md": f"{said[i % 2]} memo {i} {said[(i + 1) % 2]}\n" for i in range(60)},
             **{f"c{i:02}.py": f"def f{i}():\n    '''{said[i % 3]}'''\n    return {i}\n" for i in range(12)}}
    rows = {}
    for most in (len(files), 32):  # with room for every unit among the candidates, and with the usual room
        index = Atlas(AtlasSnapshot.build_from_sources(
            [(s, t.encode()) for s, t in files.items()], encoder("hash"), max_subspans=1, max_degree=0, dense_storage=storage,
            dense_candidates=most, lex_candidates=most), encoder("hash"))
        pin = index.head().payload
        index._bm25_for(pin)._ensure_path_index(pin)
        engine._ensure_cartography(pin)
        assert pin._generation._is_q8 == (storage == "int8")
        keep = np.array([s.endswith(".py") for s in pin._src_names])[pin._pos_src_idx]
        anchor = next(u for u, p in pin.pointers.items() if p.source_id == anchor_of)
        is_code = lambda u: pin.pointers[u].source_id.endswith(".py")
        everything = pin.build_exact_rows_readonly([anchor], degree=len(files))[anchor]
        row = rows[most] = pin.build_exact_rows_readonly([anchor], degree=6, eligible_mask=keep)[anchor]
        assert len(row) == 6 and all(map(is_code, row)) and anchor not in row
        assert not all(map(is_code, list(everything)[:6]))  # else a row that is cut first and filtered then would do
        assert pin.build_exact_rows_readonly([anchor], degree=6, eligible_mask=np.zeros_like(keep)) == {anchor: {}}
        assert pin.build_exact_rows_readonly([anchor], degree=6, eligible_mask=np.ones_like(keep)) == (
            pin.build_exact_rows_readonly([anchor], degree=6))
        if most == len(files):
            assert everything.keys() == {*pin.pointers} - {anchor}
            # The same units in the same order, and with the same weights, as in the row of the whole corpus.
            assert list(row.items()) == [(u, w) for u, w in everything.items() if is_code(u)][:6]
    assert list(rows[32].items()) == list(rows[len(files)].items())


@pytest.mark.parametrize("words_only", [False, True], ids=["hybrid", "words"])
def test_a_kind_that_no_file_is_of_gives_an_empty_answer_at_once(words_only):
    b = world({**dict.fromkeys(("a.txt", "z.py"), BODY), **NOTES}, words_only=words_only)
    asked, orient = [], b.backend.atlas.orient
    b.backend.atlas.orient = lambda *a, **kw: asked.append(kw["k"]) or orient(*a, **kw)
    for kind in ("image", "audio"):
        for query in (WORDS, NO_WORD):
            for bridges in (False, True):
                asked.clear()
                found = ask(b, query, 5, modality=kind, include_bridges=bridges)
                assert found["hits"] == [] and not found.get("bridges") and found["hint"].startswith("Nothing matched")
                assert len(asked) == 1  # it is known at once that there is no more to find


@pytest.mark.parametrize("words_only", [False, True], ids=["hybrid", "words"])
def test_an_empty_index_can_be_filtered(words_only):
    b = world({}, words_only=words_only)
    for backend in filter(None, (b.backend, b.bridge_backend)):
        assert ranked(backend, WORDS, 5, "code").pointers == ()


@pytest.mark.parametrize("words_only", [False, True], ids=["hybrid", "words"])
def test_without_a_filter_nothing_changes(words_only):
    files = {**dict.fromkeys(("a.txt", "z.py"), BODY), "rival.py": RIVAL, **NOTES}
    b, untouched = world(files, words_only=words_only), world(files, words_only=words_only)
    facts = lambda found: (found.pointers, found.pointer_scores, found.pointer_roles, found.pointer_lanes, found.bridge_pointers,
                           found.zero_hit_terms, found.path_census, found.pointer_dup_counts)
    safe = b.pin._pos_safe_mask
    before = safe.copy()
    for query in (WORDS, NO_WORD):
        for kind in ("code", "text", "image"):
            ask(b, query, 5, modality=kind)
            ask(b, query, 5, modality=kind, include_bridges=True)
        assert b.pin._pos_safe_mask is safe and np.array_equal(safe, before) and not safe.flags.writeable
        for bridges in (False, True):
            assert ask(b, query, 5, include_bridges=bridges) == ask(untouched, query, 5, include_bridges=bridges)
        for one, other in zip(filter(None, (b.backend, b.bridge_backend)), filter(None, (untouched.backend, untouched.bridge_backend))):
            plain = facts(ranked(one, query, 5))
            assert plain == facts(ranked(other, query, 5)) == facts(one.orient(
                query, k=5, hop2_quota=0, max_per_source=2, source_filter=None)[0]) == facts(one.orient(
                    query, k=5, hop2_quota=0, max_per_source=2, source_filter=lambda sid: True)[0])


def test_what_was_opened_stays_out_and_what_looks_further_is_refused():
    b = world({**dict.fromkeys(("a.txt", "z.py"), BODY), "rival.py": RIVAL, **NOTES})
    p = next(p for p in b.pin.pointers.values() if p.source_id == "a.txt")
    opened = [{"source_id": p.source_id, "byte_start": p.byte_start, "byte_end": p.byte_end, "sha256": p.sha256,
               "epoch_id": b.pin.epoch_id, "data_version": b.pin.data_version}]
    atlas, options = b.backend.atlas, {"evidence_set": True, "hybrid_bm25": True, "fusion_mode": "bounded_rrf"}
    # The copy has the same content as what was read, though the file that was read is of the other kind.
    assert sources(atlas.orient(WORDS, k=5, opened=opened, source_filter=of_kind("code"), **options)) == ["rival.py"]
    for more in ({"sig_2hop": True}, {"opened": opened, "follow_id": 0}):
        with pytest.raises(ValueError, match="source_filter cannot combine"):
            atlas.orient(WORDS, k=5, source_filter=of_kind("code"), **more)


ROUTES = {"bounded": {"evidence_set": True, "hybrid_bm25": True, "fusion_mode": "bounded_rrf"},
          "rrf": {"evidence_set": True, "hybrid_bm25": True},
          "tail_lift": {"evidence_set": True, "hybrid_bm25": True, "fusion_mode": "tail_lift"},
          "words": {"evidence_set": True, "lexical_only": True, "fusion_mode": "tail_lift"},
          "plain": {"hybrid_bm25": True}}


@pytest.mark.parametrize("route", ROUTES)
def test_no_file_that_is_left_out_is_named_or_counted(route):
    alike = BODY + "# reviewed\n"  # so near a copy that it is named beside it
    b = world({**dict.fromkeys(("a.txt", "m.py", "y.txt", "z.py"), BODY), "b.txt": alike, "n.py": alike, "only.txt": "holdback clause\n", **NOTES})
    query, options = "settle_invoice ledger holdback", ROUTES[route]
    look = lambda **more: b.backend.atlas.orient(query, k=4, **options, **more)
    told = lambda found: {*sources(found), *found.unlisted_siblings, *found.candidate_tail, *(s for ss in found.sibling_sources for s in ss),
                          *(s for _, ss in found.unshown_term_sources for s in ss),
                          *(s for t in found.uncovered_terms for s in t["top_sources"])}
    whole = look()
    assert {s[-3:] for s in told(whole)} >= {"txt", ".py"}  # without a filter files of both kinds are named
    for ending, copies in ((".py", {"m.py", "z.py"}), (".txt", {"a.txt", "y.txt"})):
        found = look(source_filter=lambda sid: sid.endswith(ending))
        assert found.pointers and all(s.endswith(ending) for s in told(found)), told(found)
        if options.get("evidence_set"):
            at = next(n for n, s in enumerate(sources(found)) if s in copies)
            assert found.pointer_dup_counts[at] == 1 and copies - {sources(found)[at]} <= {*found.sibling_sources[at]}
            both = next(n for n, s in enumerate(sources(whole)) if s in {"a.txt", "m.py", "y.txt", "z.py"})
            assert whole.pointer_dup_counts[both] == 3
    alone = look(source_filter=lambda sid: sid == "m.py")  # its three copies are all left out
    assert told(alone) == {"m.py"} and not any(alone.pointer_dup_counts)
    facts = lambda found: replace(found, encode_ms=0.0, funnel=replace(found.funnel, route_ms=0.0))
    assert facts(look(source_filter=lambda sid: True)) == facts(whole) == facts(look(source_filter=None))


def test_files_that_share_text_with_one_left_out_do_not_share_its_places(monkeypatch):
    part = lambda n: "".join(f"settle_invoice_{n}_{i} = ledger.post(order_{n}, {i})  # settle invoice ledger part {n}\n" for i in range(9)) + "\n"
    parts = {f"{n}.py": part(n) for n in "abcd"}
    others = {**{f"weak{i}.py": f"part = {i}  # of an invoice for wing {i}\n" for i in range(6)}, **NOTES}
    b, without = world({**parts, "zz.txt": "".join(parts.values()), **others}), world({**parts, **others})
    pin, bm25 = b.pin, b.backend.atlas._bm25_for(b.pin)
    shared = [int(pin.id_to_pos[p.unit_id]) for p in pin.pointers.values() if p.source_id in parts]
    source_of = lambda positions: [pin._src_names[pin._pos_src_idx[p]] for p in positions]
    assert source_of(bm25.sha_canonical_pos[shared]) == ["zz.txt"] * 4  # what stands for each of the four is a passage of one file
    code = engine._permitted_mask(pin, of_kind("code"))
    before = bm25.sha_canonical_pos.copy()
    own = engine._eligible_canonical_positions(pin, bm25, code)
    assert own[shared].tolist() == shared and np.array_equal(bm25.sha_canonical_pos, before)
    assert engine._eligible_canonical_positions(pin, bm25, pin._pos_safe_mask) is bm25.sha_canonical_pos
    query = "settle invoice ledger part"
    vector = np.asarray(b.backend.atlas.encoder.encode_queries([query])[0], np.float32)

    def seeded(**more):
        found = b.backend.atlas._orient_once(
            query, vector, pin, k=4, n_seeds=4, steps=0, alpha=0.45, frontier_cap=512, edge_budget=None, transport_quota=0,
            empty_seed_floor=0.0, drop_warn_threshold=1.0, max_per_source=1, sha_index=bm25, eligible_mask=code, **more)
        return set(sources(found))

    assert seeded(sha_canonical_pos=own) == parts.keys()
    assert len(seeded() & parts.keys()) == 1  # charged to the file that is left out, only one of them gets a place
    # The search passes on what it worked out for the filter, and only then.
    given, once = [], Atlas._orient_once
    monkeypatch.setattr(Atlas, "_orient_once", lambda self, *a, **kw: given.append(kw["sha_canonical_pos"]) or once(self, *a, **kw))
    for route in ("rrf", "tail_lift"):
        for kind in ("code", None):
            given.clear()
            more = {} if kind is None else {"source_filter": of_kind(kind)}
            found = b.backend.atlas.orient(query, k=4, max_per_source=1, **ROUTES[route], **more)
            assert given and all((c is bm25.sha_canonical_pos) == (kind is None) for c in given)
            if kind:
                assert all(np.array_equal(c, own) for c in given)
                assert sources(found) == sources(without.backend.atlas.orient(query, k=4, max_per_source=1, **ROUTES[route], **more))


def test_of_the_copies_that_are_left_the_same_rule_picks_one():
    b = world({**dict.fromkeys(("c.py", "a.py", "b.py", "z.txt", "y.txt"), BODY), "rival.py": RIVAL, **NOTES})
    pin, bm25 = b.pin, b.backend.atlas._bm25_for(b.pin)
    where = {p.source_id: int(pin.id_to_pos[p.unit_id]) for p in pin.pointers.values()}
    for left, best in (({"a.py", "b.py", "c.py"}, "c.py"), ({"a.py", "b.py"}, "b.py"), ({"a.py", "y.txt"}, "y.txt"), ({"rival.py"}, None)):
        found = engine._eligible_canonical_positions(pin, bm25, engine._permitted_mask(pin, left.__contains__))
        for sid in left - {"rival.py"}:
            assert found[where[sid]] == where[best]
        assert found[where["rival.py"]] == where["rival.py"]


@pytest.mark.parametrize("words_only", [False, True], ids=["hybrid", "words"])
@pytest.mark.parametrize("kind, hidden, shown", [("config", "credentials.json", "zapp{}.yaml"), ("code", ".env.py", "zapp{}.py"),
                                                 ("text", "deploy/server.key", "zapp{}.txt")])
def test_a_file_withheld_only_in_the_end_takes_no_place(kind, hidden, shown, words_only):
    assert _is_secret_path(hidden) and not is_withheld_path(hidden) and modality_of(hidden) == kind  # so it is in the index
    open_ones = {shown.format(i): f"{RIVAL}# variant {i} of wing {i}\n" for i in range(3)}
    # The withheld file is the best match by far, and has many passages.
    b = world({hidden: "\n\n".join([BODY * 5] * 6), **open_ones, **dict.fromkeys(("other.md", "other.py", "other.json"), RIVAL), **NOTES},
              words_only=words_only)
    assert hidden in sources(ranked(b.backend, WORDS, 3))
    asked, orient = [], b.backend.atlas.orient
    b.backend.atlas.orient = lambda *a, **kw: asked.append(orient(*a, **kw)) or asked[-1]
    for query in (WORDS,) if words_only else (WORDS, NO_WORD):
        for bridges in (False, True):
            for k in (1, 3):
                asked.clear()
                found = ask(b, query, k, modality=kind, include_bridges=bridges)
                assert len(names(found)) == k and hidden not in str(found), (query, bridges, k)
                assert all(modality_of(s) == kind for s in names(found))
                for ranking in asked:  # it is left out of the ranking itself, not only of the answer
                    assert hidden not in sources(ranking) and len(ranking.pointers) >= k
                    assert all(p.source_id != hidden for p in (*ranking.bridge_pointers, *ranking.bridge_anchors))


@pytest.mark.parametrize("kind", ["all", "config"])
def test_no_bridge_leads_to_or_from_a_withheld_file(kind):
    said = ["ledger posting reconciles voucher totals", "voucher totals feed the audit report", "audit report flags the holdback release"]
    b = world({"credentials.json": f"{said[0]} {said[0]}\n", **{f"c{i:02}.yaml": f"rule{i}: {said[i % 3]} {i}\n" for i in range(24)}})
    hidden = {p.unit_id for p in b.pin.pointers.values() if p.source_id == "credentials.json"}
    raw = b.bridge_backend.orient("ledger posting reconciles", k=2, hop2_quota=0, max_per_source=1)[0]
    assert any(hidden & {*via} for via in raw.bridge_via)  # it is an anchor of the unfiltered ranking
    found = ask(b, "ledger posting reconciles", 2, modality=kind, include_bridges=True)
    near = [{int(ptr.rsplit("_", 1)[1]) for ptr in bridge["near"]} for bridge in found["bridges"]]
    assert near and all(near) and not any(hidden & units for units in near) and "credentials.json" not in str(found)
    # A bridge that only a withheld file leads to would tell of what is in it.
    orient = b.bridge_backend.atlas.orient

    def led_by_hidden(*a, **kw):
        found = orient(*a, **kw)
        return replace(found, bridge_via=(tuple(hidden),) * len(found.bridge_via))

    b.bridge_backend.atlas.orient = led_by_hidden
    assert ask(b, "ledger posting reconciles", 2, modality=kind, include_bridges=True)["bridges"] == []


@pytest.mark.parametrize("words_only", [False, True], ids=["hybrid", "words"])
def test_lockfiles_make_way_within_a_kind(words_only):
    lock = "\n".join(f"[[package]] name = settle_invoice ledger {i}" for i in range(12)) + "\n"
    locks = {"text": ("poetry.lock", "sub/uv.lock"), "config": ("package-lock.json", "pnpm-lock.yaml")}
    files = {"text": ("one.txt", "two.md"), "config": ("one.yaml", "two.toml")}
    b = world({**{s: lock + f"# {s}\n" for ss in locks.values() for s in ss}, **{s: f"{BODY}# of {s}\n" for ss in files.values() for s in ss},
               "one.py": BODY, **NOTES}, words_only=words_only)
    for kind in locks:
        first = names(ask(b, WORDS, 2, modality=kind))
        assert sorted(first) == sorted(files[kind])  # two lockfiles that match as well do not take their places
        more = names(ask(b, WORDS, 4, modality=kind))
        assert sorted(more[:2]) == sorted(files[kind]) and {*more[2:]} == {*locks[kind]}  # but they are found
        named = names(ask(b, f"{locks[kind][0]} settle_invoice ledger package", 4, modality=kind))
        assert locks[kind][0] in named[:2] and all(modality_of(s) == kind for s in named)
    assert names(ask(b, WORDS, 5, modality="code")) == ["one.py"]
