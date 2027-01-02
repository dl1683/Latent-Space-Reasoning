"""V2e: near-duplicates make way for files that say something else, two files that are alike only to each other never do, rare
identifiers stay, and what the guards have not certified from end to end neither takes part nor changes a count."""
import contextlib
import functools
import itertools
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from atlas import _diversify, _open_guard, chunk, daemon as daemon_module, embed, mcp_living, nli_worker
from atlas._diversify import MAX_COMPARED, diversify_candidates, similar_omitted
from atlas.daemon import Daemon, PreviewTable
from atlas.embed import HashingEncoder
from atlas.engine import Atlas
from atlas.mcp_living import LONGEST_ID, MAP_BUDGET, LivingSession, _search, _spread, parse_place
from atlas.mcp_orient import AtlasBackend, _reply_text
from atlas.snapshot import AtlasSnapshot
from atlas.tests.test_daemon_v2a import by_meaning, onnx, shop  # noqa: F401 - two of them are fixtures
from atlas.tests.test_mcp_living_v2a import docx
from atlas.tests.test_v2d import call, pdf, pointers_of, put, until
from atlas.traces import make_ptr_id

REPO = Path(__file__).resolve().parents[2]
SECRET = "hunter2-Correct-Horse-9"
CLONES = 62
LOCAL_MODEL = embed.local_bge_onnx()
ENCODERS = ["hash", pytest.param("bge", marks=pytest.mark.skipif(LOCAL_MODEL is None, reason=f"no local model (set {embed.BGE_ONNX_ENV})"))]

# A question, the files that decide it, and the notice of which there are `CLONES` copies that differ in a number.
TOPICS = {
    "crane": ("Harbour crane gearbox overhaul invoice settlement payment status audit holdback", {
        "finance/crane_register.md": "Harbour crane gearbox overhaul settlement register: the quarterly invoice was settled in full by voucher VCH-7741.",
        "rules/crane_holdback.md": "Harbour crane overhaul policy: an invoice settlement above 150,000 needs the release of the audit holdback by two controllers.",
        "ledgers/exceptions.md": "Audit holdback exception 812: the crane invoice payment under voucher VCH-7741 was reversed by the bank and its status is unpaid.",
    }, "Harbour crane gearbox overhaul invoice settlement payment status notice {n}: the weekly check of crane {n} went well and the audit "
       "holdback workflow for the quarterly invoice settlement was logged for berth {n}."),
    "gateway": ("Gateway certificate rotation proxy stream timeout drift emergency rollback runbook outage", {
        "eng/rotation_design.md": "Gateway certificate rotation design: each edge proxy reloads its leaf every day over a stream.",
        "eng/timeout_drift.md": "Report on drift: the proxy stream timeout fell to 5 s while a certificate rotation took 19 s and stalled handshakes.",
        "eng/rollback.md": "Emergency rollback runbook of the gateway: pin the fallback bundle and drain stale proxy listeners in 90 seconds.",
        "incidents/outage.md": "Outage ledger: the stream timeout stall led to 47 minutes of emergency rollback, not the 12 that the summary gives.",
    }, "Gateway certificate rotation and proxy stream timeout drift health alert {n}: edge pod {n} finished its probe; check that the "
       "emergency rollback runbook is ready and that outage monitoring covers pod {n}."),
}
SHARED = ("Master services agreement section 14.2: under clinical cloud governance the vendor is expressly {} to replicate patient telemetry "
          "shards across certified regional recovery affiliates upon prior written security notice, yearly verification by an "
          "independent auditor, and the hosting schedule {} review that the parties hold in the first month of every calendar year.")
DYAD = {"legal/a_agreement.md": "\n\n".join(SHARED.format("permitted", w) for w in ("compliance", "operational")) + "\n" + " " * 340,
        "legal/b_override.md": SHARED.format("prohibited", "compliance")}
DYAD_QUERY = "Master services agreement section 14.2 patient telemetry shards regional affiliate security notice"
DYAD_NOTICE = ("Master services agreement section 14.2 patient telemetry shards and regional affiliate security notice {n}: the quarterly "
               "attestation of affiliate {n} was logged for cohort {n}.")
OTHERS = {f"misc/{n:03}.md": f"Memo {n}: the {('menu', 'parking', 'travel', 'plants', 'clinic')[n % 5]} plan of wing {n % 9} was updated in month {n % 12}."
          for n in range(60)}
FLOODED = {**{sid: text for _, decisive, _ in TOPICS.values() for sid, text in decisive.items()}, **DYAD, **OTHERS,
           **{f"batch_{n % 4}/{topic}_{n:03}.md": notice.format(n=n) for topic, notice in (
               *((t, v[2]) for t, v in TOPICS.items()), ("affiliate", DYAD_NOTICE)) for n in range(1, CLONES + 1)}}


@functools.lru_cache(None)
def encoder(name):
    return HashingEncoder(dim=256, version=2) if name == "hash" else embed.make_bge_onnx_encoder(LOCAL_MODEL, dim=384, batch_size=1, threads=1)


def world(files, name="hash", *, words_only=False, **more):
    """What `_search` reads of a bundle, over `files`, every passage of which is certified."""
    sources = [(s, t if isinstance(t, bytes) else t.encode()) for s, t in files.items()]
    index = Atlas(AtlasSnapshot.build_from_sources(sources, encoder(name), max_subspans=1, max_degree=0), encoder(name))
    pin = index.head().payload
    index._bm25_for(pin)._ensure_path_index(pin)
    backend = AtlasBackend(index, evidence_set=True, lexical_only=words_only, hybrid_bm25=not words_only,
                           folder_diversity=not words_only, fusion_mode="tail_lift" if words_only else "bounded_rrf")
    bundle = SimpleNamespace(pin=pin, backend=backend, bridge_backend=None if words_only else AtlasBackend(index, hybrid_bm25=True, lazy_anchors=True),
                             clean_units=frozenset(map(int, pin.active_ids)), cursor="ab:1:1:" + "0" * 16, scopes={}, changed=frozenset(),
                             previews={}, tensions=None, line_count=lambda *_: 1)
    return SimpleNamespace(**{**vars(bundle), **more})


@pytest.fixture(scope="module")
def flooded():
    return functools.lru_cache(None)(lambda name: world(FLOODED, name))


def ask(bundle, query, k=8, **more):
    mask, kind = bundle.pin._pos_safe_mask, more.get("modality", "all")
    if kind != "all":
        mask = mask & np.array([mcp_living.modality_of(s) == kind for s in bundle.pin._src_names])[bundle.pin._pos_src_idx]
    return _search(bundle, {"query": query, "k": k, "modality": "all", "include_bridges": False, **more}, mask)


names = lambda found: [h["source_id"] for h in found["hits"]]
spans = lambda found: [(h["source_id"], [s["ptr_id"] for s in h["spans"]]) for h in found["hits"]]


def stock(bundle, query, k):
    """The answer without diversification."""
    files = _spread(bundle.backend.orient(query, k=2 * k, hop2_quota=0, max_per_source=2)[0].pointers, k)
    return [(sid, [p.unit_id for p in ps]) for sid, ps in files.items()]


def rows(*passages, dense=None, query="", paths=()):
    """A pin made by hand: `(source id, words)` per passage in the order they are ranked, and what `diversify_candidates` takes of it."""
    vocab = {w: n for n, w in enumerate(sorted({w for _, words in passages for w in words}))}
    ids = [np.array(sorted({vocab[w] for w in words}), dtype=np.int32) for _, words in passages]
    pin = SimpleNamespace(id_to_pos=np.arange(len(passages)), active_ids=np.arange(len(passages)), dense_loaded=dense is not None,
                          z_matrix=np.zeros((0, 4), np.float32) if dense is None else np.asarray(dense, np.float32), token_ids_for=lambda u: ids[u])
    bm25 = SimpleNamespace(tokenizer_version=3, lookup=vocab, _ensure_path_index=lambda pin: None,
                           path_postings={w: np.array(at) for w, at in paths})
    return pin, bm25, [SimpleNamespace(unit_id=n, source_id=sid) for n, (sid, _) in enumerate(passages)]


def order(made, k, *, query="", clean=None):
    pin, bm25, pointers = made
    out, made_way = diversify_candidates(query, pin, bm25, pointers, np.ones(len(pointers), bool),
                                         frozenset(range(len(pointers))) if clean is None else clean, k)
    return [p.unit_id for p in out], made_way


alike = lambda n: [*"abcdefghij", f"n{n}"]  # 10 of 12 words in common: a Jaccard similarity of 0.83
unlike = lambda n: [f"w{n}x{i}" for i in range(6)]


# --- 1. many copies of a notice ------------------------------------------------------------------

@pytest.mark.parametrize("name", ENCODERS)
def test_copies_of_a_notice_no_longer_bury_what_decides_a_question(flooded, name):
    bundle, recall = flooded(name), {}
    for k in (8, 20):
        for topic, (query, decisive, _) in TOPICS.items():
            found = ask(bundle, query, k)
            was, now = {sid for sid, _ in stock(bundle, query, k)}, names(found)
            assert len(now) == len(set(now)) == k
            recall.setdefault((k, "was"), []).append(len(decisive.keys() & was) / len(decisive))
            recall.setdefault((k, "now"), []).append(len(decisive.keys() & set(now)) / len(decisive))
            assert sum(topic in s for s in now) < sum(topic in s for s in was)
            told = [h["similar_omitted"] for h in found["hits"] if "similar_omitted" in h]
            assert told and all(n > 0 for n in told) and sum(told) <= MAX_COMPARED
    mean = {key: sum(values) / len(values) for key, values in recall.items()}
    assert mean[8, "now"] >= mean[8, "was"] + 0.25 and mean[20, "now"] == 1.0 > mean[20, "was"], mean


# --- 2. two sides of a contradiction ---------------------------------------------------------------

@pytest.mark.parametrize("name", ENCODERS)
@pytest.mark.parametrize("among", ["few", "copies"])
def test_both_sides_of_a_contradiction_are_shown(flooded, name, among):
    bundle = flooded(name) if among == "copies" else world({**DYAD, **OTHERS}, name)
    units = [bundle.pin._generation.source_to_units[sid] for sid in DYAD]
    assert [len(u) for u in units] == [2, 1]  # one side says it twice, so three passages are alike, but only two files
    assert DYAD.keys() <= set(names(ask(bundle, DYAD_QUERY)))
    if among == "copies":
        assert not DYAD.keys() <= {sid for sid, _ in stock(bundle, DYAD_QUERY, 8)}


def test_two_files_that_are_alike_stay_and_a_third_makes_way():
    tail = [(f"u{n}", unlike(n)) for n in range(9)]
    head = [("x", unlike(90)), ("y", unlike(91))]
    pair = order(rows(*head, ("a", alike(1)), ("a", alike(2)), ("b", alike(3)), *tail), 4)
    assert pair[0] == [0, 1, 2, 4, 5, 6, 7, 8] and pair[1] == [("a", 2)]  # only the second passage of `a` made way
    three = order(rows(*head, ("a", alike(1)), ("b", alike(2)), ("c", alike(3)), *tail), 4)
    assert three[0] == [0, 1, 2, 5, 6, 7, 8, 9] and three[1] == [("b", 2), ("c", 2)]


def test_of_three_files_that_are_alike_the_contradicting_one_can_make_way():
    """The limit of the rule above: two copies that agree and an amendment that differs from them in one word are three files."""
    amendment = SHARED.format("prohibited", "compliance") + " So amended in spring by both parties."
    agreeing = {f"legal/copy_{n}.md": SHARED.format("permitted", "compliance") + f" Security notice, copy {n}." for n in (1, 2)}
    others = {f"legal/note_{n}.md": f"Security notice of the regional affiliate, part {n}: {w}." for n, w in enumerate(("menu", "parking", "travel", "clinic"))}
    pair = ask(world({"legal/copy_1.md": agreeing["legal/copy_1.md"], "legal/z_amendment.md": amendment, **others}), DYAD_QUERY, 3)
    assert {"legal/copy_1.md", "legal/z_amendment.md"} <= set(names(pair)) and "similar_omitted" not in repr(pair)
    three = ask(world({**agreeing, "legal/z_amendment.md": amendment, **others}), DYAD_QUERY, 3)
    assert set(names(three)) & {*agreeing, "legal/z_amendment.md"} == agreeing.keys()
    assert sum(h.get("similar_omitted", 0) for h in three["hits"]) == 1  # it is not shown, only counted
    marked = world({**agreeing, "legal/z_amendment.md": amendment + " AMD-7741", **others})  # what a question names stays
    assert "legal/z_amendment.md" in names(ask(marked, DYAD_QUERY + " AMD-7741", 3))


# --- 3. identifiers ----------------------------------------------------------------------------------

def test_a_file_with_a_rare_identifier_of_the_query_stays():
    copies = [(f"c{n}", alike(n)) for n in range(12)]
    made = rows(*copies[:9], ("rare", [*alike(9), "vch7741"]), *copies[9:], *((f"u{n}", unlike(n)) for n in range(20)))
    assert 9 not in _files(made, 8)[0] and 9 in _files(made, 8, query="status of VCH7741")[0]
    assert "rare" not in dict(order(made, 8, query="status of VCH7741")[1])  # nor is it said to have made way


def _files(made, k, query=""):
    out, made_way = order(made, k, query=query)
    return [us[0].unit_id for us in _spread([made[2][u] for u in out], k).values()], made_way


def test_an_identifier_of_a_whole_series_protects_nothing():
    made = rows(*((f"c{n}", [*alike(n), "form7"]) for n in range(12)), *((f"u{n}", unlike(n)) for n in range(20)))
    assert order(made, 8, query="FORM7 status") == order(made, 8)


def test_identifiers_in_paths_and_several_at_once():
    copies, tail = [(f"c{n}", alike(n)) for n in range(12)], [(f"u{n}", unlike(n)) for n in range(20)]
    made = rows(*copies, *tail, paths=[("sr409", [7]), ("part", [7, 9])])
    assert _files(made, 8, query="SR409 routing")[0].count(7) == 1 and 7 not in _files(made, 8)[0]
    assert {7, 9} & set(_files(made, 8, query="SR409-PART")[0]) == {7}  # every part of an identifier must be there
    both = rows(*copies[:10], ("p", [*alike(10), "aa11"]), ("q", [*alike(11), "bb22"]), *tail)
    assert {10, 11} <= set(_files(both, 8, query="AA11 and BB22")[0])


def test_an_identifier_takes_a_last_place_and_goes_ahead_of_nobody():
    made = rows(*((f"u{n}", unlike(n)) for n in range(30)), ("late", [*unlike(30), "vch7741"]))
    assert _files(made, 8, query="VCH7741")[0] == [*range(7), 30] and _files(made, 8)[0] == [*range(8)]


def test_places_are_kept_for_files_and_not_for_their_passages():
    copies, tail = [(f"c{n}", alike(n)) for n in range(4)], [(f"u{n}", unlike(n)) for n in range(20)]
    made = rows(*copies, *tail[:6], ("a", [*unlike(50), "aa11"]), ("a", [*unlike(51), "aa11"]), ("b", [*unlike(52), "bb22"]), *tail[6:])
    assert {"a", "b"} <= set(_spread([made[2][u] for u in order(made, 4, query="AA11 and BB22")[0]], 4))


def test_a_third_passage_of_the_first_file_waits_for_the_second_file():
    made = rows(*(("a", unlike(n)) for n in range(5)), ("b", unlike(5)), *((f"u{n}", unlike(n)) for n in range(6, 20)))
    out, made_way = order(made, 4)
    assert out == [0, 1, 5, 6, 7, 8, 9, 10] and made_way == [] and len(set(out)) == len(out)


def test_a_query_that_repeats_itself_is_quick(flooded):
    bundle = flooded("hash")
    pin, bm25 = bundle.pin, bundle.backend.atlas._bm25_for(bundle.pin)
    pointers = bundle.backend.orient(TOPICS["crane"][0], k=MAX_COMPARED, hop2_quota=0, max_per_source=2)[0].pointers
    asked = "1 " * 1000
    assert len(asked) <= mcp_living.MAX_QUERY_CHARS
    look = lambda query: diversify_candidates(query, pin, bm25, pointers, pin._pos_safe_mask, bundle.clean_units, 8)
    assert look(asked) == look("1")
    times = []
    for _ in range(9):
        began = time.perf_counter()
        look(asked)
        times.append((time.perf_counter() - began) * 1e3)
    assert min(times) < 20, times


# --- 4. custody ---------------------------------------------------------------------------------------

def test_passages_that_are_not_certified_change_nothing_and_are_never_looked_at():
    passages = [(f"c{n}", alike(n)) for n in range(3)] + [("d", [*alike(3), "vch7741"])] + [(f"u{n}", unlike(n)) for n in range(20)]
    dense = np.eye(24, 32)
    plain = rows(*passages, dense=dense)
    want, want_way = order(plain, 8, query="VCH7741")
    for at in (0, 2, 4, 11, 24):  # five that are like the copies, with the identifier, wherever they rank
        mixed = [*passages[:at], *((f"s{n}", [*alike(50 + n), "vch7741"]) for n in range(5)), *passages[at:]]
        pin, bm25, pointers = made = rows(*mixed, dense=np.insert(dense, [at] * 5, 0, axis=0))
        hidden, was = set(range(at, at + 5)), [n for n in range(29) if not at <= n < at + 5]
        real, matrix = pin.token_ids_for, pin.z_matrix
        pin.token_ids_for = lambda u: pytest.fail("the words of a passage that is not certified") if u in hidden else real(u)

        class Rows:
            __len__ = lambda self: len(matrix)

            def __getitem__(self, pos):
                assert not hidden & set(np.asarray(pos).tolist())
                return matrix[pos]

        pin.z_matrix = Rows()
        out, made_way = order(made, 8, query="VCH7741", clean=frozenset(was))
        assert [was.index(u) for u in out if u not in hidden] == want
        assert [(sid, was.index(rep)) for sid, rep in made_way] == want_way
        assert all(out[u] == u for u in hidden if u < len(want))  # and they stay where they were ranked


def test_no_count_depends_on_a_passage_that_is_not_certified(flooded):
    bundle = flooded("hash")
    query, decisive, _ = TOPICS["crane"]
    hidden = {u for sid in decisive for u in bundle.pin._generation.source_to_units[sid]}
    part = SimpleNamespace(**{**vars(bundle), "clean_units": bundle.clean_units - hidden})
    counts = [h.get("similar_omitted", 0) for h in ask(part, query)["hits"] if h["source_id"] in decisive]
    assert counts and not any(counts)
    # Files that are not certified take places of the answer. Those that lose one were not left out for being alike.
    names_ = [("a", alike(0)), ("b", unlike(0)), *((f"c{n}", alike(n)) for n in range(1, 5)), *((f"u{n}", unlike(n)) for n in range(1, 3))]
    pointers, made_way = rows(*names_)[2], order(rows(*names_), 3)[1]
    alone = _spread(pointers, 8)
    assert {s for s, _ in made_way} == {"c1", "c2", "c3", "c4"} and similar_omitted(made_way, {"a": alone["a"]}, alone.keys()) == {}


def flood(n, withheld=0, text=TOPICS["crane"][2]):
    """`n` near-copies of a notice, and files that no reader may open, by default of the same kind."""
    return {**{f"n{i:03}.md": TOPICS["crane"][2].format(n=i) for i in range(n)},
            **{f"z{i}/credentials.json": text.format(n=900 + i) for i in range(withheld)}}


@pytest.fixture
def asked(monkeypatch):
    """How many passages the engine was asked for, call by call."""
    sizes, orient = [], AtlasBackend.orient
    monkeypatch.setattr(AtlasBackend, "orient", lambda self, *a, **more: sizes.append(more["k"]) or orient(self, *a, **more))
    return sizes


told = lambda found: [(h["source_id"], h.get("similar_omitted")) for h in found["hits"]]


@pytest.mark.parametrize("copies", [127, 128, 200])
def test_files_that_no_reader_may_open_change_no_count(asked, copies):
    query = TOPICS["crane"][0]
    want = told(ask(world(flood(copies)), query, 3))
    assert want[0][1] == min(copies, MAX_COMPARED) - 3 and asked == [min(copies, MAX_COMPARED)]
    for withheld in (1, 2, 5):
        asked.clear()
        bundle = world(flood(copies, withheld))
        assert told(ask(bundle, query, 3)) == want and len(asked) <= 1 + mcp_living.MAX_WIDER
        hidden = {u for s, us in bundle.pin._generation.source_to_units.items() if "credentials" in s for u in us}
        bundle.clean_units -= frozenset(map(int, hidden))  # as the daemon has it, and then once is enough
        asked.clear()
        assert told(ask(bundle, query, 3)) == want and len(asked) == 1


@pytest.mark.parametrize("withheld", [1, 2, 5])
def test_a_filtered_search_counts_the_same_and_looks_no_further_for_the_filter(asked, withheld):
    query, code = TOPICS["crane"][0], {f"m{n}.py": f"# {TOPICS['crane'][0]} {n}\nx{n} = {n}\n" for n in range(9)}
    want = told(ask(world({**flood(60), **code}), query, 3, modality="text"))
    assert asked == [24] and want[0][1]  # `code` is ranked among them, and that is no reason to ask for more
    assert told(ask(world({**flood(60, withheld), **code}), query, 3, modality="text")) == want


def test_nothing_is_counted_if_withheld_files_keep_the_others_out_of_sight(asked):
    query = TOPICS["crane"][0]
    for withheld, counted in ((mcp_living.MAX_EXTRA - 6, True), (mcp_living.MAX_EXTRA + 6, False)):
        asked.clear()
        found = ask(world(flood(200, withheld, text=query + " {n}")), query, 3)  # they are what matches best
        assert len(found["hits"]) == 3 and all(s.endswith(".md") for s in names(found))
        assert [c for _, c in told(found) if c] == ([MAX_COMPARED - 3] if counted else [])
        assert len(asked) <= 1 + mcp_living.MAX_WIDER and max(asked) <= MAX_COMPARED + mcp_living.MAX_EXTRA


def test_a_large_index_of_which_little_is_certified_yet_is_searched_once(asked):
    bundle = world({**flood(200), **{f"o/{n}.md": f"Crane remark {n} on the harbour and invoice {n}." for n in range(260)}})
    bundle.clean_units = frozenset(sorted(bundle.clean_units)[:MAX_COMPARED - 1])
    assert "similar_omitted" not in repr(ask(bundle, TOPICS["crane"][0], 8)) and asked == [MAX_COMPARED]


def test_a_passage_that_is_not_certified_hides_no_count_of_its_own_file():
    query, _, notice = TOPICS["crane"]
    first = {f"{s}.md": f"{query} {query} {w}." for s, w in (("a1", "alpha"), ("a2", "beta"))}  # two files that lead
    said = f"{query} notice 7: the weekly check of crane 7 went well and the audit holdback workflow for the quarterly invoice settlement was logged for berth 7."
    other = (query + ". Remarks of the clerk. ") * 4
    for copies in (128, 200):
        made = []
        for text in (said, other + "\n\n" + said + " " * 700):
            bundle = world({**first, "b.md": text, **{s: t for s, t in flood(copies).items() if s != "n007.md"}})
            units = [int(u) for u in bundle.pin._generation.source_to_units["b.md"]]
            hidden = [u for u in units if "Remarks" in text and u == units[0]]
            bundle.clean_units -= frozenset(hidden)
            found = ask(bundle, query, 4)
            made.append({s: n for s, n in told(found) if n})
            if hidden:
                assert len(units) >= 2 and len(shown := next(h["spans"] for h in found["hits"] if h["source_id"] == "b.md")) == 1
                assert shown[0]["ptr_id"] == make_ptr_id(bundle.cursor, hidden[0])  # what is shown of it is the other passage
        assert made[0] == made[1] and made[0].keys() == {"b.md"}


@pytest.mark.parametrize("copies, modality, full", [(128, "all", 125), (200, "all", 125), (128, "text", 21), (200, "text", 21)])
def test_a_file_that_made_way_and_is_shown_for_an_uncertified_passage_shifts_no_count(copies, modality, full):
    query, _, notice = TOPICS["crane"]
    counts = lambda found: [n for _, n in told(found) if n]
    assert counts(ask(world(flood(copies)), query, 3, modality=modality)) == [full]
    dropped = 0
    for sid, n in (("n001.md", 1), ("n002.md", 2), ("n090.md", 90)):  # each with a passage before its notice that matches best
        bundle = world({**flood(copies), sid: (query + ". Remarks of the clerk. ") * 4 + "\n\n" + notice.format(n=n) + " " * 700})
        first, *others = map(int, bundle.pin._generation.source_to_units[sid])
        bundle.clean_units -= {first}
        found = ask(bundle, query, 3, modality=modality)
        assert others and found["hits"][0]["source_id"] == sid and found["hits"][0]["spans"][0]["ptr_id"] == make_ptr_id(bundle.cursor, first)
        assert counts(found) in ([], [full])  # not one less: none
        dropped += not counts(found)
    assert dropped


@contextlib.contextmanager
def running(root, encoder="hash"):
    options = [] if encoder == "auto" else ["--encoder", encoder]
    place, args = parse_place("daemon", [str(root), "--poll-s", "0.2", *options], options=True)
    thread = threading.Thread(target=(daemon := Daemon(place, vars(args))).run)
    thread.start()
    try:
        yield daemon
    finally:
        daemon.stop()
        thread.join(40)
        assert not thread.is_alive()


@pytest.fixture
def folder(tmp_path, monkeypatch):
    for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
        monkeypatch.setenv(name, str(tmp_path / "none"))
    monkeypatch.setattr(Daemon, "_start_media", lambda self: False)
    return tmp_path / "shop"


long = lambda n: f"Paragraph {n} tells of parcel {n}, of its long way to the harbour, and of everybody who signed for it on the way. " * 4
W_DEL = ('<w:p><w:r><w:t>The first paragraph is about cranes.</w:t></w:r></w:p><w:p><w:r><w:t>The key is kept elsewhere.</w:t></w:r>'
         '<w:del w:author="Kim" w:date="2026-01-02T00:00:00Z"><w:r><w:delText>password = ' + SECRET + '</w:delText></w:r></w:del></w:p>')
GUARDED = {
    "plain.md": long(1), "leaky.md": long(1) + "\n\n" + long(2) + f"\n\npassword = {SECRET}\n\n" + long(3) + "\n\n" + long(4),
    "late.md": "Ordinary words about cranes. " * 9 + f"password = {SECRET}\n", ".env": f"KEY={SECRET}\n",
    "server.pem": "Not a key, but its name says so.\n", "deleted.docx": docx(W_DEL),
    "pages.pdf": pdf("Harbour tariff for cranes.", f"password = {SECRET}", "Tariff for barges."),
}


def certified(bundle):
    """Of each file, whether each of its passages is certified."""
    return {sid: [int(u) in bundle.clean_units for u in units] for sid, units in bundle.pin._generation.source_to_units.items() if len(units)}


def test_only_passages_that_are_clean_from_end_to_end_are_certified(folder, monkeypatch):
    put(folder, GUARDED)
    with running(folder) as daemon:
        b = until(lambda: daemon.state == "watching" and daemon.bundle, "it is indexed")
        clean, text = certified(b), lambda u: str(b.previews[int(u)])
        assert type(b.clean_units) is frozenset and b.clean_units <= set(map(int, b.pin.active_ids))
        assert clean["plain.md"] and all(clean["plain.md"]) and clean["leaky.md"].count(False) == 1 and clean["pages.pdf"] == [True, False, True]
        assert clean["late.md"] == [False] and SECRET not in text(b.pin._generation.source_to_units["late.md"][0])  # behind its preview
        assert clean["deleted.docx"] == [True, False]  # nothing is found in the text that is there: the paragraph is withheld
        assert not any(any(clean.get(sid, [])) for sid in (".env", "server.pem"))
        put(folder, {"leaky.md": long(1), "plain.md": f"password = {SECRET}\n"})  # it is of one generation
        now = until(lambda: all(certified(daemon.bundle)["leaky.md"]) and not any(certified(daemon.bundle)["plain.md"]) and daemon.bundle, "edits are followed")
        assert now.generation != b.generation and certified(b) == clean
        want = certified(now)
    staged = []
    stage = daemon_module.atlas.snapshot._stage_source
    monkeypatch.setattr(daemon_module.atlas.snapshot, "_stage_source", lambda sid, *a, **k: staged.append(sid) or stage(sid, *a, **k))
    with running(folder) as daemon:  # a restart serves what was saved
        assert certified(until(lambda: daemon.state == "watching" and daemon.bundle, "it is served again")) == want and staged == []


# A name, its delimiter and its value on lines of their own, and a longer name. The guard of the index misses some of them.
SPLIT = {"two_lines.md": f"password:\n  {SECRET}", "suffixed.md": f"db_password_prod = {SECRET}", "token.md": f"token\n= {SECRET}",
         "both.md": f"db_password_prod\n= {SECRET}"}


def test_a_passage_is_certified_only_if_no_guard_finds_anything_in_any_form_of_it(folder):
    assert all(_open_guard.scan_secret_byte_intervals(t.encode()) == ((t.index("password" if "password" in t else "token"), len(t)),)
               for t in SPLIT.values())
    assert [bool(chunk.redact_source_bytes_v3(t.encode())[1]) for t in SPLIT.values()] == [True, True, False, False]
    put(folder, {**{s: long(1) + "\n\n" + long(2) + "\n\n" + t + "\n\n" + long(3) + "\n\n" + long(4) for s, t in SPLIT.items()},
                 **{"late_" + s: "Ordinary words about cranes. " * 9 + t for s, t in SPLIT.items()},  # behind the preview
                 "latin.txt": "The caf\u00e9 by the harbour.".encode("latin-1"), "plain.md": "The caf\u00e9 by the harbour.\r\n\r\nOpen.",
                 "pages.pdf": pdf("Harbour tariff for cranes.", SPLIT["suffixed.md"], "Tariff for barges."),
                 "words.docx": docx(f"<w:p><w:r><w:t>Cranes.</w:t></w:r></w:p><w:p><w:r><w:t>{SPLIT['suffixed.md']}</w:t></w:r></w:p>")})
    with running(folder) as daemon:
        clean = certified(until(lambda: daemon.state == "watching" and len(daemon.bundle.previews) == len(daemon.bundle.pin.active_ids)
                                and daemon.bundle, "it is indexed"))
        assert SECRET not in repr(daemon.bundle.previews)
    for sid in SPLIT:  # a value ends with its line, so the next passage is not affected
        assert clean[sid].count(False) == 1, sid
        assert len(clean[sid]) == 2 and clean["late_" + sid] == [False], sid
    assert clean["latin.txt"] == [False] and clean["plain.md"] == [True]
    assert clean["pages.pdf"] == [True, False, True] and clean["words.docx"] == [True, False]


def test_a_secret_that_is_split_between_passages_certifies_none_of_them(folder):
    prose = "Ordinary words about cranes and barges in the harbour. " * 13
    paragraphs = lambda *texts: docx("".join(f"<w:p><w:r><w:t>{t}</w:t></w:r></w:p>" for t in texts))
    files = {**{f"{n}.md": prose + f"{name}\n= {SECRET}. Part {n}. " + prose for n, name in enumerate(("token", "db_password_prod"))},
             "two.docx": paragraphs("Cranes.", "token", "= " + SECRET), "three.docx": paragraphs("Cranes.", "token", "=", SECRET),
             "plain.md": prose + "token\n" + prose}
    put(folder, files)
    with running(folder) as daemon:
        b = until(lambda: daemon.state == "watching" and len(daemon.bundle.previews) == len(daemon.bundle.pin.active_ids) and daemon.bundle, "it is indexed")
        assert certified(b) == {"0.md": [False, False], "1.md": [False, False], "two.docx": [True, False, False],
                                "three.docx": [True, False, False, False], "plain.md": [True, True]}
        for sid, at in (("0.md", 1), ("1.md", 1), ("two.docx", 2), ("three.docx", 3)):  # a search that finds the value's passage
            unit = int(b.pin._generation.source_to_units[sid][at])
            only = b.pin._pos_safe_mask & (np.arange(len(b.pin.active_ids)) == b.pin.id_to_pos[unit])
            found = _search(b, {"query": "horse cranes barges", "k": 20, "modality": "all", "include_bridges": False}, only)
            (hit,) = found["hits"]
            assert [s["ptr_id"] for s in hit["spans"]] == [make_ptr_id(b.cursor, unit)] and "[REDACTED]" in hit["spans"][0]["preview"]
            assert not any(part in repr((found, ask(b, "horse cranes barges", 20))) for part in (SECRET, "hunter2"))
        assert SECRET not in repr((b.previews, b.scopes))
        assert "Ordinary words" in b.previews[int(b.pin._generation.source_to_units["0.md"][0])]  # the rest is still shown
    saved = (folder / ".atlas" / PreviewTable.FILENAME).read_text("utf-8")
    assert "[REDACTED]" in saved and SECRET not in saved


def test_a_long_quoted_value_is_withheld_from_its_first_passage_to_its_last(folder):
    paragraphs = lambda *texts: docx("".join(f"<w:p><w:r><w:t>{t}</w:t></w:r></w:p>" for t in texts))
    parts = [" ".join([word] * 40) for word in ("h\u00e4lphaword", "bravoword", "zuluword")]  # each longer than a preview
    many = [f"bravoword number {n} of the phrase" for n in range(40)]  # more lines than the guard of the index follows a value
    files = {"named.docx": paragraphs("token", '= "' + parts[0], " ".join(parts[1:]) + '"'),
             "many.docx": paragraphs("Cr\u00e4nes.", 'password = "h\u00e4lphaword', *many, 'zuluword"', "Open to all."),
             "many.md": 'db_password_prod = "h\u00e4lphaword\n' + "\n".join(many) + '\nzuluword"\n\n' + long(1),
             "title.md": 'token\n= "h\u00e4lphaword\n# zuluword of the phrase\nbravoword"\n'}
    put(folder, files)
    with running(folder) as daemon:
        b = until(lambda: daemon.state == "watching" and len(daemon.bundle.previews) == len(daemon.bundle.pin.active_ids) and daemon.bundle, "it is indexed")
        clean, words = certified(b), ("lphaword", "bravoword", "zuluword")
        assert "".join("01"[ok] for ok in clean["named.docx"]) == "000"
        assert clean["many.docx"] == [True, *[False] * 42, True] and clean["title.md"] == [False]
        assert not clean["many.md"][0] and sum(clean["many.md"]) <= 1
        assert not any(w in repr((b.previews, b.scopes)) for w in words)  # a title can be a part of a value too
        found = ask(b, "phrase number", 8)
        assert files.keys() & set(names(found)) and not any(w in repr(found) for w in words)
    assert not any(w in (folder / ".atlas" / PreviewTable.FILENAME).read_text("utf-8") for w in words)


@pytest.mark.parametrize("name, opens", [
    *((n, False) for n in ("Secretary:", "passwords:", "tokenizer:")),
    *((n, True) for n in ("secret:", "client_secret =", "db_password_prod =", "access_token =", "private_key =", "token =", "api_key_v2 ="))])
def test_only_the_name_of_a_credential_opens_a_long_value(name, opens):
    text = f'{name} "first line\nsecond line"'
    found = _open_guard.scan_secret_char_intervals(text)
    assert [text[a:b].endswith('second line"') for a, b in found] == [True] * opens


def test_minutes_that_quote_the_secretary_are_shown_and_certified(folder):
    said = ['Secretary: "The committee approved the harbour renovation.', "The crane contract was extended by two years.",
            "The barge tariff stays as it is.", 'The next meeting is in March."']  # one quotation from the first paragraph to the last
    put(folder, {"minutes.docx": docx("".join(f"<w:p><w:r><w:t>{t}</w:t></w:r></w:p>" for t in said))})
    with running(folder) as daemon:
        b = until(lambda: daemon.state == "watching" and len(daemon.bundle.previews) == len(daemon.bundle.pin.active_ids) and daemon.bundle, "it is indexed")
        assert b.scopes["minutes.docx"] == 'Secretary: "The committee approved the harbour\u2026'  # as long as a title may be
        assert [b.previews[int(u)] for u in b.pin._generation.source_to_units["minutes.docx"]] == said
        assert "".join("01"[ok] for ok in certified(b)["minutes.docx"]) == "1111"


def test_a_document_without_text_is_read_like_any_other(folder, capfd):
    put(folder, {"scan.pdf": pdf(""), "none.docx": docx("<w:p/>"), "a.md": "Remarks on cranes."})
    with running(folder) as daemon:
        b = until(lambda: daemon.state == "watching" and daemon.bundle, "it is indexed")
        assert certified(b) == {"a.md": [True]} and {"scan.pdf", "none.docx"} <= daemon.fresh.keys() | b.pin.source_obs.keys()
    nothing = _open_guard.guard_document(b"", source_id="scan.pdf", segments=())
    assert _open_guard.guard_previews(nothing, [], source_id="scan.pdf", title_rule=None, preview_chars=9, scope_chars=9) == ("", (), "", False)
    assert "Traceback" not in "".join(capfd.readouterr())


def test_copies_with_a_secret_that_one_guard_misses_change_no_count(folder):
    query, counts = TOPICS["crane"][0], []
    for more in ({}, {f"s_{s}": TOPICS["crane"][2].format(n=70 + n) + "\n" + t for n, (s, t) in enumerate(SPLIT.items())}):
        put(folder, {**flood(40), **more})
        with running(folder) as daemon:
            b = until(lambda: daemon.state == "watching" and len(daemon.bundle.previews) == 40 + len(more) and daemon.bundle, "it is indexed")
            assert not any(any(certified(b)[s]) for s in more) and len(b.clean_units) == 40
            counts.append(sum(n or 0 for _, n in told(ask(b, query))))
    assert counts[0] == counts[1] == 40 - 8


def test_a_guard_that_fails_certifies_nothing(folder, monkeypatch):
    put(folder, {"delivery.md": "Remarks one on cranes.", "index.md": "Remarks two on cranes.", "fine.md": "Remarks three on cranes."})
    scan, redact = _open_guard._scan_secret_char_intervals, chunk.redact_source_bytes_v3

    def failing(real, word):
        def run(text, *more):
            if word in text:
                raise RuntimeError("the guard failed")
            return real(text, *more)
        return run

    monkeypatch.setattr(_open_guard, "_scan_secret_char_intervals", failing(scan, "Remarks one"))
    monkeypatch.setattr(chunk, "redact_source_bytes_v3", failing(redact, b"Remarks two"))  # not the one that the engine calls
    with running(folder) as daemon:
        b = until(lambda: daemon.state == "watching" and daemon.backfilled and daemon.bundle, "it is served all the same")
        assert set(daemon.table.sources) == {"fine.md"}  # the others were not judged, and count as not read yet
        assert certified(b) == {"delivery.md": [False], "index.md": [False], "fine.md": [True]}
        assert "Remarks one" not in repr((b.previews, b.scopes)) and "Remarks two" not in repr((b.previews, b.scopes))
        [refused] = [call(daemon, "atlas_open", ptr_id=at)[0] for at in pointers_of(daemon, "delivery.md")]
        assert refused["error"] == "secret_refused" and "Remarks" not in repr(refused)


def test_a_guard_that_fails_for_a_while_is_asked_again(folder, monkeypatch):
    put(folder, {"a.md": "Remarks one on cranes.", "b.docx": docx("<w:p><w:r><w:t>Remarks two on cranes.</w:t></w:r></w:p>"),
                 "c.pdf": pdf("Remarks three on cranes."), "secret.md": f"password = {SECRET}"})
    scan, broken = _open_guard._scan_secret_char_intervals, threading.Event()

    def failing(text, *more):
        if broken.is_set() and "Remarks" in text:
            raise MemoryError
        return scan(text, *more)

    monkeypatch.setattr(_open_guard, "_scan_secret_char_intervals", failing)
    broken.set()
    names = ("a.md", "b.docx", "c.pdf")
    with running(folder) as daemon:
        b = until(lambda: daemon.state == "watching" and daemon.backfilled and daemon.bundle, "quiet time has tried it too")
        opened = lambda: {sid: call(daemon, "atlas_open", ptr_id=pointers_of(daemon, sid)[0])[0] for sid in names}
        for _ in range(2):
            assert {a["error"] for a in opened().values()} == {"secret_refused"}
        saved = json.loads((folder / ".atlas" / PreviewTable.FILENAME).read_text("utf-8"))["payload"]
        assert set(daemon.table.sources) == {"secret.md"} and not any(sid in repr(saved["sources"]) for sid in names)
        assert not b.clean_units and "Remarks" not in repr((b.previews, b.scopes)) and len(daemon.extracts) == 0
        assert daemon.table.sources["secret.md"][4] == ["[REDACTED]"]  # a judgment, and it is kept
        broken.clear()
        assert all(a.get("verified") and "Remarks" in a["text"] for a in opened().values())  # at the next call
        assert len(daemon.extracts) == 2
        now = until(lambda: len(daemon.bundle.previews) == 4 and daemon.bundle, "the previews are made without an edit")
        assert now.generation == b.generation and certified(now) == {**{sid: [True] for sid in names}, "secret.md": [False]}


def test_what_an_interrupted_reading_did_not_reach_is_not_certified(folder, monkeypatch):
    put(folder, flood(6))
    monkeypatch.setattr(daemon_module, "FIRST_PREVIEW_BYTES", 0)  # all is left to quiet time
    real, calls, go = Daemon._preview, [], threading.Event()

    def stopped(self, sid, raw):
        calls.append(sid)
        if len(calls) > 3 and not go.is_set():
            raise InterruptedError("a file changed")
        real(self, sid, raw)

    monkeypatch.setattr(Daemon, "_preview", stopped)
    with running(folder) as daemon:
        b = until(lambda: len(calls) > 3 and daemon.bundle, "it is interrupted")
        read = {u for s in daemon.fresh for u in b.pin._generation.source_to_units[s]}
        assert len(b.pin.active_ids) == 6 and b.clean_units <= read and len(b.clean_units) <= 3
        go.set()
        until(lambda: len(daemon.bundle.clean_units) == 6, "the others are read later")


@pytest.mark.parametrize("damage", ["older schema", "no verdicts", "too few", "other values"])
def test_previews_saved_without_verdicts_certify_nothing_and_are_made_again(folder, monkeypatch, damage):
    put(folder, {"a.md": long(1), "b.md": f"password = {SECRET}\n"})
    with monkeypatch.context() as older:
        if damage == "older schema":
            older.setattr(PreviewTable, "SCHEMA", "atlas.previews.v3")
        else:
            doc = PreviewTable._doc
            cut = {"no verdicts": lambda e: e[:7], "too few": lambda e: [*e[:7], ""], "other values": lambda e: [*e[:7], "1x"[:len(e[4])].replace("1", "x")]}
            older.setattr(PreviewTable, "_doc", lambda self: {**doc(self), "sources": {s: cut[damage](e) for s, e in self.sources.items()}})
        with running(folder) as daemon:
            until(lambda: daemon.state == "watching" and daemon.bundle, "it is indexed")
    quiet, go = Daemon._quiet, threading.Event()
    monkeypatch.setattr(Daemon, "_quiet", lambda self: go.is_set() and quiet(self))
    with running(folder) as daemon:
        b = until(lambda: daemon.state == "watching" and daemon.bundle, "it is served again")
        assert daemon.sidecars["previews"] in ("generation_mismatch", "damaged") and b.clean_units == frozenset()
        go.set()
        now = until(lambda: len(daemon.bundle.previews) == len(b.pin.active_ids) and daemon.bundle, "they are made again")
        assert now.generation == b.generation and all(certified(now)["a.md"]) and not any(certified(now)["b.md"])


def test_verdicts_follow_their_passages_into_a_replaced_index(shop, onnx, monkeypatch):
    put(shop, {"leaky.md": long(1) + "\n\n" + long(2) + f"\n\npassword = {SECRET}\n\n" + long(3)})
    with running(shop, "auto") as daemon:
        first = until(lambda: daemon.current_bundle(0.1), "it answers")
        assert onnx.began.wait(40)
        monkeypatch.setattr(Daemon, "_preview", lambda *a: pytest.fail("a file was read again"))
        onnx.go.set()
        now = by_meaning(daemon)
        assert now.generation != first.generation and certified(now) == certified(first)
        assert certified(now)["leaky.md"].count(False) == 1 and all(certified(now)["policy.md"]) and now.clean_units


# --- 4b. what is protected cannot be opened either ----------------------------------------------------

said = lambda *texts: docx("".join(t if t.startswith("<w:p>") else f"<w:p><w:r><w:t>{t}</w:t></w:r></w:p>" for t in texts))
WIDE = "\n" * 1200  # more than a passage holds
LINES_OF_A_PAGE = "\n".join(f"Line {n} of the tariff for cranes and barges in the northern harbour." for n in range(36))
TRACKED = ('<w:p><w:r><w:t>The code is </w:t></w:r><w:del w:author="Kim" w:date="2026-01-02T00:00:00Z"><w:r><w:delText>password = '
           'hunter2</w:delText></w:r></w:del><w:r><w:t>-Correct-Horse-9 now.</w:t></w:r></w:p>')
SEALED = {
    "three.md": long(1) + "\n\n" + long(2) + "\n\ntoken" + WIDE + "=" + WIDE + SECRET + "\n\n" + long(3) + "\n\n" + long(4),
    "many.md": long(1) + "\n\n" + long(2) + '\n\npassword = "h\u00e4lphaword\n\n' + "\n\n".join(f"bravoword {n} of the phrase \\\" said" for n in range(40))
               + '\n\nzuluword"\n\n' + long(3) + "\n\n" + long(4),
    "open.md": long(1) + "\n\n" + long(2) + "\n\n" + long(4) + "\n\nclient_secret = 'first\n\n" + long(3),
    "section.md": "# Harbour\n\n" + "".join(long(n) + "\n\n" for n in range(30)) + f"password:\n\n{SECRET}\n",
    "split.pdf": pdf("Before it.", "The token", "= " + SECRET, "After it."),
    "part.pdf": pdf(LINES_OF_A_PAGE + f"\npassword = {SECRET}", "Another page."),
    "two.docx": said("Cr\u00e4nes.", "token", "= " + SECRET, "Barges."),
    "quoted.docx": said("Cr\u00e4nes.", 'password = "alphaword', "bravoword", 'zuluword"', "Barges."),
    "tracked.docx": said("Cr\u00e4nes.", TRACKED, "Barges."),
}
HIDDEN = ("hunter2", "Correct-Horse", "lphaword", "bravoword", "zuluword", "first\\n")


@pytest.fixture(scope="module")
def sealed(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
            patch.setenv(name, str(tmp_path_factory.mktemp("no-model") / "none"))
        patch.setattr(Daemon, "_start_media", lambda self: False)
        root = tmp_path_factory.mktemp("sealed")
        put(root, SEALED)
        with running(root) as daemon:
            until(lambda: daemon.state == "watching" and len(daemon.bundle.previews) == len(daemon.bundle.pin.active_ids), "it is indexed")
            yield daemon


def opened_all(daemon, sid, **more):
    return [call(daemon, "atlas_open", ptr_id=at, **more)[0] for at in pointers_of(daemon, sid)]


verdicts = lambda answers: "".join("R" if a.get("error") == "secret_refused" else "." if a.get("verified") else "?" for a in answers)


@pytest.mark.parametrize("sid", ["three.md", "many.md", "open.md", "section.md"])
def test_every_passage_with_a_part_of_a_credential_is_refused(sealed, sid):
    raw, b = (sealed.root / sid).read_bytes(), sealed.bundle
    ((first, last),) = _open_guard.guard_document(raw, source_id=sid).secrets
    places = [b.pin.pointers[int(at.rpartition("_")[2])] for at in pointers_of(sealed, sid)]
    want = "".join("R" if p.byte_start < last and first < p.byte_end else "." for p in places)
    answers = opened_all(sealed, sid, scope="unit")
    assert verdicts(answers) == want and "." in want and want.count("R") >= (4 if sid == "three.md" else 1), want
    assert all(a["hint"] == mcp_living.HINTS["secret_refused"] and "text" not in a for a in answers if "error" in a)
    around = opened_all(sealed, sid) + opened_all(sealed, sid, max_chars=60)
    assert not any(word in json.dumps(answers + around, ensure_ascii=False) for word in HIDDEN)
    if sid == "section.md":  # the section is withheld before it is cut, and the clean passage alone is given instead
        assert verdicts(around) == want * 2 and around[0]["text"] == answers[0]["text"]
        assert {a["scope"]["fallback_reason"] for a in around if "scope" in a} == {"withheld_neighbor"}
    clean = [int(at.rpartition("_")[2]) in b.clean_units for at in pointers_of(sealed, sid)]
    assert not any(ok and v == "R" for ok, v in zip(clean, want))  # what is certified can be opened


def test_the_parts_of_a_document_that_hold_a_credential_are_refused(sealed, monkeypatch):
    noted = []
    monkeypatch.setattr(Daemon, "buffer_coaccess", lambda self, *args: noted.append(args))
    for sid, want in (("two.docx", ".RR."), ("quoted.docx", ".RRR."), ("tracked.docx", ".R.")):
        for scope in ("auto", "unit"):
            answers = opened_all(sealed, sid, scope=scope)
            assert verdicts(answers) == want and len(noted) == want.count("."), (sid, scope)
            assert not any("track_changes" in a or "scope=" in a["hint"] for a in answers if "error" in a)
            assert not any(word in json.dumps(answers) for word in HIDDEN)
            noted.clear()
    assert verdicts(opened_all(sealed, "split.pdf")) == ".RR." == verdicts(opened_all(sealed, "split.pdf", scope="unit"))
    whole, alone = opened_all(sealed, "part.pdf"), opened_all(sealed, "part.pdf", scope="unit")
    assert verdicts(whole) == verdicts(alone) and [a.get("text") for a in whole] == [a.get("text") for a in alone]
    assert [a["scope"]["fallback_reason"] for a in whole if "scope" in a] == ["withheld_neighbor"] * (len(whole) - 2) + [None]
    assert verdicts(alone) == "." * (len(alone) - 2) + "R." and len(alone) >= 4  # the last passage of the page has it
    several = call(sealed, "atlas_open", ptr_id=pointers_of(sealed, "split.pdf")[0], max_pages=4)[0]
    assert "Before" in several["text"] and "following_pages" not in several and "After" not in repr(several)  # it stops, and skips none


def test_what_was_saved_or_kept_is_never_trusted_when_a_passage_is_opened(sealed, monkeypatch):
    before, units = sealed.bundle, frozenset(map(int, sealed.bundle.pin.active_ids))
    monkeypatch.setattr(sealed, "bundle", before._replace(
        previews={}, clean_units=units, withheld={sid: frozenset() for sid in before.withheld}))
    sealed.extracts.clear()
    assert verdicts(opened_all(sealed, "quoted.docx")) == ".RRR." and len(sealed.extracts) == 1
    judged, judge = [], _open_guard.guard_document
    monkeypatch.setattr(_open_guard, "guard_document", lambda raw, **more: judged.append(more["source_id"]) or judge(raw, **more))
    assert verdicts(opened_all(sealed, "quoted.docx")) == ".RRR." and judged == []
    opened_all(sealed, "three.md")
    judged.clear()
    monkeypatch.setattr(_open_guard, "GUARD_VERSION", "other rules")
    opened_all(sealed, "quoted.docx")
    opened_all(sealed, "three.md")
    assert judged == ["quoted.docx", "three.md"]  # once more each, by the other rules


def test_the_changes_told_of_an_opened_paragraph_do_not_depend_on_what_was_saved(folder, monkeypatch):
    who = 'w:author="Kim" w:date="2026-01-02T00:00:00Z"'
    paid = (f'<w:p><w:r><w:t>Payment is due in </w:t></w:r><w:del {who}><w:r><w:delText>thirty</w:delText></w:r></w:del>'
            f'<w:ins {who}><w:r><w:t>sixty</w:t></w:r></w:ins><w:r><w:t> days.</w:t></w:r></w:p>')
    put(folder, {"terms.docx": said(paid, TRACKED)})
    with running(folder) as daemon:
        b = until(lambda: daemon.state == "watching" and daemon.bundle and "terms.docx" in daemon.bundle.withheld and daemon.bundle, "it is indexed")
        assert b.withheld == {"terms.docx": {"docx:para=1"}}
        told = []
        for saved in (b.withheld, {}, *({"terms.docx": frozenset(at)} for at in ((), ("docx:para=0",), (_open_guard.EVERY_PART,))), None):
            for kept in (False, True):  # judged for this answer, or lately
                if not kept:
                    daemon.extracts.clear()
                monkeypatch.setattr(daemon, "bundle", b._replace(withheld=saved))
                shown, refused = opened_all(daemon, "terms.docx")
                assert refused["error"] == "secret_refused" and "track_changes" not in refused
                told.append([(c.get("deleted"), c.get("inserted")) for c in shown["track_changes"]])
        assert told == [[("thirty", None), (None, "sixty")]] * 12
        monkeypatch.setattr(daemon, "bundle", b)


def test_an_edited_file_is_stale_before_it_is_anything_else(folder, monkeypatch):
    put(folder, {"a.md": "token\n\n=\n\n" + SECRET, "b.docx": said("token", "= " + SECRET)})
    with running(folder) as daemon:
        until(lambda: daemon.state == "watching" and daemon.bundle, "it is indexed")
        places = [at for sid in ("a.md", "b.docx") for at in pointers_of(daemon, sid)]
        assert {call(daemon, "atlas_open", ptr_id=at)[0]["error"] for at in places} == {"secret_refused"}
        read = chunk._read_scanned_file
        monkeypatch.setattr(chunk, "_read_scanned_file", lambda *a, **k: read(*a, **k) + b" ")
        assert {call(daemon, "atlas_open", ptr_id=at)[0]["error"] for at in places} == {"stale_source"}
        monkeypatch.setattr(chunk, "_read_scanned_file", read)  # as the daemon has to read it when it stops


def test_previews_made_by_other_rules_are_judged_again(folder, monkeypatch):
    put(folder, {"a.md": "Cranes.\n\ntoken\n\n=\n\n" + SECRET})
    with monkeypatch.context() as older:
        older.setattr(_open_guard, "GUARD_VERSION", "open-guard-v1")
        older.setattr(_open_guard, "guard_previews", lambda document, units, **_: _open_guard.GuardedPreviews("Old", ("OLD",) * len(units), "1" * len(units)))
        with running(folder) as daemon:
            assert until(lambda: daemon.state == "watching" and daemon.bundle, "it is indexed").clean_units
    with running(folder) as daemon:
        b = until(lambda: daemon.state == "watching" and daemon.bundle.previews and daemon.bundle, "they are made again")
        assert daemon.sidecars["previews"] == "guard_mismatch" and certified(b) == {"a.md": [False]}
        assert set(b.previews.values()) == {"Cranes. [REDACTED]"}
    assert PreviewTable.SCHEMA == "atlas.previews.v4" and PreviewTable.FILENAME == "previews.v1.json"


def test_previews_of_the_former_guard_are_made_again_once_and_then_reused(folder, monkeypatch):
    prices = "Date,Open,High,Low,Close\n" + "1990-01-02,17.24,17.24,17.24,17.24\n" * 3
    put(folder, {"prices.csv": prices})
    assert _open_guard.GUARD_VERSION == "open-guard-v4"
    with monkeypatch.context() as older:
        older.setattr(_open_guard, "GUARD_VERSION", "open-guard-v3")
        older.setattr(_open_guard, "guard_previews", lambda document, units, **_: _open_guard.GuardedPreviews("", ("[REDACTED]",) * len(units), "0" * len(units)))
        with running(folder) as daemon:
            assert not until(lambda: daemon.state == "watching" and daemon.bundle, "it is indexed").clean_units
    with running(folder) as daemon:
        b = until(lambda: daemon.state == "watching" and daemon.bundle.previews and daemon.bundle, "they are made again")
        assert daemon.sidecars["previews"] == "guard_mismatch" and certified(b) == {"prices.csv": [True]}
        assert "17.24,17.24" in "".join(b.previews.values()) and "[REDACTED]" not in repr(b.previews)
    monkeypatch.setattr(Daemon, "_preview", lambda *a: pytest.fail("a file was read again"))
    with running(folder) as daemon:
        b = until(lambda: daemon.state == "watching" and daemon.bundle, "it is served again")
        assert daemon.sidecars["previews"] == "ok" and certified(b) == {"prices.csv": [True]}


STAMPED = "\n".join(f"Section {{n}}.{k} sets the limits for vessels in the northern harbour." for k in range(30)) + "\nlotter on DSKJLZT7X2PROD with CFR"


def test_every_stamped_page_opens_and_a_secret_on_one_narrows_only_that_one(folder, monkeypatch):
    noted = []
    monkeypatch.setattr(Daemon, "buffer_coaccess", lambda self, *args: noted.append(args))
    texts = [STAMPED.format(n=n) for n in range(64)]
    leaky = [*texts[:5], texts[5] + f"\npassword = {SECRET}", texts[6]]
    put(folder, {"cfr.pdf": pdf(*texts), "leaky.pdf": pdf(*leaky)})
    with running(folder) as daemon:
        b = until(lambda: daemon.state == "watching" and len(daemon.bundle.previews) == len(daemon.bundle.pin.active_ids) and daemon.bundle, "it is indexed")
        assert all(certified(b)["cfr.pdf"])
        at = {b.pin.pointers[int(ptr.rpartition("_")[2])].locator: ptr for ptr in pointers_of(daemon, "cfr.pdf")}
        assert len(at) == 64
        for ptr in at.values():
            opened = call(daemon, "atlas_open", ptr_id=ptr)[0]
            assert opened["verified"] and opened["scope"]["complete"] and "DSKJLZT7X2PROD" in opened["text"]
        noted.clear()
        places = [(b.pin.pointers[int(ptr.rpartition("_")[2])].locator, ptr) for ptr in pointers_of(daemon, "leaky.pdf")]
        *near, held = [ptr for locator, ptr in places if locator == "pdf:page=5"]
        assert near
        for limit in (16000, 40, 1):
            refused = call(daemon, "atlas_open", ptr_id=held, max_chars=limit)[0]
            assert refused["error"] == "secret_refused" and "text" not in refused and not noted
        for ptr in near:
            alone, given = call(daemon, "atlas_open", ptr_id=ptr, scope="unit")[0], call(daemon, "atlas_open", ptr_id=ptr, max_pages=3)[0]
            assert given["verified"] and given["text"] == alone["text"] and given["returned_span_sha256"] == alone["unit_span_sha256"]
            assert given["scope"] == {"mode": "auto", "kind": "unit", "line_start": 0, "line_end": 0, "complete": False, "fallback_reason": "withheld_neighbor"}
            assert "following_pages" not in given and "hunter2" not in json.dumps(given)
        assert len(noted) == 2 * len(near)


# --- 5, 6, 7. small folders, words only, and places to fill ---------------------------------------------

@pytest.mark.parametrize("name", ENCODERS)
def test_where_there_is_nothing_to_choose_the_order_is_the_old_one(flooded, name):
    small = world({**{f"d{n % 2}/{n}.md": TOPICS["crane"][2].format(n=n) for n in range(6)}, "e/odd.md": "Harbour crane remarks.", "f/x.md": long(1)}, name)
    for bundle, ks in ((small, (1, 2, 8, 9, 20)), (flooded(name), (1, 2))):
        for (query, _, _), k in itertools.product(TOPICS.values(), ks):
            found = ask(bundle, query, k)
            assert [(sid, [make_ptr_id(bundle.cursor, u) for u in us]) for sid, us in stock(bundle, query, k)] == spans(found)
            assert "similar_omitted" not in repr(found)


@pytest.mark.parametrize("name", ENCODERS)
def test_a_folder_that_fits_into_the_answer_keeps_every_match_in_front(name):
    parts = {f"part-{n:02}.md": f"# Part {n}\n\nThe zebra number {n}.\n" for n in range(14)}
    small = world({**parts, **{f"o{n}.md": f"Remarks on the {w}." for n, w in enumerate(("harbour", "crane", "barge", "tariff", "clerk"))}}, name)
    assert set(names(ask(small, "zebra number", 14))) == parts.keys() and "similar_omitted" not in repr(ask(small, "zebra number", 14))


def test_a_filtered_search_makes_room_among_few_candidates():
    bundle = world({**{f"n{n}.md": TOPICS["crane"][2].format(n=n) for n in range(10)}, **TOPICS["crane"][1], **{f"m{n}.py": f"x{n} = {n}\n" for n in range(4)}})
    query, decisive, _ = TOPICS["crane"]
    assert decisive.keys() <= set(names(ask(bundle, query, modality="text")))


def test_the_shared_backend_keeps_its_settings(flooded):
    bundle = flooded("hash")
    before = dict(vars(bundle.backend))
    ask(bundle, TOPICS["crane"][0])
    assert vars(bundle.backend) == before and bundle.backend.folder_diversity


@pytest.mark.parametrize("matrix", [None, np.zeros((0, 256), np.float32)], ids=["none", "no rows"])
def test_without_vectors_words_alone_decide(matrix):
    passages = [(f"c{n}", alike(n)) for n in range(9)] + [(f"u{n}", unlike(n)) for n in range(9)] + [(f"e{n}", []) for n in range(4)]
    pin, bm25, pointers = made = rows(*passages)
    pin.z_matrix = matrix
    assert order(made, 8)[0][:4] == [0, 1, 9, 10]
    near = _diversify._near_duplicates(pin, np.arange(22), [pin.token_ids_for(u) for u in range(22)])
    assert near[:9, :9].all() and (near[9:] == np.eye(22, dtype=bool)[9:]).all()  # passages without words are like none
    pin.z_matrix, pin.dense_loaded = np.ones((22, 4), np.float32), True
    assert _diversify._near_duplicates(pin, np.arange(22), [pin.token_ids_for(u) for u in range(22)]).all()
    pin.z_matrix = np.zeros((22, 4), np.float32)  # nor are rows of zeros
    assert (_diversify._near_duplicates(pin, np.arange(22), [pin.token_ids_for(u) for u in range(22)]) == near).all()


def test_a_search_by_words_only_is_diversified_too(monkeypatch):
    bundle = world(FLOODED, words_only=True)
    object.__setattr__(bundle.pin, "dense_loaded", False)
    monkeypatch.setattr(type(bundle.pin), "z_at_pos", lambda *a: pytest.fail("a vector was read"))
    query, decisive, _ = TOPICS["crane"]
    found = ask(bundle, query, 20)
    assert decisive.keys() <= set(names(found)) and any("similar_omitted" in h for h in found["hits"])


def test_places_are_filled_in_rank_order_and_each_file_is_counted_once():
    made = rows(*((f"c{n}", alike(n)) for n in range(12)), ("u", unlike(1)))
    out, made_way = order(made, 5)
    assert out == [0, 1, 12, 2, 3, 4, 5, 6, 7, 8] == order(made, 5)[0] and [s for s, _ in made_way] == [f"c{n}" for n in range(2, 12)]
    files = _spread([made[2][u] for u in out], 5)
    assert list(files) == ["c0", "c1", "u", "c2", "c3"] and similar_omitted(made_way, files, files.keys()) == {"c0": 8}
    # `z` has a passage like one of `a` and one like one of `b`; it is one file, and `a` ranks higher.
    twice = [("z", 1), ("z", 2), ("y", 2), ("a", 2)]
    held = {"a": [SimpleNamespace(unit_id=1)], "b": [SimpleNamespace(unit_id=2)]}
    assert similar_omitted(twice, held, held.keys()) == {"a": 1, "b": 1}


def test_further_passages_of_few_files_do_not_take_the_places_of_other_files():
    copies = [(f"c{n}", alike(n)) for n in range(8)]
    made = rows(*copies, ("u", unlike(0)), ("v", unlike(1)), *(("uv"[n % 2], unlike(n)) for n in range(2, 40)))
    assert len(_files(made, 8)[0]) == 8


# --- 8. what stays as it was ----------------------------------------------------------------------------

def test_copies_in_two_formats_bridges_and_filters(flooded, folder):
    bundle, query = flooded("hash"), TOPICS["gateway"][0]
    bridged = ask(bundle, query, include_bridges=True)
    plain = bundle.bridge_backend.orient(query, k=8, hop2_quota=0, max_per_source=1)[0]
    assert names(bridged) == [p.source_id for p in plain.pointers] and "similar_omitted" not in repr(bridged)
    files = {**{f"p/{n}.pdf": pdf(f"Tariff {n} for cranes.", f"Rules {n} for barges.") for n in range(3)}, "p/0.txt": "Tariff 0 for cranes.",
             **{f"n{n}.md": TOPICS["crane"][2].format(n=n) for n in range(30)}, **{f"m{n}.py": f"def crane_{n}(): return {n}\n" for n in range(5)}}
    put(folder, files)
    with running(folder) as daemon:
        b = until(lambda: daemon.state == "watching" and len(daemon.bundle.clean_units) == len(daemon.bundle.pin.active_ids) and daemon.bundle, "all is read")
        assert {"p/0.pdf", "p/0.txt"} <= set(names(ask(b, "Tariff 0 for cranes")))
        pages = next(h for h in ask(b, "Tariff cranes rules barges", modality="pdf")["hits"] if len(h["spans"]) == 2)
        assert len({s["locator"] for s in pages["spans"]}) == 2
        for kind, ending, most in (("pdf", ".pdf", 3), ("code", ".py", 5), ("text", (".md", ".txt"), 8)):
            found = names(ask(b, "harbour crane tariff", modality=kind))
            assert len(found) == most and all(s.endswith(ending) for s in found)


# --- 9. the limit of a reply ------------------------------------------------------------------------------

def reply(filler=0, n=8):
    return {"gen_cursor": "g", "pad": "x" * filler, "hint": "Read.", "hits": [
        {"source_id": f"{i}.md", "scope": "S", "similar_omitted": i + 1, "relations": [{"kind": "references", "channel": "candidate"}],
         "spans": [{"ptr_id": f"p{i}", "preview": "word " * 9}]} for i in range(n)]}


def test_counts_go_first(monkeypatch):
    room = -mcp_living._excess(reply(), MAP_BUDGET, LONGEST_ID)
    counts = lambda payload: [h.get("similar_omitted") for h in payload["hits"]]
    without = lambda payload: [{k: v for k, v in h.items() if k != "similar_omitted"} for h in payload["hits"]]
    for shorten in (lambda p: next((None for _ in mcp_living._shed(p) if mcp_living._excess(p, MAP_BUDGET, LONGEST_ID) <= 0), None),
                    lambda p: mcp_living._make_room(p, LONGEST_ID)):
        for over in (1, 60, 150):
            payload = reply(room + over)
            shorten(payload)
            assert mcp_living._excess(payload, MAP_BUDGET, LONGEST_ID) <= 0 and without(payload) == without(reply())
            assert None in counts(payload) and counts(payload)[0] == 1  # the last ones go first
    item = {"ptr_id": f"mptr:{1:032x}", "source_id": "one.png", "modality": "image", "text": "one"}
    monkeypatch.setattr(mcp_living, "_media", lambda *a, **k: {"media_rev": 1, "files": {"image": 1}, "found": [dict(item)]})
    needed = mcp_living._excess({**reply(room), "media": mcp_living._media()}, MAP_BUDGET, LONGEST_ID)
    for over, kept in ((needed, True), (needed - 100, False)):
        payload = reply(room - over)
        mcp_living._add_media(payload, None, None, {"modality": "all"}, LONGEST_ID, True)
        assert payload["media"]["found"] == [item] and "media_omitted" not in payload and without(payload) == without(reply())
        assert mcp_living._excess(payload, MAP_BUDGET, LONGEST_ID) <= 0 and (None not in counts(payload)) == kept != ("truncated" in payload)


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """A folder served by a real process loop, with long paths and many copies."""
    with pytest.MonkeyPatch.context() as patch:
        for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
            patch.setenv(name, str(tmp_path_factory.mktemp("no-model") / "none"))
        patch.setattr(Daemon, "_start_media", lambda self: False)
        root = tmp_path_factory.mktemp("served")
        put(root, FLOODED)
        with running(root) as daemon:
            until(lambda: daemon.state == "watching" and len(daemon.bundle.clean_units) == len(daemon.bundle.pin.active_ids), "all is certified")
            yield daemon


@pytest.mark.parametrize("rid", [1, LONGEST_ID, "\u00e9" * 16], ids=["short", "longest", "escaped"])
def test_an_answer_with_counts_stays_within_the_limit(served, rid):
    for (query, decisive, _), k in itertools.product(TOPICS.values(), (1, 2, 8, 20)):
        line = json.dumps({"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": "atlas_map", "arguments": {"query": query, "k": k}}})
        text = _reply_text(LivingSession(served, "one"), line.encode())
        answer = json.loads(json.loads(text)["result"]["content"][0]["text"])
        assert len(text.encode()) + 1 <= MAP_BUDGET and answer["hits"]
        told = [h["similar_omitted"] for h in answer["hits"] if "similar_omitted" in h]
        assert all(type(n) is int and n > 0 for n in told) and (k > 2 or not told)
        assert not told or all("preview" in s for h in answer["hits"] for s in h["spans"])  # counts go before any preview does
        if k == 8:
            assert told and len(decisive.keys() & set(names(answer))) >= 2


# --- 10. time -----------------------------------------------------------------------------------------------

def test_comparing_the_most_candidates_is_quick(flooded):
    bundle, rounds = flooded("hash"), []
    pin, bm25 = bundle.pin, bundle.backend.atlas._bm25_for(bundle.pin)
    asked = [(q, bundle.backend.orient(q, k=MAX_COMPARED, hop2_quota=0, max_per_source=2)[0].pointers) for q, _, _ in TOPICS.values()]
    assert all(len(pointers) == MAX_COMPARED for _, pointers in asked)
    for _ in range(5):
        times = []
        for (query, pointers), k in itertools.product(asked, (8, 20) * 10):
            began = time.perf_counter()
            diversify_candidates(query, pin, bm25, pointers, pin._pos_safe_mask, bundle.clean_units, k)
            times.append(time.perf_counter() - began)
        rounds.append(np.percentile(times, 95) * 1e3)
    assert min(rounds) < 10, f"p95 of each round in ms: {rounds}"  # the best round: other work on the computer is not what is measured


def _by_sparse_product(tokens):
    """What was compared before: the counts of every word, as a sparse table."""
    from scipy.sparse import csr_matrix

    sizes = np.array([t.size for t in tokens], dtype=np.float32)
    _, column, files = np.unique(np.concatenate(tokens), return_inverse=True, return_counts=True)
    shared = files[column] >= 2
    row = np.repeat(np.arange(len(tokens)), sizes.astype(np.int64))[shared]
    words = csr_matrix((np.ones(row.size, dtype=np.float32), (row, column[shared])), shape=(len(tokens), files.size))
    both = (words @ words.T).toarray()
    near = both / np.maximum(sizes[:, None] + sizes[None, :] - both, 1.0) >= _diversify.MIN_JACCARD
    np.fill_diagonal(near, True)
    return both, near


def _token_cases():
    ids, rng = lambda *parts: np.concatenate([np.asarray(p, dtype=np.int32) for p in parts]), np.random.default_rng(5)
    yield "empty and disjoint", [ids([]), ids([1, 2]), ids([]), ids([3, 4])]
    yield "at the threshold", [ids(range(8)), ids(range(6)), ids(range(7), [99]), ids(range(5), [98])]  # 6 of 8 is 0.75
    yield "words more than once", [ids([1] * 5, [2, 3]), ids([1] * 5, [2, 3]), ids([1, 2, 3]), ids([7, 7, 7])]
    for width in (1023, 1024, 1025, 2049):  # words that two passages share
        yield f"{width} words", [ids(range(width)), ids(range(width)), ids(range(width // 2, width)), ids([width - 1])]
    yield "the most passages", [rng.integers(0, 3000, rng.integers(0, 300)).astype(np.int32) for _ in range(MAX_COMPARED)]
    often = [ids(rng.integers(0, 40, n), [0] * times, rng.integers(41, 2000, n)) for n, times in ((3001, 4999), (2999, 5003), (1501, 4801), (7, 3))]
    yield "sums that float32 has to round", often


@pytest.mark.parametrize("tokens", [pytest.param(t, id=name) for name, t in _token_cases()])
def test_words_in_common_are_counted_as_by_a_sparse_product(tokens, monkeypatch):
    seen, counted = [], _diversify._in_common
    monkeypatch.setattr(_diversify, "_in_common", lambda *a, **k: seen.append((counted(*a, **k), k["exact"])) or seen[-1][0])
    both, near = _by_sparse_product(tokens)
    made = _diversify._near_duplicates(SimpleNamespace(dense_loaded=False), np.arange(len(tokens)), tokens)
    assert np.array_equal(made, near) and np.array_equal(seen[0][0], both) and seen[0][0].dtype == np.float32
    assert seen[0][1] == (max(t.size for t in tokens) <= 4096) and (seen[0][1] or both.max() > 2**24)
    paths = [(f"{n}.md", [f"w{w}" for w in t]) for n, t in enumerate(tokens)]
    if len(tokens) > 8:  # the whole choice too: which passages are given, and which files made way
        now = order(rows(*paths), 8)
        monkeypatch.setattr(_diversify, "_near_duplicates", lambda pin, pos, tokens: _by_sparse_product(tokens)[1])
        assert order(rows(*paths), 8) == now


@pytest.mark.parametrize("exact", [True, False])
def test_counting_words_in_common_needs_little_memory(exact):
    code = ("import tracemalloc, numpy as np; from atlas import _diversify as d\n"  # a process of its own: threads of other tests count too
            "row, column = np.repeat(np.arange(128), 2048), np.tile(np.arange(2048), 128)  # four tables of counts\n"
            f"tracemalloc.start(); both = d._in_common(row, column, 128, exact={exact}); peak = tracemalloc.get_traced_memory()[1]\n"
            "assert (both == 2048).all() and peak < 2**20, peak")
    made = subprocess.run([sys.executable, "-B", "-c", code], cwd=REPO, timeout=60, capture_output=True, text=True)
    assert made.returncode == 0, made.stderr


def test_comparing_passages_loads_no_sparse_matrices():
    code = ("import sys, numpy as np; from types import SimpleNamespace as N; from atlas import _diversify as d; w = np.arange(9, dtype=np.int32)\n"
            "assert d._near_duplicates(N(dense_loaded=False), np.arange(2), [w, w]).all(); sys.exit('scipy' in sys.modules)")
    assert subprocess.run([sys.executable, "-B", "-c", code], cwd=REPO, timeout=60).returncode == 0
