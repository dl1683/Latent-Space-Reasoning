"""Workbooks served: found by sheet and rows, opened as whole blocks with a way on, followed through every change, and nothing of
a secret in them anywhere."""
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import types
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pytest

import atlas
from atlas import __main__ as cli
from atlas import _open_guard, _xlsx, embed, extract, mcp_living, nli_worker, snapshot, working_state
from atlas.daemon import Daemon, _Extracts, _similar_pairs
from atlas.mcp_living import LONGEST_ID, MAP_BUDGET, MAX_OUTLINED
from atlas.tests.test_docx_packing import call, certified, serve, serving
from atlas.tests.test_v2d import pdf, put, running, until
from atlas.tests.test_xlsx import BEGIN, BODY, CARD, END, KEY, PLACES, ROOT, SPLITS, book, cell, divided, ohlcv, parts_of, product_tables, zipped
from atlas.traces import make_ptr_id

PASSWORD, SHEET_SECRET = "tr0ub4dor-And-3-more", "Zebra-Crossing-77x"
HIDDEN = (PASSWORD, SHEET_SECRET, CARD, "4111 1111", KEY, KEY[:16], KEY[16:], BODY, "HIDDEN_NAME")
sha = lambda data: hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()
row = lambda n: [f"2024-03-{n % 28 + 1:02d}", f"Harbour crane {n} was moved to pier {n % 7}", n * 10]
FILES = {
    "ledger.xlsx": book({"Overview": [["Day", "Event", "Fee"], *map(row, range(119))], "Empty": [], "Rates": [["Pier", "Rate"], ["North", 17.24]],
                         "Archive": [["Old quay", "walrus"]]}, states={"Archive": "hidden"}),
    "fifty.xlsx": book({"Tides": [["Day", "Height"], *([n, n / 4] for n in range(1, 50))]}),
    "many.xlsx": book({f"Sheet {n}": [[f"lighthouse {n}"]] if n != 6 else [] for n in range(12)}),
    "sparse.xlsx": book({f"Tab {n}": [[f"puffin {n}"]] if n in (2, 9, 11) else [] for n in range(12)}),
    "vault.xlsx": book({
        "Log": [*([f"buoy {n} is green and floats beside the northern harbour wall"] for n in range(120)), ["card", CARD]],
        "Codes": [*([f"gull {n}"] for n in range(50)), *([f"password: {PASSWORD}{n}"] for n in range(50)), *([f"tern {n}"] for n in range(50))],
        f"password={SHEET_SECRET}": [["pelican"]],
        "Split": [[KEY[:16], KEY[16:]], ["4111 1111", "1111 1111"], [BEGIN], [BODY], [END]],
        "Sums": f'<row r="1">{cell("A1", "Password:")}{cell("B1", PASSWORD, "str", "HIDDEN_NAME")}{cell("C1", "Total")}</row>'}),
    "policy.xlsx": book({"Terms": [["This policy supersedes old.md."], [f"password: {PASSWORD}"]]}),
    "old.md": "# Old policy\n\nMooring is free.\n", "notes.md": "# Harbour\n\nCranes are inspected in May.\n",
    "broken.xlsx": b"PK\x03\x04 no workbook", "~$ledger.xlsx": b"someone has it open",
}


@pytest.fixture(autouse=True)
def words_only(monkeypatch, tmp_path):
    monkeypatch.setattr(Daemon, "_start_media", lambda self: False)
    for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
        monkeypatch.setenv(name, str(tmp_path / "none"))


@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
            patch.setenv(name, str(tmp_path_factory.mktemp("no-model") / "none"))
        patch.setattr(Daemon, "_start_media", lambda self: False)
        root = tmp_path_factory.mktemp("port")
        put(root, FILES)
        with serving(root) as daemon:
            yield daemon


@pytest.fixture
def daemon(shared):
    shared.extracts.clear()
    shared.opens.clear()
    yield shared
    shared.__dict__.pop("current_bundle", None)


def blocks(daemon, sid):
    """Locator -> its passages, in order."""
    found = {}
    for u in map(int, daemon.bundle.pin._generation.source_to_units.get(sid, ())):
        found.setdefault(daemon.bundle.pin.pointers[u].locator, []).append(u)
    return found


def ptr(daemon, sid, locator, unit=0):
    return make_ptr_id(daemon.bundle.cursor, blocks(daemon, sid)[locator][unit])


def opened(daemon, ptr_id, **more):
    return call(daemon, "atlas_open", ptr_id=ptr_id, **more)[0]


def text_of(raw, locator):
    return next(p.utf8_bytes.decode() for p in extract.extract_xlsx(raw).segments if p.locator == locator)


def hit(daemon, query, sid, **more):
    answer = call(daemon, "atlas_map", query=query, k=20, **more)[0]
    return next(h for h in answer["hits"] if h["source_id"] == sid), answer


def index_of(root):
    """Everything on disk beside the files themselves, also what is packed."""
    held = []
    for path in (root / ".atlas").rglob("*"):
        if path.is_file() and path.name != "daemon.lock":
            held.append(raw := path.read_bytes())
            if zipfile.is_zipfile(path):
                with zipfile.ZipFile(path) as z:
                    held += [z.read(name) for name in z.namelist()]
    return held


# --- finding ----------------------------------------------------------------------------------------

def test_what_every_session_pays_for_is_unchanged():
    tools = json.dumps(mcp_living.TOOLS, separators=(",", ":"), ensure_ascii=False)
    assert len(tools) + len(mcp_living.INSTRUCTIONS) == 2982 and [t["name"] for t in mcp_living.TOOLS] == [
        "atlas_map", "atlas_open", "atlas_changes", "atlas_trace"]
    assert sha(tools + mcp_living.INSTRUCTIONS) == "e717ef7bebb9c0f0ad50b6ba980f081dd697b21b719d54f1414cc93092512123"


def test_a_search_names_the_sheet_and_the_rows(daemon):
    found, answer = hit(daemon, "crane moved pier 77", "ledger.xlsx")
    best = found["spans"][0]
    first, last = best["row_range"]
    assert (best["sheet_index"], best["sheet_name"]) == (0, "Overview") and first <= 79 <= last
    assert best["locator"] == f"ledger.xlsx#xlsx:sheet=0;rows={first}-{last}" and found["modality"] == "text"
    assert found["sheet_outline"][1] == {"sheet_index": 1, "row_range": None}  # empty: the index has its number, not its name
    outline = [s for s in found["sheet_outline"] if s["row_range"]]
    assert [(s["sheet_index"], s["sheet_name"], s["row_range"]) for s in outline] == [
        (0, "Overview", [1, 120]), (2, "Rates", [1, 2]), (3, "Archive", [1, 1])]
    assert (found["sheet_count"], found["populated_sheets"]) == (4, 3) and "sheets_omitted" not in found and "sheet_nav" in answer["hint"]
    for sheet in outline:
        assert opened(daemon, sheet["ptr_id"])["row_range"][0] == 1
    assert "sheet_nav" not in call(daemon, "atlas_map", query="mooring", modality="config")[0]["hint"]


def test_only_eight_sheets_are_listed(daemon):
    found, _ = hit(daemon, "lighthouse", "many.xlsx")
    assert MAX_OUTLINED == 8 == len(found["sheet_outline"]) and (found["sheet_count"], found["populated_sheets"], found["sheets_omitted"]) == (12, 11, 4)
    assert all(s["row_range"] for s in found["sheet_outline"])  # a sheet without rows takes no place from one that has some


@pytest.mark.parametrize("sid, tabs, populated", [("many.xlsx", 12, 11), ("sparse.xlsx", 12, 3), ("ledger.xlsx", 4, 3), ("fifty.xlsx", 1, 1)])
def test_a_search_and_an_opening_count_the_same_sheets(daemon, sid, tabs, populated):
    found, _ = hit(daemon, {"many.xlsx": "lighthouse", "sparse.xlsx": "puffin", "ledger.xlsx": "crane", "fifty.xlsx": "tides height"}[sid], sid)
    answer = opened(daemon, found["spans"][0]["ptr_id"])
    count = lambda said: (said["sheet_count"], len(said["sheet_outline"]), said.get("sheets_omitted", 0))
    assert count(found) == count(answer) == (tabs, min(tabs, MAX_OUTLINED), max(0, tabs - MAX_OUTLINED)) and found["populated_sheets"] == populated
    assert sum(s["row_range"] is not None for s in found["sheet_outline"]) == min(populated, MAX_OUTLINED)


def test_a_search_reads_no_workbook(daemon, monkeypatch):
    def never(*_a, **_k):
        raise AssertionError("a file was read")
    for module, name in ((extract, "extract_xlsx"), (_xlsx, "read_workbook"), (_open_guard, "workbook_findings")):
        monkeypatch.setattr(module, name, never)
    assert hit(daemon, "crane", "ledger.xlsx")[0]["sheet_outline"]


def test_outlines_make_way_for_everything_else(tmp_path, monkeypatch):
    put(tmp_path, {f"port {n}.xlsx": book({f"Pier {n} of the harbour in the north, page {m}": [[f"anchor {n} {m} " + "chain " * 20]] for m in range(12)})
                   for n in range(18)})
    with serving(tmp_path) as daemon:
        answer, size = call(daemon, "atlas_map", rid=LONGEST_ID, query="anchor chain", k=20)
        monkeypatch.setattr(mcp_living, "_add_sheets", lambda *_: None)
        bare, _ = call(daemon, "atlas_map", rid=LONGEST_ID, query="anchor chain", k=20)
    evidence = lambda told: [(h["source_id"], [(s["ptr_id"], s["locator"], s.get("preview")) for s in h["spans"]]) for h in told["hits"]]
    assert size <= MAP_BUDGET and evidence(answer) == evidence(bare) and len(answer["hits"]) > 5
    with serving(tmp_path) as daemon:
        for k in (2, 6, 9, 12, 20):
            answer, size = call(daemon, "atlas_map", rid=LONGEST_ID, query="anchor chain", k=k)
            assert size <= MAP_BUDGET
            for h in answer["hits"]:
                if "populated_sheets" in h:
                    assert len(h.get("sheet_outline", ())) + h["sheets_omitted"] == h["populated_sheets"] == 12
                else:
                    assert "sheet_outline" not in h and not any("row_range" in s for s in h["spans"])


# --- opening ----------------------------------------------------------------------------------------

def test_fifty_rows_are_read_in_one_call(daemon):
    answer = opened(daemon, ptr(daemon, "fifty.xlsx", "xlsx:sheet=0;rows=1-50"))
    raw = FILES["fifty.xlsx"]
    assert answer["text"] == text_of(raw, "xlsx:sheet=0;rows=1-50") and len(answer["text"].split("\n")) == 51
    assert answer["scope"]["kind"] == "rows" and answer["scope"]["complete"] and not answer["truncated"] and answer["continuation"] is None
    assert (answer["sheet_index"], answer["sheet_name"], answer["row_range"], answer["visibility"]) == (0, "Tides", [1, 50], "visible")
    span = answer["returned_span"]
    assert answer["verified"] and answer["returned_span_sha256"] == sha(answer["text"]) and answer["file_sha256"] == sha(raw)
    assert extract.verify_derived_span(raw, file_sha256=sha(raw), derived_span_sha256=answer["returned_span_sha256"], **span).decode() == answer["text"]
    assert set(answer["sheet_nav"].values()) == {None, answer["ptr_id"]} and answer["sheet_count"] == 1


def test_a_sheet_is_walked_from_end_to_end(daemon):
    at, read, back = opened(daemon, ptr(daemon, "ledger.xlsx", "xlsx:sheet=0;rows=1-38" if "xlsx:sheet=0;rows=1-38" in blocks(daemon, "ledger.xlsx")
                                         else next(iter(blocks(daemon, "ledger.xlsx"))))), [], []
    first = at["ptr_id"]
    while True:
        read += [json.loads(line)[0] for line in at["text"].split("\n")[1:]]
        assert at["scope"]["complete"] and at["sheet_nav"]["first_block_ptr_id"] == first
        back.append(at["ptr_id"])
        if (on := at["sheet_nav"]["next_block_ptr_id"]) is None:
            break
        after = opened(daemon, on)
        assert after["sheet_nav"]["previous_block_ptr_id"] == at["ptr_id"]
        at = after
    assert read == list(range(1, 121)) and len(back) == len([b for b in blocks(daemon, "ledger.xlsx") if "sheet=0;" in b]) > 1
    names = [at["sheet_name"]]
    while on := at["sheet_nav"]["next_sheet_ptr_id"]:
        at = opened(daemon, on)
        names.append(at["sheet_name"])
    assert names == ["Overview", "Rates", "Archive"] and at["visibility"] == "hidden"
    assert opened(daemon, at["sheet_nav"]["previous_sheet_ptr_id"])["sheet_name"] == "Rates"


def test_the_outline_of_an_opened_workbook_has_the_empty_sheets(daemon):
    answer = opened(daemon, ptr(daemon, "ledger.xlsx", "xlsx:sheet=2;rows=1-2"))
    assert [(s["sheet_index"], s["sheet_name"], s["row_range"], s.get("visibility"), "ptr_id" in s) for s in answer["sheet_outline"]] == [
        (0, "Overview", [1, 120], None, True), (1, "Empty", None, None, False), (2, "Rates", [1, 2], None, True), (3, "Archive", [1, 1], "hidden", True)]
    many = opened(daemon, ptr(daemon, "many.xlsx", "xlsx:sheet=11;rows=1-1"))
    assert [s["sheet_index"] for s in many["sheet_outline"]] == list(range(4, 12)) and (many["sheet_count"], many["sheets_omitted"]) == (12, 4)
    assert opened(daemon, ptr(daemon, "many.xlsx", "xlsx:sheet=5;rows=1-1"))["sheet_nav"]["next_sheet_ptr_id"] == ptr(daemon, "many.xlsx", "xlsx:sheet=7;rows=1-1")


def test_a_shortened_block_never_counts_as_whole(daemon):
    at = next(iter(blocks(daemon, "ledger.xlsx")))
    for more in ({"max_chars": 300}, {"scope": "unit"}):
        answer = opened(daemon, ptr(daemon, "ledger.xlsx", at, 1), **more)
        assert answer["verified"] and answer["text"] in text_of(FILES["ledger.xlsx"], at)
        assert answer["scope"]["complete"] is (more == {"scope": "unit"})
        assert answer["returned_span_sha256"] == sha(answer["text"]) and answer["sheet_name"] == "Overview"
    assert opened(daemon, ptr(daemon, "ledger.xlsx", at), max_chars=300)["continuation"]["next_ptr_id"]


def test_what_only_other_files_have_is_refused(daemon):
    at = ptr(daemon, "fifty.xlsx", "xlsx:sheet=0;rows=1-50")
    assert opened(daemon, at, max_pages=2)["error"] == "invalid_arguments"
    assert "error" in opened(daemon, at, render=True) and "error" in opened(daemon, at, verify_semantic=True)


# --- secrets ----------------------------------------------------------------------------------------

def test_no_secret_is_anywhere(daemon):
    answers = [json.dumps(call(daemon, "atlas_map", query=q, k=20, **more), ensure_ascii=False) for q in (
        "", "password", "card number", "buoy", "gull tern pelican", KEY[:16], PASSWORD, SHEET_SECRET, "supersedes old policy")
        for more in ({}, {"include_bridges": True})]
    answers += [json.dumps(call(daemon, "atlas_map", view=view, query=q), ensure_ascii=False) for view in ("conflicts", "notes") for q in ("", "policy")]
    answers.append(json.dumps(call(daemon, "atlas_changes", since=""), ensure_ascii=False))
    refusals = 0
    for sid in ("vault.xlsx", "policy.xlsx"):
        for uids in blocks(daemon, sid).values():
            for u in uids:
                for more in ({}, {"scope": "unit"}, {"max_chars": 1}):
                    answer = opened(daemon, make_ptr_id(daemon.bundle.cursor, u), **more)
                    answers.append(json.dumps(answer, ensure_ascii=False))
                    clean = u in daemon.bundle.clean_units
                    assert ("error" not in answer) == clean, answer
                    refusals += answer.get("error") == "secret_refused"
    assert refusals > 9
    for part in HIDDEN:
        assert not [a for a in answers if part in a], part
        assert not [raw for raw in index_of(daemon.root) if part.encode() in raw], part
    b = daemon.bundle
    held = json.dumps([list(b.previews.values()), dict(b.scopes), {k: repr(v) for k, v in b.tensions.facts.items()}, b.tensions.query_edges()], default=str)
    assert not [part for part in HIDDEN if part in held]


def test_a_divided_secret_is_nowhere(tmp_path):
    """Each kind of credential divided between cells of a row, of a column, and of two blocks, each in a workbook of its own."""
    files = {f"{name} {place}.xlsx".replace(",", ""): (pieces, book({"S": divided(pieces, place)})) for name, pieces in SPLITS.items() for place in PLACES}
    parts = {sid: [str(p).strip() for p in pieces if p != "Card" and len(str(p).strip()) > 5] for sid, (pieces, _) in files.items()}
    put(tmp_path, {sid: raw for sid, (_, raw) in files.items()})
    with serving(tmp_path) as daemon:
        b = daemon.bundle
        assert len(b.pin._generation.source_to_units) == len(files) == 3 * len(SPLITS)
        everywhere = {part for of in parts.values() for part in of if part != "Bearer"}
        answers = [json.dumps(call(daemon, "atlas_map", **asked), ensure_ascii=False) for asked in (
            *({"query": q, "k": 20, "include_bridges": more} for q in ("", "card", "password api key", "safe mooring in the north") for more in (False, True)),
            {"view": "conflicts"}, {"view": "notes"})]
        held = json.dumps([list(b.previews.values()), dict(b.scopes), {k: repr(v) for k, v in b.tensions.facts.items()}], default=str)
        on_disk = index_of(daemon.root)
        for part in everywhere:
            assert part not in held and not [a for a in answers if part in a] and not [raw for raw in on_disk if part.encode() in raw], part
        for sid in files:
            refused = 0
            for uids in blocks(daemon, sid).values():
                for u in uids:
                    at = make_ptr_id(b.cursor, u)
                    for more in ({}, {"scope": "auto"}, {"scope": "unit"}, {"max_chars": 1}):
                        answer = opened(daemon, at, **more)
                        assert not [part for part in parts[sid] if part in json.dumps(answer)], (sid, more)
                        assert answer.get("error") == (None if u in b.clean_units else "secret_refused"), (sid, more, answer)
                    if u not in b.clean_units:
                        refused += 1
                        assert call(daemon, "atlas_trace", kind="confirmed", pointers=[at], summary="")[0]["error"] == "secret_refused", sid
            assert refused, sid


def test_every_passage_of_a_list_of_products_is_readable(tmp_path):
    tables = product_tables()
    put(tmp_path, {f"{name}.xlsx": book({"S": table}) for name, table in tables.items()})
    with serving(tmp_path) as daemon:
        for name, table in tables.items():
            units = [u for uids in blocks(daemon, f"{name}.xlsx").values() for u in uids]
            assert units and set(units) <= set(daemon.bundle.clean_units), name
            told = ""
            for u in units:
                for more in ({}, {"scope": "unit"}):
                    answer = opened(daemon, make_ptr_id(daemon.bundle.cursor, u), **more)
                    assert "error" not in answer, (name, answer)
                    told += json.dumps(answer, ensure_ascii=False)
            assert not [v for line in table for v in line if isinstance(v, str) and v not in told], name


def test_the_words_of_a_secret_find_nothing(daemon):
    for query in (PASSWORD, SHEET_SECRET, KEY):
        cues = " ".join(s.get("cue", "") for h in call(daemon, "atlas_map", query=query)[0]["hits"] for s in h["spans"])
        assert not [word for word in ("tr0ub4dor", "zebra", "77x", "ab3def6h") if word in cues.lower()]


def test_a_protected_sheet_name_leaves_the_number(daemon):
    found, _ = hit(daemon, "buoy green", "vault.xlsx")
    assert [("sheet_name" in s, s["sheet_index"]) for s in found["sheet_outline"]] == [(True, 0), (True, 1), (False, 2), (True, 3), (True, 4)]
    answer = opened(daemon, ptr(daemon, "vault.xlsx", next(iter(blocks(daemon, "vault.xlsx")))))
    assert [("sheet_name" in s) for s in answer["sheet_outline"]] == [True, True, False, True, True]


def test_a_clean_passage_beside_a_secret_is_given_alone(daemon):
    *_, (at, uids) = ((k, v) for k, v in blocks(daemon, "vault.xlsx").items() if "sheet=0;" in k)
    assert len(uids) > 1 and at.endswith("-121")
    answer = opened(daemon, ptr(daemon, "vault.xlsx", at))
    assert (answer["scope"]["kind"], answer["scope"]["complete"], answer["scope"]["fallback_reason"]) == ("unit", False, "withheld_neighbor")
    assert "buoy" in answer["text"] and opened(daemon, ptr(daemon, "vault.xlsx", at, -1), max_chars=1)["error"] == "secret_refused"


def test_navigation_passes_over_a_block_that_is_all_withheld(daemon):
    codes = [k for k in blocks(daemon, "vault.xlsx") if "sheet=1;" in k]
    clean = [k for k in codes if any(u in daemon.bundle.clean_units for u in blocks(daemon, "vault.xlsx")[k])]
    before = next(k for k in clean if opened(daemon, ptr(daemon, "vault.xlsx", k))["sheet_nav"].get("withheld_blocks_passed", {}).get("next"))
    nav = opened(daemon, ptr(daemon, "vault.xlsx", before))["sheet_nav"]
    after = opened(daemon, nav["next_block_ptr_id"])
    assert "tern" in after["text"] and after["sheet_nav"]["withheld_blocks_passed"]["previous"] == nav["withheld_blocks_passed"]["next"]
    assert nav["next_sheet_ptr_id"] is None  # all that follows is withheld, or stands beside a secret


def test_an_opening_judges_the_file_and_not_what_was_saved(daemon):
    at = [k for k in blocks(daemon, "vault.xlsx") if "sheet=0;" in k][-1]
    b = daemon.bundle
    serve(daemon, b._replace(clean_units=frozenset(map(int, b.pin.active_ids))))
    assert opened(daemon, make_ptr_id(b.cursor, blocks(daemon, "vault.xlsx")[at][-1]))["error"] == "secret_refused"


def test_a_guard_that_fails_gives_nothing(daemon, monkeypatch):
    def fail(*_a, **_k):
        raise RuntimeError("no")
    at = ptr(daemon, "fifty.xlsx", "xlsx:sheet=0;rows=1-50")
    with monkeypatch.context() as patch:
        patch.setattr(_open_guard, "workbook_findings", fail)
        refused = opened(daemon, at)
        assert refused["error"] == "secret_refused" and "Tides" not in json.dumps(refused)
    assert opened(daemon, at)["verified"]


def test_a_workbook_that_cannot_be_judged_is_not_indexed(tmp_path, monkeypatch):
    def fail(*_a, **_k):
        raise RuntimeError("no")
    monkeypatch.setattr(_open_guard, "workbook_findings", fail)
    put(tmp_path, {"a.xlsx": book({"S": [["ostrich"]]}), "b.md": "# Bird\n\nAn emu.\n"})
    with running(tmp_path, "--encoder", "hash") as daemon:
        until(lambda: daemon.bundle and daemon.state == "watching", "it is indexed")
        assert daemon.bundle.pin.source_obs["a.xlsx"]["container_status"] == "excluded:guard_failed_xlsx" and not blocks(daemon, "a.xlsx")
        assert "ostrich" not in json.dumps(call(daemon, "atlas_map", query="ostrich")[0]["hits"])


@pytest.mark.parametrize("touched", [False, True])
def test_a_workbook_is_indexed_once_the_guard_works_again(tmp_path, monkeypatch, touched):
    """Not a byte of it changes, and either nothing at all does or only its time."""
    def fail(*_a, **_k):
        failures.append(1)
        raise RuntimeError("no")
    failures, status = [], lambda daemon: daemon.bundle.pin.source_obs["a.xlsx"]["container_status"]
    put(tmp_path, {"a.xlsx": book({"S": [["ostrich"]]}), "b.md": "# Bird\n\nAn emu.\n"})
    path = tmp_path / "a.xlsx"
    with monkeypatch.context() as patch, running(tmp_path, "--encoder", "hash", "--reconcile-every", "1000000") as daemon:
        patch.setattr(_open_guard, "workbook_findings", fail)
        until(lambda: daemon.bundle and daemon.state == "watching", "it is indexed")
        cursor = daemon.bundle.cursor
        assert status(daemon) == "excluded:guard_failed_xlsx"
        until(lambda: len(failures) > 3, "it is tried again")
        assert daemon.bundle.cursor == cursor and status(daemon) == "excluded:guard_failed_xlsx"  # that it still fails is no news
        if touched:
            monkeypatch.setattr("atlas.daemon.MAX_JUDGE_REST_S", 3600.0)
            daemon.guard_rest = daemon.guard_after = float("inf")  # nothing but the new time may bring it back
        patch.undo()
        if touched:
            os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 5))
        until(lambda: status(daemon) == "ok", "it is judged and indexed")
        certified(daemon)
        assert daemon.guard_rest == 0.0 and not daemon.retry
        assert opened(daemon, hit(daemon, "ostrich", "a.xlsx")[0]["spans"][0]["ptr_id"])["verified"]


def test_a_failed_judgment_never_counts_as_unchanged(monkeypatch):
    """The same for the commands that index without a daemon: neither their scan nor their maintenance passes over it."""
    def fail(*_a, **_k):
        raise RuntimeError("no")
    raw, encoder = book({"S": [["ostrich"]]}), atlas.HashingEncoder(dim=64, version=2)
    with monkeypatch.context() as patch:
        patch.setattr(_open_guard, "workbook_findings", fail)
        snap = snapshot.AtlasSnapshot.build_from_sources([("a.xlsx", raw), ("b.md", b"# Bird\n\nAn emu.\n")], encoder, include_containers=True)
        entry, version = snap.source_census["a.xlsx"], snap.data_version
        assert (entry["container_status"], entry["indexed_unit_count"], entry["content_sha256"]) == (snapshot.GUARD_FAILED, 0, sha(raw))
        unchanged = lambda: snapshot.source_unchanged(snap, "a.xlsx", sha(raw), include_containers=True)
        skipped = lambda: cli._census_skip_sha256({"source_census": snap.source_census}, include_containers=True)
        assert not unchanged() and "a.xlsx" not in skipped()
        snap.maintain(add_or_edit_sources=[("a.xlsx", raw)], encoder=encoder)
        assert snap.data_version == version and not snap.source_to_units.get("a.xlsx")
    snap.maintain(add_or_edit_sources=[("a.xlsx", raw)], encoder=encoder)
    assert snap.source_census["a.xlsx"]["container_status"] == "ok" and len(snap.source_to_units["a.xlsx"]) == 1
    assert unchanged() and skipped()["a.xlsx"] == sha(raw)


# --- relationships and traces -----------------------------------------------------------------------

def test_a_statement_in_a_cell_is_a_relationship(daemon):
    edges = [e for e in daemon.bundle.tensions.query_edges() if e["src"]["source_id"] == "policy.xlsx"]
    assert [(e["kind"], e["dst"]["source_id"]) for e in edges] and all(e["dst"]["source_id"] == "old.md" for e in edges)
    assert all(e["src"]["derived"]["locator"].startswith("xlsx:sheet=0;rows=1-") for e in edges)


def test_rows_of_workbooks_are_not_scored_as_prose(tmp_path):
    same = "The harbour crane on the northern pier is inspected every year in the month of May by the port office."
    put(tmp_path, {"a.xlsx": book({"S": [[same]]}), "b.xlsx": book({"S": [[same + " Always."]]}), "c.md": same, "d.md": same + " Always."})
    with serving(tmp_path) as daemon:
        pin = daemon.bundle.pin
        pairs, _ = _similar_pairs(pin, (), (), None)
        assert {frozenset(pin.pointers[u].source_id for u in pair) for pair in pairs} == {frozenset({"c.md", "d.md"})}


def test_only_what_was_opened_can_be_confirmed(daemon):
    at, secret = ptr(daemon, "fifty.xlsx", "xlsx:sheet=0;rows=1-50"), make_ptr_id(daemon.bundle.cursor, blocks(daemon, "vault.xlsx")[
        [k for k in blocks(daemon, "vault.xlsx") if "sheet=0;" in k][-1]][-1])
    assert call(daemon, "atlas_trace", kind="confirmed", pointers=[at], summary="")[0]["error"] == "unverified"
    opened(daemon, secret)
    assert call(daemon, "atlas_trace", kind="confirmed", pointers=[secret], summary="")[0]["error"] == "secret_refused"
    opened(daemon, at)
    assert "error" not in call(daemon, "atlas_trace", kind="confirmed", pointers=[at], summary="")[0]


def test_working_state_never_quotes_a_secret(tmp_path):
    raw = book({"S": [["The rate is 90 days"], [f"password: {PASSWORD}"]]})
    put(tmp_path, {"a.xlsx": raw})
    state = working_state.create_working_state(tmp_path)
    entry = state.corpus_manifest["a.xlsx"]
    assert entry["kind"] == "derived" and entry["extractor_spec_sha256"] == extract.spec_sha256(extract.xlsx_extractor_spec())
    (locator, region), = working_state._load_regions(tmp_path, "a.xlsx", entry).items()
    assert locator == "xlsx:sheet=0;rows=1-2" and b"90 days" in region and PASSWORD.encode() not in region
    assert len(region) == len(text_of(raw, locator).encode())


# --- changes ----------------------------------------------------------------------------------------

BIRDS = {"Birds": [["heron"], ["egret"]], "Boats": [["ketch"], ["sloop"]]}


def settled(daemon, raw, sid="a.xlsx"):
    """Wait until exactly these bytes are served, and everything of them is judged."""
    until(lambda: (daemon.bundle.pin.source_obs.get(sid) or {}).get("content_sha256") == (raw and sha(raw)), "the change is indexed")
    return certified(daemon)


def test_a_workbook_through_its_life(tmp_path):
    put(tmp_path, {"b.md": "# Bird\n\nAn emu.\n"})
    path = tmp_path / "a.xlsx"
    with serving(tmp_path) as daemon:
        def now(raw):
            since = daemon.bundle.cursor
            path.write_bytes(raw)
            settled(daemon, raw)
            answer = call(daemon, "atlas_changes", since=since)[0]
            return {i["source_id"]: i["locators"] for step in answer["transitions"] if step["changed_locators"] != "unknown" for i in step["changed_locators"]}

        now(book(BIRDS))
        assert opened(daemon, hit(daemon, "heron", "a.xlsx")[0]["spans"][0]["ptr_id"])["sheet_name"] == "Birds"
        old = ptr(daemon, "a.xlsx", "xlsx:sheet=0;rows=1-2")
        more = {**BIRDS, "Boats": [["ketch"], ["brig"]]}  # edit
        assert now(book(more)) == {"a.xlsx": ["xlsx:sheet=1;rows=1-2"]}
        assert opened(daemon, old)["error"] == "stale_generation" and not call(daemon, "atlas_map", query="sloop")[0]["hits"][0]["spans"][0].get("cue")
        renamed = {"Waders": more["Birds"], "Boats": more["Boats"]}
        assert now(book(renamed)) == {"a.xlsx": ["xlsx:sheet=0;rows=1-2"]}
        assert hit(daemon, "heron", "a.xlsx")[0]["sheet_outline"][0]["sheet_name"] == "Waders"
        turned = {"Boats": more["Boats"], "Waders": more["Birds"]}
        assert now(book(turned)) == {"a.xlsx": ["xlsx:sheet=0;rows=1-2", "xlsx:sheet=1;rows=1-2"]}
        assert [s["sheet_name"] for s in hit(daemon, "heron", "a.xlsx")[0]["sheet_outline"]] == ["Boats", "Waders"]

        path.write_bytes(b"PK\x03\x04 damaged")  # what was read of it before is evidence no longer
        settled(daemon, b"PK\x03\x04 damaged")
        assert not blocks(daemon, "a.xlsx") and daemon.bundle.pin.source_obs["a.xlsx"]["container_status"] == "excluded:corrupt_xlsx"
        assert daemon.bundle.coverage["unextractable_documents"] == 1 and "heron" not in json.dumps(call(daemon, "atlas_map", query="heron")[0]["hits"])
        now(book(turned))  # restore
        assert opened(daemon, hit(daemon, "heron", "a.xlsx")[0]["spans"][0]["ptr_id"])["verified"]
        kept = daemon.bundle.cursor, hit(daemon, "heron", "a.xlsx")[0]["spans"][0]["ptr_id"]

    with serving(tmp_path) as daemon:  # started again: the same index, the same pointers
        assert daemon.bundle.cursor == kept[0] and opened(daemon, kept[1])["sheet_name"] == "Waders"
        since = daemon.bundle.cursor
        path.unlink()
        settled(daemon, None)
        assert not blocks(daemon, "a.xlsx") and "error" in opened(daemon, kept[1]) and "a.xlsx" in json.dumps(call(daemon, "atlas_changes", since=since)[0])


def test_other_rules_read_every_workbook_again(tmp_path, monkeypatch):
    put(tmp_path, {"a.xlsx": book(BIRDS), "b.md": "# Bird\n\nAn emu.\n"})
    with serving(tmp_path) as daemon:
        before, cursor, old = daemon.bundle.pin.source_obs["a.xlsx"]["extractor_spec_sha256"], daemon.bundle.cursor, ptr(daemon, "a.xlsx", "xlsx:sheet=0;rows=1-2")
    monkeypatch.setattr(_xlsx, "GUARD_REVISION", "xlsx-guard-test")
    with serving(tmp_path) as daemon:
        until(lambda: daemon.bundle.pin.source_obs["a.xlsx"]["extractor_spec_sha256"] != before, "it is read again")
        certified(daemon)
        assert daemon.bundle.cursor != cursor and "error" in opened(daemon, old) and opened(daemon, ptr(daemon, "a.xlsx", "xlsx:sheet=0;rows=1-2"))["verified"]


def test_a_pointer_is_stale_the_moment_the_file_changes(tmp_path):
    put(tmp_path, {"a.xlsx": book(BIRDS)})
    with running(tmp_path, "--encoder", "hash", "--poll-s", "60") as daemon:
        until(lambda: daemon.bundle and daemon.state == "watching", "it is indexed")
        at = ptr(daemon, "a.xlsx", "xlsx:sheet=0;rows=1-2")
        assert opened(daemon, at)["verified"]  # and its text is kept in memory now
        (tmp_path / "a.xlsx").write_bytes(book({**BIRDS, "Birds": [["stork"]]}))
        refused = opened(daemon, at)
        assert refused["error"] in ("stale_source", "stale_generation") and "heron" not in json.dumps(refused)


def test_changed_rows_are_listed_in_the_order_of_the_workbook(tmp_path):
    sheets = {f"S{n}": [[f"gannet {n} {r}"] for r in range(120 if n == 2 else 1)] for n in range(11)}
    put(tmp_path, {"a.xlsx": book(sheets)})
    with serving(tmp_path) as daemon:
        since, raw = daemon.bundle.cursor, book({name: [[f"{v} new"] for v, in table] for name, table in sheets.items()})
        (tmp_path / "a.xlsx").write_bytes(raw)
        settled(daemon, raw)
        step, = [s for s in call(daemon, "atlas_changes", since=since)[0]["transitions"] if s["changed_locators"] not in ("unknown", [])]
    listed = [extract.parse_xlsx_locator(at) for at in step["changed_locators"][0]["locators"]]
    assert listed == sorted(listed) and {s for s, *_ in listed} == set(range(11)) and len(listed) > 12


def test_workbooks_can_be_switched_off(tmp_path):
    put(tmp_path, {"a.xlsx": book(BIRDS), "b.md": "# Bird\n\nAn emu.\n"})
    with running(tmp_path, "--encoder", "hash", "--no-containers") as daemon:
        until(lambda: daemon.bundle and daemon.state == "watching", "it is indexed")
        assert "a.xlsx" not in daemon.bundle.pin.source_obs and daemon.bundle.coverage["legacy_containers_disabled"] == 1
        assert any("PDF, Word and Excel files are switched off" in n for n in daemon.bundle.coverage["notices"])


# --- what it costs ----------------------------------------------------------------------------------

def test_large_workbooks_keep_nothing_waiting_and_all_come_to_their_end():
    """Six workbooks with 8 MiB of text, none read before, and behind them a PDF and a small workbook: all by the function that
    opens passages, on the threads of a daemon. Neither waits for the large ones, and none of those is told that Atlas is busy."""
    words = [f"{a}{b}" for a in ("har", "quay", "cra", "pi", "mo", "ledg", "ten") for b in ("bour", "side", "ne", "er", "oring", "ant", "ure")]
    data, size, n = [], 0, 0
    while size < extract._xlsx.MAX_DOCUMENT_BYTES - 2_000:
        text = " ".join(words[(n * k + k) % len(words)] for k in range(1, 121))
        data.append(f"<row>{cell(None, text)}</row>")
        size, n = size + len(text) + 40, n + 1
    parts = parts_of({"S": "".join(data)})
    large = [zipped(parts | {"docProps/note.txt": str(k)}) for k in range(6)]  # the same text in six files
    small, report = book({"S": [["ketch", "sloop"]]}), pdf("Annual report of the harbour")
    before, worker = set(threading.enumerate()), extract.PdfWorker()
    daemon = types.SimpleNamespace(pdf=worker, extracts=_Extracts(), bundle=types.SimpleNamespace(generation="g"))
    daemon.derived_part = types.MethodType(Daemon.derived_part, daemon)

    def pointer(sid, raw, locator, text):
        spec = extract.active_spec_sha256(snapshot.container_kind(sid))
        return snapshot.DerivedPointer(0, sid, sha(raw)[:16], sha(raw), spec, locator, 0, len(text), sha(text), 0, 0)

    def timed(p, raw):
        began = time.perf_counter()
        text = mcp_living._passage(daemon, daemon.bundle, p, raw)[0]
        return time.perf_counter() - began, text
    try:
        read_ = extract.extract_xlsx(large[0])
        first = read_.segments[0]
        assert sum(len(p.utf8_bytes) for p in read_.segments) > 7.9 * 2**20 and all(len(raw) >= extract.LARGE_BOOK_BYTES > len(small) for raw in large)
        page = worker.run(extract.extract_pdf, report).segments[0]
        of_small = extract.extract_xlsx(small).segments[0]
        _open_guard._judgments.clear()
        with ThreadPoolExecutor(8) as pool:
            jobs = [pool.submit(timed, pointer(f"b{k}.xlsx", raw, first.locator, first.utf8_bytes), raw) for k, raw in enumerate(large)]
            time.sleep(.5)
            waits = []
            for sid, raw, part in (("r.pdf", report, page), ("s.xlsx", small, of_small)):
                took, text = timed(pointer(sid, raw, part.locator, part.utf8_bytes), raw)
                assert text == part.utf8_bytes
                waits.append(took)
            assert not all(job.done() for job in jobs) and max(waits) < 2, waits
            assert all(job.result()[1] == first.utf8_bytes for job in jobs)  # none raised `busy`
    finally:
        worker.close()
    assert not [thread.name for thread in set(threading.enumerate()) - before if thread.name.startswith("atlas-")]


def test_a_workbook_that_never_gets_its_turn_is_busy(monkeypatch):
    monkeypatch.setattr(mcp_living, "XLSX_TURN_S", .05)
    worker, gate, raw = extract.PdfWorker(), threading.Event(), book({"S": [["ketch"]]})
    part, ran = extract.extract_xlsx(raw).segments[0], []
    daemon = types.SimpleNamespace(pdf=worker, derived_part=lambda *_: ran.append(1))
    p = snapshot.DerivedPointer(0, "a.xlsx", "", sha(raw), "", part.locator, 0, 1, "", 0, 0)
    worker.submit_book(lambda _: gate.wait(30), raw)
    with pytest.raises(mcp_living.ToolError) as told:
        mcp_living._passage(daemon, types.SimpleNamespace(generation="g"), p, raw)
    gate.set()
    worker.close()
    assert told.value.payload["error"] == "busy" and not ran  # and it is not read for nobody afterwards


def test_ten_thousand_rows_are_served_within_the_memory_of_a_laptop(tmp_path):
    """In a process of its own: indexed, judged, found and opened, all in less than 2 GiB."""
    psutil = pytest.importorskip("psutil")
    if not hasattr(psutil.Process().memory_info(), "peak_wset"):
        pytest.skip("the peak of a process is read on Windows")
    code = """if True:
        import json, pathlib, sys, psutil
        from atlas.daemon import Daemon
        from atlas.tests import test_docx_packing as d, test_v2d, test_xlsx_living as here
        test_v2d.PATIENCE_S = 240.0
        Daemon._start_media = lambda self: False
        root = pathlib.Path(sys.argv[1])
        with d.serving(root) as daemon:
            found, _ = here.hit(daemon, "close of 2004-06-01", "prices.xlsx")
            answer = here.opened(daemon, found["spans"][0]["ptr_id"])
            tree = [psutil.Process(), *psutil.Process().children(recursive=True)]
            print(json.dumps([sum(p.memory_info().peak_wset for p in tree), answer["scope"]["complete"], len(daemon.bundle.clean_units), len(daemon.bundle.pin.active_ids)]))
    """
    table = [["Date", "Open", "High", "Low", "Close", "Volume"], *([day, *map(float, prices), volume] for day, *prices, volume in ohlcv(10_000))]
    put(tmp_path / "r", {"prices.xlsx": book({"Prices": table})})
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", embed.BGE_ONNX_ENV: str(tmp_path / "none"), nli_worker.MODEL_DIR_ENV: str(tmp_path / "none")}
    told = subprocess.run([sys.executable, "-c", code, str(tmp_path / "r")], capture_output=True, text=True, cwd=ROOT, env=env)
    assert told.returncode == 0, told.stderr[-2000:]
    peak, complete, clean, units = json.loads(told.stdout.strip().split("\n")[-1])
    assert peak < 2 << 30 and complete and clean == units > 400
