"""What an agent reads from the four tools: relations, previews, exact reply sizes, readiness and verified openings.
Replies are measured as the bytes the server writes for a real request line."""
import contextlib
import copy
import hashlib
import io
import json
import os
import re
import threading
import time
import zipfile

import pytest

from atlas import embed, mcp_living, nli_worker
from atlas.daemon import Daemon
from atlas.mcp_living import CHANGES_BUDGET, MAP_BUDGET, LivingSession, parse_place
from atlas.mcp_orient import _reply_text
from atlas.traces import ChangeJournal, Generation, UnitRef, make_ptr_id

PATIENCE_S = 40.0  # a loaded machine is slow, not wrong
LONG_ID = "\u00e9" * 16 + "x" * 4  # 100 bytes once escaped, before its quotes
VERIFIED_KINDS = {"supersedes", "superseded_by", "references", "track_changes", "deprecated_call"}
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def docx(body):
    held = io.BytesIO()
    with zipfile.ZipFile(held, "w") as z:
        z.writestr("[Content_Types].xml", '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
        z.writestr("word/document.xml", f'<w:document xmlns:w="{W}"><w:body>{body}</w:body></w:document>')
    return held.getvalue()


CONTRACT = docx(
    "<w:p><w:r><w:t>Supplier contract for the northern region.</w:t></w:r></w:p><w:p><w:r><w:t>Payment is due in </w:t></w:r>"
    '<w:del w:author="Kim" w:date="2026-01-02T00:00:00Z"><w:r><w:delText>thirty</w:delText></w:r></w:del>'
    '<w:ins w:author="Kim" w:date="2026-01-02T00:00:00Z"><w:r><w:t>sixty</w:t></w:r></w:ins>'
    "<w:r><w:t> days from the invoice.</w:t></w:r></w:p>")
SHOP = {
    "policy.md": "# Refund policy\n\nCustomers receive a full refund within thirty days of purchase.\n",
    "policy-2026.md": "# New refund policy\n\nThis document supersedes policy.md.\n\nA refund takes fourteen days.\n",
    "guide.md": "# Guide\n\nThe refund rules are in [the policy](policy.md).\n",
    "old_api.py": "import warnings\n\n\ndef fetch_invoice(n):\n    warnings.warn('use load', DeprecationWarning)\n    return n\n",
    "billing.py": "from old_api import fetch_invoice\n\n\ndef total(n):\n    return fetch_invoice(n)\n",
    "contract.docx": CONTRACT,
}


def put(root, files):
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data if isinstance(data, bytes) else data.encode())


def until(check, what):
    deadline = time.monotonic() + PATIENCE_S
    while not (found := check()):
        assert time.monotonic() < deadline, f"timed out waiting until {what}"
        time.sleep(0.02)
    return found


@contextlib.contextmanager
def running(root):
    place, args = parse_place("daemon", [str(root), "--poll-s", "0.2", "--encoder", "hash"], options=True)
    daemon = Daemon(place, vars(args))
    thread = threading.Thread(target=daemon.run)
    thread.start()
    try:
        yield daemon
    finally:
        daemon.stop()
        thread.join(PATIENCE_S)
        assert not thread.is_alive()


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    """A served folder whose files were all searched for relationships, on a computer without any model."""
    with pytest.MonkeyPatch.context() as patch:
        for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
            patch.setenv(name, str(tmp_path_factory.mktemp("no-model") / "none"))
        root = tmp_path_factory.mktemp("shop")
        put(root, SHOP)
        with running(root) as daemon:
            until(lambda: daemon.bundle and not daemon.bundle.tensions.needs_reconcile, "its relationships are known")
            yield daemon


@pytest.fixture
def daemon(shop):
    """The shared daemon; a bundle that a test puts in its place is taken back afterwards."""
    before = shop.bundle
    yield shop
    shop.bundle = before


def call(daemon, tool, rid=1, session="one", **arguments):
    """The answer to one request line, and the number of bytes of the reply line that carries it."""
    line = json.dumps({"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": tool, "arguments": arguments}})
    text = _reply_text(LivingSession(daemon, session), line.encode())
    reply = json.loads(text)
    assert reply["id"] == rid
    answer = json.loads(reply["result"]["content"][0]["text"])
    assert reply["result"]["isError"] == ("error" in answer)
    return answer, len(text.encode()) + 1


def end(bundle, sid, sha=None, quote=""):
    sha = sha or bundle.pin.source_obs[sid]["content_sha256"]
    return {"source_id": sid, "sha256": sha, "span": None, "digest": sha, "quote": quote}


def with_conflicts(bundle, *records):
    """`bundle` with conflicts that agents recorded, the newest last: `(summary, unit ids)`."""
    store = copy.deepcopy(bundle.traces)
    for summary, units in records:
        refs = []
        for p in (bundle.pin.pointers[u] for u in units):
            e = bundle.pin.source_obs[p.source_id]
            refs.append(UnitRef(p.source_id, int(p.unit_id), e["occurrence_id"], p.sha256, e["content_sha256"]))
        store.record("conflict", refs, event_id=summary, gen_cursor=bundle.cursor, summary=summary)
    return bundle._replace(traces=store)


def with_candidates(bundle, pairs):
    store, active = copy.deepcopy(bundle.tensions), {s: e["content_sha256"] for s, e in bundle.pin.source_obs.items()}
    rows = [{"src": a, "dst": b, "nli_contra": 0.9, "nli_entail": 0.05} for a, b in pairs]
    assert store.merge_nli_results(rows, bundle.generation, active, store.policy_version, "stand-in")["merged"] == len(rows)
    return bundle._replace(tensions=store)


# --- relations, previews and conflicts -------------------------------------------------------

def test_a_search_shows_scope_preview_and_relations_with_leads_labelled(daemon, monkeypatch):
    b = daemon.bundle
    daemon.bundle = with_candidates(b, [(end(b, "policy.md"), end(b, "guide.md"))])
    monkeypatch.setattr(mcp_living.atlas.chunk, "_read_scanned_file", lambda *a, **k: pytest.fail("a map read a file"))
    found, _ = call(daemon, "atlas_map", query="refund policy", k=3)
    hits = {h["source_id"]: h for h in found["hits"]}
    assert hits.keys() == {"policy.md", "policy-2026.md", "guide.md"} and "truncated" not in found
    assert (hits["policy.md"]["scope"], hits["policy.md"]["spans"][0]["preview"]) == (
        "Refund policy", " ".join(SHOP["policy.md"].split()))
    superseded, lead = hits["policy.md"]["relations"]
    assert superseded["channel"] == "VERIFIED" and lead.pop("ptr_id") == hits["guide.md"]["spans"][0]["ptr_id"]
    assert lead == {"kind": "possible_contradiction", "channel": "candidate", "source_id": "guide.md", "score": 0.9}
    assert (superseded["kind"], superseded["source_id"]) == ("superseded_by", "policy-2026.md")
    assert "supersedes policy.md" in superseded["witness"]
    monkeypatch.undo()
    assert "supersedes policy.md" in call(daemon, "atlas_open", ptr_id=superseded["ptr_id"])[0]["text"]
    assert [r["kind"] for r in hits["policy-2026.md"]["relations"]] == ["supersedes"]
    assert [(r["kind"], r["source_id"], r["channel"]) for r in hits["guide.md"]["relations"]] == [
        ("references", "policy.md", "VERIFIED"), ("possible_contradiction", "policy.md", "candidate")]

    code = {h["source_id"]: h for h in call(daemon, "atlas_map", query="fetch_invoice total")[0]["hits"]}
    [call_] = code["billing.py"]["relations"]
    assert (call_["kind"], call_["source_id"], call_["symbol"]) == ("deprecated_call", "old_api.py", "old_api.fetch_invoice")
    [contract] = [h for h in call(daemon, "atlas_map", query="supplier contract payment", k=2)[0]["hits"] if h["modality"] == "text"
                  and h["source_id"] == "contract.docx"]
    deleted, redline = contract["relations"]  # each change as Word recorded it
    assert (deleted["kind"], deleted["deleted"], deleted["part_idx"], deleted["author"]) == ("track_changes", "thirty", 0, "Kim")
    assert (redline["kind"], redline["inserted"], redline["part_idx"], redline["author"]) == ("track_changes", "sixty", 1, "Kim")
    assert "sixty days" in call(daemon, "atlas_open", ptr_id=redline["ptr_id"])[0]["text"]
    kinds = {r["kind"] for h in (*hits.values(), *code.values(), contract) for r in h.get("relations", ()) if r["channel"] == "VERIFIED"}
    assert kinds == VERIFIED_KINDS
    assert (found["encoder_mode"], found["encoder_reason"]) == ("hash", "chosen explicitly")


def test_a_relation_to_other_bytes_than_the_indexed_ones_is_never_shown(daemon):
    b = daemon.bundle
    census = {**b.pin.source_obs, "policy-2026.md": {**b.pin.source_obs["policy-2026.md"], "content_sha256": "0" * 64}}
    pin = copy.copy(b.pin)
    object.__setattr__(pin, "source_obs", census)
    ghost = b._replace(pin=pin)
    ask = lambda bundle, **more: mcp_living.HANDLERS["atlas_map"](daemon, bundle, mcp_living._args(more, "atlas_map"), "one")
    for more in ({"view": "conflicts"}, {"query": "refund policy"}):
        assert "supersede" in json.dumps(ask(b, **more)).replace(SHOP["policy-2026.md"].split("\n")[2], "")
        assert '"supersedes"' not in json.dumps(ask(ghost, **more)) and '"superseded_by"' not in json.dumps(ask(ghost, **more))


def test_conflicts_are_separated_ordered_by_the_query_and_whole(daemon):
    b = daemon.bundle
    daemon.bundle = with_candidates(b, [(end(b, "policy.md", quote="thirty days"), end(b, "guide.md", quote="the rules"))])
    found, _ = call(daemon, "atlas_map", view="conflicts")
    assert list(found).index("verified") < list(found).index("candidates")
    assert [v["kind"] for v in found["verified"]] == ["supersedes", "deprecated_call", "track_changes", "track_changes"]  # no plain reference
    assert all(v["channel"] == "VERIFIED" and "label" not in v for v in found["verified"])
    first = found["verified"][0]
    assert (first["src"]["source_id"], first["dst"]["source_id"]) == ("policy-2026.md", "policy.md")
    [lead] = found["candidates"]
    assert (lead["channel"], lead["label"]) == ("CANDIDATE", "unverified lead; verify via atlas_open")
    assert all(call(daemon, "atlas_open", ptr_id=lead[side]["ptr_id"])[0]["verified"] for side in ("src", "dst"))
    for query, kind in (("deprecated fetch_invoice", "deprecated_call"), ("sixty thirty contract", "track_changes")):
        assert call(daemon, "atlas_map", view="conflicts", query=query)[0]["verified"][0]["kind"] == kind


@pytest.mark.parametrize("quote", ["Refunds take seven days. " * 4, "\u8fd4\u91d1\u306f\u4e03\u65e5\u4ee5\u5185" * 13], ids=["ascii", "escaped"])
def test_a_conflict_is_trimmed_whole_or_not_at_all(daemon, quote):
    b = daemon.bundle
    texts = [s for s in SHOP if s.endswith(".md")]
    pairs = [(end(b, x, quote=f"{n} {quote}"), end(b, y, quote=f"{n} {quote}")) for n, (x, y) in enumerate(
        (x, y) for x in texts for y in SHOP if x < y and not y.endswith("docx"))]
    daemon.bundle = with_candidates(b, pairs)
    pointers = [h["spans"][0]["ptr_id"] for h in call(daemon, "atlas_map", query="refund policy")[0]["hits"]]
    traces = copy.deepcopy(b.traces)
    try:
        for n in range(3):
            assert call(daemon, "atlas_trace", kind="conflict", pointers=pointers, summary=f"They disagree, part {n}")[0]["status"]
        for k in (3, 20):
            found, size = call(daemon, "atlas_map", rid=LONG_ID, view="conflicts", k=k)
            assert size <= MAP_BUDGET and found["truncated"] and found["verified"]
            assert found["totals"] == {"verified": 4, "candidates": len(pairs), "conflicts": 3}
            assert all(found["totals"][name] == len(found[name]) + found["omitted"].get(name, 0) for name in found["totals"])
            for item in (*found["verified"], *found["candidates"]):
                assert item["kind"] == "track_changes" or item["src"]["ptr_id"] and item["dst"]["ptr_id"]
            assert all(len(c["pointers"]) == len(pointers) for c in found["conflicts"])
    finally:
        with daemon.fence:
            traces.save(daemon.index)


def test_a_conflict_that_does_not_fit_makes_way_for_those_behind_it(tmp_path):
    put(tmp_path, {f"{'a-rather-long-folder-name/' * 4}statement-number-{i:02}.md": f"# Statement {i}\n\nIt is {i}.\n" for i in range(20)})
    with running(tmp_path) as daemon:
        until(lambda: daemon.state == "watching" and daemon.bundle, "it is indexed")
        b = daemon.bundle
        units = [int(u) for u in b.pin.active_ids]
        daemon.bundle = with_conflicts(b, ("two disagree", units[:2]), ("all of them disagree", units))  # the newest leads
        everything = mcp_living._recorded(daemon.bundle, {"view": "conflicts", "query": "", "modality": "all"})
        assert [len(c["pointers"]) for c in everything] == [20, 2] and mcp_living._wire_bytes(everything[0]) > MAP_BUDGET
        for rid in (1, LONG_ID):
            found, size = call(daemon, "atlas_map", rid=rid, view="conflicts")
            assert size <= MAP_BUDGET and found["conflicts"] == everything[1:] and found["truncated"]
            assert found["omitted"] == {"conflicts": 1} and found["totals"]["conflicts"] == 2
        assert all(call(daemon, "atlas_open", ptr_id=p["ptr_id"])[0]["verified"] for p in found["conflicts"][0]["pointers"])
        daemon.bundle = with_conflicts(b, ("two disagree", units[:2]), ("all of them disagree", units), ("so do these", units[2:4]))
        between = call(daemon, "atlas_map", view="conflicts")[0]
        assert [c["summary"] for c in between["conflicts"]] == ["so do these", "two disagree"] and between["omitted"] == {"conflicts": 1}
        daemon.bundle = with_conflicts(b, ("two disagree", units[:2]))
        whole = call(daemon, "atlas_map", view="conflicts")[0]
        assert "omitted" not in whole and "truncated" not in whole
        daemon.bundle = b


def test_verified_agent_reported_and_unverified_conflicts_all_get_a_place(daemon):
    b = daemon.bundle
    texts = [s for s in SHOP if s.endswith(".md")]
    units = [int(u) for u in b.pin.active_ids if b.pin.pointers[int(u)].source_id in texts]
    quote = "Refunds take seven days. " * 5
    pairs = [(end(b, x, quote=f"{n} {quote}"), end(b, y, quote=f"{n} {quote}")) for n, (x, y) in enumerate(
        (x, y) for x in texts for y in SHOP if x < y and not y.endswith("docx"))]
    daemon.bundle = with_conflicts(with_candidates(b, pairs), *((f"They disagree, part {n}. " + "Look again. " * 20, units) for n in range(8)))
    found, size = call(daemon, "atlas_map", rid=LONG_ID, view="conflicts", k=20)
    assert size <= MAP_BUDGET and all(found[name] for name in ("verified", "conflicts", "candidates"))
    assert found["omitted"]["conflicts"] == 8 - len(found["conflicts"])


def test_leads_go_before_anything_verified_when_a_search_is_too_long(tmp_path):
    names = [f"a-rather-long-folder-name/invoice-{i}.md" for i in range(8)]
    put(tmp_path, {name: f"# Invoice {i}\n\nThis document supersedes {names[i - 1].rpartition('/')[2]}. The invoice of part {i} is due.\n"
                   for i, name in enumerate(names)})
    with running(tmp_path) as daemon:
        until(lambda: daemon.bundle and not daemon.bundle.tensions.needs_reconcile, "its relationships are known")
        b = daemon.bundle
        daemon.bundle = with_candidates(b, [(end(b, x), end(b, y)) for x in names for y in names if x < y])
        found, size = call(daemon, "atlas_map", query="invoice due", k=8)
        relations = [r for h in found["hits"] for r in h.get("relations", ())]
        assert size <= MAP_BUDGET and found["truncated"] and any(h.get("more_candidates") for h in found["hits"])
        assert {r["channel"] for r in relations} == {"VERIFIED"} and all("preview" in s for h in found["hits"][:3] for s in h["spans"])
        daemon.bundle = b


def test_the_overview_counts_conflicts_and_leads_apart_and_by_modality(daemon):
    b = daemon.bundle
    units = {b.pin.pointers[int(u)].source_id: int(u) for u in b.pin.active_ids}
    daemon.bundle = with_conflicts(with_candidates(b, [(end(b, "policy.md"), end(b, "guide.md"))]),
                                   ("Two texts disagree", [units["policy.md"], units["guide.md"]]))
    counts = {}
    for modality in ("all", "text", "code", "image"):
        totals = call(daemon, "atlas_map", view="conflicts", modality=modality)[0]["totals"]
        shown = call(daemon, "atlas_map", modality=modality)[0]
        assert shown["active_conflicts"] == totals["verified"] + totals["conflicts"]
        assert shown["candidate_conflicts"] == totals["candidates"]
        counts[modality] = shown["active_conflicts"], shown["candidate_conflicts"]
    assert counts == {"all": (5, 1), "text": (4, 1), "code": (1, 0), "image": (0, 0)}


@pytest.mark.parametrize("mode", ["hash", "onnx"])
def test_a_search_shows_exactly_what_the_ranking_returned_in_its_order(daemon, mode):
    b = daemon.bundle = daemon.bundle._replace(encoder_mode=mode)
    for query in ("fetch_invoice", "refund policy", "zebra", "days", "supplier contract payment"):
        for k in (1, 3, 8):
            ranked = b.backend.orient(query, k=k, hop2_quota=0, max_per_source=2)[0].pointers
            expected: dict = {}
            for p in ranked:
                expected.setdefault(p.source_id, []).append(make_ptr_id(b.cursor, p.unit_id))
            hits = mcp_living._search(b, {"query": query, "k": k, "modality": "all", "include_bridges": False}, b.pin._pos_safe_mask)["hits"]
            assert [(h["source_id"], [s["ptr_id"] for s in h["spans"]]) for h in hits] == [*expected.items()] and hits


YEARS = docx("<w:p><w:r><w:t>Payment is due in </w:t></w:r>"
             '<w:del w:author="Kim" w:date="2019-03-01T00:00:00Z"><w:r><w:delText>thirty</w:delText></w:r></w:del>'
             '<w:ins w:author="Kim" w:date="2024-11-05T00:00:00Z"><w:r><w:t>sixty</w:t></w:r></w:ins>'
             '<w:ins w:author="Lee" w:date="2024-11-05T00:00:00Z"><w:r><w:t> working</w:t></w:r></w:ins>'
             "<w:r><w:t> days from the invoice.</w:t></w:r></w:p>")


def test_adjacent_tracked_changes_of_different_years_stay_apart(tmp_path):
    put(tmp_path, {"contract.docx": YEARS})
    recorded = [{"author": "Kim", "date": "2019-03-01T00:00:00Z", "part_idx": 0, "deleted": "thirty"},
                {"author": "Kim", "date": "2024-11-05T00:00:00Z", "part_idx": 1, "inserted": "sixty"},
                {"author": "Lee", "date": "2024-11-05T00:00:00Z", "part_idx": 2, "inserted": "working"}]
    with running(tmp_path) as daemon:
        until(lambda: daemon.bundle and len(daemon.bundle.tensions.edges) == 3, "its changes are known")
        own = lambda item: {k: v for k, v in item.items() if k in ("author", "date", "part_idx", "deleted", "inserted")}
        for query in ("", "sixty", "thirty", "Lee working"):  # the order of the answer never mixes them up
            found = call(daemon, "atlas_map", view="conflicts", query=query)[0]["verified"]
            assert sorted(map(own, found), key=lambda c: c["part_idx"]) == recorded
        [hit] = call(daemon, "atlas_map", query="payment invoice")[0]["hits"]
        assert [own(r) for r in hit["relations"]] == recorded
        opened = call(daemon, "atlas_open", ptr_id=found[0]["ptr_id"])[0]
        assert opened["track_changes"] == recorded


def test_an_opened_paragraph_shows_what_was_deleted_from_it(daemon, monkeypatch):
    redline = [v for v in call(daemon, "atlas_map", view="conflicts")[0]["verified"] if v["kind"] == "track_changes"][0]
    opened, _ = call(daemon, "atlas_open", ptr_id=redline["ptr_id"])
    who = {"author": "Kim", "date": "2026-01-02T00:00:00Z"}
    assert opened["track_changes"] == [{**who, "part_idx": 0, "deleted": "thirty"}, {**who, "part_idx": 1, "inserted": "sixty"}] and "more_track_changes" not in opened
    assert "sixty days" in opened["text"] and "thirty" not in opened["text"]
    assert opened["span_sha256"] == hashlib.sha256(opened["text"].encode()).hexdigest()
    first = daemon.bundle.pin._generation.source_to_units["contract.docx"][0]  # another paragraph, without any
    assert "track_changes" not in call(daemon, "atlas_open", ptr_id=make_ptr_id(daemon.bundle.cursor, int(first)))[0]
    monkeypatch.setattr(mcp_living, "MAX_REDLINES", 0)
    assert call(daemon, "atlas_open", ptr_id=redline["ptr_id"])[0]["more_track_changes"] == 2


# --- the size and the identity of a reply ----------------------------------------------------

def test_a_map_reply_with_a_long_id_fits_and_uses_the_room_it_has(tmp_path):
    word = "\u8acb\u6c42\u66f8"  # escaped, six bytes for every character
    put(tmp_path, {f"{word}-folder/{word}-{i:02}.md": f"# {word} {i}\n\ninvoice {word * 30} number {i}\n" for i in range(30)})
    with running(tmp_path) as daemon:
        until(lambda: daemon.state == "watching", "it is indexed")
        sizes = {}
        for rid in (7, LONG_ID, "x" * 126):
            for name, more in (("search", {"query": "invoice number", "k": 20}), ("overview", {"k": 20}),
                               ("bridges", {"query": "invoice number", "k": 20, "include_bridges": True}),
                               ("lost word", {"query": "invoice " + "\u8acb" * 1900})):
                found, sizes[name, rid] = call(daemon, "atlas_map", rid=rid, **more)
                assert sizes[name, rid] <= MAP_BUDGET and (found.get("hits") or found.get("landmarks")), (name, rid)
                assert found["truncated"] and found["hint"]
        assert min(sizes.values()) > MAP_BUDGET // 2


def burst(bundle, files, pointers, steps):
    """A history of `steps` commits that each rewrote `files` files of `pointers` pointers."""
    g = bundle.generation
    journal, sid = ChangeJournal(g), "a-rather-long-folder-name/with-another-one/file-{:04}.md".format
    entry = lambda n: {"content_sha256": f"{n:064x}", "occurrence_id": 1, "kind": "raw", "delta_status": "exact", "revision_count": n,
                       "changed_line_intervals": [[4 * i + 1, 4 * i + 2] for i in range(16)]}
    ids = lambda n: {sid(f): [f"p_{n:012x}_{f * 100 + i}" for i in range(pointers)] for f in range(files)}
    for n in range(1, steps + 1):
        g = Generation(g.lineage, g.epoch_id, g.data_version + 1, f"{n:064x}")
        unknown = {sid(0): "unknown"} if n == steps else {}
        journal.record_transition(g, {sid(f): entry(n) for f in range(files)}, {sid(f): entry(n + 1) for f in range(files)},
                                  changed_locators=unknown, retired_ptr_ids=ids(n), current_ptr_ids=ids(n + 1))
    return bundle._replace(journal=journal)


@pytest.mark.parametrize("files, pointers, steps", [(2, 60, 3), (32, 60, 1), (32, 8, 40), (3000, 1, 2)])
def test_a_burst_of_changes_fits_and_says_what_it_leaves_out(daemon, files, pointers, steps):
    daemon.bundle = burst(daemon.bundle, files, pointers, steps)
    for rid in (1, LONG_ID):
        found, size = call(daemon, "atlas_changes", rid=rid)
        assert CHANGES_BUDGET // 4 < size <= CHANGES_BUDGET
        assert found["history_status"] == "ok" and found["truncated"] and found["transitions"]
        assert len(found["transitions"]) + found["transitions_omitted"] == steps
        last = found["transitions"][-1]
        assert len(last["modified"]) + last.get("omitted", {}).get("modified", 0) == files
        assert last["changed_locators"] == "unknown" or last["changed_locators"][0]["locators"] == "unknown"
        for step in found["transitions"]:  # a list is there in full or "unknown", never a part that looks like all of it
            for kind, key, full in (("retired_ptr_ids", "ptr_ids", pointers), ("current_ptr_ids", "ptr_ids", pointers),
                                    ("changed_locators", "locators", 16)):
                assert step[kind] == "unknown" or len(step[kind]) == files and all(
                    item[key] == "unknown" or len(item[key]) == full for item in step[kind])
    if files == 2:  # where files changed and the newest pointers outlast older pointers
        assert last["changed_locators"][1]["locators"] != "unknown" and last["retired_ptr_ids"][1]["ptr_ids"] != "unknown"


def test_a_request_id_that_is_too_long_is_refused_before_anything_runs(daemon, monkeypatch):
    session = LivingSession(daemon, "one")
    fits, too_long = ("x" * 126, 10**127), ("x" * 127, "\u00e9" * 22, 10**128, "x" * 900_000)
    for rid in fits:
        assert json.loads(_reply_text(session, json.dumps({"jsonrpc": "2.0", "id": rid, "method": "ping"})))["id"] == rid
    monkeypatch.setattr(LivingSession, "reply", lambda *_: pytest.fail("it was dispatched"))
    for rid in too_long:
        text = _reply_text(session, json.dumps({"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": "atlas_map"}}))
        assert json.loads(text) == {"jsonrpc": "2.0", "id": None, "error": {
            "code": -32600, "message": "request id exceeds frame budget"}}
        assert len(text.encode()) + 1 < 200


# --- readiness, openings and what the tools say of themselves --------------------------------

def test_a_cold_folder_answers_at_once_that_it_is_being_indexed(tmp_path, monkeypatch):
    put(tmp_path, {"readme.md": "# Shop\n"})
    go = threading.Event()

    def held(self, *args):
        assert go.wait(PATIENCE_S)
        raise RuntimeError("not enough free memory")

    monkeypatch.setattr(Daemon, "_sync", held)
    with running(tmp_path) as daemon:
        try:
            until(lambda: daemon.state == "indexing", "indexing began")
            for tool, more in (("atlas_map", {}), ("atlas_open", {"ptr_id": "p_000000000000_0"})):
                began = time.monotonic()
                found, size = call(daemon, tool, rid=LONG_ID, **more)
                assert time.monotonic() - began < 1.5 and size <= MAP_BUDGET
                assert (found["status"], found["ready"], found["encoder_mode"]) == ("indexing", False, "hash")
                assert found["progress"] and "retry atlas_map" in found["hint"]
            go.set()  # and it fails, each time it is tried
            monkeypatch.setattr(mcp_living, "FIRST_INDEX_WAIT_S", 0.0)
            found = until(lambda: (f := call(daemon, "atlas_map")[0])["status"] == "failed" and f, "it says so")
            assert found["progress"] == "not enough free memory" and "failed" in found["hint"] and not found["ready"]
        finally:
            go.set()


@pytest.mark.parametrize("text", ["\u8acb\u6c42\u66f8", "\U0001f680", "\"\\\n", "plain "], ids=["cjk", "emoji", "escapes", "ascii"])
def test_no_error_is_ever_longer_than_a_map(daemon, monkeypatch, text):
    long, rid = text * 3000, "x" * 126  # 128 bytes with its quotes
    monkeypatch.setattr(daemon, "current_bundle", lambda wait: None)
    for state in ("failed", "indexing"):
        monkeypatch.setattr(daemon, "readiness_status", lambda: {
            "ready": False, "status": state, "indexing": True, "progress": long, "encoder_mode": "hash", "encoder_reason": long})
        for tool, more in (("atlas_map", {}), ("atlas_changes", {}), ("atlas_open", {"ptr_id": "p_000000000000_0"})):
            found, size = call(daemon, tool, rid=rid, **more)
            assert size <= MAP_BUDGET and (found["error"], found["status"]) == ("index_not_ready", state) and found["progress"]
            assert ("Read the files directly" if state == "failed" else "retry atlas_map") in found["hint"]
    monkeypatch.undo()

    def refuse(*_args):
        raise mcp_living.ToolError("stale_source", source_id=long, reason=long, message=long, hint=long, unopened=[long] * 20)

    for tool in mcp_living.HANDLERS:
        monkeypatch.setitem(mcp_living.HANDLERS, tool, refuse)
    for tool, more in (("atlas_map", {}), ("atlas_changes", {}), ("atlas_open", {"ptr_id": "p_000000000000_0"}),
                       ("atlas_trace", {"kind": "note", "pointers": []})):
        found, size = call(daemon, tool, rid=rid, **more)
        assert size <= MAP_BUDGET and found["error"] == "stale_source" and found["truncated"] and found["reason"].endswith("\u2026")
    monkeypatch.setitem(mcp_living.HANDLERS, "atlas_map", lambda *_: {"hits": [], "gen_cursor": long})
    found, size = call(daemon, "atlas_map", rid=rid)  # whatever a handler returns
    assert size <= MAP_BUDGET and found["error"] == "reply_too_large" and found["hint"]


def test_a_confirmation_needs_what_this_session_opened_in_this_generation(tmp_path):
    put(tmp_path, SHOP)
    with running(tmp_path) as daemon:
        until(lambda: daemon.state == "watching", "it is indexed")

        def pointers():
            hits = call(daemon, "atlas_map", query="refund policy")[0]["hits"]
            return {h["source_id"]: h["spans"][0]["ptr_id"] for h in hits if h["source_id"] in ("policy.md", "guide.md")}

        confirm = lambda session: call(daemon, "atlas_trace", session=session, kind="confirmed", pointers=[*pointers().values()])[0]
        edges, saved = lambda: list(daemon.bundle.traces.coaccess_edges), (tmp_path / ".atlas/traces.v1.json").read_bytes()
        refused = confirm("reader")
        assert (refused["error"], refused["unopened"]) == ("unverified", ["guide.md", "policy.md"]) and "atlas_open" in refused["hint"]
        assert call(daemon, "atlas_open", session="reader", ptr_id=pointers()["policy.md"])[0]["verified"]
        assert confirm("reader")["unopened"] == ["guide.md"]
        assert call(daemon, "atlas_open", session="other", ptr_id=pointers()["guide.md"])[0]["verified"]
        assert confirm("reader")["unopened"] == ["guide.md"] and confirm("other")["unopened"] == ["policy.md"]
        assert not edges() and not daemon.bundle.traces.units and (tmp_path / ".atlas/traces.v1.json").read_bytes() == saved
        assert call(daemon, "atlas_open", session="reader", ptr_id=pointers()["guide.md"])[0]["verified"]
        assert confirm("reader")["status"] == "recorded" and edges() == ["guide.md\0policy.md"]
        before = daemon.bundle.cursor
        put(tmp_path, {"extra.txt": "Gift cards.\n"})
        until(lambda: daemon.bundle.cursor != before, "a new generation is served")
        assert confirm("reader")["unopened"] == ["guide.md", "policy.md"]  # an opening counts for its own generation


def test_model_paths_reach_the_processes_that_run_elsewhere_in_full(tmp_path, monkeypatch):
    assert mcp_living.MODEL_PATHS == (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(embed.BGE_ONNX_ENV, "")
    monkeypatch.setenv(nli_worker.MODEL_DIR_ENV, os.path.join("models", "nli"))
    assert mcp_living.absolute_model_paths() == {nli_worker.MODEL_DIR_ENV: str(tmp_path / "models" / "nli")}
    started = []
    monkeypatch.setattr(mcp_living.subprocess, "Popen", lambda *a, **how: started.append(how["env"]))
    mcp_living._spawn(mcp_living.Place(tmp_path, tmp_path / ".atlas"), ())
    assert started[0][nli_worker.MODEL_DIR_ENV] == str(tmp_path / "models" / "nli")


def test_only_a_verified_opening_counts_as_use(tmp_path):
    put(tmp_path, SHOP)
    with running(tmp_path) as daemon:
        until(lambda: daemon.state == "watching", "it is indexed")
        opened = lambda: list(daemon.bundle.traces._opened.get("reader", ()))
        found, _ = call(daemon, "atlas_map", session="reader", query="refund policy")
        call(daemon, "atlas_map", session="reader", view="conflicts")
        pointer = {h["source_id"]: h["spans"][0]["ptr_id"] for h in found["hits"]}
        assert call(daemon, "atlas_open", session="reader", ptr_id="p_nonsense")[0]["error"] == "invalid_pointer"
        assert opened() == []
        assert call(daemon, "atlas_open", session="reader", ptr_id=pointer["policy.md"])[0]["verified"]
        assert call(daemon, "atlas_open", session="reader", pointer=pointer["policy-2026.md"])[0]["verified"]  # its former name
        assert opened() == ["policy.md", "policy-2026.md"]
        put(tmp_path, {"guide.md": "# Guide\n\nRewritten.\n"})
        assert call(daemon, "atlas_open", session="reader", ptr_id=pointer["guide.md"])[0]["error"] in ("stale_source", "stale_generation")
        assert "guide.md" not in opened()


def test_the_tools_say_where_to_start_and_what_to_do_next(daemon):
    listed = json.loads(_reply_text(LivingSession(daemon, "one"), '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'))["result"]["tools"]
    tools = {t["name"]: t for t in listed}
    assert list(tools) == ["atlas_map", "atlas_open", "atlas_changes", "atlas_trace"]
    assert "START HERE" in tools["atlas_map"]["description"] and 'view="conflicts"' in tools["atlas_map"]["description"]
    told = mcp_living.INSTRUCTIONS + "".join(t["description"] for t in listed)
    for name, argument in re.findall(r"(atlas_\w+)\((\w+)=", told):  # every call it suggests is one it accepts
        assert argument in tools[name]["inputSchema"]["properties"], (name, argument)
    pointer = call(daemon, "atlas_map")[0]["landmarks"][0]["ptr_id"]
    for tool, more in (("atlas_open", {"ptr_id": "nonsense"}), ("atlas_open", {}), ("atlas_map", {"k": "many"}),
                       ("atlas_open", {"ptr_id": "p_000000000000_0"}), ("atlas_trace", {"kind": "guess", "pointers": [pointer]}),
                       ("atlas_trace", {"kind": "note", "pointers": [pointer]})):
        answer = call(daemon, tool, **more)[0]
        assert answer["error"] and answer["hint"]
    for tool in listed:  # short enough to be read
        assert len(re.findall(r"[.!?](?:\s|$)", tool["description"])) <= 2, tool["name"]
    assert tools["atlas_map"]["inputSchema"]["properties"]["modality"]["description"]


def test_a_mistaken_call_is_told_how_to_correct_itself(daemon):
    pointer = call(daemon, "atlas_map")[0]["landmarks"][0]["ptr_id"]
    mistaken = call(daemon, "atlas_changes", since=pointer)[0]
    assert (mistaken["error"], mistaken["argument"]) == ("invalid_arguments", "since") and "gen_cursor" in mistaken["hint"]
    trace = lambda kind, **more: call(daemon, "atlas_trace", kind=kind, pointers=[pointer], **more)[0]
    note, alone, long = trace("note"), trace("conflict", summary="They disagree"), trace("note", summary="long " * 100)
    assert note["error"] == "invalid_summary" and "summary" in note["hint"] and note["detail"] == "a note needs a summary"
    assert alone["error"] == "invalid_unit_count" and "at least 2" in alone["hint"]
    assert long["error"] == "text_too_long" and "300" in long["hint"]
    secret = trace("note", summary="key AKIAIOSFODNN7EXAMPLE")
    assert secret["error"] == "secret_refused" and "detail" not in secret and "AKIA" not in json.dumps(secret)


def test_media_that_was_not_read_is_not_reported_as_absent(daemon):
    b = daemon.bundle
    daemon.bundle = b._replace(coverage={**b.coverage, "media_not_indexed": {"image": 2}})
    for more in ({}, {"query": "architecture diagram"}):
        assert "2 image file(s)" in call(daemon, "atlas_map", modality="image", **more)[0]["hint"]
        assert "media_not_indexed" not in call(daemon, "atlas_map", modality="audio", **more)[0]["hint"]

