"""What an agent reads from the four tools: relations, previews, exact reply sizes, readiness and verified openings.
Replies are measured as the bytes the server writes for a real request line."""
import base64
import contextlib
import copy
import hashlib
import io
import itertools
import json
import os
import re
import sys
import threading
import time
import zipfile
from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from atlas import _moonshine, _open_guard, _scope_open, daemon as daemon_module, embed, mcp_living, media_worker, nli_worker, ram_guard, temporal, visual_open
from atlas.daemon import Daemon
from atlas.mcp_living import CHANGES_BUDGET, MAP_BUDGET, LivingSession, parse_place
from atlas.mcp_orient import _reply_text
from atlas.media_obs import MediaCensus, MediaObservationStore, ocr_backend
from atlas.tests.test_media_worker import SECRET, TEXTURE, glide, movie, picture as written
from atlas.traces import ChangeJournal, Generation, UnitRef, make_ptr_id, video_span
from atlas.worker_sup import WorkerResult

PATIENCE_S = 40.0  # a loaded machine is slow, not wrong
TIGHT = 3500  # bytes: with this little room, what a small folder has to say must already be trimmed
LONG_ID = "\u00e9" * 16 + "x" * 4  # 100 bytes once escaped, before its quotes
SAME_CURSOR = "Retry atlas_changes with the same `since` cursor. The folder check has not completed."
WARMING = "Index is warming in the background; retry atlas_changes in a moment."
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
    place, args = parse_place("daemon", [str(root), "--poll-s", "0.2", "--encoder", "hash", "--nli"], options=True)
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
    assert found["encoder_mode"] == "hash" and not found.keys() & {"encoder_reason", "modality_counts", "watch_state"}
    overview = call(daemon, "atlas_map")[0]  # what a search leaves out while there is nothing to say about it
    assert overview["encoder_reason"] == "chosen explicitly" and overview["watch_state"]["state"] == "watching"
    assert overview["modality_counts"] == {"text": 4, "code": 2}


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
def test_a_conflict_is_trimmed_whole_or_not_at_all(daemon, monkeypatch, quote):
    monkeypatch.setattr(mcp_living, "MAP_BUDGET", TIGHT)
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
            assert size <= TIGHT and found["truncated"] and found["verified"]
            assert found["totals"] == {"verified": 4, "candidates": len(pairs), "conflicts": 3}
            assert all(found["totals"][name] == len(found[name]) + found["omitted"].get(name, 0) for name in found["totals"])
            for item in (*found["verified"], *found["candidates"]):
                assert item["kind"] == "track_changes" or item["src"]["ptr_id"] and item["dst"]["ptr_id"]
            assert all(len(c["pointers"]) == len(pointers) for c in found["conflicts"])
    finally:
        with daemon.fence:
            traces.save(daemon.index)


def test_a_conflict_that_does_not_fit_makes_way_for_those_behind_it(tmp_path, monkeypatch):
    monkeypatch.setattr(mcp_living, "MAP_BUDGET", TIGHT)
    put(tmp_path, {f"{'a-rather-long-folder-name/' * 4}statement-number-{i:02}.md": f"# Statement {i}\n\nIt is {i}.\n" for i in range(20)})
    with running(tmp_path) as daemon:
        until(lambda: daemon.state == "watching" and daemon.bundle, "it is indexed")
        b = daemon.bundle
        units = [int(u) for u in b.pin.active_ids]
        daemon.bundle = with_conflicts(b, ("two disagree", units[:2]), ("all of them disagree", units))  # the newest leads
        everything = mcp_living._recorded(daemon.bundle, {"view": "conflicts", "query": "", "modality": "all"})
        assert [len(c["pointers"]) for c in everything] == [20, 2] and mcp_living._wire_bytes(everything[0]) > TIGHT
        for rid in (1, LONG_ID):
            found, size = call(daemon, "atlas_map", rid=rid, view="conflicts")
            assert size <= TIGHT and found["conflicts"] == everything[1:] and found["truncated"]
            assert found["omitted"] == {"conflicts": 1} and found["totals"]["conflicts"] == 2
        assert all(call(daemon, "atlas_open", ptr_id=p["ptr_id"])[0]["verified"] for p in found["conflicts"][0]["pointers"])
        daemon.bundle = with_conflicts(b, ("two disagree", units[:2]), ("all of them disagree", units), ("so do these", units[2:4]))
        between = call(daemon, "atlas_map", view="conflicts")[0]
        assert [c["summary"] for c in between["conflicts"]] == ["so do these", "two disagree"] and between["omitted"] == {"conflicts": 1}
        daemon.bundle = with_conflicts(b, ("two disagree", units[:2]))
        whole = call(daemon, "atlas_map", view="conflicts")[0]
        assert "omitted" not in whole and "truncated" not in whole
        daemon.bundle = b


def test_verified_agent_reported_and_unverified_conflicts_all_get_a_place(daemon, monkeypatch):
    monkeypatch.setattr(mcp_living, "MAP_BUDGET", TIGHT)
    b = daemon.bundle
    texts = [s for s in SHOP if s.endswith(".md")]
    units = [int(u) for u in b.pin.active_ids if b.pin.pointers[int(u)].source_id in texts]
    quote = "Refunds take seven days. " * 5
    pairs = [(end(b, x, quote=f"{n} {quote}"), end(b, y, quote=f"{n} {quote}")) for n, (x, y) in enumerate(
        (x, y) for x in texts for y in SHOP if x < y and not y.endswith("docx"))]
    daemon.bundle = with_conflicts(with_candidates(b, pairs), *((f"They disagree, part {n}. " + "Look again. " * 20, units) for n in range(8)))
    found, size = call(daemon, "atlas_map", rid=LONG_ID, view="conflicts", k=20)
    assert size <= TIGHT and all(found[name] for name in ("verified", "conflicts", "candidates"))
    assert found["omitted"]["conflicts"] == 8 - len(found["conflicts"])


def test_leads_go_before_anything_verified_when_a_search_is_too_long(tmp_path, monkeypatch):
    monkeypatch.setattr(mcp_living, "MAP_BUDGET", TIGHT)
    names = [f"a-rather-long-folder-name/invoice-{i}.md" for i in range(8)]
    put(tmp_path, {name: f"# Invoice {i}\n\nThis document supersedes {names[i - 1].rpartition('/')[2]}. The invoice of part {i} is due.\n"
                   for i, name in enumerate(names)})
    with running(tmp_path) as daemon:
        until(lambda: daemon.bundle and not daemon.bundle.tensions.needs_reconcile, "its relationships are known")
        b = daemon.bundle
        daemon.bundle = with_candidates(b, [(end(b, x), end(b, y)) for x in names for y in names if x < y])
        found, size = call(daemon, "atlas_map", query="invoice due", k=8)
        relations = [r for h in found["hits"] for r in h.get("relations", ())]
        assert size <= TIGHT and found["truncated"] and any(h.get("more_candidates") for h in found["hits"])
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
def test_a_search_keeps_the_order_of_the_ranking_and_spreads_over_files(daemon, mode):
    """Up to `k` files in the order of their best passage; only the two leading ones may show a second passage."""
    b = daemon.bundle = daemon.bundle._replace(encoder_mode=mode)
    for query in ("fetch_invoice", "refund policy", "zebra", "days", "supplier contract payment"):
        for k in (1, 3, 8):
            ranked = b.backend.orient(query, k=2 * k, hop2_quota=0, max_per_source=2)[0].pointers
            order = list(dict.fromkeys(p.source_id for p in ranked))[:k]
            passages = {s: [make_ptr_id(b.cursor, p.unit_id) for p in ranked if p.source_id == s] for s in order}
            expected = {s: found[:2 if n < 2 else 1] for n, (s, found) in enumerate(passages.items())}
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
        for query, parts in (("sixty", [1]), ("thirty", [0]), ("Lee working", [2]), ("contract", [0, 1, 2]), ("", [0, 1, 2])):
            found = call(daemon, "atlas_map", view="conflicts", query=query)[0]["verified"]  # only what the query is about
            assert sorted(map(own, found), key=lambda c: c["part_idx"]) == [recorded[n] for n in parts]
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


PASS, KEY = "hunter2-Correct-Horse-9", "AKIAIOSFODNN7EXAMPLE"


def runs(*parts):
    """A Word paragraph: ordinary text, and `("ins" or "del", text)` for tracked changes."""
    def one(part):
        op, text = part if isinstance(part, tuple) else ("", part)
        tag = "delText" if op == "del" else "t"
        run = f'<w:r><w:{tag} xml:space="preserve">{text}</w:{tag}></w:r>'
        return f'<w:{op} w:author="Kim" w:date="2026-01-02T00:00:00Z">{run}</w:{op}>' if op else run
    return f"<w:p>{''.join(map(one, parts))}</w:p>"


@pytest.mark.parametrize("split, pieces", [
    (["The vault password: ", ("ins", PASS), " applies."], [PASS]),
    (["The vault password: ", ("del", PASS), ("ins", "changeme")], [PASS]),
    (["The vault password: ", ("del", PASS[:9]), PASS[9:]], [PASS[:9], PASS[9:]]),
    (["Use ", ("ins", KEY[:8]), KEY[8:], " today."], [KEY[:8], KEY[8:]]),
    (["Use ", KEY[:8], ("ins", " or "), ("del", KEY[8:]), " today."], [KEY[:8], KEY[8:]]),
    (["The vault pass", ("ins", "word: "), PASS], [PASS]),
    (["The vault password: ", ("moveFrom", PASS), " applies."], [PASS]),
    (["The vault password: ", ("moveTo", PASS), " applies."], [PASS]),
    (["Use ", KEY[:8], ("moveTo", " or "), ("moveFrom", KEY[8:]), " today."], [KEY[:8], KEY[8:]]),
    (["The vault password: ", ("del", PASS.replace("-", "</w:delText><w:noBreakHyphen/><w:delText>")), " applies."], [PASS, "Correct"]),
], ids=["inserted", "deleted", "half-deleted", "half-inserted", "only-before-the-changes", "name-inserted", "moved-away", "moved-here",
        "only-before-the-move", "deleted-with-hyphens"])
def test_a_credential_split_by_tracked_changes_is_never_told(tmp_path, split, pieces):
    put(tmp_path, {"vault.docx": docx(runs("Vault notes for the northern region.") + runs(*split) + runs(
        "Payment is due in ", ("del", "thirty"), ("ins", "sixty"), " days."))})
    for _ in ("indexed", "read from the saved index"):
        with running(tmp_path) as daemon:
            until(lambda: daemon.bundle and len(daemon.bundle.tensions.edges) > 2 and daemon.state == "watching", "its changes are known")
            told = [call(daemon, "atlas_map", **more)[0] for more in (
                {"view": "conflicts"}, {"view": "conflicts", "query": "vault"}, {"query": "vault password northern payment"}, {})]
            units = {daemon.bundle.pin.pointers[u].locator: make_ptr_id(daemon.bundle.cursor, u) for u in map(
                int, daemon.bundle.pin._generation.source_to_units["vault.docx"])}
            for scope in ("auto", "unit"):
                refused, _ = call(daemon, "atlas_open", ptr_id=units["docx:para=1"], scope=scope)
                assert refused["error"] == "secret_refused" and "track_changes" not in refused and "scope=" not in refused["hint"]
                told.append(refused)
            for piece in pieces:
                assert piece not in json.dumps(told)
            opened, _ = call(daemon, "atlas_open", ptr_id=units["docx:para=2"])  # another paragraph is not affected
            assert [c.get("deleted", c.get("inserted")) for c in opened["track_changes"]] == ["thirty", "sixty"]
            shown = {c[k] for c in told[0]["verified"] for k in ("deleted", "inserted", "moved_from_here", "moved_here") if k in c}
            assert {"thirty", "sixty", "[withheld]"} == shown


def test_a_moved_clause_is_told_at_its_new_place_and_named_at_both(tmp_path):
    clause = "The supplier keeps all data confidential."
    put(tmp_path, {"terms.docx": docx(runs("Part A survives termination.") + runs(("moveFrom", clause)) + runs("Part B ends at termination.")
                                      + runs(("moveTo", clause)))})
    with running(tmp_path) as daemon:
        until(lambda: daemon.bundle and len(daemon.bundle.tensions.edges) == 2 and daemon.state == "watching", "its changes are known")
        units = {daemon.bundle.pin.pointers[u].locator: make_ptr_id(daemon.bundle.cursor, u) for u in map(
            int, daemon.bundle.pin._generation.source_to_units["terms.docx"])}
        assert units.keys() == {"docx:para=0", "docx:para=2", "docx:para=3"}
        opened, _ = call(daemon, "atlas_open", ptr_id=units["docx:para=3"])
        assert opened["text"] == clause and [c["moved_here"] for c in opened["track_changes"]] == [clause]
        told = [v for v in call(daemon, "atlas_map", view="conflicts")[0]["verified"] if v["kind"] == "track_changes"]
        assert [(v["locator"], *(v[k] for k in ("moved_from_here", "moved_here") if k in v)) for v in told] == [
            ("terms.docx#docx:para=1", clause), ("terms.docx#docx:para=3", clause)]


def test_a_passage_that_is_all_secret_is_not_described_by_its_words(daemon):
    b = daemon.bundle
    cue = lambda: " ".join(s.get("cue", "") for h in call(daemon, "atlas_map", query="refund")[0]["hits"] for s in h["spans"])
    daemon.bundle = b._replace(previews={})
    assert "about:" in cue()  # not read yet
    daemon.bundle = b._replace(previews=dict.fromkeys(b.previews, ""))
    assert "about:" not in cue()


def test_changes_of_a_document_that_was_not_judged_yet_are_withheld(daemon):
    daemon.bundle = daemon.bundle._replace(withheld={})
    shown = [v for v in call(daemon, "atlas_map", view="conflicts")[0]["verified"] if v["kind"] == "track_changes"]
    assert [v.get("deleted", v.get("inserted")) for v in shown] == ["[withheld]"] * 2


# --- the size and the identity of a reply ----------------------------------------------------

def test_a_map_reply_with_a_long_id_fits_and_uses_the_room_it_has(tmp_path):
    word = "\u8acb\u6c42\u66f8"  # escaped, six bytes for every character
    assert MAP_BUDGET == 10_000
    put(tmp_path, {f"{word}-folder/{word * 5}-{i:02}.md": f"# {word} {i}\n\ninvoice {word * 30} number {i}\n" for i in range(30)})
    with running(tmp_path) as daemon:
        until(lambda: daemon.state == "watching", "it is indexed")
        sizes = {}
        for rid in (7, LONG_ID, "x" * 126):
            for name, more in (("search", {"query": "invoice number", "k": 20}), ("overview", {"k": 20}),
                               ("bridges", {"query": "invoice number", "k": 20, "include_bridges": True}),
                               ("lost word", {"query": "invoice " + "\u8acb" * 1900})):
                found, sizes[name, rid] = call(daemon, "atlas_map", rid=rid, **more)
                assert sizes[name, rid] <= MAP_BUDGET and (found.get("hits") or found.get("landmarks")), (name, rid)
                assert found["hint"] and (found.get("truncated") or name in ("overview", "lost word"))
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
            assert not daemon.has_saved_index()
            for tool, more in (("atlas_map", {}), ("atlas_open", {"ptr_id": "p_000000000000_0"})):
                began = time.monotonic()
                found, size = call(daemon, tool, rid=LONG_ID, **more)
                assert time.monotonic() - began < 1.5 and size <= MAP_BUDGET
                assert (found["status"], found["ready"], found["encoder_mode"]) == ("indexing", False, "hash")
                assert found["progress"] and "retry atlas_map" in found["hint"]
            for since, limit, hint in (("0" * 32 + ":1:1:" + "0" * 16, 3.0, SAME_CURSOR), ("", 1.5, WARMING)):
                began = time.monotonic()
                found = call(daemon, "atlas_changes", since=since)[0]
                assert time.monotonic() - began < limit and "transitions" not in found
                assert (found["error"], found["status"], found["hint"]) == ("index_not_ready", "indexing", hint)
            go.set()  # and it fails, each time it is tried
            monkeypatch.setattr(mcp_living, "FIRST_INDEX_WAIT_S", 0.0)
            found = until(lambda: (f := call(daemon, "atlas_map")[0])["status"] == "failed" and f, "it says so")
            assert found["progress"] == "not enough free memory" and "failed" in found["hint"] and not found["ready"]
            for since in ("", "0" * 32 + ":1:1:" + "0" * 16):
                told = until(lambda: (f := call(daemon, "atlas_changes", since=since)[0])["status"] == "failed" and f, "changes say so too")
                assert (told["error"], told["progress"], told["hint"]) == ("index_not_ready", found["progress"], found["hint"])
        finally:
            go.set()


def test_a_saved_index_waits_for_startup_sync_and_scales_with_monkeypatched_wait(tmp_path, monkeypatch):
    for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
        monkeypatch.setenv(name, str(tmp_path / "no-model"))
    root = tmp_path / "saved"
    put(root, {"readme.md": "# Shop\n\nOpen daily.\n"})
    with running(root) as daemon:
        until(lambda: daemon.state == "watching" and daemon.bundle is not None, "initial index is saved")
        assert daemon.has_saved_index()
    put(root, {"readme.md": "# Shop\n\nOpen weekdays.\n"})
    real_sync, entered, release = Daemon._sync, threading.Event(), threading.Event()

    def delayed_sync(self, *args):
        entered.set()
        release.wait(1.8)
        return real_sync(self, *args)

    monkeypatch.setattr(Daemon, "_sync", delayed_sync)
    with running(root) as daemon:
        try:
            assert entered.wait(PATIENCE_S) and daemon.bundle is None and daemon.has_saved_index()
            with monkeypatch.context() as fast:
                fast.setattr(mcp_living, "FIRST_INDEX_WAIT_S", 0.05)
                began = time.monotonic()
                warming, _ = call(daemon, "atlas_map", query="weekdays")
                assert time.monotonic() - began < 0.7 and warming["error"] == "index_not_ready"
            began = time.monotonic()
            found, size = call(daemon, "atlas_map", query="weekdays")
            assert time.monotonic() - began < 3.8 and size <= MAP_BUDGET
            assert "error" not in found and found["hits"][0]["source_id"] == "readme.md"
            assert "weekdays" in found["hits"][0]["spans"][0]["preview"]
        finally:
            release.set()


@pytest.mark.parametrize("text", ["\u8acb\u6c42\u66f8", "\U0001f680", "\"\\\n", "plain "], ids=["cjk", "emoji", "escapes", "ascii"])
def test_no_error_is_ever_longer_than_a_map(daemon, monkeypatch, text):
    long, rid = text * 3000, "x" * 126  # 128 bytes with its quotes
    monkeypatch.setattr(daemon, "current_bundle", lambda wait: None)
    for state in ("failed", "indexing", "syncing"):
        monkeypatch.setattr(daemon, "readiness_status", lambda: {
            "ready": False, "status": state, "indexing": True, "progress": long, "encoder_mode": "hash", "encoder_reason": long})
        for tool, more in (("atlas_map", {}), ("atlas_changes", {}), ("atlas_open", {"ptr_id": "p_000000000000_0"})):
            found, size = call(daemon, tool, rid=rid, **more)
            assert size <= MAP_BUDGET and (found["error"], found["status"]) == ("index_not_ready", state) and found["progress"]
            assert ("Read the files directly" if state == "failed" else WARMING if tool == "atlas_changes" else
                    "retry atlas_map") in found["hint"]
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


@pytest.mark.parametrize("how", ["another generation", "being checked", "pointer gone", "pointer swapped", "derived file sha"])
def test_an_opening_is_refused_when_the_index_changes_while_it_is_noted(tmp_path, monkeypatch, how):
    put(tmp_path, SHOP)
    with running(tmp_path) as daemon:
        until(lambda: daemon.state == "watching", "it is indexed")
        [pointer, *_] = pointers_of(daemon, "policy.md")
        assert call(daemon, "atlas_open", ptr_id=pointer)[0]["verified"]
        before, asked = daemon.bundle, []

        def meanwhile(*_args, **_more):  # the writer is busy for as long as the opening waits for it, and publishes
            asked.append(how)
            if how == "another generation":
                put(tmp_path, {"extra.txt": "Gift cards.\n"})
                until(lambda: daemon.bundle.cursor != before.cursor, "a new generation is served")
            elif how == "being checked":
                monkeypatch.setattr(daemon, "current_bundle", lambda _wait: None if len(asked) == 1 else daemon.bundle)
            elif how == "pointer gone":
                gone = SimpleNamespace(active_set=frozenset(), pointers=before.pin.pointers)
                monkeypatch.setattr(daemon, "current_bundle", lambda _wait: daemon.bundle._replace(pin=gone))
            elif how == "derived file sha":
                original = before.pin.pointers[int(pointer.rsplit("_", 1)[1])]
                swapped = SimpleNamespace(**{k: getattr(original, k) for k in original.__dataclass_fields__}, file_sha256="0" * 64)
                changed = SimpleNamespace(active_set=before.pin.active_set,
                                          pointers={**before.pin.pointers, original.unit_id: swapped},
                                          source_obs=before.pin.source_obs)
                monkeypatch.setattr(daemon, "current_bundle", lambda _wait: daemon.bundle._replace(pin=changed))
            else:
                original = before.pin.pointers[int(pointer.rsplit("_", 1)[1])]
                swapped = replace(original, source_id="copy.md", byte_start=original.byte_start + 1,
                                  byte_end=original.byte_end + 1)
                changed = SimpleNamespace(active_set=before.pin.active_set,
                                          pointers={**before.pin.pointers, original.unit_id: swapped},
                                          source_obs={**before.pin.source_obs, "copy.md": before.pin.source_obs[original.source_id]})
                monkeypatch.setattr(daemon, "current_bundle", lambda _wait: daemon.bundle._replace(pin=changed))
            return None

        monkeypatch.setattr(daemon, "buffer_coaccess", meanwhile)
        refused, _ = call(daemon, "atlas_open", ptr_id=pointer)
        assert asked and refused["error"] == "stale_cursor" and "atlas_map" in refused["hint"]
        assert "text" not in refused and "verified" not in refused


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


def test_a_refusal_never_counts_as_use(books, monkeypatch):
    noted = []
    monkeypatch.setattr(type(books), "buffer_coaccess", lambda self, *args: noted.append(args))
    first, *_, last = pointers_of(books, "leaky.py")
    assert call(books, "atlas_open", ptr_id=last)[0]["error"] == "secret_refused" and not noted
    assert call(books, "atlas_open", ptr_id=first)[0]["verified"] and len(noted) == 1
    assert call(books, "atlas_open", ptr_id=first, scope="unit")[0]["verified"] and len(noted) == 2


def test_the_second_passage_of_a_pdf_comes_from_another_page():
    at = lambda sid, n, place=None: SimpleNamespace(source_id=sid, unit_id=n, **({} if place is None else {"locator": place}))
    told = lambda *pointers: {sid: [p.unit_id for p in found] for sid, found in mcp_living._spread(pointers, 8).items()}
    same, other = [at("a.pdf", n, "pdf:page=3") for n in (1, 2)], at("a.pdf", 3, "pdf:page=30")
    assert told(*same) == {"a.pdf": [1]} and told(*same, other, at("a.pdf", 4, "pdf:page=5")) == {"a.pdf": [1, 3]}
    assert told(*(at("b.docx", n, "docx:p=1") for n in (1, 2, 3)), at("c.md", 4), at("c.md", 5)) == {"b.docx": [1, 2], "c.md": [4, 5]}


@pytest.mark.parametrize("files", [{"plan.md": "# Plan\n\nThe capacity of the plant limits every order.\n"}, {}])
def test_one_word_of_a_name_tells_of_a_picture_only_when_no_text_matched(tmp_path, files):
    put(tmp_path, files)
    with running(tmp_path) as daemon:
        b = until(lambda: daemon.bundle, "the folder is indexed")
        census, store = MediaCensus(b.generation), MediaObservationStore(b.generation)
        census.update(b.generation, {f"{name}.png": (hashlib.sha256(name.encode()).hexdigest(), 9) for name in ("capacity", "order-flow", "scan")})
        store.add(census, census.sources["scan.png"], modality="image_ocr", locator="image", extractor_spec="t.v1", text_excerpt="Order backlog")
        daemon.bundle = b._replace(media_census=census, media_obs=store)

        def told(query, **more):
            answer = call(daemon, "atlas_map", query=query, **more)[0]
            return bool(answer.get("hits")), [f["source_id"] for f in answer.get("media", {"found": ()})["found"]]

        text = bool(files)
        assert told("capacity") == (text, [] if text else ["capacity.png"])
        assert told("order") == (text, ["scan.png"] if text else ["scan.png", "order-flow.png"])  # what a picture says still counts
        assert told("capacity", modality="image") == (False, ["capacity.png"])
        assert told("order", modality="image") == (False, ["scan.png", "order-flow.png"])
        assert told("")[1] == ["capacity.png", "order-flow.png", "scan.png"]


def test_how_much_of_a_name_must_match_depends_on_the_words_found_in_text(tmp_path):
    put(tmp_path, {"plan.md": "# Plan\n\nThe capacity of the plant limits every order, and the budget with it.\n"})
    with running(tmp_path) as daemon:
        b = until(lambda: daemon.bundle, "the folder is indexed")
        census = MediaCensus(b.generation)
        census.update(b.generation, {f"{name}.png": (hashlib.sha256(name.encode()).hexdigest(), 9)
                                     for name in ("capacity", "order-flow", "zebra", "attention_spending_budget")})
        daemon.bundle = b._replace(media_census=census, media_obs=MediaObservationStore(b.generation))  # none was read yet

        def told(query):
            answer = call(daemon, "atlas_map", query=query)[0]
            assert answer["hits"] and "text_matched" not in answer  # search by meaning finds the text for any query
            cues = [s.get("cue", "") for h in answer["hits"] for s in h["spans"]]
            return any("matches:" in c for c in cues), [f["source_id"] for f in answer.get("media", {"found": ()})["found"]]

        assert told("which order fits the plant") == told("capacity") == told("capacity capacity") == (True, [])
        assert told("zebra") == (False, ["zebra.png"])
        assert told("attention spending budget") == (True, ["attention_spending_budget.png"])
        assert told("zebra " + " ".join(f"unheard{n}of" for n in range(8))) == (False, ["zebra.png"])  # more than are listed as not found


def test_media_that_was_not_read_is_not_reported_as_absent(daemon):
    b = daemon.bundle
    daemon.bundle = b._replace(coverage={**b.coverage, "media_not_indexed": {"image": 2}})
    for more in ({}, {"query": "architecture diagram"}):
        assert "2 image file(s)" in call(daemon, "atlas_map", modality="image", **more)[0]["hint"]
        assert "media_not_indexed" not in call(daemon, "atlas_map", modality="audio", **more)[0]["hint"]


# --- what is opened, how long files are, and what is held back ------------------------------------

LEDGER = '''"""Books."""
import functools


RATE = 3


@functools.lru_cache
def post(entry,
         rate=RATE):
    """Post one entry."""
    total = entry * rate
    return total


class Ledger:
    def close(self):
        async def drain():
            return 1
        return drain
'''


@pytest.fixture(scope="module")
def books(tmp_path_factory):
    """Files whose passages are smaller than the pieces they belong to, and some with secrets."""
    root = tmp_path_factory.mktemp("books")
    body = "".join(f"    step_{n} = 'the quarterly figure number {n} is added here'\n" for n in range(60))
    prose = "".join(f"Paragraph {n} tells how invoices of region {n} are settled within the quarter.\n\n" for n in range(40))
    put(root, {
        "long.py": f"import os\n\n\n@staticmethod\ndef settle(region):\n{body}    return step_0\n\n\ndef other():\n    return None\n",
        "guide.md": f"# Guide\n\nHello.\n\n## Settling\n\n{prose}## After\n\nBye.\n",
        "leaky.py": f"def connect():\n{body}    password = 'hunter2-Correct-Horse-9'\n    return password\n",
        "contract.docx": CONTRACT, "data.json": '{"a": 1}\n',
        **{f"part-{n:02}.md": f"# Part {n}\n\nThe zebra number {n}.\n" for n in range(14)},
    })
    with running(root) as daemon:
        until(lambda: daemon.bundle and not daemon.bundle.tensions.needs_reconcile, "it is indexed")
        yield daemon


def pointers_of(daemon, sid):
    b = daemon.bundle
    return [make_ptr_id(b.cursor, u) for u in sorted(map(int, b.pin._generation.source_to_units[sid]))]


def test_a_passage_is_opened_with_the_whole_function_or_section_around_it(books):
    raw = (books.root / "long.py").read_bytes()
    pointers = pointers_of(books, "long.py")
    assert len(pointers) > 2
    opened, _ = call(books, "atlas_open", ptr_id=pointers[1], max_chars=16000)
    whole = raw[raw.index(b"@staticmethod"):raw.index(b"\n\ndef other")].decode()
    assert opened["text"] == whole and opened["scope"] == {
        "mode": "auto", "kind": "function", "line_start": 4, "line_end": 66, "complete": True, "fallback_reason": None}
    assert opened.keys() == {
        "gen_cursor", "ptr_id", "source_id", "locator", "unit_locator", "file_sha256", "span_sha256", "unit_span_sha256",
        "returned_span_sha256", "verified", "text", "scope", "returned_span", "truncated", "total_chars", "continuation"}
    span = opened["returned_span"]
    assert raw[span["byte_start"]:span["byte_end"]].decode() == whole and opened["locator"] == "long.py:L4-L66"
    assert opened["returned_span_sha256"] == hashlib.sha256(whole.encode()).hexdigest() != opened["unit_span_sha256"]
    assert not opened["truncated"] and opened["total_chars"] == len(whole) and opened["continuation"] is None

    unit, _ = call(books, "atlas_open", ptr_id=pointers[1], scope="unit")
    assert unit["scope"]["mode"] == unit["scope"]["kind"] == "unit" and len(unit["text"]) < len(whole) and unit["text"] in whole
    assert unit["span_sha256"] == unit["unit_span_sha256"] == unit["returned_span_sha256"] == opened["unit_span_sha256"]
    assert unit["locator"] == unit["unit_locator"] == opened["unit_locator"]

    cut, _ = call(books, "atlas_open", ptr_id=pointers[1], max_chars=len(unit["text"]) + 200)  # the passage is never what is cut off
    assert unit["text"] in cut["text"] and cut["truncated"] and not cut["scope"]["complete"] and cut["total_chars"] == len(whole)
    goes_on = cut["continuation"]
    assert goes_on["next_byte_start"] == cut["returned_span"]["byte_end"] and goes_on["previous_ptr_id"] == pointers[0]
    assert call(books, "atlas_open", ptr_id=goes_on["next_ptr_id"])[0]["verified"]

    text = (books.root / "guide.md").read_text(encoding="utf-8")
    middle = pointers_of(books, "guide.md")[1]
    section, _ = call(books, "atlas_open", ptr_id=middle, max_chars=16000)
    assert section["scope"]["kind"] == "section" and section["text"] == text[text.index("## Settling"):text.index("## After")]
    last = pointers_of(books, "contract.docx")[-1]
    paragraph, _ = call(books, "atlas_open", ptr_id=last)
    assert paragraph["scope"] == {"mode": "auto", "kind": "paragraph", "line_start": 0, "line_end": 0, "complete": True, "fallback_reason": None}
    assert paragraph["returned_span"].keys() == {"locator", "utf8_start", "utf8_end", "extractor_spec_sha256"} and paragraph["track_changes"]
    other, _ = call(books, "atlas_open", ptr_id=pointers_of(books, "data.json")[0])
    assert (other["scope"]["kind"], other["scope"]["complete"], other["scope"]["fallback_reason"]) == ("unit", False, "no_enclosing_scope")
    assert call(books, "atlas_open", ptr_id=last, scope="file")[0]["error"] == "invalid_arguments"


def test_a_secret_beside_the_passage_leaves_the_passage_alone_and_one_in_it_refuses_it(books):
    first, *_ = pointers = pointers_of(books, "leaky.py")
    unit, _ = call(books, "atlas_open", ptr_id=first, scope="unit")
    for limit in (4000, 16000, 50):  # also where the secret would have been cut off
        given, _ = call(books, "atlas_open", ptr_id=first, max_chars=limit)
        assert given["verified"] and given["text"] == unit["text"][:len(given["text"])] and given["truncated"] == (limit == 50)
        assert {**given["scope"], "line_start": 0, "line_end": 0} == {
            "mode": "auto", "kind": "unit", "line_start": 0, "line_end": 0, "complete": False, "fallback_reason": "withheld_neighbor"}
        assert given["total_chars"] == len(unit["text"]) and given["continuation"]["next_ptr_id"] and "hunter2" not in json.dumps(given)
    for scope, limit in itertools.product(("unit", "auto"), (4000, 1)):  # the passage has the secret itself
        refused, _ = call(books, "atlas_open", ptr_id=pointers[-1], scope=scope, max_chars=limit)
        assert refused.keys() <= {"error", "hint", "source_id", "reason"}
        assert refused["error"] == "secret_refused" and "hunter2" not in json.dumps(refused)
        assert refused["hint"] == mcp_living.HINTS["secret_refused"] and "unit" not in json.dumps(refused)
    for more in ({"query": "password connect"}, {"view": "conflicts"}, {}):
        assert "hunter2" not in json.dumps(call(books, "atlas_map", **more)[0])


def test_a_passage_that_cannot_be_opened_by_itself_is_not_given_instead(tmp_path):
    prose = [f"Paragraph {n} tells how invoices of region {n} are settled within the quarter.\n\n".encode() for n in range(40)]
    prose[2] = b"The caf\xe9 of region 2 settles its invoices by hand.\n\n"  # not UTF-8
    prose[30] = b"password = 'hunter2-Correct-Horse-9'\n\n"
    root = tmp_path / "latin"
    put(root, {"guide.md": b"# Guide\n\n" + b"".join(prose)})
    with running(root) as daemon:
        until(lambda: daemon.current_bundle(0.1), "it is indexed")
        raw, pin = (root / "guide.md").read_bytes(), daemon.bundle.pin
        spans = {ptr_id: raw[p.byte_start:p.byte_end] for ptr_id in pointers_of(daemon, "guide.md")
                 for p in [pin.pointers[int(ptr_id.rpartition("_")[2])]]}
        [broken] = [ptr_id for ptr_id, span in spans.items() if b"\xe9" in span and b"hunter2" not in span]
        sound = next(ptr_id for ptr_id, span in spans.items() if b"\xe9" not in span and b"hunter2" not in span)
        told = call(daemon, "atlas_open", ptr_id=broken)[0]
        assert told["error"] == "secret_refused" and told["hint"] == mcp_living.HINTS["secret_refused"] and "unit" not in json.dumps(told)
        assert call(daemon, "atlas_open", ptr_id=broken, scope="unit")[0]["error"] == "non_utf8_span"
        told = call(daemon, "atlas_open", ptr_id=sound)[0]
        assert told["verified"] and told["scope"]["fallback_reason"] == "withheld_neighbor"
        assert told["text"] == call(daemon, "atlas_open", ptr_id=sound, scope="unit")[0]["text"]


@pytest.mark.parametrize("delivery_finds_it", [True, False])
@pytest.mark.parametrize("card", ["4111 1111\n1111 1111", "3782 822463\n10005", "3782-822463\n10005", "4111/11.11.11/1111-1118"])
def test_a_passage_with_a_card_is_never_given_instead_of_what_is_around_it(tmp_path, monkeypatch, card, delivery_finds_it):
    if not delivery_finds_it:  # then the guard of the index alone keeps it back
        scan = _open_guard._scan_secret_char_intervals
        monkeypatch.setattr(_open_guard, "_scan_secret_char_intervals", lambda text, sid: tuple(
            (a, b) for a, b in scan(text, sid) if not re.fullmatch(r"[0-9\s/.-]+", text[a:b])))
    prose = [f"Paragraph {n} tells how invoices of region {n} are settled within the quarter.\n\n" for n in range(40)]
    prose[2], prose[30] = f"Paid with {card} on Monday.\n\n", "password = 'hunter2-Correct-Horse-9'\n\n"
    root = tmp_path / "paid"
    put(root, {"guide.md": "# Guide\n\n" + "".join(prose)})
    mcp_living._judged.cache_clear()
    with running(root) as daemon:
        until(lambda: daemon.current_bundle(0.1), "it is indexed")
        raw, pin = (root / "guide.md").read_bytes(), daemon.bundle.pin
        spans = {ptr_id: raw[p.byte_start:p.byte_end].decode() for ptr_id in pointers_of(daemon, "guide.md")
                 for p in [pin.pointers[int(ptr_id.rpartition("_")[2])]]}
        [paid] = [ptr_id for ptr_id, span in spans.items() if "Paid with" in span]
        for limit in (16000, 40, 1):
            told = call(daemon, "atlas_open", ptr_id=paid, max_chars=limit)[0]
            assert told["error"] == "secret_refused" and "text" not in told and not re.search(r"1111|822463|10005", json.dumps(told))
        assert "Paid with" not in json.dumps([told := call(daemon, "atlas_open", ptr_id=ptr_id)[0] for ptr_id, span in spans.items() if ptr_id != paid])
        sound = next(ptr_id for ptr_id, span in spans.items() if "Paid" not in span and "hunter2" not in span)
        assert call(daemon, "atlas_open", ptr_id=sound)[0]["scope"]["fallback_reason"] == "withheld_neighbor"
    mcp_living._judged.cache_clear()


@pytest.mark.parametrize("delivery_finds_it", [True, False])
@pytest.mark.parametrize("left, right", [("Kim,paid,41111111", "11111111,on,time"), ("Kim paid 41111111", "11111111 on time"), ("Kim paid 411111", "1111111111 on time")])
def test_neither_passage_with_a_half_of_a_card_is_given_instead_of_what_is_around_it(tmp_path, monkeypatch, left, right, delivery_finds_it):
    from atlas.chunk import chunk_bytes

    if not delivery_finds_it:  # then only what is near the passage tells
        monkeypatch.setattr(_open_guard, "_wrapped_pan_intervals", lambda text: [])
    lines = [f"Line {n} tells how the invoices of region {n} are settled in time" for n in range(60)]
    plain = ("\n".join(lines) + "\n").encode()
    at = plain[:chunk_bytes("guide.md", plain)[0].byte_end].count(b"\n")  # so many lines are in the first passage
    lines[at - 1], lines[at] = left.rjust(len(lines[at - 1]), "."), right.ljust(len(lines[at]), ".")
    lines[-1] = "password = 'hunter2-Correct-Horse-9'"
    root = tmp_path / "halves"
    put(root, {"guide.md": "\n".join(lines) + "\n"})
    mcp_living._judged.cache_clear()
    with running(root) as daemon:
        until(lambda: daemon.state == "watching" and len(daemon.bundle.previews) == len(daemon.bundle.pin.active_ids), "it is indexed")
        raw, pin = (root / "guide.md").read_bytes(), daemon.bundle.pin
        units = {ptr_id: pin.pointers[int(ptr_id.rpartition("_")[2])] for ptr_id in pointers_of(daemon, "guide.md")}
        first, second, *others = sorted(units, key=lambda ptr_id: units[ptr_id].byte_start)
        assert raw[:units[first].byte_end].decode().endswith(left + "\n") and raw[units[second].byte_start:].decode().startswith(right)
        assert not {int(ptr_id.rpartition("_")[2]) for ptr_id in (first, second)} & daemon.bundle.clean_units
        for ptr_id, limit in itertools.product((first, second), (16000, 40, 1)):
            told = call(daemon, "atlas_open", ptr_id=ptr_id, max_chars=limit)[0]
            assert told["error"] == "secret_refused" and "text" not in told and "1111" not in json.dumps(told)
        given = [call(daemon, "atlas_open", ptr_id=ptr_id)[0] for ptr_id in others]
        assert given[0]["verified"] and given[0]["scope"]["fallback_reason"] == "withheld_neighbor" and given[-1]["error"] == "secret_refused"
        assert "1111" not in json.dumps([given, call(daemon, "atlas_map", query="Kim paid on time")[0]])
    mcp_living._judged.cache_clear()


@pytest.mark.parametrize("inside, kind, first, last", [
    ("RATE = 3", None, 5, 5), ("total = entry", "function", 8, 13), ("rate=RATE", "function", 8, 13), ("lru_cache\n", "function", 8, 13),
    ("return 1", "function", 18, 19), ("return drain", "function", 17, 20), ("class Ledger", "class", 16, 20)])
def test_the_smallest_definition_is_found_by_its_tokens(inside, kind, first, last):
    for text in (LEDGER, LEDGER.replace("\n", "\r\n"), "\ufeff" + LEDGER):
        raw, inner = text.encode(), inside.replace("\n", "\r\n") if "\r\n" in text else inside
        start = raw.index(inner.encode())
        found = _scope_open.resolve_scope(raw, start, start + len(inner.encode()), "python")
        assert (found.kind, found.complete, found.fallback_reason) == ((kind, True, None) if kind else ("unit", False, "no_enclosing_scope"))
        if kind:
            assert _scope_open.line_range(raw, found.start, found.end) == (first, last)


SIBLINGS = """class Till:
    \'\'\'Counts money.\'\'\'
    limit = 3

    def open(self):
        return 1

    @property
    def total(self):
        def add(a, b):
            return a + b
        return add(1, 2)

    class Drawer:
        def pull(self):
            return 5

        def push(self):
            return 6
"""


@pytest.mark.parametrize("first, last, found", [
    ("return 1", "@property", None), ("def open", "return add(1, 2)", None), ("return add", "def pull", None),
    ("return 5", "def push", None), ("limit = 3", "def total", None), ("class Till", "def total", None),
    ("class Till", "limit = 3", "class"), ("limit = 3", "limit = 3", "class"), ("limit = 3", "def open", "class"),
    ("class Till", "return 6", "class"), ("class Drawer", "return 5", "class"), ("def add", "return add", "function")])
def test_a_class_is_not_the_scope_of_a_passage_that_straddles_its_methods(first, last, found):
    raw = SIBLINGS.encode()
    start, end = raw.index(first.encode()), raw.index(last.encode()) + len(last)
    scope = _scope_open.resolve_scope(raw, start, end, "python")
    assert scope[3:] == ((True, None) if found else (False, "no_enclosing_scope")) and scope.kind == (found or "unit")
    if not found:
        assert (scope.start, scope.end) == (start, end)


def test_a_straddling_function_local_class_never_falls_back_to_the_outer_function():
    raw = b"def outer():\n    class Local:\n        def first(self):\n            return 1\n\n        def second(self):\n            return 2\n"
    start, end = raw.index(b"return 1"), raw.index(b"return 2") + len(b"return 2")
    assert _scope_open.resolve_scope(raw, start, end, "python") == ("unit", start, end, False, "no_enclosing_scope")


@pytest.mark.parametrize("bad", ["x = $", "x = a ? b", "x = !a", "x = (1]", "x = 1)", "x = 'abc", "x = 1__0"])
def test_python_that_does_not_tokenize_to_its_end_has_no_whole_scope(bad):
    for text in (f"def f():\n    {bad}\n    return 1\n", f"def f():\n    return 1\n\n\n{bad}\n", f"{bad}\n\n\ndef f():\n    return 1\n"):
        at = text.index("return 1")
        assert _scope_open.resolve_scope(text.encode(), at, at + 8, "python") == ("unit", at, at + 8, False, "parse_error")
    fine = 'def f(a):\n    return f"{a!r:>{10}} {{}} $?!"\n'
    assert _scope_open.resolve_scope(fine.encode(), 14, 20, "python").complete


def test_a_character_that_starts_no_token_ends_the_reading(monkeypatch):
    """How older tokenizers report it; newer ones call it an operator or raise."""
    real = _scope_open.tokenize.generate_tokens

    def reported(readline):
        for token in real(readline):
            yield token._replace(type=_scope_open.tokenize.ERRORTOKEN) if token.string == "$" else token

    monkeypatch.setattr(_scope_open.tokenize, "generate_tokens", reported)
    assert _scope_open.resolve_scope(b"def f():\n    x = $\n", 0, 5, "python")[3:] == (False, "parse_error")


def test_what_has_no_scope_says_why_and_is_the_passage(monkeypatch):
    two = LEDGER.encode()
    a, b = two.index(b"total = entry"), two.index(b"def close")
    resolve = lambda raw, start, end, how="python": _scope_open.resolve_scope(raw, start, end, how)
    assert resolve(two, a, b) == ("unit", a, b, False, "no_enclosing_scope")  # from one definition into the next
    assert resolve(b"def f(:\n  '''never closed\n", 0, 5)[3:] == (False, "parse_error")
    assert resolve(b"def f():\n    return '\xff'\n", 0, 5)[3:] == (False, "parse_error")
    assert resolve(b"def f():\n    return '" + b"x" * _scope_open.MAX_LINE_BYTES + b"'\n", 0, 5)[3:] == (False, "size_limit")
    assert resolve(b"def f():\n    return 1\n" + b"#\n" * (_scope_open.MAX_PY_BYTES // 2), 0, 5)[3:] == (False, "size_limit")
    assert resolve(b"def f():\n    return [" + b"1," * _scope_open.MAX_TOKENS + b"]\n", 0, 5)[3:] == (False, "size_limit")
    with monkeypatch.context() as patch:
        patch.setattr(_scope_open, "MAX_SCOPE_WORK_S", -1.0)  # already over, however fast the machine is
        patch.setattr(_scope_open, "MAX_TOKENS", 10**9)
        many, began = b"def f():\n" + b"    a = 1; b = 2; c = 3\n" * 9000, time.perf_counter()
        assert resolve(many, 0, 5) == ("unit", 0, 5, False, "timeout") and time.perf_counter() - began < 1.0
    fenced = b"# One\n\ntext\n\n```\n# not a heading\n\nmore\n```\n\nend\n\n# Two\n"
    at = fenced.index(b"more")
    assert fenced[slice(*resolve(fenced, at, at + 4, "prose")[1:3])] == fenced[:fenced.index(b"# Two")]


def test_a_search_says_how_long_files_are_without_reading_them(books, monkeypatch):
    for module, name in ((mcp_living.atlas.chunk, "_read_scanned_file"), (daemon_module, "_open_without_blocking")):
        monkeypatch.setattr(module, name, lambda *a, **k: pytest.fail("a map read a file"))
    hits = call(books, "atlas_map", query="zebra number", k=14)[0]["hits"]
    assert len(hits) > 10 and [h.get("lines") for h in hits] == [3] * 10 + [None] * (len(hits) - 10)
    assert all("lines" in h for h in hits[:10]) and not any("lines" in h for h in hits[10:])
    [long, *_] = call(books, "atlas_map", query="quarterly figure settle region")[0]["hits"]
    assert long["source_id"] == "long.py" and long["lines"] == 70
    [contract] = [h for h in call(books, "atlas_map", query="supplier contract northern")[0]["hits"] if h["source_id"] == "contract.docx"]
    assert contract["lines"] is None  # it has none
    b = books.bundle
    try:
        books.bundle = b._replace(line_counts={("long.py", "0" * 64): 5})  # counted in other bytes
        assert call(books, "atlas_map", query="quarterly figure settle region")[0]["hits"][0]["lines"] is None
    finally:
        books.bundle = b


def test_conflicts_that_the_query_is_not_about_are_left_out_of_every_list(daemon):
    b = daemon.bundle
    units = {b.pin.pointers[int(u)].source_id: int(u) for u in b.pin.active_ids}
    daemon.bundle = with_conflicts(with_candidates(b, [(end(b, "policy.md", quote="thirty days"), end(b, "guide.md", quote="the rules"))]),
                                   ("Two texts disagree about shipping", [units["policy.md"], units["guide.md"]]))
    lists = ("verified", "conflicts", "candidates")
    everything = call(daemon, "atlas_map", view="conflicts")[0]
    assert all(everything[name] for name in lists)
    nothing = call(daemon, "atlas_map", view="conflicts", query="photosynthesis chlorophyll")[0]
    assert [nothing[name] for name in lists] == [[], [], []] and set(nothing["totals"].values()) == {0}
    assert "No known conflict matches" in nothing["hint"] and "omitted" not in nothing and "truncated" not in nothing
    shipping = call(daemon, "atlas_map", view="conflicts", query="shipping")[0]
    assert [len(shipping[name]) for name in lists] == [0, 1, 0] and shipping["totals"] == {"verified": 0, "conflicts": 1, "candidates": 0}
    assert "Open both sides" in shipping["hint"]


LEGAL = {
    "lease.md": "# Office lease\n\nThe tenant pays rent monthly. The governing law is that of Ontario.\n",
    "supply.md": "# Supply agreement\n\nThe supplier delivers steel within ten days. Liability is capped at one million.\n",
    "board.md": "# Board minutes\n\nThe directors approved the annual budget and the dividend.\n",
}
NONE_AT_ALL = ("No verified conflicts, recorded conflict traces or candidate leads are currently available. This does not establish "
               "agreement.")
NONE_MATCHES = "No known conflict matches these filters. Other conflicts may exist."
OPEN_BOTH = "Open both sides with atlas_open(ptr_id=...) before you report a conflict."
LOST_TERMS = " `terms_found_nowhere` lists missing lexical terms. Other terms or semantic similarity can still produce hits."


@pytest.fixture(scope="module")
def legal(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
            patch.setenv(name, str(tmp_path_factory.mktemp("no-model") / "none"))
        root = tmp_path_factory.mktemp("legal")
        put(root, LEGAL)
        with running(root) as daemon:
            until(lambda: daemon.bundle and not daemon.bundle.tensions.needs_reconcile, "its relationships are known")
            yield daemon


def test_no_conflicts_are_told_as_what_they_are(legal, monkeypatch):
    b = legal.bundle
    units = [int(u) for u in b.pin.active_ids][:2]
    ask = lambda **more: call(legal, "atlas_map", view="conflicts", **more)[0]
    pending = copy.deepcopy(b.tensions)
    pending.needs_reconcile = True
    unread, off = " Not every file has been searched for relationships yet.", " NLI scoring is disabled."
    lead = with_candidates(b, [(end(b, "lease.md"), end(b, "supply.md"))])
    try:
        for nli in (True, False):
            for store, scan in ((b.tensions, ""), (pending, unread)):
                legal.bundle = b._replace(nli_enabled=nli, tensions=store)
                for more, hint in (({}, NONE_AT_ALL), ({"query": "conflicts"}, NONE_AT_ALL), ({"query": "governing law"}, NONE_MATCHES),
                                   ({"modality": "pdf"}, NONE_MATCHES)):
                    found = ask(**more)
                    assert found["hint"] == hint + scan + ("" if nli else off) and set(found["totals"].values()) == {0}
                    assert found.get("scan_pending", False) == bool(scan)
        pending_lead = copy.deepcopy(lead.tensions)
        pending_lead.needs_reconcile = True
        for bundle_lead, scan in ((lead._replace(nli_enabled=True), ""), (lead._replace(nli_enabled=True, tensions=pending_lead), unread)):
            legal.bundle = bundle_lead
            assert ask()["hint"] == OPEN_BOTH + scan and sum(ask()["totals"].values()) == 1
            assert ask(query="photosynthesis")["hint"] == NONE_MATCHES + scan
        recorded = with_conflicts(b, ("The caps differ", units))
        for nli in (True, False):
            for store, scan in ((b.tensions, ""), (pending, unread)):
                notes = scan + ("" if nli else off)
                legal.bundle = recorded._replace(nli_enabled=nli, tensions=store)
                assert ask()["hint"] == OPEN_BOTH + notes and sum(ask()["totals"].values()) == 1
                assert ask(query="photosynthesis")["hint"] == NONE_MATCHES + notes
        flooded_bundle = with_conflicts(
            b, *((f"Disagreement {n}: " + "liability cap clause differs across drafts. " * 5, units) for n in range(40))
        )._replace(nli_enabled=False, tensions=pending)
        legal.bundle = flooded_bundle
        for rid in (LONG_ID, "x" * 126):
            flooded, flooded_size = call(legal, "atlas_map", rid=rid, view="conflicts", k=20)
            assert "error" not in flooded and 9_000 < flooded_size <= MAP_BUDGET
            assert flooded["truncated"] is True and flooded["totals"]["conflicts"] == 40 and flooded["conflicts"]
            assert flooded["scan_pending"] is True and flooded["hint"] == OPEN_BOTH + unread + off
        legal.bundle = lead._replace(nli_enabled=False)  # leads that are kept, but not told now
        assert ask()["hint"] == NONE_AT_ALL + off
        full, size = call(legal, "atlas_map", view="conflicts")
        monkeypatch.setattr(mcp_living, "MAP_BUDGET", size - 1)  # the longer hint never makes a reply too large
        tight, size = call(legal, "atlas_map", view="conflicts")
        assert size <= mcp_living.MAP_BUDGET and tight["hint"] == full["hint"] and tight["totals"] == full["totals"]
    finally:
        legal.bundle = b


def test_words_found_nowhere_are_explained_beside_hits(legal, monkeypatch):
    ask = lambda query: call(legal, "atlas_map", query=query)
    found, size = ask("governing law usufruct")
    assert found["hits"][0]["source_id"] == "lease.md" and found["terms_found_nowhere"] == ["usufruct"] and size <= MAP_BUDGET
    assert found["hint"].endswith(LOST_TERMS) and "text_matched" not in found
    assert LOST_TERMS not in ask("governing law")[0]["hint"]
    search = mcp_living._search
    monkeypatch.setattr(mcp_living, "_search", lambda *a: {**search(*a), "hits": []})
    assert LOST_TERMS not in ask("governing law usufruct")[0]["hint"]


def test_a_crowded_reply_still_explains_the_words_found_nowhere(tmp_path, monkeypatch):
    put(tmp_path, {f"agreements/{n:02}-supplier.md": f"# Agreement {n}\n\nThe supplier delivers {n} tons of steel within ten days.\n"
                   for n in range(24)})
    search, pad = mcp_living._search, 0

    def padded(*args):
        found = search(*args)
        found["hits"][0]["spans"][0]["preview"] += "x" * pad  # the last thing to be cut
        return found

    monkeypatch.setattr(mcp_living, "_search", padded)
    with running(tmp_path) as daemon:
        until(lambda: daemon.bundle and not daemon.bundle.tensions.needs_reconcile, "its relationships are known")
        ask = lambda: call(daemon, "atlas_map", query="supplier steel usufruct", k=20)
        whole, size = ask()
        plain = size - len(LOST_TERMS)
        assert plain < 9_800 and "truncated" not in whole and len(whole["hits"]) == 20
        for wanted in (9_880, MAP_BUDGET - len(LOST_TERMS), MAP_BUDGET - len(LOST_TERMS) + 1, 9_973, MAP_BUDGET, MAP_BUDGET + 500):
            pad = wanted - plain  # how long the reply would be without the explanation
            found, size = ask()
            assert LOST_TERMS in found["hint"] and found["terms_found_nowhere"] == ["usufruct"] and 9_700 < size <= MAP_BUDGET
            assert len(found["hits"]) == 20 and found.get("truncated", False) == (wanted > MAP_BUDGET - len(LOST_TERMS))
        for _ in mcp_living._shed(found):  # a word that is not told any more is not explained either, and no hit is lost to that
            assert (LOST_TERMS in found["hint"]) == ("terms_found_nowhere" in found) and (found["hits"] or "terms_found_nowhere" not in found)
        assert LOST_TERMS not in found["hint"] and not found["hits"]


def test_a_conflict_that_shares_only_a_year_with_the_query_is_left_out(daemon):
    b = daemon.bundle
    units = {b.pin.pointers[int(u)].source_id: int(u) for u in b.pin.active_ids}
    pair = [units["policy.md"], units["guide.md"]]
    daemon.bundle = with_conflicts(
        with_candidates(b, [(end(b, "policy.md", quote="Unrelated advisory of 2026"), end(b, "guide.md", quote="The rules"))]),
        ("Address change circular 2026-010 disagrees", pair), ("Unrelated money laundering advisory issued in 2026", pair))
    ask = lambda query: call(daemon, "atlas_map", view="conflicts", query=query)[0]
    summaries = lambda query: {c["summary"].split()[0] for c in ask(query)["conflicts"]}
    mixed = ask("Address Change SR-ADR Branch Circular 2026-010")
    assert [c["summary"].split()[0] for c in mixed["conflicts"]] == ["Address"] and not mixed["candidates"]
    assert mixed["totals"] == {"verified": 0, "conflicts": 1, "candidates": 0}
    assert summaries("2026") == summaries("") == summaries("advisory circular 2026") == {"Address", "Unrelated"}
    assert ask("2026")["candidates"] and summaries("1999 2026") == {"Address", "Unrelated"}  # nothing but years was asked for
    assert not summaries("photosynthesis 2026")
    # Notes are ordered by the query and never left out, and a search of text knows nothing of the rule.
    assert call(daemon, "atlas_map", query="refund 2026")[0]["hits"]


def test_a_conflict_is_found_by_what_it_says_and_never_by_what_it_is_called(daemon):
    b = daemon.bundle
    units = {b.pin.pointers[int(u)].source_id: int(u) for u in b.pin.active_ids}
    pair = [units["policy.md"], units["guide.md"]]
    lists = ("verified", "conflicts", "candidates")
    daemon.bundle = with_conflicts(
        with_candidates(b, [(end(b, "policy.md", quote="thirty days"), end(b, "guide.md", quote="\u8fd4\u91d1\u306f\u4e03\u65e5"))]),
        ("Two texts disagree about shipping", pair), ("\u8fd4\u91d1\u306e\u671f\u9650\u304c\u9055\u3046", pair),
        ("\u0421\u0440\u043e\u043a\u0438 \u0432\u043e\u0437\u0432\u0440\u0430\u0442\u0430", pair),
        ("\u0927\u0928 \u0935\u093e\u092a\u0938\u0940 \u0915\u0940 \u0905\u0935\u0927\u093f", pair), ("The word conflict itself", pair))
    ask = lambda query: call(daemon, "atlas_map", view="conflicts", query=query)[0]
    assert all(ask("")["totals"].values())
    for query in ("contradiction", "conflicts nli", "verified candidate", "explicit supersession", "ooxml ast witness", "Kim"):
        found = ask(query)
        assert [found[name] for name in lists] == [[], [], []] and not any(found["totals"].values()), query
    found = ask("conflict")
    assert found["totals"] == {"verified": 0, "conflicts": 1, "candidates": 0}
    assert [c["summary"] for c in found["conflicts"]] == ["The word conflict itself"]
    for query, summaries, leads in (
            ("\u8fd4\u91d1", 1, 1), ("\u0412\u041e\u0417\u0412\u0420\u0410\u0422\u0410", 1, 0), ("\u0935\u093e\u092a\u0938\u0940", 1, 0),
            ("\u0928", 0, 0), ("shipping", 1, 0), ("thirty", 0, 1)):
        assert (len(ask(query)["conflicts"]), len(ask(query)["candidates"])) == (summaries, leads), query


def test_bridges_come_only_when_asked_for_and_only_in_a_folder_of_modest_size(books, monkeypatch):
    ask = lambda **more: call(books, "atlas_map", query="invoices settled within the quarter", **more)
    assert not ask()[0].keys() & {"bridges", "bridges_skipped"}
    found, size = ask(include_bridges=True, k=5)
    assert found["bridges"] and "bridges_skipped" not in found and size <= MAP_BUDGET
    assert max(len(h["spans"]) for h in found["hits"]) == 1
    monkeypatch.setattr(mcp_living, "MAX_BRIDGE_UNITS", 1)
    skipped = ask(include_bridges=True)[0]
    assert skipped["bridges_skipped"] == "corpus_too_large" and "bridges" not in skipped and skipped["hits"]
    monkeypatch.undo()
    assert mcp_living.MAX_BRIDGE_UNITS == 20_000
    monkeypatch.setattr(mcp_living, "MAP_BUDGET", TIGHT)  # room is kept for a few of them
    tight, size = ask(include_bridges=True, k=14)
    assert size <= TIGHT and tight["truncated"] and tight["bridges"] and tight["hits"]


# --- parts of videos ---
RATE = 10  # pictures a second


def film(path):
    """Forty seconds, grey and still but for one thing that moves on the left from 5 s, one on the right from 15 s, color that comes and
    goes from 24 s, and another scene from 35 s. There is sound throughout."""
    grey = np.repeat(TEXTURE[:, :256].mean(axis=2, keepdims=True), 3, axis=2)
    tint, out = np.array([230.0, 30.0, 40.0]), []
    for i in range(40 * RATE):
        at, picture = i / RATE, grey.copy()
        if 24 <= at < 32:
            much = min(1.0, (at - 24) / 2, (32 - at) / 2)
            picture = picture * (1 - much) + picture / 128 * tint * much
        if at >= 35:
            picture = 255 - grey[::-1, ::-1] * 0.5
        for begin, x in ((5, 16), (15, 192)):
            if begin <= at < begin + 5:
                picture[64:112, x + 12 * (i % 3):x + 12 * (i % 3) + 24] = 250
        out.append(np.clip(picture, 0, 255).astype(np.uint8))
    return movie(path, out, rate=RATE, sound=np.concatenate([glide(200, 400, 1.0)] * 40))


def badge(path):
    """Twelve seconds in which a password can be read from 4 s to 8 s."""
    still = lambda *lines: np.asarray(written(*lines).resize((640, 360)))
    plain, secret = still("Weekly planning", "Agenda", "Budget", "Hiring"), still("Weekly planning", f"password: {SECRET}", "Budget", "Hiring")
    return movie(path, [secret if 4 <= i / RATE < 8 else plain for i in range(12 * RATE)], rate=RATE)


@pytest.fixture(scope="module")
def films(tmp_path_factory):
    """A served folder with two videos that were measured by the real worker; a stand-in heard what was said."""
    pytest.importorskip("av")
    with pytest.MonkeyPatch.context() as patch:
        workers, root = tmp_path_factory.mktemp("workers"), tmp_path_factory.mktemp("films")
        put(workers, {"speaking_video.py": """
import types
from atlas import _moonshine, media_worker
_moonshine.find_model = lambda: ("ready", ".")
_moonshine.load = lambda folder: types.SimpleNamespace(transcribe=lambda sound, deadline: "welcome to the harbour")
raise SystemExit(media_worker.main())
"""})
        patch.setenv("PYTHONPATH", str(workers))
        for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
            patch.setenv(name, str(workers / "none"))
        patch.setattr(_moonshine, "find_model", lambda: ("ready", None))
        patch.setattr(daemon_module, "MEDIA_MODULE", "speaking_video")
        put(root, {"notes.md": "# Notes\n\nThe color of the harbour gate is red, and the scene there moves visitors.\n",
                   "plan.md": "# Plan\n\nThe colors of the new brand are vivid.\n"})
        film(root / "tour.mp4"), badge(root / "badge.mp4")
        with running(root) as daemon:
            def done():
                b, spec = daemon.bundle, temporal.temporal_spec()
                states = b and [b.media_obs.video_temporal_state(s, spec) for s in b.media_census.sources.values()]
                return b and len(states) == 2 and all(s and s["complete"] and s["stt_complete"] in (True, s["audio_stream"] is not None) for s in states)
            patch.setattr(sys.modules[__name__], "PATIENCE_S", 100.0)
            until(done, "both videos are measured")
            until(lambda: not daemon.shards_due and daemon.media_job is None and not daemon._worker_sup.is_slot_occupied(), "their measurements are joined")
            yield daemon


def moments(daemon, query, **more):
    answer, size = call(daemon, "atlas_map", query=query, **more)
    assert size <= MAP_BUDGET
    return [m for m in answer.get("media", {}).get("found", ()) if "signals" in m], answer


overlap = lambda m, a, b: min(m["end_ms"], b) - max(m["start_ms"], a) > 0


def test_a_question_about_what_moves_or_changes_leads_to_the_parts_of_a_video_where_it_was_measured(films):
    for query, start, end, word in (("movement on the left side", 5000, 10_000, "left"), ("movement on the right side", 15_000, 20_000, "right"),
                                    ("vivid saturated colors", 24_000, 32_000, "satur"), ("scene transition", 33_000, 37_000, "scene transition")):
        found, answer = moments(films, query, modality="video")
        best = next(m for m in found if m["source_id"] == "tour.mp4")
        assert overlap(best, start, end), (query, best)
        assert best["signals"] and any(word in s.lower() for s in best["signals"]), (query, best["signals"])
        assert best["ptr_id"].endswith(f"#video:t={best['start_ms']}..{best['end_ms']}") and best["end_ms"] - best["start_ms"] <= 15_000
        assert best["modality"] == "video" and best["trust_tier"] == "derived_untrusted" and best["open_hint"] == "render=true"
        assert best["refinement"] in ("complete", "coarse", "unavailable", "pending") and 0 < best["coverage"] <= 1 and type(best["baseline_ms"]) is list
        assert not any(overlap(m, 0, 4000) for m in found if m["source_id"] == "tour.mp4"), (query, found)  # nothing happens there
        for a, b in itertools.combinations([m for m in found if m["source_id"] == "tour.mp4"], 2):  # not the same moment twice
            assert not overlap(a, b["start_ms"], b["end_ms"])
        assert not re.search(r"nervous|anxi|defensive|emotion|lying|angry", json.dumps(found).lower())
    found, answer = moments(films, "does he get defensive or nervous", modality="video")
    assert found and "do not show what anybody felt" in answer["media"]["note"]
    for other in ("audio", "text"):  # nothing of a video, which is no error
        found, answer = moments(films, "movement", modality=other)
        assert not found and "error" not in answer, other


def test_videos_that_do_not_fit_into_one_search_are_told_of(films, monkeypatch):
    found, answer = moments(films, "movement", modality="video")
    assert {m["source_id"] for m in found} >= {"tour.mp4"} and "Not all" not in answer["media"].get("note", "")
    monkeypatch.setattr(mcp_living, "MAX_SEARCHED_ROWS", 20)  # one has 12 seconds, the other 40
    found, answer = moments(films, "movement", modality="video")
    assert "tour.mp4" not in {m["source_id"] for m in found} and "1 video did not fit" in answer["media"]["note"]


def test_what_was_said_in_a_video_is_found_with_pointers_that_can_be_shown(films):
    answer, _ = call(films, "atlas_map", query="welcome harbour", modality="video")
    said = [m for m in answer["media"]["found"] if m.get("kind") == "video_transcript"]
    assert said and "welcome to the harbour" in said[0]["text"]
    longer = [m for m in said if "subwindow_ptr_ids" in m]
    assert longer, said  # a stretch of more than 15 s is told by the parts that can be shown
    for m in said:
        for ptr_id in [m["ptr_id"], *m.get("subwindow_ptr_ids", ())]:
            start, end = video_span(ptr_id.partition("#")[2])
            assert end - start <= 15_000
        opened, _ = call(films, "atlas_open", ptr_id=m["ptr_id"])
        assert opened["verified"] and any(o["kind"] == "video_transcript" for o in opened["observations"])


def test_videos_take_no_place_of_text_and_what_does_not_fit_is_counted(films, monkeypatch):
    asked = "color of the harbour gate"
    text, both = call(films, "atlas_map", query=asked, modality="text")[0], call(films, "atlas_map", query=asked)[0]
    assert [h["source_id"] for h in both["hits"]] == [h["source_id"] for h in text["hits"]] and both["hits"][0]["source_id"] == "notes.md"
    assert len(both["media"]["found"]) <= mcp_living.MAX_MEDIA_FOUND
    assert not moments(films, "who opens the gate in the morning")[0]  # nothing that is measured is asked for
    full, _ = call(films, "atlas_map", query="what happens in the video", modality="video", k=12)
    count = len(full["media"]["found"])
    monkeypatch.setattr(mcp_living, "MAP_BUDGET", 1300)
    tight, size = call(films, "atlas_map", query="what happens in the video", modality="video", k=12)
    kept = len(tight.get("media", {}).get("found", ()))
    omitted = tight["media_omitted"]
    assert size <= 1300 and kept < count and (omitted if type(omitted) is int else sum(omitted.values())) == count - kept


def test_a_closer_look_at_a_video_never_holds_up_or_fails_a_search(films, monkeypatch):
    films.closer.clear()
    found, _ = moments(films, "does anybody move on the left", modality="video", k=2)
    assert {m["refinement"] for m in found} <= {"complete", "unavailable", "pending"}
    until(lambda: not films._show_sup.is_slot_occupied(), "the closer look is over")
    films.closer.clear()

    def full(*_args, **_more):
        raise RuntimeError("no memory")
    monkeypatch.setattr(ram_guard, "admit_host_ram_allocation", full)
    again, _ = moments(films, "does anybody move on the left", modality="video", k=2)
    assert [m["ptr_id"] for m in again] and {m["refinement"] for m in again} == {"unavailable"}
    monkeypatch.setattr(Daemon, "look_closer", full)
    assert "error" not in call(films, "atlas_map", query="movement", modality="video")[0]


@pytest.fixture
def shown(films, monkeypatch):
    """Opens parts of the films. That this computer may be short of memory is another test's concern."""
    monkeypatch.setattr(ram_guard, "admit_host_ram_allocation", lambda *a, **k: None)
    monkeypatch.setattr(ram_guard, "admit_process_tree_rss", lambda *a, **k: None)
    sources = films.bundle.media_census.sources

    def show(sid, start, end, **more):
        line = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "atlas_open", "arguments": {
            "ptr_id": f"{sources[sid].pointer}#video:t={start}..{end}", **more}}}
        text = _reply_text(LivingSession(films, "one"), json.dumps(line).encode())
        assert len(text.encode()) <= visual_open.MAX_FRAME_BYTES
        content = json.loads(text)["result"]["content"]
        return json.loads(content[0]["text"]), [base64.b64decode(c["data"]) for c in content[1:]]
    return show


def test_a_part_of_a_video_opens_as_what_was_measured_and_as_a_sheet_of_its_frames(shown, films):
    about, pictures = shown("tour.mp4", 5000, 10_000)
    source = films.bundle.media_census.sources["tour.mp4"]
    assert not pictures and about["verified"] is True and about["trust_tier"] == "derived_untrusted" and about["raw_sha256"] == source.raw_sha256
    assert (about["start_ms"], about["end_ms"]) == (5000, 10_000) and about["locator"].endswith("#video:t=5000..10000")
    assert about["signals"] and about["coverage"] == 1.0 and about["open_hint"] == "render=true"
    long, _ = shown("tour.mp4", 0, 40_000)
    parts = [video_span(p.partition("#")[2]) for p in long["subwindow_ptr_ids"]]
    assert parts[0][0] == 0 and parts[-1][1] == 40_000 and all(a[1] == b[0] for a, b in zip(parts, parts[1:])) and all(b - a <= 15_000 for a, b in parts)
    refused, pictures = shown("tour.mp4", 0, 40_000, render=True, allow_uninspected_visual=True)
    assert refused["error"] == "visual_interval_too_long" and refused["subwindow_ptr_ids"] == [] and not pictures
    assert "without render" in refused["hint"] and "mptr:" not in json.dumps(refused)

    about, [png] = shown("tour.mp4", 5000, 10_000, render=True, allow_uninspected_visual=True)
    told = about["render"]
    assert hashlib.sha256(png).hexdigest() == told["png_sha256"] and len(png) <= visual_open.MAX_PNG_BYTES
    times = told["frame_ms"]
    assert times == sorted(set(times)) and 5000 <= times[0] and times[-1] < 10_000 and 1 < len(times) <= 9
    assert told["layout"] == [3, 3] and told["pixels"] in ("inspected", "uninspected") and about["verified"] is True
    for start, end in ((0, 40_001), (9000, 8000)):
        assert shown("tour.mp4", start, end)[0]["error"] == "invalid_pointer"


@pytest.mark.skipif(ocr_backend() is None, reason="no text recognition is installed")
def test_a_secret_in_any_video_frame_that_would_be_shown_refuses_the_sheet_whatever_is_allowed(shown, films):
    about, [png] = shown("badge.mp4", 0, 3000, render=True)  # every tile of it was read
    assert about["render"]["pixels"] == "inspected"
    for consent in (False, True):
        refused, pictures = shown("badge.mp4", 1000, 11_000, render=True, allow_uninspected_visual=consent)
        assert refused["error"] == "secret_refused" and not pictures and SECRET not in json.dumps(refused)
    source = films.bundle.media_census.sources["badge.mp4"]
    until(lambda: films.bundle.media_obs.pixel_inspection(films.bundle.media_census, "badge.mp4", "video:t=1000..11000") == "secret", "it is written down")
    assert shown("badge.mp4", 1000, 11_000, render=True, allow_uninspected_visual=True)[0]["error"] == "secret_refused"
    assert shown("badge.mp4", 0, 3000, render=True)[1] and source.source_id == "badge.mp4"  # the part without it is still shown


def told(films, source, **about):
    """The answer to a request about `source`, as the worker would give it."""
    return WorkerResult(True, "ok", {"custody": films._show_custody(films.bundle), "status": "ok", "results": [
        {**dict(zip(("source_id", "occurrence_id", "raw_sha256"), source)), "status": "ok", **about}]})


def at_once(result):
    done = Future()
    done.set_result(result)
    return done


@pytest.fixture
def forgetful(films):
    """What these tests have it remember is not true of the films."""
    before = films.secret_tiles, films.secret_moments
    films.secret_tiles, films.secret_moments = set(before[0]), {key: set(found) for key, found in before[1].items()}
    yield films
    with films.fence:
        films.secret_tiles, films.secret_moments = before
    films.clean_tiles.clear()


def test_a_secret_that_is_found_before_the_pictures_are_let_go_refuses_them_whatever_is_allowed(shown, forgetful, monkeypatch):
    films, source, show = forgetful, forgetful.bundle.media_census.sources["tour.mp4"], Daemon.show_video
    held = []

    def meanwhile(self, seen, source, *args, **more):
        picture, about, tiles = show(self, seen, source, *args, **more)
        assert len(tiles) == len(about["frame_ms"])
        found(about["frame_ms"], tiles)
        return picture, about, tiles

    monkeypatch.setattr(Daemon, "show_video", meanwhile)
    monkeypatch.setattr(Daemon, "_keep_secrets", lambda self: None)  # it is known in memory alone
    is_secret = Daemon.is_secret
    monkeypatch.setattr(Daemon, "is_secret", lambda self, *args: held.append(self.fence._is_owned()) or is_secret(self, *args))
    for found in (lambda times, tiles: films.secret_tiles.add((*source[:3], tiles[-1])),
                  lambda times, tiles: films.remember_secrets(source, [times[-1]])):
        films.secret_tiles.clear(), films.secret_moments.clear(), held.clear()
        refused, pictures = shown("tour.mp4", 5000, 10_000, render=True, allow_uninspected_visual=True)
        assert refused["error"] == "secret_refused" and not pictures and held[-1] is True  # the last look is under the fence
    films.secret_tiles.clear(), films.secret_moments.clear()
    films.secret_tiles.add(("tour.mp4", source.occurrence_id, "0" * 64, "0" * 64))  # of other bytes
    found = lambda times, tiles: films.remember_secrets(source, [4998, 10_001])  # beside it
    assert shown("tour.mp4", 5000, 10_000, render=True, allow_uninspected_visual=True)[1]


def test_a_secret_tile_is_refused_for_good_even_if_it_cannot_be_written_down(shown, forgetful, monkeypatch):
    films, source = forgetful, forgetful.bundle.media_census.sources["badge.mp4"]
    digests, real, published = [f"{n:064x}" for n in range(9)], Daemon._read_video, []
    monkeypatch.setattr(daemon_module, "MAX_CLEAN_TILES", 4)
    monkeypatch.setattr(Daemon, "_publish_media", lambda *args, **more: published.append(1) and None or (_ for _ in ()).throw(OSError("the disk is full")))
    monkeypatch.setattr(Daemon, "_read_video", lambda self, seen, source, **about: at_once(told(
        films, source, status="secret_refused", tiles=[[9500, digests[0], "secret"], [10_000, digests[1], "clean"]], tile_texts={digests[1]: "Agenda"})))
    for consent in (False, True):
        refused, pictures = shown("badge.mp4", 9200, 12_000, render=True, allow_uninspected_visual=consent)
        assert refused["error"] == "secret_refused" and not pictures
    store, census = films.bundle.media_obs, films.bundle.media_census
    assert published and store.pixel_inspection(census, "badge.mp4", "video:t=9200..12000") is None  # nobody else knows
    monkeypatch.setattr(Daemon, "_read_video", lambda self, seen, source, **about: at_once(told(
        films, source, status="unreadable", tiles=[], tile_texts={digest: "Agenda" for digest in digests[1:]})))
    assert shown("badge.mp4", 0, 1000, render=True)[0]["error"] == "visual_busy"
    assert len(films.clean_tiles) == 4 and (source, digests[8]) in films.clean_tiles  # that is all it remembers of clean ones
    assert films.is_secret(source, (0, 1), [digests[0]]) and films.is_secret(source, (9500, 9600)) and not films.is_secret(source, (8500, 9400), digests[1:])
    monkeypatch.setattr(Daemon, "_read_video", real)
    asked = []
    monkeypatch.setattr(films._show_sup, "try_start", lambda *args, **more: asked.append(args))
    refused, pictures = shown("badge.mp4", 9501, 12_000, render=True, allow_uninspected_visual=True)  # its last millisecond counts
    assert refused["error"] == "secret_refused" and not pictures and not asked  # it is not even read again


@pytest.fixture
def still(shown, forgetful, monkeypatch):
    """`(the clean keyframe of badge.mp4, opens it, says whether a search leads to its picture)`."""
    films, source = forgetful, forgetful.bundle.media_census.sources["badge.mp4"]
    monkeypatch.setattr(Daemon, "_keep_secrets", lambda self: None)  # what these tests say of it is known in memory alone
    records = [r for r in films.bundle.media_obs.observations.values() if r["source_id"] == "badge.mp4" and r["modality"] == "video_keyframe"]
    [record] = [r for r in records if r["locator"] == "video:t=0.000"]
    pointer = f"{source.pointer}#{record['locator']}"

    def show(ptr_id=pointer, **more):
        line = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "atlas_open", "arguments": {"ptr_id": ptr_id, "render": True, **more}}}
        content = json.loads(_reply_text(LivingSession(films, "one"), json.dumps(line).encode()))["result"]["content"]
        return json.loads(content[0]["text"]), [base64.b64decode(c["data"]) for c in content[1:]]

    def led(modality):
        answer, _ = call(films, "atlas_map", query="weekly planning agenda budget", modality=modality)
        return {m["ptr_id"]: m.get("open_hint") for m in answer.get("media", {}).get("found", ()) if m.get("kind") == "video_keyframe"}
    return record, show, led


@pytest.mark.skipif(ocr_backend() is None, reason="no text recognition is installed")
def test_a_clean_keyframe_opens_as_the_very_picture_that_was_read_and_only_such_a_one_is_led_to(still, films):
    record, show, led = still
    pointer = f"{films.bundle.media_census.sources['badge.mp4'].pointer}#{record['locator']}"
    about, [png] = show()
    assert hashlib.sha256(png).hexdigest() == record["render_png_sha256"] == about["render"]["png_sha256"] and about["trust_tier"] == "derived_untrusted"
    assert {k: about["render"][k] for k in ("layout", "frame_ms", "pixels", "quantized")} == {"layout": [1, 1], "frame_ms": [0], "pixels": "inspected", "quantized": False}
    for modality in ("all", "video"):
        assert led(modality)[pointer] == "render=true"
    whole, pictures = show(pointer.partition("#")[0], allow_uninspected_visual=True)
    assert whole["error"] == "visual_unsupported_type" and not pictures

    served, good, key = films.bundle, record["metadata"], record["obs_id"]

    def changed(verdict="clean", place="video:t=0.000", **more):
        store = copy.deepcopy(served.media_obs)
        store.observations[key] = {**store.observations[key], **more}
        store.pixel_verdicts["badge.mp4"][2][place] = verdict
        return store
    withdrawn = copy.deepcopy(served.media_obs)
    withdrawn.source_index["badge.mp4"].discard(key)
    assert films.shown_keyframe(served._replace(media_obs=changed()), served.media_census.sources["badge.mp4"], record["locator"])
    cases = [(changed(metadata={**good, **about}), "visual_unsupported_type") for about in (
        {"ocr_status": "partial"}, {"ocr_status": "deferred"}, {"pixels_inspected": False}, {"full_page_inspected": 1}, {"secret_hits": 1}, {"secret_hits": None})]
    cases += [(changed(extractor_spec="media.v0"), "visual_unsupported_type"), (changed(render_png_sha256=None), "visual_unsupported_type"),
              (changed("secret"), "secret_refused"), (changed("secret", "video:t=0.001"), "secret_refused"), (withdrawn, "visual_unsupported_type")]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Daemon, "_read_video", lambda *args, **more: pytest.fail("nothing is read for it"))
        try:
            for store, error in cases:
                films.bundle = served._replace(media_obs=store)
                for consent in (False, True):
                    refused, pictures = show(allow_uninspected_visual=consent)
                    assert refused["error"] == error and not pictures, refused
                assert not any(led(modality).get(pointer) for modality in ("all", "video"))
            films.bundle = served
            films.remember_secrets(served.media_census.sources["badge.mp4"], [1])  # at its edge, and known in memory alone
            assert show()[0]["error"] == "secret_refused" and not led("video").get(pointer)
        finally:
            films.bundle = served


@pytest.mark.skipif(ocr_backend() is None, reason="no text recognition is installed")
def test_a_keyframe_is_let_go_only_if_all_is_as_it_was_when_it_was_asked_for(still, films, monkeypatch):
    record, show, _ = still
    source, digest = films.bundle.media_census.sources["badge.mp4"], record["render_png_sha256"]
    credited, credit = [], Daemon.credit_open
    monkeypatch.setattr(Daemon, "credit_open", lambda self, *args: credited.append(args) or credit(self, *args))
    monkeypatch.setattr(Daemon, "suspect", lambda self, sid: None)
    _, [png] = show()
    assert len(credited) == 1
    right = {"png_b64": base64.b64encode(png).decode(), "png_sha256": digest, "frame_ms": 0, "width": 1, "height": 1}
    other = base64.b64encode(png + b"0").decode()
    with monkeypatch.context() as patch:
        for about, error in (({"keyframe": {**right, "png_b64": other}}, "visual_keyframe_mismatch"), ({"keyframe": {**right, "frame_ms": 1}}, "visual_keyframe_mismatch"),
                             ({"status": "stale_source"}, "stale_source"), ({"status": "visual_keyframe_mismatch"}, "visual_keyframe_mismatch"),
                             ({"status": "deferred"}, "visual_busy"), ({}, "visual_input_malformed")):
            patch.setattr(Daemon, "_read_video", lambda self, *args, **more: at_once(told(films, source, **about)))
            refused, pictures = show(allow_uninspected_visual=True)
            assert refused["error"] == error and not pictures
        patch.setattr(Daemon, "_read_video", lambda self, *args, **more: at_once(told(films, source._replace(raw_sha256="0" * 64), keyframe=right)))
        assert "error" in show()[0]
    served, real = films.bundle, Daemon.show_keyframe

    def withdrawn():
        store = copy.deepcopy(served.media_obs)
        store.observations[record["obs_id"]]["metadata"]["ocr_status"] = "partial"
        films.bundle = served._replace(media_obs=store)
    for meanwhile, error in ((lambda: films.remember_secrets(source, [1]), "secret_refused"), (withdrawn, "media_changed")):
        monkeypatch.setattr(Daemon, "show_keyframe", lambda *args: (real(*args), meanwhile())[0])
        try:
            refused, pictures = show()
            assert refused["error"] == error and not pictures
        finally:
            films.bundle = served
            films.secret_moments.clear()
    assert len(credited) == 1


@pytest.mark.skipif(ocr_backend() is None, reason="no text recognition is installed")
@pytest.mark.parametrize("modality", ["all", "video"])
def test_a_search_leads_to_no_picture_in_which_a_secret_was_seen_before_the_answer_was_let_go(still, films, monkeypatch, modality):
    record, _, led = still
    source, real, held = films.bundle.media_census.sources["badge.mp4"], mcp_living._media, []
    pointer = f"{source.pointer}#{record['locator']}"
    assert led(modality)[pointer] == "render=true"

    def meanwhile(*args, **more):
        told = real(*args, **more)
        [item] = [m for m in told["found"] if m["ptr_id"] == pointer]
        assert item["open_hint"] == "render=true"
        films.remember_secrets(source, [1])  # at its edge, and known in memory alone
        return told
    is_secret = Daemon.is_secret
    monkeypatch.setattr(Daemon, "is_secret", lambda self, *args: held.append(self.fence._is_owned()) or is_secret(self, *args))
    monkeypatch.setattr(mcp_living, "_media", meanwhile)
    answer, _ = call(films, "atlas_map", query="weekly planning agenda budget", modality=modality)
    [item] = [m for m in answer["media"]["found"] if m["ptr_id"] == pointer]
    assert "open_hint" not in item and item["pixels"] == "withheld" and held[-1] is True  # the last look is under the fence
    for other in answer["media"]["found"]:
        if other["source_id"] == "badge.mp4" and (span := video_span(other["ptr_id"].partition("#")[2])) and span[0] <= 1 < span[1]:
            assert "open_hint" not in other and other["pixels"] == "withheld"


def test_a_credential_beside_a_malformed_box_is_remembered_for_good(shown, forgetful, monkeypatch):
    films, source, published = forgetful, forgetful.bundle.media_census.sources["tour.mp4"], []
    monkeypatch.setattr(Daemon, "_keep_secrets", lambda self: published.append(1))  # it is known in memory alone
    monkeypatch.setattr(media_worker.Recognizer, "_load", lambda self: lambda pixels: ([("no box", "Agenda", 0.9), ([[1, 1]] * 4, f"password: {SECRET}7", 0.9)], None))

    def here(self, seen, source, **about):
        request = {"custody": self._show_custody(seen), "videos": [{**dict(zip(("source_id", "occurrence_id", "raw_sha256"), source)),
                   "path": str(self.root / source.source_id), "corpus_root": str(self.root), "index_dir": str(self.index), **about}]}
        return at_once(WorkerResult(True, "ok", json.loads(json.dumps(media_worker.answer(json.dumps(request).encode())))))
    for consent in (False, True):
        films.secret_tiles.clear(), films.secret_moments.clear()
        monkeypatch.setattr(Daemon, "_read_video", here)
        refused, pictures = shown("tour.mp4", 5000, 10_000, render=True, allow_uninspected_visual=consent)
        assert refused["error"] == "secret_refused" and not pictures and SECRET not in json.dumps(refused) and published
        assert films.secret_moments[source[:3]] and films.secret_tiles and films.is_secret(source, (5000, 10_000))
        monkeypatch.setattr(Daemon, "_read_video", lambda *args, **more: pytest.fail("it is not even read again"))
        assert shown("tour.mp4", 5000, 10_000, render=True, allow_uninspected_visual=True)[0]["error"] == "secret_refused"


@pytest.mark.parametrize("status, error, hinted", [
    ("input_too_large", "visual_video_too_large", ("512 MiB", "smaller local video", "external extraction", "cannot help")),
    ("memory_budget_exceeded", "visual_memory_budget_exceeded", ("memory limit", "could not be verified", "without render", "do not repeat this render")),
    ("decoder_memory_limit", "visual_decoder_memory_limit", ("decoded frames exceed the memory limit", "without render", "lower resolution or bit depth")),
    ("visual_input_too_large", "visual_input_too_large", ("frame exceeds the supported pixel bounds", "without render")),
    ("visual_decode_limit", "visual_decode_limit", ("too much of the video", "without render")),
    ("visual_input_malformed", "visual_input_malformed", ("sheet construction failed", "without render")),
    ("deferred", "visual_busy", ("retry shortly",)), ("failed", "visual_input_malformed", ("without render",))])
def test_each_limit_of_a_video_is_told_apart_with_what_to_do_next_and_nothing_else(shown, forgetful, monkeypatch, capfd, status, error, hinted):
    films, asked, leak = forgetful, [], f"C:/private/tour.mp4 {SECRET} codec h264"
    monkeypatch.setattr(Daemon, "_keep_secrets", lambda self: None)  # the secret at the end is known in memory alone
    source = films.bundle.media_census.sources["tour.mp4"]
    monkeypatch.setattr(Daemon, "_read_video", lambda self, seen, source, **about: asked.append(about) or at_once(told(
        films, source, status=status, error=leak, tiles=[[5000, "0" * 64, "clean"]], tile_texts={})))
    for consent in (False, True):
        asked.clear()
        refused, pictures = shown("tour.mp4", 5000, 10_000, render=True, allow_uninspected_visual=consent)
        assert refused.keys() == {"error", "hint", "source_id"} and refused["error"] == error and not pictures
        assert all(words in refused["hint"] for words in hinted) and len(refused["hint"]) < 250 and len(asked) == 1  # nor is it tried again
        assert not any(word in json.dumps(refused) for word in ("mptr:", "private", SECRET, "codec"))
    about, _ = shown("tour.mp4", 5000, 10_000)  # what every hint but the first leads to
    assert about["verified"] is True and about["signals"]
    monkeypatch.setattr(Daemon, "_read_video", lambda self, seen, source, **about: at_once(told(
        films, source, status=status, tiles=[[5000, "0" * 64, "secret"]], tile_texts={})))
    assert shown("tour.mp4", 5000, 10_000, render=True)[0]["error"] == "secret_refused" and SECRET not in capfd.readouterr().err


def test_a_whole_video_or_a_moment_that_was_not_checked_says_how_to_find_a_part_that_can_be_shown(films, monkeypatch):
    monkeypatch.setattr(Daemon, "_read_video", lambda *a, **k: pytest.fail("nothing is read for it"))
    source = films.bundle.media_census.sources["tour.mp4"]
    for place in ("", "#video:t=3.210"):
        refused, _ = call(films, "atlas_open", ptr_id=source.pointer + place, render=True)
        assert refused.keys() == {"error", "hint", "source_id"} and refused["error"] == "visual_unsupported_type" and "mptr:" not in json.dumps(refused)
        assert 'atlas_map(modality="video", query="<exact source_id>")' in refused["hint"] and "without render" in refused["hint"]
    [first] = moments(films, refused["source_id"], modality="video", k=1)[0]  # and that does lead to one
    assert first["source_id"] == "tour.mp4" and first["open_hint"] == "render=true" and first["ptr_id"].startswith(f"{source.pointer}#video:t=")


def test_only_a_closer_look_at_exactly_what_was_asked_that_saw_enough_is_kept(films, monkeypatch):
    until(lambda: not films._show_sup.is_slot_occupied() and films.media_job is None and films.job is None and not films._bg_worker_reserved, "it is idle")
    source, asked, region = films.bundle.media_census.sources["tour.mp4"], [], (0, 12, 0, 8)
    part = source, 5000, 10_000
    fine = {"start_ms": 5000, "end_ms": 10_000, "frames": 100, "pairs": 99, "covered_ms": 4950, "oscillation": 0.0, "reversals_per_s": 0.0, "displacement_px": 0.0}
    monkeypatch.setattr(Daemon, "_read_video", lambda self, seen, source, **about: asked.append(about) or at_once(answer))

    def look(region=None):
        return films.look_closer(films.bundle, [part], time.monotonic() + 4, region)
    films.closer.clear()
    good = told(films, source, refined=[fine])
    other = lambda **more: good._replace(payload={**good.payload, **more})
    for answer in (told(films, source, status="stale_source", refined=[fine]), told(films, source, status="unreadable", refined=[fine]),
                   good._replace(ok=False, status="timeout"), good._replace(payload=None), other(status="failed"), other(custody=None),
                   other(custody={**good.payload["custody"], "media_rev": -1}), told(films, source._replace(raw_sha256="0" * 64), refined=[fine]),
                   told(films, source, refined=[{**fine, "frames": 0, "pairs": 0, "covered_ms": 0}]), told(films, source, refined=[{**fine, "frames": 1}]),
                   told(films, source, refined=[{**fine, "covered_ms": 1000}]), told(films, source, refined=[{**fine, "end_ms": 9000}]), told(films, source)):
        assert look() == ({}, "unavailable") and not films.closer, answer
    found, _ = moments(films, "does anybody move on the left", modality="video", k=1)
    assert [m["refinement"] for m in found] == ["unavailable"]

    answer = good
    asked.clear()
    assert look()[0] == {part: fine} == look()[0] and len(asked) == 1 and 0 < asked[0]["deadline"] - time.monotonic() <= 4  # and never after the caller is gone
    assert asked[0]["refine_until_ms"] / 1000 < time.time() + 4
    assert look(region)[0] and [a["region"] for a in asked] == [None, [*region]]  # what was seen of all says nothing of a region
    monkeypatch.setattr(temporal, "LAG_MIN_R", 0.6)
    assert look()[0] == {}  # these are other measurements
    monkeypatch.undo()
    films.closer.clear()


def test_reading_for_somebody_who_waits_begins_only_when_nothing_else_is_being_admitted(films, monkeypatch):
    until(lambda: not films._show_sup.is_slot_occupied() and films.media_job is None, "it is idle")
    monkeypatch.setattr(ram_guard, "admit_host_ram_allocation", lambda *a, **k: None)
    monkeypatch.setattr(ram_guard, "admit_process_tree_rss", lambda *a, **k: None)
    source, began, result = films.bundle.media_census.sources["tour.mp4"], [], Future()

    def start(*args, **more):
        began.append(films._scheduler._is_owned())  # so nobody decides meanwhile that there is room for something else as well
        return result
    monkeypatch.setattr(films._show_sup, "try_start", start)
    reader = threading.Thread(target=films._read_video, args=(films.bundle, source), kwargs={"sheet": [0, 1000]})
    with films._scheduler:
        reader.start()
        reader.join(0.2)
        assert reader.is_alive() and not began
    reader.join(PATIENCE_S)
    assert began == [True] and not reader.is_alive()
    monkeypatch.setattr(films._show_sup, "is_slot_occupied", lambda: True)
    with pytest.raises(OSError, match="busy"):
        films._read_video(films.bundle, source, sheet=[0, 1000])
    result.set_result(WorkerResult(False, "cancelled"))


def test_a_closer_look_at_a_video_neither_begins_nor_is_kept_after_its_deadline(films, monkeypatch):
    until(lambda: not films._show_sup.is_slot_occupied() and films.media_job is None and films.job is None and not films._bg_worker_reserved, "it is idle")
    monkeypatch.setattr(ram_guard, "admit_host_ram_allocation", lambda *a, **k: None)
    monkeypatch.setattr(ram_guard, "admit_process_tree_rss", lambda *a, **k: None)
    source, began, asked, read, found_in = films.bundle.media_census.sources["tour.mp4"], [], threading.Event(), Daemon._read_video, Daemon._found_in
    part, deadline = (source, 5000, 10_000), 0.0
    good = told(films, source, refined=[{"start_ms": 5000, "end_ms": 10_000, "frames": 100, "pairs": 99, "covered_ms": 4950, "oscillation": 0.0,
                                         "reversals_per_s": 0.0, "displacement_px": 0.0}])

    def too_late():
        while time.monotonic() <= deadline:
            time.sleep(0.01)

    def look(seconds):
        nonlocal deadline
        films.closer.clear(), began.clear()
        deadline = time.monotonic() + seconds
        return films.look_closer(films.bundle, [part], deadline)

    monkeypatch.setattr(films._show_sup, "try_start", lambda *args, timeout_s: began.append(timeout_s) or answer)
    monkeypatch.setattr(Daemon, "_read_video", lambda *args, **more: asked.set() or read(*args, **more))
    answer, results = at_once(good), []
    reader = threading.Thread(target=lambda: results.append(look(0.25)))
    with films._scheduler:  # something else is being admitted all that time, and for longer: nobody waits for that
        reader.start()
        reader.join(PATIENCE_S)
        assert not reader.is_alive() and asked.is_set() and time.monotonic() >= deadline
        assert results == [({}, "unavailable")] and not began and not films.closer

    answer = Future()  # it is not over in time
    assert look(0.3) == ({}, "unavailable") and len(began) == 1 and 0 < began[0] <= 0.3
    answer.set_result(good)
    assert not films.closer
    answer = at_once(good)
    monkeypatch.setattr(Daemon, "_found_in", lambda *args: too_late() or found_in(*args))  # it is over in time, but not looked at in time
    assert look(0.3) == ({}, "unavailable") and began and not films.closer
    monkeypatch.setattr(Daemon, "_found_in", found_in)
    assert [*look(4.0)[0]] == [part] and 0 < began[0] <= 4 and films.closer
    films.closer.clear()


def test_work_that_can_wait_does_not_begin_while_a_video_is_read_for_somebody(monkeypatch):
    from atlas.tests.test_daemon_v2a import encoding_checkpoint, scheduler_daemon

    d, _ = scheduler_daemon(monkeypatch)
    showing, launched = [1], []
    d._show_sup = SimpleNamespace(is_slot_occupied=lambda: bool(showing), active_worker_pid=lambda: None)
    d._start_media = lambda: launched.append(1) or False
    d._encode_paused = d._bg_worker_wanted = True
    d._encode_turn_seq = 1
    d._start_worker()
    assert not launched and not d._bg_worker_reserved
    d.warm_due, d.encoder = True, SimpleNamespace(encode_queries=launched.append)
    encoding, d.encoding = d.encoding, None
    d._warm_up()
    assert d.warm_due and not launched
    d.encoding = encoding
    d._release_worker()
    assert not d._bg_worker_wanted  # it asks for its turn anew
    waiting = encoding_checkpoint(d, wait=False)
    waiting.join(0.2)
    assert waiting.is_alive() and d._encode_paused
    showing.clear()
    d._show_over(None)
    waiting.join(PATIENCE_S)
    assert not waiting.is_alive() and not d._encode_paused


def test_the_end_of_a_daemon_ends_both_of_its_workers(tmp_path, monkeypatch):
    put(tmp_path / "workers", {"endless.py": "import time\ntime.sleep(600)\n"})
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "workers"))
    put(tmp_path / "shop", {"a.md": "# A\n\nWords.\n"})
    with running(tmp_path / "shop") as daemon:
        until(lambda: daemon.state == "watching" and daemon.bundle, "it is indexed")
        workers = daemon._show_sup, daemon._worker_sup
        futures = [worker.try_start("endless", {}, timeout_s=600) for worker in workers]
        pids = [until(worker.active_worker_pid, "it runs") for worker in workers]
        assert len(set(pids)) == 2 and daemon._showing()
        begun = time.monotonic()
    assert time.monotonic() - begun < PATIENCE_S and all(future.done() and not future.result().ok for future in futures)
    assert not any(worker.is_slot_occupied() or worker.active_worker_pid() for worker in workers)
    assert not any(ram_guard.process_rss_bytes(pid) for pid in pids)
    assert all(worker.try_start("endless", {}).result(1).status == "closed" for worker in workers)


def test_how_much_of_what_is_said_in_a_video_was_transcribed_is_told_as_it_is(films):
    served = films.bundle

    def opened(sid="tour.mp4", **change):
        store = copy.deepcopy(served.media_obs)
        store.video_entry(served.media_census.sources[sid]).update(change)
        films.bundle = served._replace(media_obs=store)
        try:
            return call(films, "atlas_open", ptr_id=served.media_census.sources[sid].pointer)[0]
        finally:
            films.bundle = served

    whole = opened()
    assert whole["transcript_complete"] is True and whole["transcript_verified"] is False and not {"transcript_gaps", "transcript_gap_count"} & whole.keys()
    lost = [[n * 1000, n * 1000 + 500, "failed"] for n in range(12)]
    some = opened(stt_gaps=lost[:2])
    assert some["transcript_complete"] is False and some["transcript_gaps"] == lost[:2] and some["transcript_gap_count"] == 2
    many = opened(stt_gaps=lost, stt_gaps_omitted=30)
    assert many["transcript_complete"] is False and many["transcript_gaps"] == lost[:mcp_living.MAX_GAPS] and many["transcript_gap_count"] == 42
    begun = opened(stt_complete=False)
    assert begun["transcript_complete"] is False and "transcript_gaps" not in begun
    assert opened("badge.mp4")["transcript_complete"] is False  # it has no sound


def test_video_frames_that_were_not_read_need_consent_and_a_change_meanwhile_shows_nothing(shown, films, monkeypatch):
    real = Daemon._read_video

    def unread(self, seen, source, **about):
        """What is answered where no text recognition is installed."""
        answer = real(self, seen, source, **{**about, "allow_uninspected_visual": True, "known_tiles": {}}).result(60)
        [found] = answer.payload["results"]
        found["tiles"] = [[at, digest, None] for at, digest, _ in found["tiles"]]
        found["sheet"]["pixels"] = "uninspected"
        done = Future()
        done.set_result(answer)
        return done

    monkeypatch.setattr(Daemon, "_read_video", unread)
    refused, pictures = shown("tour.mp4", 5000, 10_000, render=True)
    assert refused["error"] == "visual_uninspected_pixels" and not pictures and refused["hint"] == (
        "Some video tiles could not be fully checked for credentials. Open the same pointer without render for available observations, or try a "
        "shorter measured interval. Only request unchecked pixels with allow_uninspected_visual=true if explicitly authorized.")
    about, pictures = shown("tour.mp4", 5000, 10_000, render=True, allow_uninspected_visual=True)
    assert about["render"]["pixels"] == "uninspected" and pictures
    served, show = films.bundle, Daemon.show_video

    def withdrawn(self, seen, source, *args, **more):
        found = show(self, seen, source, *args, **more)
        store = copy.deepcopy(served.media_obs)
        store.video_temporal_progress.pop("tour.mp4")
        films.bundle = served._replace(media_obs=store)
        return found

    monkeypatch.setattr(Daemon, "show_video", withdrawn)
    try:
        refused, pictures = shown("tour.mp4", 5000, 10_000, render=True, allow_uninspected_visual=True)
        assert "error" in refused and not pictures, refused
    finally:
        films.bundle = served


@contextlib.contextmanager
def _unserved_daemon(root):
    place, args = parse_place("daemon", [str(root), "--poll-s", "60", "--encoder", "hash"], options=True)
    daemon = Daemon(place, vars(args))
    try:
        daemon._open_index()
        yield daemon
    finally:
        for sup in (daemon._worker_sup, daemon._show_sup):
            sup.cancel_and_reap(close=True)
        if daemon.pdf is not None:
            daemon.pdf.close()


def test_step_note_shares_unchanged_details_without_reusing_renumbered_units(tmp_path, monkeypatch):
    for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
        monkeypatch.setenv(name, str(tmp_path / "no-model"))
    root = tmp_path / "steps_share"
    same_docx = docx("<w:p><w:r><w:t>Unchanged derived paragraph across commits and re-staging.</w:t></w:r></w:p>")
    put(root, {
        "00_drop.md": "# Drop first\n\nOccupies the earliest unit slot before withdrawal.\n",
        "10_keep.md": "# Keep\n\nUnchanged raw document across commits.\n",
        "20_keep.docx": same_docx,
        "30_edit.md": "# Edit\n\nInitial version.\n",
    })
    with running(root) as live:
        until(lambda: live.state == "watching" and live.bundle is not None, "initial index is saved")
        assert len(live.steps) == 1 and live.steps[-1].units is None and live.steps[-1].derived_parts is None

    with _unserved_daemon(root) as daemon:
        (step0,) = daemon.steps
        assert step0.units["10_keep.md"] and step0.derived_parts["20_keep.docx"]

        (root / "00_drop.md").unlink()
        put(root, {"30_edit.md": "# Edit\n\nSecond version.\n"})
        daemon.atlas.maintain(
            add_or_edit_sources=[("30_edit.md", (root / "30_edit.md").read_bytes())],
            withdraw_sources=["00_drop.md"],
            persist_dir=daemon.index,
            include_containers=True,
        )
        daemon._committed()
        step0, step1 = daemon.steps
        assert step1.units["10_keep.md"] is step0.units["10_keep.md"]
        assert step1.units["20_keep.docx"] is step0.units["20_keep.docx"]
        assert step1.derived_parts["20_keep.docx"] is step0.derived_parts["20_keep.docx"]
        assert step1.units["30_edit.md"] != step0.units["30_edit.md"]

        # Re-staging identical derived bytes keeps content_sha256 and occurrence_id identical while assigning a new unit id;
        # rebuilding/compacting after withdrawal also renumbers raw unit ids with identical content_sha256.
        daemon.atlas.maintain(
            add_or_edit_sources=[("20_keep.docx", same_docx)],
            rotate_epoch=True,
            persist_dir=daemon.index,
            include_containers=True,
        )
        daemon._committed()
        step0, step1, step2 = daemon.steps
        assert step2.census["20_keep.docx"]["content_sha256"] == step1.census["20_keep.docx"]["content_sha256"]
        assert step2.census["20_keep.docx"]["occurrence_id"] == step1.census["20_keep.docx"]["occurrence_id"]
        assert step2.units["20_keep.docx"] != step1.units["20_keep.docx"]
        assert step2.units["20_keep.docx"] is not step1.units["20_keep.docx"]
        assert step2.derived_parts["20_keep.docx"] is step1.derived_parts["20_keep.docx"]
        assert step2.units["10_keep.md"] is step1.units["10_keep.md"]

        rebuilt = mcp_living.atlas.Atlas(
            mcp_living.atlas.AtlasSnapshot.build_from_sources(
                [(s, (root / s).read_bytes()) for s in ("10_keep.md", "20_keep.docx", "30_edit.md")],
                daemon.encoder,
                include_containers=True,
                max_degree=0,
                max_subspans=1,
            ),
            daemon.encoder,
        )
        rebuilt.save(daemon.index)
        assert daemon.atlas.refresh(daemon.index, allow_epoch_jump=True, allow_lineage_reset=True)
        daemon._note()
        step3 = daemon.steps[-1]
        assert step3.census["10_keep.md"]["content_sha256"] == step2.census["10_keep.md"]["content_sha256"]
        assert step3.units["10_keep.md"] != step2.units["10_keep.md"]
        assert step3.units["10_keep.md"] is not step2.units["10_keep.md"]
        assert step3.derived_parts["20_keep.docx"] is step2.derived_parts["20_keep.docx"]

        stats, _ = daemon._look()
        assert daemon._reopen()
        daemon._publish(stats)
        assert len(daemon.steps) == 1 and daemon.steps[-1].units is None and daemon.steps[-1].derived_parts is None


def test_step_details_fail_closed_on_over_cap_or_budget_truncation_while_keeping_empty_parity(tmp_path, monkeypatch):
    for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
        monkeypatch.setenv(name, str(tmp_path / "no-model"))
    para = lambda tag: f"<w:p><w:r><w:t>{tag} " + ("clause obligation schedule " * 60) + "</w:t></w:r></w:p>"
    doc3_v1 = docx(para("P0") + para("P1-old") + para("P2"))
    doc3_v2 = docx(para("P0") + para("P1-new") + para("P2"))
    doc1 = docx("<w:p><w:r><w:t>Added single paragraph.</w:t></w:r></w:p>")

    # 1. Genuinely empty raw `()` and derived `frozenset()` stay exact when within budget, alongside per-source over-cap -> None -> "unknown".
    root_cap = tmp_path / "cap_and_empty"
    put(root_cap, {
        "a_empty.md": "",
        "b_empty.docx": docx(""),
        "c_over.docx": doc3_v1,
    })
    with running(root_cap) as live:
        b0 = until(lambda: live.state == "watching" and live.bundle, "saved")
        cursor0 = b0.cursor
        assert len(b0.pin._generation.source_to_units["c_over.docx"]) >= 3

    monkeypatch.setattr(daemon_module, "MAX_LOCATORS", 2)
    with _unserved_daemon(root_cap) as d_cap:
        (s0,) = d_cap.steps
        assert s0.units["a_empty.md"] == () and s0.units["b_empty.docx"] == ()
        assert s0.derived_parts["b_empty.docx"] == frozenset()
        assert s0.units["c_over.docx"] is None and s0.derived_parts["c_over.docx"] is None

        put(root_cap, {"a_empty.md": "Filled.\n", "b_empty.docx": doc1, "c_over.docx": doc3_v2})
        stats, failed = d_cap._look()
        d_cap._sync(stats, failed, set(stats), set())
        assert d_cap._reopen()
        d_cap._publish(stats)
        d_cap.ready.set()
        wire_changes, _ = call(d_cap, "atlas_changes")
        assert wire_changes["history_status"] == "ok"
        changes = d_cap.bundle.journal.query_since(cursor0)
        (tr,) = [t for t in changes["transitions"] if t["modified"]]
        retired = {i["source_id"]: i["ptr_ids"] for i in tr["retired_ptr_ids"]}
        locs = {i["source_id"]: i["locators"] for i in tr["changed_locators"]}
        assert retired == {"a_empty.md": [], "b_empty.docx": [], "c_over.docx": "unknown"}
        assert locs["b_empty.docx"] == ["docx:para=0"]
        assert locs["c_over.docx"] == "unknown"

        # Reverse empty transition: 1-paragraph derived document back to genuinely empty `frozenset()`.
        cursor_mid = d_cap.bundle.cursor
        put(root_cap, {"b_empty.docx": docx("")})
        stats, failed = d_cap._look()
        d_cap._sync(stats, failed, set(stats), set())
        assert d_cap.steps[-1].derived_parts["b_empty.docx"] == frozenset()
        assert d_cap._reopen()
        d_cap._publish(stats)
        (tr_back,) = [t for t in d_cap.bundle.journal.query_since(cursor_mid)["transitions"] if t["modified"]]
        assert {i["source_id"]: i["locators"] for i in tr_back["changed_locators"]} == {"b_empty.docx": ["docx:para=0"]}

    # 2. Budget-overflow truncated step maps fail closed to "unknown" (never defaulting missing derived keys to frozenset()).
    monkeypatch.setattr(daemon_module, "MAX_LOCATORS", 64)
    root_budget = tmp_path / "budget"
    two_v1 = docx(para("A0") + para("A1-before"))
    two_v2 = docx(para("A0") + para("A1-after"))
    put(root_budget, {
        "01_first.md": "# First\n\nAlpha.\n",
        "02_second.md": "# Second\n\nBeta.\n",
        "99_doc.docx": two_v1,
    })
    with running(root_budget) as live:
        b0 = until(lambda: live.state == "watching" and live.bundle, "saved")
        cursor0 = b0.cursor
        ptrs_first_0 = [make_ptr_id(cursor0, int(u)) for u in b0.pin._generation.source_to_units["01_first.md"]]

    # Step 0 has full budget (`99_doc.docx` present in `was.derived_parts`); Step 1 overflows before `99_doc.docx` (`now.derived_parts` omits it).
    with _unserved_daemon(root_budget) as d_asym:
        assert "99_doc.docx" in d_asym.steps[0].derived_parts
        monkeypatch.setattr(daemon_module, "MAX_STEP_DETAIL_ENTRIES", 2)
        put(root_budget, {"01_first.md": "# First\n\nAlpha edited.\n", "99_doc.docx": two_v2})
        stats, failed = d_asym._look()
        d_asym._sync(stats, failed, set(stats), set())
        assert "99_doc.docx" not in d_asym.steps[-1].derived_parts
        assert "99_doc.docx" not in d_asym.steps[-1].units
        assert d_asym._reopen()
        d_asym._publish(stats)
        d_asym.ready.set()
        wire_asym, _ = call(d_asym, "atlas_changes")
        assert wire_asym["history_status"] == "ok"
        changes = d_asym.bundle.journal.query_since(cursor0)
        (tr,) = [t for t in changes["transitions"] if t["modified"]]
        locs = {i["source_id"]: i["locators"] for i in tr["changed_locators"]}
        retired = {i["source_id"]: i["ptr_ids"] for i in tr["retired_ptr_ids"]}
        assert locs["99_doc.docx"] == "unknown"  # never ["docx:p=0", "docx:p=1"] from XOR against frozenset()
        assert retired["01_first.md"] == ptrs_first_0

    # Reverse budget overflow: Step 0 itself truncates `99_doc.docx`, so both its `retired_ptr_ids` and `changed_locators` fail closed to "unknown".
    cursor1 = changes["to_cursor"]
    with _unserved_daemon(root_budget) as d_rev:
        assert "01_first.md" in d_rev.steps[0].units and "99_doc.docx" not in d_rev.steps[0].units
        assert "99_doc.docx" not in d_rev.steps[0].derived_parts
        monkeypatch.setattr(daemon_module, "MAX_STEP_DETAIL_ENTRIES", 64)
        put(root_budget, {"01_first.md": "# First\n\nAlpha third.\n", "99_doc.docx": two_v1})
        stats, failed = d_rev._look()
        d_rev._sync(stats, failed, set(stats), set())
        assert "99_doc.docx" in d_rev.steps[-1].derived_parts
        assert d_rev._reopen()
        d_rev._publish(stats)
        d_rev.ready.set()
        wire_rev, _ = call(d_rev, "atlas_changes")
        assert wire_rev["history_status"] == "ok"
        changes2 = d_rev.bundle.journal.query_since(cursor1)
        (tr2,) = [t for t in changes2["transitions"] if t["modified"]]
        locs2 = {i["source_id"]: i["locators"] for i in tr2["changed_locators"]}
        retired2 = {i["source_id"]: i["ptr_ids"] for i in tr2["retired_ptr_ids"]}
        assert locs2["99_doc.docx"] == "unknown"
        assert retired2["99_doc.docx"] == "unknown"
        assert isinstance(retired2["01_first.md"], list) and retired2["01_first.md"]

    # 3. Item-counted budget: a multi-unit source charges `len(u)` and `len(p)` items (not 1 per container) and fails closed on overflow.
    root_items = tmp_path / "item_budget"
    put(root_items, {
        "01_multi.docx": doc3_v1,
        "02_tail.md": "# Tail\n\nSingle unit.\n",
    })
    with running(root_items) as live:
        b_items = until(lambda: live.state == "watching" and live.bundle, "saved")
        cursor_items = b_items.cursor
        multi_uids = [int(u) for u in b_items.pin._generation.source_to_units["01_multi.docx"]]
        assert len(multi_uids) >= 3
        multi_ptrs = [make_ptr_id(cursor_items, u) for u in multi_uids]

    # Budget equals `len(multi_uids)` (>= 3): `units["01_multi.docx"]` consumes the full item budget, leaving 0 room for
    # `derived_parts["01_multi.docx"]` (`len(p)` items) or `units["02_tail.md"]` (1 item).
    monkeypatch.setattr(daemon_module, "MAX_STEP_DETAIL_ENTRIES", len(multi_uids))
    with _unserved_daemon(root_items) as d_items:
        (s_items,) = d_items.steps
        assert s_items.units == {"01_multi.docx": tuple(multi_uids)}
        assert s_items.derived_parts == {}
        put(root_items, {"01_multi.docx": doc3_v2, "02_tail.md": "# Tail\n\nEdited single unit.\n"})
        stats, failed = d_items._look()
        d_items._sync(stats, failed, set(stats), set())
        assert d_items._reopen()
        d_items._publish(stats)
        (tr_items,) = [t for t in d_items.bundle.journal.query_since(cursor_items)["transitions"] if t["modified"]]
        retired_items = {i["source_id"]: i["ptr_ids"] for i in tr_items["retired_ptr_ids"]}
        locs_items = {i["source_id"]: i["locators"] for i in tr_items["changed_locators"]}
        assert retired_items == {"01_multi.docx": multi_ptrs, "02_tail.md": "unknown"}
        assert locs_items["01_multi.docx"] == "unknown"


def _make_pdf(*pages):
    doc = pytest.importorskip("fitz").open()
    for text in pages:
        if page := doc.new_page():
            if text:
                page.insert_text((72, 72), text)
    return doc.tobytes()


def test_pdf_map_hits_omit_null_lines_and_report_pages(tmp_path, monkeypatch):
    for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
        monkeypatch.setenv(name, str(tmp_path / "no-model"))
    monkeypatch.setattr(Daemon, "_start_media", lambda self: False)
    root = tmp_path / "pdfs"
    put(root, {"note.md": "# Tariff\n\nQuarterly tariff ledger note.\n", **{
        f"r{i}.pdf": _make_pdf(f"Quarterly tariff overview for harbor {i}.", f"Ledger settlement schedule for cranes {i}.", "")
        for i in range(4)}})
    with running(root) as live:
        until(lambda: live.state == "watching" and live.bundle, "indexed")
        monkeypatch.setattr(mcp_living.atlas.chunk, "_read_scanned_file", lambda *a, **k: pytest.fail("map read disk"))
        hits = {h["source_id"]: h for h in call(live, "atlas_map", query="quarterly tariff ledger", k=8)[0]["hits"]}
        assert hits["note.md"]["lines"] == 3 and "pages" not in hits["note.md"]
        pdfs = call(live, "atlas_map", query="quarterly tariff ledger", modality="pdf", k=4)[0]["hits"]
        assert len(pdfs) == 4 and all("lines" not in h and h["pages"] == 3 and type(h["pages"]) is int for h in pdfs)
        assert all(len(h["spans"]) == 2 and len({s["locator"] for s in h["spans"]}) == 2 for h in pdfs)


def test_open_and_changes_report_exact_file_sha256(tmp_path, monkeypatch):
    for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
        monkeypatch.setenv(name, str(tmp_path / "no-model"))
    monkeypatch.setattr(Daemon, "_start_media", lambda self: False)
    buf, root = io.BytesIO(), tmp_path / "custody"
    written("Quarterly chart").save(buf, format="PNG")
    put(root, {"note.md": "# Note\n\nInitial figure.\n", "old.md": "# Old\n\nGone soon.\n", "chart.png": buf.getvalue()})
    digest = lambda rel: hashlib.sha256((root / rel).read_bytes()).hexdigest()
    with running(root) as live:
        first = until(lambda: live.state == "watching" and live.bundle, "indexed")
        txt_ptr = call(live, "atlas_map", query="Initial figure")[0]["hits"][0]["spans"][0]["ptr_id"]
        img_ptr = call(live, "atlas_map", modality="image")[0]["media"]["found"][0]["ptr_id"]
        for opened, rel in ((call(live, "atlas_open", ptr_id=txt_ptr)[0], "note.md"),
                            (call(live, "atlas_open", ptr_id=img_ptr)[0], "chart.png"),
                            (call(live, "atlas_open", ptr_id=img_ptr, render=True, allow_uninspected_visual=True)[0], "chart.png")):
            assert re.fullmatch(r"[0-9a-f]{64}", opened["file_sha256"]) and opened["file_sha256"] == digest(rel)
        put(root, {"note.md": "# Note\n\nUpdated figure.\n", "added.md": "# Added\n\nFresh entry.\n"})
        (root / "old.md").unlink()
        until(lambda: live.bundle.generation != first.generation and "added.md" in live.bundle.pin.source_obs
              and "old.md" not in live.bundle.pin.source_obs, "delta indexed")
        changes = call(live, "atlas_changes", since=first.cursor)[0]
        cur = {i["source_id"]: i for t in changes["transitions"] if t["current_ptr_ids"] != "unknown" for i in t["current_ptr_ids"]}
        assert cur["added.md"]["file_sha256"] == digest("added.md") and cur["note.md"]["file_sha256"] == digest("note.md")
        assert changes["summary"]["modified"][0]["file_sha256"] == digest("note.md") and "old.md" not in cur
        assert all("file_sha256" not in i for t in changes["transitions"] if t["retired_ptr_ids"] != "unknown" for i in t["retired_ptr_ids"])


def test_whole_video_overview_and_window_nav_withhold_secrets_including_at_release(shown, forgetful, monkeypatch):
    films, source = forgetful, forgetful.bundle.media_census.sources["tour.mp4"]
    monkeypatch.setattr(Daemon, "_keep_secrets", lambda self: None)
    whole, _ = call(films, "atlas_open", ptr_id=source.pointer)
    ov = whole["temporal_overview"]
    assert (ov["duration_ms"], ov["complete"], ov["measured_spans_ms"]) == (40_000, True, [[0, 40_000]])
    assert 1 <= len(ov["salient_windows"]) <= 4
    assert [w["start_ms"] for w in ov["salient_windows"]] == sorted(w["start_ms"] for w in ov["salient_windows"])
    assert all(w["end_ms"] - w["start_ms"] <= 15_000 and w["open_hint"] == "render=true" for w in ov["salient_windows"])

    mid, _ = shown("tour.mp4", 15_000, 20_000)
    assert mid["window_nav"] == {"previous_ptr_id": f"{source.pointer}#video:t=10000..15000",
                                 "next_ptr_id": f"{source.pointer}#video:t=20000..25000"}
    assert shown("tour.mp4", 0, 5000)[0]["window_nav"]["previous_ptr_id"] is None
    assert shown("tour.mp4", 35_000, 40_000)[0]["window_nav"]["next_ptr_id"] is None

    films.remember_secrets(source, [6000, 11_000])
    assert shown("tour.mp4", 15_000, 20_000)[0]["window_nav"]["previous_ptr_id"] == f"{source.pointer}#video:t=0..5000"
    films.remember_secrets(source, [1000])
    assert shown("tour.mp4", 15_000, 20_000)[0]["window_nav"]["previous_ptr_id"] is None
    barred_span, _ = shown("tour.mp4", 5000, 10_000)
    assert "open_hint" not in barred_span and barred_span["pixels"] == "withheld"
    films.secret_moments.clear()

    req = mcp_living._require_current
    target_ms = [17_000]
    monkeypatch.setattr(mcp_living, "_require_current",
                        lambda d, *a, **k: (films.remember_secrets(source, target_ms), req(d, *a, **k))[1])
    late_span, _ = shown("tour.mp4", 15_000, 20_000)
    assert "open_hint" not in late_span and late_span["pixels"] == "withheld"
    films.secret_moments.clear()
    late_whole, _ = call(films, "atlas_open", ptr_id=source.pointer)
    for w in late_whole["temporal_overview"]["salient_windows"]:
        if w["start_ms"] <= 17_000 < w["end_ms"]:
            assert "open_hint" not in w and w["pixels"] == "withheld"
    films.secret_moments.clear()
    target_ms[:] = [12_000]
    assert shown("tour.mp4", 15_000, 20_000)[0]["window_nav"]["previous_ptr_id"] == f"{source.pointer}#video:t=5000..10000"
    films.secret_moments.clear()
    assert shown("tour.mp4", 15_000, 20_000, render=True, allow_uninspected_visual=True)[0]["error"] == "media_changed"


def test_all_modality_skips_generic_dense_refinement_and_keyframe_source_names(films, monkeypatch):
    looked = []
    monkeypatch.setattr(Daemon, "look_closer", lambda self, bundle, tried, *a: (looked.append(tried), ({}, "unavailable"))[1])
    for q in ("energy in the harbour", "shift in the plan", "slide transition", "jittery hands"):
        call(films, "atlas_map", query=q, modality="all")
    assert not looked
    call(films, "atlas_map", query="tour jittery hands", modality="all")
    assert len(looked) == 1 and looked[0] and all(b - a <= 5000 for _, a, b in looked[0])

    b = films.bundle
    census, store = MediaCensus(b.generation), copy.deepcopy(b.media_obs)
    for s in b.media_census.sources.values():
        census.sources[s.source_id] = s
    census.update(b.generation, {**{s.source_id: (s.raw_sha256, 9) for s in b.media_census.sources.values()},
                                 "zebra-chart.png": ("a" * 64, 9)})
    store.add(census, census.sources["zebra-chart.png"], modality="image_ocr", locator="image",
              extractor_spec=media_worker.extractor_spec(), text_excerpt="quarterly figure")
    assert not [r for r in store.search("badge", census) if r["modality"] == "video_keyframe"]
    assert [r["source_id"] for r in store.search("zebra", census)] == ["zebra-chart.png"]
