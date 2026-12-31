"""Images, sound and PDF pages from the folder to the agent's reply: a running daemon, its real child processes and real
request lines. Only the recognizer of text is a stand-in, which knows pictures by their colour, except where it says so."""
import base64
import contextlib
import copy
import gc
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import wave
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import fitz
import pytest
from PIL import Image, ImageDraw, ImageFont

from atlas import daemon as daemon_module, embed, mcp_living, media_obs, media_worker, nli_worker, visual_open
from atlas.daemon import Daemon
from atlas.mcp_living import MAP_BUDGET, LivingSession, parse_place, read_descriptor
from atlas.mcp_orient import _reply_text
from atlas.media_obs import MediaObservationStore
from atlas.worker_sup import WorkerResult, WorkerSupervisor

REPO = Path(__file__).resolve().parents[2]
PATIENCE_S = 60.0  # a loaded machine is slow, not wrong
REAL_MODEL = os.environ.get(nli_worker.MODEL_DIR_ENV) and os.path.abspath(os.environ[nli_worker.MODEL_DIR_ENV])
SECRET = "hunter2" + "zebra"
SHOP = {
    "policy.md": "# Refund policy\n\nCustomers receive a full refund within thirty days of purchase.\n",
    "handbook.md": "# Refund handbook\n\nCustomers never receive a full refund within thirty days of purchase.\n",
}
READER = f"""
import numpy as np
from atlas import media_worker

def read(pixels):
    b, g, r = (pixels[..., i].astype(int) for i in range(3))
    red, teal = ((r > 200) & (g < 60) & (b < 60)).any(), ((r < 60) & (g > 90) & (b > 90)).any()
    text = "password = {SECRET}" if red else "Quarterly revenue chart by region" if teal else "Nothing much"
    return [([[0, 0], [9, 0], [9, 9], [0, 9]], text, 0.99)], None

media_worker.Recognizer._load = staticmethod(lambda: read)
raise SystemExit(media_worker.main())
"""
SCORER = """
import json, sys
request = json.load(sys.stdin)
print(json.dumps({"ok": True, "status": "ok", "custody": request["custody"], "model_spec": request["custody"]["model_spec"], "unscored": [],
    "results": [{"edge_id": p["edge_id"], "nli_contra": 0.9, "nli_entail": 0.05, "nli_neutral": 0.05, "premise_span": [0, len(p["premise"])],
        "hypothesis_span": [0, len(p["hypothesis"])]} for p in request["pairs"]]}))
"""
sha = lambda raw: hashlib.sha256(raw).hexdigest()


# --- files -----------------------------------------------------------------------------------

def picture(color="teal", fmt="PNG", size=(120, 80), **more):
    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, fmt, **more)
    return out.getvalue()


def wav(value=0):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams((1, 2, 8000, 0, "NONE", ""))
        w.writeframes(bytes([value, 0]) * 8000)
    return out.getvalue()


def pdf(*pages, note="", pictures=()):
    """A page for each text, "" for one without; `pictures` maps a page to the colour of an image on it."""
    doc = fitz.open()
    for n, text in enumerate(pages):
        page = doc.new_page()
        if text:
            page.insert_textbox((60, 60, 540, 800), text, fontsize=10)
        if color := dict(pictures).get(n):
            page.insert_image(fitz.Rect(100, 400, 300, 500), stream=picture(color))
    if note:
        doc[0].add_text_annot((400, 72), note)
        doc[0].insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(72, 90, 200, 110), "uri": "https://example.com/terms"})
    return doc.tobytes()


def form_pdf(text):
    """A page whose drawing is in a Form XObject, with selectable text beside it."""
    drawn = fitz.open()
    drawn.new_page(width=200, height=100).draw_rect(fitz.Rect(10, 10, 190, 90), color=(0, 0, 1), fill=(0, 0.5, 0.5))
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 60), text)
    page.show_pdf_page(fitz.Rect(60, 200, 460, 400), drawn, 0)
    return doc.tobytes()


def put(root, files):
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data if isinstance(data, bytes) else data.encode())


# --- a running daemon ------------------------------------------------------------------------

def until(check, what):
    deadline = time.monotonic() + PATIENCE_S
    while not (found := check()):
        assert time.monotonic() < deadline, f"timed out waiting until {what}"
        time.sleep(0.02)
    return found


@contextlib.contextmanager
def running(root, *options):
    place, args = parse_place("daemon", [str(root), "--poll-s", "0.2", "--encoder", "hash", *options], options=True)
    daemon = Daemon(place, vars(args))
    thread = threading.Thread(target=daemon.run)
    thread.start()
    try:
        yield daemon
    finally:
        daemon.stop()
        thread.join(PATIENCE_S)
        assert not thread.is_alive()


def install(folder, setattr_, setenv, *, scoring=False):
    put(folder, {"stand_in_media.py": READER, "stand_in_nli.py": SCORER, "model.onnx": "model", "tokenizer.json": "tokenizer"})
    setenv("PYTHONPATH", str(folder))
    setenv(embed.BGE_ONNX_ENV, str(folder / "none"))
    setattr_(daemon_module, "MEDIA_MODULE", "stand_in_media")
    if scoring:
        setenv(daemon_module.NLI_ENV, "1")
        setattr_(daemon_module, "NLI_MODULE", "stand_in_nli")
        model = nli_worker.Model(folder / "model.onnx", folder / "tokenizer.json", tuple(nli_worker.FIELDS.values()))
        setattr_(nli_worker, "find_model", lambda: model)
    else:
        setenv(nli_worker.MODEL_DIR_ENV, str(folder / "none"))


@pytest.fixture
def root(tmp_path, monkeypatch):
    install(tmp_path / "workers", monkeypatch.setattr, monkeypatch.setenv)
    put(tmp_path / "shop", SHOP)
    return tmp_path / "shop"


def request(daemon, tool, rid=1, **arguments):
    line = json.dumps({"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": tool, "arguments": arguments}})
    text = _reply_text(LivingSession(daemon, "one"), line.encode())
    result = json.loads(text)["result"]
    about = json.loads(result["content"][0]["text"])
    assert result["content"][0]["type"] == "text" and result["isError"] == ("error" in about)
    return about, result["content"][1:], len(text) + 1


def ask(daemon, tool, **arguments):
    return request(daemon, tool, **arguments)[0]


def shown(daemon, ptr_id, **more):
    """What is said about a picture that was asked for, after checking it against the PNG that came with it."""
    about, blocks, size = request(daemon, "atlas_open", ptr_id=ptr_id, render=True, **more)
    assert "error" not in about, about
    [block] = blocks
    png = base64.b64decode(block["data"])
    assert (block["type"], block["mimeType"]) == ("image", "image/png") and size <= 1024 * 1024
    assert sha(png) == about["render"]["png_sha256"] and about["verified"] is True and about["raw_sha256"] == about["file_sha256"]
    assert about["gen_cursor"] == daemon.bundle.cursor and about["ptr_id"] == ptr_id and about["source_id"] and about["trust_tier"] == "derived_untrusted"
    with Image.open(io.BytesIO(png)) as im:
        assert im.size == (about["render"]["width"], about["render"]["height"])
    return about


def refused(daemon, ptr_id, **more):
    about, blocks, _ = request(daemon, "atlas_open", ptr_id=ptr_id, **more)
    assert about.get("error") and about["hint"] and not blocks and SECRET not in json.dumps(about), about
    return about["error"]


def read_all(daemon):
    """Wait until nothing of the current files is left to be read."""
    def done():
        b = daemon.bundle
        return (b and daemon.state == "watching" and not daemon.media_due and daemon.media_job is None and b.media_census.sources.keys() >= {
            s for s in daemon.stats if media_obs.media_modality(s)} and all(
            daemon.media_seen.get(s, (None,))[0] == st for s, st in daemon.stats.items() if media_obs.media_modality(s) not in (None, "pdf"))
            and daemon._media_task(b) is None and b)
    return until(done, "all media are read")


def publish_media(daemon, change):
    """Apply `change(census, store)` and publish it on the single writer thread before returning."""
    def act():
        seen = daemon.bundle
        census, store = copy.copy(seen.media_census), daemon_module._own_copy(seen.media_obs)
        change(census, store)
        assert daemon._publish_media(seen, census, store)
    daemon._ask(act).result(PATIENCE_S)

def media_of(daemon, **arguments):
    return {(f["source_id"], f["locator"]): f for f in ask(daemon, "atlas_map", **arguments)["media"]["found"]}


def pointer(daemon, sid, locator="image"):
    return mcp_living._media_ptr(daemon.bundle.media_census.sources[sid], locator)


def text_pointers(daemon, sid):
    b = daemon.bundle
    return [mcp_living.make_ptr_id(b.cursor, int(u)) for u in b.pin._generation.source_to_units[sid]]


# --- the whole way ---------------------------------------------------------------------------

def test_pictures_and_pages_are_found_read_and_shown_and_their_secrets_are_not(root, monkeypatch):
    begun, start = [], WorkerSupervisor.try_start
    monkeypatch.setattr(WorkerSupervisor, "try_start", lambda self, module, request: begun.append(request) or start(self, module, request))
    put(root, {"chart.png": picture(), "photo.jpg": picture("white", "JPEG"), "screen.png": picture("red"),
               "scan.pdf": pdf("", "", pictures={0: "teal", 1: "red"}), "form.pdf": form_pdf("Shipping plan for the northern region"),
               "report.pdf": pdf("Annual report of the harbour", "The harbour closes in winter.", note="Check the totals")})
    with running(root) as daemon:
        b = read_all(daemon)
        for r in begun:  # one page or one file at a time, so that a slow computer is never cut off in the middle of many
            [task] = [t for kind in ("pdf_pages", "images", "audio_wavs", "videos") for t in r.get(kind, ())]
            assert len(task.get("pages", ())) <= 1
        assert {s for s in b.pin.source_obs} == {*SHOP, "scan.pdf", "form.pdf", "report.pdf"}  # nothing recognized became a source
        assert "media_not_indexed" not in b.coverage
        found = media_of(daemon, query="quarterly revenue region")
        assert {("chart.png", "image"), ("scan.pdf", "pdf:page=0")} <= found.keys()
        chart = found["chart.png", "image"]
        assert chart["pixels"] == "inspected" and "Quarterly revenue" in chart["text"] and chart["ptr_id"].startswith("mptr:")

        for sid, size in (("chart.png", (120, 80)), ("photo.jpg", (120, 80))):
            about = shown(daemon, pointer(daemon, sid))
            assert (about["source_id"], about["raw_sha256"], about["render"]["pixels"]) == (sid, sha((root / sid).read_bytes()), "inspected")
            assert (about["render"]["width"], about["render"]["height"]) == size and about["occurrence_id"] and about["media_rev"]
        for ptr_id in (pointer(daemon, "form.pdf", "pdf:page=0"), text_pointers(daemon, "form.pdf")[0]):
            about = shown(daemon, ptr_id, scope="unit", dpi=100)  # the scope of a text means nothing here
            assert about["render"]["effective_dpi"] == 100.0 and about["locator"] == "form.pdf#pdf:page=0"
        about = shown(daemon, found["scan.pdf", "pdf:page=0"]["ptr_id"])
        assert about["render"]["effective_dpi"] == 150.0 and about["page_nav"] == {
            "page_index": 0, "page_count": 2, "previous_page_ptr_id": None, "next_page_ptr_id": pointer(daemon, "scan.pdf", "pdf:page=1")}

        # What was recognized as a secret stays hidden, whatever the caller allows, and is nowhere told.
        for ptr_id in (pointer(daemon, "screen.png"), pointer(daemon, "scan.pdf", "pdf:page=1")):
            for allow in (False, True):
                assert refused(daemon, ptr_id, render=True, allow_uninspected_visual=allow) == "secret_refused"
        for more in ({"query": "password hunter2"}, {"modality": "image"}, {"modality": "pdf", "query": "scan"}, {}):
            assert SECRET not in json.dumps(ask(daemon, "atlas_map", **more))
        assert media_of(daemon, modality="image", query="screen")["screen.png", "image"]["pixels"] == "withheld"
        assert SECRET not in json.dumps(ask(daemon, "atlas_open", ptr_id=pointer(daemon, "screen.png")))

        read = ask(daemon, "atlas_open", ptr_id=chart["ptr_id"])  # the text alone
        assert read["observations"][0]["text"] == "Quarterly revenue chart by region" and read["raw_sha256"] == sha((root / "chart.png").read_bytes())
        for more, reason in (({"dpi": 151}, "visual_dpi_refused"), ({"dpi": 0}, "visual_dpi_refused")):
            assert refused(daemon, pointer(daemon, "form.pdf", "pdf:page=0"), render=True, **more) == reason
        assert refused(daemon, pointer(daemon, "form.pdf", "pdf:page=9"), render=True) == "visual_page_out_of_range"
        assert refused(daemon, b.media_census.sources["form.pdf"].pointer, render=True) == "invalid_pointer"
        assert refused(daemon, "mptr:" + "0" * 32, render=True) == "stale_media_pointer"
        assert refused(daemon, text_pointers(daemon, "policy.md")[0], render=True) == "visual_unsupported_type"
    kept = b"".join(p.read_bytes() for p in (root / ".atlas").rglob("*") if p.is_file() and p.name != "daemon.lock")
    assert SECRET.encode() not in kept


def test_notes_and_links_are_checked_in_the_file_as_it_is_now(root):
    put(root, {"report.pdf": pdf("Annual report of the harbour", "Page two", note="Check the totals")})
    with running(root) as daemon:
        read_all(daemon)
        first, second = text_pointers(daemon, "report.pdf")
        for ptr_id in (first, pointer(daemon, "report.pdf", "pdf:page=0")):
            about, blocks, _ = request(daemon, "atlas_open", ptr_id=ptr_id, verify_semantic=True)
            assert about["verified"] and not blocks and {o["kind"] for o in about["semantic_objects"]} == {"annot", "uri"}
            assert {"Check the totals", "https://example.com/terms"} <= {v for o in about["semantic_objects"] for v in o.values() if isinstance(v, str)}
            both = shown(daemon, ptr_id, verify_semantic=True)
            assert both["semantic_objects"] == about["semantic_objects"] and both["render"]["pixels"] == "inspected"  # a note's icon
        assert ask(daemon, "atlas_open", ptr_id=second, verify_semantic=True)["semantic_objects"] == []
        assert refused(daemon, text_pointers(daemon, "policy.md")[0], verify_semantic=True) == "semantic_unsupported_type"
        assert media_of(daemon, query="check totals")["report.pdf", "pdf:page=0"]["kind"] == "pdf_annot_link"
        old = daemon.bundle
        put(root, {"report.pdf": pdf("Annual report of the harbour", "Page two", note="Check the sums")})
        assert refused(daemon, first, verify_semantic=True) in ("stale_source", "stale_generation")
        until(lambda: daemon.bundle.generation != old.generation, "the edit is served")
        read_all(daemon)
        assert "Check the sums" in json.dumps(ask(daemon, "atlas_open", ptr_id=text_pointers(daemon, "report.pdf")[0], verify_semantic=True))


def test_what_was_read_is_not_read_again_after_a_restart(root, monkeypatch):
    put(root, {"chart.png": picture(), "book.pdf": pdf("The first page", "", "The third page", pictures={1: "teal"})})
    begun, start = [], WorkerSupervisor.try_start
    monkeypatch.setattr(WorkerSupervisor, "try_start", lambda self, module, request: begun.append(module) or start(self, module, request))
    with running(root) as daemon:
        before = read_all(daemon)
        assert len(begun) == 1 + 1 + 3 and before.media_obs.page_progress["book.pdf"][2] == [0, 1, 2]  # the picture, the signatures, the pages
    begun.clear()
    with running(root) as daemon:
        again = read_all(daemon)
        time.sleep(1.0)  # several more checks of the folder
        assert not begun and again.media_obs.observations == before.media_obs.observations
        assert {("chart.png", "image"), ("book.pdf", "pdf:page=1")} <= media_of(daemon, query="quarterly revenue").keys()


def test_a_folder_of_nothing_but_media_is_served_and_its_changes_make_no_generation(tmp_path, root):
    only = tmp_path / "album"
    put(only, {"chart.png": picture(), "talk.wav": wav()})
    with running(only) as daemon:
        first = read_all(daemon)
        assert not first.pin.source_obs and ask(daemon, "atlas_map")["media"]["files"] == {"image": 1, "audio": 1}
        old = pointer(daemon, "chart.png")
        shown(daemon, old)
        assert refused(daemon, pointer(daemon, "talk.wav", "audio"), render=True) == "visual_unsupported_type"
        heard = ask(daemon, "atlas_open", ptr_id=pointer(daemon, "talk.wav", "audio"))["observations"][0]
        assert heard["transcript_text"] is None and heard["abstention"] == "acoustic_activity_only"

        put(only, {"chart.png": picture("white")})
        assert refused(daemon, old, render=True, allow_uninspected_visual=True) in ("stale_source", "stale_media_pointer", "media_changed")
        until(lambda: daemon.bundle.media_census.media_rev > first.media_census.media_rev, "the edit is listed")
        now = read_all(daemon)
        assert now.generation == first.generation and not now.journal.transitions and now.pin is first.pin
        assert refused(daemon, old, render=True) == "stale_media_pointer"
        assert not media_of(daemon, query="quarterly revenue", modality="image")
        new = pointer(daemon, "chart.png")
        assert shown(daemon, new)["raw_sha256"] == sha(picture("white"))

        (only / "chart.png").unlink()
        until(lambda: "chart.png" not in daemon.bundle.media_census.sources, "the withdrawal is listed")
        assert refused(daemon, new, render=True) == "stale_media_pointer"
        put(only, {"chart.png": picture("white")})  # the same bytes again are another life of the file
        until(lambda: "chart.png" in daemon.bundle.media_census.sources, "it is listed again")
        read_all(daemon)
        again = pointer(daemon, "chart.png")
        assert again != new and refused(daemon, new, render=True) == "stale_media_pointer" and shown(daemon, again)
        assert daemon.bundle.generation == first.generation
    with running(only) as daemon:
        until(lambda: daemon.current_bundle(0.1), "it is served again")
        assert pointer(daemon, "chart.png") == again and shown(daemon, again)["render"]["pixels"] == "inspected"


def rebuilt(root):
    """The index is gone, and what was kept of media lies beside a new one, as after a rebuild from nothing."""
    index = root / ".atlas"
    for path in index.iterdir():
        if path.name not in ("media_census.v1.json", "media_obs.v1.json"):
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    assert (index / "media_obs.v1.json").exists() and not (index / "manifest.json").exists()


@pytest.mark.parametrize("change", ["policy", "rebuilt", "rebuilt and stopped", "history"])
def test_a_secret_found_before_is_never_shown_after_the_rules_or_the_index_changed(root, monkeypatch, change):
    put(root, {"screen.png": picture("red"), "chart.png": picture(), "scan.pdf": pdf("", "", pictures={0: "teal", 1: "red"})})
    defaults = MediaObservationStore.__init__.__kwdefaults__
    with monkeypatch.context() as patch:
        if change == "policy":
            patch.setitem(defaults, "policy_digest", "a" * 64)
        with running(root) as daemon:
            before = read_all(daemon)
            assert shown(daemon, pointer(daemon, "chart.png"))["render"]["pixels"] == "inspected"
    monkeypatch.setattr(Daemon, "_start_media", lambda self: False)  # nothing is read anew
    if change.startswith("rebuilt"):
        rebuilt(root)
    if change == "rebuilt and stopped":  # before any picture was digested: what is saved then still names the secret
        with monkeypatch.context() as patch:
            patch.setattr(Daemon, "_list_media", lambda self, room=0: None)
            with running(root) as daemon:
                until(lambda: daemon.current_bundle(0.1), "it is served")
                assert "screen.png" not in daemon.bundle.media_census.sources
    with running(root) as daemon:
        until(lambda: daemon.current_bundle(0.1), "it is served")
        if change == "policy":
            assert daemon.sidecars["media_obs"] == "policy_mismatch" and not daemon.bundle.media_obs.observations
        elif change != "history":
            assert daemon.sidecars["media_obs"] == ("generation_mismatch" if change == "rebuilt" else "ok")
            assert daemon.bundle.generation != before.generation and not daemon.bundle.media_obs.observations
            until(lambda: {"screen.png", "chart.png"} <= daemon.bundle.media_census.sources.keys(), "they are listed")
        else:  # as when the ONNX index replaces the first one
            b = daemon.bundle
            other = b.generation._replace(lineage="ef" * 8)
            census, store = daemon._moved_media(b.media_census, b.media_obs, other, b.pin.source_obs, daemon.stats)
            assert census.sources["screen.png"].occurrence_id != b.media_census.sources["screen.png"].occurrence_id
            assert store.pixel_inspection(census, "screen.png", "image") == "secret" and not store.observations
            assert store.pixel_inspection(census, "chart.png", "image") is None and b.media_obs.observations
            return
        for allow in (False, True):
            for ptr_id in (pointer(daemon, "screen.png"), pointer(daemon, "scan.pdf", "pdf:page=1")):
                assert refused(daemon, ptr_id, render=True, allow_uninspected_visual=allow) == "secret_refused"
        # What was called clean under other rules has to be read again.
        assert refused(daemon, pointer(daemon, "chart.png"), render=True) == "visual_uninspected_pixels"
        assert shown(daemon, pointer(daemon, "chart.png"), allow_uninspected_visual=True)["render"]["pixels"] == "uninspected"
        put(root, {"screen.png": picture("white")})  # the secret was in other bytes
        until(lambda: daemon.bundle.media_census.sources["screen.png"].raw_sha256 == sha(picture("white")), "the edit is listed")
        assert shown(daemon, pointer(daemon, "screen.png"), allow_uninspected_visual=True)["render"]["pixels"] == "uninspected"


def test_a_transient_cold_start_stat_failure_preserves_a_secret(root, monkeypatch):
    put(root, {"screen.png": picture("red")})
    with running(root) as daemon:
        read_all(daemon)
    rebuilt(root)
    monkeypatch.setattr(Daemon, "_start_media", lambda self: False)
    readable, stat = threading.Event(), Daemon._stat

    def transient(self, path):
        if path == "screen.png" and not readable.is_set():
            return None
        return stat(self, path)

    monkeypatch.setattr(Daemon, "_stat", transient)
    with running(root) as daemon:
        served = until(lambda: daemon.current_bundle(0.1), "the cold index is served")
        assert "screen.png" not in served.media_census.sources
        assert served.media_obs.pixel_verdicts["screen.png"] == [None, sha(picture("red")), {"image": "secret"}]
        readable.set()
        until(lambda: "screen.png" in daemon.bundle.media_census.sources, "the file can be examined")
        assert refused(daemon, pointer(daemon, "screen.png"), render=True, allow_uninspected_visual=True) == "secret_refused"


def test_a_page_of_which_no_signature_can_be_made_is_not_cleared_by_its_text(root, monkeypatch):
    put(root, {"plan.pdf": pdf("The plan of the harbour")})
    with running(root) as daemon:
        read_all(daemon)
        page = pointer(daemon, "plan.pdf", "pdf:page=0")
        assert shown(daemon, page)["render"]["pixels"] == "text_scanned"
        b, store = daemon.bundle, daemon_module._own_copy(daemon.bundle.media_obs)
        assert store.page_sig_hints["plan.pdf"]["0"] != "unknown"
        store.page_sig_hints["plan.pdf"]["0"] = "unknown"
        daemon.bundle = b._replace(media_obs=store)
        for ptr_id in (page, text_pointers(daemon, "plan.pdf")[0]):
            assert refused(daemon, ptr_id, render=True) == "visual_uninspected_pixels"
            assert shown(daemon, ptr_id, allow_uninspected_visual=True)["render"]["pixels"] == "uninspected"

        # Without the note that these very bytes were read, a signature may be of others: the page is looked at now.
        store = daemon_module._own_copy(store)
        store.page_progress.clear()
        daemon.bundle = b._replace(media_obs=store)
        monkeypatch.setattr(Daemon, "_start_media", lambda self: False)
        assert shown(daemon, page)["render"]["pixels"] == "text_scanned"
        monkeypatch.setattr(media_worker, "page_forms", lambda page, deadline: None)
        assert refused(daemon, page, render=True) == "visual_uninspected_pixels"


@pytest.mark.parametrize("what, error", [("generation", "stale_generation"), ("media_rev", "media_changed"), ("policy", "media_changed"),
                                         ("extractor", "media_changed"), ("source", "media_changed")])
def test_a_picture_is_released_only_if_all_it_was_made_from_is_still_served(root, monkeypatch, what, error):
    put(root, {"chart.png": picture(), "plan.pdf": pdf("The plan of the harbour")})
    with running(root) as daemon:
        served = read_all(daemon)
        monkeypatch.setattr(Daemon, "_start_media", lambda self: False)
        census, more = copy.copy(served.media_census), {}
        if what == "generation":  # the cursor shows only the beginning of the digest
            digest = served.generation.manifest_sha256
            more["generation"] = served.generation._replace(manifest_sha256=digest[:-1] + ("0" if digest[-1] != "0" else "1"))
            assert more["generation"].cursor == served.cursor
        elif what == "media_rev":
            census.media_rev += 1
            more["media_census"] = census
        elif what == "policy":
            more["media_obs"] = daemon_module._own_copy(served.media_obs)
            more["media_obs"].policy_digest = "b" * 64
        elif what == "source":
            census.sources = {s: e._replace(occurrence_id=e.occurrence_id + 1) for s, e in census.sources.items()}
            more["media_census"] = census

        for name, ptr_id in (("render_image", pointer(daemon, "chart.png")), ("render_pdf_page", pointer(daemon, "plan.pdf", "pdf:page=0")),
                             ("render_pdf_page", text_pointers(daemon, "plan.pdf")[0])):
            render = getattr(visual_open, name)
            assert shown(daemon, ptr_id)

            def meanwhile(*args, **named):
                out = render(*args, **named)
                daemon.bundle = daemon.bundle._replace(**more)
                if what == "extractor":
                    patch.setattr(media_worker, "extractor_spec", lambda: "media.v2:other")
                return out

            with monkeypatch.context() as patch:
                patch.setattr(visual_open, name, meanwhile)
                assert refused(daemon, ptr_id, render=True) == error
            daemon.bundle = served


def test_a_map_rechecks_an_empty_media_result_when_media_appears(root, monkeypatch, capsys):
    with running(root) as daemon:
        first, find, looked = read_all(daemon), mcp_living._media, []
        assert not first.media_census.sources

        def meanwhile(daemon, bundle, args, **more):
            found = find(daemon, bundle, args, **more)
            looked.append(found)
            if len(looked) == 1:
                assert found is None or not found["found"]
                put(root, {"chart.png": picture()})
                until(lambda: "chart.png" in daemon.bundle.media_census.sources, "the new media is listed")
                def add(census, store):  # what the process that reads media would find: it does not begin while somebody waits
                    store.add(census, census.sources["chart.png"], modality="image_ocr", locator="image",
                              text_excerpt="Quarterly revenue chart by region", extractor_spec=media_worker.extractor_spec(),
                              metadata={"ocr_status": "ok", "time_s": 0.0})
                publish_media(daemon, add)
                until(lambda: any(r["source_id"] == "chart.png" and "Quarterly revenue" in r["text_excerpt"]
                                  for r in daemon.bundle.media_obs.observations.values()), "the new media is listed and read")
            return found

        with monkeypatch.context() as patch:
            patch.setattr(mcp_living, "_media", meanwhile)
            answer = ask(daemon, "atlas_map", query="quarterly revenue chart")
        assert "media could not be told" not in capsys.readouterr().err  # where a failure of `meanwhile` would end up
        assert len(looked) == 2
        assert {(f["source_id"], f["locator"]) for f in looked[1]["found"]} == {("chart.png", "image")}
        assert answer["error"] == "stale_cursor" and "chart.png" not in json.dumps(answer)
        assert "chart.png" in read_all(daemon).media_census.sources  # now it is read for real
        answer = ask(daemon, "atlas_map", query="quarterly revenue chart")
        assert {(f["source_id"], f["locator"]) for f in answer["media"]["found"]} == {("chart.png", "image")}


def test_a_map_uses_ocr_published_while_it_is_running(root, monkeypatch, capsys):
    monkeypatch.setattr(Daemon, "_start_media", lambda self: False)
    put(root, {"chart.png": picture()})
    with running(root) as daemon:
        until(lambda: daemon.bundle and "chart.png" in daemon.bundle.media_census.sources, "the picture is listed")
        first, find, looked = daemon.bundle, mcp_living._media, []
        stat = daemon.stats["chart.png"]

        def meanwhile(daemon, bundle, args, **more):
            found = find(daemon, bundle, args, **more)
            looked.append(found)
            if len(looked) == 1:
                assert found is None
                def add(census, store):
                    store.add(census, census.sources["chart.png"], modality="image_ocr", locator="image",
                              text_excerpt="Quarterly revenue chart by region", extractor_spec=media_worker.extractor_spec(),
                              metadata={"ocr_status": "ok", "time_s": 0.0})
                publish_media(daemon, add)
                assert daemon.stats["chart.png"] == stat
            return found

        monkeypatch.setattr(mcp_living, "_media", meanwhile)
        answer = ask(daemon, "atlas_map", query="quarterly revenue")
        assert "media could not be told" not in capsys.readouterr().err
        assert daemon.stats["chart.png"] == stat
        assert len(looked) == 2 and daemon.bundle.generation == first.generation
        assert {(f["source_id"], f["locator"]) for f in answer["media"]["found"]} == {("chart.png", "image")}


def test_a_map_never_tells_of_media_that_changed_while_it_was_made(root, monkeypatch, capsys):
    put(root, {"chart.png": picture()})
    with running(root) as daemon:
        first, find, told = read_all(daemon), mcp_living._media, []

        def meanwhile(daemon, bundle, args, **more):
            told.append(find(daemon, bundle, args, **more))
            if len(told) == 1:
                put(root, {"chart.png": picture("white")})
                until(lambda: daemon.bundle.media_census.media_rev > bundle.media_census.media_rev, "the edit is listed")
            return told[-1]

        with monkeypatch.context() as patch:
            patch.setattr(mcp_living, "_media", meanwhile)
            answer = ask(daemon, "atlas_map", query="quarterly revenue chart refund")
        assert "media could not be told" not in capsys.readouterr().err
        assert "Quarterly revenue" in json.dumps(told[0]) and "Quarterly revenue" not in json.dumps(answer) and len(told) == 1
        assert answer["error"] == "stale_cursor" and daemon.bundle.generation == first.generation

        def always(daemon, bundle, args, **more):
            census = copy.copy(bundle.media_census)
            census.media_rev += 1
            daemon.bundle = daemon.bundle._replace(media_census=census)
            return find(daemon, bundle, args, **more)

        read_all(daemon)
        monkeypatch.setattr(mcp_living, "_media", always)
        answer = ask(daemon, "atlas_map", query="quarterly revenue chart refund")
        assert "media could not be told" not in capsys.readouterr().err
        assert answer["error"] == "media_changed" and answer["hint"] and "media" not in answer


def test_a_map_evicts_media_replaced_at_the_same_stat(root, monkeypatch, capsys):
    put(root, {"chart.png": picture()})
    with running(root) as daemon:
        first, find, told = read_all(daemon), mcp_living._media, []
        monkeypatch.setattr(Daemon, "_start_media", lambda self: False)
        stat = daemon.stats["chart.png"]

        def meanwhile(daemon, bundle, args, **more):
            told.append(find(daemon, bundle, args, **more))
            if len(told) == 1:
                assert "Quarterly revenue" in json.dumps(told[0])
                def replace(census, store):
                    source = census.sources["chart.png"]
                    census.update(census.generation, {"chart.png": ("0" * 64, source.byte_len)})
                    store.on_corpus_delta(census.generation, census)
                publish_media(daemon, replace)
                assert daemon.stats["chart.png"] == stat
            return told[-1]

        monkeypatch.setattr(mcp_living, "_media", meanwhile)
        answer = ask(daemon, "atlas_map", query="quarterly revenue chart refund")
        assert "media could not be told" not in capsys.readouterr().err
        assert daemon.stats["chart.png"] == stat
        assert len(told) == 2 and "Quarterly revenue" not in json.dumps(answer)
        assert not answer.get("media", {}).get("found") and {h["source_id"] for h in answer["hits"]} == set(SHOP)
        assert daemon.bundle.generation == first.generation


@pytest.mark.parametrize("inline", [None, 1])  # with little room after a check, quiet time digests the others
def test_an_edit_that_neither_size_nor_time_shows_is_found_when_everything_is_read_again(root, monkeypatch, inline):
    if inline:
        monkeypatch.setattr(daemon_module, "INLINE_MEDIA_BYTES", inline)
    made = lambda color, text: {"chart.png": picture(color, compress_level=0), "other.png": picture(color, size=(90, 90), compress_level=0),
                                "third.png": picture(color, size=(80, 90), compress_level=0), "plan.pdf": pdf(text, note="Check " + text[:4])}
    old, new = made("teal", "Open in the summer"), made("white", "Shut in the winter")
    assert {s: len(raw) for s, raw in old.items()} == {s: len(raw) for s, raw in new.items()}
    put(root, old)
    with running(root, "--reconcile-every", "3") as daemon:
        before = read_all(daemon)
        pointers = {sid: pointer(daemon, sid, "pdf:page=0" if sid.endswith("pdf") else "image") for sid in old}
        seen = {sid: daemon._stat(sid) for sid in old}
        for sid, raw in new.items():
            (moved := root.parent / "moved").write_bytes(raw)
            os.utime(moved, ns=(seen[sid][0], seen[sid][0]))

            def replaced():
                with contextlib.suppress(PermissionError):  # the daemon has it open
                    os.replace(moved, root / sid)
                    return True
            until(replaced, "it is replaced")
        assert {sid: daemon._stat(sid) for sid in old} == seen
        until(lambda: all(daemon.bundle.media_census.sources[sid].raw_sha256 == sha(raw) for sid, raw in new.items()), "the edits are found")
        assert not before.media_obs.observations.keys() & daemon.bundle.media_obs.observations.keys()
        assert all(refused(daemon, ptr_id, render=True) == "stale_media_pointer" for ptr_id in pointers.values())
        now = read_all(daemon)
        assert "Quarterly revenue" not in json.dumps(list(now.media_obs.observations.values())) and "Check Shut" in json.dumps(
            ask(daemon, "atlas_open", ptr_id=pointer(daemon, "plan.pdf", "pdf:page=0"), verify_semantic=True))
        assert not daemon.media_again - daemon.media_seen.keys()


def test_reading_everything_again_is_put_off_while_it_rests_and_never_left_out(root):
    old, new = (picture(color, compress_level=0) for color in ("teal", "white"))
    put(root, {"chart.png": old})
    with running(root, "--reconcile-every", "1000000") as daemon:
        read_all(daemon)
        listed = lambda: daemon.bundle.media_census.sources["chart.png"].raw_sha256
        daemon.media_rest, seen = time.monotonic() + 3600, daemon._stat("chart.png")
        daemon.reconcile_every = 1
        until(lambda: daemon.wake.set() or daemon.media_owed, "a full check falls into the rest")
        daemon.reconcile_every = 1000000  # and no other follows
        (moved := root.parent / "moved").write_bytes(new)
        os.utime(moved, ns=(seen[0], seen[0]))
        os.replace(moved, root / "chart.png")
        assert daemon._stat("chart.png") == seen
        tick = daemon.last_tick
        until(lambda: daemon.wake.set() or daemon.last_tick > tick + 0.5, "it goes on checking")
        assert listed() == sha(old) and daemon.media_owed
        daemon.media_rest = 0.0
        until(lambda: daemon.wake.set() or listed() == sha(new), "the edit is found after the rest")


def test_notes_that_are_not_kept_any_more_are_not_reported_as_none(root, monkeypatch):
    put(root, {"report.pdf": pdf("Annual report of the harbour", "Page two", note="Check the totals")})
    with running(root) as daemon:
        served = read_all(daemon)
        monkeypatch.setattr(Daemon, "_start_media", lambda self: False)
        noted, bare = (pointer(daemon, "report.pdf", f"pdf:page={n}") for n in (0, 1))
        assert ask(daemon, "atlas_open", ptr_id=noted, verify_semantic=True)["semantic_objects"]
        store = daemon_module._own_copy(served.media_obs)
        while any(r["modality"] == "pdf_annot_link" for r in store.observations.values()):
            store._shed()
        assert served.media_obs.page_progress["report.pdf"][2] == [0, 1]  # what is being served is not changed by it
        daemon.bundle = served._replace(media_obs=store)
        for ptr_id in (noted, text_pointers(daemon, "report.pdf")[0]):
            assert refused(daemon, ptr_id, verify_semantic=True) == refused(daemon, ptr_id, verify_semantic=True, render=True) == "semantic_not_read"
        assert ask(daemon, "atlas_open", ptr_id=bare, verify_semantic=True)["semantic_objects"] == []  # known to have none

        cut = daemon_module._own_copy(served.media_obs)
        [(at, record)] = [(i, r) for i, r in cut.observations.items() if r["modality"] == "pdf_annot_link"]
        cut.observations[at] = {**record, "metadata": {**record["metadata"], "truncated": True}}
        daemon.bundle = served._replace(media_obs=cut)
        some = ask(daemon, "atlas_open", ptr_id=noted, verify_semantic=True)
        assert some["semantic_objects"] and some["semantic_objects_incomplete"] is True


def test_no_pdf_is_read_into_memory_before_there_is_a_place_for_it(root, monkeypatch):
    put(root, {"report.pdf": pdf("Annual report of the harbour", note="Check the totals")})
    with running(root) as daemon:
        read_all(daemon)
        page, reads, opened = pointer(daemon, "report.pdf", "pdf:page=0"), [], daemon.media_file

        class Watched:
            def __init__(self, stream):
                self.stream = stream

            def read(self, *size):
                reads.append(size)
                return self.stream.read(*size)

        @contextlib.contextmanager
        def watched(sid):
            with opened(sid) as (stream, size):
                yield Watched(stream), size

        monkeypatch.setattr(daemon, "media_file", watched)
        with monkeypatch.context() as patch:
            patch.setattr(visual_open, "SLOT_WAIT_S", 0.05)
            with visual_open.visual_slot():
                assert shown(daemon, page) and reads  # one request takes one place, not two
                reads.clear()
                with visual_open.visual_slot():
                    for more in ({"render": True}, {"verify_semantic": True}, {}):
                        assert refused(daemon, page, **more) == "visual_busy" and not reads
        assert refused(daemon, page, render=True, dpi=0) == "visual_dpi_refused"  # a refusal gives its place back too
        with ThreadPoolExecutor(6) as many:
            assert all(many.map(lambda _: shown(daemon, page), range(12)))
        assert all(visual_open._slots.acquire(blocking=False) for _ in range(visual_open.MAX_CONCURRENT_VISUAL))
        for _ in range(visual_open.MAX_CONCURRENT_VISUAL):
            visual_open._slots.release()


def test_a_timed_out_running_pdf_keeps_its_visual_slot_until_it_finishes(root, monkeypatch):
    put(root, {"report.pdf": pdf("Annual report of the harbour")})
    with running(root) as daemon:
        read_all(daemon)
        monkeypatch.setattr(Daemon, "_start_media", lambda self: False)
        page, render = pointer(daemon, "report.pdf", "pdf:page=0"), daemon.render_page
        started, finish = threading.Event(), threading.Event()

        def slow(*args, **named):
            started.set()
            assert finish.wait(PATIENCE_S)
            return render(*args, **named)

        monkeypatch.setattr(daemon, "render_page", slow)
        jobs, submit = [], daemon.pdf.submit

        def submitting(*args, **named):
            job = submit(*args, **named)
            jobs.append(job)
            return job

        monkeypatch.setattr(daemon.pdf, "submit", submitting)
        monkeypatch.setattr(mcp_living, "PDF_WAIT_S", 0.05)
        with ThreadPoolExecutor(1) as calls:
            timed_out = calls.submit(refused, daemon, page, render=True)
            assert started.wait(PATIENCE_S)
            try:
                assert timed_out.result(PATIENCE_S) == "busy"
                assert visual_open._slots.acquire(blocking=False)  # hold the one slot that is still free
                extra = visual_open._slots.acquire(blocking=False)
                if extra:
                    visual_open._slots.release()
                visual_open._slots.release()
                assert not jobs[-1].done()
                assert not extra  # the running PDF still owns the other slot
            finally:
                finish.set()

            def both_slots():
                first = visual_open._slots.acquire(blocking=False)
                second = first and visual_open._slots.acquire(blocking=False)
                if second:
                    visual_open._slots.release()
                if first:
                    visual_open._slots.release()
                return bool(second)

            until(both_slots, "the finished PDF releases its slot")


def test_pixels_nobody_read_need_consent_and_a_secret_found_meanwhile_still_counts(root, monkeypatch):
    monkeypatch.setattr(Daemon, "_start_media", lambda self: False)
    put(root, {"screen.png": picture("red"), "mixed.pdf": pdf("The plan of the harbour", pictures={0: "teal"})})
    with running(root) as daemon:
        until(lambda: daemon.bundle and "screen.png" in daemon.bundle.media_census.sources, "it is listed")
        ptr_id, page = pointer(daemon, "screen.png"), text_pointers(daemon, "mixed.pdf")[0]
        for uninspected in (ptr_id, page):
            assert refused(daemon, uninspected, render=True) == "visual_uninspected_pixels"
        assert shown(daemon, page, allow_uninspected_visual=True)["render"]["pixels"] == "uninspected"
        assert ask(daemon, "atlas_open", ptr_id=ptr_id)["observations"] == []
        assert refused(daemon, page, verify_semantic=True) == "semantic_not_read"
        assert daemon.bundle.coverage["media_not_indexed"] == {"image": 1}

        render = visual_open.render_image

        def found_meanwhile(*args, **more):
            out, b = render(*args, **more), daemon.bundle
            store = daemon_module._own_copy(b.media_obs)
            store.add(b.media_census, b.media_census.sources["screen.png"], modality="image_ocr", locator="image", extractor_spec="t",
                      metadata={"secret_hits": 1})
            daemon.bundle = b._replace(media_obs=store)
            return out

        monkeypatch.setattr(visual_open, "render_image", found_meanwhile)
        assert refused(daemon, ptr_id, render=True, allow_uninspected_visual=True) == "secret_refused"


def test_media_never_displaces_what_was_found_in_text(root):
    put(root, {f"docs/{i:02}.md": f"# Revenue {i}\n\n" + f"Quarterly revenue chart notes for region {i}. " * 30 for i in range(25)})
    with running(root) as daemon:
        until(lambda: daemon.bundle and not daemon.bundle.tensions.needs_reconcile, "it is searched")
        same = lambda: [(h["source_id"], [s["locator"] for s in h["spans"]], h.get("scope")) for h in ask(
            daemon, "atlas_map", query="quarterly revenue chart", k=20)["hits"]]
        before = same()
        put(root, {f"charts/{'long-name-' * 8}{i}.png": picture(size=(100 + i, 60)) for i in range(8)})
        until(lambda: len(daemon.bundle.media_census.sources) == 8, "they are listed")
        read_all(daemon)
        assert same() == before
        for more in ({}, {"modality": "image"}, {"modality": "image", "k": 20}, {"k": 1}, {"query": ""}):
            answer, _, size = request(daemon, "atlas_map", **{"query": "quarterly revenue chart", **more})
            assert size <= MAP_BUDGET
        found = ask(daemon, "atlas_map", query="quarterly revenue chart", modality="image", k=5)
        assert len(found["media"]["found"]) == 5 and not found["hits"] and "render=true" in found["hint"]


@pytest.mark.skipif(media_obs.ocr_backend() is None, reason="no text recognition is installed")
def test_a_password_in_a_screenshot_is_found_by_the_real_recognizer(root, monkeypatch):
    monkeypatch.setattr(daemon_module, "MEDIA_MODULE", "atlas.media_worker")

    def written(*lines):
        im, out = Image.new("RGB", (700, 60 * len(lines) + 40), "white"), io.BytesIO()
        for n, text in enumerate(lines):
            ImageDraw.Draw(im).text((20, 20 + 60 * n), text, fill="black", font=ImageFont.load_default(32))
        im.save(out, "PNG")
        return out.getvalue()

    put(root, {"login.png": written("Server settings", f"password = {SECRET}"), "plan.png": written("Harbour opening hours")})
    with running(root) as daemon:
        read_all(daemon)
        assert refused(daemon, pointer(daemon, "login.png"), render=True, allow_uninspected_visual=True) == "secret_refused"
        assert shown(daemon, pointer(daemon, "plan.png"))["render"]["pixels"] == "inspected"
        assert ("plan.png", "image") in media_of(daemon, query="harbour opening")


# --- one slot for two kinds of work ----------------------------------------------------------

def test_scoring_and_reading_take_turns_and_nothing_is_lost_while_the_slot_is_taken(tmp_path, root, monkeypatch):
    install(tmp_path / "workers", monkeypatch.setattr, monkeypatch.setenv, scoring=True)
    monkeypatch.setattr(daemon_module, "BATCH_PAIRS", 1)
    put(root, {f"rule{i}.md": f"# Rule {i}\n\nParcels of kind {i} are {'never ' * (i % 2)}returned within {i // 2 + 3} days of delivery.\n" for i in range(8)})
    put(root, {f"chart{i}.png": picture(size=(100 + i, 60)) for i in range(4)})
    asked, turned_away, scored, wanted = [], [], [], []
    start, merge, find, go = WorkerSupervisor.try_start, daemon_module.Daemon._merge_scores, daemon_module._similar_pairs, threading.Event()

    def starting(self, module, request):
        if len(asked) in (0, 3, 4) and turned_away.count(len(asked)) < 2:  # another process still has the slot
            turned_away.append(len(asked))
            daemon.wake.set()
            busy = Future()
            busy.set_result(WorkerResult(False, "busy", error="another worker is running"))
            return busy
        asked.append(module)
        return start(self, module, request)

    def merging(self):
        batch = self.job and self.job[2]
        merge(self)
        if batch and self.job is None:
            scored.extend(pair for pair, _ in batch.values())

    monkeypatch.setattr(WorkerSupervisor, "try_start", starting)
    monkeypatch.setattr(Daemon, "_merge_scores", merging)
    monkeypatch.setattr(daemon_module, "_similar_pairs", lambda *args: wanted.append(find(*args)) or list(wanted[-1]))
    worker = Daemon._start_worker
    monkeypatch.setattr(Daemon, "_start_worker", lambda self: go.is_set() and worker(self))
    with running(root) as daemon:
        until(lambda: daemon.bundle and len(daemon.bundle.media_census.sources) == 4 and not daemon.bundle.tensions.needs_reconcile, "both are due")
        go.set()
        read_all(daemon)
        until(lambda: daemon.pairs == (daemon.bundle.generation, []) and daemon.job is None, "all pairs are scored")
    [(pairs, _)] = wanted
    assert len(pairs) >= 4 and sorted(scored) == sorted(pairs) and len(turned_away) == 6  # each exactly once
    turns = asked[:2 * min(asked.count("stand_in_nli"), asked.count("stand_in_media"))]
    assert len(turns) >= 8 and all(a != b for a, b in zip(turns, turns[1:])), asked


def test_a_job_refused_after_it_was_given_its_pairs_returns_them(tmp_path, root, monkeypatch):
    install(tmp_path / "workers", monkeypatch.setattr, monkeypatch.setenv, scoring=True)
    late, start = [], WorkerSupervisor.try_start

    def starting(self, module, request):
        if module == "stand_in_nli" and not late:
            late.append(Future())
            return late[0]
        return start(self, module, request)

    monkeypatch.setattr(WorkerSupervisor, "try_start", starting)
    with running(root) as daemon:
        until(lambda: daemon.job, "a job is given its pairs")
        late[0].set_result(WorkerResult(False, "busy"))
        until(lambda: [e for e in daemon.bundle.tensions.edges.values() if e["kind"].startswith("nli_")], "they are scored after all")


def test_media_is_read_while_scoring_cannot_be_started_and_no_pair_is_lost(tmp_path, root, monkeypatch):
    install(tmp_path / "workers", monkeypatch.setattr, monkeypatch.setenv, scoring=True)
    put(root, {"chart.png": picture()})
    refusals, mended, start = [], threading.Event(), WorkerSupervisor.try_start

    def starting(self, module, request):
        if module == "stand_in_nli" and not mended.is_set():
            refusals.append(request["pairs"])
            (future := Future()).set_result(WorkerResult(False, "start_failed", error="can't start new thread"))
            return future
        return start(self, module, request)

    monkeypatch.setattr(WorkerSupervisor, "try_start", starting)
    with running(root) as daemon:
        read_all(daemon)
        until(lambda: len(refusals) > 1, "it is tried again")
        assert daemon.pairs[1] and all(pairs == refusals[0] for pairs in refusals)
        mended.set()
        until(lambda: [e for e in daemon.bundle.tensions.edges.values() if e["kind"].startswith("nli_")], "they are scored after all")


# --- documents -------------------------------------------------------------------------------

def test_one_pdf_supersedes_another_until_it_is_withdrawn_or_replaced(root):
    claims = lambda: {(e["src"]["source_id"], e["dst"]["source_id"], e["channel"]) for e in daemon.bundle.tensions.edges.values()
                      if e["kind"] == "explicit_supersession"}
    new = pdf("Tariff of 2026", "This document supersedes tariff-2019.pdf.")
    put(root, {"tariff-2019.pdf": pdf("Tariff of 2019"), "tariff-2026.pdf": new})
    expected = {("tariff-2026.pdf", "tariff-2019.pdf", "VERIFIED")}
    with running(root) as daemon:
        until(lambda: daemon.bundle and claims() == expected, "the claim is found")
        [verified] = ask(daemon, "atlas_map", view="conflicts", query="tariff")["verified"]
        assert verified["kind"] == "supersedes" and "supersedes tariff-2019.pdf" in ask(daemon, "atlas_open", ptr_id=verified["src"]["ptr_id"])["text"]
        (root / "tariff-2026.pdf").unlink()
        until(lambda: not claims() and "tariff-2026.pdf" not in daemon.bundle.pin.source_obs, "it is withdrawn")
        put(root, {"tariff-2026.pdf": new})
        until(lambda: claims() == expected, "it is back")
        put(root, {"tariff-2026.pdf": pdf("Tariff of 2026", "This document stands alone.")})
        until(lambda: not claims() and daemon.bundle.pin.source_obs["tariff-2026.pdf"]["content_sha256"] == sha(
            (root / "tariff-2026.pdf").read_bytes()), "the claim went with the text that made it")
        put(root, {"tariff-2026.pdf": new})
        until(lambda: claims() == expected, "the claim is found again")
        put(root, {"tariff-2019.pdf": pdf("Tariff of 2019, second printing")})
        until(lambda: daemon.bundle.pin.source_obs["tariff-2019.pdf"]["content_sha256"] == sha(
            (root / "tariff-2019.pdf").read_bytes()) and claims() == expected, "the claim is about the file of that name")


HEADER = ("CONFIDENTIAL. This document and everything in it belongs to the harbour authority and is meant only for the person it was "
          "sent to. If you are not that person, you must not read, copy or pass on any part of it, and you are asked to tell the sender "
          "and to destroy every copy at once. The authority accepts no liability for any loss that comes from the use of this document, "
          "and nothing in it is an offer or a promise unless it is confirmed in writing by the board.")


@pytest.mark.skipif(not REAL_MODEL, reason=f"{nli_worker.MODEL_DIR_ENV} names no local model")
def test_clauses_behind_a_long_equal_header_are_compared_by_what_they_say(root, monkeypatch):
    assert len(HEADER.encode()) > 375
    monkeypatch.setenv(nli_worker.MODEL_DIR_ENV, REAL_MODEL)
    monkeypatch.setenv(daemon_module.NLI_ENV, "1")
    monkeypatch.setattr(Daemon, "_start_media", lambda self: False)
    put(root, {"north.pdf": pdf(f"{HEADER}\n\nThe supplier may terminate the contract at any time."),
               "south.pdf": pdf(f"{HEADER}\n\nThe supplier may not terminate the contract at any time.")})
    with running(root) as daemon:
        until(lambda: daemon.bundle and daemon.bundle.tensions.edges and daemon.pairs == (daemon.bundle.generation, []) and daemon.job is None,
              "they are scored")
        found = ask(daemon, "atlas_map", view="conflicts", query="supplier terminate contract")["candidates"]
        assert found and all(c["kind"] == "possible_contradiction" and c["channel"] == "CANDIDATE" for c in found)
        assert {"terminate the contract" in c[side]["quote"] and "CONFIDENTIAL" not in c[side]["quote"]
                for c in found[:1] for side in ("src", "dst")} == {True}


def test_an_opened_page_names_its_neighbours(root):
    put(root, {"book.pdf": pdf("The first page", "The second page", "", "The fourth page"), "other.pdf": pdf("Another book")})
    with running(root) as daemon:
        until(lambda: daemon.current_bundle(0.1), "it is served")
        first, second, fourth = text_pointers(daemon, "book.pdf")
        blank = pointer(daemon, "book.pdf", "pdf:page=2")  # it has no text, only a picture
        nav = lambda ptr_id, **more: ask(daemon, "atlas_open", ptr_id=ptr_id, **more)
        for index, ptr_id, before, after in ((0, first, None, second), (1, second, first, blank), (3, fourth, blank, None)):
            for scope in ("auto", "unit"):
                opened = nav(ptr_id, scope=scope)
                assert opened["page_nav"] == {"page_index": index, "page_count": 4, "previous_page_ptr_id": before, "next_page_ptr_id": after}
                assert opened["scope"]["complete"] and opened["continuation"] is None
        page = shown(daemon, blank, allow_uninspected_visual=True)
        assert page["locator"] == "book.pdf#pdf:page=2" and page["page_nav"]["page_index"] == 2
        assert shown(daemon, second, allow_uninspected_visual=True)["page_nav"] == nav(second)["page_nav"]
        assert nav(first, max_chars=5)["page_nav"]["next_page_ptr_id"] == second and nav(first, max_chars=5)["continuation"]
        [alone] = text_pointers(daemon, "other.pdf")
        assert nav(alone)["page_nav"] == {"page_index": 0, "page_count": 1, "previous_page_ptr_id": None, "next_page_ptr_id": None}
        assert "page_nav" not in nav(text_pointers(daemon, "policy.md")[0])
        daemon.extracts.clear()
        assert nav(second)["page_nav"]["page_count"] == 4 == nav(second)["page_nav"]["page_count"]  # extracted, then remembered


# --- the command an agent starts -------------------------------------------------------------

def test_the_server_command_passes_the_choice_of_encoder_and_containers_on(root):
    line = lambda n, method, **params: json.dumps({"jsonrpc": "2.0", "id": n, "method": method, "params": params}) + "\n"
    told = line(1, "initialize", protocolVersion="2025-06-18") + line(2, "tools/list")
    run = lambda *options, given=told: subprocess.run([sys.executable, "-B", "-m", "atlas.entrypoint", *options], input=given, cwd=REPO,
                                                      text=True, capture_output=True, timeout=90, env={**os.environ, "PYTHONPATH": str(REPO)})
    model = root.parent / "no-such-model.onnx"
    try:
        served = run("mcp", str(root), "--encoder", "hash", "--no-containers")
        assert served.returncode == 0 and [json.loads(r)["id"] for r in served.stdout.splitlines()] == [1, 2], served.stderr
        until(lambda: (root / ".atlas/living.v1.json").exists() and json.loads((root / ".atlas/living.v1.json").read_bytes()) == {
            "containers": False, "encoder": "hash"}, "the choice is recorded")
        again = run("mcp", str(root), "--containers")
        assert again.returncode == 0 and "atlas stop" in again.stderr and len(again.stdout.splitlines()) == 2
        assert run("stop", str(root)).returncode == 0
    finally:
        if read_descriptor(root / ".atlas"):
            run("stop", str(root))
    for wrong in (["--encoder", "onnx"], ["--encoder", "hash", "--onnx-model", str(model)], ["--encoder", "other"]):
        refused_ = run("mcp", str(root), *wrong)
        assert refused_.returncode == 2 and not refused_.stdout and "atlas mcp: error" in refused_.stderr
    _, args = parse_place("mcp", [str(root), "--onnx-model", "m.onnx", "--containers"], options=True)
    assert mcp_living.daemon_options(args)[-3:] == ["--encoder=onnx", f"--onnx-model={os.path.abspath('m.onnx')}", "--containers"]


# --- memory ----------------------------------------------------------------------------------

def test_four_rounds_of_everything_leave_no_memory_behind(tmp_path, record_property):
    pytest.importorskip("psutil")
    run = subprocess.run([sys.executable, "-B", __file__, str(tmp_path)], cwd=REPO, text=True, capture_output=True, timeout=240,
                         env={**os.environ, "PYTHONPATH": str(REPO)})
    assert run.returncode == 0, run.stderr[-4000:]
    found = json.loads(run.stdout.splitlines()[-1])
    print(found, "residual KiB:", (found["after"] - found["before"]) / 1024)
    record_property("residual_bytes", found["after"] - found["before"])
    assert found["rounds"] == 4 and min(found["scored"], found["read"], found["shown"], found["refused"]) >= 4
    assert found["after"] - found["before"] <= 2 * 2**20, found


def measure(folder):
    """In a process of its own: resident bytes before and after four rounds of scoring, reading media, pictures, refusals and
    damaged files, once other rounds have warmed it up."""
    import psutil

    install(folder / "workers", setattr, os.environ.__setitem__, scoring=True)
    root, did = folder / "shop", {"scored": 0, "read": 0, "shown": 0, "refused": 0}
    put(root, {**SHOP, "screen.png": picture("red"), "scan.pdf": pdf("", "The harbour", pictures={0: "teal"}),
               "damaged.png": picture(size=(300, 200))[:60], "damaged.wav": b"RIFF" + b"\0" * 500})
    merge, keep = Daemon._merge_scores, Daemon._publish_media

    def merging(self):
        job = self.job
        merge(self)
        did["scored"] += bool(job and self.job is None and job[0].result().ok)

    def keeping(self, seen, census, store):
        did["read"] += (out := keep(self, seen, census, store)) and store is not None and census is seen.media_census
        return out

    Daemon._merge_scores, Daemon._publish_media = merging, keeping
    with running(root) as daemon:
        def rounds(first, last):
            for n in range(first, last):
                put(root, {"chart.png": picture(size=(400 + n, 300))})
                until(lambda: "chart.png" in daemon.stats and daemon.stats["chart.png"] == daemon._stat("chart.png"), "it is seen")
                scored = did["scored"]
                daemon.scored, daemon.pairs = set(), (None, [])
                read_all(daemon)
                until(lambda: daemon.wake.set() or did["scored"] > scored, "a round is scored")
                for ptr_id in (pointer(daemon, "chart.png"), pointer(daemon, "scan.pdf", "pdf:page=0")):
                    shown(daemon, ptr_id)
                    did["shown"] += 1
                for sid, reason in (("screen.png", "secret_refused"), ("damaged.png", "visual_input_malformed")):
                    assert refused(daemon, pointer(daemon, sid), render=True, allow_uninspected_visual=True) == reason
                    did["refused"] += 1
                assert request(daemon, "atlas_map", query="quarterly revenue")[0]["media"]["found"]
            until(lambda: daemon.job is None and daemon.media_job is None, "nothing runs")
            gc.collect()
            return psutil.Process().memory_info().rss

        before = rounds(0, 5)
        did.update(dict.fromkeys(did, 0))
        after = rounds(5, 9)
        print(json.dumps({"before": before, "after": after, "rounds": 4, **did}))


if __name__ == "__main__":
    measure(Path(sys.argv[1]))
