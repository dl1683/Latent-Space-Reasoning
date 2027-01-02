"""Tensions between sources: what may be called verified, and that no edge outlives the bytes it was read from."""
import copy
import hashlib
import io
import json
import time
import zipfile
from collections.abc import Mapping

import pytest

from atlas import extract, tensions, traces
from atlas.nli_worker import FIELDS, compute_nli_model_spec
from atlas.tensions import SourceFacts, TensionStore
from atlas.traces import Generation

GEN = Generation("a" * 32, 1, 1, "1" * 64)
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def corpus(files):
    docs = {s: d if isinstance(d, bytes) else d.encode() for s, d in files.items()}
    return docs, {s: sha(d) for s, d in docs.items()}


def build(files, gen=GEN, **more):
    docs, active = corpus(files)
    store = TensionStore(gen)
    store.report = store.reconcile_full(docs, active, **more)
    return store


class Lazy(Mapping):
    """Files, or extracted texts, that are read when asked for, as a daemon's are. `reads` lists every request."""

    def __init__(self, files, get=None):
        self.files, self.get_one, self.reads = files, get or files.__getitem__, []

    def __getitem__(self, sid):
        self.reads.append(sid)
        return self.get_one(sid)

    def __iter__(self):
        return iter(self.files)

    def __len__(self):
        return len(self.files)


def found(store, channel=None, kind=None):
    return sorted((e["src"]["source_id"], e["dst"]["source_id"], e["channel"], e["kind"]) for e in store.query_edges(channel=channel)
                  if kind in (None, e["kind"]))


def check_witnesses(store, files):
    docs, active = corpus(files)
    for e in store.query_edges():
        for end in (e["src"], e["dst"]):
            raw = docs[end["source_id"]]
            assert end["sha256"] == active[end["source_id"]] == sha(raw)
            assert end["digest"] == sha(raw if end["span"] is None else raw[slice(*end["span"])])


def docx(body, name="word/document.xml"):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name, f'<w:document xmlns:w="{W_NS}"><w:body>{body}</w:body></w:document>')
    return buf.getvalue()


OLD_PY = ("import warnings\n\n\n@deprecated('use fetch')\ndef load(path, mode='r'):\n    return path\n\n\n"
          "def fetch(path):\n    return path\n\n\ndef dump(x):\n    warnings.warn('gone soon', DeprecationWarning)\n\n\n"
          "def tune(x=None):\n    if x:\n        warnings.warn('x is ignored', DeprecationWarning)\n")
FILES = {
    "docs/new.md": "# Travel policy 2024 é\n\nThis policy supersedes [the old policy](old.md).\n\nSee `../pkg/old.py` and guide.md.\n",
    "docs/old.md": "# Travel policy 2023\n\nFlights over six hours.\n",
    "docs/guide.md": "Guide\n\nRules are in old.md, and REC-2024-7 lists the owners.\n",
    "docs/record.md": "Document ID: REC-2024-7\n\nOwners by region.\n",
    "pkg/__init__.py": "",
    "pkg/old.py": OLD_PY,
    "app.py": "from pkg.old import load\n\nload('x')\n",
    "contract.docx": docx('<w:p><w:r><w:t>Net </w:t></w:r><w:del w:id="1" w:author="Kim" w:date="2024-05-01T10:00:00Z"><w:r><w:delText>30'
                          '</w:delText></w:r></w:del><w:ins w:id="2" w:author="Kim" w:date="2024-05-01T10:00:00Z"><w:r><w:t>45</w:t></w:r>'
                          "</w:ins><w:r><w:t> days</w:t></w:r></w:p>"),
}


def test_each_verified_kind_is_witnessed_by_exact_bytes_at_both_ends():
    store = build(FILES)
    V = "VERIFIED"
    assert found(store) == sorted([
        ("docs/new.md", "docs/old.md", V, "explicit_supersession"), ("docs/new.md", "pkg/old.py", V, "explicit_reference"),
        ("docs/new.md", "docs/guide.md", V, "explicit_reference"), ("docs/guide.md", "docs/old.md", V, "explicit_reference"),
        ("docs/guide.md", "docs/record.md", V, "explicit_reference"), ("app.py", "pkg/old.py", V, "ast_deprecation_witness"),
        *[("contract.docx", "contract.docx", V, "ooxml_track_changes")] * 2])
    check_witnesses(store, FILES)
    by = {(e["src"]["source_id"], e["dst"]["source_id"]): e for e in store.query_edges()}
    claim, call, record = by["docs/new.md", "docs/old.md"], by["app.py", "pkg/old.py"], by["docs/guide.md", "docs/record.md"]
    assert claim["src"]["quote"] == "This policy supersedes [the old policy](old.md)" and claim["dst"]["quote"] == "# Travel policy 2023"
    assert (call["src"]["quote"], call["detail"]) == ("load('x')", {"symbol": "pkg.old.load", "marker": "decorator"})
    assert call["dst"]["quote"].startswith("@deprecated('use fetch') def load") and record["dst"]["quote"] == "Document ID: REC-2024-7"


@pytest.mark.parametrize("text", [
    "This policy does not supersede old.md.", "This policy does not\nsupersede old.md.", "This is not replacing old.md.",
    "This policy was adopted without repealing old.md.", "This policy is not superseded by old.md.",
    "This policy never replaces old.md.", "This policy doesn’t replace old.md.", "This policy supersedes nothing in old.md.",
    "This policy (e.g. Region X) does not, i.e. Not yet, supersede old.md.", "Supersedes: none (old.md still applies)",
    "This policy cannot be superseded by old.md.", "Neither this policy nor its annex supersedes old.md.",
    "This policy does not:\n- supersede old.md", "| Supersedes | nothing; see old.md |", "old.md is not superseded by this policy.",
    "# This module is not a thing that\n# replaces: old.md"])
def test_a_negated_cue_is_never_a_verified_supersession(text):
    store = build({"new.md": f"Policy B\n\n{text}\n", "old.md": "Policy A\n"})
    assert not found(store, "VERIFIED", "explicit_supersession")
    assert found(store, "VERIFIED") == [("new.md", "old.md", "VERIFIED", "explicit_reference")]  # it does name the file


@pytest.mark.parametrize("text, newer", [
    ("This policy supersedes old.md.", True), ("Supersedes: old.md", True), ("- **Replaces:** [Policy A](old.md)", True),
    ("Status: Superseded by [Policy A](old.md)", False), ("superseded_by: old.md", False), ("Policy B replaces `old.md`.", True),
    ("This document hereby repeals and replaces the previous policy (old.md).", True), ("| Supersedes | old.md |", True),
    ("This policy has been replaced by old.md.", False), ("old.md is superseded by this policy.", True),
    ("new.md supersedes old.md.", True), ("These guidelines supersede old.md.", True), ("Doc No. 5.\nThis policy supersedes old.md.", True)])
def test_an_explicit_supersession_points_from_the_newer_source_to_the_older(text, newer):
    store = build({"new.md": f"# Policy B\n{text}\n", "old.md": "Policy A\n"})
    ends = ("new.md", "old.md") if newer else ("old.md", "new.md")
    assert found(store) == [(*ends, "VERIFIED", "explicit_supersession")]


@pytest.mark.parametrize("text", [
    "If approved, this policy supersedes old.md.", "This policy may replace old.md.", "This policy supersedes section 3 of old.md.",
    "This policy supersedes [old rules](old.md#section-3).", "This class replaces the loader in old.md.", "The new loader replaces old.md.",
    "This policy replaces old.md's annex.", "This policy partially supersedes old.md.", "We replace old.md with something.",
    "This policy will supersede old.md.", "Does this policy supersede old.md?", "This command replaces old.md."])
def test_a_hedged_partial_or_unattributed_supersession_is_only_a_candidate(text):
    store = build({"new.md": f"Policy B\n\n{text}\n", "old.md": "Policy A\n"})
    assert not found(store, "VERIFIED", "explicit_supersession")
    assert found(store, "CANDIDATE", "explicit_supersession") and found(store, "VERIFIED", "explicit_reference")


@pytest.mark.parametrize("text", [
    "Not true:\nSupersedes: old.md", "Not true:\n\nSupersedes: old.md", "Not true:\n\n1. Supersedes: old.md",
    "None of the following holds:\n\n- Status: final\n- Supersedes: old.md",
    "It is not the case that:\n\nThis policy supersedes old.md.", "## Not true\n\nThis policy supersedes old.md.",
    "This policy supersedes old.md. This is not true."])
def test_a_denial_reaches_the_lines_it_introduces(text):
    store = build({"new.md": f"Policy B\n\n{text}\n", "old.md": "Policy A\n"})
    assert not found(store, kind="explicit_supersession") and found(store, "VERIFIED", "explicit_reference")


@pytest.mark.parametrize("text", ["## False:\n\n1. Supersedes: old.md", "> Not true:\n\n- Supersedes: old.md"])
def test_markdown_markers_do_not_hide_a_denial_header(text):
    store = build({"new.md": f"Policy B\n\n{text}\n", "old.md": "Policy A\n"})
    assert not found(store, "VERIFIED", "explicit_supersession")
    assert found(store, "VERIFIED", "explicit_reference")


@pytest.mark.parametrize("text", [
    "This policy supersedes old.md?", "This policy supersedes old.md?\n\nNo.", "This policy supersedes old.md? Yes, it does.",
    "This policy supersedes old.md?\n- Yes", "Supersedes: old.md?", '"This policy supersedes old.md?"', "This policy supersedes `old.md`?!",
    "~~This policy supersedes old.md.~~", "The following is false:\n| Supersedes | old.md |", "The annex, which in no way\n\nsupersedes old.md."])
def test_a_question_or_a_withdrawn_claim_is_never_verified(text):
    store = build({"new.md": f"Policy B\n\n{text}\n", "old.md": "Policy A\n"})
    assert not found(store, "VERIFIED", "explicit_supersession") and found(store, "VERIFIED", "explicit_reference")


@pytest.mark.parametrize("text", [
    "Approval: not required\nSupersedes: old.md", "Who is this for?\n\nThis policy supersedes old.md.", "Not in scope:\n- travel\n\nIntro.\n\nSupersedes: old.md"])
def test_a_denial_or_question_about_something_else_does_not_count(text):
    assert found(build({"new.md": f"Policy B\n\n{text}\n", "old.md": "Policy A\n"})) == [
        ("new.md", "old.md", "VERIFIED", "explicit_supersession")]


def test_a_verified_supersession_shows_its_cue_and_its_reference():
    pad = "the earlier document and all previous versions and the former policy and the old standard and "
    for n in range(1, 13):
        files = {"new.md": f"# Policy B\n\nThis policy hereby supersedes {pad * n}old.md and that is so {'for every office ' * 30}.\n", "old.md": "Policy A\n"}
        store = build(files)
        check_witnesses(store, files)
        (edge,) = [e for e in store.query_edges() if e["kind"] == "explicit_supersession"]
        if edge["channel"] == "VERIFIED":
            raw = files["new.md"].encode()[slice(*edge["src"]["span"])]
            assert b"supersedes" in raw and b"old.md" in raw and "supersedes" in edge["src"]["quote"] and "old.md" in edge["src"]["quote"]
            assert len(raw) <= tensions.MAX_WITNESS and len(edge["src"]["quote"]) <= tensions.MAX_CLAIM_QUOTE
    assert edge["channel"] == "CANDIDATE"  # by now they are too far apart to be shown together


def test_a_reference_must_name_exactly_one_active_source():
    store = build({"a/log.md": "third.md supersedes b.md. See https://x.org/b.md, gone.md, xb.md, LICENSE and a/b.md; also AB-12 and CD-34.",
                   "a/b.md": "B", "a/third.md": "Third", "a/LICENSE": "Terms", "a/a/b.md": "Other", "x.md": "Doc ID: AB-12", "y.md": "ID: AB-12",
                   "z.md": "ID: CD-34", "sp.md": '"My Plan.md" and [p](a%2Fb.md)', "My Plan.md": "Plan", "Plan.md": "Not this"})
    assert found(store) == sorted((a, b, "VERIFIED", "explicit_reference") for a, b in (
        ("a/log.md", "a/b.md"), ("a/log.md", "a/third.md"), ("a/log.md", "z.md"), ("sp.md", "My Plan.md"), ("sp.md", "a/b.md")))


@pytest.mark.parametrize("header", ["Document code ABC/SOP/2026-01", "  Document code              ABC/SOP/2026-01  ",
                                    "Document code: ABC/SOP/2026-01", "Code: abc-sop-2026-01"])
@pytest.mark.parametrize("cited", ["ABC/SOP/2026-01", "abc-sop-2026-01"])
def test_a_document_code_is_found_without_a_colon_and_in_either_spelling(header, cited):
    files = {"old.md": f"Leave procedure\n\n{header}\nVersion   1.0\n", "new.md": f"Leave 2027\n\nThis circular supersedes {cited}.\n",
             "see.md": f"Notes\n\nRead it with {cited} at hand.\n"}
    store = build(files)
    assert found(store) == [("new.md", "old.md", "VERIFIED", "explicit_supersession"), ("see.md", "old.md", "VERIFIED", "explicit_reference")]
    check_witnesses(store, files)
    assert all(e["dst"]["quote"] == " ".join(header.split()) for e in store.query_edges())
    files["twin.md"] = "Copy\n\nDocument code   Abc-Sop/2026-01\n"  # a second owner, however it is spelt, ends both claims
    docs, active = corpus(files)
    store.update_incremental({"twin.md": docs["twin.md"]}, [], active)
    assert not found(store) and not found(build(files))


@pytest.mark.parametrize("line", ["Document code review-2 is done by two people.", "Number of COVID-19 cases", "No COVID-19", "Code utf-8",
                                  "Document code peer-review", "The document code ABC/SOP/2026-01", "Code: UTF-8 is required for text files",
                                  "Document code ABC/1+X", "Document code ABC/1@archive", "Code: ABC/1+X", "Document code: ABC/1@archive",
                                  "Document ID: ABC/1+X", "Document ID: ABC/1.2@archive"])
def test_ordinary_words_declare_no_identifier(line):
    assert tensions._identifiers(f"Title\n\n{line}\n") == ()


@pytest.mark.parametrize("ending", ["+X", "@archive", " is required"])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_an_identifier_is_not_read_from_a_line_that_the_head_cuts(ending, newline):
    line = "Document code ABC/1"
    for over in range(-2, len(line) + 3):  # where the head ends, counted from the end of `line`
        text = "x" * (tensions.HEAD_CHARS - len(line) - len(newline) + over) + newline + line + ending + newline
        assert tensions._identifiers(text) == ()
    whole = "x" * (tensions.HEAD_CHARS - len(line) - len(newline)) + newline + line
    assert tensions._identifiers(whole) == tensions._identifiers(whole + "\nMore\n") == ("ABC/1",)


@pytest.mark.parametrize("cited, names", [
    *((c, True) for c in ("ABC/1", "(ABC/1)", "ABC/1.", "[ABC/1](gone.md)", "`ABC/1`", "**ABC/1**", "“ABC/1”", "ABC/1's", "abc-1,", "ABC/1: it")),
    *((c, False) for c in ("ABC/1+X", "ABC/1@archive", "ABC/1=X", "ABC/1$X", "ABC/1-X", "ABC/1/X", "ABC/1.2", "ABC/1.2+X", "ABC/1.2@archive", "ABC/12"))])
def test_a_mention_is_the_whole_identifier(cited, names):
    store = build({"old.md": "Old rules\n\nDocument code: ABC/1\n", "new.md": f"New rules\n\nRead it with {cited} at hand.\n"})
    assert found(store) == [("new.md", "old.md", "VERIFIED", "explicit_reference")] * names


def test_secrets_leave_no_quote_and_no_fingerprint():
    key = "ghp_abcdefghijklmnopqrstuvwxyz0123456789"
    store = build({"a.md": f"Notes\n\nToken {key} is used by b.md here.\n", "b.md": f"password: hunter2xyz {key}\n",
                   "c.md": "Notes\n\nSee b.md.\n", f"{key}.md": "See b.md."})
    ((src, dst, *_),) = found(store)
    assert (src, dst) == ("c.md", "b.md") and store.query_edges()[0]["dst"]["span"] is None
    assert key.encode() not in store._encode() and b"hunter2" not in store._encode()


def test_only_an_unambiguous_call_of_a_marked_symbol_is_verified():
    call = lambda text: found(build({"pkg/__init__.py": "", "pkg/old.py": OLD_PY, "pkg/two.py": (
        "try:\n    from x import deprecated\nexcept ImportError:\n    deprecated = id\n@deprecated\ndef f(): ...\ndef f(a): ...\n"), "app.py": text}),
        kind="ast_deprecation_witness")
    hit = lambda channel, dst="pkg/old.py": [("app.py", dst, channel, "ast_deprecation_witness")]
    for text in ("import pkg.old\npkg.old.load(1)", "from pkg import old as o\no.dump(1)", "from .pkg.old import load\nload(1)",
                 "def g():\n    from pkg.old import load\n    return load(1)", "from pkg.old import load as l\nclass A:\n    def m(self): l(1)"):
        assert call(text) == hit("VERIFIED"), text
    for text in ("from pkg.old import load\ndef g(load):\n    load(1)", "from pkg.old import load\nload = 1\nload(1)",
                 "from pkg.old import load\nfrom y import *\nload(1)", "try:\n    from pkg.old import load\nexcept E:\n    load = None\nload(1)",
                 "from pkg.old import load\n[load(1) for load in x]", "from pkg.old import load\ndef g():\n    global load\n    load = 1\nload(1)",
                 "from pkg.old import tune\ntune(1)"):  # the last is deprecated only for some arguments
        assert call(text) == hit("CANDIDATE"), text
    assert call("from pkg.two import f\nf()") == hit("CANDIDATE", "pkg/two.py")  # two definitions
    for text in ("from pkg.old import fetch\nfetch(1)", "from other.old import load\nload(1)", "x.load(1)", "from pkg.old import load\n",
                 "def load(): ...\nload()"):
        assert call(text) == [], text


def deprecated_calls(api, app):
    return [e["channel"] for e in build({"api.py": api, "app.py": app}).query_edges() if e["kind"] == "ast_deprecation_witness"]


WARN = "def f(*a):\n    {}\n"
CALL = "import api\napi.f()\n"


@pytest.mark.parametrize("api, sure", [
    ("import warnings\n" + WARN.format("warnings.warn('x', DeprecationWarning)"), True),
    ("import warnings as w\n" + WARN.format("w.warn('x', category=PendingDeprecationWarning)"), True),
    ("from warnings import warn\n" + WARN.format("warn(DeprecationWarning('x'))"), True),
    ("def f(*a):\n    import warnings\n    warnings.warn('x', DeprecationWarning, stacklevel=2)\n", True),
    ("import logging\nlogger = logging.getLogger()\n" + WARN.format("logger.warn(DeprecationWarning)"), False),
    ("import logging\nlogger = logging.getLogger()\n" + WARN.format("logger.warn('x', DeprecationWarning)"), False),
    (WARN.format("warnings.warn('x', DeprecationWarning)"), False),  # nothing says what `warnings` is
    ("import warnings\nwarnings = object()\n" + WARN.format("warnings.warn('x', DeprecationWarning)"), False),
    ("import warnings\nDeprecationWarning = UserWarning\n" + WARN.format("warnings.warn('x', DeprecationWarning)"), False),
    ("import warnings\n" + WARN.format("warnings.warn(DeprecationWarning)"), False),  # the message, not the category
    ("import warnings\nwarnings.warn = print\n" + WARN.format("warnings.warn('x', DeprecationWarning)"), False),
    ("import warnings\ndef f(*a):\n    if a: return 1\n    warnings.warn('x', DeprecationWarning)\n", False),
    ("@deprecated\ndef f(*a): ...\n", True), ("from typing_extensions import deprecated\n@deprecated('x')\ndef f(*a): ...\n", True),
    ("try:\n    from warnings import deprecated\nexcept ImportError:\n    from typing_extensions import deprecated\n@deprecated('x')\ndef f(*a): ...\n", True),
    ("import warnings\n@warnings.deprecated('x')\ndef f(*a): ...\n", True), ("import typing_extensions as t\n@t.deprecated('x')\nclass f: ...\n", True),
    ("@router.deprecated('x')\ndef f(*a): ...\n", False), ("deprecated = id\n@deprecated\ndef f(*a): ...\n", False)])
def test_only_a_real_deprecation_marker_verifies(api, sure):
    assert deprecated_calls(api, CALL) == ["VERIFIED" if sure else "CANDIDATE"]


@pytest.mark.parametrize("app", [
    "import api\napi.f = print\napi.f()\n", "import api\ndef g():\n    api.f = print\napi.f()\n", "import api\ndel api.f\napi.f()\n",
    "import api\nfrom api import f\napi.f = print\nf()\n", "import api\nsetattr(api, 'f', print)\napi.f()\n",
    "import api\nsetattr(api, name, print)\napi.f()\n", "import api\ndef test_g(monkeypatch):\n    monkeypatch.setattr('api.f', print)\n    api.f()\n",
    "import api\nvars(api)['f'] = print\napi.f()\n", "import api\nalias = api\nalias.f = print\napi.f(1)\n",
    "import api\napi.f(*x)\n", "import api\napi.f(**x)\n", "import api\napi.f(1, 2, 3)\n"])
def test_a_rebound_starred_or_unfitting_call_stays_a_candidate(app):
    api = "import warnings\ndef f(a=1):\n    warnings.warn('x', DeprecationWarning)\n"
    assert deprecated_calls(api, app) == ["CANDIDATE"]
    assert deprecated_calls(api, "import api\nclass A:\n    def g(self):\n        self.f = 1\n        setattr(self, 'f', 2)\n        api.f(1)\n") == ["VERIFIED"]


@pytest.mark.parametrize("head, name", [("async def fetch_everything", "async def fetch_everything"), ("async  def  é_all", "async def é_all"),
                                         ("class Loader", "class Loader"), ("def f", "def f")])
def test_the_witness_of_a_definition_holds_its_marker_and_whole_name(head, name):
    long = "use the other one instead, " * 12
    body = "()" if "def" in head else ""
    for mark, before, after in (("@deprecated", f"@deprecated\n{head}{body}: ...\n", ""), ("@deprecated", f"@deprecated('{long}')\n{head}{body}: ...\n", "")) + ((
            "DeprecationWarning", "import warnings\n", f"{head}{body}:\n    '{long}'\n    warnings.warn('x', DeprecationWarning)\n"),) * ("def" in head):
        files = {"api.py": before + after, "app.py": f"import api\napi.{head.split()[-1]}()\n"}
        store = build(files)
        check_witnesses(store, files)
        (edge,) = store.query_edges()
        raw = files["api.py"].encode()[slice(*edge["dst"]["span"])].decode()
        assert edge["channel"] == "VERIFIED" and head in raw and mark in raw
        assert name in edge["dst"]["quote"] and mark in edge["dst"]["quote"]


def test_a_signature_mismatch_is_always_a_candidate():
    api = ("def f(a, b=1, *, c=0): ...\ndef star(*args, **kw): ...\n@wraps(f)\ndef deco(a): ...\nimport typing\n@typing.overload\ndef over(a): ...\n"
           "def over(a, b): ...\n")
    call = lambda text: [(e["channel"], e["detail"]["reason"]) for e in build(
        {"api.py": api, "app.py": f"from api import *\nfrom api import f, star, deco, over\n{text}\n"}).query_edges()]
    for text, reason in (("f(1, 2, 3)", "too_many_positional"), ("f(1, z=1)", "unknown_keyword"), ("f()", "missing_argument"),
                         ("f(1, a=2)", "multiple_values"), ("deco(1, 2)", "too_many_positional"),
                         ("f(1, 2, 3, *x)", "too_many_positional")):
        assert call(text) == [("CANDIDATE", reason)], text
    for text in ("f(1)", "f(a=1)", "f(*x)", "f(**x)", "star(1, 2, z=3)", "over(1, 2, 3)"):
        assert call(text) == [], text


@pytest.mark.parametrize("text, reason", [
    ("positional(x=1)", "unknown_keyword"), ("positional()", "missing_argument"), ("kwonly()", "missing_argument")])
def test_call_binding_covers_positional_only_and_required_keyword_only(text, reason):
    api = "def positional(x, /): ...\ndef kwonly(*, x): ...\n"
    edges = build({"api.py": api, "app.py": f"from api import positional, kwonly\n{text}\n"}).query_edges()
    assert [(e["channel"], e["detail"]["reason"]) for e in edges] == [("CANDIDATE", reason)]
    valid = "positional(1)\n" if text.startswith("positional") else "kwonly(x=1)\n"
    assert not build({"api.py": api, "app.py": f"from api import positional, kwonly\n{valid}"}).query_edges()


def test_a_caller_only_edit_checks_the_known_signature_at_once():
    files = {"api.py": "import warnings\ndef f(x):\n    warnings.warn('old', DeprecationWarning)\n", "app.py": "import api\napi.f(1)\n"}
    store = build(files)
    assert [e["channel"] for e in store.query_edges()] == ["VERIFIED"]
    docs, active = corpus({**files, "app.py": "import api\napi.f()\n"})
    store.update_incremental({"app.py": docs["app.py"]}, (), active)
    assert not found(store, "VERIFIED")
    edges = {(e["kind"], e["channel"], e["detail"].get("reason")) for e in store.query_edges()}
    assert edges == {("ast_deprecation_witness", "CANDIDATE", None), ("ast_signature_mismatch", "CANDIDATE", "missing_argument")}


def test_caller_only_positional_keyword_overlap_is_never_verified():
    files = {"api.py": "import warnings\ndef f(x):\n    warnings.warn('old', DeprecationWarning)\n", "app.py": "import api\napi.f(1)\n"}
    store = build(files)
    assert found(store, "VERIFIED", "ast_deprecation_witness")
    docs, active = corpus({**files, "app.py": "import api\napi.f(1, x=2)\n"})
    store.update_incremental({"app.py": docs["app.py"]}, (), active)
    assert not found(store, "VERIFIED")
    assert {(e["kind"], e["channel"], e["detail"].get("reason")) for e in store.query_edges()} == {
        ("ast_deprecation_witness", "CANDIDATE", None), ("ast_signature_mismatch", "CANDIDATE", "multiple_values")}


def test_word_tracked_changes_are_read_and_a_damaged_file_gives_nothing():
    a, b = build(FILES).query_edges(["contract.docx"])
    when = {"author": "Kim", "date": "2024-05-01T10:00:00Z", "locator": "docx:para=0", "para_idx": 0}
    assert a["detail"] == {**when, "op": "del", "part_idx": 0, "text": "30", "text_sha256": sha(b"30")}
    assert b["detail"] == {**when, "op": "ins", "part_idx": 1, "text": "45", "text_sha256": sha(b"45")}
    assert a["src"] == a["dst"] == {"source_id": "contract.docx", "sha256": sha(FILES["contract.docx"]), "span": None,
                                    "digest": sha(FILES["contract.docx"]), "quote": ""}
    good = FILES["contract.docx"]
    store = build({"cut.docx": good[:-30], "text.docx": b"not a zip", "xml.docx": docx("<w:p>"), "none.docx": docx("", "word/other.xml"),
                   "bomb.docx": docx("<w:p>" * 100 + "</w:p>" * 100), "ok.docx": good})
    assert {e["src"]["source_id"] for e in store.query_edges()} == {"ok.docx"}
    assert store.report["skipped"].keys() == {"cut.docx", "text.docx", "xml.docx", "none.docx"} and store.report["truncated"] == ["bomb.docx"]


def test_revisions_are_never_joined_however_close_they_are():
    rev = lambda op, author, date, text, tag: (f'<w:{op} w:author="{author}" w:date="{date}"><w:r><w:{tag}>{text}</w:{tag}></w:r></w:{op}>')
    body = ("<w:p>" + rev("del", "Kim", "2019-01-01T00:00:00Z", "30", "delText") + rev("ins", "Kim", "2024-05-01T10:00:00Z", "45", "t")
            + rev("ins", "Lee", "2024-05-01T10:00:00Z", "46", "t") + "</w:p><w:p>" + rev("ins", "Kim", "2024-05-01T10:00:00Z", "45", "t") + "</w:p>")
    edges = build({"a.docx": docx(body)}).query_edges()
    assert [tuple(e["detail"][k] for k in ("author", "date", "part_idx", "para_idx", "op")) for e in edges] == [
        ("Kim", "2019-01-01T00:00:00Z", 0, 0, "del"), ("Kim", "2024-05-01T10:00:00Z", 1, 0, "ins"),
        ("Lee", "2024-05-01T10:00:00Z", 2, 0, "ins"), ("Kim", "2024-05-01T10:00:00Z", 3, 1, "ins")]
    assert len({e["id"] for e in edges}) == 4


@pytest.mark.parametrize("moved", ["t", "delText"])  # Word writes `t`; other programs may write `delText`
def test_moved_text_and_non_breaking_hyphens_are_read_in_tracked_changes(moved):
    who = 'w:author="Kim" w:date="2024-05-01T10:00:00Z"'
    hyphen = lambda tag: f"<w:r><w:{tag}>10</w:{tag}><w:noBreakHyphen/><w:{tag}>20</w:{tag}></w:r>"
    body = (f"<w:p><w:moveFrom {who}>{hyphen(moved)}</w:moveFrom></w:p><w:p><w:moveTo {who}>{hyphen('t')}</w:moveTo></w:p>"
            f"<w:p><w:del {who}>{hyphen('delText')}</w:del><w:ins {who}>{hyphen('t')}</w:ins></w:p>")
    edges = build({"a.docx": docx(body)}).query_edges()
    assert [tuple(e["detail"][k] for k in ("part_idx", "para_idx", "op", "text")) for e in edges] == [
        (0, 0, "moveFrom", "10-20"), (1, 1, "moveTo", "10-20"), (2, 2, "del", "10-20"), (3, 2, "ins", "10-20")]


def test_a_change_in_a_text_box_is_recorded_once():
    mc, who = "http://schemas.openxmlformats.org/markup-compatibility/2006", 'w:author="Kim" w:date="2024-05-01T10:00:00Z"'
    held = f"<w:txbxContent><w:p><w:ins {who}><w:r><w:t>Fee:</w:t><w:tab/><w:t>500</w:t></w:r></w:ins></w:p></w:txbxContent>"
    wps = "http://schemas.microsoft.com/office/word/2010/wordprocessingShape"
    body = (f'<w:p><w:r><mc:AlternateContent xmlns:mc="{mc}" xmlns:wps="{wps}"><mc:Choice Requires="wps">{held}</mc:Choice>'
            f'<mc:Choice Requires="wps">{held.replace("500", "900")}</mc:Choice>'
            f"<mc:Fallback>{held}</mc:Fallback></mc:AlternateContent></w:r></w:p>")
    assert [(e["detail"]["op"], e["detail"]["text"]) for e in build({"a.docx": docx(body)}).query_edges()] == [("ins", "Fee: 500")]


# --- text of PDF and Word files ---

def para(text):
    return f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>"


def text_of(raw, kind, *parts):
    """What the extractor returns, for a file whose pages or paragraphs say `parts`."""
    unit = {"pdf": "page", "docx": "para"}[kind]
    return extract.ContainerExtract(kind, "ok", sha(raw), "e" * 64, tuple(
        extract.DerivedSegment(f"{kind}:{unit}={n}", p.encode()) for n, p in enumerate(parts)))


def test_text_of_documents_is_searched_and_each_witness_can_be_derived_again():
    word = docx(para("Travel policy é 2024") + para("This policy supersedes old.pdf.") + '<w:p><w:ins w:author="Kim"><w:r><w:t>See notes.md.'
                "</w:t></w:r></w:ins></w:p>")
    files = {"new.docx": word, "old.pdf": b"%PDF old", "scan.pdf": b"%PDF scan", "notes.md": "Notes\n\nREC-2024-7 and scan.pdf apply.\n"}
    texts = {"new.docx": extract.extract_docx(word), "old.pdf": text_of(b"%PDF old", "pdf", "Travel policy 2023", "Document ID: REC-2024-7")}
    store = build(files, extracted_text=texts)
    V = "VERIFIED"
    assert found(store) == sorted([("new.docx", "old.pdf", V, "explicit_supersession"), ("new.docx", "notes.md", V, "explicit_reference"),
                                   ("new.docx", "new.docx", V, "ooxml_track_changes"), ("notes.md", "old.pdf", V, "explicit_reference"),
                                   ("notes.md", "scan.pdf", V, "explicit_reference")])
    check_witnesses(store, files)
    by = {(e["src"]["source_id"], e["dst"]["source_id"]): e for e in store.query_edges()}
    claim, record = by["new.docx", "old.pdf"], by["notes.md", "old.pdf"]
    span = extract.verify_derived_span(word, file_sha256=sha(word), extractor_spec_sha256=texts["new.docx"].extractor_spec_sha256,
                                       **claim["src"]["derived"])
    assert claim["src"]["derived"]["locator"] == "docx:para=1" and b"This policy supersedes old.pdf" in span
    assert claim["dst"]["quote"] == "Travel policy 2023" and record["dst"]["derived"]["locator"] == "pdf:page=1"
    assert not found(build(files), kind="explicit_supersession")  # without the text only the tracked change is found
    plain = build(files, extracted_text={"new.docx": "Travel policy\n\nThis policy supersedes old.pdf."})
    assert plain.query_edges(["old.pdf"])[0]["src"]["derived"]["locator"] == "docx:text"


def test_document_text_is_bound_to_the_file_it_was_extracted_from(tmp_path):
    files = {"new.pdf": b"%PDF new", "old.md": "Policy A\n"}
    says = lambda raw: text_of(raw, "pdf", "Policy B", "This policy supersedes old.md.")
    stale = build(files, extracted_text={"new.pdf": says(b"%PDF earlier")})
    assert not stale.edges and stale.report["skipped"] == {"new.pdf": "extracted_from_other_bytes"}
    (_, active), good = corpus(files), {"new.pdf": says(b"%PDF new")}
    store = TensionStore(GEN)
    report = store.reconcile_full({"old.md": b"Policy A\n"}, active, extracted_text=good)  # an extract names its file by itself
    assert found(store) == [("new.pdf", "old.md", "VERIFIED", "explicit_supersession")] and not report["skipped"]
    loose = TensionStore(GEN)
    loose.reconcile_full({"old.md": b"Policy A\n"}, active, extracted_text={"new.pdf": "This policy supersedes old.md."})
    assert not loose.edges  # a bare string does not, so it needs the raw bytes
    store.save(tmp_path)
    same = TensionStore.load(tmp_path, GEN)
    assert same.load_status == "ok" and same._doc() == store._doc()
    edit = {"new.pdf": b"%PDF newer"}
    _, now = corpus({**files, **edit})
    store.update_incremental(edit, (), now, extracted_text={"new.pdf": text_of(b"%PDF newer", "pdf", "Policy B", "This policy does not", "supersede old.md.")})
    assert not found(store, "VERIFIED", "explicit_supersession")  # the sentence began on the page before


@pytest.mark.parametrize("error", [extract.ContainerExtractionError("encrypted_pdf"), extract.ExtractorUnavailableError("no backend")])
def test_a_document_whose_text_cannot_be_extracted_can_still_be_pointed_at(error):
    def refuse(sid):
        raise error

    docs, active = corpus({"a.md": "See b.pdf.\n", "b.pdf": b"%PDF"})
    for given in (docs, {"a.md": docs["a.md"]}):
        store = TensionStore(GEN)
        report = store.reconcile_full(Lazy(given), active, extracted_text=Lazy({"b.pdf": None}, refuse))
        assert found(store) == [("a.md", "b.pdf", "VERIFIED", "explicit_reference")]
        assert report["skipped"] == {"b.pdf": error.reason} and not store.needs_reconcile
        edit = corpus({"a.md": "See b.pdf.\n", "b.pdf": b"%PDF 2"})
        store.update_incremental({"b.pdf": b"%PDF 2"}, (), edit[1], extracted_text=Lazy({"b.pdf": None}, refuse))
        assert store.needs_reconcile and not store.edges


def test_a_lazy_reader_is_asked_for_each_file_twice_at_most():
    word = docx(para("This policy supersedes old.md."))
    files = {"a.md": "See old.md.\n", "old.md": "Policy A\n", "new.docx": word, "app.py": "import api\n", "p.pdf": b"%PDF"}
    docs, active = corpus(files)
    reader, texts = Lazy(docs), Lazy({"new.docx": extract.extract_docx(word), "p.pdf": text_of(b"%PDF", "pdf", "See old.md.")})
    store = TensionStore(GEN)
    store.reconcile_full(reader, active, extracted_text=texts)
    assert store._doc() == build(files, extracted_text=dict(texts.files))._doc() and len(store.edges) == 3
    assert {s: reader.reads.count(s) for s in docs} == {"a.md": 2, "old.md": 2, "app.py": 2, "new.docx": 1, "p.pdf": 1}
    assert sorted(texts.reads) == ["new.docx", "p.pdf"]  # extraction is the slow part: once


def test_a_document_too_long_to_search_is_searched_as_far_as_possible():
    pages = ["Report\n\nSee early.md.", *["Plain words without any reference. " * 3000] * 30, "See late.md."]  # over 3 MB
    files = {"a.md": "See big.pdf.\n", "big.pdf": b"%PDF", "early.md": "E\n", "late.md": "L\n"}
    for text in (text_of(b"%PDF", "pdf", *pages), "\n\n".join(pages)):
        start = time.perf_counter()
        store = build(files, extracted_text={"big.pdf": text})
        assert found(store) == [("a.md", "big.pdf", "VERIFIED", "explicit_reference"), ("big.pdf", "early.md", "VERIFIED", "explicit_reference")]
        assert store.report["truncated"] == ["big.pdf"] and not store.report["skipped"] and not store.needs_reconcile
        assert time.perf_counter() - start < 30.0


def test_secrets_in_document_text_are_withheld():
    key = "ghp_abcdefghijklmnopqrstuvwxyz0123456789"
    store = build({"a.pdf": b"%PDF", "b.md": "B\n"}, extracted_text={"a.pdf": text_of(b"%PDF", "pdf", f"Token {key} is used by b.md here.")})
    assert not store.edges and key.encode() not in store._encode()


def test_tracked_changes_are_capped_and_never_hold_a_secret(monkeypatch):
    monkeypatch.setattr(tensions, "MAX_REVISIONS", 2)
    ins = lambda t: f'<w:p><w:ins w:author="password: hunter2xyz"><w:r><w:t>{t}</w:t></w:r></w:ins><w:p/></w:p>'
    store = build({"a.docx": docx("<w:p><w:rPr><w:ins/></w:rPr></w:p>" + ins("password: hunter2xyz") + ins("fine") + ins("three"))})
    first, second = store.query_edges()
    assert (first["detail"]["text"], first["detail"]["text_sha256"], first["detail"]["author"]) == ("", "", "")
    assert second["detail"]["text"] == "fine" and store.report["truncated"] == ["a.docx"]


NEXT = GEN._replace(data_version=2, manifest_sha256="2" * 64)
EDITS = {
    "target edited": ({"docs/old.md": "# Travel policy 2023 (archived)\n"}, ()),
    "target gains an edge": ({"docs/record.md": "Moved.\n", "docs/added.md": "ID: REC-2024-7\n"}, ()),
    "claim negated": ({"docs/new.md": "# Travel policy 2024\n\nThis policy does not supersede old.md.\n"}, ()),
    "marker removed": ({"pkg/old.py": OLD_PY.replace("@deprecated('use fetch')\n", "")}, ()),
    "path reused": ({"docs/old.md": "Another document.\n", "docs/pkg/old.py": "x = 1\n"}, ("pkg/old.py",)),
    "deleted": ({}, ("docs/old.md", "contract.docx")),
}


@pytest.mark.parametrize("name", EDITS)
def test_an_edit_leaves_no_ghost_and_reconciling_equals_a_full_rebuild(name):
    edits, removed = EDITS[name]
    after = {s: d for s, d in {**FILES, **edits}.items() if s not in removed}
    docs, active = corpus(after)
    store, before = build(FILES), found(build(FILES))
    report = store.update_incremental({s: docs[s] for s in edits}, removed, active, generation=NEXT)
    assert store.needs_reconcile and report["needs_reconcile"] and not report["skipped"]
    check_witnesses(store, after)  # nothing names a removed file or old bytes
    assert store.validate_endpoints(active) == []
    store.reconcile_full(docs, active)
    fresh = build(after, NEXT)
    assert not store.needs_reconcile and store._doc() == fresh._doc() and store.source_index == fresh.source_index
    assert store._doc()["edges"] and found(store) != before or name == "target edited"
    check_witnesses(store, after)


@pytest.mark.parametrize("before, edits, removed, target", [
    ({}, {"ABC/1.md": "The real one\n"}, (), "ABC/1.md"),  # a path wins over a declared identifier
    ({}, {"docs/ABC/1.md": "The real one\n"}, (), "docs/ABC/1.md"),  # also one beside the citing file
    ({"ABC/1.md": "One\n", "docs/ABC/1.md": "Two\n"}, {}, ("ABC/1.md",), "docs/ABC/1.md")])  # two paths name neither, one does
def test_a_path_that_starts_to_match_ends_a_claim_by_declared_identifier(before, edits, removed, target):
    files = {"old.md": "Old rules\n\nDocument code: abc-1.md\n", "docs/new.md": "New rules\n\nThis policy supersedes ABC/1.md.\n", **before}
    store = build(files)
    assert found(store) == [("docs/new.md", "old.md", "VERIFIED", "explicit_supersession")]
    after = {s: d for s, d in {**files, **edits}.items() if s not in removed}
    docs, active = corpus(after)
    store.update_incremental({s: docs[s] for s in edits}, removed, active, generation=NEXT)
    assert found(store) == [] and store.needs_reconcile  # docs/new.md was not read again
    again = build(files)
    again.update_incremental({s: docs[s] for s in (*edits, "docs/new.md")}, removed, active, generation=NEXT)
    store.reconcile_full(docs, active)
    fresh = build(after, NEXT)
    assert found(fresh) == [("docs/new.md", target, "VERIFIED", "explicit_supersession")]
    assert store._doc() == fresh._doc() and again.edges == fresh.edges


@pytest.mark.parametrize("said, ends", [
    ("This policy supersedes [ABC/1](<my  manual.md>).", ("docs/new.md", "old.md")),
    ("This policy is superseded by [ABC/1](<my  manual.md>).", ("old.md", "docs/new.md"))])
@pytest.mark.parametrize("reloaded", [False, True])
def test_double_spaces_in_a_link_target_invalidate_a_stale_supersession(tmp_path, said, ends, reloaded):
    files = {"old.md": "Old rules\n\nDocument code: ABC/1\n", "docs/new.md": f"New rules\n\n{said}\n"}
    store = build(files)
    assert found(store) == [(*ends, "VERIFIED", "explicit_supersession")]
    (edge,) = store.query_edges()
    assert edge["detail"]["links"] == ["my  manual.md"]
    if reloaded:
        store.save(tmp_path)
        store = TensionStore.load(tmp_path, GEN)
        assert store.load_status == "ok" and store.query_edges() == [edge]
    after = {**files, "docs/my  manual.md": "The manual\n"}
    docs, active = corpus(after)
    store.update_incremental({"docs/my  manual.md": docs["docs/my  manual.md"]}, [], active, generation=NEXT)
    assert not found(store) and store.needs_reconcile


@pytest.mark.parametrize("said", [
    "Read [ABC/1]({}) first.", "Read [`ABC/1`]({}) first.", "Read [ABC/1](<{}#part>) first.", "This policy supersedes [ABC/1]({}).",
    "This policy is superseded by [ABC/1]({}).", "Read " + "every one of the rules " * 6 + "in [ABC/1]({}) first.",  # the quote is cut
    "Read " + "every one of the rules " * 30 + "in [ABC/1]({}) first."])  # the quote is the identifier alone
@pytest.mark.parametrize("link, target", [("manual.md", "docs/manual.md"), ("../manual.md", "manual.md"), ("my%20manual.md", "docs/my manual.md")])
def test_a_link_that_starts_to_work_ends_a_claim_by_the_identifier_in_it(said, link, target):
    files = {"old.md": "Old rules\n\nDocument code: ABC/1\n", "docs/new.md": f"New rules\n\n{said.format(link)}\n"}
    store = build(files)
    (edge,) = store.query_edges()
    assert tensions._ends(edge) == {"old.md", "docs/new.md"} and edge["channel"] == "VERIFIED"
    after = {**files, "other.md": "Other\n"}
    docs, active = corpus(after)
    store.update_incremental({"other.md": docs["other.md"]}, [], active)
    assert store.query_edges() == [edge]  # a file the link does not name changes nothing
    after[target] = "The manual\n"
    docs, active = corpus(after)
    store.update_incremental({target: docs[target]}, [], active, generation=NEXT)
    assert not found(store) and store.needs_reconcile  # docs/new.md was not read again
    store.reconcile_full(docs, active)
    fresh = build(after, NEXT)
    assert store._doc() == fresh._doc() and [tensions._ends(e) for e in fresh.query_edges()] == [{target, "docs/new.md"}]


def test_an_edge_between_unchanged_files_returns_when_its_target_does():
    files = {"a.md": "Alpha\n\nSee b.md.\n", "b.md": "Beta\n", "c.md": "Gamma\n"}
    store, (docs, active) = build(files), corpus({**files, "b.md": "Beta two\n"})
    store.update_incremental({"b.md": docs["b.md"]}, (), active)
    assert found(store) == [] and store.needs_reconcile  # a.md was not read again
    store.reconcile_full(iter(docs.items()), active)
    assert found(store) == [("a.md", "b.md", "VERIFIED", "explicit_reference")]


def test_a_change_adds_its_own_edges_at_once_when_the_other_end_is_known():
    files = {"a.md": "Alpha\n", "b.md": "Beta\n", "p.pdf": b"%PDF"}
    store = build(files)
    docs, active = corpus({**files, "a.md": "Alpha\n\nSee b.md and p.pdf.\n"})
    store.save_facts = dict(store.facts)
    store.update_incremental({"a.md": docs["a.md"]}, (), active)
    assert [e[1] for e in found(store)] == ["b.md", "p.pdf"]
    reopened = TensionStore(GEN)
    reopened.update_incremental({"a.md": docs["a.md"]}, (), active)
    assert [e[1] for e in found(reopened)] == ["p.pdf"]  # b.md was not read since it was opened
    facts = {"b.md": store.save_facts["b.md"], "a.md": {"content_sha256": "x"}}
    reopened.update_incremental({"a.md": docs["a.md"]}, (), active, facts)
    assert [e[1] for e in found(reopened)] == ["b.md", "p.pdf"]
    reopened.update_incremental({"a.md": docs["a.md"]}, (), active, {"b.md": SourceFacts("0" * 64)})
    assert all(e["dst"]["sha256"] == active[e["dst"]["source_id"]] for e in reopened.query_edges())
    many = {f"m{i}.md": b"See b.md." for i in range(tensions.MAX_INLINE_DOCS + 1)}
    assert store.update_incremental(many, (), {**active, **{s: sha(d) for s, d in many.items()}})["deferred"] == sorted(many)


def test_a_file_that_moved_on_since_it_was_indexed_gives_no_edges():
    docs, active = corpus({"a.md": "See b.md.", "b.md": "Beta", "c.md": "See b.md."})
    store = TensionStore(GEN)
    report = store.reconcile_full({"a.md": b"See b.md!", "b.md": docs["b.md"]}, active)
    assert found(store) == [] and report["skipped"] == {"a.md": "changed_since_indexed", "c.md": "not_supplied"}


def test_nothing_points_at_a_file_that_could_not_be_read_as_indexed():
    files = {"a.md": "See b.md, c.md, d.docx and e.md.\n", "b.md": "Beta\n", "c.md": b"\xff\xfe\x00", "d.docx": b"not a zip", "e.md": "Epsilon\n"}
    docs, active = corpus(files)
    store = TensionStore(GEN)
    report = store.reconcile_full({**docs, "b.md": b"Beta two\n"}, active)  # b.md changed after it was indexed
    assert found(store) == [("a.md", "e.md", "VERIFIED", "explicit_reference")]
    assert report["skipped"].keys() == {"b.md", "c.md", "d.docx"} and report["retry"] == ["b.md"]
    assert store.needs_reconcile and report["needs_reconcile"]
    report = store.reconcile_full(docs, active)
    assert [e[1] for e in found(store)] == ["b.md", "e.md"]
    assert not store.needs_reconcile and report["retry"] == []  # trying the other two again would change nothing
    edit = corpus({**files, "a.md": "See c.md, d.docx and e.md again.\n"})
    store.update_incremental({"a.md": edit[0]["a.md"]}, (), edit[1])
    assert [e[1] for e in found(store)] == ["e.md"]


def test_a_read_that_fails_once_leaves_the_store_owing_another():
    docs, active = corpus({"a.md": "See b.md.\n", "b.md": "Beta\n"})

    def in_use(sid):
        if sid == "b.md":
            raise PermissionError("in use")
        return docs[sid]

    store, files = TensionStore(GEN), Lazy(docs, in_use)
    assert store.reconcile_full(files, active)["retry"] == ["b.md"] and store.needs_reconcile and not store.edges
    files = Lazy(docs)
    store.reconcile_full(files, active)
    assert not store.needs_reconcile and len(store.edges) == 1
    moving = Lazy(docs, lambda sid: b"moved" if sid == "b.md" and moving.reads.count(sid) > 1 else docs[sid])
    store.reconcile_full(moving, active)  # it changed between its two readings, after a.md had pointed at it
    assert not store.edges and store.needs_reconcile


def test_a_failed_source_blocks_later_references_and_evicts_inferred_edges():
    docs, active = corpus({"a.md": "See b.md.\n", "b.md": "Beta\n"})
    store = build({"a.md": docs["a.md"], "b.md": docs["b.md"]})
    assert store.merge_nli_results([pair(active)], GEN, active, store.policy_version, "m")["merged"] == 1
    assert len(store.query_edges(channel="CANDIDATE")) == 1

    def in_use(sid):
        if sid == "b.md":
            raise PermissionError("in use")
        return docs[sid]

    store.reconcile_full(Lazy(docs, in_use), active)
    assert store.failed_sources == {"b.md"} and not store.query_edges()
    edited = {**docs, "a.md": b"See b.md again.\n"}
    edited_active = {s: sha(raw) for s, raw in edited.items()}
    store.update_incremental({"a.md": edited["a.md"]}, (), edited_active)
    assert store.failed_sources == {"b.md"} and not store.query_edges()
    store.reconcile_full(Lazy(edited), edited_active)
    assert not store.failed_sources and found(store) == [("a.md", "b.md", "VERIFIED", "explicit_reference")]
    assert not store.query_edges(channel="CANDIDATE")


def test_failed_sources_survive_sidecar_reload_until_a_clean_reread(tmp_path):
    docs, active = corpus({"a.md": "See b.md.\n", "b.md": "Beta\n"})

    def in_use(sid):
        if sid == "b.md":
            raise PermissionError("in use")
        return docs[sid]

    store = TensionStore(GEN)
    store.reconcile_full(Lazy(docs, in_use), active)
    assert store.failed_sources == {"b.md"}
    store.save(tmp_path)
    restored = TensionStore.load(tmp_path, GEN)
    assert restored.load_status == "ok" and restored.failed_sources == {"b.md"}

    edited = {**docs, "a.md": b"See b.md again.\n"}
    edited_active = {s: sha(raw) for s, raw in edited.items()}
    restored.update_incremental({"a.md": edited["a.md"]}, (), edited_active)
    assert restored.failed_sources == {"b.md"} and not found(restored, "VERIFIED")
    restored.reconcile_full(Lazy(edited), edited_active)
    assert not restored.failed_sources
    assert found(restored) == [("a.md", "b.md", "VERIFIED", "explicit_reference")]


def test_late_nli_results_reject_a_failed_endpoint():
    docs, active = corpus({"a.md": "Alpha\n", "b.md": "Beta\n"})
    store = build({"a.md": docs["a.md"], "b.md": docs["b.md"]})

    def in_use(sid):
        if sid == "b.md":
            raise PermissionError("in use")
        return docs[sid]

    store.reconcile_full(Lazy(docs, in_use), active)
    report = store.merge_nli_results([pair(active)], GEN, active, store.policy_version, "m")
    assert (report["merged"], report["discarded"]) == (0, {"failed_endpoint": 1})
    assert not store.query_edges()


IDS = {"new.md": "Policy B\n\nThis policy supersedes AB-12.\n", "z.md": "Document ID: AB-12\n\nOld rules.\n", "x.md": "Other\n\nSee z.md.\n"}


@pytest.mark.parametrize("reopened", [False, True])
@pytest.mark.parametrize("route", ["update", "delta with text", "delta", "update without text"])
def test_a_second_owner_of_an_identifier_ends_the_claim_at_once(route, reopened, tmp_path):
    store = build(IDS)
    link = ("x.md", "z.md", "VERIFIED", "explicit_reference")
    assert found(store) == [("new.md", "z.md", "VERIFIED", "explicit_supersession"), link]
    assert store.id_defs == {"AB-12": {"z.md"}}
    if reopened:
        store.save(tmp_path)
        store = TensionStore.load(tmp_path, GEN)
    docs, active = corpus({**IDS, "y.md": "Doc ID: AB-12\n\nAnother.\n"})
    more = {"y.md": docs["y.md"]}
    if route == "update":
        store.update_incremental(more, (), active)
    elif route == "delta with text":
        store.on_corpus_delta(["y.md"], [], active, docs=more)
    elif route == "delta":
        store.on_corpus_delta(["y.md"], [], active)
    else:
        store.update_incremental({}, (), active, changed_sources=["y.md"])
    assert found(store) == [link] and store.needs_reconcile
    store.reconcile_full(docs, active)
    assert found(store) == [link] and store.id_defs == {"AB-12": {"y.md", "z.md"}}
    docs, active = corpus(IDS)
    store.update_incremental({}, ["y.md"], active)
    store.reconcile_full(docs, active)
    assert len(found(store)) == 2  # it is the only one again


def test_a_change_that_declares_nothing_new_leaves_identifier_edges_alone():
    store = build(IDS)
    docs, active = corpus({**IDS, "x.md": "ID: CD-34\n"})
    store.update_incremental({"x.md": docs["x.md"]}, (), active)
    assert found(store) == [("new.md", "z.md", "VERIFIED", "explicit_supersession")]


@pytest.mark.parametrize("files, new", [
    ({"a/log.md": "See x/b.md.\n", "x/b.md": "B\n"}, "a/x/b.md"),
    ({"app.py": "from pkg.old import load\nload('x')\n", "pkg/__init__.py": "", "pkg/old.py": OLD_PY}, "pkg/old/__init__.py"),
    ({"app.py": "from pkg.old import load\nload('x')\n", "pkg/old.py": OLD_PY}, "lib/pkg/old.py")])
def test_a_new_file_that_a_reference_might_mean_ends_the_claim_at_once(files, new):
    store = build(files)
    assert len(found(store, "VERIFIED")) == 1
    docs, active = corpus({**files, new: "x = 1\n", "unrelated.md": "Nothing\n"})
    store.update_incremental({"unrelated.md": docs["unrelated.md"]}, (), active)
    assert len(found(store, "VERIFIED")) == 1
    store.update_incremental({new: docs[new]}, (), active)
    assert not found(store, "VERIFIED") and store.needs_reconcile


def test_time_spent_before_publishing_is_bounded_and_the_rest_is_left_for_later(monkeypatch):
    line = "This policy supersedes old.md. "
    files = {"big.md": "Policy B\n\n" + line * (89_607 // len(line)), "small.md": "Policy C\n\nSee old.md.\n", "old.md": "Policy A\n"}
    docs, active = corpus(files)
    store = TensionStore(GEN)
    store.update_incremental({}, (), active)  # imports
    start = time.perf_counter()
    report = store.update_incremental(docs, (), active, max_inline_s=0.25)
    assert time.perf_counter() - start < 0.25  # it took over four seconds
    assert "big.md" in report["deferred"] and store.needs_reconcile
    assert store.update_incremental(docs, (), active, max_inline_s=0)["deferred"] == sorted(files) and not store.edges
    start = time.perf_counter()
    report = store.update_incremental(docs, (), active, max_inline_s=None)
    assert time.perf_counter() - start < 3.0 and report["deferred"] == [] and len(store.edges) == 2
    monkeypatch.setattr(tensions, "SECRETS_S", 1.0)  # as if big.md were hopeless: the others still get their turn
    monkeypatch.setattr(tensions, "HEAD_CHARS", 16)
    assert store.update_incremental(docs, (), active, max_inline_s=20.0)["deferred"] == ["big.md", "small.md"]
    assert "old.md" in store.facts


def test_large_python_is_deferred_before_inline_ast_analysis(monkeypatch):
    head = "def f(x):\n    return x\n"
    docs, active = corpus({"big.py": head + "#" * (120_000 - len(head))})
    store = TensionStore(GEN)
    store.update_incremental({}, (), active)  # imports
    monkeypatch.setattr(tensions.ast, "parse", lambda *_a, **_k: pytest.fail("inline AST parsing was attempted"))
    start = time.perf_counter()
    report = store.update_incremental(docs, (), active, max_inline_s=0.25)
    assert time.perf_counter() - start < 0.25
    assert report["deferred"] == ["big.py"] and store.needs_reconcile and "big.py" not in store.python_signatures


def test_python_alias_chain_expansion_is_linear_within_inline_deadline():
    lines, previous = ["import api"], "api"
    for n in range(300):
        name = f"alias_{n:03d}"
        lines.append(f"{name} = {previous}")
        previous = name
    lines.append(f"{previous}.f = None")
    source = "\n".join(lines) + "\n"
    source += "#" * (7_312 - len(source.encode()))
    assert len(source.encode()) == 7_312
    docs, active = corpus({"api.py": "def f(): ...\n", "app.py": source})
    store = TensionStore(GEN)
    store.update_incremental({}, (), active)  # imports
    start = time.perf_counter()
    report = store.update_incremental(docs, (), active, max_inline_s=0.25)
    assert time.perf_counter() - start < 0.25
    assert report["deferred"] == [] and store.needs_reconcile
    assert set(store.python_signatures) == {"api.py", "app.py"}


@pytest.mark.parametrize("text", ["\n" * 20_000, " \n" * 20_000, "-" * 20_000, "old.md, " * 5000, "supersedes " * 4000 + "old.md",
                                  "The loader replaces " + "a b.md old.md " * 130 + ".\n\n", "Not so:\n" + "- a: b\n" * 5000 + "Supersedes: old.md\n"],
                         ids=["blank lines", "spaces", "dashes", "references", "cues", "one long sentence", "list items"])
def test_no_text_takes_quadratic_time(text):
    docs, active = corpus({"a.md": "Policy\n\n" + text, "old.md": "Old\n", "b.md": "B\n"})
    store, start = TensionStore(GEN), time.perf_counter()
    store.reconcile_full(docs, active)
    assert time.perf_counter() - start < 3.0  # twenty thousand blank lines took nineteen


def pair(active, a="a.md", b="b.md", contra=0.9, entail=0.05, **more):
    end = lambda s: {"source_id": s, "raw_sha256": active[s], "span": [0, 4], "digest": "d" * 64}
    return {"src": end(a), "dst": end(b), "nli_contra": contra, "nli_entail": entail, **more}


def test_inferred_scores_stay_candidates_and_stale_batches_are_discarded():
    files = {"a.md": "Alpha\n\nSee b.md.\n", "b.md": "Beta\n", "c.md": "Gamma\n"}
    store, (docs, active) = build(files), corpus(files)
    merge = lambda rows, gen=GEN, sha=active, policy=store.policy_version: store.merge_nli_results(rows, gen, sha, policy, "onnx:nli:1")
    assert merge([pair(active)], NEXT)["status"] == "stale_generation"
    assert merge([pair(active)], GEN._replace(manifest_sha256="1" * 16 + "0" * 48))["status"] == "stale_generation"  # same cursor
    assert merge([pair(active)], policy="other")["status"] == "stale_policy" and len(store.edges) == 1
    (known,) = store.edges
    rows = [pair(active, channel="VERIFIED", kind="explicit_reference"), pair(active, contra=0.1, entail=0.8, b="c.md"),
            {"edge_id": known, "nli_contra": 0.7, "nli_entail": 0.1}, {"edge_id": "t_gone", "nli_contra": 0.7, "nli_entail": 0.1},
            pair(active, contra=float("nan")), pair(active, contra=True), pair({**active, "b.md": "0" * 64}), pair(active, b="a.md"), None]
    report = merge(rows, json.loads(json.dumps(GEN)))
    assert (report["merged"], report["discarded"]) == (3, {
        "invalid_row": 1, "invalid_score": 2, "same_source": 1, "stale_endpoint": 1, "unknown_edge": 1})
    assert store.edges[known]["channel"] == "VERIFIED" and len(found(store, "VERIFIED")) == 1
    assert [e["kind"] for e in store.query_edges(channel="CANDIDATE")] == ["nli_contradiction", "nli_entailment", "nli_contradiction"]
    merge([pair(active, contra=0.2, entail=0.1)])
    assert len(store.edges) == 4  # the same pair, scored again
    store.reconcile_full(docs, active)
    assert len(found(store, "CANDIDATE")) == 3
    docs, active = corpus({**files, "b.md": "Beta two\n"})
    store.on_corpus_delta(["b.md"], [], active)
    assert found(store) == [("a.md", "c.md", "CANDIDATE", "nli_entailment")]


def test_a_model_spec_is_kept_as_its_fingerprint(tmp_path):
    for name in ("m.onnx", "tokenizer.json"):
        (tmp_path / name).write_bytes(name.encode())
    spec = compute_nli_model_spec(tmp_path / "m.onnx", tmp_path / "tokenizer.json", labels=tuple(FIELDS.values()))
    files = {"a.md": "Alpha\n", "b.md": "Beta\n"}
    store, (_, active) = build(files), corpus(files)
    merge = lambda given: store.merge_nli_results([pair(active)], GEN, active, store.policy_version, given)
    assert merge({})["status"] == merge({"fingerprint": 7})["status"] == merge(None)["status"] == "invalid_model_spec"
    assert merge(spec)["merged"] == 1 and store.query_edges()[0]["detail"]["model_id"] == spec["fingerprint"]


def test_queries_filter_order_and_return_whole_pairs():
    store = build(FILES)
    _, active = corpus(FILES)
    first = store.query_edges(query="which travel policy superseded the old one")[0]
    assert first["kind"] == "explicit_supersession"
    load_matches = store.query_edges(query="load")
    assert 0 < len(load_matches) < len(store.edges)
    assert store.query_edges(query="completely unrelated zebra") == []
    assert store.query_edges(query="the and which") == []
    assert store.query_edges(query="who calls load")[0]["kind"] == "ast_deprecation_witness"
    assert store.query_edges(query="pkg_old_load")
    assert {e["src"]["source_id"] for e in store.query_edges(["docs/guide.md"])} == {"docs/guide.md", "docs/new.md"}
    assert store.query_edges([]) == [] == store.query_edges(channel="CANDIDATE")
    gone = {s: h for s, h in active.items() if s != "docs/old.md"}
    assert all("docs/old.md" not in (e["src"]["source_id"], e["dst"]["source_id"]) for e in store.query_edges(active_sources_sha=gone))
    first["src"]["quote"] = "changed by a caller"
    assert store.query_edges(query="travel policy superseded")[0]["src"]["quote"] != "changed by a caller"


def test_mixed_queries_require_a_non_year_match_but_year_only_queries_still_match():
    files = {"address.md": "Alpha\n", "branch.md": "Beta\n", "aml.md": "Gamma\n", "advisory.md": "Delta\n"}
    store, (_, active) = build(files), corpus(files)
    rows = [pair(active, "address.md", "branch.md"), pair(active, "aml.md", "advisory.md")]
    rows[0]["src"]["quote"] = "Address Change SR-ADR Branch Circular 2026-010"
    rows[1]["src"]["quote"] = "Unrelated AML advisory issued in 2026"
    assert store.merge_nli_results(rows, GEN, active, store.policy_version, "m")["merged"] == 2

    matches = store.query_edges(query="Address Change SR-ADR Branch Circular 2026-010")
    assert [(e["src"]["source_id"], e["dst"]["source_id"]) for e in matches] == [("address.md", "branch.md")]
    assert len(store.query_edges(query="2026")) == 2
    assert len(store.query_edges(query="")) == 2


def test_query_filtering_also_applies_to_candidate_edges():
    files = {"SessionPolicy.md": "Alpha\n", "Billing.md": "Beta\n", "Gamma.md": "Gamma\n", "Delta.md": "Delta\n"}
    store, (_, active) = build(files), corpus(files)
    rows = [pair(active, "SessionPolicy.md", "Billing.md"), pair(active, "Gamma.md", "Delta.md")]
    assert store.merge_nli_results(rows, GEN, active, store.policy_version, "onnx:nli:1")["merged"] == 2
    matches = store.query_edges(query="validateSessionToken", channel="CANDIDATE")
    assert [(e["src"]["source_id"], e["dst"]["source_id"]) for e in matches] == [("SessionPolicy.md", "Billing.md")]
    assert store.query_edges(query="off_topic_miss", channel="CANDIDATE") == []
    assert store.query_edges(query="contradiction", channel="CANDIDATE") == []


def test_queries_use_only_unicode_endpoints_and_witness_text():
    files = {"旅行方針.md": "Alpha\n", "会計記録.md": "Beta\n"}
    store, (_, active) = build(files), corpus(files)
    row = pair(active, "旅行方針.md", "会計記録.md")
    row["src"]["quote"] = "セッション認証"
    assert store.merge_nli_results([row], GEN, active, store.policy_version, "m")["merged"] == 1
    assert len(store.query_edges(query="旅行方針")) == 1
    assert len(store.query_edges(query="セッション認証")) == 1
    assert tensions._query_tokens("秘密_文書") == {"秘密", "文書"}
    revisions = build({"contract.docx": FILES["contract.docx"]})
    assert revisions.query_edges(query="track") == []
    assert revisions.query_edges(query="para") == []


def test_delivery_guard_redacts_witnesses_before_excerpt_slicing():
    secret = "sk-abcdefghijklmnop"
    store = build({"a.md": f"This policy supersedes b.md. {secret}\n", "b.md": "Old\n"})
    assert store.query_edges() == []
    assert secret.encode() not in store._encode()
    revision = f'<w:p><w:ins w:author="Kim"><w:r><w:t>{secret}</w:t></w:r></w:ins></w:p>'
    (edge,) = build({"change.docx": docx(revision)}).query_edges()
    assert edge["detail"]["text"] in ("", "[REDACTED]")
    assert edge["detail"]["text_sha256"] == ""
    assert secret.encode() not in build({"change.docx": docx(revision)})._encode()


def test_full_document_guard_covers_a_declared_witness_straddling_the_head_boundary():
    secret = "sk-a1bcdefghijklmnop"
    prefix = "Title\n" + "\n" * (tensions.HEAD_CHARS - len("Title\n") - len("Document ID: ") - 8)
    text = prefix + "Document ID: " + secret + "\n"
    assert text.index(secret) + 8 == tensions.HEAD_CHARS
    store = build({"a.md": text})
    assert store.facts["a.md"].declared is None and not store.query_edges()
    assert secret.encode() not in store._encode()


def test_a_pre_guard_sidecar_fails_policy_and_is_rebuilt_from_every_document(tmp_path):
    assert tensions.GUARD_VERSION in tensions.POLICY_VERSION
    store, (docs, active) = build(FILES), corpus(FILES)
    doc = json.loads(store._encode())["payload"]
    doc["policy_version"] = doc["policy_digest"] = "tensions-policy-3"
    text = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    (tmp_path / store.FILENAME).write_text(f'{{"payload":{text},"sha256":"{sha(text.encode())}"}}\n', "ascii", newline="\n")
    restored = TensionStore.load(tmp_path, GEN)
    assert restored.load_status == "policy_mismatch" and restored.needs_reconcile and not restored.edges
    restored.reconcile_full(docs, active)
    assert not restored.needs_reconcile and found(restored) == found(store)


def test_capacity_evicts_the_weakest_candidates_first(monkeypatch, tmp_path):
    files = {f"{n}.md": "Text\n" for n in "abcdef"} | {"v.md": "Notes\n\nSee a.md.\n"}
    store, (_, active) = build(files), corpus(files)
    monkeypatch.setattr(tensions, "MAX_TENSIONS", 3)
    rows = [pair(active, "a.md", f"{n}.md", contra=c) for n, c in zip("bcdef", (0.6, 0.9, 0.5, 0.9, 0.7))]
    store.merge_nli_results(rows, GEN, active, store.policy_version, "m")
    assert [e[1] for e in found(store)] == ["c.md", "e.md", "a.md"]
    monkeypatch.setattr(traces, "MAX_SIDECAR_BYTES", len(store._encode()) - 1)
    store.save(tmp_path)
    assert [e[1] for e in found(TensionStore.load(tmp_path, GEN))] == ["e.md", "a.md"]  # of two equals the older went


def test_the_sidecar_reloads_exactly_or_not_at_all(tmp_path):
    store = build(FILES)
    store.save(tmp_path)
    path, same = tmp_path / "tensions.v1.json", TensionStore.load(tmp_path, GEN)
    assert same.load_status == "ok" and same._doc() == store._doc() and same.source_index == store.source_index
    assert not same.needs_reconcile
    for other in (TensionStore.load(tmp_path, NEXT), TensionStore.load(tmp_path, GEN, policy_version="next")):
        assert other.load_status in ("generation_mismatch", "policy_mismatch") and not other.edges and other.needs_reconcile
    doc = json.loads(path.read_bytes())["payload"]
    edge = doc["edges"][0]
    for bad in ({**edge, "kind": "nli_contradiction"}, {**edge, "channel": "CANDIDATE"}, {**edge, "id": "t_0"},
                {**edge, "src": {**edge["src"], "span": [5, 1]}}):
        text = json.dumps({**doc, "edges": [bad]}, sort_keys=True, separators=(",", ":"))
        path.write_text(f'{{"payload":{text},"sha256":"{sha(text.encode())}"}}\n', "ascii", newline="\n")
        assert TensionStore.load(tmp_path, GEN).load_status == "damaged"


def test_a_copy_is_independent_and_a_new_lineage_starts_empty():
    store = build(FILES)
    twin = copy.deepcopy(store)
    twin.on_corpus_delta(["docs/old.md"], [], corpus(FILES)[1])
    assert len(twin.edges) < len(store.edges) == len(build(FILES).edges) and not store.needs_reconcile
    twin.rebind(GEN._replace(lineage="b" * 32))
    assert not twin.edges and twin.needs_reconcile
