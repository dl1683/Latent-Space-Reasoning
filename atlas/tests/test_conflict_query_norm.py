"""A question that only asks for conflicts lists them all, and one that also names a subject is answered by the subject alone.
Whole answers are compared with those to the plain query, given from the same frozen bundle to the same request."""
import copy
import hashlib
import json

import pytest

from atlas import embed, mcp_living, nli_worker
from atlas.daemon import Daemon
from atlas.mcp_living import LONGEST_ID, MAP_BUDGET, MAX_QUERY_CHARS, MODALITIES, _conflict_query, modality_of
from atlas.tests.test_mcp_living_v2a import call, docx, end, put, running, runs, until, with_candidates, with_conflicts

LISTS = ("verified", "conflicts", "candidates")
PASS = "hunter2-Correct-Horse-9"
OPERATORS = """
    contradict contradicts contradicted contradicting contradiction contradictions contradictory
    conflict conflicts conflicted conflicting discrepancy discrepancies discrepant inconsistency inconsistencies inconsistent
    mismatch mismatches mismatched mismatching dispute disputes disputed disputing
    disagree disagrees disagreed disagreeing disagreement disagreements
    supersede supersedes superseded superseding supersession supersessions
    amend amends amended amending amendment amendments override overrides overridden overriding overrode outdated stale""".split()
LONE = """conflict contradiction discrepancy inconsistency mismatch dispute disagreement supersession amendment override""".split()
REQUEST = "find show list identify locate detect highlight check give tell display please me us".split()
ONLY_OPERATORS = ["what are the contradictions?", "find all contradictions and discrepancies", "CONFLICTS", "show me the inconsistencies",
                  "what is the conflict?"]
MIXED = [("contradictions in liability cap", "liability cap"), ("find disagreements about shipping", "shipping"),
         ("superseded payment terms", "payment terms"), ("contradictions in 2026", "2026"), ("conflicts nli", "nli")]
LITERAL = ["conflict_resolution.py", "ConflictResolution", "src/conflicts.py", "conflict-free", '"conflicts"', "`conflicts`", "'conflicts'",
           "\u201cconflicts\u201d", "\u00abconflicts\u00bb", 'find "stale data" conflicts', "'stale data' conflicts", "resolveConflicts",
           "conflicts_total", "conflicts/disputes", "stale-while-revalidate", "conflicts2", "\u00e9conflicts", "conflict\u0455",
           "find conflict_resolution.py", "stale=true",
           "\u2039find contradictions now\u203a", "contradictions in \u2039liability cap\u203a", "\uff02find contradictions\uff02",
           "\u00abfind contradictions\u00bb", "\u300cfind contradictions\u300d", "\u300efind contradictions\u300f",
           "\uff07find contradictions\uff07", "\u201efind contradictions\u201f", "\u201afind contradictions\u201b",
           "contradictions in \u5408\u540c\u4e2d\u2018\u8d23\u4efb\u4e0a\u9650\u2019", "contradictions in r'liability cap'"]
QUOTATION_MARKS = "\"'`\u00ab\u00bb\u2018\u2019\u201a\u201b\u201c\u201d\u201e\u201f\u2039\u203a\u2e42\u300c\u300d\u300e\u300f" \
                  "\u301d\u301e\u301f\ufe41\ufe42\ufe43\ufe44\uff02\uff07\uff62\uff63"  # all that Unicode calls so, and the backtick
PURE = ["liability cap", "", "   ", "the", "what are the", "?!", "...", "7", "show me the shipping terms", "find", "2026", "\u8fd4\u91d1"]

FILES = {
    "supply.md": "# Supply terms\n\nThe liability cap is ten million.\n",
    "supply-2026.md": "# New supply terms\n\nThis document supersedes supply.md on the liability cap.\n\nThe cap is twenty million.\n",
    "guide.md": "# Guide\n\nThe harbour rules are in [the terms](supply.md).\n",
    "tariff.md": "# Tariff\n\nCranes are free of charge.\n",
    "rates.yaml": "crane: 20\n",
    "old_api.py": "import warnings\n\n\ndef fetch_invoice(n):\n    warnings.warn('use load', DeprecationWarning)\n    return n\n",
    "billing.py": "from old_api import fetch_invoice\n\n\ndef total(n):\n    return fetch_invoice(n)\n",
    "contract.docx": docx(runs("Payment is due in ", ("del", "thirty"), ("ins", "sixty"), " days.")),
    "vault.docx": docx(runs("Vault notes.") + runs("The vault password: ", ("ins", PASS), " applies.")),
}
SUMMARIES = ("Two texts disagree about shipping", "The liability cap differs between the two texts", "Known contradictions are kept elsewhere",
             "The word conflict itself", "Payment terms differ", "Unrelated advisory of 2026", "\u8fd4\u91d1\u306e\u671f\u9650\u304c\u9055\u3046",
             "\u0421\u0440\u043e\u043a\u0438 \u0432\u043e\u0437\u0432\u0440\u0430\u0442\u0430",
             "\u0927\u0928 \u0935\u093e\u092a\u0938\u0940 \u0915\u0940 \u0905\u0935\u0927\u093f")


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
            patch.setenv(name, str(tmp_path_factory.mktemp("no-model") / "none"))
        patch.setattr(Daemon, "_start_media", lambda self: False)
        root = tmp_path_factory.mktemp("supply")
        put(root, FILES)
        with running(root) as daemon:
            until(lambda: daemon.bundle and not daemon.bundle.tensions.needs_reconcile and daemon.state == "watching", "it is indexed")
            yield daemon


def serve(daemon, bundle):
    """Answer from `bundle` only, whatever the writer publishes meanwhile."""
    daemon.current_bundle = lambda wait_s: bundle


@pytest.fixture
def daemon(served):
    """The shared daemon with conflicts of every channel, and a clock that stands still."""
    b, state = served.bundle, served.watch_state()
    pair = lambda a, x, c, y: (end(b, a, quote=x), end(b, c, quote=y))
    units = {b.pin.pointers[int(u)].source_id: int(u) for u in b.pin.active_ids}
    b = with_candidates(b, [pair("supply.md", "The liability cap is ten million", "guide.md", "The liability cap is five"),
                            pair("tariff.md", "Known contradictions are listed here", "guide.md", "The harbour rules"),
                            pair("tariff.md", "Cranes are free of charge", "rates.yaml", "crane")])
    b = with_conflicts(b, *((text, [units["supply.md"], units["guide.md"]]) for text in SUMMARIES),
                       ("The invoice code differs", [units["old_api.py"], units["billing.py"]]))
    served.watch_state = lambda: state
    serve(served, b)
    yield served
    for name in ("watch_state", "current_bundle"):
        served.__dict__.pop(name, None)


def ask(daemon, query="", **more):
    answer, size = call(daemon, "atlas_map", view="conflicts", query=query, **more)
    assert "error" not in answer and size <= MAP_BUDGET
    return answer


def incumbent(daemon, query, **more):
    """The answer when a query is taken as it is written."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mcp_living, "_conflict_query", lambda query: query)
        return ask(daemon, query, **more)


def summaries(answer):
    return {c["summary"] for c in answer["conflicts"]}


# --- T01, T02: the same answers as to the plain query -------------------------------------------------

@pytest.mark.parametrize("query", [*ONLY_OPERATORS, "stale", "conflicting", "contradictions ???", "please list us the disputes, mismatches!",
                                   "(conflicts)", "conflict and contradiction", "  \tconflicts\n"])
def test_t01_a_request_for_conflicts_alone_lists_them_all(daemon, query):
    assert _conflict_query(query) == ""
    everything = incumbent(daemon, "")
    assert all(everything[name] for name in LISTS) and "encoder_reason" in everything  # also the header of an empty query
    assert ask(daemon, query) == everything


@pytest.mark.parametrize("query, subject", MIXED + [
    ("What are the contradictions in the liability cap?", "liability cap?"), ("stale crane, tariff", "crane, tariff"),
    ("conflicts in src/conflicts.py", "src/conflicts.py"), ("disputes not over shipping", "not over shipping"),
    ("the supplier's amendments", "supplier's"), ("conflicts in ConflictResolution", "ConflictResolution")])
def test_t02_a_subject_decides_alone(daemon, query, subject):
    assert _conflict_query(query) == subject
    assert ask(daemon, query, k=20) == incumbent(daemon, subject, k=20)


def test_t02_the_subject_finds_what_it_is_about_in_every_list(daemon):
    found = ask(daemon, "contradictions in liability cap")
    assert found["totals"] == {"verified": 1, "conflicts": 1, "candidates": 1} and "Open both sides" in found["hint"]
    assert found["verified"][0]["kind"] == "supersedes" and found["conflicts"][0]["summary"] == SUMMARIES[1]
    assert summaries(ask(daemon, "find disagreements about shipping")) == {SUMMARIES[0]}
    assert summaries(ask(daemon, "superseded payment terms")) == {SUMMARIES[4]}


# --- T03, T04: nothing beside the subject -------------------------------------------------------------

def test_t03_what_only_contains_the_word_for_a_conflict_is_left_out(daemon):
    query = "contradictions in liability cap"
    listed = lambda answer: tuple("Known contradictions" in json.dumps(answer[name]) for name in ("conflicts", "candidates"))
    assert listed(incumbent(daemon, query, k=20)) == (True, True)  # which is what went wrong
    assert listed(ask(daemon, query, k=20)) == (False, False)


@pytest.mark.parametrize("query", ["contradictions in photosynthesis chlorophyll", "contradictions in 7", "conflicts nli", "conflicts about \u0928"])
def test_t04_a_subject_that_matches_nothing_never_lists_everything(daemon, query):
    found = ask(daemon, query)
    if query == "contradictions in 7":  # there is no word to search for but the first, which is then meant as it is written
        assert _conflict_query(query) == query and found == incumbent(daemon, query)
        assert found["totals"] == {"verified": 0, "conflicts": 1, "candidates": 1} and summaries(found) == {SUMMARIES[2]}
        return
    assert [found[name] for name in LISTS] == [[], [], []] and set(found["totals"].values()) == {0}
    assert "No known conflict matches this query" in found["hint"] and not found.keys() & {"omitted", "truncated"}


# --- T05, T06, T07: which words count -----------------------------------------------------------------

@pytest.mark.parametrize("query", PURE)
def test_t05_a_query_without_a_word_for_conflicts_is_unchanged(daemon, query):
    assert _conflict_query(query) is query
    assert ask(daemon, query) == incumbent(daemon, query)


@pytest.mark.parametrize("query", LITERAL + LONE + [word.upper() + "?" for word in LONE])
def test_t06_names_quotations_and_a_lone_noun_are_meant_literally(daemon, query):
    assert _conflict_query(query) is query
    assert ask(daemon, query) == incumbent(daemon, query)


@pytest.mark.parametrize("mark", QUOTATION_MARKS, ids=ascii)
def test_t06_every_quotation_mark_quotes(mark):
    for query in (f"{mark}find contradictions now{mark}", f"contradictions in {mark}liability cap{mark}"):
        assert _conflict_query(query) is query


@pytest.mark.parametrize("mark", "'\u2019\uff07", ids=ascii)
def test_t06_an_apostrophe_inside_a_word_quotes_nothing(mark):
    assert _conflict_query(f"the supplier{mark}s amendments") == f"supplier{mark}s"


def test_t06_a_lone_noun_still_finds_only_what_contains_it(daemon):
    found = ask(daemon, "conflict")
    assert found["totals"] == {"verified": 0, "conflicts": 1, "candidates": 0} and summaries(found) == {"The word conflict itself"}
    assert set(ask(daemon, "contradiction")["totals"].values()) == {0}
    assert summaries(ask(daemon, '"contradictions"')) == {SUMMARIES[2]}


def test_t07_the_vocabulary_is_closed():
    assert mcp_living._CONFLICT_WORDS == set(OPERATORS) and len(OPERATORS) == len(set(OPERATORS))
    assert mcp_living._LONE_NOUNS == set(LONE) and mcp_living._REQUEST_WORDS == set(REQUEST)


@pytest.mark.parametrize("word", OPERATORS)
def test_t07_every_spelling_is_known_in_a_request(word):
    for said in (word, word.upper(), word.capitalize(), f"({word}),"):
        assert _conflict_query(f"show me the {said}") == "" and _conflict_query(f"Find {said} about Shipping") == "Shipping"
    assert _conflict_query(word) == (word if word in LONE else "")


@pytest.mark.parametrize("word", REQUEST)
def test_t07_the_words_of_a_request_go_only_with_a_word_for_conflicts(word):
    assert _conflict_query(f"{word} conflicts shipping") == "shipping" and _conflict_query(f"{word} shipping") == f"{word} shipping"


@pytest.mark.parametrize("word", """conflictual amendable staleness overridingly contradictorily disputable mismatching_ inconsistently superseder
    change difference revision version old new replace latest authority verified candidate issue error""".split())
def test_t07_words_that_come_near_are_subjects(word):
    assert _conflict_query(f"find {word} shipping") == f"find {word} shipping"
    assert _conflict_query(f"conflicts {word}") == word


# --- T08, T09: years, languages and kinds of files ----------------------------------------------------

def test_t08_a_year_is_a_subject_only_by_itself(daemon):
    assert summaries(ask(daemon, "contradictions in 2026")) == summaries(ask(daemon, "2026")) == {SUMMARIES[5]}
    assert summaries(ask(daemon, "conflicts in shipping 2026")) == {SUMMARIES[0]}
    assert not summaries(ask(daemon, "conflicts in photosynthesis 2026"))


@pytest.mark.parametrize("subject, n", [("\u8fd4\u91d1", 6), ("\u0412\u041e\u0417\u0412\u0420\u0410\u0422\u0410", 7), ("\u0935\u093e\u092a\u0938\u0940", 8)])
def test_t08_subjects_of_other_scripts_are_kept(daemon, subject, n):
    query = f"find contradictions about {subject}"
    assert _conflict_query(query) == subject and _conflict_query(f"{subject}\u3000conflicts") == subject
    assert ask(daemon, query) == incumbent(daemon, subject) and summaries(ask(daemon, query)) == {SUMMARIES[n]}
    assert _conflict_query(f"{subject}conflicts") == f"{subject}conflicts"  # one word


def with_media(b):
    """`b` with a file of each kind that this folder has none of, and a lead between each of them and a text."""
    names = {"pdf": "book.pdf", "image": "chart.png", "audio": "talk.mp3", "video": "tour.mp4"}
    pin = copy.copy(b.pin)
    object.__setattr__(pin, "source_obs", {**b.pin.source_obs, **{
        name: {**b.pin.source_obs["tariff.md"], "content_sha256": hashlib.sha256(name.encode()).hexdigest()} for name in names.values()}})
    b = b._replace(pin=pin)
    return with_candidates(b, [(end(b, name, quote="The liability cap"), end(b, "tariff.md", quote="Cranes")) for name in names.values()])


@pytest.mark.parametrize("modality", MODALITIES)
def test_t09_the_kind_of_file_is_kept(daemon, modality):
    serve(daemon, with_media(daemon.current_bundle(0)))
    everything = incumbent(daemon, "", modality=modality, k=20)
    assert sum(everything["totals"].values())
    for query in ONLY_OPERATORS:
        assert ask(daemon, query, modality=modality, k=20) == everything
    subject = "crane code liability"
    found = ask(daemon, f"disputed {subject}", modality=modality, k=20)
    assert found == incumbent(daemon, subject, modality=modality, k=20) and sum(found["totals"].values())
    for answer in (everything, found):
        for lead in answer["candidates"]:
            assert modality in ("all", *(modality_of(lead[side]["source_id"]) for side in ("src", "dst")))


# --- T10, T11: what may be told, and in which list ----------------------------------------------------

def test_t10_what_is_withheld_neither_matches_nor_is_told(daemon):
    b = daemon.current_bundle(0)
    assert set(ask(daemon, f"contradictions in {PASS}")["totals"].values()) == {0}
    args = {"query": PASS, "modality": "all"}
    assert mcp_living._disputes(b._replace(withheld={**b.withheld, "vault.docx": frozenset()}), "VERIFIED", args)  # it would match
    everything = ask(daemon, "what are the contradictions?", k=20)
    assert everything == incumbent(daemon, "", k=20)
    changes = [v.get("inserted", v.get("deleted")) for v in everything["verified"] if v["kind"] == "track_changes"]
    assert sorted(changes) == ["[withheld]", "sixty", "thirty"]
    [vault] = ask(daemon, "conflicts in vault")["verified"]  # found by its path
    assert vault["inserted"] == "[withheld]"
    for answer in (everything, vault, ask(daemon, "stale password applies")):
        assert not any(part in json.dumps(answer) for part in (PASS, "hunter2", "Correct-Horse"))


def test_t10_relations_to_other_bytes_stay_absent(daemon):
    b = daemon.current_bundle(0)
    queries = ("conflicts", "superseded liability cap")
    assert all("supersedes" in [v["kind"] for v in ask(daemon, query)["verified"]] for query in queries)
    pin = copy.copy(b.pin)
    object.__setattr__(pin, "source_obs", {**b.pin.source_obs, "supply-2026.md": {**b.pin.source_obs["supply-2026.md"], "content_sha256": "0" * 64}})
    serve(daemon, b._replace(pin=pin))
    for query in queries:
        assert "supply-2026.md" not in json.dumps([ask(daemon, query, k=20)[name] for name in LISTS])


def test_t11_every_list_holds_only_its_own(daemon):
    b = daemon.current_bundle(0)
    store, active = copy.deepcopy(b.tensions), {s: e["content_sha256"] for s, e in b.pin.source_obs.items()}
    row = {"src": end(b, "supply.md", quote="The liability cap agrees"), "dst": end(b, "tariff.md"), "nli_contra": 0.05, "nli_entail": 0.9}
    assert store.merge_nli_results([row], b.generation, active, store.policy_version, "stand-in")["merged"] == 1
    b = b._replace(tensions=store)
    assert {"nli_entailment", "explicit_reference"} <= {e["kind"] for e in store.edges.values()}
    serve(daemon, b)
    everything = ask(daemon, "find all contradictions and discrepancies", k=20)
    kinds = lambda answer, name: sorted(v["kind"] for v in answer[name])
    assert kinds(everything, "verified") == ["deprecated_call", "supersedes", *["track_changes"] * 3]
    assert kinds(everything, "candidates") == ["possible_contradiction"] * 3 and len(everything["conflicts"]) == len(SUMMARIES) + 1
    for answer in (everything, ask(daemon, "contradictions in liability cap agrees harbour", k=20)):
        assert answer["verified"] and all(v["channel"] == "VERIFIED" and "label" not in v for v in answer["verified"])
        assert answer["candidates"] and all(v["channel"] == "CANDIDATE" and v["label"] == "unverified lead; verify via atlas_open"
                                            for v in answer["candidates"])
        assert {v["id"] for v in answer["conflicts"]} <= {r["id"] for r in b.traces.conflict_trails}
        assert "liability cap agrees" not in json.dumps(answer) and '"references"' not in json.dumps(answer)
    serve(daemon, b._replace(nli_enabled=False))
    for query in ("conflicts", "contradictions in liability cap"):
        silent = ask(daemon, query)
        assert silent["candidates"] == [] and silent["totals"]["candidates"] == 0 and silent["verified"] and silent["conflicts"]


# --- T12: the room there is ---------------------------------------------------------------------------

def flooded(b):
    store, word = copy.deepcopy(b.tensions), "\u8acb\u6c42"  # escaped, six bytes for every character
    for at, (kind, channel) in enumerate((("explicit_supersession", "VERIFIED"), ("nli_contradiction", "CANDIDATE"))):
        one = next(e for e in store.edges.values() if (e["kind"], e["channel"]) == (kind, channel))
        for n in range(60):
            store._add({**one, "id": f"t_{at}{n:023x}", "src": {**one["src"], "quote": f"liability {n} " + word * 40}})
    b = b._replace(tensions=store)
    ids = [int(u) for u in b.pin.active_ids if b.pin.pointers[int(u)].source_id.endswith(".md")][:3]
    return with_conflicts(b, *((f"liability {n} " + word * 120, ids) for n in range(60)))


@pytest.mark.parametrize("k", [1, 8, 20])
def test_t12_a_flood_is_cut_exactly_as_before(daemon, k):
    b = flooded(daemon.current_bundle(0))
    serve(daemon, b)
    whole = {e["id"]: mcp_living._dispute(b, e) for e in b.tensions.edges.values() if e["kind"] in mcp_living._RELATIONS}
    whole |= {r["id"]: r for r in mcp_living._recorded(b, {"view": "conflicts", "query": "", "modality": "all"})}
    for query, plain in (("find all contradictions and discrepancies", ""), ("contradictions in liability", "liability")):
        answer = ask(daemon, query, k=k, rid=LONGEST_ID)  # `ask` measures the whole line
        assert answer == incumbent(daemon, plain, k=k, rid=LONGEST_ID)
        assert min(answer["totals"].values()) >= 60 and all(1 <= len(answer[name]) <= k for name in LISTS)
        assert all(record == whole[record["id"]] for name in LISTS for record in answer[name])
        assert {name: answer["totals"][name] - len(answer[name]) for name in LISTS} == answer["omitted"]
        assert ("truncated" in answer) == (k > 1)


# --- T13, T14, T15: only there, and nothing else ------------------------------------------------------

def test_t13_no_other_view_changes_what_was_asked(daemon, monkeypatch):
    others = [{"query": "find all contradictions"}, {"query": "contradictions in liability cap"}, {"view": "notes", "query": "conflicts in shipping"},
              {"view": "notes"}, {}, {"query": "conflicts", "modality": "code"}]
    before = [call(daemon, "atlas_map", **more)[0] for more in others]
    seen, searched, search = [], [], mcp_living._search
    monkeypatch.setattr(mcp_living, "_conflict_query", lambda query: seen.append(query) or _conflict_query(query))
    monkeypatch.setattr(mcp_living, "_search", lambda bundle, args, mask: searched.append(args["query"]) or search(bundle, args, mask))
    assert [call(daemon, "atlas_map", **more)[0] for more in others] == before and seen == []
    assert set(searched) == {more["query"] for more in others if "query" in more}  # as it was written
    supply = {hit["source_id"]: hit for hit in before[1]["hits"]}["supply.md"]
    assert "superseded_by" in [r["kind"] for r in supply["relations"]] and "error" not in before[2]
    ask(daemon, "conflicts in shipping")
    assert seen == ["conflicts in shipping"]  # once for all lists


def test_t14_the_length_is_checked_as_it_was_sent(daemon, monkeypatch):
    seen = []
    monkeypatch.setattr(mcp_living, "_conflict_query", lambda query: seen.append(query) or _conflict_query(query))
    longest = "conflicts".ljust(MAX_QUERY_CHARS)
    refused = call(daemon, "atlas_map", view="conflicts", query=longest + " ")[0]
    assert MAX_QUERY_CHARS == 2000 and refused["error"] == "invalid_arguments" and refused["argument"] == "query" and not seen
    assert ask(daemon, longest) == ask(daemon, "") and seen == [longest, ""]


def test_t14_what_every_session_is_told_is_unchanged():
    tools = json.dumps(mcp_living.TOOLS, separators=(",", ":"), ensure_ascii=False)
    assert (len(tools), len(mcp_living.INSTRUCTIONS)) == (2703, 279)
    assert hashlib.sha256((tools + mcp_living.INSTRUCTIONS).encode()).hexdigest() == (
        "e717ef7bebb9c0f0ad50b6ba980f081dd697b21b719d54f1414cc93092512123")


def test_t15_without_any_conflict_there_is_nothing_to_tell(daemon):
    b = daemon.current_bundle(0)
    store, traces = copy.deepcopy(b.tensions), copy.deepcopy(b.traces)
    store._drop(list(store.edges))
    traces.conflict_trails = []
    serve(daemon, b._replace(tensions=store, traces=traces))
    nothing = incumbent(daemon, "")
    for query in ONLY_OPERATORS:
        assert ask(daemon, query) == nothing
    assert [nothing[name] for name in LISTS] == [[], [], []] and set(nothing["totals"].values()) == {0}
    assert "Open both sides" in nothing["hint"] and "No known conflict" in ask(daemon, "conflicts in shipping")["hint"]
