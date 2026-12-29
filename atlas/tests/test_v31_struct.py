"""V3.1 Slice A: structural scopes, focused intervals, lazy leads, and disposable candidate bytes."""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import time
from types import SimpleNamespace
import pytest

from atlas import _scope_open, mcp_living, struct_code
from atlas.daemon import Daemon
from atlas.mcp_living import INSTRUCTIONS, LONGEST_ID, MAP_BUDGET, TOOLS
from atlas.struct_code import Anchor, analyze, enclosing, neighbors
from atlas.tests.test_v2d import call, pointers_of, put, running, until

SAMPLES = {
    "a.py": b"@decorator\nasync def work(value):\n    return helper(value)\n",
    "a.js": b"import {helper} from './m.js';\nexport const App = () => helper();\n",
    "a.ts": b"export interface Item { id: string }\nexport type Id = string;\nexport enum Kind { A }\nexport function work() { return helper(); }\n",
    "a.tsx": b"import {Widget} from './m';\nexport const App = () => <Widget/>;\n",
    "a.rs": b"#[test]\nfn work() { helper(); }\nstruct Item;\nimpl Item { fn method(&self) { self.other(); } fn other(&self) {} }\n",
    "a.kt": b"class Worker {\n fun work() { helper() }\n}\nobject Registry { fun make() {} }\n",
}
LONG_JS = "export function focused(\n  value,\n  options\n) {\n" + "".join(f"  const item_{n} = value + {n};\n" for n in range(80)) + "  return options;\n}\n"
SHOP = {
    "m.ts": "export function target(value: number) { return value + 1; }\n",
    "widget.tsx": "export const Widget = () => null;\n",
    "app.ts": "import {target} from './m';\nexport function entrypoint(value: number) {\n" +
              "".join(f"  const padding_{n} = {n};\n" for n in range(60)) +
              "  const invokeTarget = target(value);\n  return invokeTarget;\n}\n",
    "view.tsx": "import {Widget} from './widget';\nexport const Application = () => {\n" +
                "".join(f"  const padding_{n} = {n};\n" for n in range(60)) +
                "  const canvasLabel = 'main';\n  return <Widget/>;\n};\n",
    "long.js": LONG_JS,
    "leaky.js": "export function unsafe() {\n  const first = 1;\n" + "".join(f"  const value_{n} = {n};\n" for n in range(80)) +
                "  const password = 'hunter2-Correct-Horse-9';\n  return first;\n}\n",
    "guide.md": "# Plain\n\nA prose-only needle with no structural work.\n",
}


def facts(source, data):
    found = analyze(source, data, deadline=time.perf_counter() + 1)
    assert found is not None
    return found


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pointer_with(daemon, sid, needle):
    for pointer in pointers_of(daemon, sid):
        opened, _ = call(daemon, "atlas_open", ptr_id=pointer, scope="unit")
        if needle in opened.get("text", ""):
            return pointer
    raise AssertionError(f"no indexed passage of {sid} contains {needle}")


def code_shop(tmp_path_factory):
    root = tmp_path_factory.mktemp("v31-code")
    put(root, SHOP)
    return root


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    root = code_shop(tmp_path_factory)
    with running(root, "--encoder", "hash", "--poll-s", "60") as daemon:
        until(lambda: daemon.state == "watching" and daemon.bundle, "code is indexed")
        yield daemon


def test_a01_six_grammars_and_extension_aliases():
    assert set(SAMPLES) == {"a.py", "a.js", "a.ts", "a.tsx", "a.rs", "a.kt"}
    assert [facts(sid, data).language for sid, data in SAMPLES.items()] == [
        "python", "javascript", "typescript", "tsx", "rust", "kotlin"]
    for suffix in ("js", "jsx", "mjs", "cjs"):
        assert facts("x." + suffix, SAMPLES["a.js"].replace(b"./m.js", b"./m")).language == "javascript"
    assert facts("x.kts", SAMPLES["a.kt"]).language == "kotlin"
    assert {d.name for d in facts("a.kt", SAMPLES["a.kt"]).declarations} == {"Worker", "work", "Registry", "make"}


def test_a02_missing_grammar_package_abi_and_parser_failure_degrade(monkeypatch):
    real = struct_code._language
    for error in (ImportError, RuntimeError, TypeError):
        monkeypatch.setattr(struct_code, "_language", lambda *_: (_ for _ in ()).throw(error("unavailable")))
        assert analyze("a.py", b"def f(): pass\n", deadline=time.perf_counter() + 1) is None
    monkeypatch.setattr(struct_code, "_language", real)
    import tree_sitter
    monkeypatch.setattr(tree_sitter, "Parser", lambda *_: (_ for _ in ()).throw(RuntimeError("ABI")))
    assert analyze("a.js", SAMPLES["a.js"], deadline=time.perf_counter() + 1) is None


def test_a03_python_decorators_async_nesting_and_malformed_behavior():
    raw = b"@dec\nclass Outer:\n    @dec\n    async def f(self):\n        def inner():\n            return 1\n        return inner\n"
    found = facts("a.py", raw)
    inner = raw.index(b"return 1")
    scope = enclosing(raw, inner, inner + 4, found)
    assert scope.kind == "function" and raw[scope.start:scope.end].startswith(b"def inner")
    classic = _scope_open.resolve_scope(raw, inner, inner + 4, "python")
    assert raw[classic.start:classic.end].startswith(b"        def inner") and classic.complete
    decorated = _scope_open.resolve_scope(raw, raw.index(b"@dec"), raw.index(b"class Outer") + 5, "python")
    assert decorated.start == 0 and decorated.kind == "class"
    assert _scope_open.resolve_scope(b"def broken(:\n", 0, 4, "python").complete is False
    assert analyze("bad.py", b"def broken(:\n", deadline=time.perf_counter() + 1) is None


def test_a04_js_ts_exports_arrows_methods_classes_jsx_and_tsx():
    for sid in ("a.js", "a.ts", "a.tsx"):
        found = facts(sid, SAMPLES[sid])
        for decl in found.declarations:
            scope = enclosing(SAMPLES[sid], decl.start, decl.end, found)
            assert scope is not None and SAMPLES[sid][scope.start:scope.end].startswith(b"export")
    raw = b"class A { method() { this.other(); } other() {} }\n"
    found = facts("x.js", raw)
    at = raw.index(b"this.other")
    assert enclosing(raw, at, at + 4, found).kind == "method"
    assert any(c.name == "other" and c.receiver == "self" for c in found.calls)


def test_a05_rust_attributes_impl_methods_and_kotlin_declarations():
    rust = facts("a.rs", SAMPLES["a.rs"])
    first = rust.declarations[0]
    assert SAMPLES["a.rs"][first.start:first.end].startswith(b"#[test]\nfn work")
    assert {d.kind for d in rust.declarations} >= {"function", "struct", "impl"}
    kotlin = facts("a.kt", SAMPLES["a.kt"])
    assert {d.kind for d in kotlin.declarations} >= {"class", "function", "object"}


def test_a06_cross_sibling_errors_limits_and_deadlines_never_claim_completeness():
    raw = b"class A { one() { return 1; } two() { return 2; } }\n"
    found = facts("x.js", raw)
    assert enclosing(raw, raw.index(b"return 1"), raw.index(b"return 2") + 8, found) is None
    assert analyze("bad.ts", b"function broken( {", deadline=time.perf_counter() + 1) is None
    assert analyze("big.js", b"x" * 262_145, deadline=time.perf_counter() + 1) is None
    assert analyze("line.js", b"x" * 16_385, deadline=time.perf_counter() + 1) is None
    assert analyze("a.py", SAMPLES["a.py"], deadline=time.perf_counter() - 1) is None


def test_a07_real_complete_auto_and_unit_open_preserve_payload_and_digests(shop):
    pointer = pointer_with(shop, "app.ts", "invokeTarget")
    opened, _ = call(shop, "atlas_open", ptr_id=pointer, max_chars=16000)
    unit, _ = call(shop, "atlas_open", ptr_id=pointer, scope="unit")
    raw = (shop.root / "app.ts").read_bytes()
    span = opened["returned_span"]
    assert opened["scope"]["kind"] == "function" and opened["scope"]["complete"]
    assert raw[span["byte_start"]:span["byte_end"]].decode() == opened["text"]
    assert opened["returned_span_sha256"] == digest(opened["text"].encode())
    assert unit["scope"]["mode"] == unit["scope"]["kind"] == "unit"
    assert unit["scope"]["complete"] and unit["scope"]["fallback_reason"] is None
    assert unit["text"].encode() == raw[unit["returned_span"]["byte_start"]:unit["returned_span"]["byte_end"]]
    assert unit["span_sha256"] == opened["span_sha256"] == unit["unit_span_sha256"]


def test_a08_oversized_real_function_returns_disjoint_exact_header_and_body(shop):
    raw = (shop.root / "long.js").read_bytes()
    pointer = pointer_with(shop, "long.js", "item_40")
    before = {session: set(keys) for session, keys in shop.opens.items()}
    opened = mcp_living.atlas_open(shop, shop.bundle, {"ptr_id": pointer, "max_chars": 1400, "max_pages": 1,
        "render": False, "verify_semantic": False, "scope": "auto"}, "header-session")
    assert sum(len(set(shop.opens.get(session, {})) - before.get(session, set())) for session in shop.opens) == 1
    header = opened["scope"].get("header")
    assert header and not opened["scope"]["complete"] and opened["truncated"]
    body = opened["returned_span"]
    assert body["byte_end"] <= header["byte_start"] or header["byte_end"] <= body["byte_start"]
    assert raw[body["byte_start"]:body["byte_end"]].decode() == opened["text"]
    assert raw[header["byte_start"]:header["byte_end"]].decode() == header["text"]
    assert header["sha256"] == digest(header["text"].encode()) and len(header["text"].splitlines()) <= 3
    assert len(opened["text"]) + len(header["text"]) <= 1400 and header["text"].startswith("export function focused")


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("prefix", ["", "\ufeff"])
def test_a09_focus_properties_utf8_emoji_crlf_bom_tiny_budgets_and_long_lines(newline, prefix):
    data = (prefix + "def f(😀):" + newline + newline.join(f"    x{n} = 'région 🚀 {n}'" for n in range(30)) + newline).encode()
    scope = _scope_open.Scope("function", 0, len(data), True)
    text = data.decode()
    starts = [len(text[:i].encode()) for i in range(10, len(text) - 10, max(1, len(text) // 11))]
    for start in starts:
        for end in (start, start + len(text[len(data[:start].decode()):][:17].encode())):
            for budget in (1, 2, 7, 31, 80, 200, 16_000):
                body, header = _scope_open.focus_window(data, scope, start, end, budget)
                assert data[body.start:body.end].decode() == body.text
                assert len(body.text) + (len(header.text) if header else 0) <= budget
                assert body.total_chars == len(data.decode())
                if header:
                    assert data[header.start:header.end].decode() == header.text
                    assert len(header.text) <= budget // 2 and len(header.text.splitlines()) <= 3
                    assert body.end <= header.start or header.end <= body.start
    long_line = b"def f(): " + b"x" * 20_000
    body, _ = _scope_open.focus_window(long_line, _scope_open.Scope("function", 0, len(long_line), True), 100, 120, 80)
    assert long_line[body.start:body.end].decode() == body.text and len(body.text) <= 80


def test_a10_withheld_gap_narrows_auto_to_the_safe_unit_and_credits_it_once(shop):
    pointers = pointers_of(shop, "leaky.js")
    safe = next(p for p in pointers if (unit := call(shop, "atlas_open", ptr_id=p, scope="unit")[0]).get("verified")
                and "password" not in unit["text"])
    held = pointers[-1]
    credited = lambda ptr, session, **more: (mcp_living.atlas_open(shop, shop.bundle, {"ptr_id": ptr, "max_chars": 200, "max_pages": 1,
        "render": False, "verify_semantic": False, "scope": "auto", **more}, session), len(shop.opens.get(session, {})))
    before = copy.deepcopy(shop.opens)
    with pytest.raises(mcp_living.ToolError, match="secret_refused"):
        credited(held, "refused", max_chars=1)
    assert shop.opens == before
    given, credits = credited(safe, "given")
    assert credits == 1 and given["verified"] and given["scope"]["fallback_reason"] == "withheld_neighbor"
    assert given["scope"]["kind"] == "unit" and not given["scope"]["complete"] and "header" not in given["scope"]
    unit, _ = call(shop, "atlas_open", ptr_id=safe, scope="unit")
    assert given["text"] in unit["text"]
    assert unit["verified"] and "password" not in unit["text"]
    assert "leaky.js" not in shop.bundle.code_bytes


def test_a11_edit_withdrawal_and_stale_generation_reject_old_evidence(tmp_path):
    put(tmp_path, {"a.ts": "export function oldName() { return 1; }\n"})
    with running(tmp_path, "--encoder", "hash", "--poll-s", "60") as daemon:
        until(lambda: daemon.bundle, "indexed")
        old = pointers_of(daemon, "a.ts")[0]
        put(tmp_path, {"a.ts": "export function newName() { return 2; }\n"})
        assert daemon.refresh_now(10)
        until(lambda: daemon.bundle.pin.source_obs["a.ts"]["content_sha256"] == digest((tmp_path / "a.ts").read_bytes()), "edit")
        assert call(daemon, "atlas_open", ptr_id=old)[0]["error"] in ("stale_generation", "stale_cursor")
        current = pointers_of(daemon, "a.ts")[0]
        (tmp_path / "a.ts").unlink()
        assert daemon.refresh_now(10)
        until(lambda: "a.ts" not in daemon.bundle.pin.source_obs, "withdrawal")
        assert call(daemon, "atlas_open", ptr_id=current)[0]["error"] in ("stale_generation", "stale_cursor")


def test_a12_real_forward_reverse_and_jsx_leads_project_to_current_certified_pointers(shop):
    forward, _ = call(shop, "atlas_map", query="invokeTarget", modality="code", k=8)
    direct = next(h for h in forward["hits"] if h["source_id"] == "app.ts")
    definition = next(r for r in direct.get("relations", []) if r["kind"] == "possible_definition")
    assert definition["channel"] == "candidate" and definition["source_id"] == "m.ts" and definition["witness"].startswith("L")
    assert definition["ptr_id"] in pointers_of(shop, "m.ts")
    reverse, _ = call(shop, "atlas_map", query="target value", modality="code", k=8)
    target = next(h for h in reverse["hits"] if h["source_id"] == "m.ts")
    callers = [r for r in target.get("relations", []) if r["kind"] == "possible_caller"]
    assert any(r["source_id"] == "app.ts" and r["ptr_id"] in pointers_of(shop, "app.ts") for r in callers)
    jsx, _ = call(shop, "atlas_map", query="canvasLabel", modality="code", k=8)
    view = next(h for h in jsx["hits"] if h["source_id"] == "view.tsx")
    assert any(r["kind"] == "possible_definition" and r["source_id"] == "widget.tsx" for r in view.get("relations", []))
    assert "scope: L" in view["spans"][0]["cue"]


def test_a13_duplicates_shadowing_comments_strings_unknown_receivers_and_unresolved_imports_abstain():
    duplicate = facts("x.ts", b"function f() { return target(); }\nfunction target() {}\nfunction target() {}\n")
    seed = duplicate.declarations[0]
    assert neighbors("target", Anchor("x.ts", seed.start, seed.end), {"x.ts": duplicate}) == ()
    shadow = facts("x.ts", b"import {target} from './m';\nfunction f(target: any) { return target(); }\n")
    seed = shadow.declarations[0]
    assert neighbors("target", Anchor("x.ts", seed.start, seed.end), {"x.ts": shadow}) == ()
    unknown = facts("x.ts", b"function target() {}\nfunction f() { return obj.target(); }\n")
    seed = unknown.declarations[1]
    assert neighbors("target", Anchor("x.ts", seed.start, seed.end), {"x.ts": unknown}) == ()
    unresolved = facts("x.ts", b"import {target} from './missing';\nfunction f() { target(); }\n")
    seed = unresolved.declarations[0]
    assert neighbors("target", Anchor("x.ts", seed.start, seed.end), {"x.ts": unresolved}) == ()
    inert = facts("x.ts", b"function f() { const s = 'target()'; /* target() */ return s; }\nfunction target() {}\n")
    assert len(inert.calls) == 0


def test_a14_search_enrichment_preserves_incumbents_and_bridge_path(shop, monkeypatch):
    args = dict(query="invokeTarget", modality="code", k=8)
    enriched, _ = call(shop, "atlas_map", **args)
    original = mcp_living._enrich_code
    monkeypatch.setattr(mcp_living, "_enrich_code", lambda payload, *a: payload)
    plain, _ = call(shop, "atlas_map", **args)
    def strip(hit):
        return {k: v for k, v in hit.items() if k not in ("relations", "more_candidates", "spans")}
    assert [h["source_id"] for h in enriched["hits"]] == [h["source_id"] for h in plain["hits"]]
    assert [[s["ptr_id"] for s in h["spans"]] for h in enriched["hits"]] == [[s["ptr_id"] for s in h["spans"]] for h in plain["hits"]]
    def spans(hits):
        return [[{k: v for k, v in s.items() if k != "cue"} for s in h["spans"]] for h in hits]
    assert spans(enriched["hits"]) == spans(plain["hits"])
    assert [strip(h) for h in enriched["hits"]] == [strip(h) for h in plain["hits"]]
    monkeypatch.setattr(mcp_living, "_enrich_code", original)
    monkeypatch.setattr(struct_code, "analyze", lambda *a, **k: pytest.fail("bridges must not parse"))
    bridged, _ = call(shop, "atlas_map", query="invokeTarget", modality="code", include_bridges=True)
    assert "hits" in bridged


def test_a15_map_does_no_corpus_io_cache_is_bounded_and_cold_refill_is_writer_side(shop, tmp_path, monkeypatch):
    monkeypatch.setattr(mcp_living.atlas.chunk, "_read_scanned_file", lambda *a, **k: pytest.fail("map read corpus bytes"))
    mapped, _ = call(shop, "atlas_map", query="invokeTarget", modality="code")
    assert mapped["hits"] and "m.ts" in shop.bundle.code_bytes
    monkeypatch.undo()
    bare = Daemon.__new__(Daemon)
    bare.code_bytes = __import__("collections").OrderedDict()
    for n in range(1100):
        raw = f"export const x{n} = {n};\n".encode()
        bare._cache_code(f"f{n}.ts", raw, digest(raw), "1")
    assert len(bare.code_bytes) <= 1024 and sum(len(v[1]) for v in bare.code_bytes.values()) <= 16 * 1024 * 1024
    bare.code_bytes.clear()
    for n in range(90):
        raw = b"x" * 200_000
        bare._cache_code(f"large{n}.ts", raw, digest(raw), "1")
    assert sum(len(v[1]) for v in bare.code_bytes.values()) <= 16 * 1024 * 1024
    root = tmp_path / "cold"
    put(root, {f"f{n}.ts": f"export function name{n}() {{ return {n}; }}\n" for n in range(6)})
    with running(root, "--encoder", "hash", "--poll-s", "60") as first:
        until(lambda: first.bundle, "initial index")
    with running(root, "--encoder", "hash", "--poll-s", "60") as daemon:
        until(lambda: daemon.bundle, "cold index")
        assert not daemon.bundle.code_bytes and len(daemon.code_wanted) <= 16
        daemon._ask(daemon._refill_code).result(20)
        assert len(daemon.bundle.code_bytes) == 4
        daemon._ask(daemon._refill_code).result(20)
        assert len(daemon.bundle.code_bytes) == 6
        assert not any("graph" in p.name or "code_bytes" in p.name for p in (root / ".atlas").iterdir())
        sid = "f0.ts"
        put(root, {sid: "export function replacement() { return 9; }\n"})
        assert daemon.refresh_now(10)
        until(lambda: daemon.bundle.pin.source_obs[sid]["content_sha256"] == digest((root / sid).read_bytes()), "cache edit")
        assert all(entry[0] == daemon.bundle.pin.source_obs[s]["content_sha256"] for s, entry in daemon.bundle.code_bytes.items())


def test_a16_wire_map_budget_noncode_parity_and_no_torch(shop, monkeypatch):
    assert [t["name"] for t in TOOLS] == ["atlas_map", "atlas_open", "atlas_changes", "atlas_trace"]
    assert len(json.dumps(TOOLS, separators=(",", ":")) + INSTRUCTIONS) <= 3000
    answer = mcp_living.atlas_map(shop, shop.bundle, dict(query="invokeTarget", modality="code", k=20, view="search",
        include_bridges=False), "test", LONGEST_ID)
    assert mcp_living._excess(answer, MAP_BUDGET, LONGEST_ID) <= 0
    monkeypatch.setattr(struct_code, "analyze", lambda *a, **k: pytest.fail("non-code query parsed code"))
    text, _ = call(shop, "atlas_map", query="prose-only needle", modality="text")
    assert text["hits"][0]["source_id"] == "guide.md" and "relations" not in text["hits"][0]
    program = "import time,sys; from atlas.struct_code import analyze; analyze('x.ts',b'function f() {}',deadline=time.perf_counter()+1); assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-B", "-c", program], check=True)


def test_a17_disabled_grammars_keep_base_behavior_and_production_file_is_bounded(shop, monkeypatch):
    monkeypatch.setattr(struct_code, "analyze", lambda *a, **k: None)
    pointer = pointer_with(shop, "app.ts", "invokeTarget")
    opened, _ = call(shop, "atlas_open", ptr_id=pointer)
    assert opened["verified"] and opened["scope"]["kind"] in ("context", "unit") and not opened["scope"]["complete"]
    mapped, _ = call(shop, "atlas_map", query="invokeTarget", modality="code")
    assert mapped["hits"] and all("possible_definition" not in r["kind"] for h in mapped["hits"] for r in h.get("relations", []))
    assert len((struct_code.__file__ and open(struct_code.__file__, encoding="utf-8").read().splitlines())) <= 250


def test_a18_broken_candidate_is_excluded_from_map_facts_and_neighbors(tmp_path):
    put(tmp_path, {
        "a.ts": "export function entrypoint() { return uniqueAlpha + sharedNeedle; }\n",
        "b.ts": "function broken( { sharedNeedle\n",
    })
    with running(tmp_path, "--encoder", "hash", "--poll-s", "60") as daemon:
        until(lambda: daemon.state == "watching" and len(daemon.bundle.code_bytes) == 2, "both candidates cached")
        mapped, _ = call(daemon, "atlas_map", query="uniqueAlpha sharedNeedle", modality="code", k=8)
        assert "error" not in mapped and mapped["hits"][0]["source_id"] == "a.ts"
        assert {h["source_id"] for h in mapped["hits"]} == {"a.ts", "b.ts"}
    valid = facts("a.ts", b"import {target} from './m';\nexport function entrypoint() { return target(); }\n")
    seed = valid.declarations[0]
    assert neighbors("target", Anchor("a.ts", seed.start, seed.end), {"a.ts": valid, "b.ts": None}) == ()


def test_a19_ts_comment_between_decorator_and_method_stays_in_checked_scope(tmp_path):
    raw = ("export class A {\n @decorate('token = hunter2-Correct-Horse-9')\n // decorator custody comment\n one() {\n" +
           "".join(f"  const padding_{n} = {n};\n" for n in range(80)) + "  return marker;\n }\n}\n").encode()
    found = facts("decorated.ts", raw)
    at = raw.index(b"return marker")
    scope = enclosing(raw, at, at + 6, found)
    assert scope.kind == "method" and raw[scope.start:scope.end].startswith(b"@decorate")
    put(tmp_path, {"decorated.ts": raw})
    with running(tmp_path, "--encoder", "hash", "--poll-s", "60") as daemon:
        until(lambda: daemon.state == "watching" and daemon.bundle, "decorated source indexed")
        pointer = pointer_with(daemon, "decorated.ts", "return marker")
        given, _ = call(daemon, "atlas_open", ptr_id=pointer)
        unit, _ = call(daemon, "atlas_open", ptr_id=pointer, scope="unit")
        assert given["scope"]["fallback_reason"] == "withheld_neighbor" and given["text"] == unit["text"]
        assert unit["verified"] and "hunter2-Correct-Horse-9" not in json.dumps((unit, given))


@pytest.mark.parametrize("suffix", ["js", "jsx"])
def test_a20_class_field_functions_scope_as_methods_and_reject_sibling_crossing(suffix):
    raw = b"export class C { one = () => { return 'first'; }; two = function() { return 'second'; }; }\n"
    found = facts(f"fields.{suffix}", raw)
    fields = {d.name: d for d in found.declarations if d.name in ("one", "two")}
    assert {name: d.kind for name, d in fields.items()} == {"one": "method", "two": "method"}
    at = raw.index(b"return 'first'")
    scope = enclosing(raw, at, at + 6, found)
    assert scope.kind == "method" and raw[scope.start:scope.end].startswith(b"one =")
    crossing = enclosing(raw, at, raw.index(b"return 'second'") + 6, found)
    assert crossing is None or not (crossing.kind == "class" and crossing.complete)
    decorated_raw = b"class C { @dec one = () => 1; }\n"
    decorated = facts("fields.ts", decorated_raw)
    assert decorated.declarations[1].start == decorated_raw.index(b"@dec")


def _import_leads(caller_sid, caller, targets):
    parsed = {caller_sid: facts(caller_sid, caller)}
    parsed.update({sid: facts(sid, raw) for sid, raw in targets.items()})
    seed = next(d for d in parsed[caller_sid].declarations if d.name in ("entrypoint", "f"))
    return neighbors("target", Anchor(caller_sid, seed.start, seed.end), parsed)


def test_a21_import_resolution_respects_family_extensions_paths_and_top_level():
    js = b"import {target} from './m';\nexport function entrypoint() { return target(); }\n"
    assert _import_leads("a.js", js, {"m.py": b"def target(): pass\n"}) == ()
    py = b"from m import target\ndef entrypoint():\n    return target()\n"
    assert _import_leads("a.py", py, {"m.ts": b"export function target() {}\n"}) == ()
    explicit = js.replace(b"'./m'", b"'./m.js'")
    assert _import_leads("a.js", explicit, {"m.py": b"def target(): pass\n"}) == ()
    mismatch = js.replace(b"'./m'", b"'./m.jsx'")
    assert _import_leads("a.ts", mismatch, {"m.ts": b"export function target() {}\n"}) == ()
    bare = js.replace(b"'./m'", b"'m'")
    assert _import_leads("a.ts", bare, {"m.ts": b"export function target() {}\n"}) == ()
    nested = {"m.ts": b"export function outer() { function target() {} }\n"}
    assert _import_leads("a.ts", js, nested) == ()
    fallback = _import_leads("a.ts", explicit, {"m.ts": b"export function target() {}\n"})
    assert any(x.kind == "possible_definition" and x.target_id == "m.ts" for x in fallback)


def test_a22_block_locals_and_all_arrow_parameter_forms_shadow_imports():
    target = {"m.ts": b"export function target() {}\n"}
    block = (b"import {target} from './m';\nexport function entrypoint(value) {\n"
             b" if (value) { const target = () => 1; return target(); }\n}\n")
    assert _import_leads("a.ts", block, target) == ()
    for parameters in (b"(target)", b"target"):
        caller = b"import {target} from './m';\nexport const f = " + parameters + b" => target();\n"
        assert _import_leads("a.ts", caller, target) == ()

def test_a23_catch_python_for_nested_declarations_and_explicit_barrels_abstain():
    target = {"m.ts": b"export function target() {}\n"}
    caught = b"import {target} from './m';\nexport function f() { try {} catch (target) { target(); } }\n"
    assert _import_leads("a.ts", caught, target) == ()
    loop = b"from m import target\ndef f(items):\n    for target in items:\n        target()\n"
    assert _import_leads("a.py", loop, {"m.py": b"def target(): pass\n"}) == ()
    nested = b"function outer() { function target() {} }\nfunction f() { target(); }\n"
    assert _import_leads("a.ts", nested, {}) == ()
    shadowed = b"import {target} from './m';\nexport function f() { function target() {} target(); }\n"
    assert _import_leads("a.ts", shadowed, target) == ()
    blocked = b"function f() { if (value) { function target() {} } target(); }\n"
    assert _import_leads("a.ts", blocked, {}) == ()
    explicit = b"import {target} from './m.js';\nexport function f() { target(); }\n"
    assert _import_leads("a.ts", explicit, {"m/index.ts": b"export function target() {}\n"}) == ()


def test_a24_neighbors_is_indexed_and_fast_on_twelve_kibibytes():
    raw = "".join(f"function target{n}() {{ return {n}; }}\nfunction caller{n}() {{ target{n}(); }}\n"
                  for n in range(180)).encode()
    assert len(raw) >= 12 * 1024
    parsed = facts("scale.js", raw)
    seed = next(d for d in parsed.declarations if d.name == "caller0")
    started = time.perf_counter()
    leads = neighbors("target0", Anchor("scale.js", seed.start, seed.end), {"scale.js": parsed}, limit=4)
    elapsed = time.perf_counter() - started
    assert leads and elapsed < 0.050


def test_a25_neighbor_ranking_coverage_fanout_and_incumbent_order():
    def targets(parsed, query):
        seed = parsed["seed.ts"].declarations[0]
        return [lead.target_id for lead in neighbors(query, Anchor("seed.ts", seed.start, seed.end), parsed, limit=8)]

    coverage = {
        "seed.ts": b"import {alpha} from './entrypoint'; import {beta} from './shared'; import {gamma} from './entrypoint-gamma';\nfunction entrypoint() { alpha(); beta(); gamma(); }\n",
        "entrypoint.ts": b"export function alpha() {}\n",
        "shared.ts": b"export function beta() {}\n",
        "entrypoint-gamma.ts": b"export function gamma() {}\n",
    }
    parsed = {sid: facts(sid, raw) for sid, raw in coverage.items()}
    assert targets(parsed, "entrypoint shared gamma") == ["entrypoint-gamma.ts", "shared.ts", "entrypoint.ts"]
    tied = {
        "seed.ts": b"import {alpha} from './z-shared'; import {bravo} from './a-shared'; import {gamma} from './hub-shared';\nfunction entrypoint() { alpha(); bravo(); gamma(); }\n",
        "z-shared.ts": b"export function alpha() { return 1; }\n",
        "a-shared.ts": b"export function bravo() { return 1; }\n",
        "hub-shared.ts": b"export function gamma() { return noise(); }\n",
    }
    parsed = {sid: facts(sid, raw) for sid, raw in tied.items()}
    assert targets(parsed, "shared") == ["z-shared.ts", "a-shared.ts", "hub-shared.ts"]


def test_a26_published_code_bytes_survive_writer_mutation_and_eviction(tmp_path):
    put(tmp_path, {"a.ts": "export function one() { return 1; }\n"})
    with running(tmp_path, "--encoder", "hash", "--poll-s", "60") as daemon:
        until(lambda: daemon.bundle and daemon.bundle.code_bytes, "code cache published")
        old_bundle = daemon.bundle
        expected = dict(old_bundle.code_bytes)
        def mutate():
            daemon.code_bytes.clear()
            daemon.code_bytes["b.ts"] = ("0" * 64, b"export function two() {}\n")
        daemon._ask(mutate).result(5)
        assert dict(old_bundle.code_bytes) == expected
        with pytest.raises(TypeError):
            old_bundle.code_bytes["c.ts"] = ("1" * 64, b"")


def test_a27_retry_parse_budget_covers_all_new_files_and_bytes(monkeypatch):
    sources = [f"f{n}.ts" for n in range(6)]
    blobs = {sid: b"x" * (60 * 1024) for sid in sources}
    cache = {sid: (digest(data), data) for sid, data in blobs.items()}
    pin = SimpleNamespace(
        source_obs={sid: {"content_sha256": cache[sid][0]} for sid in sources},
        _generation=SimpleNamespace(source_to_units={sid: (n,) for n, sid in enumerate(sources)}),
        active_set=set(range(6)),
    )
    bundle = SimpleNamespace(pin=pin, clean_units=set(range(6)), code_bytes=cache)
    args = {"view": "search", "query": "needle", "include_bridges": False, "modality": "all"}
    memo, parsed = ({}, {}), []
    monkeypatch.setattr(struct_code, "analyze", lambda sid, data, **kwargs: parsed.append((sid, len(data))))
    for group in (sources[:2], sources[2:]):
        payload = {"hits": [{"source_id": sid, "spans": []} for sid in group]}
        mcp_living._enrich_code(payload, bundle, args, LONGEST_ID, memo)
    assert len(parsed) <= 4
    assert sum(size for _, size in parsed) <= 256 * 1024
    assert len(parsed) == 4 and sum(size for _, size in parsed) == 240 * 1024


def test_a28_focus_window_expands_on_both_sides_of_late_passage():
    raw = ("def f():\n" + "".join(f"    value_{n} = {n}\n" for n in range(40))).encode()
    at = raw.index(b"value_30")
    body, header = _scope_open.focus_window(raw, _scope_open.Scope("function", 0, len(raw), True), at, at + 8, 120)
    assert "value_29" in body.text and "value_31" in body.text
    assert raw[body.start:body.end].decode() == body.text
    assert header is None or raw[header.start:header.end].decode() == header.text


def test_a29_evicted_memoized_target_never_formats_empty_witness(shop):
    args = dict(view="search", query="invokeTarget", include_bridges=False, modality="code")
    mapped, _ = call(shop, "atlas_map", query=args["query"], modality="code", k=8)
    hit = copy.deepcopy(next(h for h in mapped["hits"] if h["source_id"] == "app.ts"))
    hit.pop("relations", None)
    parsed = {sid: facts(sid, data) for sid, (_, data) in shop.bundle.code_bytes.items()}
    memo = parsed, {sid: len(data) for sid, (_, data) in shop.bundle.code_bytes.items()}
    kept = {sid: entry for sid, entry in shop.bundle.code_bytes.items() if sid != "m.ts"}
    evicted = shop.bundle._replace(code_bytes=kept)
    enriched = mcp_living._enrich_code({"hits": [hit]}, evicted, args, LONGEST_ID, memo)
    assert not enriched["hits"][0].get("relations")


def test_a30_reverse_ranking_uses_caller_name_and_caller_scoped_fanout():
    raw = ("function target() {}\nfunction noisy() { target(); " +
           "".join(f"noise{n}(); " for n in range(12)) + "}\nfunction queryMatch() { target(); }\n").encode()
    parsed = facts("x.ts", raw)
    seed = next(d for d in parsed.declarations if d.name == "target")
    wanted = next(d for d in parsed.declarations if d.name == "queryMatch")
    leads = neighbors("queryMatch", Anchor("x.ts", seed.start, seed.end), {"x.ts": parsed}, limit=2)
    assert [lead.kind for lead in leads] == ["possible_caller", "possible_caller"]
    assert wanted.start <= leads[0].target_start < wanted.end


def test_a31_seed_parse_failure_preserves_other_hit_scope_cues_within_budget(shop, monkeypatch):
    args = dict(view="search", query="invokeTarget", include_bridges=False, modality="code")
    mapped, _ = call(shop, "atlas_map", query=args["query"], modality="code", k=8)
    hits = [copy.deepcopy(h) for h in mapped["hits"] if h["source_id"] in ("app.ts", "m.ts")]
    assert len(hits) == 2
    for hit in hits:
        hit.pop("relations", None)
        hit["spans"][0].pop("cue", None)
    real_analyze = struct_code.analyze
    monkeypatch.setattr(struct_code, "analyze", lambda sid, data, **kw: None if sid == hits[0]["source_id"] else real_analyze(sid, data, **kw))
    enriched = mcp_living._enrich_code({"hits": copy.deepcopy(hits)}, shop.bundle, args, LONGEST_ID, ({}, {}))
    assert "scope: L" not in enriched["hits"][0]["spans"][0].get("cue", "")
    assert "scope: L" in enriched["hits"][1]["spans"][0].get("cue", "")
    monkeypatch.setattr(mcp_living, "MAP_BUDGET", 10)
    bounded = mcp_living._enrich_code({"hits": copy.deepcopy(hits)}, shop.bundle, args, LONGEST_ID, ({}, {}))
    assert "scope: L" not in bounded["hits"][1]["spans"][0].get("cue", "")
