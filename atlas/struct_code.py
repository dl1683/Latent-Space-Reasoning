"""Cache-only, bounded syntax facts for focused code opening and candidate leads."""
from __future__ import annotations
import functools
import posixpath
import re
import time
from typing import Mapping, NamedTuple
from collections import Counter
from ._scope_open import MAX_LINE_BYTES, MAX_SCOPE_WORK_S, MAX_TEXT_SCOPE_BYTES, Scope
LANGS = {".py": "python", ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript", ".ts": "typescript", ".tsx": "tsx", ".rs": "rust", ".kt": "kotlin", ".kts": "kotlin"}
JS = ("javascript", "typescript", "tsx")
KINDS = {"function_definition": "function", "class_definition": "class", "function_declaration": "function", "generator_function_declaration": "function", "class_declaration": "class", "abstract_class_declaration": "class", "method_definition": "method", "interface_declaration": "interface", "type_alias_declaration": "type", "enum_declaration": "enum", "function_item": "function", "struct_item": "struct", "enum_item": "enum", "trait_item": "trait", "impl_item": "impl", "object_declaration": "object"}
JS_FN = {"arrow_function", "function_expression", "generator_function"}
FIELDS = {"public_field_definition", "field_definition"}
DECORATED = FIELDS | {"method_definition", "class_declaration"}
CALLS = {"call", "call_expression", "new_expression"}
WORD = re.compile(r"[\w$]+")
Decl = NamedTuple("Decl", (("name", str), ("kind", str), ("start", int), ("end", int), ("header_end", int), ("parent", int)))
Call = NamedTuple("Call", (("name", str), ("start", int), ("end", int), ("owner", int), ("receiver", str)))
Local = NamedTuple("Local", (("name", str), ("owner", int)))
Import = NamedTuple("Import", (("alias", str), ("module", str), ("name", str), ("local", bool)))
Facts = NamedTuple("Facts", (("source_id", str), ("language", str), ("declarations", tuple[Decl, ...]), ("calls", tuple[Call, ...]), ("imports", tuple[Import, ...]), ("locals", tuple[Local, ...])))
Anchor = NamedTuple("Anchor", (("source_id", str), ("start", int), ("end", int)))
Lead = NamedTuple("Lead", (("kind", str), ("source_id", str), ("target_id", str), ("start", int), ("end", int), ("target_start", int), ("target_end", int), ("name", str)))
@functools.lru_cache(maxsize=None)
def _language(name: str):
    from tree_sitter_language_pack import Pack
    return Pack.default().language_cache_only(name)
def _text(node) -> str:
    return node.text.decode("utf-8") if node is not None else ""
def _kid(node, *types):
    return next((c for c in node.children if c.type in types), None)
def _module(source: str) -> str:
    return posixpath.splitext(source)[0].removeprefix("./").removesuffix("/index")
def _family(language: str) -> str:
    return "js" if language in JS else language
def _parameters(node):
    value = node.child_by_field_name("value")
    return (node.child_by_field_name("parameters") or node.child_by_field_name("parameter") or _kid(node, "formal_parameters", "function_value_parameters")
            or value and (value.child_by_field_name("parameters") or value.child_by_field_name("parameter")))
def _declaration(node, lang: str):
    kind, name, span = KINDS.get(node.type), node.child_by_field_name("name"), node
    if lang == "kotlin" and node.type == "class_declaration":
        name = _kid(node, "type_identifier")
        if _kid(node, "interface"):
            kind = "interface"
    elif node.type == "impl_item":
        name = node.child_by_field_name("type") or _kid(node, "type_identifier")
    elif lang in JS and node.type in FIELDS:
        name = name or node.child_by_field_name("property")
        value = node.child_by_field_name("value")
        if value is not None and value.type in ("arrow_function", "function_expression"):
            kind = "method"
    elif lang in JS and node.type == "variable_declarator":
        value = node.child_by_field_name("value")
        if value is None or value.type not in JS_FN:
            return None
        name, kind = node.child_by_field_name("name"), "function"
        if node.parent is not None and len(node.parent.named_children) == 1:
            span = node.parent
    name = name or _kid(node, "simple_identifier", "type_identifier")
    if not kind or name is None:
        return None
    if span.parent is not None and span.parent.type in ("decorated_definition", "export_statement"):
        span = span.parent
    start, end = span.start_byte, span.end_byte
    while span.prev_sibling is not None:
        previous = span.prev_sibling
        while previous is not None and previous.type in ("comment", "line_comment", "block_comment"): previous = previous.prev_sibling
        if previous is None or not ((lang == "rust" and previous.type == "attribute_item") or (lang in JS and node.type in DECORATED and previous.type == "decorator")): break
        start, span = previous.start_byte, previous
    body = node.child_by_field_name("body")
    header_end = body.start_byte if body is not None else min(node.end_byte, name.end_byte)
    if lang in JS and kind == "function" and _text(name)[:1].isupper():
        kind = "component"
    return _text(name), kind, start, end, header_end
def _callee(node):
    if node is None:
        return "?", "?"
    if node.type in ("identifier", "simple_identifier", "type_identifier", "property_identifier", "field_identifier"):
        return "", _text(node)
    if node.type in ("member_expression", "attribute", "field_expression", "navigation_expression", "scoped_identifier"):
        obj = node.child_by_field_name("object") or node.child_by_field_name("value") or node.named_children[0]
        prop = (node.child_by_field_name("property") or node.child_by_field_name("attribute") or node.child_by_field_name("field")
                or node.child_by_field_name("name") or _kid(node, "property_identifier", "field_identifier", "simple_identifier", "identifier"))
        receiver = "self" if _text(obj) in ("self", "this") else _text(obj).split(".")[0]
        return receiver or "?", _text(prop) or "?"
    if node.type in ("generic_function", "generic_type", "non_null_expression"):
        return _callee(node.named_children[0] if node.named_children else None)
    return "?", "?"
def _imports(node, source: str, lang: str) -> list[Import]:
    out = []
    if lang in JS and node.type == "import_statement":
        src = node.child_by_field_name("source")
        module = _text(src).strip("'\"`")
        local = module.startswith((".", "/"))
        module = posixpath.normpath(posixpath.join(posixpath.dirname(source), module)) if module.startswith(".") else module
        for n in node.named_children:
            for c in n.named_children:
                for s in c.named_children if c.type == "named_imports" else (c,):
                    if s.type == "import_specifier":
                        name = _text(s.child_by_field_name("name"))
                        out.append(Import(_text(s.child_by_field_name("alias")) or name, module, name, local))
                    elif s.type == "identifier" and s.parent.type == "import_clause":
                        out.append(Import(_text(s), module, "default", local))
    elif lang == "python" and node.type == "import_from_statement":
        base = _text(node.child_by_field_name("module_name"))
        dots = len(base) - len(base.lstrip("."))
        here = posixpath.dirname(source).split("/") if dots else []
        module = "/".join([*here[:len(here) - dots + 1], base.lstrip(".").replace(".", "/")]).strip("/")
        for c in node.children_by_field_name("name"):
            name = _text(c.child_by_field_name("name")) if c.type == "aliased_import" else _text(c)
            alias = _text(c.child_by_field_name("alias")) if c.type == "aliased_import" else name
            out.append(Import(alias, module, name, True))
    elif lang == "kotlin" and node.type == "import_header":
        path = _text(_kid(node, "identifier"))
        module, _, name = path.rpartition(".")
        out.append(Import(name, module.replace(".", "/"), name, True))
    return out
def analyze(source_id: str, data: bytes, *, deadline: float) -> Facts | None:
    lang = LANGS.get(posixpath.splitext(source_id)[1].lower())
    if not lang or len(data) > MAX_TEXT_SCOPE_BYTES or max(map(len, data.splitlines()), default=0) > MAX_LINE_BYTES:
        return None
    try:
        data.decode("utf-8")
        from tree_sitter import Parser
        root = Parser(_language(lang)).parse(data).root_node
        if root.has_error or time.perf_counter() > deadline:
            return None
        decls, calls, imports, locals_, seen = [], [], [], [], 0
        stack = [(root, -1)]
        while stack:
            node, owner = stack.pop()
            seen += 1
            if seen % 64 == 0 and time.perf_counter() > deadline:
                return None
            imports.extend(_imports(node, source_id, lang))
            binding = owner
            made = _declaration(node, lang)
            if made:
                name, kind, start, end, header_end = made
                parent, owner = owner, len(decls)
                decls.append(Decl(name, kind, start, end, header_end, parent))
                if parent >= 0 and decls[parent].kind in ("function", "method", "component"): locals_.append(Local(name, parent))
            params = _parameters(node)
            if params is not None and (made or node.type in JS_FN or node.type == "lambda"):
                locals_.extend(Local(w, owner) for w in WORD.findall(_text(params)))
            if node.type in ("variable_declarator", "assignment", "let_declaration", "variable_declaration", "lexical_declaration"):
                name = node.child_by_field_name("name") or node.child_by_field_name("left") or node.child_by_field_name("pattern")
                if name is not None:
                    locals_.extend(Local(w, binding) for w in WORD.findall(_text(name)))
            elif lang in JS and node.type == "catch_clause" or lang == "python" and node.type == "for_statement":
                name = node.child_by_field_name("parameter" if lang in JS else "left")
                if name is not None: locals_.extend(Local(w, binding) for w in WORD.findall(_text(name)))
            if node.type in CALLS or node.type in ("jsx_opening_element", "jsx_self_closing_element"):
                fn = node.child_by_field_name("function") or node.child_by_field_name("constructor") or node.child_by_field_name("name")
                if fn is None and lang == "kotlin" and node.named_children:
                    fn = node.named_children[0]
                receiver, name = _callee(fn)
                if name != "?":
                    calls.append(Call(name, node.start_byte, node.end_byte, owner, receiver))
            stack.extend((c, owner) for c in reversed(node.named_children))
        return Facts(source_id, lang, tuple(decls), tuple(calls), tuple(imports), tuple(locals_))
    except Exception:
        return None
def enclosing(data: bytes, start: int, end: int, facts: Facts) -> Scope | None:
    if not 0 <= start <= end <= len(data): return None
    part = data[start:end]
    core = part.strip()
    a = start + len(part) - len(part.lstrip()) if core else start
    b = a + len(core) if core else end
    candidates = [(i, d) for i, d in enumerate(facts.declarations) if d.start <= a and b <= d.end]
    for i, d in sorted(candidates, key=lambda x: x[1].end - x[1].start):
        touched = [c for c in facts.declarations if c.parent == i and a < c.end and c.start < b]
        if len(touched) > 1 and (a, b) != (d.start, d.end): return None
        return Scope(d.kind, min(start, d.start), max(end, d.end), True)
    return None
def _import_target(imp: Import, here: Facts, files: Mapping[str, Facts | None], by_name):
    if not imp.local: return []
    ext, exact, fallback = posixpath.splitext(imp.module)[1], [], []
    for sid, _, d in by_name.get(imp.name, ()):
        target = files[sid]
        if d.parent != -1 or _family(target.language) != _family(here.language): continue
        if target.source_id == imp.module or not ext and _module(target.source_id) == _module(imp.module): exact.append((d, target))
        elif ext == ".js" and posixpath.splitext(target.source_id)[1] in (".ts", ".tsx") and posixpath.splitext(target.source_id)[0] == posixpath.splitext(imp.module)[0]: fallback.append((d, target))
    return exact or fallback
def _resolve(call: Call, here: Facts, files: Mapping[str, Facts | None], by_name, locals_by_owner):
    owners, owner = {-1}, call.owner
    while owner >= 0:
        owners.add(owner)
        owner = here.declarations[owner].parent
    if any(call.name in locals_by_owner.get((here.source_id, x), ()) for x in owners): return []
    if call.receiver == "self" and 0 <= call.owner < len(here.declarations):
        parent = here.declarations[call.owner].parent
        return [(d, here) for sid, _, d in by_name.get(call.name, ()) if sid == here.source_id and d.parent == parent >= 0 and here.declarations[parent].kind in ("class", "impl", "object")]
    if call.receiver: return []
    imp = next((x for x in here.imports if x.alias == call.name), None)
    if imp: return _import_target(imp, here, files, by_name)
    return [(d, here) for sid, _, d in by_name.get(call.name, ()) if sid == here.source_id and d.parent in owners and (d.parent < 0 or here.declarations[d.parent].kind not in ("class", "impl", "object"))]
def neighbors(query: str, seed: Anchor, files: Mapping[str, Facts | None], *, limit: int = 2, deadline: float | None = None) -> tuple[Lead, ...]:
    here = files.get(seed.source_id)
    if here is None: return ()
    deadline = time.perf_counter() + MAX_SCOPE_WORK_S if deadline is None else deadline
    found = [(i, d) for i, d in enumerate(here.declarations) if d.start <= seed.start and seed.end <= d.end]
    if not found:
        overlap = [(i, d) for i, d in enumerate(here.declarations) if d.start < seed.end and seed.start < d.end]
        leaves = [x for x in overlap if not any(y != x and x[1].start <= y[1].start and y[1].end <= x[1].end for y in overlap)]
        found = leaves if len(leaves) == 1 else []
    if not found: return ()
    idx, definition = min(found, key=lambda x: x[1].end - x[1].start)
    by_name, locals_by_owner, decl_at, fan_out = {}, {}, {}, Counter()
    for sid, facts in files.items():
        if facts is None: continue
        if time.perf_counter() > deadline: return ()
        for i, d in enumerate(facts.declarations):
            by_name.setdefault(d.name, []).append((sid, i, d))
            decl_at[sid, d.start] = i
        for local in facts.locals: locals_by_owner.setdefault((sid, local.owner), set()).add(local.name)
        fan_out.update((sid, call.owner) for call in facts.calls); decl_at.update({(sid, call.start): call.owner for call in facts.calls})
    leads = []
    for call in here.calls:
        if time.perf_counter() > deadline: return ()
        if call.owner != idx: continue
        resolved = _resolve(call, here, files, by_name, locals_by_owner)
        if len(resolved) != 1: continue
        for d, target in resolved:
            leads.append(Lead("possible_definition", here.source_id, target.source_id, call.start, call.end, d.start, d.header_end, call.name))
    for source, facts in files.items():
        if facts is None: continue
        for call in facts.calls:
            if time.perf_counter() > deadline: return ()
            resolved = _resolve(call, facts, files, by_name, locals_by_owner)
            if len(resolved) != 1: continue
            for d, target in resolved:
                if target.source_id == here.source_id and d.start == definition.start and not (
                        source == here.source_id and call.owner == idx):
                    leads.append(Lead("possible_caller", here.source_id, source, definition.start, definition.header_end, call.start, call.end, call.name))
    wanted = set(WORD.findall(query.lower()))
    seed_terms = wanted & set(WORD.findall((definition.name + " " + here.source_id).lower()))
    order = {sid: i for i, sid in enumerate(files)}
    def rank(x):
        target = files[x.target_id]
        owner = decl_at.get((x.target_id, x.target_start), -1)
        caller = target.declarations[owner].name if x.kind == "possible_caller" and owner >= 0 else x.name
        cand_terms = wanted & set(WORD.findall((caller + " " + x.target_id).lower()))
        fan = fan_out[x.target_id, owner]
        return (-len(cand_terms - seed_terms), -len(cand_terms), fan, x.target_end - x.target_start, order[x.target_id], x.target_start, x.kind)
    unique = {(x.kind, x.target_id, x.target_start): x for x in leads}
    return tuple(sorted(unique.values(), key=rank)[:limit])
