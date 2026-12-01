"""Codebase corpora with exact, statically derived ground truth for atlas-lane end-to-end tasks.

Four local Python codebases are snapshotted, so the truth cannot drift when the live repos change.
Every answer is computed from the snapshot by a stdlib `ast` analysis: definitions, resolved
references, call graph, import graph, CLI flags and environment variables, and value
propagation across function boundaries. No model is involved and there is no training.

CLI (run from any directory):
    python tasks.py build    # snapshot -> analysis -> tasks.jsonl, MANIFEST.json, graphs
    python tasks.py check    # re-verify the pins and the sanity of every evidence span
    python tasks.py stats

Python:
    from tasks import load, documents, score_spans, score_items, check_call_path
    corpus = load("sidecar")            # or "all", or a list of repo names
    for task in corpus.tasks: ...
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict, deque
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import warnings

warnings.filterwarnings("ignore", category=SyntaxWarning)

HERE = Path(__file__).resolve().parent
DATA = Path("C:/Users/devan/lsr_atlas_data/tasks_code")
SNAPSHOT = DATA / "snapshot.json"
GRAPHS = DATA / "graphs.json"
# The LSR repo is public: tasks name private-repo identifiers, so all outputs live outside it.
TASKS = DATA / "tasks.jsonl"
MANIFEST = DATA / "MANIFEST.json"
PROJECTS = Path("C:/Users/devan/Projects")

REPOS = {
    # The atlas_lane folder is excluded: it is in flux and contains this file.
    "lsr_exp": dict(root=PROJECTS / "Latent-Space-Reasoning-rr/experiments",
                    include=["*.py", "joint_corpus_v0/**/*.py", "joint_corpus_v1/**/*.py",
                             "joint_prose_v1/**/*.py", "atlas_transport_kernel/**/*.py",
                             "research/**/*.py"],
                    strip=["experiments."]),
    "sutra_tools": dict(root=PROJECTS / "AI Moonshots/moonshot-sutra/astra/tools",
                        include=["*.py"], strip=[]),
    "sidecar": dict(root=PROJECTS / "stateful-sidecar",
                    include=["src/**/*.py", "tests/**/*.py", "hooks/**/*.py"], strip=["src."]),
    "engine": dict(root=PROJECTS / "engine-harness",
                   include=["harness/**/*.py", "battery/**/*.py"], strip=[]),
}

# Same exclusions as bench/schema.py, plus internal-agenda material.
FORBIDDEN = re.compile(r"confirm|holdout|sealed|(?<![a-z])(?:secrets?|credentials?)(?![a-z])", re.I)
KEY_MATERIAL = re.compile(
    r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----|"
    r"\b(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{24,}|AIza[A-Za-z0-9_-]{35}|"
    r"AKIA[A-Z0-9]{16}|gh[pousr]_[A-Za-z0-9]{32,}|github_pat_[A-Za-z0-9_]{30,})\b")
PRIVATE_TEXT = re.compile(r"internal_agenda", re.I)
ARGS_NAMES = {"args", "opts", "options", "ns", "cli_args", "parsed", "a", "cfg_args"}

# ---------------------------------------------------------------------------- snapshot


def _allowed(rel: Path) -> bool:
    return all(not FORBIDDEN.search(p) and p not in {"__pycache__", ".git", ".venv", "venv"}
               for p in rel.parts)


def snapshot() -> dict:
    files, skipped = {}, []
    for repo, spec in REPOS.items():
        root = spec["root"]
        seen = set()
        for pattern in spec["include"]:
            for path in sorted(root.glob(pattern)):
                rel = path.relative_to(root)
                if rel in seen or not path.is_file() or not _allowed(rel):
                    continue
                seen.add(rel)
                doc = f"{repo}/{rel.as_posix()}"
                try:
                    text = path.read_text(encoding="utf-8-sig")
                except UnicodeDecodeError:
                    skipped.append((doc, "not utf-8")); continue
                if KEY_MATERIAL.search(text) or PRIVATE_TEXT.search(text):
                    skipped.append((doc, "private or key material")); continue
                text = text.replace("\r\n", "\n").replace("\r", "\n")
                try:
                    ast.parse(text)
                except SyntaxError:
                    skipped.append((doc, "syntax error")); continue
                files[doc] = {"repo": repo, "path": rel.as_posix(), "text": text,
                              "sha256": sha256(text.encode()).hexdigest()}
    return {"files": files, "skipped": skipped}


# ---------------------------------------------------------------------------- analysis


@dataclass
class Sym:
    id: str          # "module:qualname"
    mod: str
    qual: str
    kind: str        # function | class | method | variable
    doc: str
    start: int
    end: int
    params: list = field(default_factory=list)
    bases: list = field(default_factory=list)   # resolved in-corpus class ids
    node: object = None


@dataclass
class Use:
    sym: str
    doc: str
    line: int
    kind: str        # call | ref | import
    caller: str      # enclosing top-level function/method id, or "module:<module>"


def _mod_name(path: str, strip: list[str]) -> tuple[str, bool]:
    dotted = path[:-3].replace("/", ".")
    for prefix in strip:
        if dotted.startswith(prefix):
            dotted = dotted[len(prefix):]
    parts = dotted.split(".")
    is_pkg = parts[-1] == "__init__"
    if is_pkg:
        parts = parts[:-1]
    return ".".join(parts), is_pkg


def _is_test(doc: str) -> bool:
    name = doc.rsplit("/", 1)[-1]
    return name.startswith("test_") or name.endswith("_test.py") or "/tests/" in doc


class Repo:
    """Static model of one snapshotted codebase."""

    def __init__(self, name: str, files: dict):
        self.name = name
        self.strip = REPOS[name]["strip"]
        self.files = {d: f for d, f in files.items() if f["repo"] == name}
        self.mods, self.mod_doc, self.trees, self.lines, self.is_pkg = {}, {}, {}, {}, {}
        for doc, f in sorted(self.files.items()):
            mod, pkg = _mod_name(f["path"], self.strip)
            if mod in self.mods:          # name collision (e.g. two __init__ roots): keep first
                continue
            tree = ast.parse(f["text"])
            for node in ast.walk(tree):
                for child in ast.iter_child_nodes(node):
                    child.parent = node
            self.mods[mod], self.mod_doc[doc] = doc, mod
            self.trees[mod], self.lines[mod], self.is_pkg[mod] = tree, f["text"].split("\n"), pkg
        self.tree_mod = {id(t): m for m, t in self.trees.items()}
        self.pkg_dirs = {d.rsplit("/", 1)[0] for d in self.files if d.endswith("/__init__.py")}
        self.syms: dict[str, Sym] = {}
        self.bind: dict[str, dict] = defaultdict(dict)
        self.uses: list[Use] = []
        self.import_edges: dict[str, set] = defaultdict(set)
        self.import_lines: dict[tuple, list] = defaultdict(list)
        self._defs()
        self._imports()
        for sym in self.syms.values():
            if sym.kind == "class":
                sym.bases = [r[1] for b in sym.node.bases
                             if (r := self._resolve(b, sym.mod, {}, None)) and r[0] == "symbol"
                             and self.syms[r[1]].kind == "class"]
        self._uses()
        self.calls = defaultdict(set)      # caller -> callee (calls only)
        self.site_index = defaultdict(set) # (caller, callee) -> {(doc, line)} of the invocations
        self.refs = defaultdict(set)       # caller -> referenced symbol (any non-import use)
        for u in self.uses:
            if u.kind == "import":
                continue
            self.refs[u.caller].add(u.sym)
            if u.kind == "call":
                target = u.sym
                init = f"{u.sym}.__init__"
                if self.syms[u.sym].kind == "class" and init in self.syms:
                    target = init
                self.calls[u.caller].add(target)
                self.site_index[(u.caller, target)].add((u.doc, u.line))
        self.rcalls = defaultdict(set)
        for a, bs in self.calls.items():
            for b in bs:
                self.rcalls[b].add(a)

    # -- definitions --------------------------------------------------------
    def _add(self, mod, qual, kind, node, params=()):
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        sid = f"{mod}:{qual}"
        if sid not in self.syms:   # first definition wins for redefinitions
            self.syms[sid] = Sym(sid, mod, qual, kind, self.mods[mod], start,
                                 node.end_lineno, list(params), node=node)

    @staticmethod
    def _params(fn):
        a = fn.args
        return [p.arg for p in a.posonlyargs + a.args] + ([a.vararg.arg] if a.vararg else []) \
            + [p.arg for p in a.kwonlyargs]

    def _top(self, body):
        for node in body:
            if isinstance(node, (ast.If, ast.Try)):
                yield from self._top(node.body)
                yield from self._top(getattr(node, "orelse", []))
                for h in getattr(node, "handlers", []):
                    yield from self._top(h.body)
                yield from self._top(getattr(node, "finalbody", []))
            else:
                yield node

    def _defs(self):
        for mod, tree in self.trees.items():
            for node in self._top(tree.body):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self._add(mod, node.name, "function", node, self._params(node))
                elif isinstance(node, ast.ClassDef):
                    self._add(mod, node.name, "class", node)
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            self._add(mod, f"{node.name}.{item.name}", "method", item,
                                      self._params(item))
                elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for t in targets:
                        if isinstance(t, ast.Name):
                            self._add(mod, t.id, "variable", node)
            for sid, sym in list(self.syms.items()):
                if sym.mod == mod and "." not in sym.qual:
                    self.bind[mod][sym.qual] = ("sym", mod, sym.qual)

    # -- imports ------------------------------------------------------------
    def resolve_module(self, name: str, mod: str, level: int = 0):
        if level:
            pkg = mod.split(".") if self.is_pkg[mod] else mod.split(".")[:-1]
            base = pkg[:len(pkg) - (level - 1)] if level > 1 else pkg
            full = ".".join(base + (name.split(".") if name else []))
            return full if full in self.trees else None
        if name.split(".")[0] in sys.stdlib_module_names:
            return None
        here = mod.split(".") if self.is_pkg[mod] else mod.split(".")[:-1]
        doc_dir = self.mods[mod].rsplit("/", 1)[0]
        # a script directory (no __init__.py) is on sys.path when its scripts run; a package is not
        cands = [".".join(here + [name])] if here and doc_dir not in self.pkg_dirs else []
        cands.append(name)
        cands += [name[len(p):] for p in self.strip if name.startswith(p)]
        return next((c for c in cands if c in self.trees), None)

    def _imports(self):
        for mod, tree in self.trees.items():
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        target = self.resolve_module(alias.name, mod)
                        if not target:
                            continue
                        self.import_edges[mod].add(target)
                        self.import_lines[(mod, target)].append((node.lineno, node.end_lineno))
                        if alias.asname:
                            self.bind[mod][alias.asname] = ("mod", target)
                        else:
                            head = alias.name.split(".")[0]
                            top = self.resolve_module(head, mod)
                            if top:
                                self.bind[mod].setdefault(head, ("mod", top))
                elif isinstance(node, ast.ImportFrom):
                    src = self.resolve_module(node.module or "", mod, node.level)
                    if not src:
                        continue
                    for alias in node.names:
                        if alias.name == "*":
                            continue
                        sub = f"{src}.{alias.name}" if src else alias.name
                        target = sub if sub in self.trees else src
                        self.import_edges[mod].add(target)
                        self.import_lines[(mod, target)].append((node.lineno, node.end_lineno))
                        local = alias.asname or alias.name
                        if sub in self.trees:
                            self.bind[mod][local] = ("mod", sub)
                        elif local not in self.bind[mod] or self.bind[mod][local][0] != "sym" \
                                or self.bind[mod][local][1] != mod:
                            self.bind[mod][local] = ("sym", src, alias.name)

    def lookup(self, mod: str, name: str, depth: int = 0):
        """Resolve a module-level name, following re-exports."""
        if depth > 6:
            return None
        sid = f"{mod}:{name}"
        if sid in self.syms:
            return ("symbol", sid)
        b = self.bind.get(mod, {}).get(name)
        if b and b[0] == "mod":
            return ("module", b[1])
        if b and b[0] == "sym" and (b[1], b[2]) != (mod, name):
            return self.lookup(b[1], b[2], depth + 1)
        sub = f"{mod}.{name}"
        if sub in self.trees:
            return ("module", sub)
        return None

    def method(self, cls: str, attr: str, seen=None):
        seen = seen or set()
        if cls in seen:
            return None
        seen.add(cls)
        sym = self.syms[cls]
        sid = f"{sym.mod}:{sym.qual}.{attr}"
        if sid in self.syms:
            return sid
        for base in sym.bases:
            if (hit := self.method(base, attr, seen)):
                return hit
        return None

    def _resolve(self, node, mod, local: dict, cls):
        """local maps shadowed names -> None, or -> ("instance", class_id)."""
        if isinstance(node, ast.Name):
            if node.id in local:
                return local[node.id]
            return self.lookup(mod, node.id)
        if isinstance(node, ast.Attribute):
            base = self._resolve(node.value, mod, local, cls)
            if not base:
                return None
            if base[0] == "module":
                return self.lookup(base[1], node.attr)
            if base[0] in {"instance"} or (base[0] == "symbol" and self.syms[base[1]].kind == "class"):
                hit = self.method(base[1], node.attr)
                return ("symbol", hit) if hit else None
        return None

    # -- uses ---------------------------------------------------------------
    @staticmethod
    def _owner(node):
        n = getattr(node, "parent", None)
        while n is not None and not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            n = getattr(n, "parent", None)
        return n

    def _scope(self, fn, mod, cls, owner=None):
        """Local names of a function: shadowed (None), typed instances, nested functions it owns
        (when `owner` is its symbol id) and single-assignment aliases of in-corpus callables."""
        local = {}
        params = self._params(fn)
        for p in params:
            local[p] = None
        if cls and params and not any(isinstance(d, ast.Name) and d.id == "staticmethod"
                                      for d in fn.decorator_list):
            local[params[0]] = ("instance", cls)
        for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs:
            if a.annotation is not None:
                r = self._resolve(a.annotation, mod, {}, None)
                if r and r[0] == "symbol" and self.syms[r[1]].kind == "class":
                    local[a.arg] = ("instance", r[1])
        declared, assigns = set(), defaultdict(list)
        for node in ast.walk(fn):
            if isinstance(node, (ast.Global, ast.Nonlocal)):
                declared |= set(node.names)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                local.setdefault(node.id, None)
                p = getattr(node, "parent", None)
                if isinstance(p, ast.Assign) and len(p.targets) == 1 and p.targets[0] is node:
                    assigns[node.id].append(p.value)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node is not fn:
                local.setdefault(node.name, None)
            elif isinstance(node, ast.arg) and node.arg not in params:
                local.setdefault(node.arg, None)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                local.setdefault(node.name, None)
        if owner in self.syms:
            osym = self.syms[owner]
            for node in ast.walk(fn):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node is not fn \
                        and self._owner(node) is fn and node.name not in assigns:
                    self._add(mod, f"{osym.qual}.<locals>.{node.name}", "function", node, self._params(node))
                    local[node.name] = ("symbol", f"{owner}.<locals>.{node.name}")
        for name, values in assigns.items():   # assigned exactly once
            if len(values) != 1 or local.get(name) is not None:
                continue
            v = values[0]
            if isinstance(v, ast.Call):        # x = ClassName(...)
                r = self._resolve(v.func, mod, {}, None)
                if r and r[0] == "symbol" and self.syms[r[1]].kind == "class":
                    local[name] = ("instance", r[1])
            elif isinstance(v, (ast.Name, ast.Attribute)):   # f = module.func / Class.method
                r = self._resolve(v, mod, {}, None)
                if r and r[0] == "symbol" and self.syms[r[1]].kind in {"function", "method"}:
                    local[name] = ("symbol", r[1])
        for name in declared:
            local.pop(name, None)
        return local

    def _uses(self):
        for mod, tree in self.trees.items():
            doc = self.mods[mod]
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    src = self.resolve_module(node.module or "", mod, node.level)
                    for alias in node.names if src else []:
                        r = self.lookup(src, alias.name) if alias.name != "*" else None
                        if r and r[0] == "symbol":
                            self.uses.append(Use(r[1], doc, alias.lineno, "import", f"{mod}:<module>"))
            self._walk(tree, mod, doc, {}, None, f"{mod}:<module>")

    def _walk(self, node, mod, doc, local, cls, caller, children=None):
        """Scope-aware recursive walk; `caller` is the function/method (nested ones have their own
        `outer.<locals>.inner` identity) whose body is being walked, or `module:<module>`."""
        top = caller.endswith("<module>")
        for child in (ast.iter_child_nodes(node) if children is None else children):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                a = child.args
                outer = (child.decorator_list + a.defaults + [d for d in a.kw_defaults if d is not None]
                         + [x.annotation for x in a.posonlyargs + a.args + a.kwonlyargs if x.annotation]
                         + ([child.returns] if child.returns else []))
                for e in outer:
                    self._visit(e, mod, doc, local, cls, caller)
                    self._walk(e, mod, doc, local, cls, caller)
                method_cls, sid = None, caller
                if top and isinstance(node, ast.ClassDef):
                    method_cls, sid = f"{mod}:{node.name}", f"{mod}:{node.name}.{child.name}"
                elif top:
                    sid = f"{mod}:{child.name}"
                elif not isinstance(node, ast.ClassDef):
                    sid = f"{caller}.<locals>.{child.name}"   # registered by the owner's _scope
                if sid not in self.syms:
                    sid = caller
                scope = {**local, **self._scope(child, mod, method_cls, sid if sid != caller else None)}
                self._walk(child, mod, doc, scope, method_cls, sid, children=child.body)
            elif isinstance(child, ast.ClassDef):
                self._walk(child, mod, doc, local, cls, caller)
            elif isinstance(child, ast.Lambda):
                self._walk(child, mod, doc, {**local, **{x: None for x in self._params(child)}}, cls, caller)
            elif isinstance(child, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                scope = dict(local)
                for gen in child.generators:
                    for n in ast.walk(gen.target):
                        if isinstance(n, ast.Name):
                            scope[n.id] = None
                self._walk(child, mod, doc, scope, cls, caller)
            else:
                self._visit(child, mod, doc, local, cls, caller)
                self._walk(child, mod, doc, local, cls, caller)

    def _visit(self, node, mod, doc, local, cls, caller):
        if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load):
            r = self._resolve(node, mod, local, cls)
            if r and r[0] == "symbol":
                p = getattr(node, "parent", None)
                kind = "call" if isinstance(p, ast.Call) and p.func is node else "ref"
                self.uses.append(Use(r[1], doc, node.lineno, kind, caller))

    # -- graph helpers ------------------------------------------------------
    def reach_up(self, target: str, graph=None) -> dict:
        """All transitive callers of target -> distance."""
        graph = graph or self.rcalls
        dist, q = {target: 0}, deque([target])
        while q:
            x = q.popleft()
            for y in graph.get(x, ()):
                if y not in dist:
                    dist[y] = dist[x] + 1
                    q.append(y)
        dist.pop(target)
        return dist

    def shortest_paths(self, src: str, dst: str, cap: int = 50):
        dist, q, preds = {src: 0}, deque([src]), defaultdict(list)
        while q:
            x = q.popleft()
            for y in self.calls.get(x, ()):
                if y not in dist:
                    dist[y] = dist[x] + 1
                    q.append(y)
                if dist.get(y) == dist[x] + 1:
                    preds[y].append(x)
        if dst not in dist:
            return []
        out = []

        def back(node, suffix):
            if len(out) >= cap:
                return
            if node == src:
                out.append([src] + suffix); return
            for p in sorted(set(preds[node])):
                back(p, [node] + suffix)
        back(dst, [])
        return out

    def call_site_lines(self, caller: str, callee: str) -> list:
        return sorted(self.site_index.get((caller, callee), ()))

    def import_closure(self, mod: str, reverse: bool) -> dict:
        graph = defaultdict(set)
        for a, bs in self.import_edges.items():
            for b in bs:
                if a != b:
                    (graph[b] if reverse else graph[a]).add(a if reverse else b)
        dist, q = {mod: 0}, deque([mod])
        while q:
            x = q.popleft()
            for y in graph.get(x, ()):
                if y not in dist:
                    dist[y] = dist[x] + 1
                    q.append(y)
        dist.pop(mod)
        return dist

    # -- flags and env vars ---------------------------------------------------
    def _func_of(self, node):
        """Module and innermost registered function/method symbol whose body contains node."""
        chain, n = [], node
        while (n := getattr(n, "parent", None)) is not None:
            chain.append(n)
        chain.reverse()
        mod = self.tree_mod.get(id(chain[0])) if chain else None
        sid = None
        for i, c in enumerate(chain):
            if not isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            parent = chain[i - 1] if i else None
            if sid is None:
                cand = f"{mod}:{parent.name}.{c.name}" if isinstance(parent, ast.ClassDef) else f"{mod}:{c.name}"
            else:
                cand = f"{sid}.<locals>.{c.name}"
            if cand not in self.syms:
                break
            sid = cand
        return mod, sid

    def _name_loads(self, fn_node, name):
        return [n for n in ast.walk(fn_node)
                if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)]

    def _local_scope(self, mod, fsid):
        if not fsid:
            return {}
        sym = self.syms[fsid]
        cls = f"{mod}:{sym.qual.split('.')[0]}" if sym.kind == "method" else None
        return self._scope(sym.node, mod, cls, fsid)

    def _climb(self, node, mod, fsid):
        """Climb from a value to the expression that carries it on: boolean/arithmetic operators,
        conditional branches, containers, f-strings, and calls/method calls that do not resolve
        into the corpus (conversions such as set(x), Path(x), x.strip())."""
        while True:
            p = getattr(node, "parent", None)
            if isinstance(p, (ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Tuple, ast.List, ast.Set,
                              ast.Starred, ast.JoinedStr, ast.FormattedValue)) \
                    or (isinstance(p, ast.IfExp) and p.test is not node):
                node = p
                continue
            if isinstance(p, ast.Call) and node in p.args:
                r = self._resolve(p.func, mod, self._local_scope(mod, fsid), None) if mod else None
                if not (r and r[0] == "symbol"):
                    node = p
                    continue
            if isinstance(p, ast.Attribute) and p.value is node \
                    and isinstance(getattr(p, "parent", None), ast.Call) and p.parent.func is p:
                node = p.parent
                continue
            return node

    @staticmethod
    def _bind_targets(node, p):
        """(names, fields) that receive the value at node, or None if node is not bound here."""
        if isinstance(p, ast.Assign) and p.value is node:
            targets = p.targets
        elif isinstance(p, (ast.AnnAssign, ast.NamedExpr)) and p.value is node:
            targets = [p.target]
        elif isinstance(p, (ast.For, ast.AsyncFor, ast.comprehension)) and p.iter is node:
            targets = [p.target]
        elif isinstance(p, ast.withitem) and p.context_expr is node and p.optional_vars is not None:
            targets = [p.optional_vars]
        else:
            return None
        names, fields = [], []
        for t in targets:
            for n in ast.walk(t):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                    names.append(n.id)
                elif isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name):
                    fields.append((n.value.id, n.attr))
        return names, fields

    def trace(self, node, depth=0, seen=None) -> set:
        """Sites (doc, line) the value at node flows to: bound locals (assignment, loop, comprehension,
        with, walrus, destructuring), receiver fields read in the same class, module variables and
        callee parameters. Flow-insensitive, at most 3 hops deep."""
        seen = seen if seen is not None else set()
        out = set()
        if depth > 3 or len(seen) > 400:
            return out
        mod, fsid = self._func_of(node)
        node = self._climb(node, mod, fsid)
        p = getattr(node, "parent", None)

        def follow(doc, n, label):
            key = (doc, n.lineno, label)
            if key not in seen:
                seen.add(key)
                out.add((doc, n.lineno))
                out.update(self.trace(n, depth + 1, seen))

        bound = self._bind_targets(node, p)
        if bound is not None:
            names, fields = bound
            for name in names:
                if fsid:
                    for n in self._name_loads(self.syms[fsid].node, name):
                        follow(self.mods[mod], n, name)
                elif f"{mod}:{name}" in self.syms:
                    out.update((u.doc, u.line) for u in self.uses
                               if u.sym == f"{mod}:{name}" and u.kind != "import")
            sym = self.syms.get(fsid) if fsid else None
            for base, attr in fields:
                if not (sym and sym.kind == "method" and sym.params and sym.params[0] == base):
                    continue
                cls = f"{mod}:{sym.qual.split('.')[0]}"
                for m in self.syms.values():
                    if m.kind == "method" and m.id.startswith(cls + ".") and m.params:
                        for n in ast.walk(m.node):
                            if isinstance(n, ast.Attribute) and n.attr == attr and isinstance(n.ctx, ast.Load) \
                                    and isinstance(n.value, ast.Name) and n.value.id == m.params[0]:
                                follow(m.doc, n, f"{base}.{attr}")
            return out
        if isinstance(p, ast.keyword):
            p, kw = p.parent, p.arg
        else:
            kw = None
        if isinstance(p, ast.Call) and p.func is not node and mod:
            local = self._local_scope(mod, fsid)
            r = self._resolve(p.func, mod, local, None)
            if not r or r[0] != "symbol":
                return out
            callee = self.syms[r[1]]
            if callee.kind == "class" and f"{callee.id}.__init__" in self.syms:
                callee = self.syms[f"{callee.id}.__init__"]
            if callee.kind not in {"function", "method"}:
                return out
            params = callee.params
            if callee.kind == "method" and isinstance(p.func, ast.Attribute):
                params = params[1:]
            elif callee.kind == "method" and callee.qual.endswith("__init__"):
                params = params[1:]
            pname = kw if kw else (params[p.args.index(node)] if node in p.args
                                    and p.args.index(node) < len(params) else None)
            if not pname:
                return out
            for n in self._name_loads(callee.node, pname):
                follow(callee.doc, n, pname)
        return out

    def flags(self):
        """argparse options: dest, option strings, default, help, definition line and read sites."""
        out = []
        for mod, tree in self.trees.items():
            doc = self.mods[mod]
            parsed = set(ARGS_NAMES)
            for n in ast.walk(tree):
                if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and \
                        isinstance(n.value.func, ast.Attribute) and \
                        n.value.func.attr in {"parse_args", "parse_known_args"}:
                    for t in ast.walk(n.targets[0]):
                        if isinstance(t, ast.Name):
                            parsed.add(t.id)
            defs = []
            for n in ast.walk(tree):
                if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                        and n.func.attr == "add_argument" and n.args):
                    continue
                strs = [a.value for a in n.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                if not strs:
                    continue
                kws = {k.arg: k.value for k in n.keywords if k.arg}
                if "dest" in kws and isinstance(kws["dest"], ast.Constant):
                    dest = kws["dest"].value
                else:
                    longs = [s for s in strs if s.startswith("--")] or strs
                    dest = longs[0].lstrip("-").replace("-", "_")
                info = dict(dest=dest, options=strs,
                            default=ast.unparse(kws["default"]) if "default" in kws else None,
                            help=kws["help"].value if isinstance(kws.get("help"), ast.Constant) else None,
                            action=kws["action"].value if isinstance(kws.get("action"), ast.Constant) else None)
                defs.append((info, n.lineno, n.end_lineno))
            if not defs:
                continue
            for info, l0, l1 in defs:
                dest = info["dest"]
                direct, sites = [], set()
                for n in ast.walk(tree):
                    hit = (isinstance(n, ast.Attribute) and n.attr == dest and isinstance(n.ctx, ast.Load)
                           and isinstance(n.value, ast.Name) and n.value.id in parsed) or \
                          (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "getattr"
                           and len(n.args) >= 2 and isinstance(n.args[1], ast.Constant) and n.args[1].value == dest)
                    if hit:
                        direct.append((doc, n.lineno))
                        sites |= self.trace(n)
                # the whole namespace passed into a function: param.dest reads in the callee
                for n in ast.walk(tree):
                    if isinstance(n, ast.Name) and n.id in parsed and isinstance(n.ctx, ast.Load):
                        p = getattr(n, "parent", None)
                        if isinstance(p, ast.keyword):
                            kw, p = p.arg, p.parent
                        else:
                            kw = None
                        if not (isinstance(p, ast.Call) and p.func is not n):
                            continue
                        m, fs = self._func_of(n)
                        r = self._resolve(p.func, mod, {}, None)
                        if not r or r[0] != "symbol" or self.syms[r[1]].kind not in {"function", "method"}:
                            continue
                        callee = self.syms[r[1]]
                        params = callee.params[1:] if callee.kind == "method" else callee.params
                        pname = kw or (params[p.args.index(n)] if n in p.args and p.args.index(n) < len(params) else None)
                        if not pname:
                            continue
                        for a in ast.walk(callee.node):
                            if isinstance(a, ast.Attribute) and a.attr == dest and isinstance(a.value, ast.Name) \
                                    and a.value.id == pname and isinstance(a.ctx, ast.Load):
                                if (callee.doc, a.lineno) not in direct:
                                    direct.append((callee.doc, a.lineno))
                                    sites |= self.trace(a)
                if direct:
                    out.append(dict(kind="flag", doc=doc, mod=mod, def_lines=(l0, l1), **info,
                                    direct=sorted(set(direct)),
                                    propagated=sorted(sites - set(direct))))
        return out

    def env_vars(self):
        out = defaultdict(lambda: {"direct": set(), "propagated": set()})
        for mod, tree in self.trees.items():
            doc = self.mods[mod]
            for n in ast.walk(tree):
                name = None
                if isinstance(n, ast.Call) and n.args and isinstance(n.args[0], ast.Constant) \
                        and isinstance(n.args[0].value, str):
                    f = ast.unparse(n.func)
                    if f in {"os.environ.get", "os.getenv", "environ.get", "getenv"}:
                        name = n.args[0].value
                elif isinstance(n, ast.Subscript) and ast.unparse(n.value) in {"os.environ", "environ"} \
                        and isinstance(n.slice, ast.Constant) and isinstance(n.ctx, ast.Load):
                    name = n.slice.value
                if name and isinstance(name, str):
                    out[name]["direct"].add((doc, n.lineno))
                    out[name]["propagated"] |= self.trace(n)
        return {k: dict(kind="env", name=k, direct=sorted(v["direct"]),
                        propagated=sorted(v["propagated"] - v["direct"])) for k, v in out.items()}


# ---------------------------------------------------------------------------- task generation


def _h(*parts) -> str:
    return sha256("|".join(map(str, parts)).encode()).hexdigest()


def _pick(cands, n, key):
    """Deterministic sample; half from indirect candidates when available."""
    cands = sorted(cands, key=lambda c: _h(key, c["id"]))
    ind = [c for c in cands if "indirect" in c["tags"]]
    rest = [c for c in cands if "indirect" not in c["tags"]]
    take = ind[: n // 2]
    take += rest[: n - len(take)]
    take += [c for c in ind if c not in take][: n - len(take)]
    return take


def _span(doc, start, end=None, role="use"):
    return {"doc": doc, "start": start, "end": end or start, "role": role}


def _tokens_present(text: str, tokens) -> bool:
    return any(re.search(rf"(?<![A-Za-z0-9_]){re.escape(t)}(?![A-Za-z0-9_])", text) for t in tokens)


def _finalize(task, repo: Repo, files, query_tokens):
    """Add the lexical-overlap diagnostic: required evidence files lacking every query token."""
    req_docs = {s["doc"] for g in task["evidence"] if g["mode"] == "all" for s in g["spans"]}
    req_docs |= {g["spans"][0]["doc"] for g in task["evidence"] if g["mode"] == "any" and g["spans"]}
    miss = sorted(d for d in req_docs if not _tokens_present(files[d]["text"], query_tokens))
    task["query_tokens"] = sorted(query_tokens)
    task["lexical_miss_docs"] = miss
    task["evidence_docs"] = sorted(req_docs)
    if miss:
        task["tags"].append("indirect")
    if len(req_docs) >= 2:
        task["tags"].append("multi_file")
    task["split"] = "train" if int(_h("split", task["id"])[:8], 16) % 2 == 0 else "dev"
    return task


def _short(repo: Repo, sid: str) -> str:
    sym = repo.syms.get(sid)
    return f"{sym.mod}.{sym.qual}" if sym else sid.replace(":<module>", " (module level)")


def _tok(qual: str):
    return {qual.split(".")[-1]}


SPAN_RUBRIC = ("Exact: score_spans() against the evidence labels (a cited file:line counts when it "
               "overlaps a gold span). Partial credit = group recall; precision penalizes invented sites.")
EXPLAIN_RUBRIC = (
    "Reference-free, 0-4, grader reopens every cited file:line in the snapshot. "
    "+1 MECHANISM: states what the value/function actually does at the cited lines (behaviour, not names). "
    "+1 GROUNDING: every behavioural claim carries a file:line citation and the reopened lines support it. "
    "+1 REACH: covers the indirect effects (where the value or failure propagates into other functions/files), "
    "not only the line that names it. "
    "+1 NO FABRICATION: no claimed effect site, caller or file that does not exist or does not support the claim. "
    "Site recall/precision is scored separately and exactly by score_spans().")
NOTE = ("Truth is static and syntactic over the pinned snapshot: names resolved through imports, "
        "re-exports, self/cls, annotated parameters and single-assignment instances; dynamic dispatch, "
        "getattr strings, monkeypatching and duck-typed attribute calls are out of scope.")


def generate(repo: Repo, files) -> list:
    tasks = []
    R = repo.name
    uses_by = defaultdict(list)
    for u in repo.uses:
        uses_by[u.sym].append(u)
    named = defaultdict(list)
    for s in repo.syms.values():
        if s.kind != "variable" and not s.qual.split(".")[-1].startswith("__") and "<locals>" not in s.qual:
            named[s.qual].append(s)

    # 1. define: where is X defined (all definitions of that qualified name)
    cands = []
    for qual, syms in named.items():
        if not any(uses_by[s.id] for s in syms) or len(syms) > 8:
            continue
        spans = [_span(s.doc, s.start, s.end, "definition") for s in syms]
        kind = syms[0].kind
        t = dict(id=f"code/{R}/define/{qual}", repo=R, family="define", tags=[],
                 question=(f"In the {R} codebase, where is the {kind} `{qual}` defined? Give every "
                           f"definition (file and line span)." if len(syms) == 1 else
                           f"In the {R} codebase, `{qual}` is defined in more than one place. List every "
                           f"definition (file and line span)."),
                 evidence=[{"label": "definitions", "mode": "all", "spans": spans}],
                 answer={"definitions": [f"{s.doc}:{s.start}-{s.end}" for s in syms]},
                 exact=True, rubric=SPAN_RUBRIC)
        if len(syms) > 1:
            t["tags"].append("multi_definition")
        cands.append(_finalize(t, repo, files, _tok(qual)))
    tasks += _pick([c for c in cands if "multi_definition" in c["tags"]], 6, "defm")
    tasks += _pick([c for c in cands if "multi_definition" not in c["tags"]], 14, "def")

    # 2. uses: every place that uses X
    cands = []
    for sid, us in uses_by.items():
        sites = sorted({(u.doc, u.line) for u in us})
        docs = {d for d, _ in sites}
        sym = repo.syms[sid]
        if not (3 <= len(sites) <= 40) or len(docs) < 2 or sym.qual.split(".")[-1].startswith("__") \
                or "<locals>" in sym.qual:
            continue
        t = dict(id=f"code/{R}/uses/{sid}", repo=R, family="uses", tags=[],
                 question=(f"In the {R} codebase, list every place that uses the {sym.kind} "
                           f"`{sym.qual}` defined in {sym.doc} (calls, references and imports), as file:line."),
                 evidence=[{"label": f"use in {d}", "mode": "all",
                            "spans": [_span(d, l) for dd, l in sites if dd == d]} for d in sorted(docs)],
                 answer={"sites": [f"{d}:{l}" for d, l in sites], "definition": f"{sym.doc}:{sym.start}-{sym.end}"},
                 exact=True, rubric=SPAN_RUBRIC)
        cands.append(_finalize(t, repo, files, _tok(sym.qual)))
    tasks += _pick(cands, 20, "uses")

    # 3. callers: transitive callers (call graph)
    cands = []
    for sid, sym in repo.syms.items():
        if sym.kind not in {"function", "method"} or "<locals>" in sym.qual:
            continue
        up = repo.reach_up(sid)
        if not (3 <= len(up) <= 40) or max(up.values()) < 2:
            continue
        groups = []
        for c in sorted(up):
            via = sorted(repo.calls[c] & (set(up) | {sid}))
            lines = sorted({x for v in via for x in repo.call_site_lines(c, v)})
            if not lines:
                break
            groups.append({"label": f"caller {_short(repo, c)}", "mode": "any",
                           "spans": [_span(d, l, role="call_site") for d, l in lines]})
        if len(groups) != len(up):   # an uncitable required edge: no task
            continue
        t = dict(id=f"code/{R}/callers/{sid}", repo=R, family="callers", tags=[],
                 question=(f"In the {R} codebase, which functions call `{sym.qual}` ({sym.doc}) directly "
                           f"or indirectly through other functions? Name each caller and cite the call site "
                           f"that puts it on the chain."),
                 evidence=groups,
                 answer={"callers": {_short(repo, c): d for c, d in sorted(up.items())}},
                 exact=True, rubric=SPAN_RUBRIC + " Caller names scored by score_items().")
        cands.append(_finalize(t, repo, files, _tok(sym.qual)))
    tasks += _pick(cands, 15, "callers")

    # 4. call_path: a static call chain from an entry point to a target
    cands = []
    entries = [s for s in repo.syms if repo.syms[s].kind in {"function", "method"} and not repo.rcalls.get(s)
               and repo.calls.get(s) and "<locals>" not in s]
    entries += [f"{m}:<module>" for m in repo.trees if repo.calls.get(f"{m}:<module>")]
    for src in entries:
        dist, q = {src: 0}, deque([src])
        while q:
            x = q.popleft()
            for y in repo.calls.get(x, ()):
                if y not in dist:
                    dist[y] = dist[x] + 1
                    q.append(y)
        far = sorted((d, s) for s, d in dist.items() if 3 <= d <= 6 and "<locals>" not in s)
        if not far:
            continue
        d, dst = far[int(_h("path", src)[:6], 16) % len(far)]
        paths = repo.shortest_paths(src, dst)
        edge_groups = []
        for hop in range(d):   # any shortest path earns full citation credit
            edges = sorted({(p[hop], p[hop + 1]) for p in paths})
            sites = sorted({x for a, b in edges for x in repo.call_site_lines(a, b)})
            edge_groups.append({"label": f"hop {hop + 1}: " + "; ".join(
                                    f"{_short(repo, a)} -> {_short(repo, b)}" for a, b in edges[:4]),
                                "mode": "any", "spans": [_span(dd, l, role="call_site") for dd, l in sites]})
        if not all(g["spans"] for g in edge_groups):
            continue
        src_name = _short(repo, src)
        t = dict(id=f"code/{R}/call_path/{src}->{dst}", repo=R, family="call_path", tags=[],
                 question=(f"In the {R} codebase, show a static call chain from `{src_name}` to "
                           f"`{_short(repo, dst)}`: each function on the chain and the file:line of each call."),
                 evidence=edge_groups,
                 answer={"shortest_length": d, "src_id": src, "dst_id": dst,
                         "shortest_paths": [[_short(repo, x) for x in p] for p in paths]},
                 exact=True, rubric="Scored by score_path(): valid if the chain starts at the source, every hop "
                                    "is a real static call and it ends at the destination (any length; bonus: "
                                    "shortest); citations are scored against the submitted chain's own call sites.")
        t["tags"].append("chain")
        cands.append(_finalize(t, repo, files, _tok(src_name) | _tok(_short(repo, dst))))
    tasks += _pick(cands, 12, "path")

    # 5. imports: transitive importers / dependencies
    cands = []
    for mod in repo.trees:
        for reverse in (True, False):
            clo = repo.import_closure(mod, reverse)
            if not (3 <= len(clo) <= 40) or max(clo.values()) < 2:
                continue
            groups = []
            for other in sorted(clo):
                a = other if reverse else None
                # the direct import statement that puts `other` on the chain
                if reverse:
                    nxt = [b for b in repo.import_edges[other] if b == mod or b in clo]
                    lines = sorted({(repo.mods[other], *l) for b in nxt for l in repo.import_lines[(other, b)]})
                else:
                    prev = [a for a in [mod, *clo] if other in repo.import_edges[a]]
                    lines = sorted({(repo.mods[a], *l) for a in prev for l in repo.import_lines[(a, other)]})
                groups.append({"label": f"{'importer' if reverse else 'dependency'} {other}", "mode": "any",
                               "spans": [_span(dd, a, b, role="import") for dd, a, b in lines]})
            q = (f"In the {R} codebase, which in-repo modules import `{mod}` ({repo.mods[mod]}) directly or "
                 f"through a chain of imports? Count only modules named in import statements." if reverse else
                 f"In the {R} codebase, which in-repo modules does `{mod}` ({repo.mods[mod]}) depend on, directly or "
                 f"transitively, through import statements?")
            t = dict(id=f"code/{R}/imports_{'in' if reverse else 'out'}/{mod}", repo=R,
                     family="importers" if reverse else "dependencies", tags=[], question=q, evidence=groups,
                     answer={"modules": {m: d for m, d in sorted(clo.items())},
                             "files": {m: repo.mods[m] for m in sorted(clo)}},
                     exact=True, rubric=SPAN_RUBRIC + " Module names scored by score_items().")
            cands.append(_finalize(t, repo, files, {mod.split(".")[-1]}))
    tasks += _pick([c for c in cands if c["family"] == "importers"], 7, "imp_in")
    tasks += _pick([c for c in cands if c["family"] == "dependencies"], 5, "imp_out")

    # 6. flag / env effects (explanatory + exact sites)
    cands = []
    merged = {}   # the same dest declared on several (sub)parsers in one file is one task
    for f in repo.flags():
        key = (f["mod"], f["dest"])
        if key in merged:
            merged[key]["def_spans"].append(f["def_lines"])
        else:
            merged[key] = {**f, "def_spans": [f["def_lines"]]}
    for f in merged.values():
        allsites = sorted(set(f["direct"]) | set(f["propagated"]))
        if len(allsites) < 2:
            continue
        opt = next((o for o in f["options"] if o.startswith("--")), f["options"][0])
        docs = sorted({d for d, _ in allsites})
        t = dict(id=f"code/{R}/flag/{f['mod']}/{f['dest']}", repo=R, family="flag_effect", tags=["explanatory"],
                 question=(f"In the {R} codebase, what does the `{opt}` option of {f['doc']} control? Explain its "
                           f"effect and cite every line where its value is read, including where it is passed into "
                           f"other functions and read there under another name."),
                 evidence=[{"label": "option definition", "mode": "any",
                            "spans": [_span(f["doc"], a, b, role="definition") for a, b in f["def_spans"]]}] +
                          [{"label": f"read in {d}", "mode": "all",
                            "spans": [_span(dd, l, role="read") for dd, l in allsites if dd == d]} for d in docs],
                 answer={"dest": f["dest"], "options": f["options"], "default": f["default"], "help": f["help"],
                         "action": f["action"], "direct_reads": [f"{d}:{l}" for d, l in f["direct"]],
                         "propagated_reads": [f"{d}:{l}" for d, l in f["propagated"]]},
                 exact=False, rubric=EXPLAIN_RUBRIC)
        if f["propagated"]:
            t["tags"].append("propagated")
        toks = {f["dest"]} | {o.lstrip("-") for o in f["options"]}
        cands.append(_finalize(t, repo, files, toks))
    for name, e in repo.env_vars().items():
        allsites = sorted(set(e["direct"]) | set(e["propagated"]))
        if len(allsites) < 2:
            continue
        docs = sorted({d for d, _ in allsites})
        t = dict(id=f"code/{R}/env/{name}", repo=R, family="env_effect", tags=["explanatory"],
                 question=(f"In the {R} codebase, what does the environment variable `{name}` change? Explain the "
                           f"effect and cite every line where it is read or its value is used."),
                 evidence=[{"label": f"read in {d}", "mode": "all",
                            "spans": [_span(dd, l, role="read") for dd, l in allsites if dd == d]} for d in docs],
                 answer={"direct_reads": [f"{d}:{l}" for d, l in e["direct"]],
                         "propagated_reads": [f"{d}:{l}" for d, l in e["propagated"]]},
                 exact=False, rubric=EXPLAIN_RUBRIC)
        if e["propagated"]:
            t["tags"].append("propagated")
        cands.append(_finalize(t, repo, files, {name}))
    tasks += _pick([c for c in cands if "propagated" in c["tags"]], 10, "flagp")
    tasks += _pick([c for c in cands if "propagated" not in c["tags"]], 5, "flag")

    # 7. impact: what breaks if the signature of Y changes
    cands = []
    for sid, sym in repo.syms.items():
        if sym.kind not in {"function", "method"} or sym.qual.split(".")[-1].startswith("__") \
                or "<locals>" in sym.qual:
            continue
        direct = sorted({(u.doc, u.line) for u in uses_by[sid] if u.kind == "call"})
        refs = sorted({(u.doc, u.line) for u in uses_by[sid] if u.kind == "ref"})
        up = repo.reach_up(sid)
        tests = sorted({repo.syms[c].doc if c in repo.syms else repo.mods[c.split(":")[0]]
                        for c in up | {x.caller: 0 for x in uses_by[sid]}
                        if _is_test(repo.syms[c].doc if c in repo.syms else repo.mods[c.split(":")[0]])})
        if not (2 <= len(direct) <= 30) or len(up) < 3:
            continue
        groups = [{"label": f"call site in {d}", "mode": "all",
                   "spans": [_span(dd, l, role="call_site") for dd, l in direct if dd == d]}
                  for d in sorted({d for d, _ in direct})]
        if refs:
            groups.append({"label": "non-call references (callbacks, aliases)", "mode": "all",
                           "spans": [_span(d, l, role="ref") for d, l in refs]})
        t = dict(id=f"code/{R}/impact/{sid}", repo=R, family="impact", tags=["explanatory"],
                 question=(f"In the {R} codebase, suppose `{sym.qual}` ({sym.doc}) gets a new required parameter. "
                           f"What breaks? List every call site that must change, the functions that are affected "
                           f"further up the call chain, and the test files that exercise it."),
                 evidence=groups,
                 answer={"call_sites": [f"{d}:{l}" for d, l in direct],
                         "references": [f"{d}:{l}" for d, l in refs],
                         "affected_callers": {_short(repo, c): k for c, k in sorted(up.items())},
                         "test_files": tests,
                         "params": sym.params},
                 exact=False, rubric=EXPLAIN_RUBRIC)
        cands.append(_finalize(t, repo, files, _tok(sym.qual)))
    tasks += _pick(cands, 12, "impact")

    # 8. test_reach: test files that exercise Y, including ones that never name it
    cands = []
    for sid, sym in repo.syms.items():
        if sym.kind not in {"function", "method"} or _is_test(sym.doc) or "<locals>" in sym.qual:
            continue
        up = repo.reach_up(sid)
        by_file = defaultdict(set)
        for c in up:
            d = repo.syms[c].doc if c in repo.syms else repo.mods[c.split(":")[0]]
            if _is_test(d):
                by_file[d].add(c)
        for u in uses_by[sid]:
            if _is_test(u.doc) and u.kind == "call":
                by_file[u.doc].add(u.caller)
        if not (2 <= len(by_file) <= 25):
            continue
        groups = []
        for d in sorted(by_file):
            lines = sorted({(dd, l) for c in by_file[d] for v in repo.calls[c] if v == sid or v in up
                            for dd, l in repo.call_site_lines(c, v) if dd == d})
            lines = lines or sorted({(u.doc, u.line) for u in uses_by[sid] if u.doc == d and u.kind == "call"})
            groups.append({"label": f"test file {d}", "mode": "any",
                           "spans": [_span(dd, l, role="test") for dd, l in lines]})
        t = dict(id=f"code/{R}/test_reach/{sid}", repo=R, family="test_reach", tags=[],
                 question=(f"In the {R} codebase, which test files exercise `{sym.qual}` ({sym.doc}), directly or "
                           f"through the functions they call? Cite the call in each test file that leads to it."),
                 evidence=groups,
                 answer={"test_files": sorted(by_file)},
                 exact=True, rubric=SPAN_RUBRIC + " Test files scored by score_items().")
        cands.append(_finalize(t, repo, files, _tok(sym.qual)))
    tasks += _pick(cands, 12, "tests")

    for t in tasks:
        t["note"] = NOTE
        t["evidence"] = [g for g in t["evidence"] if g["spans"]]
    return [t for t in tasks if t["evidence"]]


# ---------------------------------------------------------------------------- loader / scoring


@dataclass
class CodeCorpus:
    id: str
    documents: dict        # doc_id -> text (normalized "\n" newlines; line numbers are 1-based)
    tasks: list            # task dicts (see README for the schema)


def _manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def documents(repos="all", verify=True) -> dict:
    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    names = list(REPOS) if repos == "all" else ([repos] if isinstance(repos, str) else list(repos))
    if verify:
        man = _manifest()
        if sha256(SNAPSHOT.read_bytes()).hexdigest() != man["snapshot_sha256"]:
            raise ValueError("snapshot does not match MANIFEST pin; rebuild with `python tasks.py build`")
    return {d: f["text"] for d, f in snap["files"].items() if f["repo"] in names}


def load(repos="all", split=None, families=None, verify=True) -> CodeCorpus:
    names = list(REPOS) if repos == "all" else ([repos] if isinstance(repos, str) else list(repos))
    if verify and sha256(TASKS.read_bytes()).hexdigest() != _manifest()["tasks_sha256"]:
        raise ValueError("tasks.jsonl does not match MANIFEST pin")
    tasks = [json.loads(l) for l in TASKS.read_text(encoding="utf-8").splitlines() if l.strip()]
    tasks = [t for t in tasks if t["repo"] in names and (split is None or t["split"] == split)
             and (families is None or t["family"] in families)]
    return CodeCorpus("code:" + "+".join(names), documents(names, verify), tasks)


def _parse_cite(c):
    if isinstance(c, (tuple, list)):
        return (c[0], int(c[1]), int(c[2] if len(c) > 2 else c[1]))
    if isinstance(c, dict):
        return (c["doc"], int(c["start"]), int(c.get("end", c["start"])))
    doc, _, rng = str(c).rpartition(":")
    a, _, b = rng.partition("-")
    return (doc, int(a), int(b or a))


def score_spans(task: dict, cited, tolerance: int = 0, max_extra: int = 3) -> dict:
    """Exact evidence scoring. `cited`: iterable of "doc:line", "doc:a-b", (doc, a[, b]) or span dicts.

    group_recall: an "all" group counts by the fraction of its spans hit; an "any" group is 1 if
    any span is hit. precision: fraction of cited spans overlapping some gold span of the task."""
    cites = [_parse_cite(c) for c in cited]

    def hit(s, c):   # overlap, and the cited range may exceed the gold span by at most max_extra lines
        return s["doc"] == c[0] and c[1] <= s["end"] + tolerance and c[2] >= s["start"] - tolerance \
            and (c[2] - c[1]) <= (s["end"] - s["start"]) + max_extra

    per = []
    for g in task["evidence"]:
        hits = [any(hit(s, c) for c in cites) for s in g["spans"]]
        per.append(sum(hits) / len(hits) if g["mode"] == "all" else float(any(hits)))
    gold = [s for g in task["evidence"] for s in g["spans"]]
    good = sum(any(hit(s, c) for s in gold) for c in cites)
    recall = sum(per) / len(per) if per else 0.0
    precision = good / len(cites) if cites else 0.0
    f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
    docs = set(task["evidence_docs"])
    return {"group_recall": recall, "precision": precision, "f1": f1,
            "full_recall": all(p == 1.0 for p in per),
            "doc_recall": len(docs & {c[0] for c in cites}) / len(docs) if docs else 0.0}


def _norm(x: str) -> str:
    """Canonical, case-sensitive form: `a/b.py`, `a.b`, `a:b.c` and `a.b (module level)` all dot-join."""
    x = x.strip().strip("`").replace(" (module level)", ".<module>")
    return x.removesuffix(".py").replace(":", ".").replace("/", ".")


_GRAPH = None


def _graph(repo: str) -> dict:
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = json.loads(GRAPHS.read_text(encoding="utf-8"))
    return _GRAPH[repo]


def _resolve_name(name: str, index: dict) -> set:
    """Exact canonical match first; otherwise a dotted suffix that is unique in the corpus."""
    n = _norm(name)
    if n in index:
        return {index[n]}
    hits = {v for k, v in index.items() if k.endswith("." + n)}
    return hits if len(hits) == 1 else set()


def _typed_index(task: dict) -> dict:
    """Normalized alias -> canonical gold-type entity, for the task's answer type only."""
    g, a = _graph(task["repo"]), task["answer"]
    if "callers" in a:
        return {_norm(short): short for short in g["short"].values()}
    if "modules" in a:
        idx = {_norm(m): m for m in g["mod_file"]}
        idx.update({_norm(f): m for m, f in g["mod_file"].items()})
        return idx
    idx = {_norm(f): f for f in g["mod_file"].values()}   # test files: doc ids, module names as aliases
    idx.update({_norm(m): f for m, f in g["mod_file"].items()})
    return idx


def score_items(task: dict, items) -> dict:
    """Set scoring for named answers (callers, modules, test files). A name counts when it is the
    canonical name or an alias of it, or a dotted suffix that identifies exactly one entity."""
    a = task["answer"]
    gold = list(a.get("callers") or a.get("modules") or a.get("test_files") or [])
    if not gold:
        raise ValueError(f"{task['id']} has no set-valued answer")
    index = _typed_index(task)
    found, extra = set(), 0
    for it in items:
        hit = _resolve_name(it, index) & set(gold)
        if hit:
            found |= hit
        else:
            extra += 1
    r = len(found) / len(gold)
    p = len(found) / (len(found) + extra) if found or extra else 0.0
    return {"recall": r, "precision": p, "f1": 2 * r * p / (r + p) if r + p else 0.0}


def check_call_path(task: dict, chain) -> dict:
    """Validate a proposed chain (function names) against the static call graph: it must start at the
    task's exact source, every hop must be a real call edge, and the exact destination must be reached.
    Returns the resolved edges (for score_path)."""
    g = _graph(task["repo"])
    index = {_norm(short): sid for sid, short in g["short"].items()}
    index.update({_norm(sid): sid for sid in g["short"]})
    src, dst = task["answer"]["src_id"], task["answer"]["dst_id"]
    out = {"length": len(chain) - 1, "shortest": task["answer"]["shortest_length"], "edges": []}
    if not chain:
        return {**out, "valid": False, "reason": "empty"}
    if src not in _resolve_name(chain[0], index):
        return {**out, "valid": False, "reason": "wrong or ambiguous source"}
    layers = [{src}]
    for k, name in enumerate(chain[1:], 1):
        nxt = {b for b in _resolve_name(name, index) if any(b in g["calls"].get(a, ()) for a in layers[-1])}
        if not nxt:
            return {**out, "valid": False, "reason": f"hop {k} is not a static call (or name is ambiguous)"}
        layers.append(nxt)
    if dst not in layers[-1]:
        return {**out, "valid": False, "reason": "does not end at the destination"}
    node, edges = dst, []
    for layer in reversed(layers[:-1]):
        prev = sorted(a for a in layer if node in g["calls"].get(a, ()))[0]
        edges.append([prev, node])
        node = prev
    return {**out, "valid": True, "edges": edges[::-1]}


def score_path(task: dict, chain, cited, max_extra: int = 3) -> dict:
    """Score a call_path answer: chain validity plus citations against the call sites of the
    submitted chain's own edges (so any valid route, including a longer one, can earn full credit)."""
    v = check_call_path(task, chain)
    if not v["valid"]:
        return {**v, "group_recall": 0.0, "precision": 0.0, "f1": 0.0}
    sites = _graph(task["repo"])["edge_sites"]
    groups = [{"label": f"{a} -> {b}", "mode": "any",
               "spans": [{"doc": d, "start": l, "end": l} for d, l in sites.get(f"{a}|{b}", [])]}
              for a, b in v["edges"]]
    docs = sorted({s["doc"] for gr in groups for s in gr["spans"]})
    return {**v, **score_spans({"evidence": groups, "evidence_docs": docs}, cited, max_extra=max_extra)}


def to_bench(repos="all", split=None):
    """Adapter to bench/schema.py Corpus (file-level evidence ids) for components that use it."""
    sys.path.insert(0, str(HERE.parent.parent))
    from bench.schema import Corpus, Document, Evidence, Task
    c = load(repos, split)
    docs = {d: Document(d, t, d, d.rsplit("/", 1)[-1]) for d, t in c.documents.items()}
    tasks = [Task(t["id"], t["question"],
                  tuple(Evidence(g["label"], tuple(dict.fromkeys(s["doc"] for s in g["spans"])),
                                 "all" if len({s["doc"] for s in g["spans"]}) == 1 or g["mode"] == "all" else "any")
                        for g in t["evidence"]),
                  rubric=t["rubric"], gold=t["answer"],
                  exact=json.dumps(t["answer"], sort_keys=True) if t["exact"] else None,
                  tags=tuple([t["family"], *t["tags"]])) for t in c.tasks]
    corpus = Corpus(c.id, docs, tasks)
    corpus.validate()
    return corpus


def char_span(text: str, start_line: int, end_line: int) -> tuple[int, int]:
    """1-based inclusive line span -> half-open character span in the normalized document text."""
    lines = text.split("\n")
    a = sum(len(l) + 1 for l in lines[:start_line - 1])
    b = sum(len(l) + 1 for l in lines[:end_line]) - 1
    return a, max(a, b)


# ---------------------------------------------------------------------------- CLI


def _sanity(tasks, files):
    """Every span is inside its file; use/call/import spans name the symbol on that line."""
    bad = []
    for t in tasks:
        for g in t["evidence"]:
            for s in g["spans"]:
                lines = files[s["doc"]]["text"].split("\n")
                if not (1 <= s["start"] <= s["end"] <= len(lines)):
                    bad.append((t["id"], s, "out of range"))
                elif s["role"] in {"use", "call_site"} and t["family"] in {"uses", "impact"}:
                    tok = t["query_tokens"][0]
                    text = files[s["doc"]]["text"]
                    aliases = {tok} | set(re.findall(rf"\b{re.escape(tok)}\s+as\s+(\w+)", text)) \
                        | set(re.findall(rf"(\w+)\s*=\s*[\w.]*\b{re.escape(tok)}\s*$", text, re.M))
                    if not any(a in lines[s["start"] - 1] for a in aliases):
                        bad.append((t["id"], s, "token not on line"))
    return bad


def _lexical_audit(repo: Repo, files, tasks):
    """How many word-boundary mentions of each `uses` task's name are NOT in the truth (strings,
    comments, shadowed or dynamic uses). Diagnostic only, reported in the MANIFEST."""
    out = []
    for t in tasks:
        if t["family"] != "uses":
            continue
        tok = t["query_tokens"][0]
        gold = {tuple(x.rsplit(":", 1)) for x in t["answer"]["sites"]}
        gold.add(tuple(t["answer"]["definition"].rsplit(":", 1)[0:1] + ["def"]))
        extra = 0
        for d, f in files.items():
            if f["repo"] != repo.name:
                continue
            for i, line in enumerate(f["text"].split("\n"), 1):
                if re.search(rf"(?<![A-Za-z0-9_]){re.escape(tok)}(?![A-Za-z0-9_])", line) and (d, str(i)) not in gold:
                    extra += 1
        out.append({"task": t["id"], "gold_sites": len(gold) - 1, "lexical_mentions_outside_truth": extra})
    return out


def build():
    DATA.mkdir(parents=True, exist_ok=True)
    snap = snapshot()
    SNAPSHOT.write_text(json.dumps(snap, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    files = snap["files"]
    all_tasks, graphs, stats, audit = [], {}, {}, []
    for name in REPOS:
        repo = Repo(name, files)
        ts = generate(repo, files)
        all_tasks += ts
        ids = set(repo.syms) | set(repo.calls) | {b for v in repo.calls.values() for b in v}
        graphs[name] = {"calls": {k: sorted(v) for k, v in repo.calls.items()},
                        "short": {x: _short(repo, x) for x in sorted(ids)},
                        "mod_file": dict(sorted(repo.mods.items())),
                        "edge_sites": {f"{a}|{b}": sorted(v) for (a, b), v in sorted(repo.site_index.items())}}
        audit += _lexical_audit(repo, files, ts)
        stats[name] = {"files": len(repo.files), "lines": sum(len(f["text"].split("\n")) for f in repo.files.values()),
                       "symbols": len(repo.syms), "resolved_uses": len(repo.uses),
                       "call_edges": sum(len(v) for v in repo.calls.values()),
                       "import_edges": sum(len(v) for v in repo.import_edges.values()),
                       "tasks": len(ts)}
    bad = _sanity(all_tasks, files)
    if bad:
        raise SystemExit(f"sanity failures: {bad[:5]} (+{len(bad) - 5})")
    TASKS.write_text("".join(json.dumps(t, ensure_ascii=False, sort_keys=True) + "\n" for t in all_tasks),
                     encoding="utf-8")
    GRAPHS.write_text(json.dumps(graphs, sort_keys=True), encoding="utf-8")
    fam = defaultdict(lambda: defaultdict(int))
    for t in all_tasks:
        fam[t["family"]][t["repo"]] += 1
        fam[t["family"]]["indirect"] += "indirect" in t["tags"]
        fam[t["family"]]["multi_file"] += "multi_file" in t["tags"]
        fam[t["family"]][t["split"]] += 1
    MANIFEST.write_text(json.dumps({
        "snapshot": str(SNAPSHOT), "snapshot_sha256": sha256(SNAPSHOT.read_bytes()).hexdigest(),
        "tasks_sha256": sha256(TASKS.read_bytes()).hexdigest(),
        "graphs_sha256": sha256(GRAPHS.read_bytes()).hexdigest(),
        "builder_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "repos": {k: str(v["root"]) for k, v in REPOS.items()}, "repo_stats": stats,
        "families": {k: dict(v) for k, v in fam.items()}, "total_tasks": len(all_tasks),
        "skipped_files": snap["skipped"], "file_sha256": {d: f["sha256"] for d, f in files.items()},
        "lexical_audit_uses": audit}, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps({"total": len(all_tasks), "repos": stats}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["build", "check", "stats"])
    a = ap.parse_args()
    if a.cmd == "build":
        build()
    elif a.cmd == "check":
        c = load()
        snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))["files"]
        bad = _sanity(c.tasks, snap)
        print(f"{len(c.tasks)} tasks, {len(c.documents)} documents, pins ok, sanity failures: {len(bad)}")
    else:
        m = _manifest()
        print(json.dumps({"total": m["total_tasks"], "families": m["families"], "repos": m["repo_stats"]}, indent=1))


if __name__ == "__main__":
    main()
