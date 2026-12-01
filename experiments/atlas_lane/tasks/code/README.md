# Codebase task corpora with exact ground truth (atlas lane)

**Result.** 376 tasks over 4 local Python codebases (177 files, about 63k lines). Every answer is computed from a pinned snapshot by static analysis with the stdlib `ast` module. There is no model and no training.

| Measure | Value |
|---|---|
| Tasks with exact `file:line` evidence labels | 376 |
| Explanatory tasks (flag/env effects, change impact): exact sites plus a reference-free 0–4 rubric | 94 |
| Tasks whose evidence spans two or more files | 203 |
| Required evidence files that contain none of the query's identifiers (31%) | 347 of 1,121 |
| `indirect` tasks (at least one required file never names the query) | 82 |

The gold answers self-score 1.0 on every task. Whole-file citations score 0 on every task.

**Grep control.** It opens every file that contains a query identifier. It finds every required evidence file in only:
- 2 of 17 importer tasks;
- 2 of 11 dependency tasks;
- 12 of 24 test-reach tasks;
- 37 of 60 caller tasks;
- 27 of 40 call-path tasks.

That gap is the "find the relevant evidence that brute-force word matching misses" headroom these corpora measure.

**Scope limits (read before using).**
- **Truth is static and syntactic.**
  - **What resolves:**
    - imports, relative imports and re-exports;
    - `self`/`cls`, annotated parameters and single-assignment instances (`x = Cls()`);
    - single-assignment callable aliases (`f = mod.func`);
    - nested functions, with their own `outer.<locals>.inner` identity.
  - **Out of scope:**
    - dynamic dispatch, `getattr` strings and monkeypatching;
    - duck-typed calls on untyped values;
    - **functions passed as values** (callbacks, `pool.map(f, …)`, `monkeypatch.setattr(…, fake)`), which have no statically citable invocation and so are not call edges;
    - lambda bodies, which are attributed to the enclosing function.

  The truth is complete *within this scope*. A reader that cites a genuine dynamic use is citing outside the scope, which costs precision.
- **Value flow (flags, environment variables) is flow-insensitive, up to 3 hops.** A value that reaches any of the following counts:
  - assignment, annotated assignment, walrus, destructuring, `for` and comprehension targets, and `with … as`;
  - receiver fields read anywhere in the same class (`self.x = args.x`, then `self.x` in other methods);
  - module variables;
  - callee parameters, including a whole `args` namespace passed into another function.

  The value climbs through operators, conditional expressions, containers, f-strings and out-of-corpus conversions such as `set(x)`, `Path(x)` and `x.strip()`.
- **Lazy imports count.** An `import` statement inside a function counts as an import edge.

## Corpora

| Repo key | Source (snapshotted) | Files | Lines | Symbols* | Resolved uses | Call edges | Import edges | Tasks |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `lsr_exp` | LSR `experiments/`: top-level scripts plus `joint_corpus_v0`, `joint_corpus_v1`, `joint_prose_v1`, `atlas_transport_kernel` and `research`. `atlas_lane` (in flux, and contains this file) and `memory` are excluded. | 87 | 24,597 | 1,451 | 3,996 | 1,886 | 120 | 118 |
| `sutra_tools` | moonshot-sutra `astra/tools/*.py`: flat scripts. Vendored llama.cpp and llvm trees are excluded. | 38 | 23,678 | 1,363 | 3,807 | 1,338 | 4 | 87 |
| `sidecar` | stateful-sidecar `src/`, `tests/` and `hooks/`: a package with a test suite | 37 | 12,785 | 1,048 | 4,417 | 1,975 | 176 | 104 |
| `engine` | engine-harness `harness/` and `battery/`. Vendored `data/` is excluded. | 15 | 2,128 | 138 | 225 | 121 | 14 | 67 |

*Symbols include nested `<locals>` functions. These are graph nodes only and are never task targets.

## Task families

| Family | lsr_exp | sutra_tools | sidecar | engine | Total | Indirect | Truth |
|---|---:|---:|---:|---:|---:|---:|---|
| `define`: where is X defined (including names defined more than once) | 20 | 20 | 20 | 14 | 74 | 0 | every definition span |
| `uses`: every use of X (calls, references, imports) | 20 | 13 | 20 | 3 | 56 | 0 | every resolved site |
| `callers`: transitive callers of f | 15 | 15 | 15 | 15 | 60 | 23 | caller set with distances; for each caller, the invocation that puts it on the chain |
| `call_path`: a static call chain from entry A to f | 12 | 12 | 12 | 4 | 40 | 13 | all shortest paths (cap 50); `score_path` accepts any valid chain |
| `importers`: modules that import M, directly or transitively | 7 | 0 | 7 | 3 | 17 | 15 | module set with distances; the import statement on the chain |
| `dependencies`: modules M depends on, directly or transitively | 5 | 0 | 5 | 1 | 11 | 9 | same |
| `flag_effect`: what `--flag` controls, and every place its value flows | 15 | 15 | 0 | 14 | 44 | 9 | direct and propagated reads; explanatory rubric |
| `env_effect`: what an environment variable changes | 0 | 0 | 1 | 1 | 2 | 1 | same |
| `impact`: what breaks if f gets a new required parameter | 12 | 12 | 12 | 12 | 48 | 0 | call sites, non-call references, affected transitive callers, test files; explanatory rubric |
| `test_reach`: which test files exercise f, including ones that never name it | 12 | 0 | 12 | 0 | 24 | 12 | test files with a resolved call chain; the invocation in each |

**Splits.** Splits are deterministic by hash: 173 `train` and 203 `dev`. No confirm, holdout or sealed split exists.

**Sampling.** The tasks are a deterministic sample from all candidates. Half of each family comes from its `indirect` candidates where enough exist.

**Exclusions.** A candidate is dropped whenever any required edge lacks a citable invocation.

**Counts.** If a rebuild ever disagrees with this table, `MANIFEST.json["families"]` is authoritative.

## Where things live

The LSR repo is **public**, and the tasks name identifiers and help strings from private repos, so only the code and this README live here.

| What | Location |
|---|---|
| `tasks.py`: builder, loader, scorers | `experiments/atlas_lane/tasks/code/` (here) |
| `snapshot.json`: the pinned source texts | `C:/Users/devan/lsr_atlas_data/tasks_code/` |
| `tasks.jsonl` | same |
| `graphs.json`: call graph, call sites per edge, name index | same |
| `MANIFEST.json`: sha256 pins, per-file hashes, stats, lexical audit | same |
| `review/`: the two Codex review reports | same |

The loader verifies the pins on every load. Rebuild with `python tasks.py build`; rebuilding from unchanged sources gives a byte-identical `tasks.jsonl`. Run `python tasks.py check` to re-verify the pins and span sanity, and `python tasks.py stats` for the counts.

## Python interface (for E2E-0 and other components)

```python
import sys; sys.path.insert(0, "experiments/atlas_lane/tasks/code")
import tasks as T

c = T.load("all", split="dev")              # or "sidecar", ["lsr_exp", "engine"], families={"callers"}
c.documents                                 # {doc_id: text}; doc_id = "<repo>/<relpath>"; 1-based lines, "\n" newlines
t = c.tasks[0]
t["question"], t["family"], t["tags"]       # tags: indirect, multi_file, explanatory, propagated, chain, multi_definition
t["evidence"]                               # [{"label", "mode": "all"|"any", "spans": [{"doc","start","end","role"}]}]
t["answer"]                                 # exact structured truth: sites, callers{name: distance}, modules, shortest_paths, ...
t["rubric"], t["exact"]                     # exact=False marks explanatory tasks (rubric + exact sites)
t["lexical_miss_docs"]                      # required evidence files that contain none of t["query_tokens"]

T.score_spans(t, ["sidecar/src/x.py:120", ("sidecar/tests/test_y.py", 30, 34)])
#   -> group_recall ("all" groups by fraction of spans hit, "any" groups by any hit), precision, f1, full_recall, doc_recall
T.score_items(t, ["stateful_sidecar.store.Store._write", "test_listing.py"])   # callers / modules / test files
T.score_path(t, ["mod.entry", "mod.helper", "other.target"], ["repo/a.py:12", "repo/b.py:40"])
T.check_call_path(t, chain)                 # validity only, with the resolved edges
T.to_bench()                                # adapter to bench/schema.py Corpus (file-level evidence ids)
T.char_span(text, a, b)                     # line span -> character span, for Unit-style readers
```

**Scoring contract.**
- **Spans.** A cited span earns credit only if two conditions hold:
  - it overlaps a gold span;
  - it is at most `max_extra=3` lines longer than that span.

  Line-precise citation is therefore required, and whole-file citation earns nothing.
- **Items.** Names are canonical and case-sensitive: `module.Qual.name` for functions, a dotted module name, or a doc id. The aliases are typed by answer kind: a module name or file path for importers and dependencies, and a file path or module name for test files. A dotted suffix, such as a bare basename, is accepted only if it identifies exactly one entity of that kind.
- **Call paths.** `score_path` first validates the chain:
  - the exact source;
  - every hop a real static call;
  - the exact destination.

  It then scores the citations against the call sites of *that chain's* own edges, so any valid route, including a longer one, can earn full citation credit.
- **Explanatory tasks** combine the exact site score with a 0–4 rubric that a grader scores after reopening the cited lines:
  - **mechanism:** what the cited code actually does;
  - **grounding:** every claim is cited, and the cited lines support it;
  - **reach:** the answer covers the indirect propagation;
  - **no fabrication.**

  The rubric is reference-free: any correct explanation passes, and the exact sites are a floor, not a template.

## How the truth was checked

1. **Build-time sanity:**
   - every span lies inside its file;
   - every `uses` and `impact` site line names the symbol, or an `as` alias or assignment alias of it.
2. **Self-consistency, on all 376 tasks:**
   - gold citations score 1.0;
   - every stored shortest path passes `score_path` with F1 1.0;
   - reversed and hop-skipping chains are rejected;
   - `bogus.`-prefixed names score 0;
   - bare test-file basenames score full recall;
   - whole-file citations score 0.
3. **Two rounds of independent adversarial review (Codex CLI, 2026-12-01), checking 23 tasks by hand against the snapshot.**
   - **Round 1** found 2 FATAL, 6 MAJOR and 1 MINOR defect:
     - nested-function attribution;
     - whole-file citation credit;
     - an impossible chain accepted;
     - alternate-path credit;
     - flag flow through `or`, `set()` and `Path()`;
     - stdlib/sibling import confusion;
     - a reference counted as a call;
     - lax suffix matching;
     - multi-line imports.
   - **Round 2** confirmed 8 of the 9 fixed. It found 2 FATAL and 2 MAJOR issues:
     - callback edges without a citable invocation;
     - bare test-file names rejected;
     - path evidence not tied to the submitted chain;
     - flag flow lost through loops and `self` fields.

   All of these were fixed, and every cited failing example now has the correct truth. For example:
   - `publication.write → write.<locals>.run → _effects`;
   - `harness.cli → harness.logging` is at distance 2 via `runner.py:26`;
   - `--limit` reaches `eval_corpora.py:337`;
   - `--resume-results` reaches `cli.py:70–75` and `runner.py:139,152`;
   - `self.arm` reads at `r18_stgrow.py:779,803,826`;
   - the monkeypatch-only callers of `literal_edge` are gone.

   There was no third review round. That is the next step if these corpora feed a gate.
4. **Lexical audit.** `MANIFEST.json["lexical_audit_uses"]` lists, per `uses` task, the word-boundary mentions of the name that are not in the truth: other objects with the same name, strings and comments. It measures how much a name-matching reader would over-cite.

## Not yet done

- **Python only.** A JS/TS or mixed-language repo needs its own analyzer.
- **`sutra_tools` has few import edges.** It is a folder of flat scripts with 4 import edges, so it yields no importer, dependency or test-reach tasks.
- **The explanatory rubric is uncalibrated.** It has not yet been checked against a human or a second grader on these tasks.
