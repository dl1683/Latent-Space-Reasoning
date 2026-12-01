# Codebase task corpora with exact ground truth (atlas lane)

**Result.** 376 tasks over 4 local Python codebases (177 files, about 63k lines). Every answer is computed from a pinned snapshot by static analysis with the stdlib `ast` module. There is no model and no training.

| Measure | Value |
|---|---|
| Tasks with exact span labels (`file:line` evidence groups) | 376 |
| Explanatory tasks (flag/env effects, change impact) with a reference-free 0–4 rubric | 94 |
| Tasks whose evidence spans two or more files | 199 |
| Required evidence files that contain none of the query's identifiers (31%) | 350 of 1,120 |
| `indirect` tasks (at least one required file never names the query) | 80 |

The gold answers self-score 1.0 on every task. Whole-file citations score 0.

**Grep control.** It opens every file that contains a query identifier. It finds every required evidence file in only 2/17 importer tasks, 2/11 dependency tasks, 12/24 test-reach tasks and 37/60 caller tasks. That gap is the "find what brute force misses" headroom these corpora measure.

**Limits, stated up front.**
- **Truth is static and syntactic.** Names are resolved through:
  - imports, relative imports and re-exports;
  - `self`/`cls`, annotated parameters and single-assignment instances (`x = Cls()`);
  - single-assignment callable aliases (`f = mod.func`);
  - nested functions.

  Out of scope: dynamic dispatch, `getattr` strings, monkeypatching, duck-typed calls on untyped values, and lambdas, whose bodies are attributed to the enclosing function. A task's truth is complete only *within this scope*. A model that finds a real dynamic use is citing an out-of-scope site, which costs precision.
- **Value flow is intra- and inter-procedural but flow-insensitive.** All loads of a local that the value is assigned to count, as do callee parameters at most 3 calls deep.
- **Lazy imports count.** An `import` statement inside a function counts as an import edge.

## Corpora

| Repo key | Source (snapshotted) | Files | Lines | Symbols | Resolved uses | Call edges | Import edges | Tasks |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `lsr_exp` | LSR `experiments/`: top-level scripts plus `joint_corpus_v0`, `joint_corpus_v1`, `joint_prose_v1`, `atlas_transport_kernel` and `research`. `atlas_lane` and `memory` are excluded. | 87 | 24,597 | 1,265+ | ~3.7k | ~1.8k | 120 | see below |
| `sutra_tools` | moonshot-sutra `astra/tools/*.py` (flat scripts; vendored llama.cpp/llvm trees excluded) | 38 | 23,678 | 1,252+ | ~3.5k | ~1.2k | 4 | |
| `sidecar` | stateful-sidecar `src/`, `tests/`, `hooks/` (a package with a test suite) | 37 | 12,785 | 904+ | ~4.2k | ~1.9k | 176 | |
| `engine` | engine-harness `harness/`, `battery/` (vendored `data/` excluded) | 15 | 2,128 | 134+ | ~0.2k | ~0.1k | 15 | |

The exact per-repo statistics are in `MANIFEST.json`. "+" marks the nested `outer.<locals>.inner` functions that are added during resolution.

## Task families (counts)

| Family | lsr_exp | sutra_tools | sidecar | engine | Total | Indirect | Truth |
|---|---:|---:|---:|---:|---:|---:|---|
| `define`: where is X defined (including multi-definition names) | 20 | 20 | 20 | 14 | 74 | 0 | every definition span |
| `uses`: every use of X (calls, references, imports) | 20 | 13 | 20 | 3 | 56 | 0 | every resolved site |
| `callers`: transitive callers of f | 15 | 15 | 15 | 15 | 60 | 23 | caller set and distances; the call site that puts each caller on the chain |
| `call_path`: a static call chain from entry A to f | 12 | 12 | 12 | 4 | 40 | 13 | all shortest paths (cap 50); `check_call_path` validates any chain |
| `importers`: modules importing M directly or transitively | 7 | 0 | 7 | 3 | 17 | 15 | module set and distances; the import statement on the chain |
| `dependencies`: modules M depends on transitively | 5 | 0 | 5 | 1 | 11 | 9 | same |
| `flag_effect`: what `--flag` controls and where its value flows | 15 | 14 | 0 | 15 | 44 | 7 | direct reads plus propagated reads (locals, callee params, whole-namespace passing); explanatory rubric |
| `env_effect`: what an environment variable changes | 0 | 1 | 0 | 1 | 2 | 1 | same |
| `impact`: what breaks if f gets a new required parameter | 12 | 12 | 12 | 12 | 48 | 0 | call sites, non-call references, affected transitive callers, test files; explanatory rubric |
| `test_reach`: which test files exercise f, including ones that never name it | 12 | 0 | 12 | 0 | 24 | 12 | test files with a resolved call chain; the invocation in each |

The splits are deterministic by hash: 172 `train` and 204 `dev`. No confirm, holdout or sealed split exists.

The exact per-family and per-repo counts are in `MANIFEST.json` under `families`. If this table disagrees with it after a rebuild, `MANIFEST.json` is authoritative.

## Where things live

The LSR repo is **public**, and the tasks name identifiers from private repos, so only code and this README are kept here.

| File | Location | Contents |
|---|---|---|
| `tasks.py` | here | builder, loader, scorers |
| `snapshot.json` | `C:/Users/devan/lsr_atlas_data/tasks_code/` | the pinned source texts |
| `tasks.jsonl` | same | the tasks |
| `graphs.json` | same | call graph and name index |
| `MANIFEST.json` | same | sha256 pins for everything, plus per-file hashes, stats and the lexical audit |

The loader verifies the pins on every load. Rebuild with `python tasks.py build`; it is deterministic, and rebuilding from an unchanged source gives byte-identical `tasks.jsonl`. A live repo that has changed produces a new snapshot and new pins.

## Python interface (for E2E-0 and other components)

```python
import sys; sys.path.insert(0, "experiments/atlas_lane/tasks/code")
import tasks as T

c = T.load("all", split="dev")              # or "sidecar", ["lsr_exp", "engine"], families={"callers"}
c.documents                                 # {doc_id: text}, doc_id = "<repo>/<relpath>", lines 1-based, "\n" newlines
t = c.tasks[0]
t["question"], t["family"], t["tags"]       # tags: indirect, multi_file, explanatory, propagated, chain, multi_definition
t["evidence"]                               # [{"label", "mode": "all"|"any", "spans": [{"doc","start","end","role"}]}]
t["answer"]                                 # exact structured truth (sites, callers{name: distance}, modules, shortest_paths, ...)
t["rubric"], t["exact"]                     # reference-free rubric text; exact=False for explanatory tasks
t["lexical_miss_docs"]                      # required evidence files containing none of t["query_tokens"]

T.score_spans(t, ["sidecar/src/x.py:120", ("sidecar/tests/test_y.py", 30, 34)])
#   -> group_recall (all-groups by fraction, any-groups by hit), precision, f1, full_recall, doc_recall
T.score_items(t, ["stateful_sidecar.store.Store._write", ...])   # callers / modules / test files
T.check_call_path(t, ["a.entry", "b.helper", "c.target"])        # exact source, real edges, exact destination
T.to_bench()            # adapter to bench/schema.py Corpus (file-level evidence ids)
T.char_span(text, a, b) # line span -> character span, for Unit-style readers
```

**Scoring contract.**
- A cited span earns credit only if two conditions hold:
  - it overlaps a gold span;
  - it is at most `max_extra=3` lines longer than that span.

  Line-precise citation is therefore required, and whole-file citation earns nothing.
- Names are canonical and case-sensitive (`module.Qual.name`, a module dotted name, or a doc id). A dotted suffix is accepted only if it uniquely identifies one entity in that repo.
- **Explanatory tasks** combine the exact `score_spans` site score with a 0–4 rubric that a grader scores after reopening the cited lines:
  - **mechanism:** what the cited code actually does;
  - **grounding:** every claim is cited, and the cited lines support it;
  - **reach:** the answer covers the indirect propagation;
  - **no fabrication.**

  The rubric is reference-free: any correct explanation passes. The exact sites are the floor, not a template.

## How the truth was checked

1. **Sanity, at build time:**
   - every span lies inside its file;
   - every `uses` and `impact` site line names the symbol, or an `as` alias or assignment alias of it.
2. **Self-consistency:**
   - gold citations score 1.0 on all 376 tasks;
   - every stored shortest path passes `check_call_path`;
   - reversed and hop-skipping chains are rejected;
   - `bogus.`-prefixed names score 0;
   - whole-file citations score 0.
3. **Independent adversarial review (Codex CLI, 2026-12-01),** which checked 15 tasks by hand against the snapshot. It found 2 FATAL, 6 MAJOR and 1 MINOR defect:
   - nested-function attribution;
   - a whole-file citation loophole;
   - the call-path checker accepting an impossible chain;
   - alternate-path credit;
   - flag value flow through `or`, `set()` and `Path()`;
   - sibling-vs-stdlib import resolution;
   - a reference counted as a call in `test_reach`;
   - lax suffix matching;
   - multi-line import lines.

   All were fixed, and each failing example now has the correct truth. For example:
   - `publication.write → write.<locals>.run → _effects` is distance 2, not 1;
   - `harness.cli → harness.logging` is distance 2 via `runner.py:26`;
   - the `--limit` flag now reaches `eval_corpora.py:337`.

   The re-review is recorded in `MANIFEST`-adjacent `review/` in the data directory.
4. **Lexical audit:** `MANIFEST.json["lexical_audit_uses"]` lists, per `uses` task, the word-boundary mentions of the name that are not in the truth (other objects with the same name, strings, comments). It is a diagnostic of how much a name-matching reader would over-cite.

## Not yet done

- Python only. A JS/TS or mixed-language repo would need its own analyzer.
- `sutra_tools` is a folder of flat scripts with 4 import edges, so it has no importer, dependency or test-reach tasks.
- Explanatory-rubric grading has not been calibrated against a human or a second grader on these tasks.
