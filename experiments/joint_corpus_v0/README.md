# Joint corpus world V0 — dependency reasoning

Working, CPU-only research slice; not the general LSR model and not the frozen independent reader gate. The real corpus is the complete captured base dependency declarations of the installed JupyterLab closure: 81 package manifests, 694 Requires-Dist strings, 138 distinct active directed edges. The snapshot is `corpus.json`, digest `8811c5d565ea30124b89e4faefda1c315f17f74f5c90d2f70bd08b4c1fbccc8e`. It includes package versions, marker environment and metadata-text digests. The scope is base named dependencies with PEP 508 markers evaluated for the captured environment and extra=""; it does not resolve versions or activate requested extras. It is not a complete software bill of materials or a security scan. Inactive declarations and arbitrary package-description prose are not represented in the latent operator.

## Quick start

Python 3.11+ with NumPy and packaging (tested on Python 3.13.5, NumPy 2.3.5, packaging 25.0). In this directory, if the prebuilt files are not present:

```sh
python joint_world.py build corpus.json anchor.npz
python joint_world.py maintain anchor.npz states
```

Then run:

```sh
python joint_world.py query states/world-r34.npz jupyterlab --hops 4
python joint_world.py query states/world-r34.npz traitlets --direction dependents --hops 3
python joint_world.py witness corpus.json states/world-r34.npz jupyterlab argon2-cffi-bindings --hops 4
python test_joint_world.py
python joint_world.py evaluate corpus.json states/world-r8.npz --diagnostic
python joint_world.py evaluate corpus.json states/world-r34.npz --ablate
python joint_world.py evaluate corpus.json states/world-r34.npz
```

The anchor and world files are write-once. Use a fresh output directory for a new maintenance/rebuild run. The exact test assumes the bundled snapshot and the four generated state files. Different BLAS implementations may have different floating-point residuals; acceptance uses a conservative residual margin, and the exhaustive parity test must be rerun.

## Harness interface

Python: `from joint_world import World; world = World('states/world-r34.npz'); result = world.query('jupyterlab', hops=4)`. The world is resident, reusable, and accepts structured queries without corpus/anchor access. Or start `python joint_world.py serve states/world-r34.npz` once and send newline-delimited JSON requests `{"root":"jupyterlab","hops":4}` or `{"root":"traitlets","hops":3,"direction":"dependents"}`. It returns one JSON reply per request. `targets` contains positive bounded-walk counts, not unique paths or installed dependency resolutions. `witness` is a separate exact, post-answer path audit using the pinned source snapshot; it never supplies an answer on behalf of the latent reader. The server has no diagnostic or ablation fields. No Irys production deployment, MCP transport, network service, or natural-language frontend has been implemented.

A provider-neutral local function-call adapter is available in `harness_tool.py`. From the repository root, after building the state as above:

```python
from experiments.joint_corpus_v0.harness_tool import DependencyTool

tool = DependencyTool(
    'experiments/joint_corpus_v0/states/world-r34.npz',
    '8811c5d565ea30124b89e4faefda1c315f17f74f5c90d2f70bd08b4c1fbccc8e',
)
definition = tool.definition()  # function schema for the host harness
result = tool.call('lsr_dependency_world', {
    'root': 'jupyterlab', 'hops': 4, 'direction': 'dependencies'
})
```

Run `python -m pytest -q --import-mode=importlib experiments/joint_corpus_v0/test_harness_tool.py` after building the state. The adapter test passed all 648 structured calls after removing its own state-file copy, rejected wrong pins and invalid calls, and verified the returned recurrence/source-replay fields. It validates the function-call boundary, not natural-language tool selection.

## Architecture and evidence

The explicit compiler creates the corpus-wide binary relation operator A, rather than independently embedding chunks. A single SVD of A gives A approximately L R. With T=R L, a source-addressed row z=L[i,:] represents the first step. The accumulated state z+zT+...+zT^(h-1) is decoded once via R. This gives sum_{k=1}^h A^k at exact rank in real arithmetic; the transposed operator handles reverse queries. The representation is a jointly fitted global spectral space, not LLM hidden states, nor an autonomous semantic encoder. It uses a supplied parser, semantics, and entity addresses.

Query-blind maintenance expands the candidate rank from 8 to 16 to 32 to 34 using the retained anchor, without questions or source-text replay. Rejected ranks are unavailable to the normal query API. Admission checks the global residual with the real-arithmetic telescoping bound epsilon * sum(k*beta^(k-1), k=1..4) in both directions, with beta a matrix norm bound and a numerical margin. This is not a formal floating-point certificate. The tested exact rank matches every bounded walk count using an independent integer adjacency-list DP and every reachability set using warm exact BFS. The anchor deliberately retains A and the full factorization; this is progressive rank refinement, not learned memory consolidation or selective incremental repair.

| Arm | Exact complete query sets | False positives | False negatives |
|---|---:|---:|---:|
| Initial rank 8 (diagnostic; refused for normal serving) | 267/648 | 482 | 960 |
| Admitted rank 34, recurrence removed (diagnostic) | 381/648 | 0 | 1446 |
| Admitted rank 34, full recurrence | 648/648 | 0 | 0 |

The panel exhausts 81 roots, both directions and horizons 1–4, i.e. 648 queries and 52,488 target decisions. All 52,488 integer walk counts also match. This is finite structured task parity on one real corpus; no statistical noninferiority or cross-corpus generalization claim. It is not a comparison against the existing Irys natural-language harness. The same semantics and graph are available to the strong conventional control. No tasks were used in rank admission. A separate-process test serves two queries with only the persisted world and script in its working directory and rejects malformed/unknown queries (not an OS sandbox). All 79 positive four-hop JupyterLab results have a declaration-path witness. A hypothetical withdrawal of `argon2-cffi -> argon2-cffi-bindings` changes 24 query sets; a rebuilt world passes all 52,488 revision membership comparisons, and the original pin remains accessible. Wrong-pin witnesses refuse. This is a hypothetical source scenario, not a historical package release. Rebuild on revision is explicit.

The active numerical factors consume 53,312 bytes, more than the dense 52,488-byte adjacency matrix, before the separate anchor/source archive; sparse exact storage is smaller. Exploratory median warm timing over the same 648 tasks (latent result+receipt vs BFS set only) was about 0.0205 ms vs 0.00111 ms/query, excluding ingestion/I/O; this is not output-matched or an end-to-end benchmark. No efficiency win claimed. Files are write-once demo artifacts, not a qualified transactional or secure world store.

**Next step:** put this callable behind a narrow harness tool, test its natural-language route separately, and move to a model-compatible joint corpus encoder plus writable/recurrent latent memory. This first slice establishes numerical whole-corpus state reuse and a useful narrow application, not the broader semantic-memory claim. It does not alter or execute the frozen reader gate.
