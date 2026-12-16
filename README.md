# Latent Space Reasoning — Free-Flowing Latent Atlas

Latent Atlas maintains a persistent local snapshot of a changing corpus. `orient()` returns ranked source pointers and optional index facts without opening raw sources or calling a remote model. The calling harness opens and verifies source spans. `maintain --sync` reconciles additions, edits and withdrawals. Withdrawals exclude sources from refreshed serving and update live statistics. Retired rows and superseded generations can remain on disk.

The snapshot uses parser-free chunking, centered dense vectors, sparse lexical signatures and source metadata. It stores no raw source spans. Exact claims remain grounded in bytes opened by the harness through its native tools.

## Current evidence

**Status (2026-12-16) · `research-review` at `833e6a0b`.** The main gap is finding code from behavior alone. On 12 identifier-free tasks, all 15 scoring arms with frozen 33M `bge-small` scored **0/12** complete hunk sets at eight pointers (`H_recall@8 ≤ 0.083`). Changing the scoring rule alone failed on this panel. Test stronger encoders and local readers against matched search. Live cost to completion remains unproven.

**Evidence sources.** The 12-task coding results and ONNX truncation and reuse figures come from local paired coding and CPU runs summarized in [Experiments](experiments/EXPERIMENTS.md). The 720-question 8B replay and portable results have [tracked reports and CSVs](atlas/benchmarks/).

- With identifiers, `bounded_rrf` raised `H_recall@8` from 0.264 to 0.542 and `H_all@8` from 0/12 to 4/12. `NearHunk_any` reached 12/12.
- ONNX `singleton_bs1` showed 0.0 drift and 99.1% reuse in a three-file update (6.50 s). The 1024 B `--fast-cpu` preset cut observed truncation from 69.0% at 2048 B to 0.089%.
- MCP and CLI accept verified `opened` receipts and `follow_id` for post-read or post-edit orientation. Multi-chunk manifests use exclusive `chunk_sha256s` verification. [Wave-1C](atlas/wave1c.py) validates source deltas without importing the producer and isolates Arm-4 from trigger hints.

**8B benchmark results.** On [720 training questions](atlas/benchmarks/embedding_engine_fusion.md), verified complete evidence sets rose from 359 to 491 with bounded fusion (+132 at nominal caps) and to 561 with heading links. Under matched caps, the losing pool already contained all labeled evidence in 104/106 hybrid versus linked-bounded disagreements. Reordering hybrid reads with `replan` (Strict) reached 551/720 versus 526/720 with fewer calls and bytes. Separately, the [fixed directory and `block4`](atlas/benchmarks/portable_subspace.md) reached 585/720 versus 589/720 with FP32 refinement using 15.70 MB of resident payload plus the host manifest and no dense serving bank. These replays measure evidence recovery, not live answers.

In the G4 scripted comparison at eight opens, zero-overlap witness recall was 24.5% for Atlas, 25.2% for hybrid and 18.0% for blind lexical search. The Atlas-minus-hybrid difference was −0.7 percentage points (95% CI [−5.9, +4.3]), ruling out the targeted five-point gain on this panel. The ordinary complete-set guardrail held, while Atlas took 2.11× hybrid's total wall time. This is one frozen recipe on one prose corpus, not a general advantage over strong search.

Final retrieval recall met the registered maintenance criterion in both development-slice streams. Under heavy churn, retained storage grew and cumulative maintenance time missed the registered hurdle. See [Experiments](experiments/EXPERIMENTS.md) for protocols, intervals and limitations.

**Earlier small-panel pilots.** Historical live pilots across three harnesses recorded lower token use and fewer native searches on small panels, with mixed or worse blind answer scores. They measured adoption and downstream consumption, not a reliable grounded-answer improvement. Their named-client accounting tables are historical and are not current product evidence.

## Local setup

Requires Python 3.11 or newer. The lexical-hashing backend needs NumPy and SciPy. A cached semantic encoder additionally needs the local transformer dependencies.

```bash
git clone https://github.com/dl1683/Latent-Space-Reasoning.git
cd Latent-Space-Reasoning
git checkout research-review
python -m pip install numpy scipy
# Optional semantic backend:
python -m pip install torch transformers safetensors
```

Build an index outside the corpus directory:

```bash
python -m atlas build <corpus> --out <index> --encoder auto
python -m atlas info <index>
```

Automatic selection uses a cached semantic encoder when available and can fall back to lexical hashing. It does not download a model during a build. Use `--encoder hash` to require the lightweight lexical backend.

Reconcile changes after files are added, edited, renamed or removed:

```bash
python -m atlas maintain <index> --sync <corpus>
```

Withdraw one source explicitly with a corpus-relative path:

```bash
python -m atlas maintain <index> --withdraw <relative-source-path>
```

### Optional ONNX CPU setup

Place the matching `tokenizer.json` in the same directory as the BGE `.onnx` file. Install both required packages and build a new index outside the corpus:

```bash
python -m pip install onnxruntime tokenizers
python -m atlas.cli maintain <corpus> --index <index> --onnx-model <path-to-onnx> --fast-cpu
```

For an ONNX-built snapshot, pass `--onnx-model <path-to-onnx>` with the same model on every CLI `orient` and `maintain` command, including the examples above and below. For MCP, add `"--onnx-model", "<path-to-onnx>"` to the `args` array below. Omitting the model makes Atlas reject the ONNX snapshot.

`--fast-cpu` pins 1024 B chunks and batch size one. Rebuild an incompatible index or omit the preset to retain existing settings.

### Generic MCP configuration

Add this server to an MCP client, replacing the placeholders. The selection flags match `atlas/mcp_orient.py`; `--lean-mcp` enables lean mode and emits the selected payload as JSON text.

```json
{
  "mcpServers": {
    "atlas": {
      "command": "python",
      "args": [
        "-B", "-P", "-m", "atlas.mcp_orient",
        "--index", "<index>",
        "--encoder", "auto",
        "--default-k", "12",
        "--max-per-source", "1",
        "--folder-diversity",
        "--hybrid-bm25",
        "--evidence-set",
        "--fusion-mode", "bounded_rrf",
        "--lean-mcp",
        "--output-style", "compact_facts"
      ],
      "env": {
        "PYTHONPATH": "<repository>",
        "CUDA_VISIBLE_DEVICES": "-1"
      }
    }
  }
}
```

Use `-1` to hide CUDA on Windows, where an empty string can leave it visible. Keep `--sig-2hop` off with `bounded_rrf`. The default fusion remains `rrf`. Add `--structured-content` only if the client needs a second structured copy.

After verifying bytes, pass optional `opened` receipts to suppress those spans. Set `follow_id` to a zero-based receipt index or a unique source ID or SHA to seek related files. Both default and lean MCP accept the [receipt fields](ARCHITECTURE.md#47-verified-impact-orientation-shipped). Refresh receipts after edits change the snapshot.

Python harnesses can use `CoreReadSession` to bind exact range reads to the orientation generation that produced them. It accepts only returned pointers, verifies each host-fetched range against the pinned pointer hash, exposes partial receipts for follow-up orientations, and reports `remaining_calls` / `remaining_bytes` for shared-budget planning:

```python
from atlas import CoreReadSession

result = atlas.orient(question, k=8)
session = CoreReadSession(atlas, result, fetch_range, calls=8, max_bytes=4096)
candidate = result.pointers[0]
opened = session.read(candidate)  # host fetch_range(source_id, version, start, end)
if opened is not None:
    result = session.orient_after_read(question, k=8)
```

The session rejects stale generations and never turns an unverified read into a receipt. The host callback still owns source-ID resolution and file access.

`atlas.shell --chat` uses the local Transformers backend by default with the pinned Qwen3-8B NF4 checkpoint, CPU inference, 12 threads, a 12 GiB free-RAM floor, and a 64-token answer cap. The model loads on the first chat request and stays resident for that shell session. Orientations use a soft two-pointer-per-source cap by default; set `--max-per-source 0` to disable it for a comparison. Verified source reads use one pinned `CoreReadSession` across orientations, with a default total cap of 8 reads and 65,536 bytes; `/clear` resets that read session. Fresh `/chat` questions rank previously verified pointers again and can use the cached bytes without another source read; navigation and `/follow` still suppress opened spans. Chat context contains only the evidence selected for that answer, not the entire prior read history. Set `--hf-model-path` to a local snapshot directory if needed. The optional `--chat-backend ollama` selects the loopback Ollama backend instead.

### CLI check

```bash
python -m atlas orient <index> "Which sources discuss token refresh?" --k 8
python -m atlas.cli orient "What else depends on this change?" --index <index> --bounded-rrf --opened-json <receipts.json> --follow-id index:0
python -m atlas --help
python -m atlas.mcp_orient --help
```

`--opened-json` reads a UTF-8 JSON array. Use `--follow-id index:N`, `source:ID` or `sha:HEX` to select one receipt. Omit `--salient` when supplying receipts.

The MCP command requires `--index`; its help output documents that requirement and all serving options.

## Custody boundary

A pointer identifies source bytes under one indexed generation. Its digest supports verification when the harness opens the span; it does not prove that the current source is unchanged. Accepted serving on a refreshed generation excludes withdrawn sources. Logical withdrawal is not physical erasure: current generations can retain retired rows, and superseded generations are pruned later on a best-effort basis. See [Architecture](ARCHITECTURE.md) for the implemented contract.

## Repository map

- [`atlas/`](atlas/) — snapshot engine, CLI, MCP and tests through `833e6a0b`, including [`atlas/wave1c.py`](atlas/wave1c.py) for edit impact.
- [`atlas/benchmarks/portable_*.py`](atlas/benchmarks/) — portable index and [verified read sessions](atlas/benchmarks/portable_read_session.py). See [fusion and selection](atlas/benchmarks/embedding_engine_fusion.md) and [compression and revision](atlas/benchmarks/portable_subspace.md).
- [`ARCHITECTURE.md`](ARCHITECTURE.md) — versioned implementation and custody contract.
- [`experiments/EXPERIMENTS.md`](experiments/EXPERIMENTS.md) — current empirical results and machine-readable ledger link.
- [`GOAL.md`](GOAL.md) — long-term mission.
- [`DESIGN.md`](DESIGN.md) — historical design proposal and research hypotheses.
- [`LESSONS.md`](LESSONS.md) — assumptions ledger and earlier lessons.
- [`atlas/benchmarks/RESULTS.md`](atlas/benchmarks/RESULTS.md) — consolidated historical benchmark observations.

The immediate product boundary is persistent local orientation and maintenance. A jointly encoded writable latent world with a model-native recurrent reader remains research.
