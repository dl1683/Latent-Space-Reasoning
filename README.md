# Latent Space Reasoning — Free-Flowing Latent Atlas

Latent Atlas maintains a persistent local snapshot of a changing corpus. `orient()` returns ranked source pointers and optional index facts without opening raw sources or calling a remote model. The calling harness opens and verifies source spans. `maintain --sync` reconciles additions, edits and withdrawals. Withdrawals exclude sources from refreshed serving and update live statistics. Retired rows and superseded generations can remain on disk.

The snapshot uses parser-free chunking, centered dense vectors, sparse lexical signatures and source metadata. It stores no raw source spans. Exact claims remain grounded in bytes opened by the harness through its native tools.

## Current evidence

The experimental [8B corpus map session](atlas/benchmarks/embedding_map_session.md) lets a harness inspect a ranked plan, combine it with search and stream verified reads. Offline replay matched the saved read order on 720 training questions. Live answer quality remains untested for this adapter.

In the G4 scripted comparison at eight opens, zero-overlap witness recall was 24.5% for Atlas, 25.2% for hybrid and 18.0% for blind lexical search. The Atlas-minus-hybrid difference was −0.7 percentage points (95% CI [−5.9, +4.3]), ruling out the targeted five-point gain on this panel. The ordinary complete-set guardrail held, while Atlas took 2.11× hybrid's total wall time. This is one frozen recipe on one prose corpus, not a general advantage over strong search.

Final retrieval recall met the registered maintenance criterion in both development-slice streams. Under heavy churn, retained storage grew and cumulative maintenance time missed the registered hurdle. See [Experiments](experiments/EXPERIMENTS.md) for protocols, intervals and limitations.

**Status (2026-12-14).** Sandbox work is paused. No live harness has yet been compared with and without the map on cost to completion. Selection layers over the frozen snapshot did not beat competent controls. See [Lessons](LESSONS.md) for the status and next steps.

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
        "--sig-2hop",
        "--hybrid-bm25",
        "--evidence-set",
        "--dedup-revisions",
        "--fusion-mode", "tail_lift",
        "--lean-mcp",
        "--output-style", "compact_facts"
      ],
      "env": {
        "PYTHONPATH": "<repository>",
        "CUDA_VISIBLE_DEVICES": ""
      }
    }
  }
}
```

`--structured-content` is an optional additional structured copy. Leave it off for the single-channel lean response. Note that the flags above reflect a document-oriented preset; on code panels, default routing (`fusion_mode="rrf"` without `--evidence-set`) outperformed this preset and ran faster — validate routing flags per domain (see [Experiments](experiments/EXPERIMENTS.md)).

### CLI check

```bash
python -m atlas orient <index> "Which sources discuss token refresh?" --k 8
python -m atlas --help
python -m atlas.mcp_orient --help
```

The MCP command requires `--index`; its help output documents that requirement and all serving options.

## Custody boundary

A pointer identifies source bytes under one indexed generation. Its digest supports verification when the harness opens the span; it does not prove that the current source is unchanged. Accepted serving on a refreshed generation excludes withdrawn sources. Logical withdrawal is not physical erasure: current generations can retain retired rows, and superseded generations are pruned later on a best-effort basis. See [Architecture](ARCHITECTURE.md) for the implemented contract.

## Repository map

- [`atlas/`](atlas/) — core engine (kept frozen during sandbox work; last core update `c73aaa13` added content-addressed unit-vector reuse in `maintain()`), command-line interface, MCP server and tests.
- [`ARCHITECTURE.md`](ARCHITECTURE.md) — versioned implementation and custody contract.
- [`experiments/EXPERIMENTS.md`](experiments/EXPERIMENTS.md) — current empirical results and machine-readable ledger link.
- [`GOAL.md`](GOAL.md) — long-term mission.
- [`DESIGN.md`](DESIGN.md) — historical design proposal and research hypotheses.
- [`LESSONS.md`](LESSONS.md) — assumptions ledger and earlier lessons.
- [`atlas/benchmarks/RESULTS.md`](atlas/benchmarks/RESULTS.md) — consolidated historical benchmark observations.

The immediate product boundary is persistent local orientation and maintenance. A jointly encoded writable latent world with a model-native recurrent reader remains research.
