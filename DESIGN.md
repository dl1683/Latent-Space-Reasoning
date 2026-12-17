# Latent Atlas Design — Active Research Architecture & Decision Boundaries

> **Role:** Active research architecture and falsification boundaries toward [GOAL.md](GOAL.md). For exact shipped behavior and custody rules see [ARCHITECTURE.md](ARCHITECTURE.md); for verified wins and retired dead ends see [LESSONS.md](LESSONS.md).

## 1. The core problem

Every agent and system repeatedly pays to rediscover and recompute unchanged context across tasks and edits. Our objective is to lower **lifecycle cost per correct, useful outcome over a changing corpus**, charging writes, persistent storage, reads, maintenance, verification, and fallback together.

The fundamental technical tension is **preserving useful computation across changing evidence without preserving obsolete cross-document interactions**:
- Independent per-source encodings survive edits cleanly, but our R22–R25 experiments showed that frozen full-depth isolated KV and fixed-reference preparation shortcuts fail or invert under source reordering.
- Jointly encoded contextual prefixes solve multi-document reasoning cleanly, but editing an early source invalidates every downstream cached token.

## 2. Three kinds of state

We structure persistent working state $W_t$ cleanly into three distinct layers rather than one monolithic cache:

$$W_t = \big(D_t,\; \{Z_i\}_{i \in \mathcal{A}_t},\; \{H_i^k\}_{i \in \mathcal{H}_t},\; \theta_t\big)$$

1. **Persistent, source-addressed observations ($D_t$ + $\{Z_i\}_{i \in \mathcal{A}_t}$):**
   - $D_t$: immutable generation manifests `(epoch_id, data_version)`, raw/derived tagged pointers, and withdrawal/revocation ledgers.
   - $Z_i$: compact, independently maintained latent state for every active observation in the corpus (currently shipped as centered dense vectors, fine compressed multivectors, and sparse lexical signatures).
2. **Selectively retained rich state ($\{H_i^k\}_{i \in \mathcal{H}_t}$, $\mathcal{H}_t \subseteq \mathcal{A}_t$, research):**
   - Higher-cost per-source intermediate representations retained *only* for observations whose measured reuse earns their storage, write, and invalidation cost — never materialized universally for every chunk.
   - Temporary cross-source interactions are reconstructed dynamically at query time from *current* operands (never persisted as stale cross-source KV).
   - Absent rich state must never cause an implicit raw file read inside `orient()`; the harness remains the sole owner of raw opens.
3. **Reusable learned operations ($\theta_t$, including Weight-Space Programming):**
   - Shared reader, addressing, and cross-observation reconstruction operators adapted via analytical closed-form / WSP solves or targeted edits — strictly gated against unedited, shuffled, random, and family-disjoint controls (including memory-off parity).

## 3. Implemented vs. proposed components

| Component | Status | Reference |
|---|---|---|
| Immutable generation pins, raw/derived pointers, `CoreReadSession`, logical withdrawal | **Shipped** | [ARCHITECTURE.md](ARCHITECTURE.md) |
| Parser-free chunking, centered dense + BM25F + `bounded_rrf`, content-addressed unit reuse | **Shipped** | `atlas/engine.py`, `atlas/snapshot.py` |
| ONNX singleton CPU path, lean MCP, `opened` receipts & `follow_id`, container extraction | **Shipped** | `atlas/cli.py`, `atlas/mcp_orient.py`, `atlas/extract.py` |
| Packed pre-RoPE / checkpoint KV primitives & content-addressed `KvBankStore` | **Experimental (frozen pending R26)** | `atlas/kv_reader.py` |
| Residual-only delayed reading ($r = k$), selective persistence policy, compact addressing bridge | **Active research (R26+)** | §4–§5 below |
| Multimodal cross-modal alignment & region/time pointers | **Deferred until text/code gates pass** | [GOAL.md](GOAL.md) |

Production note: eligible disk-backed snapshots use mapped views (`atlas/engine.py`, `atlas/snapshot.py`) rather than unconditional full per-generation copies, and all shipped CLI/Python interfaces follow `atlas/engine.py`, `atlas/cli.py`, and `atlas/__main__.py` (no separate `mode="fast"|"deep"` or `maintain(ops)` DSL).

## 4. Economic boundary — why universal rich checkpoints fail

For an 8B 36-layer transformer ($d = 4{,}096$, BF16) with per-source checkpoint depth $k$:

$$B_{\text{residual}} = 4096 \times 2 = 8{,}192\text{ B/token}, \qquad B_{\text{current}}(k) = 8{,}192 + 2{,}080 k + 4\text{ B/token}$$

$$B_{\text{tail}}(k) = 4{,}096 (36 - k)\text{ B/token} \quad (\text{temporary derived upper-layer BF16 source KV})$$

| Representation ($k = 18$) | Bytes / token | 5M units $\times$ 128–256 tokens |
|---|---:|---:|
| Nominal 2-byte compressed text | ~2 | 1.28–2.56 GB |
| Delayed residual $H^k$ alone | 8,192 | **5.24–10.49 TB** |
| Existing packed checkpoint ($r = 0$) | 45,636 | 29.21–58.41 TB |
| Temporary derived tail KV (serving working set) | 73,728 | Per active working set only |

Universal tokenwise BF16 residuals exceed practical storage budgets by orders of magnitude, and delayed reading still materializes a substantial temporary upper-layer KV working set at query time.

**Exact reusable prefix competitor:** Let $u$ be the fraction of source-local checkpoint computation reusable after edits, and $p$ be the fraction of source tokens covered by an ordinary exact causal prefix cache. Under simplified linear source-layer accounting ($F_{\text{checkpoint}} \approx (36 - u k) N f$ vs $F_{\text{prefix}} \approx 36 (1 - p) N f$), checkpoint recomposition beats exact prefix reuse only when:

$$p < \frac{u k}{36}$$

At $k = 18, u = 1$, a 50% shared exact prefix already matches the idealized source-layer savings (before charging write cost $W$, transfer, maintenance $M$, or kernel differences). Checkpoints therefore only have an economic lane on workloads with frequent early edits or changing source combinations over mostly unchanged observations — and only when warm read latency $T_k < T_0$ amortizes $W + M$ within realistic reuse counts $R_{\min} = \lceil (W + M) / (T_0 - T_k) \rceil$.

## 5. Active decision matrix (R26 free-form revision gate)

We freeze all new production reader backends until the two-phase free-form multi-document revision pilot resolves which bottleneck actually dominates:

| Observed outcome | Architectural decision |
|---|---|
| Mechanical, seam, cache-geometry, or grading validity fails | `INVALID_CONTROL` — repair the instrument; keep scientific conclusions open |
| Raw reference scores `< 18/20`, fails either original 2-hop world, or fails both missing-evidence controls | `RAW_INCOMPETENT` — stop delayed-reader comparisons until task/reader competence holds |
| Local delayed ($r=k$) fails while matched joint delayed ($H_{\text{joint}}^k$, $r=k$) succeeds | `LOCAL_PREPARATION_DEFICIT` — target source-conditioned cross-observation WSP reconstruction |
| Both local & joint delayed ($r=k$) fail while early-access ($r=0$) succeeds | `EARLY_QUESTION_ACCESS_REQUIRED` — test compact early-access bridge rather than deep delayed residuals |
| Neither checkpoint form preserves raw-correct crossed revisions at $k \ge 12$ | `REJECT_DEEP_FROZEN_CHECKPOINTS` — retire deep frozen checkpoint sweeps |
| Delayed reading preserves capability at $k \ge 12$ and cuts recurring prefill latency $\ge 15\%$, but loses full lifecycle cost vs exact prefix reuse | `ECONOMICALLY_REJECT_FROZEN_RECOMPOSITION` — prioritize compact addressing, position reduction, and Tier-0 discovery |
| Compact occurrence-addressing bridge matches causal accuracy at lower lifecycle cost | `PRIORITIZE_COMPACT_ADDRESSING` — design a custody-compatible compact latent codec |
| Oracle evidence succeeds while live routed `orient()` misses decisive witnesses | `ROUTING_BOTTLENECK` — prioritize candidate reach & correlated-chunk decoupling immediately |
| Delayed reading passes capability, $\ge 15\%$ recurring prefill speedup, AND beats uncached raw + exact prefix over the full revision trace | `ADVANCE_SELECTIVE_CHECKPOINTS` — build selective rich retention over compact universal $Z_i$ |

## 6. End-goal acceptance gates (working state & multimodality)

Any candidate architecture promoted toward [GOAL.md](GOAL.md) must independently clear:
1. **Fresh-process persistent working state:** After process restart and a single-source edit or withdrawal, dependent answers change causally to match the revised bytes while unrelated answers remain invariant and zero retired pointers surface.
2. **Matched-budget harness completion:** Beat blind search and iterative hybrid reseeding on grounded completion quality and total lifecycle cost under equal full downstream search budget (plus cost-parity and matched-open-count tables).
3. **Multimodal parity (post-text gate):** Admit non-text modalities only after explicit cross-modal alignment with verified region/time pointers and calibrated scores.
4. **Retirement rule:** Any mechanism that fails its preregistered control or loses end-to-end lifecycle economics is retired cleanly rather than carried forward as parallel production debt.
