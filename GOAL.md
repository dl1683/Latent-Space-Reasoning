# Goal

## The One Mission

Build **Latent Atlas** — a **consumer-hardware, multimodal, self-maintaining, self-evolving latent map exposed over MCP** that **any agent harness** (Claude Code, OpenCode, Codex, Cursor, or any MCP client) can attach to any folder or corpus to:

1. **Navigate any corpus as an infinite-context latent map** instead of starting blind and re-reading files from scratch every session.
2. **Work natively across modalities** — code, text, PDFs/DOCX, **images, diagrams/charts, audio, and video** — with exact, verified, dumb source pointers `(source_id, span / page / region / time_range, sha256, epoch_id)` so the calling agent always verifies verbatim source evidence.
3. **Continuously self-maintain and self-evolve** — an always-awake, low-duty background map that watches for changes, repairs itself incrementally, uses quiet time to deepen cross-source structure, and maintains typed decaying usage/evidence/conflict traces (reinforcing what helps, decaying what goes stale, and surfacing **contradictions, supersessions, changes, and open gaps** automatically without manual babysitting).
4. **Run on normal consumer hardware** — everyday laptops and PCs (standard laptop CPU and modest RAM, with optional tiny local accelerators). It must **never** require a large local LLM (`8B+`) or high-end workstation GPU.

## Explicit Non-Goals (Out of Scope Right Now)

- **No standalone large local model / KV-cache reasoning research right now.** Building or modifying an `8B+` standalone neural reader or GPU KV-cache memory system is explicitly out of scope. All effort goes into making the **consumer-hardware Latent Atlas MCP** genuinely useful, multimodal, self-maintaining, and unbeatable in real agent workflows.
- **No cloud model calls inside Atlas itself.** Indexing, maintenance, background consolidation, and MCP orientation run locally on consumer hardware. (Only the calling agent harness uses its own model provider.)
- **No brittle domain schemas or fragile custom parsers.** Keep the core simple, domain-agnostic, and aligned with the Bitter Lesson: invest in clean measurement, exact custody, multimodal perception, and self-updating latent/stigmergic structure that stays valuable as calling models get stronger.

## How We Judge Success

Every major capability must be proved honestly on **real agent harnesses** — across both frontier models (**Claude Code**, **Codex**) and weaker/free-model harnesses (**OpenCode**) — over real codebases, document/PDF/financial libraries, and multimodal corpora:

1. **Higher intelligence per dollar:** At matched task budgets, **Agent + Latent Atlas MCP** must either **match or beat blind search at lower total token/dollar cost**, OR **solve tasks blind search fails on** (especially contradiction checking across changing files, zero-word-overlap cross-document links, and multimodal content invisible to text `grep`).
2. **Contradiction & change mastery:** When sources disagree, supersede each other, or are edited/withdrawn across sessions, Atlas surfaces the exact conflict and provenance cleanly with zero stale ghost claims.
3. **Self-maintaining lifecycle:** Adding, editing, or deleting files updates the map incrementally and cheaply in the background; quiet-time consolidation and stigmergic trace updates improve future queries without bloating disk or RAM on a consumer laptop.
4. **Zero-friction consumer UX:** One-line install / one-command startup (`atlas`), automatic harness pickup over stdio or loopback MCP, clear error messages, and clean packaging.

## Operating Rules

- **Keep it simple and unified:** One clean architecture in one folder (`atlas/`). Delete dead complexity; never build fragile monoliths.
- **Honest science:** Every change names the user/agent capability it improves, the simplest control it must beat (blind search / plain `grep` + rolling notes + diff), and what would falsify it.
- **Custody & hygiene:** Keep private data (`data_local/`, `internal/`, `assets/`, sealed evaluators) out of Git. Never expose sealed answer keys or test splits. Commit explicit paths only.
