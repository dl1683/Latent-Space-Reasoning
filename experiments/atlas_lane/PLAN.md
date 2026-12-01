# Atlas lane: a whole-corpus latent map that guides a harness (coordinator lane, started 2026-12-01)

**Historical plan.** The later [design program](DESIGN_PROGRAM.md) supersedes
the build order below: full system construction waits for D5, internal controls
run continuously, and the Atlas Reader is a separate fast-track design probe.
Its training still requires the independent adversarial review rounds and
budget limits in that program. Retain this file as context, not launch authority.

**The owner's framing (2026-12-01):**
- The latent system does not have to do everything. It works WITH a harness (an agent).
- The easiest useful thing: ingest the ENTIRE corpus, even as a high-level approximation, so the harness can (a) skip the irrelevant and (b) find relevant evidence that brute-force search misses, including evidence that does not share the task's words.
- **The proof that matters:** it leads the harness to (nearly) EVERYTHING relevant. More investment then refines the embedding.
- **Token savings are a bonus,** especially output tokens: fewer plan, query, summary and re-plan cycles.
- **Text first.** The lane works with the other agents on this branch (issue #6). This lane takes the compute-heavy, benchmark-scale work: an RTX 5090 laptop GPU with 24 GB VRAM and 64 GB RAM.

## Lessons carried over from the Sutra exploration (moonshot-sutra, astra/aof and astra/aof2)
- **Pretrained sentence codecs carry meaning faithfully at zero SGD:** SONAR round-trip at 0.97 semantic fidelity, with roles preserved 7/8.
- **Gist compresses but exact particulars do not:** closed-form fast weights recalled 0/18 planted facts. So the map holds the gist and POINTERS to exact text; the harness reads the exact text.
- **Relevance-selected exact reads match full memory** at bounded cost.
- **Process:** independent first-principles derivations, then frozen kill tests, then diagnose-and-fix on every failure, then one synthesis. Adversarial reviews run every 3 hours.

## Benchmark suite: quality is the floor, and recall of relevant evidence is the headline
| Set | Corpus | Answers and evidence labels |
|---|---|---|
| DolphinBench (C:/Users/devan/Projects/benchmarks/dolphinbench) | 3 synthetic users, about 500K tokens each | 600 tests; load_bearing_facts mapped to source sessions (exact recall) |
| Loong (agent-bench/benchmarks/data/loong) | about 1,340 financial, legal and paper documents | gold answers; every document required |
| ant-irys ad-hoc 30 (ant-irys/results/smoke_v3/ad_hoc) | Datadog, ServiceNow, Gemini CLI, Latent Space, MapU, Animations | 3 repo tasks have gold_standard.md; the rest are graded for expert-quality answers |
| ICICI corpus (icici-demo-corpus) | about 18K regulation and policy documents | about 31 questions naming the required documents, including supersession traps |
| Codebases (3–4 local repos) | whole repos | exact truth from definitions, uses and dependencies |
| Planted long-context chains | built from the corpora above | known scattered and indirect evidence chains |

**Grading:**
- recall of the labelled evidence, split into "found by strong search too" against "found only through the map";
- answer quality: imprecise tasks are graded REFERENCE-FREE for grounded, expert-quality answers (owner rule: no need for identical answers);
- input and output tokens counted separately, plus local build compute.

**Baselines:** the same harness and budget with strong BM25+dense search, and with an iterative RAG agent.

## Historical steps (superseded by DESIGN_PROGRAM.md)
1. Build the full system end to end (codex-full, lsr_build): ingest the whole corpus, build the map, expose harness tools, run an agent loop, and work on at least three real corpora.
2. A design sprint: independent derivations of the simplest useful whole-corpus map (codex, agy, opus and the coordinator).
3. Build the smallest map that can fail, using a pretrained encoder plus whole-corpus structure (themes, bridges, conflicts, neighbours) plus "where to look next" guidance for the harness.
4. Hill-climb on recall. Every failure gets a diagnosis and a fix.

5. Only after the system works well: run the baselines (BM25+dense, iterative RAG) at equal budget, and measure recall and tokens against them.

## HARD REQUIREMENT (owner, 2026-12-01)
"Whatever persistent stuff we built has to be in the latent representation; otherwise it's just a context map."
- The world is a persistent latent STATE plus latent OPERATORS: region codes, a relation operator with multi-hop powers, bridge and conflict directions, document fingerprints.
- Queries are latent computations. Text appears only at the final readout, through exact source pointers.
- Revisions are latent updates.
- Non-latent parts (the exact-text readout store) are labelled as scaffolding.
- Every claim must survive a latent-ablation test, the way joint_corpus_v0 dropped to 381/648 with recurrence off.
