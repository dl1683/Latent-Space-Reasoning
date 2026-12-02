# Owner ideas: design inputs every derivation, probe and design review must consider

## 2026-12-01: cheap open-weight extractors and decision models to build the latent world, and to read it

1. **Building relations from raw text, with no hand-written parser: GLiNER-family models.** This answers the open question of where relations come from when no parser exists.
   - **Models:** GLiNER (zero-shot named-entity recognition), GLiREL (zero-shot relation classification, NAACL 2025, arXiv 2501.03172), and GLiNER-Relex (joint entity and relation extraction, arXiv 2605.10108).
   - **Why they fit:** they are cheap encoders that run fast on a GPU over a whole corpus.
   - **Latent-rule reading:** use their entity-span and relation EMBEDDINGS as the latent relation operator and as the sparse key channel. Do not use their string labels as a symbolic graph.
2. **Open-weight decision models such as Laya** (ConvAI Innovations, September 2026, Apache 2.0; ModernBERT-large 421M, 512 context; a multilingual 322M and a typed-decisions 421M variant with 1k context).
   - **What they do:** return calibrated probabilities for typed choices in about 33 ms each.
   - **The owner's idea:** use one as the fast "should I evaluate this?" decider over the map. Ideally the decider ingests the latent index itself and decides which regions or units a task needs.
   - **Caveat on its own model card:** "a fast base to specialise, not a zero-shot decision engine". Its context is 512–1k tokens, so a whole index cannot fit as text. The latent-native version would need the index in as soft tokens (xRAG-style projected embeddings), which needs training and is GATED.
   - **A calibrated decider** might also give recall-safe skipping, via conformal thresholds over region decisions.

## 2026-12-01, later: THE LEAD IDEA, the Atlas Reader
- **The idea.** A decision model (Laya, built on a ModernBERT encoder) works ONLY in embedding space:
  - there is no text input for the corpus;
  - the ENTIRE latent atlas goes in at once, as soft tokens (region codes, projected into the model's input space), together with the task;
  - the model's head marks which regions or units are most useful, and so decides what to open.
- **Why it suits this design.**
  - Bidirectional attention across all region tokens means the model reasons over the whole atlas jointly, in latent space.
  - A per-token head scores every region in one forward pass.
- **The owner accepts some performance drop**, as long as it is clean and works well.
- **Training bars are relaxed (owner):** small, fast training runs are allowed to move quickly. See DESIGN_PROGRAM.md for the gate.

## 2026-12-01: apply WEIGHT-SPACE PROGRAMMING (WSP) here too (owner)
**The method** is the one from Sutra (moonshot-sutra/astra/lm/wsp/README.md; "Sparks of Weight-Space Programming"):
- reason about the exact function of each operator;
- construct the weights in closed form, or graft them from donors, instead of SGD;
- name which donor tensors map to which component, and by what exact transformation (copy, slice, closed-form ridge or SVD, or compilation).

**For the Atlas Reader, the WSP arm comes BEFORE any SGD arm:**
- **Projector, from atlas space to the encoder's input-embedding space:**
  - encode the same passages with the atlas encoder AND through ModernBERT/Laya;
  - fit a closed-form ridge or Procrustes map from atlas vectors to the encoder input vector (for example the mean of its token input embeddings) that best reproduces the encoder's own representation of that text;
  - zero SGD.
- **Usefulness head:**
  - first, reuse Laya's own typed-decision head on soft tokens;
  - otherwise, a closed-form ridge or LDA head on encoder hidden states, fitted on labelled TRAIN-split tasks.
- **Graded tests:**
  - **fidelity:** does a soft token behave like its text? Compare hidden-state agreement against the text-input run;
  - **SMOKE recall:** compare against the cosine control.
- **Run BOTH arms (owner, 2026-12-01 later):** the WSP arm AND a trained (SGD) arm, in parallel, so each can be compared with the other and they can be combined (for example a WSP-initialized projector fine-tuned by SGD). Training still needs the full adversarial review rounds.

**Elsewhere:** relation operators and the corpus metric are already closed-form fits. Keep them that way unless a probe shows SGD is needed.

## 2026-12-01, ~09:50 EST: "it just needs to WORK"; the harness carries the load (owner)
- **The bar.** The system does not have to be good out of the box or perfect in one shot. It has to work.
- **The harness carries the load.** It can call the latent system MANY times, in many ways:
  - several reformulations and interpretations of the task;
  - follow-up queries after reading evidence (multi-step need formation);
  - asking for different regions, conflicts or alternative readings.
- **Evaluate the harness+atlas LOOP on the final grounded answer,** not single-shot ranker recall at one budget. Single-measurement kill bars on one-shot retrieval are the wrong gate for this system.
- **For E2E-0:** let the agent issue multiple atlas calls (multiple interpretations, iterative follow-ups) within a total budget. Report the answer quality per arm. The flat-search arm gets the same multi-call freedom, so the comparison stays fair.
- **For the reader and other components:** judge them by whether they help the loop, for example by surfacing a different useful interpretation or a missed region. A component can be weak alone and still useful when called repeatedly.

## 2026-12-01 ~10:15 EST: keep the multi-query idea SIMPLE (owner)
- The atlas returns natural-language output to the harness.
- The harness queries it 3–4 times, or with 3–4 alternative phrasings, to get multiple interpretations, then reconciles them.
- That is all. No separate interpretation component, no latent-direction generation for this. Do not overcomplicate the build.

## 2026-12-01 ~10:20 EST: the core advantage (owner)
- The atlas gives the harness a big approximation of what knowledge the corpus contains and how it is organized.
- After 3–4 atlas queries the harness KNOWS WHAT TO SEARCH FOR, so it is not searching blind. That is why it grounds better.
- The test is SEARCH-ONLY (blind) against ATLAS-THEN-SEARCH: the same search tools, the same budget, and the final answers graded.

## 2026-12-01 ~10:25 EST (owner)
- **No no-corpus arm.** It is known to be poor for our use cases. The comparison is search-only against atlas-then-search.
- **Fallback, later:** a small efficient model can be the interpretation agent that turns the latent atlas into the natural-language map, if the system does not work immediately. Candidates: the Sutra small donors, the Laya encoder.

## 2026-12-01 ~12:50 EST: what "focus only on the atlas" means (owner)
- Everything that is BUILT should be the atlas itself. No side pieces that do not contribute to it.
- Build the whole atlas at once, evaluate it all together, then test it. Iterate non-stop.
- **The evaluation task builders stay ON** (DolphinBench, the golden ant-irys tasks, ICICI, code). They evaluate the harness+atlas.
- **Grade with the Antigravity hydrogen model.**

## 2026-12-01 ~15:40 EST (owner)
"We can use weight space programming and training etc. to constantly improve the map really strongly."

**So the atlas loop gains a MAP-IMPROVEMENT engine (A/atlas/learn/):**
- Each iteration's logs (map shown → queries → cited evidence → grade) supervise the map.
- **WSP:** closed-form region and term scorers, refit after every iteration.
- **Training:** distilled interpreter, encoder adapter, and WSP-initialised training. These run after the adversarial review rounds, at most 1 GPU-h per run.

## 2026-12-01 ~17:55 EST (owner)
The atlas gives the SHAPE of a valuable answer: about 3 in 4 atlas-arm answers score 7+/10, and the weak ones cluster on ICICI current-vs-withdrawn authority. The focus is now SCALING and IMPROVING PERFORMANCE until it is clearly valuable:
- map quality and training;
- the authority weak spot;
- larger and more varied corpora and task sets.

## 2026-12-01 ~18:00 EST (owner)
- **Accept weaknesses and work around them.** For example, the system is not great at "which rule currently applies", so the map FLAGS it ("uncertain; verify") and routes it to verification, instead of us forcing a fix.
- **Train more and better: SPECIALISE.** A decision model (Laya) or a small LLM reads the map index (the latent region records) and makes the map decisions (useful regions, authority flag, search terms). WSP first, then SGD after the reviews. Work is in A/atlas/learn/decider/.

## 2026-12-01 ~18:10 EST (owner): CO-EVOLVE THE READER AND THE LATENT STATE, OFFLINE. No large cloud model at serve time.
- A large cloud model reading the map defeats the point of the system.
- The k-means latent hierarchy is not that useful.
- **Co-evolve** a LEARNED latent corpus state and a small LOCAL reader that consumes it directly. Train them together offline, using self-supervised corpus objectives plus the loop logs, with the cloud maps used only as an offline distillation teacher.
- WSP-init first; SGD after clean reviews.
- Work is in A/coevolve/.

## 2026-12-01 ~20:15 EST (owner): NO cloud model may read the latent map
"Stop using the cloud model as a reader for the latent space map. There is no point: if I can do that, why would I not just run it normally?"
- The map is produced LOCALLY from the latent state: deterministic rendering of the region records, or a small local model.
- The cloud model may be used at most as an OFFLINE teacher for training the local reader, never at serve time.
- Hydrogen GRADING is unaffected (it is evaluation, not the system).
