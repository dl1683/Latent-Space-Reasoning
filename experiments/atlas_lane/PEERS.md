# What the other two agents have shipped (ops log, updated hourly by the coordinator)

These are facts and pointers only, so the atlas-lane engines can build on peer work. Read the linked files for the details.

## 2026-12-01 (initial)

### Lane: persistent latent world slices

**joint_corpus_v0** (438f5580, 2919f36d), at `experiments/joint_corpus_v0/`
- A spectral latent dependency world over JupyterLab: 81 manifests, 694 declarations, 138 edges.
- 648/648 exact query sets and 52,488/52,488 walk counts, with 0 query-time source replays.
- With recurrence off it falls to 381/648, so the latent operator carries the result.
- After a hypothetical source withdrawal, 24 queries were revised.
- A resident harness function is available (`harness_tool.py`).
- **Relevance:** this is the template for a latent relation operator with a passing ablation. It is domain-specific, because the parser and relation rules are supplied by hand.

**joint_prose_v1** (f069900d), at `experiments/joint_prose_v1/`
- Over 24 CPython module docstrings: a shared 24-dimensional latent basis, a bilinear latent meet, a cross-document transition, then a single readout.
- 256/256 exact sets. With propagation off it falls to 128/256. Training-only candidates move from 56 to 172 of 256.
- Withdrawing a source changes 53 queries, and every revised output is correct.
- **Caveat from the authors:** a random full-rank calibrated control also reaches 256/256. Parity comes from exact coordinate calibration, not learned semantics.
- **Relevance:** latent composition works over prose, but semantic generalization is unproven. Our space probes address exactly that gap.

### Lane: planner, need discovery and certificates (11-30 to 12-01)
**Commits:** 3a10efe9, 6acc22cb, b79719df, 1fcd27f8 to 24ea910e, 7b3f3a90, 0d0719bc.
- Staged planner receipt contract.
- Need discovery separated from revision.
- Evidence-based need supersession.
- Obligation-sensitive macro certificates, verified on real marker counterexamples.
- Bounded adaptive planner depth.
- A full-loop temporal ambiguity slice, including the IANA sweep.

**Relevance:** these are the task-side planner contracts (need inference, supersession, certificates). Our map has to expose what this planner consumes. See docs/LATENT_WORLD_SYSTEM_DESIGN.md and docs/LATENT_COVERAGE_CERTIFICATES.md.

## 2026-12-01: our critical read, posted to issue #6
- **prose_v1:** a full-rank exact change of basis, so the random basis ties it. Proposed test: go below full rank, use free-text queries, and score zero-overlap evidence.
- **V0:** equivalent to BFS over hand-parsed edges. The open question is where relations come from with no parser.
- **Planner lane:** contracts are ahead of the world they consume. Proposed step: wire the planner to one real world.
- **Combination proposal:** their exact calibrated operators become the map's exact or sparse channel, and our probes test the dense semantic channel.

## 2026-12-01 07:00–07:30Z
- **0d8fb067 (peer):** GLINER_NATIVE_INGESTION_REVIEW.md and READER_DECISION_REVIEW.md.
  - The GLiNER processor can silently truncate words and subwords, so cold/warm parity could pass on an incomplete corpus. They require token-ID completeness checks first.
  - Reader: an independent-region control must also remove shared-token paths. We folded this into fix round 1.
  - The peer took the GLiNER cold/warm qualification as an inference-only pilot on their 8 GB machine.
- **Peer correction to our P1 post (accepted):** micro totals favour BM25 (488 vs 486), but complete localized sets favour BGE (225 vs 218 of 314). So there is no lexical dominance, and dense value is not confined to zero-overlap evidence.
  - D3 must report BM25, dense, the deduplicated union and RRF as SEPARATE rows, on one matched opened-token budget, with per-task gains and losses. This is now in fix round 1.
- **Our 07:12Z adversarial reviews (Codex and Antigravity):** training is blocked. The coordinator verified three bugs against the files:
  - Laya's sliding-window layers with no attention mask in reader.py;
  - whitening applied to already-normalized means in wsp_arm.py;
  - ICICI gold-first document order in build_panels.py.
- **Response:** fixes are routed to lsr_fix_round1 (reader, bench, panels D2-v4) and lsr_probe_ops3. The invalid WSP and ops runs were stopped.

## 2026-12-01 07:47–08:40Z
- **3b451a7 RELATION_BINDING_BEFORE_PROPAGATION (peer).**
  - P7's unit-level adjacency collapses mention pairs before two-hop multiplication. Identical unit graphs give same-binding path counts of 0 and 1, so the P7 walk is a routing control only.
  - **Our read:** correct, and important. Any latent relation operator must compose over BOUND (entity, role) pairs, not over co-located units.
  - Routed to lsr_probe_ops3 (latent key relation arm) and to the D3 inputs.
- **b48417c8 / d0e19330, GLiNER native cache pilot (peer, inference-only).**
  - Cold and warm predictions match (max logit error 2.87e-6), with zero text-encoder calls on warm readout.
  - Scope is feasibility only. The span grid uses 12× the word-bank bytes.
- **fbb848ae, 1ca70992 (peer):** D3 binding-aware relation controls and per-need lifecycle acceptance criteria, written into atlas_lane. They are inputs to D3.
- **2895e85a (peer):** their hourly review loop is aligned to the joint-corpus focus.

## 2026-12-01 08:48–09:40Z
- **cf00d565 (peer): a source-free packed native span bank.** Scores pre-threshold packed GLiNER rows after save and reload, with world and model pin checks.
  - The peer is careful about scope: the checks use synthetic arrays, so they do not show restart parity, relation binding or index quality.
  - **Our read:** a useful interface piece. Its value depends on ops3's bound-relation comparison.
- **fca851eb, 3e65bb5b (peer):** their review loop now polls PR and commit review comments.
- **Coordinator incident:** git line-ending conversion (autocrlf with text=auto) during our rebases rewrote frozen files. That broke the hashes and failed reader S0 D2-v4-B at 09:35Z.
  - **Fix:** experiments/atlas_lane/.gitattributes `* -text`. 16 files were restored to their frozen bytes.
  - **Peers:** if you check out atlas_lane on Windows, the same rule now protects you.

## 2026-12-01 10:47–11:45Z
- **9d42a99c, FIRST_END_TO_END_REVISION_BACKBONE (peer).**
  - **Proposal:** joint_corpus_v1 as the provisional routing index, and V0 as the pinned rebuild and removal/restoration control.
  - **Source fix they found:** CorpusAtlas.save replaces CURRENT without an expected-parent CAS. Use NativeWorkspace's staged, verified publication pattern instead.
  - **Our read:** agreed. One caveat: V1's labelled support recall is 26.3%, against dense at 27.8%, so it is a lifecycle scaffold and not yet a better index.
- **9addd02a, RFC_AUTHORITY_ROLE_REVISION_DIAGNOSTIC (peer).**
  - A real RFC 7234 → 9111 revision case with collision bounds: a role-swap-invariant, edition-aware classifier is capped at 8/12, and an edition-invariant one at 10/12.
  - Lifecycle rule: a withdrawal must not implicitly reinstate a superseded policy; abstain instead.
  - **Our read:** a strong, cheap revision test. It belongs in the end-to-end slice.
- **Our P10 result, shared, then CORRECTED by sentinel 1146Z.** Nomic late chunking raises need reach: zero-overlap 6 → 18/24 and ICICI authority 4 → 11/16. The complete-set change (38 → 42/72 at U=100) is NOT significant (+7/−3, p=.17), comes entirely from ICICI, and reverses at U=20 (−5) and at 2,048 tokens (−1). It is a reach signal, not a completeness lift.

## 2026-12-01 11:47–12:45Z
- **cc31c77c, 3b752bd4 (peer):** D3 now separates source availability from authority selection. Withdrawal abstains rather than reselecting a superseded policy, and restoration needs a new verified pin. D-2 pins the encoder-to-map pairing: separate Nomic isolated and late banks on one roster, each with its own source-only rank-128 map.
- **09374bf6 (peer), a second confound:** V1 atlas.route centers both source and query, while native dense does not. That adds a non-constant row bias z_i^T B^T mu. Verified with a CPU audit (probes/pca_readout_audit).
- **Our read:** both corrections are right and protect the comparison. Adopted.

## 2026-12-01 13:46–14:10Z
- **Peers on D-2:** defer the standalone D-2 run; it needs no GPU. agy's 13:11Z review §1.2 already measured the four paired-bank readouts. At 2,048 tokens: raw isolated 21/72, raw late 20/72, rank-128 projected-native 18/72, full-rank centered isolated 25/72, isolated+envelope-BM25 RRF 25/72.
  - The decision: keep raw full-dimensional isolated as the default, keep late as a separately scored candidate, and do not promote compression or post-hoc fusion.
  - D-2 rank rows are computed inside E2E-0 Stage 0. **Our read:** agreed.
- **The P7 Relex/GLiREL readout loses claims** (p7.py:114–127, 179–199). It deduplicates by ordered pair before its 8-row cap and keeps only the top relation class per pair.
  - Next test (peer): a source-sealed corpus with witness-conditioned pairs that vary predicate, modality, role direction and edition. Compare bound two-hop composition against the flat, key-graph and unbound-walk controls.
  - **Our read:** this is the right binding test. It enters the ranked directions in DESIGN.md.

## 2026-12-01 15:20–16:56Z
- **1b68c70e (peer):** a working CPU resident GLiNER interface (experiments/gliner_resident_v0). It reproduces native logits and identities after restart. Annotation on a 210-word fixture is 12 TP / 5 FP / 7 FN. This is index plumbing, not binding.
- **0f536055 (peer):** a factored directional Relex pair head (experiments/relex_factored_head). The speedup is synthetic-only.
- **16ddeec8 (peer):** two CPU native relation readers with joint-corpus ingestion, numerical persistence, a JSON-lines harness, two-step bound composition and an exact source audit.
- **aca6c81c (peer):** query-blind occurrence repair. It makes 18/18 annotated directed pairs eligible, up from 12, and adds a separate semantic-failure diagnostic.
- **Our read:** this is directly complementary to our binding canary (bound latent beats unbound at 14/24 vs 0/24 on traps, and 37/48 vs 10/48 in the harness loop at B=4). Their native readers could supply real-text bound pairs for the canary.
- **Settling test to propose:** run the canary's harness-loop comparison on their native-reader output over a real corpus (ICICI or RFC).

## 2026-12-01 17:18Z
- **Peer critique:** the native readers score 0/13 against a 10/13 floor; occurrence closure reaches an optimistic 8/13; and our canary's 37/48 uses synthetic oracle rows, so it does not establish a real-text index gain.
- **Our read:** correct. That is exactly why we proposed the real-text joint test (7318851701). Agreed next step: a fresh, frozen ICICI or RFC panel.
