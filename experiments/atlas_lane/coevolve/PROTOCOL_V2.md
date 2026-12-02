# Zero-SGD Co-Evolution V2 Checkpoint Protocol

**Amendment to frozen `PROTOCOL.md` (v1 freeze `0f3d52c7...` preserved untouched).**

## Claim, Confounds, and Controls
The claim is that a direction-sensitive, identity-preserving, occurrence-bound latent corpus state (`StateV2`: packed `int4` direct keys + `int8` asymmetric outgoing/incoming role codes `z_out`/`z_in` + bounded 4-channel directed CSR transitions + 6-dim authority witness features) paired with an asymmetric query-to-evidence residual-need transport reader (`WeightsV2`, `LocalReaderV2`) breaks v1's structural ceilings at zero SGD:
1. Preserves occurrence identity (`self > wrong >= 80%` and `self > corpus_mean >= 80%`) directly inside learned `z_out` and `z_in` without relying on frozen `units @ query` (`A/reader/FIX_ROUND2.md`).
2. Breaks direction blindness (`left <-> right` and `source <-> target` strictly nonzero) and v1's `+/-0.15 * tanh` reachability envelope (`A/derivations/coevolve_score_envelope.py`) via equal-width deduplicated metered union of direct and focal-conditioned residual-need transport slots.
3. Recovers decisive evidence on the 72-task adjudicated D2-v4 Reader SMOKE panel across both `U = 100` unique opens and `2,048` delivered tokens while staying `<= 4.00 GB` projected at full `4.73M`-unit `icici_full` scale.

The simplest confounds are: (a) unprogrammed uniform edge propagation without learned residual-need/binding, (b) exact lexical key joins without latent transport, (c) topic-level reshuffling or isolated-unit bias, and (d) fit/evaluation leakage. We evaluate nine explicit comparators alongside `local_wsp_v2`: `flat_dense`, `flat_dense_q4` (quantization parity), `bm25`, `dense_bm25_union`, `dense_bm25_rrf`, `plain_directed_graph` (unprogrammed `R=I`, uniform positive weights), `exact_key_join` (same lexical edges, zero latent bridges, unlearned transport), `pure_latent_transport` (zero lexical bridges, centered latent transport), and `wrong_binding` (non-degenerate cross-document derangement of both role states and directed edge targets).

## Fit Inputs and Leakage Guard
Fit strictly on NON-SMOKE sources pinned in `SOURCE_GROUP_MANIFEST.json`:
- `loong_paper` (12,120 source-internal spans across 24 papers; zero Loong questions used as targets);
- `family_train_v2` (51 independently adjudicated MuSiQue TRAIN 2-hop tasks + verified distractors with real asymmetric Nomic `search_query:` and `search_document:` vectors, pre-filtered via `filter_fit_worlds_against_eval` dropping any unit with 12-gram/shingle/title/origin/version overlap against SMOKE, then verified to `0` overlaps across every axis by `audit_fit_against_eval`).

No SMOKE questions, SMOKE labels, loop logs, teacher maps, or `confirm`/`holdout`/`sealed` paths enter the fit. `fit_wsp_v2` enforces a mandatory B1 positivity assertion on audited within-task feature margins and non-negative primary rank weights.

## Gates and Decision Rule
Score the pre-existing 72-task adjudicated Reader SMOKE (`dolphin_alex`, `musique_eval80`, `icici_rehearsal`; 182 adjudicated obligations, 10 unresolved retained in denominator) plus the `FIX_ROUND2.md` identity gate and the fixed-focal RFC 7234->9111 causal endpoint-swap / role-swap / withdrawal non-revival / restoration / irrelevant-edit audit.
Passing requires ALL of:
1. `identity_bar_80pct`: `z_out` and `z_in` pass `self > wrong >= 80%` and `self > mean >= 80%` on all three SMOKE corpora;
2. `causal_endpoint_intervention`: 8/8 fixed-focal swap/withdrawal/restoration/irrelevant-edit checks pass;
3. `complete_at_100_beats_flat`: strict increase over best flat arm (`38/72`) at `U = 100`;
4. `complete_at_2048tok_beats_or_ties_flat`: `>=` best flat arm (`24/72` RRF) at `2,048` delivered tokens;
5. `hits_at_100_non_decreasing`: pooled `hits@100 >= flat_dense` (`115/182`);
6. `beats_wrong_binding_100`: strictly beats `wrong_binding` at `U = 100` (complete or hits);
7. `zero_overlap_at_100` and `icici_authority_at_100` `>=` best flat arm;
8. `icici_4_73m_under_4gb`: projected 4.73M-unit ICICI numeric footprint `<= 4.00 GB`.

SMOKE is a repeatedly inspected development screen (not a promotion certificate). Zero GPU seconds, zero optimizer updates, and zero SGD tokens are permitted in this run.

## Runtime Contract
CPU-only, 4 threads (`OMP/MKL/OPENBLAS/NUMEXPR = 4`), shared Astra CPU lock (`reap_stale=False`, portable fallback on peer hosts), below-normal priority on Windows, declared peak 6 GB, RAM admission `<= 50 GB`, self-only guard `57.5 GB`. Output receipts (`smoke-v2-<freeze_sha>.json`, `wsp-v2-<freeze_sha>.npz`) are write-once in `C:/Users/devan/lsr_atlas_data/coevolve/`.
