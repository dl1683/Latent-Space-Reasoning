# Cue-only crossover red team and verified-source capability boundary — 2026-11-30

Classification: mission-directed evaluation design (primary), necessary component foundation for edge economics (secondary). Base e3e04349aeea373ab9768dc32c06b47c760df021. No registered, held, closed-line or model experiment was executed. No private grader material accessed.

## Feedback and decision

Since 5cd786f the branch is 11 commits ahead: corpus root metadata preflight and digest recheck, cost note, staged integration path, twin-world design, aliases, nested pair accounting, counterbalancing and cue-only audit. Accept the design direction and the explicit limits. The main engine accepted the earlier source-open audit (7290249382), requested a capability red team, then requested wrapper/crossover and nuisance-pipeline review (7290591644, 7290737256, 7291266200, 7291355352). The latest design already includes crossed families, mapping-invariant summaries and a held-out-family nuisance predictor. This note adds a falsifiable audit contract rather than repeating those recommendations. No PR open; the historical PRs 2–5 were closed and their review lists/thread lists empty; no recent live PR discussion identified. Direct commit-comment collections for 5cd786f and e3e04349 empty; repository-wide comment endpoint unavailable in this connector, so no claim of exhaustive older commit-comment coverage. Upstream 177 tests predate the preflight changes; not rerun here.

**Decision:** separate provenance/evidence-bearing observations from nuisance observations at the producer, before any held data or outcomes. Require a counterfactual noninterference check for the latter in addition to an empirical predictor. Do not remove legitimate source-derived semantic evidence to make an artificial benchmark. A scope summary that actually conveys a learned relation is evidence, not nuisance; give matched arms equivalent evidence rights, charge its production, and require provenance. No task-aware filtering of candidates. No change to Gate 4 or authorization to run it.

## 1. The strongest remaining loopholes

* Joint leakage: equal marginal distributions of task templates, renderer, counts, and metadata do not imply equality of their joint distribution conditional on the mapping. A summary generator can emit a coverage count parity linked to a rendering cue. Even unseen families do not fix a stable joint artifact. This is a counterexample to interpreting a chance-level *marginal* audit as safety, not an allegation that the current implementation leaks.
* Adaptive leakage: the initial prompt may be invariant while allowed token sets, candidate cardinalities/order, empty results, truncation, refusal strings, retry paths, resource counters, opaque ID derivation, cache-hit behavior, or response length disclose a mapping at a later action. Include only channels actually exposed to the policy; retain raw host ledgers separately. Existing task_episode.py exposes structured state and tool receipts; the Gate 3 red-team already identified constrained decoding and task-derived source IDs. Audit the complete model-visible channel, not just prose.
* Pipeline leakage: hold source-authored fact changes separate from rendering variants, source ordering, chunking, tokenization, summary lengths/coverage, public hashes, and handle allocation. A full source hash can be a fingerprint, even without semantic inversion; do not use it as a public alias. Require a provenance record for summary production (input allowlist, generator/version/config, RNG independence, source pin, transform, charge). Explicitly classify every field as semantic evidence, nuisance or hidden host-only bookkeeping. A semantic field cannot be passed to a nuisance-only predictor and then interpreted as forbidden leakage. Conversely, a field labeled nuisance must not contain a semantic answer hint.
* A generic fixed interpreter can parse the changed mapping at task time, answer both twins, and pass a weak ablation if only its cached result is removed. Thus answer flips plus ablation are not evidence of native operation discovery. The matched fixed-operation and exact incremental controls must have equal expressive rule inventory or a documented capacity difference, equal planner and source/cache rights, equal opportunity for query-blind materialization/factoring and actual costs. A separate late task requiring reuse across independently selected tasks and corrections tests whether the learned substrate earns its maintenance cost. If a fixed interpreter matches quality and cost, no latent-specific advantage. Do not deprive it of legitimate computations to create a win.

## 2. Exact audit contract, proposed development/addendum only

Let Y in {0,1} denote mapping orientation, R independently sampled nuisance seed, F held-out source family, T fixed question template. Let N(y,r,f,t) be the complete nuisance-only observable transcript on a fixed legal probe policy (including schema/token masks and errors), with semantic observations redacted by a mapping-independent transform. Keep permitted evidence E separate; freeze probes or make them functions solely of preceding nuisance observations. Comparing full transcripts after evidence-dependent actions confounds the audit. For identical F,T,R, require N(0,R,F,T)=N(1,R,F,T), after a predeclared canonicalization of truly arbitrary handles (also inspect raw visible handles; do not erase a potential leak from the statistical audit). A shared seed is an audit coupling, not a change to independently randomized full-evidence episodes. When exact equality is feasible it implies no mapping information in N for that generator and those probes; it does not establish absence of untested semantic leakage, side channels or policy-dependent interactions. If exact equality fails, inspect the first differing field; classify as allowed evidence or eliminate nuisance dependence before proceeding. For randomized outputs compare distributions, not just single seeds. Do not select the probe or canonicalization after held outcomes.

For a uniform binary Y on a finite nuisance alphabet, Bayes accuracy is (1+TV(P(N|Y=0),P(N|Y=1)))/2, because sum_n max(P0(n),P1(n))/2 = (2+sum_n |P0-P1|)/4. Exact enumeration is useful for small public development generators. Empirical frequency estimates on high-dimensional sparse transcripts are not reliable generalization estimates; train joint nonlinear and simple predictors on development families, freeze before scoring, never fit on held rows. Compare with constant-label, randomized and renderer-only predictors. Group by original source lineage/family and independent world stream, not rendered variant, pin or twin. Use per-stream accuracy averaged over all balanced orientation cases and report macro mean, worst family, coverage, per-family counts and prediction calibration. Count refusals explicitly; for binary nuisance prediction require a forced orientation (no abstention advantage). Chance for per-episode forced binary accuracy is 1/2 under balanced random assignment; a both-correct twin score has no universal 1/4 null (a predictor told they are opposite can guess the orientation and get both right with probability 1/2). If nuisance transcripts are exactly equal, a deterministic episode-local predictor cannot get both orientations right. Do not allow access to pair position or the other twin in an episode.

A non-significant leak test is not a pass. Freeze a practically relevant leakage margin delta and require an upper confidence bound on nuisance accuracy below 1/2+delta, or label inconclusive. For independent stream scores in [0,1], a distribution-free one-sided 1-alpha upper bound is mean+sqrt(log(1/alpha)/(2n)), capped at 1; at n=24, alpha=.05 the half-width is about .250, too weak to certify small leakage. This is a conservative planning bound, not a required sample size or alteration of the held gate. Use a preregistered randomization test preserving assignment blocks for evidence of leakage, cluster-level intervals and power for equivalence; account for multiple predictors (or freeze one ensemble). Do not shuffle labels independently across correlated twins or revisions. Report full-evidence operation/citation flip and nuisance-swap invariance separately. The finite design and any extension remain outside the frozen Gate 4 denominator.

### Minimum producer and capability falsifier

On a public synthetic producer, freeze a versioned field schema and fixed legal probe tape before task disclosure. Include one deliberately mixed serialized value and a pair of same-seed worlds with opposite source mappings. The producer must reject the mixed field or split it into provenance-bearing evidence `E` and mapping-invariant nuisance `N`; if it cannot separate them, treat the whole value as `E` and report nuisance completeness as inconclusive. For every paired mapping flip, require equality of the serialized `N` transcript, including masks, candidate counts/order, errors, aliases, truncations, retries, and cache-visible responses. The full-evidence result should follow the source mapping, while nuisance swaps should not change the selected operation or citation. Any unclassified or mapping-dependent `N` field fails this bounded audit.

Mint a `VerifiedBytesCapability` only after the trusted opener verifies bytes for an immutable artifact ID/version, content digest, verifier, UTF-8 policy, and offset-index schema. Inject a caller-constructed map, wrong artifact identity/version/digest, changed policy, and a capability from another process; each case must refuse or take the full hash/UTF-8-validation path before span checks. Then reference the same artifact from two distinct root manifests. Each successful root open must issue a separate `WorldMembership` scoped to its full `WorldPin` and `WorldOpenReceipt`; require refusal for absent, forged, stale, or cross-root membership, and confirm that the byte capability by itself cannot expose bytes. Reuse the verified byte object only when artifact ID/version, digest, and policy match; equal content under a different artifact identity does not qualify. Preserve bounds, character-to-byte mapping, span digest, and fragment decoding. Report one-time byte verification separately from per-root lineage and membership work. This preflight is not model-task, Gate 4, or latent-benefit evidence; Gate 3 must repeat the reuse/refusal boundary inside the query-blind late-task revision/withdrawal pilot against the matched incremental and text controls.

### Executed standalone counterexample

12 constructed families; 6 development and 6 disjoint test families, crossing two task templates, two renderings, two orientations and two independent seeds. Every individual nuisance is balanced; a summary parity is Y XOR seed. Simple categorical majority predictor trained on development and evaluated on 96 test episodes: every individual field 48/96; joint predictor 96/96. Exact finite test-panel Bayes accuracy 48/96 with the parity removed and 96/96 with it included. This is a deliberately constructed mathematical attack, not a real planner or held result.

## 3. Capability review: verification-once must eliminate decoding replay too

Static audit at the base: verified_source_tool.py _from_content checks key sets and exact bytes type, not content digest; it copies into MappingProxyType. This protects that map from ordinary mutation but is not a proof of verification, and object attributes can be rebound. Current verify still hashes entire data and, for character-bound pointers, decodes the ENTIRE UTF-8 source and re-encodes two prefixes on every span. frozen_root_prototype.py already validates SHA-256 and UTF-8 at initial read. task_evidence.py TaskWorld builds BM25 in __init__, including source IDs in searchable text. These are not claims of a security exploit: current checks are intentional, and the proposed capability is not implemented.

Accept two separate process-local records rather than one overloaded capability. First define a versioned canonical `SourceLineageReceipt` with an immutable root-publication ID/generation and parent `WorldPin` (or a separately defined acyclic root-context commitment), source-artifact identity/version/content digest, source-head seal, checkpoint identity/version/artifact digest and state seal, and ordered suffix entries (each immutable artifact ID in a declared store namespace, version/content digest, and parent/result seals), ending at the declared source head. These checkpoint/suffix entries describe source lineage, not latent-model state or task-selected operations. If the final root manifest commits to this receipt, it must not include its own final digest in the receipt; the final manifest and `WorldOpenReceipt` bind the receipt to the complete child-publication set. Domain-separate and canonically encode the receipt digest; the trusted opener issues it only after resolving and verifying that exact chain.

`VerifiedBytesCapability` proves only that private immutable bytes for one immutable artifact ID/version and content digest passed a particular verifier, UTF-8 policy, and offset-index schema. Key it by all of those fields, never by digest alone. It grants no access by itself. Each root open must verify that its source lineage names the exact artifact and issue a separate `WorldMembership` scoped to the complete `WorldPin` and `WorldOpenReceipt`; only that membership may expose bytes through `WorldView`. Reuse the verified byte object across roots only when artifact identity/version/digest and policy match. A task-level operation/apply receipt separately binds the full `WorldPin`, operation version, task need, and witnesses. Keep model/plugin code outside this trusted service boundary: Python private attributes are not security against hostile code in the same interpreter.

Never skip hashing for `_from_content(versions, content)` by type/flag alone; reject forged capabilities or memberships, wrong artifact bindings, stale root membership, changed policy, and process restart. Keep an ordinary untrusted-map path with full checks. Replacing a file after verified bytes were retained does not change those immutable bytes. Do not infer lineage from equal hashes. Preserve source size/allowance, endpoint range, character-to-byte equality, span hash, UTF-8 validity, source/version, and exact citations. Pin semantics and cost counters must not silently change under the optimization.

For validated immutable UTF-8, precompute sparse byte offsets at every K-th Python Unicode code point, including the end if it lies on a checkpoint. Resolve an arbitrary character offset by jumping to its checkpoint and stepping at most K-1 code points by leading-byte width. Valid UTF-8 makes this exact; do not use it on unvalidated bytes, normalized/grapheme or UTF-16 indices. Bounds must be checked before access. This eliminates repeated full decode and prefix encode; only the requested fragment is decoded. At most 8(K-1) traversed bytes for two endpoints, plus fragment read/hash/decode; 8*(floor(L/K)+1) packed bytes per source for 64-bit offsets. Charge initial validated scan, map allocation/retention and per-query access. A dense offset map is faster but larger, rank/select a plausible later alternative. No need for a text index in native-only path. Preserve text search fallback semantics: instantiate and charge separately, not return an apparently complete empty search when the index is absent. Separate physical bytes, full-source hashing, span hashing, decode, prefix/map scan, index construction, peak memory and retained bytes; current source_bytes_read is logical verification work, not physical disk I/O.

### Executed standalone real-source diagnostic

CPython 3.13 stdlib files fractions, ftplib, functools, heapq, platform, random, runpy, shlex, statistics; 309,323 UTF-8 source bytes. K=256; all 309,250 character boundaries checked against prefix-byte truth, 2,304 random bounded spans verified exactly. Packed 64-bit anchors would occupy 9,688 bytes (3.13% of raw source bytes; excludes Python container overhead). Existing full-decode input alone for these spans = 79,186,688 bytes; new map endpoint traversals = 579,634 bytes (136.61x fewer bytes in those different operations). This is not a timing measurement, a same-operation speedup, or a repository test. Initial scan, fragment decode and hashing, Python overhead and index costs excluded from this ratio. These are public source files unrelated to the held gate. Reproduce with the code below.

```python
from collections import Counter
from itertools import product
from pathlib import Path
import sysconfig, random

rows=[(f,t,r,y,s,y^s) for f,t,r,y,s in product(range(12),range(2),range(2),range(2),range(2))]
train=[x for x in rows if x[0]<6]
test=[x for x in rows if x[0]>=6]
def score(cols):
    counts={}
    for x in train:
        key=tuple(x[i] for i in cols)
        counts.setdefault(key,Counter())[x[3]]+=1
    return sum(counts[tuple(x[i] for i in cols)].most_common(1)[0][0]==x[3] for x in test)
for cols in [(1,), (2,), (4,), (5,), (1,2,4,5)]:
    print(cols, score(cols), len(test))
for cols in [(1,2,4),(1,2,4,5)]:
    c=Counter((tuple(x[i] for i in cols),x[3]) for x in test)
    keys={k for k,y in c}
    print("oracle",cols,sum(max(c[k,0],c[k,1]) for k in keys),len(test))

K=256
rng=random.Random(917)
totals=Counter()
names="fractions ftplib functools heapq platform random runpy shlex statistics".split()
for name in names:
    raw=(Path(sysconfig.get_path("stdlib"))/(name+".py")).read_bytes()
    text=raw.decode("utf8")
    anchors=[]
    j=0
    for i,b in enumerate(raw):
        if b&192!=128:
            if j%K==0: anchors.append(i)
            j+=1
    assert j==len(text)
    if j%K==0: anchors.append(len(raw))
    def pos(c):
        if not 0<=c<=j: raise ValueError("character range")
        off=anchors[c//K]; scanned=0
        for _ in range(c%K):
            b=raw[off]
            step=1 if b<128 else 2 if b<224 else 3 if b<240 else 4
            off+=step; scanned+=step
        return off,scanned
    offsets=[0]
    for ch in text: offsets.append(offsets[-1]+len(ch.encode("utf8")))
    for c,expected in enumerate(offsets): assert pos(c)[0]==expected
    for _ in range(256):
        a=rng.randrange(j+1); b=rng.randrange(a,min(j,a+512)+1)
        lo,sa=pos(a); hi,sb=pos(b)
        assert lo==offsets[a] and hi==offsets[b]
        assert raw[lo:hi].decode("utf8")==text[a:b]
        totals["spans"]+=1
        totals["old_decode_bytes"]+=len(raw)
        totals["new_map_traversed_bytes"]+=sa+sb
    totals["source_bytes"]+=len(raw)
    totals["anchors_packed_bytes"]+=8*len(anchors)
    totals["boundaries"]+=len(offsets)
print(dict(totals))
```

## 4. Next decision and attack log

Ranked by mission upside, uncertainty reduction, differentiation and feasible verification: (1) intervention-discovered reusable operations with task-blind maintenance and a common exact-world planner (highest scientific payoff; currently qualification blocked; fixed interpreter is decisive comparator); (2) producer-level information-flow audit of the crossover (high uncertainty reduction, feasible now; not new mathematics); (3) predictive revision-closed interfaces learned from source changes (high upside, requires independent development/qualification; no extension of closed trials); (4) immutable capability and sparse UTF-8 map (concrete edge prerequisite, low scientific novelty). Do not confuse 2 or 4 with 1. Reject marginal-only balance and chance non-significance as acceptance tests; reject mapping-dependent fields silently categorized as nuisance; reject type-only verification bypass and removing text search without an explicit fallback contract. Exact paired noninterference is stronger than a weak classifier but only for the tested producer/policy and declared nuisance channels. No unresolved substantive disagreement with the latest collaborator design; requested clarification is whether semantic scope information is intentionally evidence and how it is accounted for. Next: publish a public development-only producer contract and inspect actual generated traces once authorized, with a fixed interpreter able to perform the same generic computation. Then prioritize learning operational structure, not adding more hand-designed evaluation wrappers. Frozen ordinary-reader custody, authorization, RAM, registered evaluation and paused-line restrictions remain binding.
