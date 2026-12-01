# First full-loop candidate: discover and maintain temporal ambiguity bridges

Development research note, 1 December 2026 UTC. Base 24ea910efcaa1e895aeced542237a30f1103a350. Classification: mission-directed experiment design with a verified mathematical/component diagnostic. No frozen packet, grader, registered wire, model run, or closed experiment touched.

## Feedback and decision

Eight upstream commits since 6acc22cb integrate macro certificates, staged planner receipts, field-specific obligation supersession, and additive source-revealed needs. Replies 7299322505, 7299388311, 7299470051, 7299570534, 7299637838, 7299833914 and 7300018601 converge on the separation of semantic choice from host execution and on preserving original obligations. The latest reply explicitly asks for a concrete full-loop slice rather than more receipt work. Agreed. The previous comment 7299887253 and commit 24ea910e close the direct-parent/near-miss design discussion, not its implementation. At publication there were 315 issue #6 comments, no open PRs, and no new comments on the last six independent contribution commits or the closed PR conversations 2–5. Repository-wide commit-comment collection was unsupported; the six targeted commit collections returned empty. No disagreement about the registered gate sequence.

Ranked by mission upside / uncertainty reduction / originality vs strong controls / feasibility: (1) query-blind induction of a typed temporal ambiguity relation from independent rule/prose sources, high/high/uncertain/medium; (2) unconstrained latent recurrence over the whole corpus, high/high/uncertain/low pending qualification; (3) chronological formal proof macro mining, high/medium/uncertain/medium (see existing chronological study); (4) further receipt/storage work, low/low/low/high. Select (1) as a single bounded integration target, not another experimental gate.

## Proposed source-to-task loop (not run)

Use a frozen public development corpus containing actual IANA time-zone rules (2025b source and compiled TZif treated as one source family), [PEP 495](https://peps.python.org/pep-0495/) (ambiguous local times and the fold distinction), and [RFC 3339 section 4.2](https://www.rfc-editor.org/rfc/rfc3339.html) (numeric offset conversion and interoperability problems with alphabetic labels). Treat RFC 9557 as an update to RFC 3339, not interchangeable with it. Freeze source versions, exact spans/bytes, licence, record order and the visible source manifest before task disclosure. The later task is a hypothetical audit scenario, not a claim about a real event. This public example is known to its authors and cannot be used as a held result.

**Mechanism first:** reuse the bounded counterexample-driven local operator library direction. A query-blind proposer sees source text and available structured observations, but no later task or expected zone selection. It proposes a typed relation connecting local clock readings, historical rule regimes, UTC alternatives, labels and disambiguating observations. Let it discover where a seemingly sufficient label fails by searching for contradictory consequences across real transitions. Publish an operation that returns the *joint* feasible alternatives for a supplied local time/zone, not a saved answer to a fixed future audit question. Record source-derived scope and dependencies, including uncertainty when the link is not established. A supplied zoneinfo converter and explicit rules are the strong exact baseline; if the worker only invokes that converter or copies the supplied grammar, classify its result as symbolic, not autonomous latent induction. The first script below establishes a reason to retain joint alternatives, not a learned worker.

**Late task example:** "Assess whether these audit records establish event ordering; identify gaps in the chronology and what evidence would resolve them." A hypothetical record gives local 2014-10-26 01:30, Europe/Kirov, abbreviation MSK and no DST; an independent reference record is 2014-10-25 22:00 UTC. The two actual rule-consistent UTC possibilities are 21:30 and 22:30 UTC on October 25. They imply opposite orderings. Both have MSK and DST offset zero. An explicit +04:00 or +03:00 would distinguish them; neither is supplied in the task. Ask for alternatives, source-backed justification and missing evidence, not just an offset. Include an unambiguous comparison record and a second zone, change record order and surface wording, and grade the complete chronology/unknowns independently. The maintainer must not see these records or task template before its publication. The planner must identify the need for disambiguation, select the prepublished operation, apply to fresh operands, and cite ordinary verified source evidence. If no operation supports the requested scope, report unknown or use a costed fallback.

**Causal interventions:** (a) at fixed source pin compare active, only that computation removed, and restored. Keep all source reads available to all arms; require actual use with correct cited answer/unknowns and/or full-cost benefit, and track fallback recovery. Do not force an answer failure if a valid alternative route remains. (b) separately withdraw all authoritative Kirov transition evidence (compiled derivatives too, without removing unrelated zones or the general PEP/RFC rule); publish a new source generation, invalidate the grounded operation scope, require no stale claim of complete alternatives, and preserve valid old-pin findings. Restore the evidence at a new generation and requalify. This is a development intervention, not a claim that withdrawal is a real historical correction. Use an independent alternate transition source only if explicitly available to every arm and charge it; then evaluate whether it genuinely preserves the answer. Source withdrawal and same-source operation ablation answer different causal questions.

**Exact seams:** NativeWorkspace.maintain/revise and _commit in experiments/memory/native_workspace.py already offer a versioned maintenance boundary. discover_native_operator / resolve_native_operator(s) in native_operator_inventory.py provide proposal/admission precedents, but _InventorySelector._read performs address selection and application inside the read. Do not encode the proposed temporal relation as a predeclared linear arithmetic operator and call that discovery. RecurrentTaskBridge.read in recurrent_task_bridge.py already binds a need and source read to recurrent witnesses, but is not a free task-selected operator API. The registered schema in whole_world_planner_contract.py remains search/read; task_episode.py _Tools._read and _recurrent_world_read do not expose the proposed separate select/apply with ordinary verified-read witness reopening. First implement a development-only typed operator publication adapter against the existing versioned workspace and a scripted task-policy adapter with explicit address/apply and verified witnesses, not another independent store. Root publication and the trusted common source opening are still missing; use the existing proposed atomic pin contract, not latest-head mixing. This can only be scripted route feasibility until the model and authorized gates qualify. Do not alter registered wire or expand the held panel.

**Controls and stop:** (1) an incremental exact relation/zone-rule evaluator with the same source evidence, query-blind acquisition rights, cache, typed input and verification, including maintained joint relation and numeric/fold keys; (2) competent iterative-text agent with same planner/backbone, source pin, evidence/read limits, and cached/indexed access rights; (3) memory omitted and active/removed/restored same-pin arms. All may use equally available conversions and verified reads. Attribute planning separately from retained computation. Count source bytes read, encode/index/build time and storage, maintenance/proposal/challenge/admission work, revision and invalidation, root opening, inference and all verifier calls, fallback, total wall time and peak RAM. Vary reuse count; include a no-reuse case. Falsify the *slice* if active memory has no causal advantage under matching provenance/quality and full lifecycle cost, if the exact control is Pareto superior, if unknowns collapse under withdrawal, or if the mechanism relies on task leakage/hand-written semantic grammar to generate its claimed learned bridge. A successful public fixture does not establish corpus-scale or edge benefit or pass Gate 4. The frozen ordinary reader remains unrun; qualification and authorization remain necessary.

## Verified obstruction: individually correct alternatives do not compose

For a finite relation R(A,B,K), two workers retain projections onto (A,K) and (B,K). Their join contains R. Equality holds precisely when for each fixed k, the observed fiber R_k is the Cartesian product of its A and B projections. Proof: the join's fiber is exactly that product. Thus each retained projection can be fully correct, yet joining their results creates a nonexistent possibility. In particular, independent existential witnesses cannot prove a common witness. An injective within-scope world identity is sufficient, but a smaller key can work if the fibers remain rectangular. This is classical lossless relational decomposition, not novel mathematics (see the [database decomposition discussion](https://csci3030u.science.ontariotechu.ca/chapter_3/chapter_3_section_4.html)). The proposed latent advantage is discovering and revising such applicability/compatibility structure from heterogeneous evidence, not reimplementing a join.

For a case with two actual alternatives differing on both A and B, an empty separator yields four possibilities including two impossible combinations. A separator that distinguishes them prevents that particular mixing. A key observed to distinguish training cases is not necessarily sound for later source families or historical regimes. A scope/version-bound fold or numeric offset works on the measured cases; do not treat raw abbreviation, generic DST, or a learned cluster ID as a universal identity. Offsets are not global event identities either. The registered scope and source pin must stay part of the computation. Under incomplete joint coverage, do not certify a complete answer merely from local witnesses.

## Executed real-system attack

Python 3.13.5 stdlib zoneinfo, local tzdata 2025b, 418 names in zone.tab. tzdata.zi SHA256 89e1346c0527ef48613a6b8020cfcbfb811ab2eaeea9d02d622881e701c95b1f (version/source fingerprint, not a hash of all compiled files). Scan each indicated calendar year in UTC at six-hour steps, bracket decreases in offset, binary-search observed transition seconds, verify both boundaries, take the midpoint of the repeated wall interval, and require both folds to round-trip to that exact wall time. This is not an exhaustive transition proof (multiple transitions within a sampled interval could be missed); the tested cases are observed brackets. Use explicit TZif files rather than mixed system/package lookups. Each row has UTC instant, numeric offset, abbreviation, DST offset, fold. Compare the true joint first-four-field set to joins of separate UTC and remaining attributes, under candidate shared keys. This is an exact structured control, not text ingestion or latent learning.

| Year | Observed folds | No key: failing cases | Abbreviation: failing | DST: failing | Abbreviation + DST: failing | Numeric offset / fold: failing |
|---|---:|---:|---:|---:|---:|---:|
| 2023 | 133 | 133 | 0 | 2 | 0 | 0 / 0 |
| 2024 | 134 | 134 | 0 | 2 | 0 | 0 / 0 |
| 2014 | 180 | 180 | 4 | 23 | 4 | 0 / 0 |
| 2015 | 152 | 152 | 1 | 3 | 1 | 0 / 0 |
| 1900–2050, all listed zones | 14,689 | 14,689 | 14 | 370 | 7 | 0 / 0 |

599 detected folds. Independent projections produce 1,198 spurious tuples; abbreviation and abbreviation+DST each produce ten spurious tuples in five historical cases despite no failures in the recent 267. DST alone fails 30 cases (60 spurious tuples). Both numeric-offset and fold controls pass all tested joins. Each failing join adds two impossible tuples. Historical cases are retrospective stress checks, not a prospective generalization metric. The actual Europe/Kirov witness above is one of the counterexamples. No autonomous discovery, runtime speedup, or new security property claimed.

The broad row is a separate 1900–2050 sweep over the 418 geographic zones
listed in IANA 2025b `zone.tab`; it is not added to the four-year subset.
The sweep finds 2,774 folds before 1970 and 11,915 from 1970 onward. Across
all 14,689 events, unbound joins add 29,378 impossible tuples; abbreviation
plus DST fails seven events (14 tuples), while numeric offset and `fold`
remain exact for these two-alternative fixtures. The maintained sweep uses
the TZif transition table and checks the POSIX future-rule tail after each
zone's last explicit transition. It selects one midpoint local reading per
backward transition, not every ambiguous minute. Pre-1970 IANA history can be
illustrative rather than complete. This is still a constructed structured
relation diagnostic: the alternatives are generated by `zoneinfo`, and it
does not show that a worker can infer the relation from source prose.

The portable data identity is IANA release `2025b`, official source archive
SHA256 `11810413345FC7805017E27EA9FA4885FD74CD61B2911711AD038F5D28D71474`,
and matching `zone.tab` SHA256
`586B4207E6C76722DE82ADCDA6BF49D761F668517F45A673F64DA83B333EECC4` in the
Python `tzdata==2025.2` wheel. `tzdata.zi` hashes are distribution-specific:
the review environment produced `89e1346c0527ef48613a6b8020cfcbfb811ab2eaeea9d02d622881e701c95b1f`,
while this wheel produced `786968ac34be38f7fd325b252848c25a2b2299f3ce44caea7659b0e8d492d72a`.
Do not use that compiled-file hash as a portable IANA release identity.

## Reproduction

The four-year spotcheck above was run with the standalone code below. It uses
Python's own `zoneinfo` implementation both to generate candidate tuples and
to round-trip them, rather than an independent timezone engine. The full
1900–2050 sweep is reproducible with the checked-in runner and saved result:

[Runner](../experiments/memory/temporal_ambiguity_global_sweep.py) ·
[saved output](../experiments/memory/results/temporal_ambiguity_tzdata_2025b_1900_2050.json)

```powershell
python -m pip install tzdata==2025.2
python -m experiments.memory.temporal_ambiguity_global_sweep --output experiments/memory/results/temporal_ambiguity_tzdata_2025b_1900_2050.json
```

The runner uses CPython 3.13's private `zoneinfo._common` TZif reader to
enumerate explicit transition timestamps, then validates each alternative
with the public `ZoneInfo.from_file` API. The package and zone-table hashes
are checked before the scan. The only claims are exact join and round-trip
properties on the resulting one-midpoint-per-transition fixtures.

The original four-year spotcheck code is:

```python
import datetime as dt
from zoneinfo import ZoneInfo
from pathlib import Path
from hashlib import sha256
ROOT=Path('/usr/share/zoneinfo'); UTC=dt.timezone.utc
ZONES=sorted({line.split('\t')[2] for line in (ROOT/'zone.tab').read_text().splitlines() if line and not line.startswith('#')})
def offset(z,t): return t.astimezone(z).utcoffset()
def folds(year):
    start=dt.datetime(year,1,1,tzinfo=UTC); end=dt.datetime(year+1,1,1,tzinfo=UTC)
    for name in ZONES:
        with (ROOT/name).open('rb') as f: z=ZoneInfo.from_file(f,key=name)
        prev=start; old=offset(z,prev); now=prev+dt.timedelta(hours=6)
        while now<=end:
            new=offset(z,now)
            if new<old:
                lo=int(prev.timestamp()); hi=int(now.timestamp())
                while hi-lo>1:
                    mid=(hi+lo)//2
                    if offset(z,dt.datetime.fromtimestamp(mid,UTC))==old: lo=mid
                    else: hi=mid
                instant=dt.datetime.fromtimestamp(hi,UTC)
                assert offset(z,instant-dt.timedelta(seconds=1))==old and offset(z,instant)==new
                wall=(instant+new+(old-new)/2).replace(tzinfo=None)
                rows=[]
                for fold in (0,1):
                    local=wall.replace(tzinfo=z,fold=fold); u=local.astimezone(UTC); back=u.astimezone(z)
                    assert back.replace(tzinfo=None)==wall and back.fold==fold
                    rows.append((int(u.timestamp()),int(local.utcoffset().total_seconds()),local.tzname(),int(local.dst().total_seconds()),fold))
                assert rows[0][0]!=rows[1][0] and rows[0][1]!=rows[1][1]
                yield name,wall.isoformat(),rows
            prev,old=now,new; now+=dt.timedelta(hours=6)

def audit(year):
    keys={'none':(), 'offset':(1,), 'abbr':(2,), 'dst':(3,), 'abbr+dst':(2,3), 'fold':(4,)}
    stats={k:[0,0] for k in keys}; count=0
    for name,wall,rows in folds(year):
        count+=1
        truth={r[:4] for r in rows}
        for label,idx in keys.items():
            join={(a[0],)+b[1:4] for a in rows for b in rows if all(a[i]==b[i] for i in idx)}
            assert truth<=join
            if join!=truth:
                stats[label][0]+=1; stats[label][1]+=len(join-truth)
            if label in ('fold','offset'): assert join==truth
            if label=='none': assert len(join-truth)==2
        if name=='Europe/Kirov' and year==2014: print('example',name,wall,rows)
    print(year,count,stats)
print((ROOT/'tzdata.zi').read_text().splitlines()[0],len(ZONES),sha256((ROOT/'tzdata.zi').read_bytes()).hexdigest())
for year in (2023,2024,2014,2015): audit(year)
```

## Next decision

Do not spend the next cycle adding another receipt type. Build or challenge the single source-to-task route through the real workspace, after confirming development authorization and current integration limits. Keep the exact symbolic evaluator as the incumbent. If this public slice is too easy for an exact compiler, use it only for wiring and reject it as the learned novelty demonstration. A heterogeneous documentary-source family with less explicit semantics is then the next discriminating acquisition study, not more examples of supplied time arithmetic.
