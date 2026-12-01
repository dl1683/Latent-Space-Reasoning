# Discover obligation-sensitive macro certificates, not just execution traces

Development mathematical foundation, 1 December 2026 UTC. Base 3a10efe97791e34e042eea68f36ffd59e10a377d. No model, held task, private grader, registered wire or closed line was executed or changed.

## Feedback and decision

At opening and immediately before publication the live branch was unchanged since the adaptive-depth note; only #6 is open, no open PRs. Issue #6 has 301 comments. The new reply 7298867372 accepts fused apply + verify only with two internal auditable events, pre-task branch-specific mandatory witnesses and coverage, exact ordinary verified-read IDs, full accounting and a separately assessed semantic conclusion. Updated comment 7297175992 additionally reports an exploratory 1.7B reader with 3/24 complete answers, 33/87 claims, and reversed arm ordering versus 0.6B; not independent and not qualification. No new comments on the last five contribution commits or recent merged conversations of PRs 2–5. Repository-wide commit-comment listing was unsupported. The latest feedback changes the macro design: a trace and branch-local witnesses are not a sufficient certificate unless they establish why the selected branch or the claimed result is valid. No disagreement on the host/verifier split. The README's execution gates remain binding; no new gate is proposed.

Ranked directions (mission upside / uncertainty reduction / novelty against incumbents / feasibility): (1) consequence-discovered obligation-sensitive guard certificates, high/high/uncertain/high for finite math; (2) unsupervised semantic macro mining from trajectories, high/high/uncertain/low before the planner seam; (3) multiscale approximate reachability with counterexamples, high/medium/uncertain/medium; (4) more storage/accounting, low/low/low/high. Select (1), a necessary mathematical primitive subordinate to the existing public planner route.

## Result: the sufficient evidence for a computation depends on its obligation

Let X be a finite, sound coverage-complete set of feasible worlds (joint constraints retained), x the actual world, and F the observable obligation, including required provenance if appropriate. The query-blind macro is frozen before the task; F is a declared projection of its outputs, not an answer supplied by a grader. Let each observable coordinate j have a verifiable value. For each y in X with F(y) != F(x), define D(x,y) = {j : x_j != y_j}. A coordinate set S certifies F(x) exactly when S intersects every D(x,y).

Proof: if some contrary world agrees on S, those observations cannot distinguish its contrary outcome; conversely, intersecting every contrary difference set eliminates every contrary world. This is the usual finite certificate/hitting-set formulation, generalized here to multi-valued observations and obligation projections. A verified execution trace is insufficient if its observed coordinates miss one such difference set. A minimum-cost certificate is a weighted hitting set; no arbitrary greedy or fixed-width witness cap is exact in general. E.g. on the full Boolean cube, certifying OR=0 requires every coordinate, while OR=1 requires only one true coordinate. No fixed external round budget can make that evidence obligation disappear.

If G includes the active source-row identities and F is a projection of G, any G certificate is an F certificate, but the converse can fail. Thus verification for a value-only task cannot be reused automatically for an exact derivation/provenance task. Nor is it necessary to verify a unique branch when every feasible branch yields the same complete obligation: certify that invariance instead. A sound outer approximation to X provides a sufficient, potentially conservative certificate; an empirical sample alone cannot justify absence of a contrary world.

Architecture decision: a prepublished macro can carry a reusable family of guard/certificate schemas discovered from interventions and counterexamples, with a separate scope/coverage receipt and versioned dependencies. The runtime chooses only among already declared obligations and mechanically verifies the selected certificate; the host must not infer a task's semantic obligation or select an unregistered alternative secretly. An unverified guard or incomplete coverage requires more observations or unknown. Rule/source edits requalify the counterfactual certificate as well as the executed path. The selected branch trace, guard/coverage evidence, exact output witnesses and cost remain separately auditable. A certificate proving the macro's formal output under its declared rule is not evidence that the rule faithfully represents natural-language semantics.

Prior art: Buhrman and de Wolf, *Complexity measures and decision tree complexity: a survey*, TCS 288 (2002), 21–43, https://library.naist.jp/opac/en/article/100485379 ; Acar et al., *An experimental analysis of self-adjusting computation*, TOPLAS 32 (2009), DOI https://doi.org/10.1145/1596527.1596530 (data and control dependencies plus memoization); exact decision diagrams and marker evaluators are strong controls. No mathematical novelty claim over certificate complexity, nor a latent advantage over compiled decision diagrams or self-adjusting computation. The distinct open question is whether query-blind workers can learn valuable guard/certificate structures and revise them economically when the semantics are not provided as code.

## Executed bounded real-rule diagnostic

Use installed public distribution metadata, not repository fixtures or held data. Read actual Requires-Dist rows for pandas 2.2.3, IPython 9.14.0, pytest 9.0.2. Python 3.13.5, packaging 25.0. Enumerate python_version 3.8–3.13, sys_platform linux/win32/darwin/emscripten, and a single declared extra or no extra. Set python_full_version to the selected minor plus .0 and hold all other environment fields fixed. This is a finite formal marker-evaluation domain, not a claim that every combination is installable, or that one extra represents arbitrary combinations of extras. Outputs: sorted distinct canonical dependency names versus exact active source-row indices. No dependency resolution, latent learning, speed or I/O measurement. Exact marker evaluation and compilation are the incumbent. For each world and all 8 subsets of the 3 supplied axes, compare the hitting-set certificate condition with direct constancy over all matching worlds.

| Public distribution | Worlds | Name certificate width histogram | Exact active-row certificate width histogram |
|---|---:|---|---|
| pandas | 576 | 1:576 | 2:576 |
| IPython | 168 | 2:24, 3:144 | 3:168 |
| pytest | 48 | 3:48 | 3:48 |

12,672 equivalence checks plus one actual collision assertion passed. For pandas, all 576 worlds require one more observed axis for exact active-row identity than for names only. For IPython, 24 of 168 need one more. E.g. pandas at Python 3.10 and 3.12, Linux, no extra: the exact same dependency-name set, but the active NumPy row changes from `numpy>=1.22.4; python_version < "3.11"` to `numpy>=1.26.0; python_version >= "3.12"`. A verified name result and old row citations cannot establish the new provenance. Row indices here identify immutable ordered metadata rows, not actual verified source IDs. The experiment does not infer the axes or semantic obligations. Exhaustive enumeration is an oracle for this small domain, not a scalable proposal.

Source row fingerprints (SHA-256 of newline-joined Requires-Dist values, UTF-8, no trailing newline):
- pandas 85 rows: a6c18eab32a494864bc600bfa761f57680e2bbcfecc79a1245484f483af2762b
- IPython 42 rows: 92b2406134d1eb1911ae2b223b0ce7aed0a366639a67646ab046c78a89df5ca6
- pytest 14 rows: d13f4e08568f21fdd36fc1c5145e10498fd0a8557663f489afed714007918bc5

Exact executed reproduction (other fixed environment values printed, so differences are visible):

```python
from importlib.metadata import distribution
from itertools import product, combinations
from hashlib import sha256
from collections import Counter
from packaging.requirements import Requirement
from packaging.markers import default_environment
from packaging.utils import canonicalize_name

AXES=('python_version','sys_platform','extra')
checks=0
for package in ('pandas','ipython','pytest'):
    d=distribution(package)
    rows=d.requires or []
    reqs=[Requirement(r) for r in rows]
    extras=tuple(sorted(set(['']+d.metadata.get_all('Provides-Extra',[]))))
    worlds=list(product(('3.8','3.9','3.10','3.11','3.12','3.13'),('linux','win32','darwin','emscripten'),extras))
    env0=default_environment()
    def outcome(w):
        py,platform,extra=w
        env=dict(env0,python_version=py,python_full_version=py+'.0',sys_platform=platform,extra=extra)
        active=tuple(i for i,r in enumerate(reqs) if not r.marker or r.marker.evaluate(environment=env))
        return tuple(sorted({canonicalize_name(reqs[i].name) for i in active})),active
    outputs=[outcome(w) for w in worlds]
    print(package,d.version,'rows',len(rows),'sha',sha256('\n'.join(rows).encode()).hexdigest(),'worlds',len(worlds),'extras',extras)
    print('fixed env', {k:v for k,v in env0.items() if k not in AXES+('python_full_version',)})
    for mode in (0,1):
        out=[o[mode] for o in outputs]; hist=Counter(); strict=0
        for i,x in enumerate(worlds):
            diffs=[sum(1<<k for k in range(3) if x[k]!=y[k]) for y,z in zip(worlds,out) if z!=out[i]]
            valid=[]
            for mask in range(8):
                hit=all(mask&diff for diff in diffs)
                direct=all(z==out[i] for y,z in zip(worlds,out) if all(x[k]==y[k] for k in range(3) if mask>>k&1))
                assert hit==direct;checks+=1
                if hit:valid.append(mask)
            hist[min(m.bit_count() for m in valid)]+=1
        print(('names','row_ids')[mode], 'distinct',len(set(out)), 'certificate widths', sorted(hist.items()))
    if package=='pandas':
        a=worlds.index(('3.10','linux','')); b=worlds.index(('3.12','linux',''))
        assert outputs[a][0]==outputs[b][0] and outputs[a][1]!=outputs[b][1]; checks+=1
        print('pandas witness: name sets same, differing active rows', [rows[i] for i in set(outputs[a][1])^set(outputs[b][1])])
print('checks',checks)
```

Observed fixed environment: cpython, implementation_version 3.13.5, posix, x86_64, Linux, CPython; platform_release 6.18.64 and platform_version #1 SMP Fri Nov 20 00:21:14 UTC 2026. Distinct outcomes (names/rows): pandas 22/72, IPython 39/42, pytest 8/8. All 12,673 assertions passed.

## Attack log and next decision

Reject trace-only verification (unverified guard may select an incorrect branch); reject universal minimum witness count (OR counterexample); reject always verifying every possible path (sound but potentially exponential and unnecessary for invariant obligations); reject using name-equivalent outputs as proof of provenance equivalence (actual pandas witness); reject empirical intervention coverage as formal completeness. A prepublished schema is a proposal until the verifier and producer boundary are implemented. Do not treat exhaustively supplied axes and marker rules as learned semantic structure.

Integrate into the previously agreed public two-step staged preflight, not a new benchmark family: one selected opaque conditional macro with same-value/different-provenance branches, one absent/stale guard, one jointly constrained invariant outcome. Assert correct distinction between a complete value certificate and incomplete provenance certificate; both must use ordinary verified reads and bound coverage. Test same-pin removal/restoration and an equally informed exact conditional compiler with guard/certificate access. On the existing five-round envelope, a valid macro can only reduce external deliberation if its mandatory certificate actually fits all budgets. Do not relax the registered gates. The eventual scientific test is query-blind discovery of useful guard/certificate schemas from unlabeled real-world interventions, before tasks, with held late-task quality and full lifecycle accounting against an exact compiler and competent text agent. No learned result is established here.
