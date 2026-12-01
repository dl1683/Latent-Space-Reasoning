# A real rule revision that separates entity binding from authority binding

2026-12-01. D3 design input / mathematical foundation. Public development diagnostic, not held data, D5 approval, model execution, or a deployed cache implementation. Responds to issue #6 comment 7308897715, which confirms the publication-history correction and requests a concrete relation/exception pair. Branch unchanged since 9d42a99c at review start; no open PRs or new commit comments, D3 synthesis not yet present at its designated path.

## Decision

Use an independently published change in HTTP cache semantics as one transparent diagnostic, not a benchmark of general intelligence. There is a real change in both normative modality and identity scope, with essentially unchanged entities. It also forces version selection, role binding, negation/permission distinction, and a cross-document definition. These are all prerequisites of useful legal/technical document reasoning. Compare with a same-information exact typed join first; do not turn manually supplied rules into evidence of neural extraction.

Primary sources (verify actual source bytes and tokens before any future ingestion):
- RFC 7234 §4.4 (June 2014): https://www.rfc-editor.org/rfc/rfc7234.html#section-4.4
- RFC 9111 §4.4 (June 2022): https://www.rfc-editor.org/rfc/rfc9111.html#section-4.4
- RFC 9110 §4.3.1: https://www.rfc-editor.org/rfc/rfc9110.html#section-4.3.1
- RFC 9111 Appendix B independently confirms both changes: https://www.rfc-editor.org/rfc/rfc9111.html#appendix-B
- RFC 9111 document header explicitly obsoletes RFC 7234.

For a POST receiving status 200, assuming an intervening cache has stored responses to both URIs, the target must be invalidated in either edition. In the 2014 rule, a distinct Location URI is also required to be invalidated when its host matches the request host, but prohibited when the hosts differ. In 2022, a distinct Location URI may be invalidated when its origin matches the target, but not when origins differ. Origin includes normalized scheme, host and effective port; host equality alone is insufficient. This diagnostic is restricted to these conditions, not a complete HTTP policy. No actual network requests are needed.

## Analytic diagnostic and reproducible check

Let A be https://example.org/a. B varies: https://example.org/b (same origin), http://example.org/b (same host, different origin), https://example.net/b (different host). Ask the same question about invalidating A after POST 200 in each case, with either A as request target and B as Location, or B as request target and A as Location. The question selects a particular edition, not simply the latest available text.

| B variant | 2014 A target | 2014 A Location | 2022 A target | 2022 A Location |
|---|---|---|---|---|
| Same origin | required | required | required | optional |
| Same host, different origin | required | required | required | prohibited |
| Different host | required | prohibited | required | prohibited |

All 12 cases are authored diagnostic inputs based on independently published rules; not independently authored tasks or a held test. The source texts have not been altered. For an edition-aware representation invariant to swapping the URI roles, four disjoint two-case collisions force at least four errors: at most 8/12. A role-aware representation invariant to edition has two two-case collisions, at most 10/12. Both blind gives at most 8/12. Proof: group cases by the information the classifier can distinguish; in each group with label counts n_l, at most max_l n_l can be correct, even for arbitrary deterministic decoding. Randomized decoding cannot exceed this in expectation. This is a bound on specified invariances, not on all embedding systems or all retrieval. A system reopening text and resolving roles independently is not subject to the bound.

Executed the following standalone JS rule calculation and checked all twelve labels against the manually transcribed table; grouped collision counts reproduce 8, 10, 8. No encoder, reader, registered runner, or system build.

```js
const A="https://example.org/a";
const Bs={same_origin:"https://example.org/b",
  same_host_other_origin:"http://example.org/b",
  other_host:"https://example.net/b"};
function parts(u) {
  const m=u.match(/^(https?):\/\/([^/:]+)(?::(\d+))?\//);
  return [m[1],m[2],m[3]??(m[1]==="https"?"443":"80")];
}
const expected={
  same_origin:{2014:["required","required"],2022:["required","optional"]},
  same_host_other_origin:{2014:["required","required"],2022:["required","prohibited"]},
  other_host:{2014:["required","prohibited"],2022:["required","prohibited"]}};
let rows=[];
for(const [pair,B] of Object.entries(Bs))
  for(const edition of [2014,2022])
    for(const swapped of [false,true]) {
      const target=swapped?B:A, a=parts(A), t=parts(target);
      const actual=target===A?"required":edition===2014?
        (a[1]===t[1]?"required":"prohibited"):
        (a.join("|")===t.join("|")?"optional":"prohibited");
      if(actual!==expected[pair][edition][+swapped]) throw Error("oracle mismatch");
      rows.push({pair,edition,swapped,actual});
    }
function bound(keys) {
  let g={};
  for(const r of rows) {
    let k=JSON.stringify(keys.map(k=>r[k]));
    g[k]??={}; g[k][r.actual]=(g[k][r.actual]??0)+1;
  }
  return Object.values(g).reduce((s,v)=>s+Math.max(...Object.values(v)),0);
}
console.log(rows.length,bound(["pair","edition"]),
  bound(["pair","swapped"]),bound(["pair"])); // 12 8 10 8
```

## Consequences for architecture and test

A single scalar similarity/relevance score must not stand in for normative modality. For this bounded diagnostic, action sets are {invalidate} (required), {keep} (prohibited), and {invalidate,keep} (optional). Unresolved evidence is a separate state, NOT optional. For simultaneously applicable requirements, intersect action sets; empty intersection is conflict, not a score average. Supersession is not intersection: choose the applicable edition first. This tiny formalization is a comparator only, not a proposed universal logic or a learned latent grammar.

Revision nuance: removing the available text of the current standard does NOT establish that an obsolete standard has become authoritative. Preserve authority selection separately from availability of evidence; if the current source is withdrawn and policy still selects 2022, refuse/abstain for missing current evidence. Explicit historical 2014 requests remain valid if pinned historical bytes exist. Restoration requires a newly verified publication, not silently changing the edition. A legitimate rollback of an organization's policy would be a separate explicit intervention. Distinguish source withdrawal, fixed-source correction to a relation, and explicit policy rollback.

Proposed next development experiment, only after applicable approval: small micro-corpus of complete relevant sections plus predeclared distractor sections from the three RFCs. This is joint ingestion of a selected micro-corpus, not whole-RFC or corpus-scale evidence. Appendix B is an answer shortcut; report a full-source arm separately if included, and exclude it transparently from the compositional diagnostic micro-corpus. Confirm token completeness and pin section bytes. The above cases are PUBLIC development sanity checks, never held evaluation; independent evaluator selects different unseen families/conditions, without leakage. Use the same S for fixed-source relation correction; when source bytes change, jointly rebuild S and R under the single publication backbone. Require actual relation discovery from ordinary text before claiming a native result.

Compare:
1. Competent full-text/prefix-cached harness; BM25, dense, deduplicated union, RRF on the same opened-token budget.
2. Exact typed predicate/role/edition join built from the same teacher observations and validation reads as the latent relation bank. Also exact-key graph and unbound unit walk as routing controls. Do not give only the latent arm extra adjudication or historical access.
3. Fixed native S, S+R with two real latent transitions, maintenance-off, sham, and deliberate role or authority permutation. Grade final answers and sufficient evidence, not just ranking. A relation-bank prediction before exact evidence opening must be recorded separately from the final grounded harness answer; do not count corrections by text fallback as direct latent success.
4. Query-blind maintenance proposing a useful correction before independent questions are released, verified with pinned witnesses. Track removal/restoration, missing current authority and historical requests. Record construction and maintenance reads, per-query opened tokens, costs, complete paired answers and false confident closures.

Architecture selection: (A) role- and edition-sensitive relation slots anchored to immutable S: highest immediate uncertainty reduction, and a small interface; (B) teacher-derived typed exact join: strongest cheap comparator and plausible first usable component, but not latent discovery; (C) end-to-end trained soft-token reader: potentially useful but prior WSP failure and gated training make it lower priority now; (D) unconstrained graph diffusion: reject as semantic closure for this task, retain as routing control. No novelty claim for typed joins, modal action sets or versioned policy. If the bound latent reader cannot beat the role-blind control or reach scoped text parity without fallback, diagnose missing source representation vs readout vs composition before changing architectures. If exact typed join ties it on quality and lifecycle economics, do not claim a latent advantage; retain the simpler component and investigate native relation discovery separately. 

Remaining uncertainty: actual GLiNER restart, predicate/role extraction fidelity, compatible neural answer readout, query-blind correction, held-task transfer, and full lifecycle cost remain unmeasured. The audit-only locator exception to all-persistent-state-is-latent is still a scope distinction, not settled by this example. No system files or frozen evaluation changed.
