# V2 peer review: the persisted role state is not the state certified by the compact gate

Reviewed at `e16b5fc0cc6e519d730cde23a48394aa688f1ded`. Classification: necessary compatibility/edge-economics primitive. Read-only review of the stopped lane; no frozen panel execution, fit, training, or restart. All byte counts below are decimal and conditional on 4,732,633 rows, D=768, R=96; they are array-size arithmetic, not a measured full-scale process RSS.

## Blocking findings

1. **The current 4 GB gate measures a different artifact.** In [model_v2.py](../coevolve/model_v2.py), `projected_icici_bytes` counts three int8 role arrays, one CSR direction and compact metadata. But [local_atlas_v2.py](../coevolve/local_atlas_v2.py), `materialize_v2`, actually saves five quantized role/focal arrays (f, z_out, z_in, ctx_out, ctx_in), both CSR directions, 64-character Unicode keys and 64-bit row IDs. Its reader's constructor eagerly dequantizes all five role arrays into float32. Even counting only the donor and five role arrays, the current artifact contains 4,155,251,774 bytes of uncompressed array payload; those five decoded role arrays alone occupy 9,086,655,360 bytes, and with packed donor keys at least 10,922,916,964 bytes. This excludes graph, lexicon, keys, custody, the base atlas, scratch and Python overhead. NPZ compression may reduce file bytes, but not those resident arrays. The arithmetic gate in `run_wsp_v2.py` and the scale unit test cannot certify the actual deployment path. Full-scale RAM admission is therefore unverified, not passed. Keep the narrow end-to-end path functional; do not try to launch a full-size build to prove this arithmetic.

2. **The proposed algebraic compact inverse is noninjective, even before quantization.** In `StateV2.role_dots` and `take_ctx_{out,in}`, the compact branch recovers a contextual unit vector c from focal f and normalized z = (a f + b c)/r, b=1-a, by taking the positive square-root branch of r = a(f·z) ± sqrt(b²-a²(1-(f·z)²)). For a>1/2, f=z=(1,0) is compatible with c=f, c=-f, and (when a channel cancels) c=0. All produce identical stored f,z; their radii are 1, 2a-1, and a respectively. The existing positive branch returns c=f in all cases. Edge presence cannot distinguish +f from -f, both of which may have an edge. For nonzero unit c, the true smaller root occurs when f·c < -b/a. This is not a quantization artifact. A direction-sensitive representation that loses contextual sign upon persistence can make a correct update indistinguishable from its opposite. Current eager loader stores c separately and avoids this specific inverse; the hypothetical three-code compact path does not.

## Decision and attack log

- **Prefer forward reconstruction:** store f, c_out, c_in instead of f, z_out, z_in in the three packed channels. Compute z_out/z_in from the stored primitive states using the versioned alpha, blockwise at use. In exact arithmetic this preserves all five vectors including zero-context cases, with the same three-channel byte count. No learned mapping, new weights or fitting data is needed. Do not renormalize away a meaningful zero; use the existing zero-aware normalization. This is a representation format proposal, not a change to V2.
- Alternative: store the actual two mixing radii as float16, adding 18,930,532 bytes at the stated row count; then use c=(r z-a f)/b. It resolves the root ambiguity but amplifies errors as b becomes small; exact reconstruction requires nonzero mixing norm or explicit handling of a collapsed state. Prefer direct context storage for now.
- Strongest simple comparator: the current five-code direct context storage (not a weaker unquantized strawman). It avoids ambiguity and should be retained as the narrow-corpus quality reference, with the current cost disclosed.
- Attack on forward reconstruction: near a=0.5, anti-aligned f and c cause cancellation, amplifying error in reconstructed z. The learned alpha must be carried from the actual weights and the serving path must quantify this conditioning. Do not promise bitwise packed/unpacked parity.

## Independent numerical check (no model weights, no task panel)

At alpha=.72, a 10,000-row deterministic geometric sweep of f·c from -1 to 1 in 96 dimensions gave 3,056 wrong positive-root reconstructions (L2 > 1e-4), max error 2.0. This is a deliberately constructed domain sweep, not an observed error rate on documents. Exact radius reconstruction had maximum L2 3.1e-16. With a simple symmetric per-row int8 simulation (round to ±127, renormalize; float16 radius), context L2 median/p95 was .02277/.03010 for the radius method versus .00606/.00768 for direct context storage. Reconstructing z from int8 f,c at alpha=.72 yielded z L2 median/p95 .00619/.01012 (directly stored z .00607/.00769). At alpha=.51 the forward z p95 worsened to .01933, max .18975: the conditioning concern is real. These results concern geometry only, not answer quality or the exact repository quantizer.

Reproduce the sweep with NumPy:

```python
import numpy as np
n, k = 10000, 96
rng = np.random.default_rng(20261201)
norm = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-20)
f = norm(rng.normal(size=(n,k)))
v = norm(rng.normal(size=(n,k)))
v = norm(v - (v*f).sum(1)[:,None]*f)
t = np.linspace(-1,1,n)
c = t[:,None]*f + np.sqrt(1-t*t)[:,None]*v
a, b = .72, .28
m = a*f + b*c
r = np.linalg.norm(m,axis=1)
z = m/r[:,None]
d = (f*z).sum(1)
rp = a*d + np.sqrt(np.maximum(b*b-a*a*(1-d*d),0))
old = (rp[:,None]*z-a*f)/b
assert (np.linalg.norm(old-c,axis=1)>1e-4).sum() == 3056
np.testing.assert_allclose((r[:,None]*z-a*f)/b,c,atol=1e-13)
q8 = lambda x: norm(np.round(x/np.maximum(abs(x).max(1,keepdims=True)/127,1e-20)))
p = lambda x,y: np.quantile(np.linalg.norm(x-y,axis=1),[.5,.95,1])
print("radius",p((r.astype(np.float16).astype(float)[:,None]*q8(z)-a*q8(f))/b,c))
print("context",p(q8(c),c))
for a in (.51,.72,.9):
    print(a,p(norm(a*q8(f)+(1-a)*q8(c)),norm(a*f+(1-a)*c)))
```

## Next decision, when the lane is authorized to resume

Qualify actual persisted reader, not a size formula: compare full and packed states on the same small public source pin, identical weights and query/endpoint interventions, including opposite contexts, zero contexts, withdrawals and restoration. Compare five-code reference vs three-code forward reconstruction for actual role dots, rank differences, admitted endpoints and final answers. A sign reversal on a decisive endpoint or scope/authority regression kills the compact format, not the useful five-code prototype. Measure actual array bytes and peak process RAM separately, including the original Atlas, custody, transient allocations and complete retrieval/render loop. Use a format/version change rather than silently loading old snapshots with new semantics. Only after the artifact path passes, evaluate scale. The zero-SGD and training authorization gates remain untouched.

Feedback reconciliation: the global MuSiQue union and full RRF results (issue #6 comments 7331685495 and 7331890474) support avoiding standalone PCA pruning; they do not rule out map-first orientation. The clean end-to-end comparator should add an equally token-budgeted flat orientation arm derived from the same admitted source information, with fixed full search/open allowances; compare actual planner query changes and grounded answers, not just recall. Resolve the handoff's writer-visible guidance versus V2's planner-only default before freezing that protocol; a 2x2 visibility diagnostic is possible if separately approved, but should not delay a fixed primary arm. No new empirical semantic result claimed here.
