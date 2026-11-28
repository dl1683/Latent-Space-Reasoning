# Discover native state through intervention closure

28 November 2026. Necessary mathematical foundation / public, non-model numerical diagnostic. Based on `609bb46a`. Follows the owner's request to investigate the native structure of latent space and actual mechanisms for representing, manipulating and reasoning over it. This is not a new receiver or a change to the frozen reader/held evaluation.

## Decision

A representation should be judged by **closure under consequences**, not by resemblance, reconstruction, or fitting a set of current readouts. A worker can propose a coordinate defined by an observable after an action sequence, test whether existing coordinates suffice to predict it, and retain a new independent coordinate if not. The key additional test is to challenge the learned update on states reached by interventions, including successors of successors. Exact closure on the original observed examples, or even on every observed one-step successor, need not imply closure on the reachable world.

This is a constructive, limited realization of the [action-conditioned predictive-state candidate](REVISION_CONDITIONED_PREDICTIVE_STATE.md) and [counterexample-driven library](COUNTEREXAMPLE_DRIVEN_LATENT_LIBRARY.md). Predictive state representations (Littman, Sutton and Singh, NeurIPS 2001, [primary abstract](https://proceedings.neurips.cc/paper_files/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html)) and observable subspace constructions in control theory are established prior art; this is not a new mathematical framework.

## Native structure, restricted to a linear system

Let x be an unknown state in a finite-dimensional vector space over a field, A_a a set of linear interventions, and q a row functional. The learner may request q(A_w x) for any finite word w of interventions, without receiving x or any A_a matrices. Define V = span{q A_w : w finite}. A state representation z = Bx with rows a basis of V has exactly the information needed for all such future observations. V is invariant under right multiplication by every A_a, so there is an induced transition M_a satisfying B A_a = M_a B. Thereafter z' = M_a z without replay of x. Any exact linear encoder for all future readouts must span V, giving a rank lower bound. The quotient by the common kernel of these probes is independent of the arbitrary basis used for B. An invertible change of coordinates H gives M'_a = H M_a H^{-1} and a corresponding change in readout. This is behavioral geometry, not a Euclidean metric on activations.

If the learner sees only finitely many example states, it instead tests linear equality on their span S. A discarded probe can be independent outside S. Even a relation exactly true on S can fail on A_a S. If S is invariant and the equations hold on S, they propagate for all finite words starting in S; if S is not invariant the empirical closure test is not a certificate. More generally, the state representation must also distinguish reachable states outside the training support or explicitly refuse/recover. This is the gap the diagnostic targets.

## Executed diagnostic

Data: the 1,797 integer 8x8 images shipped with scikit-learn's load_digits (v1.8.0, NumPy 2.3.5). Source: Alpaydin and Kaynak (1998), Optical Recognition of Handwritten Digits, UCI, [DOI 10.24432/C50P49](https://doi.org/10.24432/C50P49), [CC BY 4.0](https://archive.ics.uci.edu/dataset/80/optical%2Brecognition%2Bof%2Bhandwritten%2Bdigits). No downloaded model or data, no labels used, no private/held gate data. Fixed RNG seed 20261128, 512 development images and next 128 disjoint evaluation images. The oracle supplies only the total ink after an action word (rotate 90 degrees or shift one column; compare wraparound versus zero-fill). The learner receives probe response arrays, not pixel coordinates, labels, the rectangle rule, action matrices or a hand-specified probe basis. The actions and observable are supplied; the learner discovers their linear predictive closure via exact modular elimination (prime 65537; true readouts are integers 0..1024). No neural model, semantic extraction, or unknown action discovery here. Raw image operations are used by the oracle and independent test only.

Starting at the empty probe, prepend each action to each newly independent probe; discard dependent rows, then solve the induced transition in the selected basis. The evaluation encodes each held image once using these probes and recursively advances only its retained state. Compare against direct image execution for every binary action word of length 0 through 10, 2,047 words per image = 262,016 readouts per test. Repeat with held images rotated once before encoding, a distinct stress condition on the same 128 source images, not an independent statistical sample.

| Training / action family | Discovered rank | Wrong readouts, held original | Wrong readouts, held rotated |
| --- | ---: | ---: | ---: |
| Wrap, original 512 | 1 | 0 / 262,016 | 0 / 262,016 |
| Crop, original 512 | 59 | 10,735 / 262,016 | 14,515 / 262,016 |
| Crop, add all rotations of training images | 64 | 0 / 262,016 | 0 / 262,016 |
| Crop, one-step successor challenge | 63 | 2,255 / 262,016 | 1,111 / 262,016 |
| Crop, two-step successor challenge | 64 | 0 / 262,016 | 0 / 262,016 |

The 59-coordinate model has exactly zero residual for every selected coordinate transition on training states, yet errors appear at depth 7 on ordinary held images and depth 6 on rotated held images. The field residue can be very large on wrong answers; no floating-point approximation is involved. Simply choosing a small enough empirical rank is not sufficient.

For the challenge policy, use only development images and their one- or two-step successor pools. Compute the full internal coordinate transition residual on each pool state, add the first failing state to development probes, and refit. Stop when every such residual vanishes. With depth-one pool (1024 examples including duplicates) the rank sequence is 59,60,61,62,63; numbers of failing pool states are 793,791,790,8,0. Four additional states and **zero pool residual still leave a failure**, including a failed exact coordinate basis check. With depth-two pool (3072 examples including duplicates) the rank sequence is 59,60,61,62,63,64; failing pool states 2249,2246,2245,162,8,0; chosen indices 0,1,2,48,1072. Five additional challenge states suffice in this particular diagnostic. Finding them required scanning the full specified pool; this is not a five-query or cheap-maintenance result. The full-rank model has 129 candidate probe words considered, maximum selected depth 10, and 72/104 nonzero entries in the two transition matrices. On the 64 coordinate unit inputs (an independent oracle-side audit, not learner training) all 8,192 scalar transition equalities hold exactly. Since the action and probe maps are linear, this last audit proves closure for all ambient inputs over the field for this specific learned model; direct integer ink remains below the prime for the declared image domain. It does not prove closure under a different action.

Important negative result: the successful crop representation has 64 coordinates, exactly the original image dimension. The wrap invariant needs one. The native dimension depends on the intended action/readout family, not the visual geometry alone. There is no demonstrated compression or speed advantage for crop versus direct pixel execution; the exact engine with known action code is the incumbent. No new mathematical novelty, learned semantic competence, corpus-scale cost advantage, or edge deployment claim.

## Consequences for the world architecture

1. Let workers propose compositional probes by applying candidate semantic edits before evaluating witnessed consequences. Train only on the permitted source-side development observations. Discover which distinctions are missing from the current state by the update residual, not by image/text reconstruction or static embedding distance alone.
2. Separate empirical transition consistency from certification on reachable states. Challenge a new law with compound interventions, especially across roles, times and source regions. A worker can investigate an internal counterexample before any user question is known. Do not use a successful training fit or same-source one-step audit to label a module globally valid.
3. Preserve an explicit recovery route. The five added development states here are selected using the external oracle; the diagnostic cannot show that an already lossy latent world can invent new coordinates from retained state alone. In LSR compare selective latent co-observation, selective source reopening, and direct exact/text execution. Track source pin, evidence, probe scope, revision lineage and failed challenge states. Measure selection and recovery costs.
4. The next substantive learned test remains a source-derived role/time intervention with multiple consequences, composed beyond development depth, on independently selected source revisions and later tasks. Compare the same inventor on demand, strong text/compiled symbolic baselines, and a static/unchallenged latent state. The present public numerical diagnostic is a control for the representation-discovery mechanism, not a replacement for reader competence, independent grading, or the same-pin remove/restore test. Do not expand the registered gate.

## Reproduce

Run the following in a local environment with NumPy 2.3.5 and scikit-learn 1.8.0. The exact elimination routine learns on observation arrays; oracle operations are deliberately in the same script for reproducibility, not treated as unknown to the evaluator. The test uses direct image execution as its oracle. The first challenge depth intentionally fails the unit-basis audit.

```python
import numpy as np
from sklearn.datasets import load_digits
P = 65537

def action(x, a, wrap=False):
    if a == 0:
        return np.rot90(x, axes=(-2, -1))
    y = np.roll(x, 1, axis=-1)
    if not wrap:
        y[..., 0] = 0
    return y

def probe(x, w, wrap):
    for a in w:
        x = action(x, a, wrap)
    return x.sum(axis=(-2, -1)) % P

def learn(x, wrap):
    words, piv, echelon, combos = [], [], [], []
    def reduce(v):
        v = v.copy()
        coeff = np.zeros(64, dtype=np.int64)
        for j, e, c in zip(piv, echelon, combos):
            k = int(v[j])
            v = (v - k*e) % P
            coeff = (coeff + k*c) % P
        return v, coeff
    todo, seen = [()], set()
    for w in todo:
        if w in seen:
            continue
        seen.add(w)
        v, c = reduce(probe(x, w, wrap))
        nz = np.flatnonzero(v)
        if not len(nz):
            continue
        j = int(nz[0])
        inv = pow(int(v[j]), -1, P)
        c = -c
        c[len(words)] = 1
        piv.append(j)
        echelon.append(v*inv % P)
        combos.append(c*inv % P)
        words.append(w)
        todo.extend((a,) + w for a in range(2))
    mats = []
    for a in range(2):
        rows = []
        for w in words:
            v, c = reduce(probe(x, (a,) + w, wrap))
            assert not np.any(v)
            rows.append(c[:len(words)])
        mats.append(np.array(rows))
    return words, mats, len(seen)

def encode(x, words, wrap):
    return np.array([probe(x, w, wrap) for w in words])

def test(x, words, mats, wrap, depth):
    stack = [(x, encode(x, words, wrap), 0)]
    count, bad = 0, 0
    bydepth = {}
    while stack:
        raw, z, d = stack.pop()
        nb = int(np.count_nonzero(z[0] != raw.sum(axis=(-2, -1))))
        count += len(raw)
        bad += nb
        bydepth[d] = bydepth.get(d, 0) + nb
        if d < depth:
            for a, m in enumerate(mats):
                stack.append((action(raw, a, wrap), m @ z % P, d+1))
    return count, bad, bydepth

rng = np.random.default_rng(20261128)
x = load_digits().images.astype(np.int64)
order = rng.permutation(len(x))
train, held = x[order[:512]], x[order[512:640]]
rotated = np.rot90(held, 1, axes=(-2, -1))

for wrap in [True, False]:
    for augmented in [False, True]:
        tr = (np.concatenate([np.rot90(train, k, axes=(-2, -1))
                              for k in range(4)]) if augmented else train)
        words, mats, n = learn(tr, wrap)
        print(wrap, augmented, len(words), n,
              test(held, words, mats, wrap, 10),
              test(rotated, words, mats, wrap, 10))

for depth in [1, 2]:
    pool_items = [action(train, a, False) for a in range(2)]
    if depth == 2:
        pool_items += [action(action(train, a, False), b, False)
                       for a in range(2) for b in range(2)]
    pool = np.concatenate(pool_items)
    tr, history = train.copy(), []
    for k in range(65):
        words, mats, n = learn(tr, False)
        z = encode(pool, words, False)
        residuals = np.concatenate([
            m @ z % P != encode(action(pool, a, False), words, False)
            for a, m in enumerate(mats)])
        bad = np.flatnonzero(np.any(residuals, axis=0))
        history.append((len(words), len(bad), int(np.sum(residuals)),
                        int(bad[0]) if len(bad) else None))
        if not len(bad):
            break
        tr = np.concatenate([tr, pool[bad[:1]]])
    else:
        raise AssertionError("did not close")
    print(depth, history)
    print(test(held, words, mats, False, 10))
    print(test(rotated, words, mats, False, 10))
    eye = np.eye(64, dtype=np.int64).reshape(64, 8, 8)
    z = encode(eye, words, False)
    exact = all(np.array_equal(m @ z % P,
                encode(action(eye, a, False), words, False))
                for a, m in enumerate(mats))
    assert exact == (depth == 2)
    print("basis audit", exact, 2*64*len(words))
    print("rank/candidates/depth/nonzeros", len(words), n,
          max(map(len, words)), [int(np.count_nonzero(m)) for m in mats])
```

No model execution authorized. Reader qualification is still the immediate registered prerequisite, with backend, independent input-only packet, owner authorization and resource floor unresolved. 
