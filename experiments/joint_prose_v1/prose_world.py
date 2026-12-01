"""Joint neural lexical memory for complete documents. CPU, no pretrained model.
The semantic contract is deliberately lexical, not natural-language entailment.
"""
import argparse
import ast
import hashlib
import json
import re
import sys
import sysconfig
from pathlib import Path

import numpy as np

MODULES = ('argparse configparser urllib/parse http/client ssl socket subprocess csv '
           'json/__init__ sqlite3/__init__ tempfile decimal inspect pydoc re/__init__ '
           'difflib statistics copy socketserver http/server urllib/request io os '
           'unittest/__init__').split()


def capture(path):
    std = Path(sysconfig.get_path('stdlib'))
    documents = []
    for module in MODULES:
        file = std / (module + '.py')
        raw = file.read_bytes()
        text = ast.get_docstring(ast.parse(raw), clean=False)
        if not text:
            raise ValueError(module)
        documents.append(dict(id=module.replace('/__init__', '').replace('/', '.'),
                              source_path='Lib/' + module + '.py',
                              sha256=hashlib.sha256(raw).hexdigest(), text=text))
    corpus = dict(origin='CPython installed standard library, complete selected module-level docstrings',
                  python=sys.version, documents=documents)
    Path(path).write_text(json.dumps(corpus, ensure_ascii=False, sort_keys=True, indent=2)+'\n')


def features(text):
    words = re.findall(r'\w+', text.casefold(), flags=re.UNICODE)
    return set(words) | {' '.join(p) for p in zip(words, words[1:])}


def load_corpus(path):
    raw = Path(path).read_bytes()
    docs = json.loads(raw)['documents']
    ids = [d['id'] for d in docs]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError('nonunique or empty source IDs')
    return docs, hashlib.sha256(raw).hexdigest()


def encode(docs):
    sets = [features(d['text']) for d in docs]
    vocab = sorted(set.union(*sets))
    B = np.array([[w in s for w in vocab] for s in sets], dtype=np.float64)
    df = B.sum(0)
    bridge = np.array([' ' not in w and len(w) >= 5 and 2 <= f <= 4
                       for w, f in zip(vocab, df)], dtype=bool)
    return np.array([d['id'] for d in docs]), np.array(vocab), B, bridge


def init(B, seed, width):
    rng = np.random.default_rng(seed)
    n, v = B.shape
    return [rng.normal(0, 1 / np.sqrt(max(1, B.sum(1).mean())), (v, width)),
            rng.normal(0, .05, width), rng.normal(0, .05, (width, v))]


def train(B, params, steps):
    # Full-batch, query-blind neural reconstruction; all documents share weights.
    W, bias, C = [p.copy() for p in params]
    params = [W, bias, C]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for t in range(1, steps + 1):
        Z = np.tanh(B @ W + bias)
        err = Z @ C - B
        d = 2 * err / B.size
        h = (d @ C.T) * (1 - Z * Z)
        grads = [B.T @ h, h.sum(0), Z.T @ d]
        for j, (p, g) in enumerate(zip(params, grads)):
            m[j] = .9*m[j] + .1*g
            v[j] = .999*v[j] + .001*g*g
            p -= .01*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
    return params


def world_arrays(ids, vocab, B, bridge, params, pin, stage, calibrate=False):
    W, bias, C = params
    Z = np.tanh(B @ W + bias)
    # Express learned document activations in orthonormal coordinates. A full-
    # rank activation span allows a reconstruction-only least-squares calibration.
    Q, R = np.linalg.qr(Z, mode='reduced')
    if calibrate:
        C = np.linalg.lstsq(Z, B, rcond=None)[0]
    V = (R @ C).T
    Bh = Q @ V.T
    eps = float(np.max(np.abs(Bh-B)))
    gram = Bh[:, bridge] @ Bh[:, bridge].T
    np.fill_diagonal(gram, 0)
    K = Q.T @ gram @ Q
    T = np.einsum('di,dj,dk->ijk', Q, Q, Q, optimize=True)
    orth = float(np.max(np.abs(Q.T @ Q - np.eye(Q.shape[1]))))
    # Real-arithmetic bound: each bridge summand is a product of five
    # binary incidences. The margin is not a formal floating-point certificate.
    bound = float((len(ids)-1)*bridge.sum()*np.expm1(5*np.log1p(eps)))
    admitted = bool(np.isfinite(bound) and bound < .125 and orth < 1e-10)
    return dict(ids=ids, vocab=vocab, Q=Q, V=V, K=K, T=T, pin=np.array(pin),
                stage=np.array(stage), admitted=np.array(admitted),
                residual=np.array(eps), real_arithmetic_bound=np.array(bound),
                orthogonality_error=np.array(orth), mse=np.array(np.mean((Bh-B)**2)),
                bridge_count=np.array(int(bridge.sum())))


def save_npz(path, arrays):
    with Path(path).open('xb') as f:
        np.savez_compressed(f, **arrays)


class World:
    def __init__(self, path, diagnostic=False):
        with np.load(path, allow_pickle=False) as f:
            self.arr = {k: f[k] for k in f.files}
        a = self.arr
        self.diagnostic = diagnostic
        if not diagnostic and not bool(a['admitted']):
            raise ValueError('unadmitted world')
        self.lookup = {w: i for i, w in enumerate(a['vocab'].tolist())}
        self.ids = a['ids'].tolist()

    def meet(self, x, y):
        # Bilinear hidden-state interaction; no intermediate document decode.
        return np.einsum('i,j,ijk->k', x, y, self.arr['T'], optimize=True)

    def query(self, terms, ablate=False, no_memory=False):
        if (not isinstance(terms, (list, tuple)) or len(terms) != 3 or
                any(not isinstance(t, str) or t not in self.lookup for t in terms)):
            raise ValueError('three in-vocabulary normalized words or bigrams required')
        if (ablate or no_memory) and not self.diagnostic:
            raise ValueError('diagnostic arm only')
        a = self.arr
        x, y, z = [a['V'][self.lookup[t]] for t in terms]
        h = self.meet(x, y)
        h = h @ a['K'] if not ablate else h
        h = self.meet(h, z)
        raw = h @ a['Q'].T  # sole document-coordinate readout
        if no_memory:
            raw = np.zeros_like(raw)
        rounded = np.rint(raw)
        if not self.diagnostic and (np.any(~np.isfinite(raw)) or
                np.max(np.abs(raw-rounded)) >= .125 or np.any(rounded < 0)):
            raise ValueError('unstable readout')
        counts = np.maximum(0, rounded).astype(int)
        return dict(pin=str(a['pin']), stage=str(a['stage']), terms=list(terms),
                    counts={d: int(c) for d, c in zip(self.ids, counts) if c > 0},
                    latent_updates=3 if not ablate else 2, source_replays=0)


def oracle(docs, terms, bridge_terms):
    # Independent implementation in ordinary document sets. Does not use model
    # factors, numerical readout, or a precomputed answer table.
    sets = [features(d['text']) for d in docs]
    a, b, c = terms
    out = {}
    for j, target in enumerate(sets):
        if c not in target:
            continue
        count = sum(len(src & target & bridge_terms) for i, src in enumerate(sets)
                    if i != j and a in src and b in src)
        if count:
            out[docs[j]['id']] = count
    return out


def witness(docs, terms, bridge_terms, target):
    a, b, c = terms
    sets = [features(d['text']) for d in docs]
    ids = [d['id'] for d in docs]
    j = ids.index(target)
    if c not in sets[j]:
        return []
    return [(ids[i], word) for i, src in enumerate(sets)
            if i != j and a in src and b in src
            for word in sorted(src & sets[j] & bridge_terms)]


def panel(docs, ids, vocab, B, bridge):
    # Selected after the world is published. Balanced by the text oracle only;
    # no inspection of model results and no task-conditioned training.
    rng = np.random.default_rng(742)
    pool = np.flatnonzero(bridge)
    if len(pool) < 3:
        raise ValueError('insufficient bridge vocabulary')
    bridge_terms = set(vocab[bridge].tolist())
    cases = {False: [], True: []}
    seen = set()
    for k in range(60000):
        if all(len(v) == 128 for v in cases.values()):
            break
        if k % 2 == 0:
            i = int(rng.integers(len(ids)))
            p = pool[B[i, pool] == 1]
            if len(p) < 2:
                continue
            a, b = rng.choice(p, 2, replace=False)
            c = rng.choice(pool)
        else:
            a, b, c = rng.choice(pool, 3, replace=False)
        if len({int(a), int(b), int(c)}) != 3:
            continue
        terms = (str(vocab[min(a, b)]), str(vocab[max(a, b)]), str(vocab[c]))
        if terms in seen:
            continue
        gold = oracle(docs, terms, bridge_terms)
        key = bool(gold)
        if len(cases[key]) < 128:
            seen.add(terms)
            cases[key].append((terms, gold))
    if not all(len(v) == 128 for v in cases.values()):
        raise ValueError('could not construct panel')
    return cases[True] + cases[False], bridge_terms


def evaluate(world, cases, ablate=False, no_memory=False):
    set_ok = count_ok = tp = fp = fn = 0
    for terms, gold in cases:
        got = world.query(terms, ablate=ablate, no_memory=no_memory)['counts']
        a, b = set(got), set(gold)
        set_ok += a == b
        count_ok += got == gold
        tp += len(a & b); fp += len(a-b); fn += len(b-a)
    return dict(queries=len(cases), exact_sets=set_ok, exact_counts=count_ok,
                true_positive_targets=tp, false_positive_targets=fp,
                false_negative_targets=fn)


def demo(corpus, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    docs, pin = load_corpus(corpus)
    ids, vocab, B, bridge = encode(docs)
    width = len(ids)
    start = init(B, 11, width)
    early = train(B, start, 20)
    initial = world_arrays(ids, vocab, B, bridge, early, pin, 'initial')
    save_npz(out/'initial.npz', initial)
    # Retained lexical anchor and initial trainable parameters, no raw prose.
    save_npz(out/'anchor.npz', dict(ids=ids, vocab=vocab, B=B, bridge=bridge,
             W=early[0], bias=early[1], C=early[2], pin=np.array(pin)))
    with np.load(out/'anchor.npz', allow_pickle=False) as f:
        late = train(f['B'], [f['W'], f['bias'], f['C']], 180)
        trained = world_arrays(f['ids'], f['vocab'], f['B'], f['bridge'], late,
                               str(f['pin']), 'trained')
        final = world_arrays(f['ids'], f['vocab'], f['B'], f['bridge'], late,
                             str(f['pin']), 'calibrated', calibrate=True)
    save_npz(out/'trained.npz', trained)
    if not bool(final['admitted']):
        raise ValueError('refined candidate did not pass admission')
    save_npz(out/'world.npz', final)
    # Critical control: a random full-rank hidden span with the same calibration.
    random = world_arrays(ids, vocab, B, bridge, start, pin, 'random_calibrated', True)
    save_npz(out/'random.npz', random)
    cases, bridge_terms = panel(docs, ids, vocab, B, bridge)
    arms = {}
    for name, arr in [('initial', initial), ('trained', trained), ('world', final), ('random', random)]:
        w = World(out/(name+'.npz'), diagnostic=True)
        arms[name] = dict(**evaluate(w, cases), residual=float(arr['residual']),
                          mse=float(arr['mse']), admitted=bool(arr['admitted']),
                          error_bound=float(arr['real_arithmetic_bound']))
    admitted_world = World(out/'world.npz')
    assert evaluate(admitted_world, cases)['exact_counts'] == len(cases)
    w = World(out/'world.npz', diagnostic=True)
    arms['propagation_off'] = evaluate(w, cases, ablate=True)
    arms['memory_off'] = evaluate(w, cases, no_memory=True)
    witness_checks = 0
    for terms, gold in cases:
        for target, count in gold.items():
            assert len(witness(docs, terms, bridge_terms, target)) == count
            witness_checks += 1
    # Hypothetical source withdrawal: full rebuild, old world remains readable.
    # Keep source IDs and the opening vocabulary/bridge policy fixed so the
    # exact comparison tests changed evidence, not a different query language.
    revised = [dict(d) for d in docs]
    removed = next(i for i, d in enumerate(revised) if d['id'] == 'socketserver')
    revised[removed]['text'] = ''
    B2 = B.copy(); B2[removed] = 0
    pin2 = hashlib.sha256(json.dumps(revised, sort_keys=True).encode()).hexdigest()
    new = world_arrays(ids, vocab, B2, bridge, late, pin2, 'withdrawn', True)
    if not bool(new['admitted']):
        raise ValueError('withdrawn candidate failed admission')
    save_npz(out/'withdrawn.npz', new)
    revised_cases = [(terms, oracle(revised, terms, bridge_terms)) for terms, _ in cases]
    revised_score = evaluate(World(out/'withdrawn.npz'), revised_cases)
    assert revised_score['exact_counts'] == len(cases)
    changed = sum(g1 != g2 for (_, g1), (_, g2) in zip(cases, revised_cases))
    assert evaluate(World(out/'world.npz'), cases)['exact_counts'] == len(cases)
    result = dict(corpus_pin=pin, documents=len(ids), vocabulary=len(vocab),
                  unigrams=sum(' ' not in x for x in vocab.tolist()),
                  latent_width=width, bridge_terms=int(bridge.sum()),
                  incidence_rank=int(np.linalg.matrix_rank(B)),
                  panel_positive=128, panel_negative=128, arms=arms,
                  exact_post_answer_witness_checks=witness_checks,
                  withdrawal=dict(removed=revised[removed]['id'], changed_queries=changed,
                                  **revised_score, historical_reopen_pass=True),
                  world_bytes=(out/'world.npz').stat().st_size,
                  anchor_bytes=(out/'anchor.npz').stat().st_size,
                  python=sys.version, numpy=np.__version__)
    (out/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest='command', required=True)
    s = sub.add_parser('capture'); s.add_argument('output')
    s = sub.add_parser('demo'); s.add_argument('corpus'); s.add_argument('output')
    s = sub.add_parser('query'); s.add_argument('world'); s.add_argument('terms', nargs=3)
    s = sub.add_parser('serve'); s.add_argument('world')
    s = sub.add_parser('witness'); s.add_argument('corpus'); s.add_argument('world')
    s.add_argument('target'); s.add_argument('terms', nargs=3)
    args = p.parse_args()
    if args.command == 'capture':
        capture(args.output)
    elif args.command == 'demo':
        demo(args.corpus, args.output)
    elif args.command == 'query':
        print(json.dumps(World(args.world).query(args.terms)))
    elif args.command == 'witness':
        docs, pin = load_corpus(args.corpus)
        world = World(args.world)
        if pin != str(world.arr['pin']):
            raise ValueError('wrong source pin')
        _, vocab, _, bridge = encode(docs)
        result = witness(docs, args.terms, set(vocab[bridge].tolist()), args.target)
        print(json.dumps(dict(pin=pin, target=args.target, source_term_pairs=result)))
    else:
        world = World(args.world)
        for line in sys.stdin:
            try:
                req = json.loads(line)
                if set(req) != {'terms', 'pin'} or req['pin'] != str(world.arr['pin']):
                    raise ValueError('wrong pin or request fields')
                print(json.dumps(world.query(req['terms'])), flush=True)
            except (ValueError, TypeError, KeyError) as e:
                print(json.dumps(dict(error=str(e))), flush=True)


if __name__ == '__main__':
    main()
