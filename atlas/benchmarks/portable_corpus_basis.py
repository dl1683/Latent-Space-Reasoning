"""Corpus-only covariance sketch for second-source proposals on 8B rows."""
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.portable_directory import _unit
from atlas.benchmarks.portable_directory_replay import _inventory
from atlas.benchmarks.portable_pair_audit import complement, partner_first
from atlas.benchmarks.verified_opens import OpenLedger


@dataclass(frozen=True)
class CorpusBasis:
    mean: np.ndarray
    axes: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, rows):
        x = _unit(rows)
        if x.ndim != 2 or x.shape[1] != 4096 or len(x) <= 64:
            raise ValueError("expected at least 65 full-width source vectors")
        mean = x.mean(axis=0)
        x -= mean
        sketch = np.random.default_rng(27).standard_normal((4096, 64), dtype=np.float32)
        for _ in range(2):
            sketch, _ = np.linalg.qr(x.T @ (x @ sketch))
        projected = x @ sketch
        energy, rotation = np.linalg.eigh(projected.T @ projected)
        # Ridge equals the mean directional energy over the full embedding space.
        ridge = np.sum(x*x) / x.shape[1]
        if ridge <= 1e-10:
            raise ValueError("no source variation")
        return cls(mean, sketch @ rotation, np.sqrt(ridge / (ridge + energy.clip(min=0))))

    def transform(self, vectors):
        """Shrink common directions, leaving the orthogonal complement intact."""
        x = _unit(vectors) - self.mean
        return _unit(x + ((x @ self.axes) * (self.scale - 1)) @ self.axes.T)


def propose(x):
    """Unit query followed by ranked unit rows. Return up to four pool positions."""
    q, vectors = x[0], x[1:]
    if len(vectors) < 2:
        raise ValueError("need a lead and a partner")
    partner, _, gain = complement(vectors, q)
    chosen = [0, partner]
    if not gain:
        return chosen
    while len(chosen) < min(4, len(vectors)):
        basis = vectors[chosen].astype(np.float64)
        gram = basis @ basis.T
        if np.linalg.cond(gram) > 1e6:
            break
        inv = np.linalg.inv(gram)
        alpha = inv @ (basis @ q)
        cross = (vectors @ basis.T) @ inv
        residual = vectors @ (q - alpha @ basis)
        denom = 1. - np.sum(cross * (cross @ gram), axis=1)
        beta = np.divide(residual, denom, out=np.zeros_like(residual), where=denom > 1e-6)
        valid = (beta > 0) & np.all(alpha - beta[:, None]*cross > 0, axis=1)
        valid[chosen] = False
        if not valid.any():
            break
        chosen.append(int(np.argmax(np.where(valid, residual*beta, -1.))))
    return chosen


def promote(directory, order, sizes, choices):
    """Keep the two-read prefix and try further proposed positions before the tail."""
    plan = partner_first(directory, order, sizes, choices[1]+1)
    if plan[:2] != [order[i] for i in choices[:2]]:
        return plan
    result = plan[:2]
    remaining = 4096 - sum(sizes[i] for i in result)
    for i in [int(order[k]) for k in choices[2:]] + plan[2:]:
        if i not in result and len(result) < 8 and sizes[i] <= remaining:
            result.append(i)
            remaining -= sizes[i]
    return result


def follow_pair(directory, order, sizes, partner_rank, *, permutation=None, match_at=None):
    """Try one affordable outgoing neighbor per actual read within the frozen pool."""
    plan = partner_first(directory, order, sizes, partner_rank)
    result = plan[:2]
    remaining = 4096 - sum(sizes[i] for i in result)
    for seed in plan[:2]:
        edges = directory.indices[directory.indptr[seed]:directory.indptr[seed+1]]
        near = set(edges if permutation is None else permutation[edges])
        for i in order:
            if i in near and i not in result and sizes[i] <= remaining:
                result.append(int(i))
                remaining -= sizes[i]
                break
    for i in plan[2:]:
        if i not in result and len(result) < 8 and sizes[i] <= remaining:
            result.append(i)
            remaining -= sizes[i]
    if match_at is not None:
        if type(match_at) is not int or not 1 <= match_at <= 8:
            raise ValueError("expected a prefix of one through eight reads")
        baseline, proposal = plan[:match_at], result[:match_at]
        if (len(proposal) > len(baseline)
                or sum(sizes[i] for i in proposal) > sum(sizes[i] for i in baseline)):
            return baseline
        return proposal
    return result


def audit(banks, *, follow=False):
    directory, rows, positions, pointers, data, _ = _inventory(banks, "fixed")
    sizes = [p.byte_end for p in pointers]
    if follow:
        permutation = np.random.default_rng(27).permutation(len(rows))
    else:
        basis = CorpusBasis.fit(rows)
        random_axes = np.random.default_rng(27).permutation(basis.axes, axis=0)
        control = CorpusBasis(basis.mean, random_axes, basis.scale)
    results = []
    with TemporaryDirectory() as tmp:
        paths = {i: Path(tmp)/str(i) for i in range(len(rows))}
        for i, p in enumerate(pointers):
            paths[i].write_bytes(data[p.source_id])
        offset = 0
        for panel, (sources, _, _, queries, targets) in banks.items():
            for ordinal, (query, gold) in enumerate(zip(queries, targets, strict=True)):
                cache = {}

                def gather(ids):
                    if cache.keys() & set(ids):
                        raise RuntimeError("repeated gather")
                    batch = rows[ids]
                    cache.update(zip(ids, batch, strict=True))
                    return batch

                order = directory.route(query, gather)
                if len(cache) != min(128, len(rows)):
                    raise RuntimeError("wrong vector budget")
                raw = np.stack([query] + [cache[i] for i in order])
                unit = _unit(raw)
                if follow:
                    pair = [0, complement(unit[1:], unit[0])[0]]
                    choices = dict(original=pair, linked=pair, permuted=pair)
                else:
                    choices = dict(independent=propose(unit),
                                   centered=propose(_unit(unit - basis.mean)),
                                   local=propose(_unit(unit - unit[1:].mean(axis=0))),
                                   shuffled=propose(control.transform(raw)),
                                   shrunk=propose(basis.transform(raw)))
                result = dict(panel=panel, ordinal=ordinal, supports=len(gold))
                target = {int(positions[offset+i]) for i in gold}
                for name, picked in choices.items():
                    if name in ("linked", "permuted"):
                        plan = follow_pair(directory, order, sizes, picked[1]+1,
                                           permutation=permutation if name == "permuted" else None)
                    else:
                        plan = promote(directory, order, sizes, picked)
                    ledger = OpenLedger(paths, 8, 4096)
                    for i in plan:
                        if ledger.open(i, 0, sizes[i], pointers[i].sha256) is None:
                            raise RuntimeError("unverified open")
                    result[name+"_rank"] = picked[1]+1
                    result[name+"_proposals"] = len(picked)
                    for n in (2, 4, 8):
                        prefix = plan[:n]
                        key = name if n == 2 else name + str(n)
                        result[key+"_full"] = int(target <= set(prefix))
                        result[key+"_hits"] = len(target.intersection(prefix))
                        result[key+"_bytes"] = sum(sizes[i] for i in prefix)
                        result[key+"_calls"] = len(prefix)
                results.append(result)
            offset += len(sources)
    return results
