"""Compare current and stale relations after a versioned four-bit bank update."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.embedding_mentions import compile_mentions
from atlas.benchmarks.embedding_phrase_route import PhraseRoute
from atlas.benchmarks.portable_directory import Directory
from atlas.benchmarks.portable_directory_replay import _inventory
from atlas.benchmarks.portable_pointer_expansion import expand
from atlas.benchmarks.portable_phrase_revision import PhraseState
from atlas.benchmarks.portable_pointers import build
from atlas.benchmarks.portable_residual import Refinement, export
from atlas.benchmarks.verified_opens import OpenLedger


def replay(banks, before, after):
    """The two switch banks must use identical logical order, queries and lead IDs."""
    if len(before[0]) != len(after[0]) or not np.array_equal(before[3], after[3]):
        raise ValueError("unaligned edits")
    results = []
    # The two dispatch targets include one changed source and one still searchable trip.
    changed = {i for i, pair in enumerate(zip(before[0], after[0])) if pair[0] != pair[1]}
    for edited, bank in enumerate((before, after)):
        directory, rows, positions, pointers, data, stats = _inventory({**banks, "switch": bank}, "fixed")
        keys = [p.source_id for p in pointers]
        pin = directory.bank_digest
        reference, digest = export(directory, rows, bank_digest=pin, residual=False)
        if not edited:
            store = Refinement(directory, reference, digest=digest)
            old_keys, old_positions = keys, positions
        else:
            previous = set(old_keys)
            added = {k: rows[i] for i, k in enumerate(keys) if k not in previous}
            if len(added) != len(changed):
                raise ValueError("ambiguous version keys")
            (db, dp), (blob, receipt) = store.revise(
                added, compile_mentions(pointers, data), removed=previous.difference(keys),
                prior_keys=old_keys, row_keys=keys, bank_digest=pin)
            updated = Directory(db, digest=dp, bank_digest=pin)
            if (blob != reference or receipt != digest or updated.key_digest != directory.key_digest
                    or not all(np.array_equal(getattr(directory, k), getattr(updated, k))
                               for k in ("codes", "indices", "indptr", "tables"))):
                raise RuntimeError("disagreement with clean build")
            directory, store = updated, Refinement(updated, blob, digest=receipt)
        sizes = [p.byte_end for p in pointers]
        clean = PhraseRoute([data[k] for k in keys])
        state = (PhraseState(keys, data) if not edited else
                 PhraseState(keys, {k: data[k] for k in added}, prior=state))
        graph = state.links
        if not all(np.array_equal(getattr(graph, k), getattr(clean.links, k))
                   for k in ("indptr", "indices", "data")):
            raise RuntimeError("different phrase graph")
        packed = build(state, bank_digest=pin, source_digests=keys)
        if packed != build(clean, bank_digest=pin, source_digests=keys):
            raise RuntimeError("different packed pointers")
        if not edited:
            original = graph
        mapping = old_positions[np.argsort(positions)]
        stale = original[mapping][:, mapping].tocsr()
        switch = positions[-len(bank[0]):]
        with TemporaryDirectory() as tmp:
            paths = {i: Path(tmp)/str(i) for i in range(len(keys))}
            for i, key in enumerate(keys):
                paths[i].write_bytes(data[key])
            for ordinal, (q, gold, other) in enumerate(zip(bank[3], bank[4], (before, after)[1-edited][4],
                                                           strict=True)):
                replacement = gold != other
                if replacement and (len(gold & other & changed) != 1 or len(gold ^ other) != 2):
                    raise ValueError("unexpected switch")
                target = {int(switch[i]) for i in gold}
                obsolete = {int(switch[i]) for i in other-gold}
                order = directory.route(q, store.gather)
                base = directory.plan(order, sizes)
                row = dict(ordinal=ordinal, edited=edited, changed=int(replacement),
                           lead_hit=int(base[0] in target), in_pool=int(target.issubset(order)))
                for arm, edges in (("base", None), ("current", graph), ("stale", stale)):
                    plan = base if edges is None else expand(base, sizes, edges, policy="lead", matched=True)
                    ledger = OpenLedger(paths, len(base), sum(sizes[i] for i in base))
                    for i in plan:
                        if ledger.open(i, 0, sizes[i], keys[i]) is None:
                            raise RuntimeError("unverified read")
                    row[arm+"_full"] = int(target.issubset(plan))
                    row[arm+"_other"] = int(bool(obsolete.intersection(plan)))
                    row[arm+"_calls"], row[arm+"_bytes"] = ledger.calls, ledger.bytes_read
                results.append(row)
    return dict(sources=stats["sources"], added=len(added), kept=len(keys)-len(added),
                directory=len(db), store=len(blob), rescored=state.rescored,
                pointers=len(packed[0])), results
