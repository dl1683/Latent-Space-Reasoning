"""Replay the whole-source reader on synthetic edits amid real distractors."""
from hashlib import sha256

from atlas.benchmarks.embedding_switch import panel
from atlas.benchmarks.joint_reader import JointReader, Source


def replay(banks, lookup, *, seed=None, edited=True):
    """Supply public distractor banks and lookup(text, 'd' or 'q') for frozen 8B rows."""
    sources = {}
    vectors = {}
    for bodies, rows, *_ in banks.values():
        for body, row in zip(bodies, rows, strict=True):
            key = sha256(body).hexdigest()
            if key in sources:
                raise ValueError("duplicate distractor")
            sources[key], vectors[key] = body, row
    additions, cases = panel(edited, seed=seed)
    _, opposite = panel(not edited, seed=seed)
    if sources.keys() & additions.keys():
        raise ValueError("key collision")
    sources.update(additions)
    vectors.update({k: lookup(t.decode(), "d") for k, t in additions.items()})
    pointers = []
    for key, body in sorted(sources.items()):
        digest = sha256(body).hexdigest()
        pointers.append(Source(key, digest, 0, len(body), digest))
    snapshot = f"switch-{seed}-{edited}"
    reader = JointReader(snapshot, pointers, sources, vectors, phrase_links=True)

    def fetch(pin, key, version, start, end):
        if pin != snapshot or sha256(sources[key]).hexdigest() != version:
            raise ValueError("stale source")
        return sources[key][start:end]

    for ordinal, (case, alternate) in enumerate(zip(cases, opposite, strict=True)):
        question, lead, target, _, changed = case
        query = lookup(question, "q")
        pool = set(reader._directory.route(query, reader._store.gather))
        before, after = (reader.read(snapshot, query, fetch, follow=mode) for mode in (False, True))
        if (before[:4] != after[:4] or len(after) > len(before)
                or sum(len(b) for _, b in after) > sum(len(b) for _, b in before)):
            raise RuntimeError("protected prefix or budget changed")
        row = dict(ordinal=ordinal, changed=changed, edited=edited,
                   outside=reader._positions[target] not in pool)
        for label, reads in (("base", before), ("follow", after)):
            ids = {p.source_id for p, _ in reads}
            row[label+"_lead"] = lead in ids
            row[label+"_full"] = {lead, target} <= ids
            row[label+"_other"] = changed and alternate[2] in ids
        yield row
