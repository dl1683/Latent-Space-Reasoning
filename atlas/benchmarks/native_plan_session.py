"""Serial host adapter for one question over a pinned whole-source inventory."""
from secrets import token_hex

from atlas.benchmarks.portable_read_session import ReadSession


class PlanSession:
    """A trusted host keeps the packet, pointers and range reader for the entire exchange."""

    def __init__(self, packet, pointers, snapshot, fetch):
        self._packet = packet
        self._sources = {}
        seen = set()
        for i, size in packet.costs:
            if i >= len(pointers):
                raise ValueError("missing packet position")
            p = pointers[i]
            if p.byte_start != 0 or p.byte_end != size or p.source_id in seen:
                raise ValueError("expected unique whole-source pointers with matching costs")
            self._sources[i] = p
            seen.add(p.source_id)
        self._reader = ReadSession(snapshot, fetch, calls=len(packet.baseline), max_bytes=packet.budget)
        self._phase = "new"
        self._request = token_hex(16)

    @property
    def opened(self):
        return self._reader.opened

    @property
    def costs(self):
        return self._reader.calls, self._reader.spent

    def _read(self, positions):
        verified = []
        for i in positions:
            p = self._sources[i]
            candidate = dict(id=p.source_id, bytes=p.byte_end, sha256=p.sha256)
            result = self._reader.read(candidate, (p,))
            if result is None:
                raise RuntimeError("duplicate or over-budget source")
            verified.append((i, result[1]))
        return tuple(verified)

    def start(self):
        """Return a request ID, encoded packet and verified prefix as (position, bytes) pairs."""
        if self._phase != "new":
            raise RuntimeError("already started")
        self._phase = "closed"
        prefix = self._read(self._packet.prefix)
        self._phase = "offered"
        return self._request, self._packet.encode(), prefix

    def finish(self, request, action):
        """Reject stale or illegal choices before further I/O. A fetch attempt is final."""
        if self._phase != "offered":
            raise RuntimeError("no pending offer")
        if type(request) is not str or request != self._request:
            raise ValueError("wrong request")
        plan = self._packet.resolve(action)
        self._phase = "closed"
        return self._read(plan[len(self._packet.prefix):])


def audit(banks):
    """Exercise the host against cached sources and a simulated external JSON client."""
    import json
    from atlas.benchmarks.embedding_phrase_route import PhraseRoute
    from atlas.benchmarks.native_plan_packet import Packet
    from atlas.benchmarks.portable_corpus_basis import follow_pair
    from atlas.benchmarks.portable_directory_replay import _inventory
    from atlas.benchmarks.portable_pair_audit import orient
    from atlas.benchmarks.portable_pointers import Pointers, build
    from atlas.benchmarks.portable_seed_policy import select

    directory, rows, positions, pointers, data, _ = _inventory(banks, "fixed")
    sizes = [p.byte_end for p in pointers]
    graph = PhraseRoute([data[p.source_id] for p in pointers])
    blob, pin = build(graph, bank_digest=directory.bank_digest, source_digests=[p.sha256 for p in pointers])
    table = Pointers(blob, digest=pin, bank_digest=directory.bank_digest, count=len(rows))

    def fetch(snapshot, key, version, start, end):
        if snapshot != directory.bank_digest or version != "1":
            raise ValueError("snapshot drift")
        return data[key][start:end]

    offset = 0
    for panel, (sources, _, _, queries, targets) in banks.items():
        for ordinal, (query, gold) in enumerate(zip(queries, targets, strict=True)):
            order, scores = orient(directory, query, lambda ids: rows[ids])
            plan = follow_pair(directory, order, sizes, scores["partner_rank"])
            base = table.extend(plan, sizes)
            packet = Packet.build(plan, base, sizes, table.neighbors)
            result = dict(panel=panel, ordinal=ordinal)
            completed = {}
            for name in ("base", "abstain", "fused"):
                host = PlanSession(packet, pointers, directory.bank_digest, fetch)
                request, payload, prefix = host.start()
                preview = Packet.decode(payload)
                if name == "fused":
                    proposed = tuple(select(order, plan, sizes, table, preserve=False))
                    action = preview.action_for(proposed)
                    result["fused_action"] = -1 if action == "base" else len(action)
                else:
                    action = "base" if name == "base" else []
                    proposed = preview.resolve(action)
                response = json.loads(json.dumps([request, action]))
                suffix = host.finish(*response)
                actual = tuple(i for i, _ in prefix + suffix)
                if (actual != proposed or host.costs != (len(actual), sum(sizes[i] for i in actual))
                        or [r["id"] for r in host.opened] != [pointers[i].source_id for i in actual]):
                    raise RuntimeError("verified plan mismatch")
                result[name+"_calls"], result[name+"_bytes"] = host.costs
                completed[name] = actual
            target = {int(positions[offset+i]) for i in gold}
            for name, actual in completed.items():
                result[name+"_full"] = int(target.issubset(actual))
            yield result
        offset += len(sources)
