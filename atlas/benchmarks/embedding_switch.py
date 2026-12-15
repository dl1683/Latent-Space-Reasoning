"""Counterfactual routing benchmark with both old and new targets always searchable.

Synthetic development only. See issue 6, comment 7730918921.
Use the frozen 8B setup in embedding_2wiki. Batch the 96 questions, original
documents in key order and changed documents in key order as a single
stable length sort with the corresponding question and document prompts.
Call summarize(replay(encode_documents, encode_query)).
For the assignment sweep in issue 6 comment 7731173425 use seed 17, 43,
or 91 in BOTH replay and summarize, projection_rank 512 or 128, and
check_hints=True. Keep the original frozen vectors and batch only new
dispatch strings, deduplicated in seed, phase and source key order.
"""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from atlas.benchmarks.embedding_edit_probe import locator
from atlas.benchmarks.embedding_snapshot import EmbeddingWriter
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas


def panel(edited, *, seed=None):
    """Only the dispatch assignment changes. Opaque keys stay fixed across versions."""
    towns = "Ashford Tiverton Glenwood Fairhaven Redhill Westport Brockton Middleton".split()
    events = ("spring bird count", "quilt exhibition", "chamber recital", "canoe race",
              "seed exchange", "pottery workshop", "school reunion", "poetry reading",
              "street parade", "chess tournament", "farmers market", "garden tour")
    names = "Alder Beacon Copper Dolphin Elm Fir Garnet Hazel Iris Juniper Kite Lotus".split()
    routes = "Basin Canyon Dune Estuary Fen Grove Heath Inlet Lake Meadow Oak Ridge Sands Vale Wood Yard".split()
    places = "Arch Barn Chapel Dock Exchange Fountain Gate Hall Inn Jetty Lodge Museum Pier School Tower Wharf".split()
    streets = "Brook Crown Dawn Eagle Fern Gold High Ivory Jade King Lime Maple".split()

    def key(kind, i):
        return sha256(f"switch-v1/{kind}/{i}".encode()).hexdigest()

    assignments = list(range(192))
    controls = set(range(0, 96, 3))
    if seed is not None:
        # Shuffle which service is assigned, preserving all competing notices.
        assignments.sort(key=lambda j: key(f"assignment/{seed}", j))
        controls = set(sorted(range(96), key=lambda i: key(f"control/{seed}", i))[:32])
    data, cases = {}, []
    for i, (town, event) in enumerate((t, e) for t in towns for e in events):
        answers = []
        for j in assignments[2 * i:2 * i + 2]:
            u = (73*j + 37) % 192
            v = (107*j + 51) % 192
            route = f"{names[u // 16]} {routes[u % 16]}"
            place = f"{streets[v // 16]} {places[v % 16]}"
            data[key("trip", j)] = f"{route} service departs from {place}. Be there ten minutes early."
            data[key("lost", j)] = f"Lost property from the {route} service is kept at the central office."
            answers.append((route, key("trip", j), place.encode()))
        switched = i not in controls
        route, target, answer = answers[int(edited and switched)]
        data[key("dispatch", i)] = f"For the {event} in {town}, volunteers take the {route} service."
        data[key("public", i)] = f"Visitors to the {event} in {town} can park for free after noon."
        question = f"Where does the transport for volunteers at the {town} {event} leave from?"
        cases.append((question, key("dispatch", i), target, answer, switched))
    return {k: v.encode() for k, v in sorted(data.items())}, cases


class Routes:
    """Compare readers from a common first verified lead, without another model call."""

    def __init__(self, rank, sources=None):
        """Omit sources to run all latent policies without an explicit graph."""
        from atlas.benchmarks.native_follow import FollowIndex, NavigationIndex, PhraseGraph

        import torch

        rank._binding.validate()
        self.rank = rank
        rows = rank._follow._rows.documents
        self.energy = torch.zeros(rows.codes.shape[1])
        for codes, scales in zip(rows.codes.split(1024), rows.scales.split(1024), strict=True):
            self.energy += (codes.float() * scales[:, None]).square().sum(dim=0)
        self.positions = {p: i for i, p in enumerate(rank._pointers)}
        self.links = None
        if sources is None:
            return
        graph = PhraseGraph(NavigationIndex(FollowIndex(rank._pointers, sources)), sources)
        order = {p: i for i, p in enumerate(graph.index.pointers)}
        indices = [order[p] for p in rank._pointers]
        self.links = graph.links[indices][:, indices].tocsr()

    def propose(self, lead, k, policy):
        import torch

        rank = self.rank
        rank._binding.validate()
        if policy == "centered":
            return rank._follow.neighbors(lead, k=k)
        if policy == "joint":
            return rank.neighbors(lead, k=k)
        i = self.positions[lead]
        if policy == "graph":
            if self.links is None:
                raise ValueError("graph control requires source data")
            scores = torch.from_numpy(self.links.getrow(i).toarray()[0])
        elif policy in ("delta", "adjusted"):
            joint = rank._rows.documents
            centered = rank._follow._rows.documents
            anchor = centered.codes[i].float() * centered.scales[i]
            if policy == "adjusted":
                # Exploratory after inspecting the initial synthetic failure.
                # The shared basis is a centered SVD. Column energy approximates
                # the diagonal of the Gram matrix after int8 rounding.
                anchor = anchor / (self.energy + .01)
            scores = joint.project(anchor) - centered.project(anchor)
        else:
            raise ValueError("unknown proposal policy")
        return rank._select(scores, k, lead.source_id)

    def read(self, paths, question, vector, *, fourth_only=False):
        """Optionally retain the first three plan reads for the exploratory control."""
        from atlas.benchmarks.verified_opens import read_ranked

        plan = self.rank.plan(vector, max_opens=4, max_bytes=2048, candidate_limit=128)
        validate = self.rank._binding.validate
        policies = ("plan", "centered", "joint", "delta", "adjusted")
        if self.links is not None:
            policies += ("graph",)
        for policy in policies:
            ledger = OpenLedger(paths, 4, 2048)

            def follow(opened):
                if len(opened) != 1:
                    return None
                lead = opened[0][0]
                if not fourth_only:
                    return self.propose(lead, 3, policy)
                candidates = self.propose(lead, 4, policy)
                slot = tuple(p for p in candidates if p not in plan[:3])[:1]
                return plan[1:3] + slot + plan[3:]

            pairs = read_ranked(ledger, question, lambda _: plan, validate=validate,
                                replan=None if policy == "plan" else follow)
            yield policy, pairs


def replay(encode_documents, encode_query, *, seed=None, projection_rank=512, check_hints=False):
    """Return verified read traces by phase. Source IDs are stable, pointers are not."""
    atlas = Atlas()
    old, cases = panel(False, seed=seed)
    queries = {q: encode_query(q) for q, *_ in cases}
    results = []
    with TemporaryDirectory() as tmp:
        directory = Path(tmp) / "index"
        paths = {k: Path(tmp) / k for k in old}
        writer = EmbeddingWriter(atlas, directory, encode_documents)
        prior = {}
        for edited in (False, True, False):
            data, tasks = panel(edited, seed=seed)
            changes = [(k, v) for k, v in data.items() if prior.get(k) != v]
            for k, v in changes:
                paths[k].write_bytes(v)
            atlas.maintain(add_or_edit_sources=changes, persist_dir=directory)
            rank, work = writer.bind(data, mode="joint_then_centered", int8=True, projection_rank=projection_rank)
            expected = {(k, 0, len(v), sha256(v).hexdigest()) for k, v in data.items()}
            if {locator(p) for p in rank._pointers} != expected:
                raise ValueError("expected exactly one current span per source")
            routes = Routes(rank, data)
            if check_hints:
                from atlas.benchmarks.embedding_link_hints import LinkHints

                hints = LinkHints(rank, data)
                for p in rank._pointers:
                    if hints.neighbors(p) != routes.propose(p, 3, "graph"):
                        raise ValueError("compact routing order differs from graph")
            traces = {}
            for q, _, target, answer, _ in tasks:
                for policy, pairs in routes.read(paths, q, queries[q]):
                    if any(raw != data[p.source_id] for p, raw in pairs):
                        raise ValueError("stale evidence")
                    order = tuple(p.source_id for p, _ in pairs)
                    if any(p.source_id == target and answer not in raw for p, raw in pairs):
                        raise ValueError("incorrect departure notice")
                    traces[policy, q] = order
                if check_hints:
                    opened = hints.read(q, OpenLedger(paths, 4, 2048), queries.__getitem__)
                    if tuple(p.source_id for p, _ in opened) != traces["graph", q]:
                        raise ValueError("compact reader changed the graph read sequence")
            results.append((work, traces))
            prior = data
    return results


def summarize(results, *, seed=None):
    """Count old hits, current hits, hits on both, and former target reads after edits."""
    (_, before), (_, after), (_, restored) = results
    rows = {}
    cases = panel(False, seed=seed)[1], panel(True, seed=seed)[1]
    for policy in sorted({name for name, _ in before}):
        for k in (2, 4):
            for original, revised in zip(*cases, strict=True):
                q, dispatch, old, _, switched = original
                current = revised[2]
                prior = before[policy, q][:k]
                now = after[policy, q][:k]
                a = dispatch in prior and old in prior
                b = dispatch in now and current in now
                key = policy, k, switched
                counts = rows.setdefault(key, [0, 0, 0, 0])
                counts[0] += a
                counts[1] += b
                counts[2] += a and b
                counts[3] += switched and old in now
    return rows, before == restored
