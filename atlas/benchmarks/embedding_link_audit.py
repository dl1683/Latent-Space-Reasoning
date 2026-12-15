"""Diagnose where two-read evidence coverage is lost on public development data.

Use the same inputs as embedding_link_choice.replay. Pass optional dataset
question types in case order. Groups and supports are used only for grading.
The ceilings inspect pointer metadata and gold labels. They are not achieved
reads. All reported reader successes require verified current bytes.
"""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from atlas.benchmarks.embedding_link_hints import LinkHints
from atlas.benchmarks.embedding_switch import Routes
from atlas.benchmarks.native_session import bind_embeddings
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas


def _ceilings(whole, sizes, gold, changed, lead, fallback, links, budget):
    """Every source must fit in one span because at least two are required."""
    if len(gold) < 2:
        raise ValueError("expected multi-source questions")
    possible = (len(gold) == 2 and not gold.intersection(changed)
                and gold <= whole.keys() and sum(sizes[n] for n in gold) <= budget)
    reachable = possible and lead.source_id in gold and lead == whole[lead.source_id]
    counts = Counter(questions=1, possible=int(possible), lead=int(reachable))
    if reachable:
        target, = gold - {lead.source_id}
        for width in (3, 8, 32):
            counts[f"pool{width}"] = int(whole[target] in fallback + links[:width])
    return counts


class _WideHints(LinkHints):
    """Use the identical decision rule with a different number of outgoing links."""

    def __init__(self, rank, graph, width):
        self._rank = rank
        self._graph = graph
        self._width = width

    def neighbors(self, lead):
        return self._graph.propose(lead, self._width, "graph")


def replay(data, cases, changed, encode_documents, encode_query, *, groups=None, projection_rank=512,
           encode_followup=None):
    """Measure the current gate and wider pools with the same first verified lead.

    Supply the local embedding_2wiki follow-up encoder to measure the cost
    and benefit of one extra inference. Cache by full prompt across arms.
    The conditional paired wins/losses compare with the same-width gate.
    The unrestricted controls compare against the ordinary plan. Each
    corrected link width also reports paired changes against unrestricted.
    """
    atlas = Atlas()
    results = {}
    sizes = {name: len(raw) for name, raw in data.items()}
    with TemporaryDirectory() as tmp:
        directory = Path(tmp) / "index"
        paths = {name: Path(tmp) / name for name in data}
        for name, path in paths.items():
            path.write_bytes(data[name])
        atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
        rank = bind_embeddings(atlas, directory, data, encode_documents, mode="joint_then_centered",
                               int8=True, projection_rank=projection_rank)
        hints = LinkHints(rank, data)
        graph = Routes(rank, data)
        readers = {"plan": hints, "gate": hints, "gate8": _WideHints(rank, graph, 8),
                   "gate32": _WideHints(rank, graph, 32)}
        whole = {p.source_id: p for p in rank._pointers if p.byte_start == 0 and p.byte_end == sizes[p.source_id]}
        labels = [None] * len(cases) if groups is None else groups
        for (question, gold), group in zip(cases, labels, strict=True):
            vector = encode_query(question)
            plan = rank.plan(vector, max_opens=2, max_bytes=2048, candidate_limit=128)
            if not plan:
                raise ValueError("expected an affordable lead")
            lead = plan[0]
            links = graph.propose(lead, 32, "graph")
            if hints.neighbors(lead) != links[:3]:
                raise ValueError("compact link order differs")
            opened = {}
            calls = Counter()
            cache = {}
            baselines = {}
            for name, reader in readers.items():
                policy = "plan" if name == "plan" else "gate"
                opened[name] = reader.read_choice(question, OpenLedger(paths, 2, 2048),
                                                   lambda _: vector, policy=policy)
                if name == "plan" or encode_followup is None:
                    continue
                variants = ("conditional", "conditional_residual")
                if name == "gate":
                    variants += ("conditional_global", "conditional_global_plain")
                for variant in variants:
                    arm = name.replace("gate", variant)
                    baselines[arm] = "plan" if variant.startswith("conditional_global") else name

                    def follow(text):
                        calls[arm + "_encodings"] += 1
                        if text not in cache:
                            cache[text] = encode_followup(text)
                        return cache[text]

                    opened[arm] = reader.read_choice(question, OpenLedger(paths, 2, 2048),
                                                     lambda _: vector, policy=variant,
                                                     encode_followup=follow)
            if group == "all":
                raise ValueError("reserved group name")
            counts = _ceilings(whole, sizes, gold, changed, lead, plan[1:], links, 2048)
            counts.update(calls)
            for policy, pairs in opened.items():
                if pairs[0][0] != lead:
                    raise ValueError("different first lead")
                verified = {p.source_id for p, raw in pairs if raw == data[p.source_id]}
                success = not gold.intersection(changed) and gold <= verified
                counts[policy] = int(success)
                baseline = baselines.get(policy, "plan")
                counts[policy + "_wins"] = int(success and not counts[baseline])
                counts[policy + "_losses"] = int(not success and counts[baseline])
            if encode_followup is not None:
                corrected = counts["conditional_global"]
                plain = counts["conditional_global_plain"]
                counts["correction_wins"] = int(corrected and not plain)
                counts["correction_losses"] = int(plain and not corrected)
                for width in ("", "8", "32"):
                    arm = "conditional_residual" + width
                    counts[arm + "_vs_global_wins"] = int(counts[arm] and not counts["conditional_global"])
                    counts[arm + "_vs_global_losses"] = int(not counts[arm] and counts["conditional_global"])
            for key in (("all", group) if group is not None else ("all",)):
                results.setdefault(key, Counter()).update(counts)
    return results
