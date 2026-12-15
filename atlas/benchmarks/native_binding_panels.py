"""Controlled routing through two distant assignments over public TRAIN articles.

Use a fresh fit for this comparison. Both panels draw only from the fit side
of the MuSiQue development split. These are constructed lookup tasks, not
natural MuSiQue questions. No model weights, inference or optimization here.
"""
from hashlib import sha256
from itertools import permutations
from math import gcd

from atlas.benchmarks.native_answer_loss import _writer_windows
from atlas.benchmarks.native_musique_navigation import _normalize, _panel
from atlas.benchmarks.native_value_index import EvidencePlan, ValueBuilder
from atlas.engine import Atlas

_FIT_DESKS = ("Amber", "Birch", "Cedar")
_FIT_CODES = "ABC"


def _articles(data, changed):
    titles, bodies = set(), set()
    for name, raw in sorted(data.items()):
        if name in changed:
            continue
        title, _, body = raw.decode().partition("\n")
        t, b = _normalize(title), _normalize(body)
        if not t or not b or t in titles or b in bodies:
            continue
        titles.add(t)
        bodies.add(b)
        yield name, raw


def _destinations(articles, pointers):
    candidates = [p for p in pointers if p.byte_start == 0 and p.byte_end == len(articles[p.source_id])]
    if len(candidates) < 3:
        raise ValueError("need three whole articles in the interior")
    return sorted(candidates, key=lambda p: sha256(("route:" + p.source_id).encode()).digest())


def _assignments(articles, pointers, desks, codes, *, reorder, temperature, weight, choices=None, balanced=False):
    """Three questions per world. Neither endpoint nor the world alone fixes the target."""
    if choices is None:
        choices = _destinations(articles, pointers)[:3]
    titles = [articles[p.source_id].decode().split("\n", 1)[0] for p in choices]
    names = ("assignments", *articles, "directory")
    docs = [v.decode() for v in articles.values()]
    questions = [f"Which article is assigned to the {desk} desk? Follow its code in the directory." for desk in desks]
    desk_order = (1, 2, 0) if reorder else (0, 1, 2)
    code_order = (2, 0, 1) if reorder else (0, 1, 2)
    for shift in range(3):
        keys = [(i + shift) % 3 for i in range(3)]
        for offset in range(3 if balanced else 1):
            lines = desk_order[offset:] + desk_order[:offset]
            start = "\n".join(f"{desks[i]} desk uses code {codes[keys[i]]}." for i in lines)
            for order in permutations(range(3)):
                # Fixed title order makes the six mappings indistinguishable
                # without their code labels. Keep every mapping equally often.
                directory = sorted(code_order, key=lambda i: titles[order[i]]) if balanced else code_order
                end = "\n".join(f"Code {codes[i]} selects the article «{titles[order[i]]}»." for i in directory)
                labels = {}
                for question, key in zip(questions, keys, strict=True):
                    answer = choices[order[key]]
                    labels[question] = (answer,), tuple(p for p in pointers if p != answer)
                plan = EvidencePlan(names, pointers, labels, temperature, weight)
                yield [start, *docs, end], plan


def binding_panels(reader, path, *, temperature, weight, capacity=8160, max_corpus_tokens=50000):
    """Return (fit, transfer, reordered_transfer) for a (3, 6) binding grid.

    Use capacity=max_total_tokens minus writer seed count. Pass only fit to
    binding_step. Evaluate both transfer orders with check_binding_transfer
    and training_worlds=fit. Compare predictions by question and grid cell.
    The model sees framed texts only. Choices and rivals cover every indexed
    interior pointer. Endpoint windows supply context but cannot be returned.
    The binding graph checks token invariance for all cells before any write.
    """
    data, _, changed, _ = _panel(path, 0, training=True, development=True)
    articles = list(_articles(data, changed))
    if len(articles) < 640:
        raise ValueError("insufficient independent articles")
    result = []
    for offset, desks, codes in ((0, _FIT_DESKS, _FIT_CODES),
                                 (320, ("Delta", "Elm", "Flint"), "XYZ")):
        block = dict(articles[offset:offset + 320])
        atlas = Atlas()
        atlas.maintain(add_or_edit_sources=list(block.items()))
        pointers = tuple(atlas.snapshot.pointers)
        # The first document fixes all interior offsets. The final document
        # may change the number of windows. The binding graph rechecks
        # the exact final layout before the first prefill.
        def make(pool, reorder=False):
            return _assignments(block, pool, desks, codes, reorder=reorder, temperature=temperature, weight=weight)

        docs, plan = next(make(pointers))
        ids, offsets = reader._framed_cpu_ids(docs, max_total_tokens=max_corpus_tokens, with_offsets=True)
        windows = list(_writer_windows(ids, reader.sink_len, capacity))
        if len(windows) < 3:
            raise ValueError("insufficient windows for binding")
        coverage = windows[0].shape[1], ids.shape[1] - windows[-1].shape[1] + reader.sink_len
        builder = ValueBuilder(reader, ids, docs, plan.names, pointers, coverage=coverage, offsets=offsets)
        pool = tuple(p for p, _, _ in builder.spans)
        result.append(list(make(pool)))
        if offset:
            result.append(list(make(pool, reorder=True)))
    return tuple(result)


def binding_fit_batches(fit, *, balance_order=False):
    """Yield one balanced cycle of grids from binding_panels' fit only.

    Default 3×6 grids replace one ordinary binding_step at the same
    question count. Keep the full pointer objective for the comparison.
    Compare equal numbers of steps with repeatedly fitting the original
    grid. Record all grids actually used for the transfer overlap check.
    Only whole interior articles can be destinations. A complete cycle
    weights them equally even when their count is not divisible by three.

    With balance_order=True use grid=(9, 6) in binding_step. This triples
    question exposures per step. Use binding_order_pairs to isolate the
    directory layout at equal exposure. Keep transfer evaluation unchanged.
    """
    if type(balance_order) is not bool:
        raise ValueError("balance_order must be boolean")
    if len(fit) != 18:
        raise ValueError("expected the original fit grid")
    docs, plan = fit[0]
    articles = dict(zip(plan.names[1:-1], (d.encode() for d in docs[1:-1]), strict=True))
    candidates = _destinations(articles, plan.pointers)
    size = len(candidates)
    options = dict(temperature=plan.temperature, weight=plan.weight, reorder=False)
    if list(_assignments(articles, plan.pointers, _FIT_DESKS, _FIT_CODES, **options)) != list(fit):
        raise ValueError("expected the original fit grid, never a transfer grid")
    for step in range(size // gcd(size, 3)):
        choices = [candidates[(3 * step + i) % size] for i in range(3)]
        yield list(_assignments(articles, plan.pointers, _FIT_DESKS, _FIT_CODES,
                                choices=choices, balanced=balance_order, **options))


def binding_order_pairs(fit):
    """Yield (code order, title order) grids for two independent fits.

    Use one binding_step per arm with grid=(9, 6) and the same initial
    parameters, optimizer settings and step count. Both rotate the desk
    list. Only the directory line order differs, including identical
    assignment labels in corresponding cells. Compare the same transfer
    grids. Verify token costs for the admitted tokenizer before fitting.
    """
    for by_title in binding_fit_batches(fit, balance_order=True):
        by_code = []
        for docs, plan in by_title:
            # The rendered lines begin with distinct "Code A", "Code B",
            # "Code C" prefixes. Preserve all other text byte for byte.
            lines = docs[-1].split("\n")
            if len(lines) != 3:
                raise ValueError("expected three directory lines")
            by_code.append(([*docs[:-1], "\n".join(sorted(lines))], plan))
        yield by_code, by_title


def crossed_binding_orders(transfer):
    """Expand the canonical 3×6 transfer grid into one 9×18 evaluation grid.

    Independently rotate desk and directory lines. The first list can no
    longer reveal the order of the second. Pass the returned worlds to
    check_binding_transfer with grid=(9, 18). Use only for evaluation.
    """
    if len(transfer) != 18:
        raise ValueError("expected the complete 3 by 6 transfer grid")

    def rotate(text, shift):
        lines = text.split("\n")
        if len(lines) != 3 or len(set(lines)) != 3:
            raise ValueError("expected three distinct assignment lines")
        return "\n".join(lines[shift:] + lines[:shift])

    worlds = []
    for row in range(3):
        for first in range(3):
            for docs, plan in transfer[6 * row:6 * (row + 1)]:
                for last in range(3):
                    worlds.append(([rotate(docs[0], first), *docs[1:-1], rotate(docs[-1], last)], plan))
    return worlds


def score_binding_orders(report):
    """Count robust answers by semantic case, never as 486 independent samples.

    Input must be the check_binding_transfer report on crossed_binding_orders.
    Each of the 54 question/assignment pairs contributes one observation per
    arm. An abstention on any order prevents all_orders_correct.
    """
    if tuple(report["grid"]) != (9, 18) or len(report["questions"]) != 3:
        raise ValueError("expected three questions over crossed binding orders")
    arms = report["questions"][0]["picks"].keys()
    counts = {arm: dict(canonical_correct=0, all_orders_correct=0, changed_pick=0,
                        lost_on_reorder=0, recovered_on_reorder=0) for arm in arms}
    for q in report["questions"]:
        if (q["picks"].keys() != arms or len(q["targets"]) != 162
                or any(len(row) != 162 for row in q["picks"].values())):
            raise ValueError("incomplete crossed predictions")
        for row in range(3):
            for col in range(6):
                ids = [(3 * row + first) * 18 + 3 * col + last for first in range(3) for last in range(3)]
                target = q["targets"][ids[0]]
                if target is None or any(q["targets"][i] != target for i in ids):
                    raise ValueError("reordering changed the target")
                for arm, picks in q["picks"].items():
                    values = [picks[i] for i in ids]
                    canonical = values[0] == target
                    correct = values.count(target)
                    summary = counts[arm]
                    summary["canonical_correct"] += int(canonical)
                    summary["all_orders_correct"] += int(correct == 9)
                    summary["changed_pick"] += int(len(set(values)) > 1)
                    summary["lost_on_reorder"] += int(canonical and correct < 9)
                    summary["recovered_on_reorder"] += int(not canonical and correct > 0)
    return dict(cases=54, orders_per_case=9, arms=counts)
