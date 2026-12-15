"""Controlled routing through two distant assignments over public TRAIN articles.

Use a fresh fit for this comparison. Both panels draw only from the fit side
of the MuSiQue development split. These are constructed lookup tasks, not
natural MuSiQue questions. No model weights, inference or optimization here.
"""
from hashlib import sha256
from itertools import permutations

from atlas.benchmarks.native_answer_loss import _writer_windows
from atlas.benchmarks.native_musique_navigation import _normalize, _panel
from atlas.benchmarks.native_value_index import EvidencePlan, ValueBuilder
from atlas.engine import Atlas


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


def _assignments(articles, pointers, desks, codes, *, reorder, temperature, weight):
    """Three questions per world. Neither endpoint nor the world alone fixes the target."""
    candidates = [p for p in pointers if p.byte_start == 0 and p.byte_end == len(articles[p.source_id])]
    if len(candidates) < 3:
        raise ValueError("need three whole articles in the interior")
    # Avoid making the first three table positions the three possible answers.
    choices = sorted(candidates, key=lambda p: sha256(("route:" + p.source_id).encode()).digest())[:3]
    titles = [articles[p.source_id].decode().split("\n", 1)[0] for p in choices]
    names = ("assignments", *articles, "directory")
    docs = [v.decode() for v in articles.values()]
    questions = [f"Which article is assigned to the {desk} desk? Follow its code in the directory." for desk in desks]
    desk_order = (1, 2, 0) if reorder else (0, 1, 2)
    code_order = (2, 0, 1) if reorder else (0, 1, 2)
    for shift in range(3):
        keys = [(i + shift) % 3 for i in range(3)]
        start = "\n".join(f"{desks[i]} desk uses code {codes[keys[i]]}." for i in desk_order)
        for order in permutations(range(3)):
            end = "\n".join(f"Code {codes[i]} selects the article «{titles[order[i]]}»." for i in code_order)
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
    for offset, desks, codes in ((0, ("Amber", "Birch", "Cedar"), "ABC"),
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
