"""Public routing diagnostic. Run python -m atlas.benchmarks.native_region_navigation.

Shortlist coverage only. No retrieval of source bytes at serving, no answer
quality claim. Grading separately checks the hash of each returned pointer.
See native_code_navigation for limitations of these 47 development cases.
Use --prose separately to query by the 256 bytes before each marked
citation in the stripped Markdown fixture. This gives away source context.
"""
import argparse
from hashlib import sha256
import json
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.native_code_navigation import REV, _cases, _citations, _mask_docstrings, _paraphrase, _public_files
from atlas.benchmarks.native_follow import FollowIndex, NavigationIndex
from atlas.benchmarks.native_session import bind_navigation
from atlas.chunk import redact_source_bytes_v3
from atlas.engine import Atlas


def run(mask, *, prose=False):
    raw = _public_files(prose=prose)
    if prose:
        if mask:
            raise ValueError("docstring masking requires code")
        raw, cases = _citations(raw)
    else:
        cases = _paraphrase(list(_cases(raw)))
    data = {k: redact_source_bytes_v3(_mask_docstrings(v) if mask else v)[0] for k, v in raw.items()}
    if prose:
        cases = [(data[f][max(0, start - 256):start].decode(errors="ignore"), (f, start, end), d)
                 for _, (f, start, end), d in cases]
    for _, call, definition in cases:
        for source, start, end in (call, definition):
            if data[source][start:end] != raw[source][start:end]:
                raise ValueError("target changed during sanitization")
    atlas = Atlas()
    with TemporaryDirectory() as directory:
        atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
        navigate = bind_navigation(atlas, directory, data)
        pointers = tuple(atlas.snapshot.pointers)
        control = NavigationIndex(FollowIndex(pointers, data))
        perm = np.random.default_rng(42).permutation(control.dest)

        def locate(label):
            name, start, end = label
            return {p.unit_id for p in pointers if p.source_id == name and p.byte_start <= start and p.byte_end >= end}

        labels = [(locate(c), locate(d)) for _, c, d in cases]
        if not all(c and d for c, d in labels):
            raise ValueError("unreachable target")
        size = sum(map(len, data.values()))
        result = dict(revision=REV, mask=mask, prose=prose, spans=len(pointers), cases=len(cases), source_bytes=size)
        for budget in (size // 100, size // 10):
            arms = {}
            for q, _, _ in cases:
                for method in ("bm25", "local", "region"):
                    for kind in ("alone", "linked", "shuffled"):
                        if kind == "shuffled":
                            row = control.shortlist(q, budget, method, True, _control=perm)
                        else:
                            row = navigate(q, max_bytes=budget, method=method, linked=kind == "linked")
                        arms.setdefault(method + "_" + kind, []).append(row)
            result[budget] = _grade(arms, labels, data, budget)

        # The old callable must reject even a single edit to the indexed corpus.
        atlas.maintain(add_or_edit_sources=[(next(iter(data)), b"replacement")])
        try:
            navigate(cases[0][0], max_bytes=budget)
        except RuntimeError as exc:
            if "Atlas generation changed" not in str(exc):
                raise
        else:
            raise RuntimeError("retired index answered")
        return result


def _grade(arms, labels, data, budget):
    metrics, paired = {}, {}
    for arm, rows in arms.items():
        sizes, choices = [], []
        for row in rows:
            ids = {p.unit_id for p in row}
            size = sum(p.byte_end - p.byte_start for p in row)
            if len(row) != len(ids) or size > budget:
                raise ValueError("duplicate or over budget")
            for p in row:
                if sha256(data[p.source_id][p.byte_start:p.byte_end]).hexdigest() != p.sha256:
                    raise ValueError("bad pointer")
            choices.append(ids)
            sizes.append(size)
        hits = np.array([[(bool(c & row), bool(d & row)) for c, d in labels] for row in choices])
        both = hits.all(axis=2)
        paired[arm] = both.diagonal()
        metrics[arm] = dict(caller=int(hits[:, :, 0].trace()), definition=int(hits[:, :, 1].trace()),
                            both=int(both.trace()), mean_bytes=float(np.mean(sizes)),
                            wrong_query_both=float(both.sum() - both.trace()) / (len(labels) - 1))
    for arm, success in paired.items():
        metrics[arm]["region_linked_wins"] = int((paired["region_linked"] & ~success).sum())
        metrics[arm]["region_linked_losses"] = int((~paired["region_linked"] & success).sum())
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prose", action="store_true")
    args = parser.parse_args()
    for masked in ((False,) if args.prose else (False, True)):
        print(json.dumps(run(masked, prose=args.prose)), flush=True)
