"""Fixed 8B source plans under different physical read boundaries."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from atlas.benchmarks.embedding_phrase_route import PhraseRoute
from atlas.benchmarks.portable_corpus_basis import follow_pair
from atlas.benchmarks.portable_directory_replay import _inventory
from atlas.benchmarks.portable_pair_audit import orient
from atlas.benchmarks.portable_pointers import Pointers, build
from atlas.benchmarks.portable_read_session import ReadSession
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.chunk import chunk_bytes


def evidence(wiki, musique):
    """Reconstruct existing prose annotations, keyed by digest of the served source."""
    from atlas.benchmarks.embedding_2wiki import _training_panels
    from atlas.benchmarks.embedding_map_transfer import panel
    from atlas.benchmarks.embedding_sentence_audit import annotations
    from atlas.benchmarks.native_musique_navigation import _panel

    data, sixth, changed = panel(wiki, musique)
    parts = _training_panels(wiki, musique, (0, 80, 160, 240, 320), candidate_count=8192)
    _, cases, edited = _panel(musique, 0, development=True)
    changed = changed.union(edited, *(p[2] for p in parts))
    labels = annotations(wiki, [case for _, batch, _ in parts for case in batch] + sixth)
    labels.extend({s: {(0, len(data[s]))} for s in gold} for _, gold in cases)
    return [({sha256(data[k]).hexdigest(): list(v) for k, v in label.items()},
             bool(changed.intersection(label))) for label in labels]


def _read(paths, groups, *, breadth=False):
    """Record verified contiguous prefix lengths. Each span costs one call."""
    ledger = OpenLedger(paths, 8, 4096)
    ends = {}
    if breadth:
        order = [group[j] for j in range(max(map(len, groups), default=0))
                 for group in groups if j < len(group)]
    else:
        order = [span for group in groups for span in group]
    early = {}
    for span in order[:8]:
        key = span.source_id
        if (ends.get(key, 0) != span.byte_start or
                ledger.open(key, span.byte_start, span.byte_end, span.sha256) is None):
            raise RuntimeError("unverified or discontinuous source")
        ends[key] = span.byte_end
        if ledger.calls <= 4:
            early[key] = span.byte_end
    return early, ends, ledger.calls, ledger.bytes_read


def _needed(groups, label):
    """Minimum sequential prefix to cover evidence in this frozen plan, even beyond eight."""
    costs = {}
    n = 0
    for group in groups:
        for span in group:
            n += 1
            key = span.source_id
            if key in label and span.byte_end >= max(b for _, b in label[key]):
                costs.setdefault(key, n)
    return max(costs.values()) if costs.keys() == label.keys() else -1


def _ranges(paths, groups, snapshot, *, cap=None, split_lead=False):
    versions = {group[0].source_id: group[0].source_version for group in groups}

    def fetch(pin, key, version, start, end):
        if pin != snapshot or versions[key] != version:
            raise ValueError("wrong range binding")
        with paths[key].open("rb") as stream:
            stream.seek(start)
            return stream.read(end-start)

    session = ReadSession(snapshot, fetch)
    ends, early = {}, {}
    for group in groups:
        key = group[0].source_id
        candidate = dict(id=key, bytes=group[-1].byte_end, sha256=key)
        while True:
            limit = 1024 if split_lead and not session.calls else cap
            result = session.read(candidate, group, max_range=limit)
            if result is None:
                break
            start, raw = result
            if start != ends.get(key, 0):
                raise RuntimeError("noncontiguous continuation")
            ends[key] = start + len(raw)
            if session.calls <= 4:
                early[key] = ends[key]
    expected = [g[0].source_id for g in groups if ends.get(g[0].source_id) == g[-1].byte_end]
    if [r["id"] for r in session.opened] != expected:
        raise RuntimeError("wrong whole-source receipts")
    return early, ends, session.calls, session.spent


def audit(banks, labels, *, ranges=False):
    directory, rows, positions, pointers, data, _ = _inventory(banks, "fixed")
    ids = [p.source_id for p in pointers]
    sizes = [p.byte_end for p in pointers]
    graph = PhraseRoute([data[k] for k in ids])
    blob, pin = build(graph, bank_digest=directory.bank_digest, source_digests=ids)
    reader = Pointers(blob, digest=pin, bank_digest=directory.bank_digest, count=len(rows))
    units = {size: [chunk_bytes(k, data[k], max_bytes=size) for k in ids]
             for size in (1024, 2048)}
    results = []
    with TemporaryDirectory() as tmp:
        paths = {k: Path(tmp)/str(i) for i, k in enumerate(ids)}
        for key, path in paths.items():
            path.write_bytes(data[key])
        offset = 0
        for panel, (sources, _, _, questions, targets) in banks.items():
            for i, (q, gold) in enumerate(zip(questions, targets, strict=True)):
                ranked, scores = orient(directory, q, lambda idx: rows[idx])
                base = follow_pair(directory, ranked, sizes, scores["partner_rank"])
                plan = reader.extend(base, sizes)
                label, changed = labels[len(results)]
                target = {int(positions[offset+j]) for j in gold}
                if {ids[j] for j in target} != label.keys():
                    raise ValueError("misaligned evidence")
                row = dict(panel=panel, ordinal=i, changed=int(changed))
                for size, table in units.items():
                    row[f"split{size}"] = int(any(len(table[j]) > 1 for j in target))
                    row[f"cross{size}"] = int(any(
                        a < s.byte_end < b for j in target for s in table[j][:-1]
                        for a, b in label[ids[j]]))
                groups = [units[1024][j] for j in plan]
                if ranges:
                    modes = (("single", groups), ("double", groups), ("resume", groups), ("all", groups))
                else:
                    modes = (("whole", [[pointers[j]] for j in plan]),
                             ("old", [units[2048][j] for j in plan]),
                             ("serial", groups), ("breadth", groups))
                for mode, chunks in modes:
                    if ranges:
                        early, ends, calls, spent = _ranges(
                            paths, chunks, directory.bank_digest, cap={"single": 1024, "double": 2048}.get(mode),
                            split_lead=mode == "resume")
                    else:
                        early, ends, calls, spent = _read(paths, chunks, breadth=mode == "breadth")
                    if not ranges and mode != "breadth":
                        row[mode+"_needed"] = -1 if changed else _needed(chunks, label)
                    row[mode+"_calls"] = calls
                    row[mode+"_bytes"] = spent
                    row[mode+"_sources"] = int(all(ends.get(ids[j]) == sizes[j] for j in target))
                    for suffix, prefix in (("_early", early), ("_evidence", ends)):
                        row[mode+suffix] = int(not changed and all(
                            prefix.get(k, 0) >= b for k, ranges in label.items() for _, b in ranges))
                results.append(row)
            offset += len(sources)
    if len(results) != len(labels):
        raise ValueError("unexpected label count")
    return results
