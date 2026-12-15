"""Independent public edit/revert check predeclared in issue 6, comment 7730805077."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from atlas.benchmarks.embedding_edit_probe import capture_neighbors, compare_neighbors, locator
from atlas.benchmarks.embedding_snapshot import EmbeddingWriter
from atlas.benchmarks.native_session import bind_embeddings
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas


PASSAGES = (
    "Volunteers for the spring bird count should follow the meeting instructions for the Heron Reach survey.",
    "The Heron Reach survey starts at Mill Wharf. Please gather beside the wooden steps before dawn.",
    "The restoration of the town hall clock is part of the brass dial project.",
    "Nina Bell is the conservator responsible for all repairs on the brass dial project.",
    "The mobile bakery visits the park as part of the Orchard circuit.",
    "The Orchard circuit runs on Thursday. All stops accept cash and cards.",
    "The winter bird count begins at the visitor centre. Volunteers can borrow binoculars.",
    "The riverside walking group meets at Cedar Pier after lunch on Sunday.",
    "Fishing boats unload at Mill Wharf each morning when the tide comes in.",
    "The bird hospital needs volunteers to wash towels and prepare food.",
    "The church clock has been sent to Oliver Marsh for cleaning.",
    "A new exhibition of brass instruments opens at the town hall this month.",
    "The bakery on Park Street closes on Monday for maintenance.",
    "The mobile library visits the school every Tuesday afternoon.",
    "The orchard sells apples and pears from a stall near the gate.",
    "The ferry captain records the depth of the channel on each crossing.",
    "Families may reserve a picnic table by calling the park office.",
    "Wooden furniture in the reading room was restored by Nina Bell last year.",
    "The weaving club has ordered blue wool for its next workshop.",
    "Gardeners should prune the roses after the last frost of winter.",
    "The museum lends framed prints to local schools for a term.",
    "The community choir is rehearsing a new arrangement for the autumn festival.",
    "Cyclists can leave their bicycles in the covered shelter behind the station.",
    "The swimming pool has set aside two lanes for lessons on Saturday morning.",
)
REPLACEMENT = "The Heron Reach survey starts at Cedar Pier. Please gather beside the ticket office before dawn."
CASES = (
    ("Where should volunteers for the spring bird count meet?", "ab", b"Mill Wharf", b"Cedar Pier"),
    ("Who restores the town hall clock?", "cd", b"Nina Bell", b"Nina Bell"),
    ("Which day does the mobile bakery visit the park?", "ef", b"Thursday", b"Thursday"),
)


def replay(encode_documents, encode_query):
    """Use embedding_2wiki's frozen encoder conventions. Timings include callback cost.

    Return per-phase (neighborhoods, reads, work, seconds), edit shifts and
    exact recovery of ordered neighbors and reads by locator. Each read entry
    holds ordered locators, verified support and bytes charged. Model inputs
    for a batched replay are the CASES questions followed by PASSAGES and
    REPLACEMENT, sorted together by prompt length with role-specific prompts.
    """
    options = dict(mode="joint_then_centered", int8=True, projection_rank=16)
    data = {chr(97 + i): s.encode() for i, s in enumerate(PASSAGES)}
    queries = {q: encode_query(q) for q, *_ in CASES}
    atlas = Atlas()
    with TemporaryDirectory() as tmp:
        paths = {name: Path(tmp) / name for name in data}
        directory = Path(tmp) / "index"
        writer = EmbeddingWriter(atlas, directory, encode_documents)
        results = []
        for phase in ("original", "edit", "revert"):
            edited = phase == "edit"
            data["b"] = (REPLACEMENT if edited else PASSAGES[1]).encode()
            changes = list(data.items()) if not results else [("b", data["b"])]
            for key, raw in changes:
                paths[key].write_bytes(raw)
            start = perf_counter()
            atlas.maintain(add_or_edit_sources=changes, persist_dir=directory)
            maintained = perf_counter()
            rank, work = writer.bind(data, **options)
            bound = perf_counter()
            if not results:
                anchors = sorted(locator(p) for p in rank._pointers if p.source_id != "b")
            snapshot = capture_neighbors(rank, anchors, k=8)
            expected = {(k, 0, len(raw), sha256(raw).hexdigest()) for k, raw in data.items()}
            if snapshot.census != expected:
                raise ValueError("expected one current complete span per source")
            reads = {}
            for view, table in (("joint", rank), ("centered", rank._follow)):
                read = table.evidence_reader(queries.__getitem__)
                for q, pair, old, new in CASES:
                    ledger = OpenLedger(paths, 4, 2048)
                    opened = read(q, ledger)
                    verified = {p.source_id: raw for p, raw in opened}
                    if ledger.rejected or any(data[k] != raw for k, raw in verified.items()):
                        raise ValueError("unexpected evidence bytes")
                    target = new if edited else old
                    supported = pair[0] in verified and target in verified.get(pair[1], b"")
                    reads[view, pair] = (tuple(locator(p) for p, _ in opened), supported, ledger.bytes_read)
            times = dict(maintain=maintained - start, bind=bound - maintained)
            if edited:
                start = perf_counter()
                fresh = bind_embeddings(atlas, directory, data, encode_documents, **options)
                times["rebind"] = perf_counter() - start
                if capture_neighbors(fresh, anchors, k=8) != snapshot:
                    raise ValueError("rebind changed neighbors")
                # Ephemeral comparison only. Never persist a receipt with this dummy digest.
                if fresh.export(runtime_sha256="1" * 64) != rank.export(runtime_sha256="1" * 64):
                    raise ValueError("rebind changed serving snapshot")
            results.append((snapshot, reads, work, times))
        before, after, back = results
        drift = compare_neighbors(before[0], after[0], edited_sources=("b",))
        return results, drift, before[:2] == back[:2]
