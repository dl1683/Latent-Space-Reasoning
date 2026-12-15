"""Transfer check on the first public framolfese/2WikiMultihopQA TRAIN shard.

Use snapshot 73ef86d097d97c56bf2fc96db34d5abfc6156cef, train-00000-of-00002.parquet.
Pool all context paragraphs across questions, including distractors. Grade whole
unchanged supporting paragraphs. No answer, sentence labels or decomposition
are used by retrieval. This measures evidence coverage, not answer accuracy.

The 2026-12-15 comparison was frozen before scoring in issue 6, comment
7730209305. Start from the pinned TRAIN shard and the MuSiQue TRAIN file
used by embedding_musique. Pass text-only local encoders to replay().
Use Qwen/Qwen3-VL-Embedding-8B revision 2c4565515e0f265c6511776e7193b22c0968ddc7,
NF4 double quantization, BF16 compute, SDPA, left padding, no truncation.
Use the model chat template with a system and a user text message, append
the generation prompt, and L2-normalize the final token in float32. Sort
each input pool by length and batch up to 8 inputs or 1200 padded tokens.
System messages by role, with no surrounding quotation marks:

    Represent the user's input.
    Given a question, retrieve relevant passages that answer the question.
    Given a question and an already read passage, retrieve additional evidence needed to answer the question.

Results on 80 questions, 800 pooled paragraphs, 849 spans and 204 required
paragraphs. The first row sets the per-question caps on calls and bytes.

    Complete evidence sets                       6     8    16
    two_pass (6/8) or phrase_reserved (16)       41    53    61
    centered mixed                               44    50    56
    joint then centered immediate                48    52    59
    joint then centered probe                    46    51    61
    joint then centered dense bridge             49    55    62
    joint then centered phrase bridge            44    49    59
    joint then centered mixed bridge             46    53    62

At 16 the primary mixed joint vs mixed centered comparison had 6 wins,
0 losses and 74 ties. The 95% paired percentile interval was +2.5 to
+13.75 percentage points (2000 bootstrap draws with NumPy default_rng(42)
on the six ones followed by 74 zeros, one question per support component).
Against search it had 9 wins and 8 losses. Joint mixed used 1129 verified
opens / 380725 bytes vs search's 1238 / 403284. Do not infer a reliable
advantage over search, a benefit from adding phrases to dense scores, or
generalization to independent domains. Only four questions required a
paragraph sharing no terms with the question.
"""
from hashlib import file_digest, sha256
from heapq import nsmallest

from atlas.benchmarks.embedding_bridge import BridgeIndex
from atlas.benchmarks.embedding_musique import _replay_panel
from atlas.benchmarks.native_musique_navigation import _normalize, _panel, _source


TRAIN = "954842f2fade23d31438483304b298626adee4767bb467c2ae78cc5ce313d613"


def _select(records, previous, questions, count, *, skip=0, grouped=False):
    titles, bodies = set(), set()
    for raw in previous.values():
        title, _, body = raw.decode().partition("\n")
        titles.add(_normalize(title))
        bodies.add(_normalize(body))
    seen = {_normalize(q) for q, _ in questions}
    data, cases, changed = {}, [], set()
    groups = []
    for record in records:
        q = record["question"]
        context = record["context"]
        names = context["title"]
        texts = [" ".join(parts) for parts in context["sentences"]]
        new_titles = set(map(_normalize, names))
        new_bodies = set(map(_normalize, texts))
        if (_normalize(q) in seen or not _normalize(q) or new_titles & titles or new_bodies & bodies
                or "" in new_titles or "" in new_bodies or len(new_titles) != len(names)
                or len(new_bodies) != len(texts)):
            continue
        supports = set(record["supporting_facts"]["title"])
        if len(supports) < 2 or not supports.issubset(names):
            continue
        gold = set()
        group = {}
        for title, body in zip(names, texts, strict=True):
            key, safe, altered = _source(dict(title=title, paragraph_text=body), False)
            data[key] = safe
            if grouped:
                group[key] = safe
            if altered:
                changed.add(key)
            if title in supports:
                gold.add(key)
        seen.add(_normalize(q))
        titles.update(new_titles)
        bodies.update(new_bodies)
        cases.append((q, gold))
        if grouped and not skip:
            groups.append((group, (q, gold), changed.intersection(group)))
        if skip and len(cases) == skip:
            # Retain all text exclusions but start an independent corpus.
            data, cases, changed = {}, [], set()
            skip = 0
            continue
        if not skip and len(cases) == count:
            if grouped:
                return groups
            return dict(sorted(data.items())), cases, changed
    raise ValueError("insufficient disjoint training records")


def panel(path, musique_train, *, replication=False):
    """Take the first or second 80 eligible records among 2048 lowest SHA256 IDs."""
    return _training_panels(path, musique_train, (80 if replication else 0,))[0]


def pair_transfer(path, musique_train):
    """Third group of 80 questions, retaining the first 160 records' exclusions."""
    return _training_panels(path, musique_train, (160,))[0]


def selective_panel(path, musique_train):
    """Fourth consecutive group for the fixed-budget harness comparison."""
    return _training_panels(path, musique_train, (240,))[0]


def coverage_panel(path, musique_train):
    """Fifth TRAIN group, retaining exclusions from the first 320 records.

    The original 2048-candidate prefix runs out before this group is
    complete. Extend the same hash ordering without changing prior groups.
    """
    return _training_panels(path, musique_train, (320,), candidate_count=4096)[0]


def _training_panels(path, musique_train, offsets, *, candidate_count=2048, grouped=False):
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != TRAIN:
            raise ValueError("expected pinned 2Wiki training shard")
        import pyarrow.parquet as pq

        source.seek(0)
        table = pq.ParquetFile(source)
        ids = table.read(columns=["id"])["id"].to_pylist()
        candidates = nsmallest(candidate_count, range(len(ids)), key=lambda i: sha256(ids[i].encode()).digest())
        wanted = set(candidates)
        rows, start = {}, 0
        for chunk in table.iter_batches(batch_size=1024, columns=["question", "context", "supporting_facts.title"],
                                        use_threads=False):
            keep = sorted(wanted.intersection(range(start, start + len(chunk))))
            if keep:
                rows.update(zip(keep, chunk.take([i - start for i in keep]).to_pylist(), strict=True))
            start += len(chunk)
    previous, questions, _ = _panel(musique_train, 0, development=True)
    return [_select((rows[i] for i in candidates), previous, questions, 80, skip=skip, grouped=grouped)
            for skip in offsets]


def pair_corpora(path, musique_train):
    """Return the expanded and isolated panels for issue 6 comment 7732179281.

    Both score just the third group's questions. Batch each group's questions
    and document spans separately as in embedding_2wiki. Reuse the same frozen
    vectors in both corpora but refit center, links and basis for each.
    """
    panels = _training_panels(path, musique_train, (0, 80, 160))
    merged, altered = {}, set()
    seen_titles, seen_bodies, seen_questions = set(), set(), set()
    for data, cases, changed in panels:
        parts = [raw.decode().partition("\n") for raw in data.values()]
        for seen, values in ((seen_titles, (p[0] for p in parts)),
                             (seen_bodies, (p[2] for p in parts)),
                             (seen_questions, (q for q, _ in cases))):
            current = {_normalize(t) for t in values}
            if seen & current:
                raise ValueError("overlap across transfer panels")
            seen.update(current)
        merged.update(data)
        altered.update(changed)
    return (dict(sorted(merged.items())), panels[-1][1], altered), panels[-1]


def replay(path, musique_train, encode_documents, encode_query, encode_followup):
    """Freeze the existing discovery and bridge policies without retuning."""
    data, cases, changed = panel(path, musique_train)
    return _replay_panel(data, cases, changed, None, encode_documents, encode_query, encode_followup,
                         512, ("immediate", *BridgeIndex.policies), (6, 8, 16))


def replay_attribution(path, musique_train, encode_documents, encode_query, encode_followup):
    """Cross all eight choices of centered (C) and joint (J) document rows.

    Letters refer to the two leads, the mixed bridge and the original plan
    tail in that order. CJC changes only the bridge relative to CCC. All
    arms reuse a centered follow-up planner and pay for their own reads.

    Post-hoc attribution on the same 80 cases at 16 reads yielded 56 for
    CCC, 59 each for CJC and CCJ (disjoint gains), and 62 each for CJJ
    and JJJ. Changing the two leads alone gave 55. A separate diagnostic
    held the centered leads fixed and randomized outgoing phrase rows
    for both the bridge and tail, retaining the same centered basis.
    Across 100 permutations, counts for 55 through 59 complete sets
    were 3, 16, 41, 30 and 10. This control tests link placement on this
    panel. It does not establish a general advantage over search.
    """
    data, cases, changed = panel(path, musique_train)
    return _replay_panel(data, cases, changed, None, encode_documents, encode_query, encode_followup,
                         512, ("mixed_bridge",), (6, 8, 16), attribution=True)
