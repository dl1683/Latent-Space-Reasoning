"""A resident 8B source map with optional compressed vectors and heading expansion.

For an authorized Atlas snapshot of title-newline-body sources:

    bank = SourceMap(prepare(atlas, directory, data, encode_documents))
    blob, receipt = bank.export(runtime_sha256=runtime)
    # Store privately. Keep receipt and runtime identity independently trusted.
    loaded = Atlas.load(directory, atlas.encoder)
    bank = SourceMap.restore(loaded, directory, blob, receipt=receipt, runtime_sha256=runtime)
    vector = encode_query(question)
    ranked = bank.rank(vector)
    pairs = bank.read(OpenLedger(paths, 8, 3072), question, vector)

Optionally pass search_order=ranked_search_pointers to read, or use
bank.hybrid_plan(vector, ranked_search_pointers) before any reads.
Use bank.preview(vector, max_calls=8, max_bytes=3072, search_order=...)
to inspect rank contributions and predicted reads, then preview.read
to execute that exact plan without reranking.
See embedding_map_fusion.md for the tested lexical plan and limitations.

Use atlas.benchmarks.verified_opens.OpenLedger with a fresh ledger and
a trusted source manifest. Attest model, tokenizer, prompts, pooling,
precision and compilation settings in runtime. Use the same encoder at
query time. Refresh or rebuild after edits. No encoder call during restore. The
query vector and question must correspond. Returned pointers are
suggestions to verify, not evidence until the bytes have been checked.

For edits to any original source, mode="live" skips centering, so no
source determines another's binary code. The sparse links still depend
on all sources. See embedding_source_update.md for the quality tradeoff.

Normalize and sum 4096-wide 8B span rows within sources, normalize again,
subtract the corpus-wide mean and normalize. In bits mode use a shared
random sign flip followed by an orthonormal Walsh-Hadamard transform and
store the sign of every coordinate. Rank by the transformed float query
against these signs. Per-byte lookup tables avoid unpacking the full
matrix. No singular basis is stored. Links are sparse title mentions as
in embedding_mentions, evaluated over whole sources. Protect four leads,
insert at most two links, resume the top 16. Only opening spans can be
returned, so use this for orientation before further search.

Exploratory replay on a single combined 5294-source index. Merge the
three disjoint source dictionaries from embedding_coverage.md, concatenate
their cases in pooled 2Wiki, fifth 2Wiki, MuSiQue order, and use the same
cached Qwen3-VL-Embedding-8B NF4 vectors. Call replay(data, cases, docs,
query), then embedding_sentence_audit.grade separately on the first 400
and last 80 receipts. Use annotated sentence byte ranges on 2Wiki, whole
source ranges on MuSiQue. Eight calls and 3072 bytes for all arms. This
is a different budget from the prior lexical-matched experiments.

                       Numeric + CSR bytes   2Wiki /400     MuSiQue /80
                                              bare +links    bare +links
    float32                       86782628     255    320      48    50
    int8                          21751132     255    320      48    50
    rank512 int8                   4876636     245    307      44    48
    bits                           2772644     252    317      49    52

Bytes include the mean, codes, scales, projection or rotation settings
and link arrays. Exclude Python objects, pointer maps, temporary buffers,
Atlas snapshot, source files and encoder. The numeric ratio is not a
whole-process memory measurement. With links, bits wins/loses 3/6 against
float on 2Wiki and 2/0 on MuSiQue, spending 3006 calls / 1040424 bytes
and 551 calls / 228520 bytes. Adding links to bits wins/loses 66/1 and
4/1 respectively. No generated answers or statistical equivalence claim.

Refitting on only the fifth group (800 sources) gives 66/80 bits + links
vs 64/80 combined (combined wins/loses 1/3). MuSiQue alone (1294 sources)
gives 52/80 vs 52/80 combined (1/1). Both center and link graph can change
when adding documents. These comparisons include the effect of refitting.

The private binary artifact was 2772665 bytes including the format tag.
After Atlas.load, SourceMap.restore took 17.6 ms in one local run. All
480 linked binary readouts matched the initial verified intervals and
per-question call and byte counts. Median / p95 time for read with an
already encoded vector was 34.0 / 38.7 ms, including ledger reads on
local temporary files. These are observations on one machine, not a
portable latency guarantee. No change to default routing.
"""
from types import SimpleNamespace

import numpy as np
import torch

from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.embedding_mentions import compile_mentions, MentionIndex
from atlas.benchmarks.native_session import _embedding_binding, _embedding_pointers, _ranking_sources
from atlas.benchmarks.embedding_snapshot import _receipt
from atlas.benchmarks.native_value_index import PackedEmbeddings
from atlas.benchmarks.verified_opens import read_ranked


def rotate(x, signs):
    """Random sign flip and orthonormal Walsh-Hadamard transform along the last axis."""
    y = x * signs
    width = len(signs)
    if y.shape[-1] != width or not width or width & (width - 1):
        raise ValueError("expected a power-of-two width")
    step = 1
    while step < width:
        block = y.reshape(-1, 2, step)
        left = block[:, 0].copy()
        block[:, 0] += block[:, 1]
        block[:, 1] = left - block[:, 1]
        step *= 2
    return y / np.float32(width ** .5)


class BinaryRows:
    """Sign-quantized documents, full precision queries. No retained dense table."""

    def __init__(self, rows):
        if rows.shape[1] % 8:
            raise ValueError("expected byte-aligned rows")
        self.signs = np.random.default_rng(27).choice([-1, 1], size=rows.shape[1]).astype(np.float32)
        self.codes = np.packbits(rotate(rows, self.signs) >= 0, axis=1)
        self.tensor_bytes = self.signs.nbytes + self.codes.nbytes

    def scores(self, vector):
        return self.scores_rotated(rotate(vector, self.signs))

    def scores_rotated(self, vector):
        """Score a query already in the code basis, e.g. after subtracting a sign row."""
        q = vector.reshape(-1, 8)
        # Lookup all possible signed dot products for each byte of a document.
        lut = (-q.sum(axis=1))[:, None]
        for col in q.T[::-1]:
            lut = np.concatenate((lut, lut + 2 * col[:, None]), axis=1)
        slots = np.arange(len(q))
        out = np.empty(len(self.codes), dtype=np.float32)
        for i in range(0, len(out), 256):
            out[i:i+256] = lut[slots, self.codes[i:i+256]].sum(axis=1)
        return out


def sign_sum(codes):
    """Exact column sums of {-1, +1} codes in bounded working space."""
    total = np.zeros(8 * codes.shape[1], dtype=np.int64)
    for i in range(0, len(codes), 256):
        total += np.unpackbits(codes[i:i+256], axis=1).sum(axis=0, dtype=np.int64)
    return 2 * total - len(codes)


def live_center(total, count, signs):
    """Offline ablation only. Estimate a query offset from the active signs. The scale is a Gaussian approximation."""
    if count < 1:
        raise ValueError("empty live map")
    mean = (total * (np.sqrt(np.pi / (2 * len(signs))) / count)).astype(np.float32)
    # The forward transform is H D. Its inverse is D H, since H is symmetric.
    return signs * rotate(mean, np.ones_like(signs))


def prepare(atlas, directory, data, docs):
    binding, checked, _ = _ranking_sources(atlas, directory, data, False, False)
    pointers = _embedding_pointers(binding)
    links = compile_mentions(pointers, checked)
    first = [i for i, p in enumerate(pointers) if p.byte_start == 0]
    heads = tuple(pointers[i] for i in first)
    texts = [checked[p.source_id][p.byte_start:p.byte_end].decode() for p in pointers]
    values = unit(docs(texts))
    if values.shape != (len(texts), 4096):
        raise ValueError("expected one 8B embedding per span")
    rows = unit(np.add.reduceat(values, first, axis=0))
    binding.validate()
    return binding, heads, rows, links[first][:, first].tocsr()


class SourceMap:
    """Bind to a complete snapshot. Rebuild after edits. Output is opening spans only."""

    live = False

    def __init__(self, prepared, mode="bits"):
        self._binding, self.pointers, rows, links = prepared
        self._binding.validate()
        self.live = mode == "live"
        self.center = np.zeros(rows.shape[1], dtype=np.float32) if self.live else rows.mean(0)
        x = rows if self.live else unit(rows - self.center)
        if mode in ("bits", "live"):
            self.table = BinaryRows(x)
        elif mode == "float":
            self.table = x
        elif mode in ("int8", "rank512"):
            self.table = PackedEmbeddings(torch.from_numpy(x), 512 if mode == "rank512" else None)
        else:
            raise ValueError("unknown source map mode")
        self._attach(links)

    def _attach(self, links):
        self.pos = {p: i for i, p in enumerate(self.pointers)}
        self._source_pos = {p.source_id: i for p, i in self.pos.items()}
        bank = SimpleNamespace(rank=SimpleNamespace(_binding=self._binding), pos=self.pos,
                               pointers=self.pointers, shuffle=np.random.default_rng(27).permutation(len(self.pos)))
        self.mentions = MentionIndex.from_compiled(bank, links)
        self.nbytes = (self.center.nbytes + self.mentions.nbytes +
                       (self.table.nbytes if isinstance(self.table, np.ndarray) else self.table.tensor_bytes))
        self._binding.validate()

    def export(self, *, runtime_sha256):
        """Keep the binary artifact private and its receipt independently trusted."""
        self._binding.validate()
        if not isinstance(self.table, BinaryRows):
            raise ValueError("only binary source maps support export")
        links = self.mentions.links
        header = b"atlas-source-live-v1\0" if self.live else b"atlas-source-bits-v1\0"
        blob = header + b"".join(
            a.astype(dtype, copy=False).tobytes() for a, dtype in (
                (self.center, "<f4"), (self.table.signs, "<f4"), (self.table.codes, "u1"),
                (links.indptr, "<i4"), (links.indices, "<i4"), (links.data, "<f4")))
        receipt = _receipt(blob, self._binding.digest, runtime_sha256)
        self._binding.validate()
        return blob, receipt

    @classmethod
    def restore(cls, atlas, directory, blob, *, receipt, runtime_sha256):
        """Load without source text or encoder calls. Requires trusted receipt and runtime ID."""
        from scipy.sparse import csr_matrix

        binding = _embedding_binding(atlas, directory)
        headers = (b"atlas-source-bits-v1\0", b"atlas-source-live-v1\0")
        if (type(blob) is not bytes or not blob.startswith(headers)
                or _receipt(blob, binding.digest, runtime_sha256) != receipt):
            raise ValueError("source map receipt mismatch")
        obj = cls.__new__(cls)
        obj.live = blob.startswith(headers[1])
        obj._binding = binding
        obj.pointers = tuple(p for p in _embedding_pointers(binding) if p.byte_start == 0)
        n = len(obj.pointers)
        offset = len(headers[int(obj.live)])

        def take(dtype, count):
            nonlocal offset
            arr = np.frombuffer(blob, dtype=dtype, count=count, offset=offset)
            offset += arr.nbytes
            return arr

        obj.center = take("<f4", 4096)
        if obj.live and obj.center.any():
            raise ValueError("expected an uncentered live map")
        obj.table = BinaryRows.__new__(BinaryRows)
        obj.table.signs = take("<f4", 4096)
        obj.table.codes = take("u1", n * 512).reshape(n, 512)
        obj.table.tensor_bytes = obj.table.signs.nbytes + obj.table.codes.nbytes
        indptr = take("<i4", n + 1)
        m = int(indptr[-1])
        if m < 0 or offset + 8 * m != len(blob):
            raise ValueError("invalid source map length")
        indices, values = take("<i4", m), take("<f4", m)
        links = csr_matrix((values, indices, indptr), shape=(n, n))
        links.check_format(full_check=True)
        obj._attach(links)
        return obj

    def rank(self, vector, *, k=16):
        self._binding.validate()
        if type(k) is not int or k <= 0 or np.shape(vector) != self.center.shape:
            raise ValueError("invalid vector or shortlist limit")
        q = unit(unit(vector) - self.center)
        if isinstance(self.table, BinaryRows):
            scores = self.table.scores(q)
        elif isinstance(self.table, PackedEmbeddings):
            scores = self.table.scores(torch.from_numpy(q)).numpy()
        else:
            scores = self.table @ q
        if not np.isfinite(scores).all():
            raise ValueError("invalid source scores")
        ids = np.argsort(-scores, kind="stable")[:k]
        self._binding.validate()
        return tuple(self.pointers[i] for i in ids)

    def _expand(self, order):
        if len(order) < 4:
            return tuple(order), ()
        extra = self.mentions.propose(order[:4])
        return tuple(dict.fromkeys((*order[:4], *extra, *order[4:]))), extra

    def expand(self, order):
        return self._expand(order)[0]

    def _rerank_links(self, order, scores, *, votes=None):
        """One hop from the first eight proposals. No new candidates or reads."""
        bonus = {}
        seen = set()
        for p in order[:8]:
            if p.source_id in seen:
                continue
            seen.add(p.source_id)
            row = self.mentions.links.getrow(self._source_pos[p.source_id])
            for j, weight in zip(row.indices, row.data, strict=True):
                target = self.pointers[j]
                if target in scores:
                    value = scores[p] * float(weight)
                    bonus[target] = bonus.get(target, 0.) + value
                    if votes is not None:
                        votes.setdefault(target, []).append((p, value))
        return tuple(sorted(order, key=lambda p: scores[p] + bonus.get(p, 0.), reverse=True))

    def hybrid_plan(self, vector, search_order, *, expand=True, rerank_links=False):
        """Fuse up to 16 distinct pointers per arm. Stable ties favor map order."""
        return self._hybrid(vector, search_order, expand, rerank_links)[0]

    def _search_pointers(self, search_order, *, limit=None):
        """Validate every supplied pointer even when fusion uses a shorter prefix."""
        from atlas.snapshot import Pointer

        self._binding.validate()
        snapshot = self._binding.pin.payload
        unique = {}
        for p in search_order:
            if (not isinstance(p, Pointer) or p.unit_id not in snapshot.active_ids
                    or snapshot.pointers[p.unit_id] != p):
                raise ValueError("search pointer does not match this generation")
            if limit is None or len(unique) < limit:
                unique[p] = None
        self._binding.validate()
        return tuple(unique)

    def _hybrid(self, vector, search_order, expand, rerank_links, votes=None):
        from atlas.benchmarks.embedding_search_seeds import fusion_scores

        unique = self._search_pointers(search_order, limit=16)
        raw = self.rank(vector)
        order, extra = self._expand(raw) if expand else (raw, ())
        scores = fusion_scores(order[:16], unique)
        result = tuple(sorted(scores, key=scores.get, reverse=True))
        if rerank_links:
            result = self._rerank_links(result, scores, votes=votes)
        self._binding.validate()
        return result, raw, order[:16], extra, unique, scores

    def preview(self, vector, *, max_calls, max_bytes, search_order=None, expand=True,
                rerank_links=False):
        """Inspect and optionally execute a budgeted plan without opening source files."""
        from atlas.benchmarks.embedding_map_preview import preview

        return preview(self, vector, max_calls, max_bytes, search_order, expand, rerank_links)

    def read(self, ledger, question, vector, *, expand=True, search_order=None,
             rerank_links=False, stream=False, stop=None):
        """Plan once. Optional stop sees verified pairs after each read.

        With stream=True open only on demand using an exclusive ledger.
        A true stop decision delivers the current pair and ends the plan.
        """
        if search_order is None:
            if rerank_links:
                raise ValueError("link reranking requires a search order")
            order = self.rank(vector, k=max(16, ledger.max_calls))
            if expand:
                order = self.expand(order)
        else:
            order = self.hybrid_plan(vector, search_order, expand=expand, rerank_links=rerank_links)
        return read_ranked(ledger, question, lambda _: order, validate=self._binding.validate,
                           stream=stream, stop=stop)


def replay(data, cases, docs, query):
    """Eight calls and 3072 bytes for every case, including the isolated controls."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from atlas.benchmarks.verified_opens import OpenLedger
    from atlas.engine import Atlas

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        paths = {s: root / s for s in data}
        for s, raw in data.items():
            paths[s].write_bytes(raw)
        atlas = Atlas()
        atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=root / "index")
        prepared = prepare(atlas, root / "index", data, docs)
        maps = {k: SourceMap(prepared, k) for k in ("float", "bits", "int8", "rank512")}
        del prepared
        receipts, costs = [], []
        for question, _ in cases:
            v = query(question)
            current, spend = {}, {}
            for name, bank in maps.items():
                ranking = bank.rank(v)
                for label, order in ((name, ranking), (name + "_links", bank.expand(ranking))):
                    ledger = OpenLedger(paths, 8, 3072)
                    pairs = read_ranked(ledger, question, lambda _: order, validate=bank._binding.validate)
                    current[label] = {p.source_id: [(p.byte_start, p.byte_end)] for p, _ in pairs}
                    spend[label] = [ledger.calls, ledger.bytes_read]
            receipts.append(current)
            costs.append(spend)
        return {k: v.nbytes for k, v in maps.items()}, receipts, costs
