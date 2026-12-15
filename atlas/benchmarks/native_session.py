"""In-process harness for authorized development documents, with no disk publication.

With a private eval-mode reader, fitted gated reader and fitted world parameters::

    session = NativeSession(reader, gated, params, max_total_tokens=8192)
    version = session.load(documents)
    answer = session.ask(question, version=version)
    without_corpus = session.ask(question, version=None)
    session.invalidate()

Only use text when status is "generated". A version is local to one load.
For a dedicated Atlas instance with a persisted source census, use
`atlas.reader_fn = session.atlas_reader(atlas, index_dir, sources)` instead.
Rebind after maintenance. The hook adds text only when Atlas returns pointers.
Alternatively, on an Atlas without that hook, use session.orient_server(...)
for the full MCP response and separate per-call receipts, even without pointers.

To keep an accepted refinement, start with session.load_atlas(atlas, index_dir,
sources). Pass the resulting version to refine, then pass version=result["version"]
instead of sources to atlas_reader or orient_server on the same Atlas generation.
For cross-source suggestions use load_atlas(..., enable_follow=True), then
session.follow(pointer, version=version, focus="term") on a returned pointer.
With load_atlas(..., enable_ranking=True) the session also supports
session.rank(question, version=version, k=16) before any text generation.
Pass the returned tuple as ranked= to a bound navigation function.
For scored candidates without decoding use session.lookup(question, version=version).
For the same behavior over MCP set rank_pointers=True and max_new_tokens=0.
For budgeted, verified source reads from a local Python harness::

    from atlas.benchmarks.verified_opens import OpenLedger
    version = session.load_atlas(atlas, index_dir, sources, enable_follow=True, enable_ranking=True)
    read = session.evidence_reader(version=version)
    ledger = OpenLedger(paths, max_calls=16, max_bytes=16384)
    evidence = read(question, ledger)  # ordered (pointer, verified bytes) pairs

For direct latent ranking at any positive open budget, load with
enable_ranking=True alone and use session.evidence_reader(version=version,
strategy="latent"). Each question needs its own ledger.

To persist cross-source context, start with a recurrent session configured
with reuse_writer_prefix=True and a slot_only_max_corpus_tokens limit::

    v = session.load_atlas(atlas, index_dir, sources, enable_ranking=True, enable_joint=True)
    blob, receipt = session.export_checkpoint(version=v, runtime_sha256=runtime, serving=True)
    # Keep the receipt independently trusted. Use a fresh compatible session.
    v = fresh.restore_serving(atlas, index_dir, blob, receipt=receipt, runtime_sha256=runtime)
    candidates = fresh.rank(question, version=v, joint=True)
    if candidates:
        related = fresh.follow(candidates[0], version=v, method="joint")
    read = fresh.evidence_reader(version=v, strategy="latent_follow", joint=True)
    evidence = read(question, OpenLedger(paths, max_calls=8, max_bytes=8192))

The example shows separate candidate and evidence calls. For evidence alone
skip rank and follow. The serving blob includes one extra float32 vector per
covered span (4,096 bytes at width 1,024), sharing pointer IDs and center.
It omits the phrase graph and source text. Treat derived vectors as private.
Use lookup(..., joint=True) to compare both tables with a single query.
For editable checkpoints, omit serving=True and pass enable_joint=True to
restore_checkpoint to rebuild links from verified sources and cached values.

To use the latent index only for the first read, pass a trusted local
search function returning ranked Atlas pointers for the same snapshot::

    read = session.evidence_reader(version=version, strategy="latent_search", search=search)
    evidence = read(question, ledger)

For a recurrent session with reuse_writer_prefix=True and enable_ranking=True,
the harness can retain private checkpoints across restarts. Store the receipt
separately in trusted storage. See native_checkpoint for the trust contract::

    blob, receipt = session.export_checkpoint(version=version, runtime_sha256=runtime)
    version = fresh.restore_checkpoint(atlas, index_dir, sources, blob,
                                       receipt=receipt, runtime_sha256=runtime)

For a serving-only restart on an independently authorized, immutable Atlas
snapshot, omit source text and all intermediate checkpoints::

    blob, receipt = session.export_checkpoint(version=version, runtime_sha256=runtime, serving=True)
    version = fresh.restore_serving(atlas, index_dir, blob, receipt=receipt, runtime_sha256=runtime)
    read = fresh.evidence_reader(version=version, strategy="latent_follow")
    hits = fresh.rank(question, version=version)
    if hits:
        related = fresh.follow(hits[0], version=version, method="value", k=4)

For one combined text and pointer read from that same loaded version::

    answer = session.ask(question, version=version, rank_k=16)
    server = session.orient_server(atlas, index_dir, version=version, rank_pointers=True,
                                    receipt_path=receipt_path, run_id=run_id)

The server handles subsequent atlas_orient requests independently. No source
is opened by either call. Always verify candidate bytes before citing them.
"""
from dataclasses import replace
from functools import partial
import hashlib
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Mapping, NamedTuple, Sequence
from uuid import uuid4

import torch

from atlas.benchmarks.native_answer_loss import (NativeWorldParameters, _packed_windows, _question_suffix,
                                                  _writer_windows, write_world)
from atlas.benchmarks.native_value_index import ValueBuilder, ValueWindow
from atlas.custody import Pin, Publication
from atlas.gated_reader import GatedLatentReader, LatentMemoryInput, PreparedMemoryCache
from atlas.kv_reader import CHAT_SINK_PREFIX, NativeKvReader, active_kv_mask_len
from atlas.native_generate import generate_from_bank


class _CompileCost(NamedTuple):
    """Per-version work. Count once per pin, even when many questions share it."""
    prefill_tokens: int
    skipped_prefill_tokens: int
    seed_tokens: int
    checkpoint_tensor_bytes: int
    serialization_ms: float
    skipped_document_tokens: int
    packed_window_tokens: tuple[int, ...] = ()
    retained_bank_bytes: int = 0
    replayed_bank_tokens: int = 0


class _Binding(NamedTuple):
    publication: Publication
    pin: Pin
    directory: Path
    digest: str
    follow_index: object | None = None
    value_index: object | None = None
    joint_index: object | None = None

    def validate(self):
        from atlas.snapshot import _disk_manifest_token

        if (not self.digest or _disk_manifest_token(self.directory) != "sha256:" + self.digest
                or self.publication.is_fenced or self.publication.head() is not self.pin
                or self.pin.payload.loaded_manifest_sha256 != self.digest):
            raise RuntimeError("Atlas generation changed or unavailable")

    def follow(self, pointer, focus, method, k):
        if self.follow_index is None:
            raise ValueError("load_atlas with enable_follow=True is required")
        self.validate()
        result = self.follow_index.rank(pointer, focus, method, k)
        self.validate()
        return result


def _verified_sources(atlas, index_dir, sources, enable_follow):
    from atlas.chunk import redact_source_bytes_v3
    from atlas.snapshot import is_withheld_path

    directory = Path(index_dir).resolve()
    publication = atlas._publication
    pin = publication.head()
    binding = _Binding(publication, pin, directory, pin.payload.loaded_manifest_sha256)
    binding.validate()
    census = pin.payload.source_obs
    if not census or set(census) != set(sources):
        raise ValueError("expected the complete active Atlas source census")
    checked = {}
    for name in sorted(census):
        data = sources[name]
        if (not isinstance(data, bytes) or is_withheld_path(name)
                or hashlib.sha256(data).hexdigest() != census[name].get("content_sha256")
                or redact_source_bytes_v3(data)[1]):
            raise ValueError("unverified or withheld Atlas source")
        checked[name] = data
    binding.validate()
    if enable_follow:
        from atlas.benchmarks.native_follow import FollowIndex

        pointers = (pin.payload.pointers[int(uid)] for uid in pin.payload.active_ids)
        binding = binding._replace(follow_index=FollowIndex(pointers, checked))
        binding.validate()
    return binding, checked


def bind_follow(atlas, index_dir: str | Path, sources: Mapping[str, bytes]):
    """Build a local follow-up callable without a donor on verified UTF-8 sources.

    Use follow = bind_follow(atlas, index_dir, sources), then
    follow(pointer, focus="term", method="lexical", k=4). Rebind after edits.
    Returns candidate pointers only. The harness must verify source bytes.
    """
    binding, _ = _verified_sources(atlas, index_dir, sources, True)

    def follow(pointer, *, focus: str | None = None, method: str = "lexical", k: int = 4):
        return binding.follow(pointer, focus, method, k)

    return follow


def _ranking_sources(atlas, index_dir, sources, enable_follow, enable_joint):
    if type(enable_joint) is not bool:
        raise ValueError("expected boolean enable_joint")
    binding, checked = _verified_sources(atlas, index_dir, sources, enable_follow or enable_joint)
    graph = None
    if enable_joint:
        from atlas.benchmarks.native_follow import NavigationIndex, PhraseGraph

        graph = PhraseGraph(NavigationIndex(binding.follow_index), checked)
        if not enable_follow:
            binding = binding._replace(follow_index=None)
    return binding, checked, graph


def _embedding_pointers(binding):
    snapshot = binding.pin.payload
    return tuple(sorted((snapshot.pointers[int(uid)] for uid in snapshot.active_ids),
                        key=lambda p: (p.source_id, p.byte_start, int(p.unit_id))))


def _embedding_binding(atlas, index_dir):
    publication = atlas._publication
    pin = publication.head()
    binding = _Binding(publication, pin, Path(index_dir).resolve(), pin.payload.loaded_manifest_sha256)
    binding.validate()
    return binding


def restore_embeddings(atlas, index_dir, blob, *, receipt, runtime_sha256):
    """Restore a private ranker against an authorized, unchanged Atlas manifest.

    Supply the independently trusted receipt and runtime digest from export.
    No source text, document encoder or phrase graph is needed. Rebind after
    edits and verify all evidence against live sources before relying on it.
    """
    from atlas.benchmarks.embedding_snapshot import decode

    binding = _embedding_binding(atlas, index_dir)
    return decode(binding, _embedding_pointers(binding), blob, receipt, runtime_sha256)


def bind_embeddings(atlas, index_dir: str | Path, sources: Mapping[str, bytes], encode_documents,
                    *, mode="joint", int8=False, projection_rank=None):
    """Compile a verified snapshot with any trusted local text embedding function.

    encode_documents receives a tuple of UTF-8 span strings once and returns
    one real vector per span in that order. Batch inside the encoder. Use
    the same frozen embedding space and its query prompt for each question::

        rank = bind_embeddings(atlas, directory, sources, encode_documents)
        seeds = rank(encode_query(question), k=16)
        row = navigate(question, ranked=seeds, method="two_pass", max_opens=8, max_bytes=8192)

    Bind navigate to the same snapshot with bind_navigation. Verify returned
    candidates before using them. Rebind both after edits. Modes are unit
    cosine ("raw"), mean subtraction after unit normalization ("centered")
    and added incoming phrase context ("joint"). Query inputs are single
    vectors. No encoder runs at lookup.

    Experimental mode="joint_then_centered" requires int8=True and a
    projection_rank. It fits one basis on centered spans. Discovery uses
    joint rows. Only an explicit evidence_reader refinement uses the extra
    centered rows (projection_rank + 4 bytes per span). Include the mode
    and both prompt conventions in the trusted runtime digest. For example::

        from atlas.benchmarks.verified_opens import follow_prompt

        rank = bind_embeddings(atlas, directory, sources, encode_documents,
                               mode="joint_then_centered", int8=True, projection_rank=512)
        read = rank.evidence_reader(encode_query, candidate_limit=128)
        def refine(question, opened):
            return follow_prompt(question, opened[0][1])

        pairs = read(question, ledger, refine=refine, interleave=True)

    To reuse unchanged span embeddings across edits, use EmbeddingWriter
    from atlas.benchmarks.embedding_snapshot with the same frozen encoder.

    int8=True packs each row with its own scale. With projection_rank=r
    also fit an r-dimensional basis on the final corpus rows and pack
    both factors. Compilation uses a full economy SVD. rank.tensor_bytes
    counts retained vectors, scales, basis and center, excluding Atlas
    metadata, the encoder, and temporary working memory.

    Use rank.neighbors(pointer) to explore related sources without another
    query. Use rank.plan(query_vector, max_opens=8, max_bytes=8192) to
    choose complementary spans before opening them. Pass discount=0 for
    the direct control. To inspect a snapshot before any query and then
    restrict planning to part of the index, for a corpus of at least 64 spans::

        view = rank.overview(regions=64)
        leads = [(r.representative, r.sources, r.spans) for r in view.regions]
        vector = encode_query(question)
        destinations = view.route(vector)
        row = view.plan(vector, visit=32, max_opens=8, max_bytes=8192)

    Representatives are pointers. Opening any of them costs reads. Recreate
    the overview after restore or edits. To persist the ranker with a caller-attested digest of the frozen
    encoder, prompts and compilation settings, keep the receipt separately::

        blob, receipt = rank.export(runtime_sha256=runtime)
        rank = restore_embeddings(atlas, directory, blob, receipt=receipt, runtime_sha256=runtime)
    """
    from atlas.benchmarks.embedding_snapshot import EmbeddingRanker, unit
    from atlas.benchmarks.native_value_index import PackedEmbeddings, ValueIndex

    if mode not in ("raw", "centered", "joint", "joint_then_centered"):
        raise ValueError("unknown embedding mode")
    paired = mode == "joint_then_centered"
    if paired and (int8 is not True or projection_rank is None):
        raise ValueError("joint_then_centered requires int8 and projection_rank")
    if type(int8) is not bool or (projection_rank is not None and not int8):
        raise ValueError("projection requires int8=True")
    binding, checked, graph = _ranking_sources(atlas, index_dir, sources, False, paired or mode == "joint")
    pointers = _embedding_pointers(binding)

    spans = tuple(checked[p.source_id][p.byte_start:p.byte_end].decode() for p in pointers)
    if len(spans) < 2:
        raise ValueError("expected at least two spans")
    matrix = torch.as_tensor(encode_documents(spans))
    binding.validate()
    if matrix.ndim != 2:
        raise ValueError("expected a matrix of span embeddings")
    width = matrix.shape[1]
    rows = unit(matrix, (len(spans), width))
    if mode == "raw":
        table = ValueIndex.from_centered(pointers, rows, torch.zeros(width, dtype=torch.float32))
    else:
        table = ValueIndex(pointers, rows)
        if paired:
            primary, follow = PackedEmbeddings.shared(table.joint(graph).rows, table.rows, projection_rank)
            return EmbeddingRanker(binding, pointers, table.center, primary, follow=follow)
        if graph is not None:
            table = table.joint(graph)
    retained = PackedEmbeddings(table.rows, projection_rank) if int8 else table.rows
    return EmbeddingRanker(binding, pointers, table.center, retained)


def bind_navigation(atlas, index_dir: str | Path, sources: Mapping[str, bytes], *, phrase_graph=False):
    """Compile a public corpus once. Return a byte-bounded shortlist function.

    Call navigate(question, max_bytes=...) for span scores and cross-source
    suggestions. Use linked=False to omit suggestions, method="region" for
    neighboring context or "bm25" for exact words. The cap charges full pointer
    lengths, including overlaps. No evidence is opened. Verify before citing.

    For complementary passages use navigate(question, method="paired",
    max_bytes=16384, max_opens=16). BM25 seeds nominate other sources by
    shared terms outside the query and query terms absent from each seed.
    This mode already adds follow-ups and omits the directional links.
    method="two_pass" splits follow-ups between this rule and a second
    match on non-query terms occurring early in the destination passage.
    Both accept external seeds in place of BM25. For instance::

        answer = session.ask(question, version=version, rank_k=16)
        if answer["status"] == "generated":
            candidates = navigate(question, ranked=answer["pointers"],
                                  method="two_pass", max_bytes=16384, max_opens=16)

    Empty rankings abstain. The question scores only the follow-ups.

    With phrase_graph=True, navigate(question, method="phrase_reserved",
    max_bytes=16384, max_opens=16) preserves the first twelve two_pass
    pointers and proposes cross-source phrase links for the tail within
    the original row's actual bytes and opens. Uses lexical seeds only.

    To keep an external ranking, pass navigate(ranked=result.pointers,
    max_bytes=16384, max_opens=8) instead. Inserts up to one cross-source
    candidate after each seed. Each pointer is considered independently for
    budget fit, so a destination can fit even if its seed is too large.
    Only supply rankings from the same authorized snapshot. Rebind on edits.
    """
    from atlas.benchmarks.native_follow import NavigationIndex, PhraseGraph
    from atlas.benchmarks.verified_opens import reserved_row

    binding, checked = _verified_sources(atlas, index_dir, sources, True)
    index = NavigationIndex(binding.follow_index)
    graph = PhraseGraph(index, checked) if phrase_graph else None
    binding = binding._replace(follow_index=None)
    binding.validate()

    def navigate(question: str | None = None, *, max_bytes: int, method: str | None = None,
                 linked: bool | None = None, max_opens: int | None = None, ranked=None):
        binding.validate()
        if method == "phrase_reserved":
            if graph is None or ranked is not None or (linked is not None and linked is not False):
                raise ValueError("phrase_reserved requires phrase_graph=True without ranked or links")
            if max_opens is None or max_opens > 16:
                raise ValueError("phrase_reserved requires at most 16 opens")
            base = index.shortlist(question, max_bytes, "two_pass", False, max_opens=max_opens)
            result = reserved_row(lambda **kw: index.shortlist(None, method=None, **kw),
                                  base, graph.rank(question)) if len(base) > 12 else base
        else:
            if linked is None:
                linked = method not in ("paired", "two_pass")
            result = index.shortlist(question, max_bytes, method, linked, max_opens=max_opens, ranked=ranked)
        binding.validate()
        return result

    return navigate


class _Corpus(NamedTuple):
    version: str
    bank: tuple[torch.Tensor, torch.Tensor, int] | None
    memory: PreparedMemoryCache
    corpus_tokens: int
    writes: int
    checkpoints: tuple[tuple[bytes, torch.Tensor], ...]
    writer_stamp: tuple
    reused: int
    cost: _CompileCost
    documents: tuple[tuple[bytes, int], ...]
    binding: _Binding | None
    value_windows: tuple[ValueWindow, ...] = ()
    banks: tuple = ()


class _TailBanks:
    """Bound frozen window storage per generation. Never cache incoming slots."""

    def __init__(self, limit):
        self.limit = limit
        self.entries = {}
        self.size = 0

    def retain(self, key, bank):
        if not self.limit or bank is None:
            return
        k, v, _ = bank
        if any(t.device.type != "cpu" or t.requires_grad for t in (k, v)):
            raise ValueError("expected frozen CPU window banks")
        size = sum(t.untyped_storage().nbytes() for t in (k, v))
        if size > self.limit:
            return
        if key in self.entries:
            self.size -= self.entries.pop(key)[0]
        while self.size + size > self.limit:
            self.size -= self.entries.pop(next(iter(self.entries)))[0]
        self.entries[key] = (size, bank)
        self.size += size


def _document_suffix(reader, documents, previous, stride, limit):
    """Return canonical IDs starting at a complete writer window.

    Qwen3-8B b968826d splits the fixed '</doc>\n<doc' boundary before
    '<doc'. NFC, added tokens and BPE do not span that boundary. Pin the
    serialized fast backend (including normalizer, merges and special tokens).
    Other tokenizers keep whole-stream framing. Retain no reversible IDs.
    """
    backend = getattr(reader.tokenizer, "backend_tokenizer", None)
    if (stride <= 0 or backend is None or hashlib.sha256(backend.to_str().encode()).hexdigest()
            != "41e00eccf531cffc2e562d38bdd879d41e5044ea279af5b73c6a32aabcc8fe04"):
        return reader._framed_cpu_ids(documents, max_total_tokens=limit), (), 0, 0
    if any(not isinstance(doc, str) for doc in documents):
        raise TypeError("expected text documents")
    hashes = [hashlib.sha256(doc.encode()).digest() for doc in documents]
    common = 0
    for digest, (old, length) in zip(hashes, previous):
        if digest != old:
            break
        common += length
    # Leave at least one token to verify the last (possibly partial) window.
    cut = max(0, common - 1) // stride * stride
    skipped = start = 0
    for _, length in previous:
        if skipped + length > cut:
            break
        skipped += length
        start += 1
    meta = list(previous[:start])
    pieces = []
    total = skipped + reader.sink_len
    for doc, digest in zip(documents[start:], hashes[start:]):
        ids = reader._framed_cpu_ids([doc], max_total_tokens=limit)
        body = ids[:, reader.sink_len:]
        total += body.shape[1]
        if total > limit:
            raise ValueError("Exact prefix overflow: cumulative corpus exceeds token limit")
        meta.append((digest, body.shape[1]))
        pieces.append(body)
    tail = torch.cat(pieces, dim=1)[:, cut - skipped:]
    return torch.cat((ids[:, :reader.sink_len], tail), dim=1), tuple(meta), cut, skipped


class NativeSession:
    """One private, frozen reader per session. Never share it with a training job.

    Load a complete authorized corpus, retain the returned version, and pass it
    with each question. No text is kept here. A replacement immediately retires
    the old version. By default every load rebuilds from scratch.
    A failed replacement leaves the session empty unless a newer load succeeded.
    Invalidate before any external withdrawal. This is local versioning only,
    without durable storage, multi-process revocation or source verification.

    By default retain the full exact bank and refuse overflow. Explicitly
    setting slot_only_max_corpus_tokens selects an experimental recurrent
    writer instead. CPU tokenization spans the whole corpus. Each device
    window resets positions and reads the previous slots, then drops its KV.
    Only the final slots condition text generation. Optional pointer ranking
    additionally keeps a vector per covered span. Order and boundaries
    can affect answers. This is not equivalent to exact full attention.
    Optional pack_documents=True greedily packs whole framed documents in
    order, splitting oversized documents in isolation. It rechecks the full
    token stream on every load. Use the same setting in recurrent_gradients.

    For edits to the same authorized corpus, reuse_writer_prefix=True retains
    one private CPU slot snapshot and token digest per window. With the pinned
    tokenizer, document digests and lengths also skip leading tokenization
    for slots alone. Ranking rechecks the entire token stream and offsets,
    retaining CPU fragment sums to rebuild the current index and its center.
    All source bytes are still read. Only an unbroken identical leading sequence
    can skip writer updates. Use fixed deterministic weights and execution settings.
    Invalidate before withdrawals or changes of authorization or reader.

    edit_bank_bytes optionally retains frozen CPU prefills of recent ranked
    Atlas windows. After an edit, identical token windows can skip prefill
    but always rerun the writer with the new prior and repool current spans.
    Budget per generation. During replacement allow for old and new banks
    plus working memory. Never serialized into either checkpoint format.
    """

    def __init__(self, reader: NativeKvReader, gated: GatedLatentReader,
                 params: NativeWorldParameters, *, max_total_tokens: int,
                 slot_only_max_corpus_tokens: int | None = None, reuse_writer_prefix: bool = False,
                 pack_documents: bool = False, edit_bank_bytes: int = 0):
        if type(max_total_tokens) is not int or max_total_tokens < 1:
            raise ValueError("expected a positive context budget")
        if reuse_writer_prefix and slot_only_max_corpus_tokens is None:
            raise ValueError("prefix reuse requires the recurrent slot-only writer")
        if type(pack_documents) is not bool or (pack_documents and slot_only_max_corpus_tokens is None):
            raise ValueError("pack_documents requires a boolean and a recurrent writer when enabled")
        if (type(edit_bank_bytes) is not int or edit_bank_bytes < 0 or
                (edit_bank_bytes and (not reuse_writer_prefix or torch.device(reader.device).type != "cpu"))):
            raise ValueError("edit bank retention requires a nonnegative byte cap and reusable CPU writer")
        self._edit_bank_bytes = edit_bank_bytes
        self._pack_documents = pack_documents
        self._reuse = reuse_writer_prefix
        self._reader, self._gated, self._params = reader, gated, params
        self._limit = max_total_tokens
        self._slot_only_limit = slot_only_max_corpus_tokens
        self._worlds: Publication[_Corpus | None] = Publication(Pin(0, 0, None))
        self._device = Lock()

    def _writer_stamp(self):
        """Catch ordinary parameter updates between loads of a private frozen reader."""
        if not self._reuse:
            return ()
        device = self._params.seeds.device.type
        tensors = []
        for module in (self._reader.model, self._gated.adapters, self._params):
            for t in module.parameters():
                if t.is_inference():
                    raise ValueError("prefix reuse requires versioned parameters")
                tensors.append((id(t), t._version, t.dtype, t.device, t.shape))
        return tuple(tensors), torch.is_autocast_enabled(device), torch.get_autocast_dtype(device)

    def _check(self):
        if (self._reader.sink_prefix != CHAT_SINK_PREFIX or self._gated.base_model is not self._reader.model
                or self._gated.attachment_mode != "additive" or active_kv_mask_len() is not None):
            raise ValueError("expected the same unmasked chat donor with additive attachment")
        if (self._reader.model.training or self._gated.training or self._params.training
                or torch.is_inference_mode_enabled()):
            raise ValueError("session requires eval mode outside inference_mode")

    def invalidate(self) -> None:
        """Also cancel any load still building a replacement, without waiting for inference."""
        while True:
            old = self._worlds.head()
            if self._worlds.publish(old, Pin(old.epoch, old.version + 1, None)):
                return

    def atlas_reader(self, atlas, index_dir: str | Path, sources: Mapping[str, bytes] | None = None, *,
                     version: str | None = None, max_new_tokens: int = 32):
        """Build an Atlas.reader_fn from one complete, public UTF-8 corpus.

        Validate caller-supplied bytes against the active census at load only.
        At read time check the in-memory pin and exact manifest, without opening
        source files. Raise on drift so no result combines different generations.
        """
        read = self._bind_atlas(atlas, index_dir, sources, version, max_new_tokens)
        return lambda query, result: read(query, result)["text"]

    def orient_server(self, atlas, index_dir: str | Path, sources: Mapping[str, bytes] | None = None, *,
                      receipt_path: str | Path, run_id: str, version: str | None = None, max_new_tokens: int = 32,
                      rank_pointers: bool = False):
        """Construct the in-process MCP handler. No network or subprocess is started.

        Use a dedicated Atlas with no reader_fn. Rebuild the handler on source
        changes. Use full output because compact modes may omit reader text.
        rank_pointers=True takes the top k across all indexed spans directly
        from the same feedback pass as the text, with no per-file cap. When
        rebinding by version this requires enable_ranking=True at load.
        Set max_new_tokens=0 with rank_pointers=True to skip the language
        head and decoder. An empty orientation_text is then intentional.
        """
        from atlas.mcp_orient import OrientServer

        if type(rank_pointers) is not bool:
            raise ValueError("rank_pointers must be boolean")
        if type(max_new_tokens) is not int or not (0 if rank_pointers else 1) <= max_new_tokens <= 512:
            raise ValueError("expected 1 to 512 tokens, or 0 with rank_pointers=True")
        if atlas.reader_fn is not None or not run_id.strip():
            raise ValueError("expected an Atlas without a reader hook and a nonempty run ID")
        read = self._bind_atlas(atlas, index_dir, sources, version, max_new_tokens, rank_pointers)
        backend = _ResidentBackend(atlas, read, self._limit, max_new_tokens, rank_pointers)
        return OrientServer(atlas, backend=backend, index_dir=index_dir,
                            receipt_path=receipt_path, run_id=run_id, max_per_source=0 if rank_pointers else 1)

    def load_atlas(self, atlas, index_dir: str | Path, sources: Mapping[str, bytes], *,
                   enable_follow: bool = False, enable_ranking: bool = False, enable_joint: bool = False) -> str:
        """Compile verified sources once and return the version for refinement or binding.

        enable_joint adds a phrase-linked value table for paired lookup.
        Serving exports retain both tables. Editable restores can rebuild
        joint rows from verified sources and cached values without prefill.
        """
        if type(enable_joint) is not bool or (enable_joint and not enable_ranking):
            raise ValueError("joint embeddings require enable_ranking=True")
        binding, checked, graph = _ranking_sources(atlas, index_dir, sources, enable_follow, enable_joint)
        documents = [data.decode("utf-8") for data in checked.values()]
        return self._load(documents, binding, ranking_names=tuple(checked) if enable_ranking else None,
                          joint_graph=graph)

    @torch.no_grad()
    def rank(self, question: str, *, version: str, k: int = 16, use_slots: bool = True, joint: bool = False):
        """Experimental value ranking without decoding or opening sources.

        Run the same private prompt and two feedback steps as ask(). Compare
        with use_slots=False to withhold the global slots. Both arms keep
        the same span index and, in exact mode, the same prefix. In windowed
        mode each span pools local bank values without prior slots, while
        the query can use the final recurrent state. No old bank is kept.
        Returns candidates only. Short fragments without a whole token
        can borrow overlapping tokens from the same document. Fragments
        with no such token are omitted. Pointer byte limits never change.
        A flat score vector abstains. Retired generations raise.

        joint=True selects only the cross-source table. Use lookup for
        paired results or rank_with_followup for attention feedback.
        """
        return self._rank(question, version=version, k=k, use_slots=use_slots, joint=joint)

    def lookup(self, question: str, *, version: str, k: int = 16, use_slots: bool = True,
               step_diagnostics: bool = False, joint: bool = False) -> dict:
        """Return ranked pointers, cosine scores and costs without generating text.

        Requires load_atlas(..., enable_ranking=True). A flat score vector
        returns empty tuples. Scores are similarities, not probabilities.
        Verify each pointer before using it as evidence. Optional step_diagnostics
        returns each private feedback position's own top-k, in chronological order,
        without altering the pooled ranking or invoking another model forward.
        These are descriptive views of the same query, not extra read budgets or
        evidence that either transition is necessary. use_slots=False keeps the
        same corpus table and withholds global slots. With enable_joint=True
        at load, joint=True returns an additional result under "joint" using
        the same private query against cross-source contextualized rows.
        """
        return self._rank(question, version=version, k=k, use_slots=use_slots, details=True,
                          step_diagnostics=step_diagnostics, joint=joint)

    @torch.no_grad()
    def rank_with_followup(self, question: str, *, version: str, gamma: float, k: int = 16,
                           gate_weighted: bool = False, joint: bool = False):
        """Return pointers and a private rank(text) callback for this exact version.

        For a verified second read with the same source and read budgets::

            hits, again = session.rank_with_followup(q, version=v, gamma=gamma)
            if hits:
                opened = follow_verified(ledger, hits[0], q, again, navigate)

        Each callback invocation starts a fresh question using the same first
        read's bias. It never changes the resident memory. A load, accepted
        refinement or invalidation retires the callback. gamma=0 preserves
        the ordinary ranking path. gate_weighted=True discounts heads with
        weak residual gates when computing the follow-up bias. It leaves
        first-pass attention and null-slot configuration unchanged.
        Release the callback after the task.
        """
        return self._rank_with_followup(question, version, gamma, k, gate_weighted, joint=joint)

    @torch.no_grad()
    def _rank_with_followup(self, question, version, gamma, k, gate_weighted, first_cost=None, next_cost=None,
                            *, joint=False):
        """Let offline replays meter both calls without exposing the private bias."""
        from atlas.gated_reader import capture_memory_attention_mass, compute_refractory_bias

        # Stage locally until the complete ranking passes both publication
        # checks. A failed rank must not leak partial per-layer measurements.
        with capture_memory_attention_mass(self._gated, gate_weighted=gate_weighted) as masses:
            pointers = self._rank(question, version=version, k=k, use_slots=True, cost=first_cost, joint=joint)
        if not masses and self._gated.gates_all_zero():
            # The no-grad reader skips memory entirely when all gates are
            # closed. Preserve gamma validation and the mask-free path.
            masses = [torch.zeros(self._params.seeds.shape[1])]
        bias = compute_refractory_bias(masses, gamma)

        def again(text):
            return self._rank(text, version=version, k=k, use_slots=True, refractory_bias=bias, cost=next_cost,
                              joint=joint)

        return pointers, again

    @torch.no_grad()
    def _rank(self, question, *, version, k, use_slots, control=None, cost=None, refractory_bias=None,
              details=False, trained_off=None, step_diagnostics=False, pause=False, joint=False,
              _feedback=None):
        """Only offline paired replays may substitute a private control session."""
        if _feedback is not None and (not step_diagnostics or pause or trained_off is not None
                                      or control is not None or refractory_bias is not None or joint):
            raise ValueError("feedback replay requires unmodified step diagnostics")
        if type(joint) is not bool:
            raise ValueError("expected boolean joint")
        if type(step_diagnostics) is not bool or (step_diagnostics and not details):
            raise ValueError("step diagnostics require detailed lookup")
        if type(pause) is not bool or (pause and (trained_off is not None or refractory_bias is not None)):
            raise ValueError("pause cannot use a fitted transition or follow-up bias")
        if type(k) is not int or k < 1 or type(use_slots) is not bool:
            raise ValueError("expected positive k and boolean use_slots")
        suffix = _question_suffix(question)

        def read(pin):
            world = pin.payload
            if world is None or world.version != version:
                raise RuntimeError("resident corpus retired before ranking")
            if self._reuse and world.writer_stamp != self._writer_stamp():
                raise RuntimeError("writer changed since load")
            binding = world.binding
            if binding is None or binding.value_index is None:
                raise ValueError("load_atlas with enable_ranking=True is required")
            binding.validate()
            reader = self._reader
            prompt = reader.sink_prefix + suffix if world.bank is None else suffix
            ids = reader.tokenizer(prompt, add_special_tokens=world.bank is None, return_tensors="pt")["input_ids"]
            reader._check_seq_limit((0 if world.bank is None else world.bank[2]) + ids.shape[1] + 2, self._limit)
            memory = world.memory if use_slots else None
            if trained_off is not None and (use_slots or world.bank is not None or trained_off.training
                                            or trained_off is self._params.transition):
                raise ValueError("expected an independent eval transition without slots or prefix")
            if control is not None:
                other = control._worlds.head()
                foreign = other.payload
                if (not use_slots or control is self or control._device is not self._device
                        or control._reader is not reader or control._params is not self._params
                        or control._gated is not self._gated or foreign is None or foreign.binding is not None
                        or world.bank is not None or foreign.bank is not None
                        or foreign.cost.packed_window_tokens != world.cost.packed_window_tokens
                        or foreign.corpus_tokens != world.corpus_tokens or foreign.writes != world.writes
                        or foreign.memory is None or foreign.memory is world.memory):
                    raise ValueError("expected a matched-length recurrent control from the same frozen writer")
                memory = foreign.memory
            if refractory_bias is not None:
                from atlas.gated_reader import with_refractory_bias

                if memory is None or control is not None:
                    raise ValueError("refractory bias requires the resident slots")
                # NativeSession prepares only its own unpinned, global-only
                # slots. Never rewrap an externally pinned cache here.
                if (memory.live_custody or memory.slots_sha256 is not None or memory.native_kv
                        or memory.witness_slots is not None or memory.slot_bias is not None):
                    raise ValueError("expected private global slots without other memory")
                private = LatentMemoryInput(global_slots=memory.global_slots)
                biased = with_refractory_bias(private, refractory_bias)
                if biased.slot_bias is not None:
                    memory = self._gated.prepare_memory(biased)
            table = binding.value_index
            diagnostic = {"step_diagnostics": True} if step_diagnostics else {}
            if joint:
                if binding.joint_index is None:
                    raise ValueError("load_atlas with enable_joint=True is required")
                if details:
                    diagnostic["joint_index"] = binding.joint_index
                else:
                    table = binding.joint_index
            lookup = table.readout if details or pause else table.rank
            transition = self._params.transition if trained_off is None else trained_off
            if _feedback is not None:
                transition = partial(_feedback, transition)
            if pause:
                transition = None
                diagnostic["pause"] = True
            result = lookup(reader, self._gated, world.bank, memory, ids.to(reader.device),
                            transition, k, **diagnostic)
            if pause and not details:
                result = result["pointers"]
            if details:
                result.update(version=version, corpus_tokens=world.corpus_tokens, writer_passes=world.writes,
                              reused_windows=world.reused, compilation=world.cost._asdict(),
                              memory_tokens=0 if world.bank is None else world.bank[2],
                              global_slots=self._params.seeds.shape[1], prompt_tokens=ids.shape[1],
                              latent_steps=2, forward_passes=3, generated_tokens=0, stop_reason="rank_only")
            if control is not None and control._worlds.head() is not other:
                raise RuntimeError("control corpus retired during ranking")
            binding.validate()
            return result, ids.shape[1]

        with self._device:
            self._check()
            result = self._worlds.read(read)
            if result.value is None:
                raise RuntimeError("resident corpus retired during ranking")
            pointers, prompt_tokens = result.value
            if cost is not None:
                cost.update(prompt_tokens=prompt_tokens, feedback_positions=0 if pause else 2)
                if pause:
                    cost.update(pause_positions=2)
            return pointers

    def follow(self, pointer, *, version: str, focus: str | None = None,
               method: str = "lexical", k: int = 4):
        """Return cross-source candidates from a verified, versioned index.

        Use value with enable_ranking or restore_serving to explore positive
        centered value similarities without a lexical index. This uses the
        stored span table alone. Similarity does not establish a relationship.
        Use joint for the phrase-linked vectors when loaded or restored.
        Use lexical for a focused term or directional for contextual links.
        Only indexed words present in the given span can be selected.
        No source opens or donor calls. Verify returned spans before citing.
        """
        def rank(pin):
            world = pin.payload
            if world is None or world.version != version:
                raise RuntimeError("resident corpus retired before follow-up")
            binding = world.binding
            if method in ("value", "joint"):
                if focus is not None:
                    raise ValueError("value neighbors do not accept lexical focus")
                if binding is None or binding.value_index is None:
                    raise ValueError("value neighbors require enable_ranking=True")
                if world.writer_stamp != self._writer_stamp():
                    raise RuntimeError("writer changed since load")
                binding.validate()
                table = binding.joint_index if method == "joint" else binding.value_index
                if table is None:
                    raise ValueError("joint neighbors require enable_joint=True at compilation")
                neighbors = table.neighbors(pointer, k)
                binding.validate()
                return neighbors
            if binding is None:
                raise ValueError("load_atlas with enable_follow=True is required")
            return binding.follow(pointer, focus, method, k)

        if method in ("value", "joint"):
            with self._device:
                read = self._worlds.read(rank)
        else:
            read = self._worlds.read(rank)
        if read.value is None:
            raise RuntimeError("resident corpus retired during follow-up")
        return read.value

    def evidence_reader(self, *, version: str, strategy: str = "reserved", gamma: float | None = None,
                        gate_weighted: bool = False, search=None, joint: bool = False):
        """Bind a budgeted harness read to one verified UTF-8 Atlas generation.

        Enable ranking at load. Supply a fresh OpenLedger
        over the same authorized paths for each question. Rebuild on edits.
        Set joint=True to use the stored cross-source table on every native
        ranking, including the second read. External search is unchanged.
        "latent" reads the top 16 ranked candidates directly, without a
        lexical index, even with a one-open budget. An empty rank abstains.
        "latent_follow" takes the first affordable latent result and ranks
        again with its verified text if budget remains. Only new pointers
        from the second ranking are read. This also works without enable_follow.
        An explicit gamma reuses the first ranking's attention for the second.
        "latent_search" instead calls search(prompt) once with the question
        and first verified passage. Only supply an authorized local ranker
        that does not open sources. It may return up to 16 active pointers.
        Empty results stop. The ledger charges both stages. To isolate the
        first choice, supply a ranker that ignores the passage and uses the
        original question alone. No second donor call or lexical index required.
        "reserved" (default) and "reserved_or_latent" require enable_follow.
        The first twelve blind reads stay fixed. Only when a tail exists,
        rank using the first verified passage. An explicit gamma additionally
        runs an initial private ranking for attention-based follow-up.
        "reserved_or_latent" tries direct ranking when no blind span fits.
        This can spend more than the blind arm, within the caller's caps.
        The ledger charges real opens even on failure. Never retry I/O
        automatically or release buffered bytes after a version change.
        """
        import math
        from atlas.benchmarks.verified_opens import follow_reserved, read_ranked

        if type(joint) is not bool:
            raise ValueError("expected boolean joint")
        rank_options = {"version": version, "k": 16}
        if joint:
            rank_options["joint"] = True
        if strategy not in ("reserved", "latent", "latent_follow", "latent_search", "reserved_or_latent"):
            raise ValueError("unknown evidence strategy")
        if (not callable(search) if strategy == "latent_search" else search is not None):
            raise ValueError("supply a local search callable only for latent_search")
        needs_index = strategy in ("reserved", "reserved_or_latent")
        if strategy in ("latent", "latent_search") and gamma is not None:
            raise ValueError("direct ranking has no follow-up bias")
        if gamma is not None and (type(gamma) not in (int, float) or not math.isfinite(gamma) or gamma < 0):
            raise ValueError("expected finite nonnegative gamma")
        if type(gate_weighted) is not bool or (gate_weighted and gamma is None):
            raise ValueError("gate weighting requires an explicit gamma")

        def current():
            pin = self._worlds.head()
            world = pin.payload
            if world is None or world.version != version:
                raise RuntimeError("resident corpus retired during evidence read")
            binding = world.binding
            if binding is None or binding.value_index is None:
                raise ValueError("load_atlas with enable_ranking=True is required")
            if joint and binding.joint_index is None:
                raise ValueError("joint reads require enable_joint=True at compilation")
            if needs_index and binding.follow_index is None:
                raise ValueError("reserved reads require enable_follow=True")
            binding.validate()
            if self._worlds.head() is not pin or self._worlds.is_fenced:
                raise RuntimeError("resident corpus retired during evidence read")
            return binding

        # Reuse the verified source index. Do not capture a retired world's
        # donor cache in a long-lived harness callback.
        index = None
        if needs_index:
            from atlas.benchmarks.native_follow import NavigationIndex

            index = NavigationIndex(current().follow_index)
        current()

        def navigate(question=None, *, method=None, linked, **kwargs):
            current()
            row = index.shortlist(question, method=method, linked=linked, **kwargs)
            current()
            return row

        def read(question, ledger):
            again = None

            def checked(pointers):
                from itertools import islice
                from atlas.snapshot import Pointer

                if pointers is None:
                    raise ValueError("expected ranked pointers or an empty sequence")
                pointers = tuple(islice(pointers, 17))
                if len(pointers) > 16:
                    raise ValueError("expected at most 16 pointers")
                snapshot = current().pin.payload
                if any(not isinstance(p, Pointer) or p.unit_id not in snapshot.active_ids
                       or snapshot.pointers[p.unit_id] != p for p in pointers):
                    raise RuntimeError("ranking does not match the active Atlas generation")
                return pointers

            def expand(prompt):
                current()
                return checked(search(prompt))

            def direct(prompt):
                nonlocal again
                if again is not None:
                    pointers = again(prompt)
                elif strategy == "latent_follow" and gamma is not None:
                    pointers, again = self.rank_with_followup(
                        prompt, gamma=gamma, gate_weighted=gate_weighted, **rank_options)
                else:
                    pointers = self.rank(prompt, **rank_options)
                return checked(pointers)

            def rank(prompt):
                if gamma is None:
                    return self.rank(prompt, **rank_options)
                _, again = self.rank_with_followup(question, gamma=gamma, gate_weighted=gate_weighted, **rank_options)
                return again(prompt)

            current()
            opened = ()
            if index is not None:
                opened = follow_reserved(ledger, question, rank, navigate, validate=current)
            if not opened and strategy != "reserved":
                follow = {"latent_follow": direct, "latent_search": expand}.get(strategy)
                opened = read_ranked(ledger, question, direct, validate=current, follow=follow)
            current()
            return opened

        return read

    def _bind_atlas(self, atlas, index_dir, sources, version, max_new_tokens, rank_pointers=False):
        if (sources is None) == (version is None):
            raise ValueError("supply either complete sources or a loaded Atlas version")
        if sources is not None:
            version = self.load_atlas(atlas, index_dir, sources, enable_ranking=rank_pointers)
        world = self._worlds.head().payload
        if (world is None or world.version != version or world.binding is None
                or world.binding.publication is not atlas._publication
                or world.binding.directory != Path(index_dir).resolve()):
            raise RuntimeError("version is not bound to this Atlas")
        world.binding.validate()
        digest = world.binding.digest
        if rank_pointers and world.binding.value_index is None:
            raise ValueError("load_atlas with enable_ranking=True is required")

        def orient(query, result, rank_k=None):
            if result.loaded_manifest_sha256 != digest:
                raise RuntimeError("orientation and resident corpus have different manifests")
            if rank_pointers and max_new_tokens == 0:
                return self.lookup(query, version=version, k=rank_k)
            # The pinned generation checks the manifest on both sides of decoding.
            answer = self.ask(query, version=version, max_new_tokens=max_new_tokens, rank_k=rank_k)
            if answer["status"] != "generated":
                raise RuntimeError("resident corpus retired during orientation")
            return answer

        return orient

    def load(self, documents: Sequence[str]) -> str:
        """Compile once before any question. Caller supplies sanitized, ordered text."""
        return self._load(documents, None)

    @torch.no_grad()
    def export_checkpoint(self, *, version: str, runtime_sha256: str, serving: bool = False):
        """Return private bytes and a receipt bound to a caller-attested frozen runtime."""
        from atlas.benchmarks.native_checkpoint import encode, encode_serving

        if type(serving) is not bool:
            raise ValueError("serving must be boolean")
        with self._device:
            self._check()
            pin = self._worlds.head()
            world = pin.payload
            if world is None or world.version != version:
                raise RuntimeError("corpus retired before export")
            if not self._reuse or not world.value_windows or world.binding is None:
                raise ValueError("expected ranked recurrent writer checkpoints")
            world.binding.validate()
            if world.writer_stamp != self._writer_stamp():
                raise RuntimeError("writer changed since load")
            result = (encode_serving if serving else encode)(world, runtime_sha256)
            world.binding.validate()
            if self._worlds.head() is not pin or self._worlds.is_fenced or world.writer_stamp != self._writer_stamp():
                raise RuntimeError("corpus or writer changed during export")
            return result

    @torch.no_grad()
    def restore_serving(self, atlas, index_dir, blob, *, receipt, runtime_sha256):
        """Bind final slots and value rows to a trusted, unchanged Atlas manifest.

        The caller independently confirms current authorization, runtime identity
        and snapshot freshness. This checks the persisted manifest, never live
        source files. Verify actual evidence via the ledger before citation.
        No lexical index or intermediate edit history. Reload sources for edits.
        """
        from atlas.benchmarks.native_checkpoint import decode_serving

        old = self._worlds.head()
        if not self._reuse or old.payload is not None:
            raise ValueError("expected an empty session with reuse_writer_prefix=True")
        publication = atlas._publication
        pin = publication.head()
        binding = _Binding(publication, pin, Path(index_dir).resolve(), pin.payload.loaded_manifest_sha256)
        with self._device:
            self._check()
            binding.validate()
            if self._gated.gates_all_zero():
                raise ValueError("session requires active memory gates")
            stamp = self._writer_stamp()
            reader = self._reader
            start = perf_counter()
            slots, index, joint, counts = decode_serving(
                blob, receipt, binding, runtime_sha256, (1, self._params.seeds.shape[1], self._gated.d_atlas),
                reader.n_kv_heads * reader.head_dim, reader.device)
            tokens, windows, prefill, *packed = counts
            if tokens > self._slot_only_limit or bool(packed) != self._pack_documents:
                raise ValueError("incompatible serving corpus limit or packing mode")
            memory = self._gated.prepare_memory(LatentMemoryInput(global_slots=slots))
            cost = _CompileCost(0, prefill, 0, 0, (perf_counter() - start) * 1000, tokens, tuple(packed))
            world = _Corpus(uuid4().hex, None, memory, tokens, 0, (), stamp, windows, cost, (),
                            binding._replace(value_index=index, joint_index=joint))
            binding.validate()
            if self._writer_stamp() != stamp or not self._worlds.publish(old, Pin(old.epoch, old.version + 1, world)):
                raise RuntimeError("writer or corpus changed during serving restore")
            return world.version

    def restore_checkpoint(self, atlas, index_dir, sources, blob, *, receipt, runtime_sha256, enable_follow=False,
                           enable_joint=False):
        """Restore into an empty session. Recheck sources, token IDs and span boundaries.

        Supply an independently trusted receipt and the current runtime digest.
        Reject any miss without running the donor. A successful restore gets
        a new local version and supports incremental edits as usual.
        """
        if not self._reuse or self._worlds.head().payload is not None:
            raise ValueError("expected an empty session with reuse_writer_prefix=True")
        binding, checked, graph = _ranking_sources(atlas, index_dir, sources, enable_follow, enable_joint)
        return self._load([data.decode("utf-8") for data in checked.values()], binding,
                          ranking_names=tuple(checked), restore=(blob, receipt, runtime_sha256), joint_graph=graph)

    @torch.no_grad()
    def _load(self, documents, binding, *, ranking_names=None, restore=None, joint_graph=None):
        old = self._worlds.head()
        if restore is not None and old.payload is not None:
            raise RuntimeError("concurrent corpus replacement")
        empty = Pin(old.epoch, old.version + 1, None)
        if not self._worlds.publish(old, empty):
            raise RuntimeError("concurrent corpus replacement")
        previous = old.payload.checkpoints if old.payload is not None else ()
        previous_docs = old.payload.documents if old.payload is not None else ()
        previous_stamp = old.payload.writer_stamp if old.payload is not None else ()
        old_values = old.payload.value_windows if old.payload is not None else ()
        prior_banks = dict(old.payload.banks) if old.payload is not None else {}
        prior_binding = old.payload.binding if old.payload is not None else None
        if previous and (binding is not None or prior_binding is not None):
            if (binding is None or prior_binding is None
                    or binding.publication is not prior_binding.publication
                    or binding.directory != prior_binding.directory
                    or not prior_binding.pin.payload.source_obs.keys() <= binding.pin.payload.source_obs.keys()):
                previous = previous_docs = old_values = ()
        del prior_binding
        del old
        with self._device:
            self._check()
            if self._worlds.head() is not empty:
                raise RuntimeError("corpus retired before compilation")
            if binding is not None:
                binding.validate()
            if self._gated.gates_all_zero():
                raise ValueError("session requires active memory gates")
            if not documents or isinstance(documents, str):
                raise ValueError("expected a nonempty document sequence")
            reader, p = self._reader, self._params
            stamp = self._writer_stamp()
            if previous_stamp != stamp:
                previous = ()
                previous_docs = ()
            if not previous or ranking_names is None:
                prior_banks.clear()
            tail = _TailBanks(self._edit_bank_bytes if ranking_names is not None else 0)
            replayed = 0
            if restore is not None:
                from atlas.benchmarks.native_checkpoint import decode

                blob, receipt, runtime = restore
                previous, old_values = decode(blob, receipt, binding.digest, runtime,
                                              (1, p.seeds.shape[1], self._gated.d_atlas),
                                              reader.n_kv_heads * reader.head_dim)
            start = perf_counter()
            metadata = ()
            cut = skipped_docs = 0
            offsets = None
            if self._slot_only_limit is None:
                ids = reader.strict_exact_prefix_ids(tuple(documents), max_total_tokens=self._limit)
                windows = (ids,)
            else:
                if self._reuse and ranking_names is None and not self._pack_documents:
                    ids, metadata, cut, skipped_docs = _document_suffix(
                        reader, tuple(documents), previous_docs,
                        self._limit - p.seeds.shape[1] - reader.sink_len, self._slot_only_limit)
                elif ranking_names is not None:
                    ids, offsets = reader._framed_cpu_ids(
                        tuple(documents), max_total_tokens=self._slot_only_limit, with_offsets=True)
                else:
                    ids = reader._framed_cpu_ids(tuple(documents), max_total_tokens=self._slot_only_limit)
                capacity = self._limit - p.seeds.shape[1]
                windows = (_packed_windows(reader, ids, documents, capacity) if self._pack_documents
                           else _writer_windows(ids, reader.sink_len, capacity))
            serialization_ms = (perf_counter() - start) * 1000
            builder = None
            value_windows = []
            if ranking_names is not None:
                snapshot = binding.pin.payload
                pointers = (snapshot.pointers[int(uid)] for uid in snapshot.active_ids)
                builder = ValueBuilder(reader, ids, documents, ranking_names, pointers, offsets=offsets)
                del offsets
            slots = bank = None
            writes = prefill = 0
            reused = cut // (self._limit - p.seeds.shape[1] - reader.sink_len) if cut else 0
            skipped = reused * (self._limit - p.seeds.shape[1])
            checkpoints = list(previous[:reused])
            packed_lengths = []
            for window in windows:
                if self._pack_documents:
                    packed_lengths.append(window.shape[1])
                if self._worlds.head() is not empty:
                    raise RuntimeError("corpus retired during compilation")
                reader._check_seq_limit(window.shape[1] + p.seeds.shape[1], self._limit)
                if self._reuse:
                    digest = hashlib.sha256(window.contiguous().numpy().tobytes()).digest()
                    hit = reused < len(previous) and previous[reused][0] == digest
                    if hit and builder is not None:
                        # Equal token IDs can still have different source byte
                        # boundaries. Restore only the same pooling geometry.
                        hit = reused < len(old_values) and builder.restore(
                            old_values[reused], window.shape[1], reader.device)
                        if hit:
                            value_windows.append(old_values[reused])
                    if hit:
                        tail.retain(digest, prior_banks.get(digest))
                        checkpoints.append(previous[reused])
                        reused += 1
                        skipped += window.shape[1]
                        continue
                    if restore is not None:
                        raise ValueError("checkpoint window or pointer coverage mismatch")
                    # Even if later windows match, their incoming state changed.
                    previous = ()
                    if reused and slots is None:
                        slots = checkpoints[-1][1].to(p.seeds.device, copy=True)
                bank = prior_banks.get(digest) if prior_banks else None
                if bank is None:
                    bank = reader._prefill_cpu_ids(window)
                    prefill += window.shape[1]
                else:
                    replayed += window.shape[1]
                    skipped += window.shape[1]
                if tail.limit:
                    tail.retain(digest, bank)
                if builder is not None:
                    if self._reuse:
                        value_windows.append(builder.append(bank, checkpoint=True))
                    else:
                        builder.append(bank)
                if self._worlds.head() is not empty:
                    raise RuntimeError("corpus retired during compilation")
                if slots is None:
                    slots = write_world(reader, self._gated, bank, p.seeds, p.project)
                else:
                    slots = write_world(reader, self._gated, bank, p.seeds, p.project, prior=slots)
                writes += 1
                if self._slot_only_limit is not None:
                    bank = None
                if self._reuse:
                    checkpoints.append((digest, slots.detach().to("cpu", copy=True)))
            if restore is not None and reused != len(previous):
                raise ValueError("unused checkpoint windows")
            if slots is None and reused:
                slots = checkpoints[-1][1].to(p.seeds.device, copy=True)
            if self._writer_stamp() != stamp:
                raise RuntimeError("writer changed during compilation")
            memory = self._gated.prepare_memory(LatentMemoryInput(global_slots=slots))
            if builder is not None:
                table = builder.finish()
                binding = binding._replace(value_index=table,
                                           joint_index=table.joint(joint_graph) if joint_graph is not None else None)
            retained = sum(t.nbytes for _, t in checkpoints) + sum(w.sums.nbytes for w in value_windows)
            cost = _CompileCost(prefill, skipped, writes * p.seeds.shape[1], retained, serialization_ms,
                                skipped_docs, tuple(packed_lengths), tail.size, replayed)
            world = _Corpus(uuid4().hex, bank, memory, ids.shape[1] + cut, writes, tuple(checkpoints),
                            stamp, reused, cost, metadata, binding, tuple(value_windows),
                            tuple((key, bank) for key, (_, bank) in tail.entries.items()))
            if binding is not None:
                binding.validate()
            new = Pin(empty.epoch, empty.version + 1, world)
            if not self._worlds.publish(empty, new):
                raise RuntimeError("corpus retired during compilation")
            return world.version

    @torch.no_grad()
    def ask(self, question: str, *, version: str | None, max_new_tokens: int = 32,
            rank_k: int | None = None) -> dict:
        """Pass None for query only. Count compilation once per version across calls.

        With enable_ranking=True at load, rank_k requests candidate pointers
        and centered cosine scores from this same query before generation.
        These are suggestions only. Verify bytes before relying on the text.

        Prefill counts include each repeated header. Serialization measures CPU
        input preparation, excluding window assembly, checkpoint hashing and donor
        calls. Checkpoint bytes count only the retained CPU slot tensor payload.
        """
        suffix = _question_suffix(question)
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 512:
            raise ValueError("invalid generation budget")
        if version is not None and not isinstance(version, str):
            raise ValueError("expected a session version or None")
        if rank_k is not None and (version is None or type(rank_k) is not int or rank_k < 1):
            raise ValueError("ranking requires a resident version and positive rank_k")

        with self._device:
            self._check()
            if version is None:
                return self._generate(None, suffix, version, max_new_tokens)
            read = self._worlds.read(lambda pin: self._generate(pin.payload, suffix, version, max_new_tokens, rank_k)
                                      if pin.payload is not None and pin.payload.version == version else None)
            if read.value is None:
                return {"status": "abstained", "version": version}
            return read.value


    def _generate(self, world, suffix, version, max_new_tokens, rank_k=None):
        options = {}
        if rank_k is not None:
            if world is None or world.binding is None or world.binding.value_index is None:
                raise ValueError("load_atlas with enable_ranking=True is required")
            options["_value_readout"] = (world.binding.value_index, rank_k)
        if world is not None and world.binding is not None:
            world.binding.validate()
        if world is not None and world.writer_stamp != self._writer_stamp():
            raise RuntimeError("writer changed since load")
        bank, memory = (None, None) if world is None else (world.bank, world.memory)
        prompt = self._reader.sink_prefix + suffix if bank is None else suffix
        ids = self._reader.tokenizer(prompt, add_special_tokens=bank is None, return_tensors="pt")
        length = (0 if bank is None else bank[2]) + ids["input_ids"].shape[1]
        self._reader._check_seq_limit(length + 2 + max_new_tokens, self._limit)
        result = generate_from_bank(self._reader, bank, prompt, gated=self._gated, memory=memory,
                                    transition=self._params.transition, latent_steps=2,
                                    max_new_tokens=max_new_tokens, **options)
        if world is not None and world.binding is not None:
            world.binding.validate()
        return dict(result, version=version, status="generated",
                    corpus_tokens=0 if world is None else world.corpus_tokens,
                    writer_passes=0 if world is None else world.writes,
                    reused_windows=0 if world is None else world.reused,
                    compilation=None if world is None else world.cost._asdict(),
                    global_slots=0 if world is None else self._params.seeds.shape[1])


    @torch.no_grad()
    def refine(self, *, version: str, questions: Sequence[str], validate, max_new_tokens: int = 32) -> dict:
        """Propose a same-source write, privately probe both worlds, then CAS on acceptance.

        Exact-bank mode only, with the same authorized sources and frozen reader.
        The trusted caller supplies independent fixed development questions and a
        validator returning a bool from (parent answers, proposal answers). The
        writer receives neither questions nor answers. The validator runs under
        the device lock and must not reenter this session or release probe output.
        Rejection or a validator exception leaves the parent unchanged unless
        independently retired. This is not a source-revision or withdrawal API.
        Existing Atlas bindings become stale on acceptance. Rebind explicitly
        with the returned version to retain the accepted state.
        """
        if not isinstance(version, str) or not version or not callable(validate):
            raise ValueError("expected a version and independent validator")
        if isinstance(questions, str) or not questions:
            raise ValueError("expected nonempty independent questions")
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 512:
            raise ValueError("invalid generation budget")
        suffixes = tuple(_question_suffix(q) for q in questions)
        if not suffixes:
            raise ValueError("expected nonempty independent questions")
        with self._device:
            self._check()
            pin = self._worlds.head()
            parent = pin.payload
            if parent is None or parent.version != version:
                raise RuntimeError("corpus retired before refinement")
            if parent.bank is None or self._slot_only_limit is not None:
                raise ValueError("refinement requires an exact corpus bank")

            def current():
                if parent.binding is not None:
                    parent.binding.validate()
                if self._worlds.head() is not pin:
                    raise RuntimeError("corpus retired during refinement")

            current()
            p = self._params
            prior = parent.memory.global_slots
            slots = write_world(self._reader, self._gated, parent.bank, p.seeds, p.project,
                                prior=prior.detach().clone())
            current()
            if torch.equal(slots, prior):
                return {"status": "unchanged", "version": version}
            memory = self._gated.prepare_memory(LatentMemoryInput(global_slots=slots))
            proposal = parent._replace(version=uuid4().hex, memory=memory, writes=1,
                                       cost=_CompileCost(0, 0, p.seeds.shape[1], 0, 0., 0))
            before, after = [], []
            for suffix in suffixes:
                current()
                before.append(self._generate(parent, suffix, version, max_new_tokens))
                current()
                after.append(self._generate(proposal, suffix, proposal.version, max_new_tokens))
            current()
            accepted = validate(tuple(before), tuple(after))
            if type(accepted) is not bool:
                raise TypeError("validator must return bool")
            current()
            if not accepted:
                return {"status": "rejected", "version": version}
            if not self._worlds.publish(pin, Pin(pin.epoch, pin.version + 1, proposal)):
                raise RuntimeError("corpus retired during refinement")
            return {"status": "published", "version": proposal.version}


class _ResidentBackend:
    """Supply Atlas or resident value candidates alongside the generated orientation."""

    kind = "tier1"
    name = "native_resident"

    def __init__(self, atlas, read, limit, max_new_tokens, rank_pointers=False):
        self.atlas, self.read = atlas, read
        self.limit, self.max_new_tokens = limit, max_new_tokens
        self.rank_pointers = rank_pointers
        if rank_pointers:
            from atlas.mcp_orient import folder_counts

            self.name = "native_resident_lookup" if max_new_tokens == 0 else "native_resident_values"
            state = atlas._publication.head().payload
            sources = {state.pointers[int(i)].source_id for i in state.active_ids}
            self.source_count = len(sources)
            self.folders = tuple(folder_counts(sources).items())

    def _resident_result(self, query, k):
        from atlas.engine import FunnelTelemetry, OrientationResult

        pin = self.atlas._publication.head()
        state = pin.payload
        answer = self.read(query, state, rank_k=k)
        if self.atlas._publication.head() is not pin or self.atlas._publication.is_fenced:
            raise RuntimeError("Atlas changed during value ranking")
        pointers = answer["pointers"]
        n, width = len(pointers), answer["indexed_spans"]
        result = OrientationResult(
            query=query, orientation_text="", pointers=pointers, pointer_scores=answer["pointer_scores"],
            pointer_roles=("direct",) * n, sufficiency_score=0., partial=not pointers,
            epoch_id=state.epoch_id, data_version=state.data_version,
            funnel=FunnelTelemetry(len(state.active_ids), width, width, 0, 0., n, n, 0, answer["readout_ms"]),
            active_source_count=self.source_count, active_folder_counts=self.folders,
            loaded_manifest_sha256=state.loaded_manifest_sha256,
            warnings=("Experimental latent ranking. Scores are centered cosine similarities.",))
        return result, answer

    def orient(self, query, *, k, hop2_quota, max_per_source):
        if self.atlas.reader_fn is not None:
            raise RuntimeError("unexpected second reader on resident backend")
        if self.rank_pointers:
            result, answer = self._resident_result(query, k)
        else:
            result = self.atlas.orient(query, k=k, hop2_quota=hop2_quota, max_per_source=max_per_source)
            answer = self.read(query, result)
        version = answer["version"]
        # Account for actual memory inputs. Candidate spans were never opened
        # or fed back to the reader and cannot be counted as evidence used.
        items = [f"{version}:slots"]
        budget = {}
        if self.rank_pointers:
            items.append(f"{version}:values")
            budget = {"indexed_spans": answer["indexed_spans"], "readout_ms": answer["readout_ms"]}
        if answer["memory_tokens"]:
            items.append(f"{version}:prefix")
        lookup = self.rank_pointers and self.max_new_tokens == 0
        text = "" if lookup else answer["text"]
        capped = answer["stop_reason"] == "token_limit"
        available = bool(result.pointers) if lookup else bool(text.strip())
        partial = result.partial or not available or not result.pointers or capped
        note = "Pointer-only lookup." if lookup else "Generated orientation is unverified."
        warnings = (*result.warnings, note + " Open candidate spans before citing them.")
        if capped:
            warnings += ("Reader reached the token limit.",)
        return replace(result, orientation_text=text, partial=partial, warnings=warnings), {
            "actual_backend": self.name, "source_manifest_id": "sha256:" + result.loaded_manifest_sha256,
            "pin_identity": version, "admitted_items": items, "used_items": items,
            "reader_invocations": 1, "latent_steps": answer["latent_steps"],
            "status": "ok" if available else "unavailable", "fallback": False, "raw_source_reads": 0,
            "memory_budget": {"max_total_tokens": self.limit, "max_new_tokens": self.max_new_tokens, **budget,
                              **{key: answer[key] for key in ("corpus_tokens", "writer_passes", "reused_windows",
                                                             "compilation",
                                                             "memory_tokens", "global_slots", "prompt_tokens",
                                                             "generated_tokens", "forward_passes", "stop_reason")}},
        }
