"""In-process harness for authorized development documents, with no disk publication.

With a private eval-mode reader, fitted gated reader and fitted world parameters::

    session = NativeSession(reader, gated, params, max_total_tokens=8192)
    version = session.load(documents)
    answer = session.ask(question, version=version)
    without_corpus = session.ask(question, version=None)
    session.invalidate()

Only use text when status is "generated". A version is local to one load.
"""
from threading import Lock
from typing import NamedTuple, Sequence
from uuid import uuid4

import torch

from atlas.benchmarks.native_answer_loss import NativeWorldParameters, write_world
from atlas.custody import Pin, Publication
from atlas.gated_reader import GatedLatentReader, LatentMemoryInput, PreparedMemoryCache
from atlas.kv_reader import CHAT_QUERY_TAIL, CHAT_SINK_PREFIX, NativeKvReader, _CHAT_CONTROL_RE, active_kv_mask_len
from atlas.native_generate import generate_from_bank


class _Corpus(NamedTuple):
    version: str
    bank: tuple[torch.Tensor, torch.Tensor, int]
    memory: PreparedMemoryCache


class NativeSession:
    """One private, frozen reader per session. Never share it with a training job.

    Load a complete authorized corpus, retain the returned version, and pass it
    with each question. No text is kept here. A replacement immediately retires
    the old version and rebuilds from scratch without inheriting withdrawn facts.
    A failed replacement leaves the session empty unless a newer load succeeded.
    Invalidate before any external withdrawal. This is local versioning only,
    without durable storage, multi-process revocation or source verification.
    """

    def __init__(self, reader: NativeKvReader, gated: GatedLatentReader,
                 params: NativeWorldParameters, *, max_total_tokens: int):
        self._reader, self._gated, self._params = reader, gated, params
        self._limit = max_total_tokens
        self._worlds: Publication[_Corpus | None] = Publication(Pin(0, 0, None))
        self._device = Lock()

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

    @torch.no_grad()
    def load(self, documents: Sequence[str]) -> str:
        """Compile once before any question. Caller supplies sanitized, ordered text."""
        old = self._worlds.head()
        empty = Pin(old.epoch, old.version + 1, None)
        if not self._worlds.publish(old, empty):
            raise RuntimeError("concurrent corpus replacement")
        del old
        with self._device:
            self._check()
            if self._worlds.head() is not empty:
                raise RuntimeError("corpus retired before compilation")
            if self._gated.gates_all_zero():
                raise ValueError("session requires active memory gates")
            if not documents or isinstance(documents, str):
                raise ValueError("expected a nonempty document sequence")
            reader, p = self._reader, self._params
            ids = reader.strict_exact_prefix_ids(tuple(documents), max_total_tokens=self._limit)
            reader._check_seq_limit(ids.shape[1] + p.seeds.shape[1], self._limit)
            bank = reader._prefill_cpu_ids(ids)
            if self._worlds.head() is not empty:
                raise RuntimeError("corpus retired during compilation")
            slots = write_world(reader, self._gated, bank, p.seeds, p.project)
            memory = self._gated.prepare_memory(LatentMemoryInput(global_slots=slots))
            world = _Corpus(uuid4().hex, bank, memory)
            new = Pin(empty.epoch, empty.version + 1, world)
            if not self._worlds.publish(empty, new):
                raise RuntimeError("corpus retired during compilation")
            return world.version

    @torch.no_grad()
    def ask(self, question: str, *, version: str | None, max_new_tokens: int = 32) -> dict:
        """Pass None for query only. Never silently answer against a different version."""
        if not isinstance(question, str) or not question.strip() or _CHAT_CONTROL_RE.search(question):
            raise ValueError("expected a nonempty question without chat controls")
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 512:
            raise ValueError("invalid generation budget")
        if version is not None and not isinstance(version, str):
            raise ValueError("expected a session version or None")
        suffix = f"Question: {question.strip()}\n{CHAT_QUERY_TAIL}"

        def generate(world):
            bank, memory = (None, None) if world is None else (world.bank, world.memory)
            prompt = self._reader.sink_prefix + suffix if world is None else suffix
            ids = self._reader.tokenizer(prompt, add_special_tokens=world is None, return_tensors="pt")
            length = (0 if bank is None else bank[2]) + ids["input_ids"].shape[1]
            self._reader._check_seq_limit(length + 2 + max_new_tokens, self._limit)
            result = generate_from_bank(self._reader, bank, prompt, gated=self._gated, memory=memory,
                                        transition=self._params.transition, latent_steps=2,
                                        max_new_tokens=max_new_tokens)
            return dict(result, version=version, status="generated")

        with self._device:
            self._check()
            if version is None:
                return generate(None)
            read = self._worlds.read(lambda pin: generate(pin.payload)
                                      if pin.payload is not None and pin.payload.version == version else None)
            if read.value is None:
                return {"status": "abstained", "version": version}
            return read.value
