"""Private writer recovery when Atlas has committed ahead of hybrid checkpoints.

Use only within one authorization scope and encoder recipe. Keep the latest
trusted receipt separately. Recovery never mounts the earlier serving map.
"""
from dataclasses import dataclass
from io import BytesIO
import json

import numpy as np

from atlas.benchmarks.embedding_map_session import LocalSearch, _SEARCH_HEADER
from atlas.benchmarks.embedding_snapshot import _receipt
from atlas.benchmarks.embedding_source_update import SourceMapUpdater, _CENTERED
from atlas.benchmarks.native_session import _embedding_binding, _embedding_pointers


@dataclass(frozen=True, repr=False)
class HybridCheckpoint:
    """Two existing writer archives plus a source layout bound to both."""

    cache: bytes
    search: bytes
    layout: bytes

    def _proof(self, runtime):
        if (type(self.layout) is not bytes or len(self.layout) <= 32
                or type(self.cache) is not bytes or not self.cache.startswith(_CENTERED)
                or type(self.search) is not bytes or not self.search.startswith(_SEARCH_HEADER)):
            raise ValueError("invalid hybrid checkpoint")
        digest = self.layout[:32].hex()
        a = _receipt(self.cache, digest, runtime, writer=True)
        b = _receipt(self.search, digest, runtime)
        return _receipt(b"atlas-hybrid-recovery-v1\0" + bytes.fromhex(a + b) + self.layout,
                        digest, runtime, writer=True)

    @classmethod
    def capture(cls, writer, search, *, runtime_sha256):
        """Capture a matching pair while the generation is still active."""
        binding = search._binding
        binding.validate()
        if writer._binding is not binding:
            raise ValueError("expected a matching writer and search")
        cache, _ = writer.export_cache(runtime_sha256=runtime_sha256)
        archive, _ = search.export(runtime_sha256=runtime_sha256, include_stats=True)
        manifest = binding.pin.payload.source_obs
        records = [(s, manifest[s]["content_sha256"], spans) for s, spans in writer._layout.items()]
        layout = bytes.fromhex(binding.digest) + json.dumps(records, separators=(",", ":")).encode()
        checkpoint = cls(cache, archive, layout)
        receipt = checkpoint._proof(runtime_sha256)
        binding.validate()
        return checkpoint, receipt

    def recover(self, atlas, directory, docs, changes, *, target_sha256, receipt, runtime_sha256):
        """Recompute both active writers from the last trusted pair and net changes.

        The caller pins the intended current Atlas manifest digest. Supply
        exactly the complete new bytes of added or edited sources since capture.
        Withdrawals are inferred. No new objects are returned on partial failure.
        """
        binding = _embedding_binding(atlas, directory)
        if binding.digest != target_sha256:
            raise ValueError("unexpected recovery target")
        if self._proof(runtime_sha256) != receipt:
            raise ValueError("hybrid checkpoint receipt mismatch")
        records = json.loads(self.layout[32:])
        layout = {s: tuple(map(tuple, spans)) for s, _, spans in records}
        hashes = {s: digest for s, digest, _ in records}
        offsets = ((s, start) for s, spans in layout.items() for start, _, _ in spans)
        with np.load(BytesIO(self.search[len(_SEARCH_HEADER):]), allow_pickle=False) as arrays:
            stats = json.loads(arrays["stats"].tobytes().decode())
        previous = dict(zip(offsets, stats, strict=True))
        changes = dict(changes)
        bank, writer, work = SourceMapUpdater._resume_delta(
            atlas, binding, docs, runtime_sha256, layout, hashes, self.cache, changes)
        pointers = _embedding_pointers(bank._binding)
        search = LocalSearch._refresh_stats(bank, pointers, changes, previous)
        binding.validate()
        return bank, writer, search, work
