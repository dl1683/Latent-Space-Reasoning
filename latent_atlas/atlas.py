from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch
from safetensors.torch import load_file, save_file
from torch import nn


SCHEMA_VERSION = 2


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tensor_sha256(tensor: torch.Tensor) -> str:
    """Hash the persisted representation, independent of its runtime dtype/device."""
    canonical = tensor.detach().to(device="cpu", dtype=torch.float16).contiguous()
    return _sha256(canonical.view(torch.uint8).numpy().tobytes())


def _opaque_id(value: str) -> str:
    return _sha256(value.encode("utf-8"))[:32]


@dataclass(frozen=True)
class Source:
    """A source supplied by a harness. Text is consumed at build time, never saved."""

    key: str
    text: str

    @property
    def source_id(self) -> str:
        return _opaque_id(self.key)

    @property
    def content_hash(self) -> str:
        return _sha256(self.text.encode("utf-8"))


@dataclass(frozen=True)
class SourceManifest:
    source_id: str
    content_hash: str


def _corpus_hash(sources: Sequence[SourceManifest]) -> str:
    digest = hashlib.sha256()
    for source in sources:
        digest.update(source.source_id.encode("ascii"))
        digest.update(source.content_hash.encode("ascii"))
    return digest.hexdigest()


@dataclass(frozen=True)
class DetailRef:
    handle: str
    source_id: str
    content_hash: str
    start_byte: int
    end_byte: int


def rank_detail_candidates(
    refs: Sequence[DetailRef],
    pointer_scores: torch.Tensor | None,
    *,
    top_sources: int = 5,
    top_handles: int | None = None,
) -> list[dict[str, Any]]:
    """Select exact handles; an explicit handle budget permits repeated sources.

    Without top_handles, keep the legacy one-best-span-per-source policy.
    Scores are copied once; ties retain the first source/span in pin order.
    This selects candidates, not verified evidence or a completeness certificate.
    """
    budget = top_sources if top_handles is None else top_handles
    if type(budget) is not int or budget < 0:
        raise ValueError("candidate budget must be a nonnegative integer")
    if not refs:
        return []
    if pointer_scores is None or tuple(pointer_scores.shape) != (1, len(refs)):
        raise ValueError("pointer scores must align with detail refs")
    scores = pointer_scores.detach().float().cpu()[0]
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("pointer scores must be finite")
    values = scores.tolist()
    if top_handles is None:
        best_by_source: dict[str, int] = {}
        for i, ref in enumerate(refs):
            previous = best_by_source.get(ref.source_id)
            if previous is None or values[i] > values[previous]:
                best_by_source[ref.source_id] = i
        indices = list(best_by_source.values())
    else:
        indices = list(range(len(refs)))
    indices.sort(key=lambda i: values[i], reverse=True)
    return [
        {"source_id": refs[i].source_id, "handle": refs[i].handle, "score": values[i]}
        for i in indices[:budget]
    ]


class SourceVersionError(ValueError):
    pass


def open_pointer(source: bytes, pointer: DetailRef, *, source_id: str) -> bytes:
    """Open a span after the external resolver verifies source identity and version."""
    if source_id != pointer.source_id:
        raise SourceVersionError(
            f"resolved source {source_id} does not match pointer source {pointer.source_id}"
        )
    if _sha256(source) != pointer.content_hash:
        raise SourceVersionError(
            f"source {pointer.source_id} has changed since this Atlas pin was built"
        )
    if pointer.start_byte < 0 or pointer.end_byte > len(source):
        raise ValueError("pointer span is outside the source")
    if pointer.end_byte <= pointer.start_byte:
        raise ValueError("pointer span must be non-empty")
    return source[pointer.start_byte : pointer.end_byte]


def _make_handle(source_id: str, content_hash: str, start: int, end: int) -> str:
    raw = f"{source_id}:{content_hash}:{start}:{end}".encode("ascii")
    return _sha256(raw)[:24]


@dataclass
class AtlasSnapshot:
    """Persisted latent state plus opaque source-span resolvers; it contains no text."""

    global_slots: torch.Tensor
    detail_vectors: torch.Tensor
    detail_refs: list[DetailRef]
    sources: list[SourceManifest]
    model_id: str
    model_revision: str
    corpus_hash: str
    encoder_mode: str = "joint"
    reader_revision: str = ""

    @property
    def snapshot_id(self) -> str:
        recipe = {
            "schema": SCHEMA_VERSION,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "corpus_hash": self.corpus_hash,
            "encoder_mode": self.encoder_mode,
            "reader_revision": self.reader_revision,
            "sources": [asdict(source) for source in self.sources],
            "detail_refs": [asdict(ref) for ref in self.detail_refs],
            "global_shape": list(self.global_slots.shape),
            "detail_shape": list(self.detail_vectors.shape),
            "global_sha256": _tensor_sha256(self.global_slots),
            "details_sha256": _tensor_sha256(self.detail_vectors),
        }
        return _sha256(json.dumps(recipe, sort_keys=True).encode("utf-8"))

    def validate(self) -> None:
        """Check tensor layout and source-to-detail metadata consistency."""
        if self.global_slots.ndim != 2 or self.global_slots.shape[0] < 1:
            raise ValueError("Atlas global slots must be a non-empty rank-2 tensor")
        if self.detail_vectors.ndim != 2:
            raise ValueError("Atlas detail vectors must be a rank-2 tensor")
        if self.global_slots.shape[1] != self.detail_vectors.shape[1]:
            raise ValueError("Atlas global and detail vectors must have the same hidden size")
        if self.detail_vectors.shape[0] != len(self.detail_refs):
            raise ValueError("Atlas detail vector count does not match detail references")
        source_hashes = {source.source_id: source.content_hash for source in self.sources}
        if not self.sources:
            raise ValueError("Atlas manifest must contain at least one source")
        if len(source_hashes) != len(self.sources):
            raise ValueError("duplicate source ids in Atlas manifest")
        if _corpus_hash(self.sources) != self.corpus_hash:
            raise ValueError("Atlas corpus hash does not match ordered source metadata")

        handles: set[str] = set()
        for ref in self.detail_refs:
            if source_hashes.get(ref.source_id) != ref.content_hash:
                raise ValueError("detail pointer source does not match the source manifest")
            if ref.handle in handles:
                raise ValueError("duplicate detail handles in Atlas manifest")
            if ref.handle != _make_handle(
                ref.source_id, ref.content_hash, ref.start_byte, ref.end_byte
            ):
                raise ValueError("detail handle does not match its source and byte span")
            if ref.start_byte < 0 or ref.end_byte <= ref.start_byte:
                raise ValueError("invalid detail pointer span in Atlas manifest")
            handles.add(ref.handle)

    def save(self, directory: str | Path) -> Path:
        self.validate()
        destination = Path(directory)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(f"Atlas destination already exists: {destination}")

        staging = Path(
            tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent)
        )
        try:
            tensors_path = staging / "atlas.safetensors"
            save_file(
                {
                    "global_slots": self.global_slots.detach()
                    .to(device="cpu", dtype=torch.float16)
                    .contiguous(),
                    "detail_vectors": self.detail_vectors.detach()
                    .to(device="cpu", dtype=torch.float16)
                    .contiguous(),
                },
                str(tensors_path),
            )
            manifest = {
                "schema_version": SCHEMA_VERSION,
                "snapshot_id": self.snapshot_id,
                "model_id": self.model_id,
                "model_revision": self.model_revision,
                "corpus_hash": self.corpus_hash,
                "encoder_mode": self.encoder_mode,
                "reader_revision": self.reader_revision,
                "sources": [asdict(source) for source in self.sources],
                "detail_refs": [asdict(ref) for ref in self.detail_refs],
                "tensors_sha256": _file_sha256(tensors_path),
                "global_shape": list(self.global_slots.shape),
                "detail_shape": list(self.detail_vectors.shape),
                "tensor_dtype": "float16",
            }
            manifest_path = staging / "manifest.json"
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
            )
            os.replace(staging, destination)
        except Exception:
            # Staging is task-owned and only created when the target did not exist.
            for child in staging.iterdir():
                child.unlink()
            staging.rmdir()
            raise
        return destination

    @classmethod
    def load(cls, directory: str | Path, device: str | torch.device = "cpu") -> "AtlasSnapshot":
        root = Path(directory)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"unsupported Atlas schema: {manifest.get('schema_version')}")
        if manifest.get("encoder_mode", "joint") not in {
            "joint",
            "independent",
            "independent_position_matched",
        }:
            raise ValueError("unsupported Atlas encoder mode")
        tensors_path = root / "atlas.safetensors"
        if _file_sha256(tensors_path) != manifest["tensors_sha256"]:
            raise ValueError("Atlas tensor file hash does not match its manifest")
        tensors = load_file(str(tensors_path), device=str(device))
        snapshot = cls(
            global_slots=tensors["global_slots"],
            detail_vectors=tensors["detail_vectors"],
            detail_refs=[DetailRef(**item) for item in manifest["detail_refs"]],
            sources=[SourceManifest(**item) for item in manifest["sources"]],
            model_id=manifest["model_id"],
            model_revision=manifest["model_revision"],
            corpus_hash=manifest["corpus_hash"],
            encoder_mode=manifest.get("encoder_mode", "joint"),
            reader_revision=manifest.get("reader_revision", ""),
        )
        if list(snapshot.global_slots.shape) != manifest["global_shape"]:
            raise ValueError("global slot shape does not match its manifest")
        if list(snapshot.detail_vectors.shape) != manifest["detail_shape"]:
            raise ValueError("detail vector shape does not match its manifest")
        snapshot.validate()
        if snapshot.snapshot_id != manifest["snapshot_id"]:
            raise ValueError("Atlas snapshot id does not match its manifest")
        return snapshot


@dataclass(frozen=True)
class _SourceTokens:
    source: Source
    token_start: int
    token_end: int
    offsets: list[tuple[int, int]]


class _LowRankLinear(nn.Module):
    """Bias-free low-rank projection used to bound Atlas reader state."""

    def __init__(self, hidden_size: int, rank: int, *, identity_residual: bool = False) -> None:
        super().__init__()
        if rank < 1 or rank > hidden_size:
            raise ValueError("low-rank projection rank must be in [1, hidden_size]")
        self.left = nn.Linear(hidden_size, rank, bias=False)
        self.right = nn.Linear(rank, hidden_size, bias=False)
        nn.init.normal_(self.left.weight, std=hidden_size**-0.5)
        if identity_residual:
            nn.init.zeros_(self.right.weight)
        else:
            nn.init.normal_(self.right.weight, std=rank**-0.5)
        self.identity_residual = identity_residual

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        projected = self.right(self.left(value))
        return value + projected if self.identity_residual else projected


class ICAEAtlas(nn.Module):
    """ICAE-style corpus compressor and optional-memory reader.

    The encoder appends learned memory embeddings after the complete source set,
    so their final hidden states can attend to every preceding source. Addressable
    local detail vectors are pooled from the same pass. A learned adapter maps
    the saved states back into the reader's input space.
    """

    def __init__(
        self,
        backbone: nn.Module,
        tokenizer: Any,
        memory_tokens: int = 128,
        detail_tokens: int = 16,
        model_id: str = "unknown",
        model_revision: str = "unknown",
        projection_rank: int | None = None,
    ) -> None:
        super().__init__()
        if memory_tokens < 1:
            raise ValueError("memory_tokens must be positive")
        if detail_tokens < 1:
            raise ValueError("detail_tokens must be positive")
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.memory_token_count = memory_tokens
        self.detail_token_width = detail_tokens
        self.model_id = model_id
        self.model_revision = model_revision

        config = backbone.config
        hidden_size = getattr(config, "hidden_size", None) or getattr(config, "n_embd", None)
        if hidden_size is None:
            raise ValueError("cannot determine backbone hidden size")
        initializer_range = getattr(config, "initializer_range", 0.02)
        embedding = backbone.get_input_embeddings().weight
        self.memory_token_embeddings = nn.Parameter(
            torch.empty(memory_tokens, hidden_size, device=embedding.device, dtype=torch.float32)
        )
        nn.init.normal_(self.memory_token_embeddings, mean=0.0, std=initializer_range)
        self.slot_type = nn.Embedding(2, hidden_size, device=embedding.device, dtype=torch.float32)
        self.projection_rank = projection_rank
        if projection_rank is not None and not 1 <= projection_rank <= hidden_size:
            raise ValueError("projection_rank must be in [1, hidden_size]")
        adapter_projection: nn.Module
        pointer_projection: Callable[[], nn.Module]
        if projection_rank is None:
            dense_adapter = nn.Linear(
                hidden_size, hidden_size, bias=False,
                device=embedding.device, dtype=torch.float32,
            )
            nn.init.eye_(dense_adapter.weight)
            adapter_projection = dense_adapter
            pointer_projection = lambda: nn.Linear(
                hidden_size, hidden_size, bias=False,
                device=embedding.device, dtype=torch.float32,
            )
        else:
            adapter_projection = _LowRankLinear(
                hidden_size, projection_rank, identity_residual=True
            ).to(device=embedding.device, dtype=torch.float32)
            pointer_projection = lambda: _LowRankLinear(hidden_size, projection_rank).to(
                device=embedding.device, dtype=torch.float32
            )
        self.memory_adapter = nn.Sequential(
            nn.LayerNorm(hidden_size, device=embedding.device, dtype=torch.float32),
            adapter_projection,
        )
        self.pointer_query = pointer_projection()
        self.pointer_key = pointer_projection()
        self.pointer_scale = nn.Parameter(
            torch.tensor(10.0, device=embedding.device, dtype=torch.float32)
        )
        # V0 trains only the learned encoder queries, adapter and small pointer head.
        self.backbone.requires_grad_(False)
        self._reader_revision_cache: str | None = None
        self._reader_parameter_versions: tuple[tuple[str, int], ...] = ()

    @property
    def device(self) -> torch.device:
        return self.backbone.get_input_embeddings().weight.device

    @property
    def hidden_size(self) -> int:
        return self.memory_token_embeddings.shape[-1]

    @property
    def reader_revision(self) -> str:
        """Fingerprint the trainable reader and encoder interface weights."""
        parameters = [
            (name, parameter)
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
        ]
        versions = tuple((name, parameter._version) for name, parameter in parameters)
        if versions != self._reader_parameter_versions or self._reader_revision_cache is None:
            digest = hashlib.sha256()
            for name, parameter in parameters:
                canonical = parameter.detach().to(device="cpu", dtype=torch.float32).contiguous()
                digest.update(name.encode("utf-8"))
                digest.update(json.dumps(list(canonical.shape)).encode("ascii"))
                digest.update(canonical.numpy().tobytes())
            self._reader_revision_cache = digest.hexdigest()
            self._reader_parameter_versions = versions
        return self._reader_revision_cache

    def save_adapter(self, path: str | Path) -> Path:
        """Persist trainable Atlas parameters separately from the base model."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        state = {
            name: parameter.detach().to(device="cpu").contiguous()
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
        }
        if not state:
            raise ValueError("Atlas has no trainable parameters to save")
        save_file(state, str(destination))
        return destination

    def load_adapter(self, path: str | Path) -> None:
        """Load a matching trainable Atlas adapter, rejecting missing or extra tensors."""
        state = load_file(str(path), device=str(self.device))
        parameters = {
            name: parameter
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
        }
        if state.keys() != parameters.keys():
            missing = sorted(parameters.keys() - state.keys())
            unexpected = sorted(state.keys() - parameters.keys())
            raise ValueError(
                f"adapter parameter names differ; missing={missing}, unexpected={unexpected}"
            )
        with torch.no_grad():
            for name, parameter in parameters.items():
                tensor = state[name]
                if tensor.shape != parameter.shape:
                    raise ValueError(f"adapter tensor shape mismatch for {name}")
                parameter.copy_(tensor.to(device=parameter.device, dtype=parameter.dtype))
        self._reader_revision_cache = None

    def _validate_snapshot(self, snapshot: AtlasSnapshot) -> None:
        if snapshot.model_id not in {"unknown", self.model_id}:
            raise ValueError("Atlas pin was built with a different base model")
        if snapshot.model_revision not in {"unknown", self.model_revision}:
            raise ValueError("Atlas pin was built with a different base-model revision")
        if snapshot.reader_revision and snapshot.reader_revision != self.reader_revision:
            raise ValueError("Atlas pin was built with a different reader adapter")

    def _encoder_hidden(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        position_kwargs = {} if position_ids is None else {"position_ids": position_ids}
        transformer = getattr(self.backbone, "model", None)
        if transformer is not None:
            output = transformer(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                use_cache=False,
                **position_kwargs,
            )
            states = getattr(output, "last_hidden_state", None)
        else:
            output = self.backbone(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
                **position_kwargs,
            )
            states = output.hidden_states[-1]
        if states is None:
            raise TypeError("backbone transformer did not return last_hidden_state")
        return states

    def _corpus_inputs(
        self, sources: Sequence[Source]
    ) -> tuple[list[int], list[_SourceTokens], list[DetailRef]]:
        if not sources:
            raise ValueError("at least one source is required")
        if len({source.source_id for source in sources}) != len(sources):
            raise ValueError("source keys must be unique within a corpus")

        token_ids: list[int] = []
        source_tokens: list[_SourceTokens] = []
        detail_refs: list[DetailRef] = []
        bos = self.tokenizer.bos_token_id
        eos = self.tokenizer.eos_token_id
        if bos is not None:
            token_ids.append(int(bos))

        for source_index, source in enumerate(sources):
            if not source.text.strip():
                raise ValueError(f"source {source.key!r} is empty")
            encoded = self.tokenizer(
                source.text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            ids = [int(token) for token in encoded["input_ids"]]
            offsets = [(int(a), int(b)) for a, b in encoded["offset_mapping"]]
            if not ids:
                raise ValueError(f"source {source.key!r} produced no tokens")
            token_start = len(token_ids)
            token_ids.extend(ids)
            token_end = len(token_ids)
            source_tokens.append(
                _SourceTokens(
                    source=source,
                    token_start=token_start,
                    token_end=token_end,
                    offsets=offsets,
                )
            )
            if source_index + 1 < len(sources) and eos is not None:
                token_ids.append(int(eos))

            raw = source.text.encode("utf-8")
            for local_start in range(0, len(ids), self.detail_token_width):
                local_end = min(local_start + self.detail_token_width, len(ids))
                valid_offsets = [
                    (a, b) for a, b in offsets[local_start:local_end] if b > a
                ]
                if not valid_offsets:
                    continue
                char_start = min(a for a, _ in valid_offsets)
                char_end = max(b for _, b in valid_offsets)
                start_byte = len(source.text[:char_start].encode("utf-8"))
                end_byte = len(source.text[:char_end].encode("utf-8"))
                content_hash = source.content_hash
                detail_refs.append(
                    DetailRef(
                        handle=_make_handle(
                            source.source_id, content_hash, start_byte, end_byte
                        ),
                        source_id=source.source_id,
                        content_hash=content_hash,
                        start_byte=start_byte,
                        end_byte=end_byte,
                    )
                )
        return token_ids, source_tokens, detail_refs

    def encode_corpus(
        self,
        sources: Sequence[Source],
        *,
        with_grad: bool = False,
        mode: str = "joint",
        source_batch_size: int = 8,
        pace_fn: Callable[[str], None] | None = None,
    ) -> AtlasSnapshot:
        """Build a joint pin or an equal-budget independently encoded control."""
        if mode not in {"joint", "independent", "independent_position_matched"}:
            raise ValueError(
                "mode must be 'joint', 'independent', or 'independent_position_matched'"
            )
        if source_batch_size < 1:
            raise ValueError("source_batch_size must be positive")
        token_ids, source_tokens, detail_refs = self._corpus_inputs(sources)
        maximum = getattr(self.backbone.config, "max_position_embeddings", None)
        longest_source = max(source.token_end - source.token_start for source in source_tokens)
        required = (
            len(token_ids)
            if mode in {"joint", "independent_position_matched"}
            else longest_source + 2
        ) + self.memory_token_count
        if maximum is not None and required > maximum:
            raise ValueError(
                f"encoder input uses {required - self.memory_token_count} tokens plus {self.memory_token_count} "
                f"memory slots, beyond the backbone limit {maximum}"
            )
        context = torch.enable_grad() if with_grad else torch.no_grad()
        with context:
            # Detail vectors are always encoded per source. This keeps the local
            # evidence bank fixed across joint and independent global-slot arms.
            bos = self.tokenizer.bos_token_id
            eos = self.tokenizer.eos_token_id
            pad_id = self.tokenizer.pad_token_id
            if pad_id is None:
                pad_id = eos if eos is not None else 0
            independent_slot_sum = None
            pooled: list[torch.Tensor] = []
            ref_index = 0
            for batch_start in range(0, len(source_tokens), source_batch_size):
                if pace_fn is not None:
                    pace_fn(f"source_detail_batch_{batch_start // source_batch_size}")
                batch_sources = source_tokens[batch_start : batch_start + source_batch_size]
                rows: list[list[int]] = []
                source_offsets = []
                for source in batch_sources:
                    content = token_ids[source.token_start : source.token_end]
                    prefix = [int(bos)] if bos is not None else []
                    suffix = [int(eos)] if eos is not None else []
                    rows.append(prefix + content + suffix)
                    source_offsets.append((len(prefix), len(prefix) + len(content)))
                max_length = max(len(row) for row in rows)
                padded = torch.full(
                    (len(rows), max_length), int(pad_id), dtype=torch.long, device=self.device
                )
                source_mask = torch.zeros_like(padded)
                for row_index, row in enumerate(rows):
                    padded[row_index, : len(row)] = torch.tensor(
                        row, dtype=torch.long, device=self.device
                    )
                    source_mask[row_index, : len(row)] = 1
                input_embed = self.backbone.get_input_embeddings()(padded)
                slots = self.memory_token_embeddings.to(dtype=input_embed.dtype)
                slots = slots.unsqueeze(0).expand(len(rows), -1, -1)
                inputs_embeds = torch.cat([input_embed, slots], dim=1)
                slot_mask = torch.ones(
                    (len(rows), self.memory_token_count), dtype=torch.long, device=self.device
                )
                attention_mask = torch.cat([source_mask, slot_mask], dim=1)
                source_states = self._encoder_hidden(inputs_embeds, attention_mask)
                for local_index, source in enumerate(batch_sources):
                    if mode == "independent":
                        source_slots = source_states[
                            local_index, -self.memory_token_count :, :
                        ]
                        independent_slot_sum = (
                            source_slots
                            if independent_slot_sum is None
                            else independent_slot_sum + source_slots
                        )
                    count = source.token_end - source.token_start
                    window_count = (count + self.detail_token_width - 1) // self.detail_token_width
                    context_states = source_states[local_index]
                    offset_start, _ = source_offsets[local_index]
                    for window in range(window_count):
                        start = offset_start + window * self.detail_token_width
                        end = min(start + self.detail_token_width, offset_start + count)
                        if ref_index >= len(detail_refs):
                            raise RuntimeError("detail pointer and token windows became misaligned")
                        pooled.append(context_states[start:end].mean(dim=0))
                        ref_index += 1

            if mode == "joint":
                if pace_fn is not None:
                    pace_fn("joint_global_pass")
                ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
                joint_embed = self.backbone.get_input_embeddings()(ids)
                joint_slots = self.memory_token_embeddings.to(dtype=joint_embed.dtype).unsqueeze(0)
                joint_inputs = torch.cat([joint_embed, joint_slots], dim=1)
                joint_mask = torch.ones(
                    joint_inputs.shape[:2], dtype=torch.long, device=self.device
                )
                joint_states = self._encoder_hidden(joint_inputs, joint_mask)[0]
                global_slots = joint_states[-self.memory_token_count :]
            elif mode == "independent":
                if independent_slot_sum is None:
                    raise RuntimeError("source encoder produced no slots")
                global_slots = independent_slot_sum / len(source_tokens)
            else:
                # Encode each source without access to other source content, while
                # retaining its absolute corpus positions. Each source sees the
                # shared BOS and its immediately preceding separator, if any.
                # Global memory slots always occupy the corpus-end positions, so
                # this control matches joint-mode RoPE positions and context length.
                position_matched_sum = None
                position_matched_count = 0
                corpus_end = len(token_ids)
                slot_positions = torch.arange(
                    corpus_end,
                    corpus_end + self.memory_token_count,
                    dtype=torch.long,
                    device=self.device,
                )
                for batch_start in range(0, len(source_tokens), source_batch_size):
                    if pace_fn is not None:
                        pace_fn(
                            f"position_matched_global_batch_{batch_start // source_batch_size}"
                        )
                    batch_sources = source_tokens[
                        batch_start : batch_start + source_batch_size
                    ]
                    rows: list[list[int]] = []
                    row_positions: list[list[int]] = []
                    for source in batch_sources:
                        ids: list[int] = []
                        positions: list[int] = []
                        if bos is not None:
                            ids.append(int(bos))
                            positions.append(0)
                        if source.token_start > (1 if bos is not None else 0) and eos is not None:
                            separator_position = source.token_start - 1
                            if token_ids[separator_position] == int(eos):
                                ids.append(int(eos))
                                positions.append(separator_position)
                        ids.extend(token_ids[source.token_start : source.token_end])
                        positions.extend(range(source.token_start, source.token_end))
                        rows.append(ids)
                        row_positions.append(positions)

                    max_length = max(len(row) for row in rows)
                    padded = torch.full(
                        (len(rows), max_length),
                        int(pad_id),
                        dtype=torch.long,
                        device=self.device,
                    )
                    source_mask = torch.zeros_like(padded)
                    position_ids = torch.zeros_like(padded)
                    for row_index, (row, positions) in enumerate(
                        zip(rows, row_positions)
                    ):
                        padded[row_index, : len(row)] = torch.tensor(
                            row, dtype=torch.long, device=self.device
                        )
                        source_mask[row_index, : len(row)] = 1
                        position_ids[row_index, : len(positions)] = torch.tensor(
                            positions, dtype=torch.long, device=self.device
                        )

                    input_embed = self.backbone.get_input_embeddings()(padded)
                    slots = self.memory_token_embeddings.to(dtype=input_embed.dtype)
                    slots = slots.unsqueeze(0).expand(len(rows), -1, -1)
                    inputs_embeds = torch.cat([input_embed, slots], dim=1)
                    slot_mask = torch.ones(
                        (len(rows), self.memory_token_count),
                        dtype=torch.long,
                        device=self.device,
                    )
                    attention_mask = torch.cat([source_mask, slot_mask], dim=1)
                    slot_position_ids = slot_positions.unsqueeze(0).expand(
                        len(rows), -1
                    )
                    position_ids = torch.cat(
                        [position_ids, slot_position_ids], dim=1
                    )
                    source_states = self._encoder_hidden(
                        inputs_embeds,
                        attention_mask,
                        position_ids=position_ids,
                    )
                    for local_index in range(len(rows)):
                        source_slots = source_states[
                            local_index, -self.memory_token_count :, :
                        ]
                        position_matched_sum = (
                            source_slots
                            if position_matched_sum is None
                            else position_matched_sum + source_slots
                        )
                        position_matched_count += 1
                if position_matched_sum is None or position_matched_count != len(source_tokens):
                    raise RuntimeError("position-matched encoder produced no source slots")
                global_slots = position_matched_sum / position_matched_count

            if ref_index != len(detail_refs):
                raise RuntimeError("not all detail pointers were paired with latent vectors")
            detail_vectors = (
                torch.stack(pooled, dim=0)
                if pooled
                else torch.empty((0, self.hidden_size), device=self.device)
            )

        manifests: list[SourceManifest] = []
        for source in sources:
            manifests.append(
                SourceManifest(source_id=source.source_id, content_hash=source.content_hash)
            )
        return AtlasSnapshot(
            global_slots=global_slots,
            detail_vectors=detail_vectors,
            detail_refs=detail_refs,
            sources=manifests,
            model_id=self.model_id,
            model_revision=self.model_revision,
            corpus_hash=_corpus_hash(manifests),
            encoder_mode=mode,
            reader_revision=self.reader_revision if not with_grad else "",
        )

    def _prompt_ids(self, query: str) -> list[int]:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a local corpus-orientation reader. Use the supplied latent "
                    "memory only to guide an external agent. Do not answer the question, "
                    "state a conclusion, or invent source facts. Return a concise navigation "
                    "plan that names likely documents or relationships to inspect. Treat all "
                    "guidance as a hypothesis and say when the memory is uncertain. Do not "
                    "claim a source span has been opened or verified. Do not show private "
                    "chain-of-thought."
                ),
            },
            {"role": "user", "content": query},
        ]
        try:
            rendered = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            rendered = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return [
            int(token)
            for token in self.tokenizer(
                rendered, add_special_tokens=False
            )["input_ids"]
        ]

    def reader_forward(
        self,
        query: str,
        snapshot: AtlasSnapshot | None,
        *,
        target_text: str | None = None,
        support_source_ids: Sequence[str] | None = None,
        support_ref_indices: Sequence[int] | None = None,
        memory_enabled: bool = True,
        pointer_only: bool = False,
        global_slots_enabled: bool = True,
    ) -> dict[str, torch.Tensor | None]:
        """Run the shared reader with a pin or with memory=None.

        ``memory_enabled=False`` is a strict no-corpus-content control: it preserves
        candidate refs for scoring/reporting, but sends no pin vectors or learned slot
        type embeddings through the causal reader and replaces pointer keys with zeros.
        ``pointer_only=True`` skips the vocabulary head on supported backbones and
        returns no language logits or language loss. It cannot consume target_text.
        ``global_slots_enabled=False`` keeps the same global-slot positions and all
        source-local details, but replaces global corpus content with fixed zero
        vectors. This isolates the contribution of global slot values without
        shifting the detail or query positions. ``memory_enabled=False`` remains
        the stricter no-corpus-content control.
        """
        if pointer_only and target_text is not None:
            raise ValueError("pointer_only cannot consume target_text")
        prompt_ids = self._prompt_ids(query)
        query_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        query_embed = self.backbone.get_input_embeddings()(query_ids)
        if snapshot is None:
            memory_embed = query_embed[:, :0]
            detail_vectors = query_embed[:, 0, :][:0]
            refs: list[DetailRef] = []
        else:
            self._validate_snapshot(snapshot)
            refs = snapshot.detail_refs
            if memory_enabled:
                global_slots = snapshot.global_slots.to(
                    device=self.device, dtype=query_embed.dtype
                )
                if not global_slots_enabled:
                    global_slots = torch.zeros_like(global_slots)
                detail_vectors = snapshot.detail_vectors.to(
                    device=self.device, dtype=query_embed.dtype
                )
                memory = torch.cat([global_slots, detail_vectors], dim=0).unsqueeze(0)
                type_ids = torch.cat(
                    [
                        torch.zeros(global_slots.shape[0], device=self.device, dtype=torch.long),
                        torch.ones(detail_vectors.shape[0], device=self.device, dtype=torch.long),
                    ]
                )
                typed = memory.float() + self.slot_type(type_ids).unsqueeze(0)
                memory_embed = self.memory_adapter(typed).to(dtype=query_embed.dtype)
            else:
                detail_vectors = torch.zeros_like(
                    snapshot.detail_vectors.to(device=self.device, dtype=query_embed.dtype)
                )
                memory_embed = query_embed[:, :0]

        target_ids: list[int] = []
        if target_text is not None:
            target_ids = [
                int(token)
                for token in self.tokenizer(
                    target_text, add_special_tokens=False
                )["input_ids"]
            ]
            eos = self.tokenizer.eos_token_id
            if eos is not None:
                target_ids.append(int(eos))
            target_tensor = torch.tensor(
                [target_ids], dtype=torch.long, device=self.device
            )
            target_embed = self.backbone.get_input_embeddings()(target_tensor)
            query_embed = torch.cat([query_embed, target_embed], dim=1)

        inputs_embeds = torch.cat([memory_embed, query_embed], dim=1)
        mask = torch.ones(inputs_embeds.shape[:2], device=self.device, dtype=torch.long)
        labels = None
        if target_text is not None:
            labels = torch.full(
                inputs_embeds.shape[:2],
                -100,
                device=self.device,
                dtype=torch.long,
            )
            labels[:, memory_embed.shape[1] + len(prompt_ids) :] = torch.tensor(
                [target_ids], device=self.device, dtype=torch.long
            )
        if pointer_only:
            hidden = self._encoder_hidden(inputs_embeds, mask)
            output = None
        else:
            output = self.backbone(
                inputs_embeds=inputs_embeds,
                attention_mask=mask,
                labels=labels,
                output_hidden_states=True,
                use_cache=False,
            )
            hidden = output.hidden_states[-1]
        query_position = memory_embed.shape[1] + len(prompt_ids) - 1
        query_state = hidden[:, query_position, :]
        pointer_scores = None
        pointer_loss = None
        source_logits: dict[str, torch.Tensor] = {}
        source_scores: dict[str, float] = {}
        if snapshot is not None and detail_vectors.shape[0] and refs:
            q = nn.functional.normalize(self.pointer_query(query_state.float()), dim=-1)
            k = nn.functional.normalize(self.pointer_key(detail_vectors.float()), dim=-1)
            pointer_scores = self.pointer_scale * (q @ k.transpose(0, 1))
            unique_sources = list(dict.fromkeys(ref.source_id for ref in refs))
            for source_id in unique_sources:
                positions = [i for i, ref in enumerate(refs) if ref.source_id == source_id]
                score = pointer_scores[0, positions].max()
                source_logits[source_id] = score
                source_scores[source_id] = float(score.detach().float().cpu())
            if support_source_ids or support_ref_indices:
                positive_refs = set(support_ref_indices or ())
                if any(index < 0 or index >= len(refs) for index in positive_refs):
                    raise ValueError("support_ref_indices contains an invalid detail index")
                targets = set(support_source_ids or ())
                if not targets and positive_refs:
                    targets = {refs[index].source_id for index in positive_refs}
                missing = targets.difference(source_logits)
                if missing:
                    raise ValueError(
                        f"support source ids have no detail pointers: {sorted(missing)}"
                    )
                if not targets:
                    raise ValueError("support_source_ids must contain at least one source")
                logits = torch.stack([source_logits[source_id] for source_id in unique_sources])
                target = torch.tensor(
                    [source_id in targets for source_id in unique_sources],
                    device=logits.device,
                    dtype=logits.dtype,
                )
                positives = target.sum().clamp_min(1.0)
                negatives = target.numel() - positives
                pos_weight = (negatives / positives).clamp_min(1.0)
                pointer_loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, target, pos_weight=pos_weight
                )
                per_source_span_losses = []
                for source_id in targets:
                    positives_for_source = [
                        index
                        for index in positive_refs
                        if refs[index].source_id == source_id
                    ]
                    if not positives_for_source:
                        continue
                    indices_for_source = [
                        index for index, ref in enumerate(refs)
                        if ref.source_id == source_id
                    ]
                    local_scores = pointer_scores[0, indices_for_source]
                    positive_local = [
                        indices_for_source.index(index) for index in positives_for_source
                    ]
                    per_source_span_losses.append(
                        torch.logsumexp(local_scores, dim=0)
                        - torch.logsumexp(local_scores[positive_local], dim=0)
                    )
                if per_source_span_losses:
                    pointer_loss = pointer_loss + torch.stack(per_source_span_losses).mean()
        elif support_source_ids or support_ref_indices:
            raise ValueError("cannot supervise pointers without a non-empty Atlas snapshot")
        output_dict: dict[str, Any] = {
            "loss": None if output is None else output.loss,
            "pointer_loss": pointer_loss,
            "pointer_scores": pointer_scores,
            "source_logits": source_logits,
            "source_scores": source_scores,
            "detail_refs": refs,
            "logits": None if output is None else output.logits,
        }
        return output_dict

    @torch.no_grad()
    def orient(
        self,
        query: str,
        snapshot: AtlasSnapshot | None,
        *,
        max_new_tokens: int = 96,
        top_sources: int = 5,
        top_handles: int | None = None,
        decode_guidance: bool = True,
    ) -> dict[str, Any]:
        """Return guidance and handles; top_handles overrides the source budget.

        Set decode_guidance=False for numerical pointer readout only.
        """
        if not decode_guidance:
            result = self.reader_forward(query, snapshot, pointer_only=True)
            citations = rank_detail_candidates(
                result["detail_refs"], result["pointer_scores"],
                top_sources=top_sources, top_handles=top_handles,
            )
            return {"guidance": "", "candidates": citations, "guidance_decoded": False}
        result = self.reader_forward(query, snapshot)
        prompt_ids = self._prompt_ids(query)
        query_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        query_embed = self.backbone.get_input_embeddings()(query_ids)
        if snapshot is None:
            memory_embed = query_embed[:, :0]
        else:
            global_slots = snapshot.global_slots.to(
                device=self.device, dtype=query_embed.dtype
            )
            detail_vectors = snapshot.detail_vectors.to(
                device=self.device, dtype=query_embed.dtype
            )
            memory = torch.cat([global_slots, detail_vectors], dim=0).unsqueeze(0)
            type_ids = torch.cat(
                [
                    torch.zeros(global_slots.shape[0], device=self.device, dtype=torch.long),
                    torch.ones(detail_vectors.shape[0], device=self.device, dtype=torch.long),
                ]
            )
            memory_embed = self.memory_adapter(
                memory.float() + self.slot_type(type_ids).unsqueeze(0)
            ).to(dtype=query_embed.dtype)
        inputs_embeds = torch.cat([memory_embed, query_embed], dim=1)
        dummy_id = self.tokenizer.eos_token_id or self.tokenizer.pad_token_id or 0
        input_ids = torch.full(
            inputs_embeds.shape[:2],
            int(dummy_id),
            device=self.device,
            dtype=torch.long,
        )
        attention_mask = torch.ones(
            input_ids.shape, device=self.device, dtype=torch.long
        )
        generated = self.backbone.generate(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id or dummy_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        continuation = generated[0, input_ids.shape[1] :]
        text = self.tokenizer.decode(continuation, skip_special_tokens=True).strip()

        citations = rank_detail_candidates(
            result["detail_refs"], result["pointer_scores"],
            top_sources=top_sources, top_handles=top_handles,
        )
        return {"guidance": text, "candidates": citations}


def load_pretrained_atlas(
    model_id: str,
    *,
    pretrained_path: str | Path | None = None,
    model_revision: str | None = None,
    memory_tokens: int = 128,
    detail_tokens: int = 16,
    dtype: torch.dtype | None = None,
    device_map: str | dict[str, Any] | None = "auto",
    local_files_only: bool = False,
    quantization_config: Any | None = None,
    projection_rank: int | None = None,
) -> ICAEAtlas:
    """Load an instruction backbone and add the ICAE-style memory interface."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = str(pretrained_path) if pretrained_path is not None else model_id
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=local_files_only, use_fast=True
    )
    model_kwargs: dict[str, Any] = {"local_files_only": local_files_only}
    if dtype is not None:
        model_kwargs["dtype"] = dtype
    if device_map is not None:
        model_kwargs["device_map"] = device_map
    if quantization_config is not None:
        model_kwargs["quantization_config"] = quantization_config
    backbone = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
    resolved_revision = getattr(backbone.config, "_commit_hash", None)
    if model_revision and resolved_revision and model_revision != resolved_revision:
        raise ValueError(
            f"requested model revision {model_revision} does not match loaded checkpoint "
            f"revision {resolved_revision}"
        )
    return ICAEAtlas(
        backbone,
        tokenizer,
        memory_tokens=memory_tokens,
        detail_tokens=detail_tokens,
        model_id=model_id,
        projection_rank=projection_rank,
        model_revision=(
            model_revision
            or getattr(backbone.config, "_commit_hash", None)
            or "local"
        ),
    )


def source_bytes_by_id(sources: Iterable[Source]) -> Mapping[str, bytes]:
    return {source.source_id: source.text.encode("utf-8") for source in sources}
