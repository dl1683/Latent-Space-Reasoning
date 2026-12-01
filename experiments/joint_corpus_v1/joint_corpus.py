"""Joint latent corpus memory with persistent source-aligned document states.

This is a research prototype, not a general language model. It uses a frozen
text embedder at corpus-write/query boundaries, a learned set encoder that
mixes the whole corpus through shared latent slots, and a recurrent reader
that updates a task-local workspace over the persistent corpus state.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

import torch
from torch import Tensor, nn
import torch.nn.functional as F


SCHEMA = "lsr-joint-corpus-world-v1"
QUERY_INSTRUCTION = (
    "Retrieve the passages that together provide evidence for answering the question."
)


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _tensor_sha256(tensor: Tensor) -> str:
    value = tensor.detach().to("cpu").contiguous()
    return _sha256_bytes(value.reshape(-1).view(torch.uint8).numpy().tobytes())


@dataclass(frozen=True)
class CorpusChunk:
    """One source-aligned text unit represented by one corpus state row."""

    chunk_id: str
    source_id: str
    text: str
    source_uri: str | None = None
    revision: str | None = None
    start_char: int = 0
    end_char: int | None = None

    def __post_init__(self) -> None:
        if not self.chunk_id or not self.source_id or not self.text.strip():
            raise ValueError("each corpus chunk needs an ID, source ID, and nonempty text")
        if type(self.start_char) is not int or self.start_char < 0:
            raise ValueError("start_char must be a nonnegative integer")
        if self.end_char is not None and (
            type(self.end_char) is not int or self.end_char < self.start_char
        ):
            raise ValueError("end_char must be an integer at or after start_char")


def normalize_chunks(items: list[CorpusChunk | dict]) -> tuple[CorpusChunk, ...]:
    chunks = []
    for item in items:
        if isinstance(item, CorpusChunk):
            chunk = item
        elif isinstance(item, dict):
            chunk_id = item.get("chunk_id", item.get("id"))
            source_id = item.get("source_id", chunk_id)
            chunk = CorpusChunk(
                chunk_id=str(chunk_id) if chunk_id is not None else "",
                source_id=str(source_id) if source_id is not None else "",
                text=str(item.get("text", "")),
                source_uri=item.get("source_uri", item.get("uri")),
                revision=item.get("revision"),
                start_char=item.get("start_char", 0),
                end_char=item.get("end_char"),
            )
        else:
            raise TypeError("corpus entries must be CorpusChunk objects or dictionaries")
        chunks.append(chunk)
    if not chunks:
        raise ValueError("the corpus must contain at least one text chunk")
    ids = [chunk.chunk_id for chunk in chunks]
    if len(set(ids)) != len(ids):
        raise ValueError("chunk IDs must be unique")
    return tuple(chunks)


def corpus_digest(chunks: tuple[CorpusChunk, ...]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(_canonical_json(asdict(chunk)))
        digest.update(b"\n")
    return digest.hexdigest()


class JointCorpusBlock(nn.Module):
    """Bidirectional information exchange through a shared latent slot bank."""

    def __init__(self, width: int, heads: int, expansion: int = 3) -> None:
        super().__init__()
        self.slot_norm = nn.LayerNorm(width)
        self.doc_norm = nn.LayerNorm(width)
        self.slot_reads_docs = nn.MultiheadAttention(
            width, heads, dropout=0.0, batch_first=True
        )
        self.doc_reads_slots = nn.MultiheadAttention(
            width, heads, dropout=0.0, batch_first=True
        )
        self.slot_ffn_norm = nn.LayerNorm(width)
        self.doc_ffn_norm = nn.LayerNorm(width)
        self.slot_ffn = nn.Sequential(
            nn.Linear(width, width * expansion),
            nn.GELU(),
            nn.Linear(width * expansion, width),
        )
        self.doc_ffn = nn.Sequential(
            nn.Linear(width, width * expansion),
            nn.GELU(),
            nn.Linear(width * expansion, width),
        )

    def forward(self, docs: Tensor, slots: Tensor) -> tuple[Tensor, Tensor]:
        # The slots aggregate across every corpus row; the updated corpus rows
        # then receive information from that shared, corpus-specific state.
        slot_norm = self.slot_norm(slots)
        doc_norm = self.doc_norm(docs)
        slot_delta, _ = self.slot_reads_docs(
            slot_norm, doc_norm, doc_norm, need_weights=False
        )
        slots = slots + slot_delta
        slots = slots + self.slot_ffn(self.slot_ffn_norm(slots))

        slot_norm = self.slot_norm(slots)
        doc_norm = self.doc_norm(docs)
        doc_delta, _ = self.doc_reads_slots(
            doc_norm, slot_norm, slot_norm, need_weights=False
        )
        docs = docs + doc_delta
        docs = docs + self.doc_ffn(self.doc_ffn_norm(docs))
        return docs, slots


class JointCorpusEncoder(nn.Module):
    """Permutation-equivariant joint encoding of a variable-sized text corpus."""

    def __init__(
        self,
        input_width: int = 1024,
        width: int = 128,
        slots: int = 32,
        layers: int = 1,
        heads: int = 4,
    ) -> None:
        super().__init__()
        if input_width <= 0 or width <= 0 or slots <= 0 or layers <= 0:
            raise ValueError("encoder dimensions and layer counts must be positive")
        if width % heads:
            raise ValueError("hidden width must be divisible by the attention head count")
        self.input_width = input_width
        self.width = width
        self.slot_count = slots
        self.layer_count = layers
        self.head_count = heads
        self.document_projection = nn.Sequential(
            nn.LayerNorm(input_width),
            nn.Linear(input_width, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
        )
        self.slot_seed = nn.Parameter(torch.empty(slots, width))
        nn.init.normal_(self.slot_seed, mean=0.0, std=width**-0.5)
        self.blocks = nn.ModuleList(
            [JointCorpusBlock(width, heads) for _ in range(layers)]
        )
        self.document_output_norm = nn.LayerNorm(width)
        self.slot_output_norm = nn.LayerNorm(width)

    def independent_rows(self, document_vectors: Tensor) -> tuple[Tensor, Tensor]:
        """Project isolated document vectors without cross-document mixing."""
        if document_vectors.ndim != 2 or document_vectors.shape[0] == 0:
            raise ValueError("document vectors must have shape [nonempty corpus, width]")
        docs = self.document_projection(document_vectors).unsqueeze(0)
        slots = torch.zeros(
            (1, self.slot_count, self.width),
            dtype=docs.dtype,
            device=docs.device,
        )
        return self.document_output_norm(docs[0]), slots[0]

    def forward(self, document_vectors: Tensor) -> tuple[Tensor, Tensor]:
        if (
            document_vectors.ndim != 2
            or document_vectors.shape[0] == 0
            or document_vectors.shape[1] != self.input_width
        ):
            raise ValueError(
                f"document vectors must have shape [nonempty corpus, {self.input_width}]"
            )
        docs = self.document_projection(document_vectors).unsqueeze(0)
        slots = self.slot_seed.unsqueeze(0)
        for block in self.blocks:
            docs, slots = block(docs, slots)
        return self.document_output_norm(docs[0]), self.slot_output_norm(slots[0])


class LatentReadWriteStep(nn.Module):
    """One shared update over the task-local state and local corpus-slot copy."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.update = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=width * 3,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

    def forward(self, state: Tensor, slots: Tensor) -> tuple[Tensor, Tensor]:
        joined = torch.cat((state.unsqueeze(1), slots), dim=1)
        joined = self.update(joined)
        return joined[:, 0], joined[:, 1:]


class JointCorpusModel(nn.Module):
    """Corpus-wide latent writer and recurrent, query-local latent reader."""

    def __init__(
        self,
        input_width: int = 1024,
        width: int = 128,
        slots: int = 32,
        memory_layers: int = 1,
        heads: int = 4,
    ) -> None:
        super().__init__()
        self.architecture = {
            "input_width": input_width,
            "width": width,
            "slots": slots,
            "memory_layers": memory_layers,
            "heads": heads,
        }
        self.encoder = JointCorpusEncoder(
            input_width=input_width,
            width=width,
            slots=slots,
            layers=memory_layers,
            heads=heads,
        )
        self.query_projection = nn.Sequential(
            nn.LayerNorm(input_width),
            nn.Linear(input_width, width),
            nn.GELU(),
            nn.LayerNorm(width),
        )
        self.read_write_step = LatentReadWriteStep(width, heads)
        self.read_evidence = nn.GRUCell(width, width)
        self.logit_scale = nn.Parameter(torch.tensor(2.3025851))

    def _couple(self, state: Tensor, slots: Tensor) -> tuple[Tensor, Tensor]:
        if slots.ndim == 2:
            slots = slots.unsqueeze(0).expand(state.shape[0], -1, -1)
        return self.read_write_step(state, slots)

    def score_state(self, state: Tensor, document_states: Tensor) -> Tensor:
        query = F.normalize(state, dim=-1)
        documents = F.normalize(document_states, dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        return scale * (query @ documents.transpose(0, 1))

    def first_step_scores(
        self, query_vectors: Tensor, document_states: Tensor, slots: Tensor
    ) -> Tensor:
        if query_vectors.ndim == 1:
            query_vectors = query_vectors.unsqueeze(0)
        state = self.query_projection(query_vectors)
        state, _ = self._couple(state, slots)
        return self.score_state(state, document_states)

    def teacher_forced_loss(
        self,
        query_vectors: Tensor,
        document_states: Tensor,
        slots: Tensor,
        targets: Tensor,
        target_counts: Tensor,
    ) -> Tensor:
        """Train each recurrent read to select a distinct gold evidence row."""
        if query_vectors.ndim != 2 or targets.ndim != 2:
            raise ValueError("queries and targets must be two-dimensional batches")
        batch, steps = targets.shape
        if query_vectors.shape[0] != batch or target_counts.shape != (batch,):
            raise ValueError("query, target, and target-count batches do not align")
        if targets.shape[1] == 0:
            raise ValueError("at least one evidence target is required")

        state = self.query_projection(query_vectors)
        local_slots = slots.unsqueeze(0).expand(batch, -1, -1)
        excluded = torch.zeros(
            (batch, document_states.shape[0]),
            dtype=torch.bool,
            device=query_vectors.device,
        )
        losses = []
        for step in range(steps):
            state, local_slots = self._couple(state, local_slots)
            scores = self.score_state(state, document_states)
            scores = scores.masked_fill(excluded, -1.0e4)
            active = target_counts > step
            if bool(active.any()):
                chosen = targets[:, step].clamp_min(0)
                losses.append(F.cross_entropy(scores[active], chosen[active]))

                valid = active.unsqueeze(1)
                newly_excluded = torch.zeros_like(excluded)
                newly_excluded.scatter_(1, chosen.unsqueeze(1), valid)
                excluded = excluded | newly_excluded
                evidence = document_states.index_select(0, chosen)
                proposed = self.read_evidence(evidence, state)
                state = torch.where(active.unsqueeze(1), proposed, state)
        if not losses:
            raise ValueError("training batch contains no positive evidence")
        return torch.stack(losses).mean()

    def read(
        self,
        query_vectors: Tensor,
        document_states: Tensor,
        slots: Tensor,
        *,
        hops: int = 2,
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Select evidence sequentially while updating only a query-local state."""
        if hops <= 0:
            raise ValueError("hops must be positive")
        if query_vectors.ndim == 1:
            query_vectors = query_vectors.unsqueeze(0)
        state = self.query_projection(query_vectors)
        local_slots = slots.unsqueeze(0).expand(query_vectors.shape[0], -1, -1).clone()
        excluded = torch.zeros(
            (query_vectors.shape[0], document_states.shape[0]),
            dtype=torch.bool,
            device=query_vectors.device,
        )
        selections: list[Tensor] = []
        traces: list[Tensor] = []
        for step in range(hops):
            state, local_slots = self._couple(state, local_slots)
            scores = self.score_state(state, document_states)
            scores = scores.masked_fill(excluded, -torch.inf)
            chosen = scores.argmax(dim=-1)
            selections.append(chosen)
            traces.append(scores)
            excluded.scatter_(1, chosen.unsqueeze(1), True)
            if step + 1 < hops:
                evidence = document_states.index_select(0, chosen)
                state = self.read_evidence(evidence, state)
        return selections, traces


def model_fingerprint(model: JointCorpusModel) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(_tensor_sha256(tensor).encode("ascii"))
    return digest.hexdigest()


@dataclass
class CorpusWorld:
    """A loaded immutable corpus generation with task-local query reads."""

    root: Path
    generation_id: str
    model: JointCorpusModel
    chunks: tuple[CorpusChunk, ...]
    base_vectors: Tensor
    document_states: Tensor
    slots: Tensor
    metadata: dict

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @torch.inference_mode()
    def query(
        self,
        query_vector: Tensor,
        *,
        hops: int = 2,
        include_text: bool = True,
    ) -> list[dict]:
        self.model.eval()
        query_vector = torch.as_tensor(
            query_vector, dtype=torch.float32, device=self.device
        )
        if query_vector.ndim == 1:
            query_vector = query_vector.unsqueeze(0)
        if query_vector.shape != (1, self.model.architecture["input_width"]):
            raise ValueError("one query embedding matching the model width is required")
        states = self.document_states.to(self.device)
        slots = self.slots.to(self.device)
        selected, traces = self.model.read(
            query_vector, states, slots, hops=hops
        )
        results = []
        for step, (indices, scores) in enumerate(zip(selected, traces)):
            index = int(indices[0].item())
            chunk = self.chunks[index]
            results.append(
                {
                    "rank": step + 1,
                    "score": float(scores[0, index].item()),
                    "chunk_id": chunk.chunk_id,
                    "source_id": chunk.source_id,
                    "source_uri": chunk.source_uri,
                    "revision": chunk.revision,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                    "text": chunk.text if include_text else None,
                    "world_generation": self.generation_id,
                }
            )
        return results

    @torch.inference_mode()
    def rank_once(self, query_vectors: Tensor, *, top_k: int = 10) -> tuple[Tensor, Tensor]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        query_vectors = torch.as_tensor(
            query_vectors, dtype=torch.float32, device=self.device
        )
        scores = self.model.first_step_scores(
            query_vectors,
            self.document_states.to(self.device),
            self.slots.to(self.device),
        )
        return torch.topk(scores, k=min(top_k, scores.shape[1]), dim=-1)


def publish_world(
    root: str | Path,
    model: JointCorpusModel,
    chunks: list[CorpusChunk | dict],
    base_vectors: Tensor,
    *,
    embedder_id: str,
    embedder_revision: str,
    source_manifest: dict | None = None,
) -> str:
    """Build and atomically publish a new immutable corpus generation."""
    from safetensors.torch import save_file

    root = Path(root)
    items = normalize_chunks(chunks)
    base_vectors = torch.as_tensor(base_vectors, dtype=torch.float32)
    if base_vectors.shape != (
        len(items),
        model.architecture["input_width"],
    ):
        raise ValueError("one correctly sized base embedding is required per chunk")
    if not torch.isfinite(base_vectors).all():
        raise ValueError("corpus embeddings must be finite")

    model_device = next(model.parameters()).device
    model.eval()
    with torch.inference_mode():
        document_states, slots = model.encoder(base_vectors.to(model_device))
    document_states = document_states.detach().to("cpu", dtype=torch.float32).contiguous()
    slots = slots.detach().to("cpu", dtype=torch.float32).contiguous()
    base_vectors = base_vectors.cpu().contiguous()

    source_sha = corpus_digest(items)
    fingerprint = model_fingerprint(model)
    generation_id = f"{time.time_ns()}-{source_sha[:12]}"
    generations = root / "generations"
    generations.mkdir(parents=True, exist_ok=True)
    pending = generations / f".pending-{uuid.uuid4().hex}"
    pending.mkdir()
    try:
        model_path = pending / "model.safetensors"
        state_path = pending / "world.safetensors"
        source_path = pending / "sources.jsonl"
        save_file(
            {
                name: value.detach().to("cpu").contiguous()
                for name, value in model.state_dict().items()
            },
            str(model_path),
        )
        save_file(
            {
                "base_document_vectors": base_vectors,
                "joint_document_states": document_states,
                "persistent_slots": slots,
            },
            str(state_path),
        )
        with source_path.open("wb") as stream:
            for chunk in items:
                stream.write(_canonical_json(asdict(chunk)))
                stream.write(b"\n")

        checksums = {
            "model.safetensors": _sha256_bytes(model_path.read_bytes()),
            "world.safetensors": _sha256_bytes(state_path.read_bytes()),
            "sources.jsonl": _sha256_bytes(source_path.read_bytes()),
        }
        manifest = {
            "schema": SCHEMA,
            "generation_id": generation_id,
            "created_unix_ns": time.time_ns(),
            "source_sha256": source_sha,
            "model_fingerprint": fingerprint,
            "embedder_id": embedder_id,
            "embedder_revision": embedder_revision,
            "architecture": model.architecture,
            "chunk_count": len(items),
            "base_vector_bytes": base_vectors.numel() * base_vectors.element_size(),
            "joint_state_bytes": (
                document_states.numel() * document_states.element_size()
                + slots.numel() * slots.element_size()
            ),
            "checksums": checksums,
            "source_manifest": source_manifest or {},
        }
        manifest_path = pending / "manifest.json"
        manifest_path.write_bytes(_canonical_json(manifest) + b"\n")

        final_dir = generations / generation_id
        os.replace(pending, final_dir)
        pointer_tmp = root / f".CURRENT-{uuid.uuid4().hex}"
        pointer_tmp.write_text(generation_id + "\n", encoding="utf-8")
        os.replace(pointer_tmp, root / "CURRENT")
        return generation_id
    except Exception:
        if pending.exists():
            import shutil
            shutil.rmtree(pending)
        raise


def load_world(
    root: str | Path,
    *,
    generation_id: str | None = None,
    device: str | torch.device = "cpu",
) -> CorpusWorld:
    from safetensors.torch import load_file

    root = Path(root)
    if generation_id is None:
        pointer = root / "CURRENT"
        if not pointer.is_file():
            raise FileNotFoundError("world has no published CURRENT generation")
        generation_id = pointer.read_text(encoding="utf-8").strip()
    if not generation_id or Path(generation_id).name != generation_id:
        raise ValueError("invalid corpus generation identifier")
    generation = root / "generations" / generation_id
    manifest = json.loads((generation / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA or manifest.get("generation_id") != generation_id:
        raise ValueError("unknown or mismatched world manifest")
    for name, expected in manifest["checksums"].items():
        actual = _sha256_bytes((generation / name).read_bytes())
        if actual != expected:
            raise ValueError(f"world artifact checksum mismatch: {name}")

    model = JointCorpusModel(**manifest["architecture"])
    state = load_file(str(generation / "model.safetensors"), device="cpu")
    model.load_state_dict(state, strict=True)
    if model_fingerprint(model) != manifest["model_fingerprint"]:
        raise ValueError("loaded model weights do not match the published fingerprint")
    model.to(device).eval()
    world_tensors = load_file(str(generation / "world.safetensors"), device="cpu")
    chunks = tuple(
        CorpusChunk(**json.loads(line))
        for line in (generation / "sources.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    )
    if len(chunks) != manifest["chunk_count"] or corpus_digest(chunks) != manifest["source_sha256"]:
        raise ValueError("source archive does not match the published corpus digest")
    if world_tensors["joint_document_states"].shape[0] != len(chunks):
        raise ValueError("joint document states and source archive differ in length")
    return CorpusWorld(
        root=root,
        generation_id=generation_id,
        model=model,
        chunks=chunks,
        base_vectors=world_tensors["base_document_vectors"],
        document_states=world_tensors["joint_document_states"],
        slots=world_tensors["persistent_slots"],
        metadata=manifest,
    )
