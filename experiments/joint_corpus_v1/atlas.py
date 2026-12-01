"""Low-rank, source-linked atlas for handing a corpus to another harness.

The atlas is a lossy map of a collection, not an answer engine.  A shared PCA
map compresses independent text embeddings; corpus-wide latent slots summarize
where that collection's semantic mass sits.  Every returned slot and candidate
keeps source pointers so a downstream search or reasoning harness can fetch the
original evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import uuid

import torch
from torch import Tensor, nn
from torch.nn import functional as F


ATLAS_SCHEMA = "lsr-joint-corpus-atlas-v1"
SOURCE_LOCATOR_FIELDS = (
    "chunk_id",
    "source_id",
    "collection",
    "source_uri",
    "revision",
    "start_char",
    "end_char",
)


def _source_locator_rows(records: list[dict] | tuple[dict, ...]) -> tuple[dict, ...]:
    """Keep only exact-read locators; arbitrary metadata may contain text."""
    rows = []
    for index, source in enumerate(records):
        if not isinstance(source, dict):
            raise ValueError(f"source row {index} must be an object")
        row = {key: source[key] for key in SOURCE_LOCATOR_FIELDS if key in source}
        if not any(
            isinstance(row.get(key), str) and row[key].strip()
            for key in ("chunk_id", "source_id")
        ):
            raise ValueError(f"source row {index} needs a chunk_id or source_id")
        for key in ("chunk_id", "source_id", "collection", "source_uri", "revision"):
            if key in row and row[key] is not None and not isinstance(row[key], str):
                raise ValueError(f"source row {index} has a non-string {key}")
        start = row.get("start_char")
        end = row.get("end_char")
        if start is not None and (type(start) is not int or start < 0):
            raise ValueError(f"source row {index} has an invalid start_char")
        if end is not None and (
            type(end) is not int or end < 0 or (start is not None and end < start)
        ):
            raise ValueError(f"source row {index} has an invalid end_char")
        rows.append(row)
    return tuple(rows)


class LowRankCorpusMap(nn.Module):
    """A fitted, reusable low-rank map for dense passage/query embeddings."""

    def __init__(self, input_width: int = 1024, rank: int = 128) -> None:
        super().__init__()
        if input_width <= 0 or rank <= 0 or rank > input_width:
            raise ValueError("input width and rank must be positive, with rank <= width")
        self.input_width = int(input_width)
        self.rank = int(rank)
        self.register_buffer("mean", torch.zeros(input_width, dtype=torch.float32))
        self.register_buffer(
            "components", torch.zeros(rank, input_width, dtype=torch.float32)
        )
        self.register_buffer("explained_variance_ratio", torch.tensor(0.0))
        self.register_buffer("is_fitted", torch.tensor(False))

    @torch.no_grad()
    def fit(self, embeddings: Tensor, *, device: str | torch.device = "cpu") -> None:
        """Fit the least-squares corpus subspace on a representative corpus pool."""
        values = torch.as_tensor(embeddings, dtype=torch.float32, device=device)
        if values.ndim != 2 or values.shape[1] != self.input_width:
            raise ValueError(f"embeddings must have shape [rows, {self.input_width}]")
        if values.shape[0] <= self.rank:
            raise ValueError("more fit rows than latent dimensions are required")
        if not torch.isfinite(values).all():
            raise ValueError("fit embeddings must be finite")

        mean = values.mean(dim=0)
        centered = values - mean
        covariance = centered.T @ centered / max(values.shape[0] - 1, 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        order = torch.argsort(eigenvalues, descending=True)
        eigenvalues = eigenvalues[order]
        components = eigenvectors[:, order[: self.rank]].T.contiguous()

        # Fix each eigenvector's sign so serialized maps are reproducible.
        pivots = components.abs().argmax(dim=1)
        signs = torch.sign(components[torch.arange(self.rank, device=values.device), pivots])
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        components = components * signs.unsqueeze(1)

        total = eigenvalues.clamp_min(0).sum().clamp_min(torch.finfo(values.dtype).eps)
        ratio = eigenvalues[: self.rank].clamp_min(0).sum() / total
        self.mean.copy_(mean.to(self.mean.device))
        self.components.copy_(components.to(self.components.device))
        self.explained_variance_ratio.copy_(ratio.to(self.explained_variance_ratio.device))
        self.is_fitted.fill_(True)

    @torch.no_grad()
    def fit_random(
        self,
        embeddings: Tensor,
        *,
        seed: int = 31,
        device: str | torch.device = "cpu",
    ) -> None:
        """Fit a mean-centered random orthogonal control at the same rank."""
        values = torch.as_tensor(embeddings, dtype=torch.float32, device=device)
        if values.ndim != 2 or values.shape[1] != self.input_width:
            raise ValueError(f"embeddings must have shape [rows, {self.input_width}]")
        if values.shape[0] <= self.rank:
            raise ValueError("more fit rows than latent dimensions are required")
        mean = values.mean(dim=0)
        generator = torch.Generator(device=values.device).manual_seed(seed)
        random_matrix = torch.randn(
            self.input_width,
            self.rank,
            generator=generator,
            device=values.device,
        )
        components = torch.linalg.qr(random_matrix, mode="reduced").Q.T.contiguous()
        centered = values - mean
        total_energy = centered.square().sum().clamp_min(torch.finfo(values.dtype).eps)
        projected_energy = (centered @ components.T).square().sum()
        self.mean.copy_(mean.to(self.mean.device))
        self.components.copy_(components.to(self.components.device))
        self.explained_variance_ratio.copy_(
            (projected_energy / total_energy).to(self.explained_variance_ratio.device)
        )
        self.is_fitted.fill_(True)

    def encode(self, embeddings: Tensor) -> Tensor:
        if not bool(self.is_fitted.item()):
            raise RuntimeError("fit the low-rank corpus map before encoding")
        if embeddings.shape[-1] != self.input_width:
            raise ValueError(f"embedding width must be {self.input_width}")
        return (embeddings - self.mean.to(embeddings.device)) @ self.components.to(
            embeddings.device
        ).T

    def decode(self, codes: Tensor) -> Tensor:
        if not bool(self.is_fitted.item()):
            raise RuntimeError("fit the low-rank corpus map before decoding")
        if codes.shape[-1] != self.rank:
            raise ValueError(f"latent width must be {self.rank}")
        return codes @ self.components.to(codes.device) + self.mean.to(codes.device)

    def describe(self) -> dict:
        return {
            "input_width": self.input_width,
            "rank": self.rank,
            "explained_variance_ratio": float(self.explained_variance_ratio.item()),
            "fitted": bool(self.is_fitted.item()),
        }

    def save(self, path: str | Path, *, metadata: dict | None = None) -> None:
        """Save only the reusable latent transform, with no corpus text."""
        from safetensors.torch import save_file

        path = Path(path)
        if not bool(self.is_fitted.item()):
            raise RuntimeError("cannot save an unfitted low-rank corpus map")
        path.parent.mkdir(parents=True, exist_ok=True)
        tensors = {
            "mean": self.mean.detach().cpu().contiguous(),
            "components": self.components.detach().cpu().contiguous(),
            "explained_variance_ratio": self.explained_variance_ratio.detach().cpu().reshape(1),
        }
        save_file(tensors, str(path))
        manifest = {
            "schema": "lsr-low-rank-corpus-map-v1",
            "model": self.describe(),
            "weights_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "metadata": metadata or {},
        }
        path.with_suffix(".json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        device: str | torch.device = "cpu",
    ) -> "LowRankCorpusMap":
        from safetensors.torch import load_file

        path = Path(path)
        manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if manifest.get("schema") != "lsr-low-rank-corpus-map-v1":
            raise ValueError("unknown low-rank corpus map schema")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != manifest.get("weights_sha256"):
            raise ValueError("low-rank corpus map checksum mismatch")
        description = manifest["model"]
        model = cls(description["input_width"], description["rank"])
        tensors = load_file(str(path), device="cpu")
        model.mean.copy_(tensors["mean"])
        model.components.copy_(tensors["components"])
        model.explained_variance_ratio.copy_(
            tensors["explained_variance_ratio"].reshape(())
        )
        model.is_fitted.fill_(True)
        return model.to(device)


def _spherical_kmeans(
    vectors: Tensor,
    cluster_count: int,
    *,
    iterations: int = 24,
    seed: int = 11,
) -> tuple[Tensor, Tensor]:
    if vectors.ndim != 2 or vectors.shape[0] == 0:
        raise ValueError("slot fitting needs a nonempty matrix of latent vectors")
    if cluster_count <= 0 or cluster_count > vectors.shape[0]:
        raise ValueError("slot count must be between one and the number of rows")
    if iterations <= 0:
        raise ValueError("slot fitting iterations must be positive")

    values = F.normalize(vectors.float(), dim=-1)
    generator = torch.Generator(device=values.device).manual_seed(seed)
    chosen = torch.randperm(values.shape[0], generator=generator, device=values.device)[
        :cluster_count
    ]
    centers = values.index_select(0, chosen).clone()
    for _ in range(iterations):
        assignments = (values @ centers.T).argmax(dim=1)
        sums = torch.zeros_like(centers)
        sums.index_add_(0, assignments, values)
        counts = torch.bincount(assignments, minlength=cluster_count)
        updated = F.normalize(sums / counts.clamp_min(1).unsqueeze(1), dim=-1)
        empty = counts == 0
        if bool(empty.any()):
            updated[empty] = centers[empty]
        centers = updated
    assignments = (values @ centers.T).argmax(dim=1)
    return centers, assignments


@dataclass
class CorpusAtlas:
    """Compact corpus codes, shared latent slots, and source-backed routing."""

    model: LowRankCorpusMap
    records: tuple[dict, ...]
    codes: Tensor
    slot_centers: Tensor
    assignments: Tensor
    metadata: dict

    @classmethod
    @torch.inference_mode()
    def build(
        cls,
        model: LowRankCorpusMap,
        embeddings: Tensor,
        records: list[dict] | tuple[dict, ...],
        *,
        slot_count: int = 48,
        slot_iterations: int = 24,
        device: str | torch.device = "cpu",
        seed: int = 11,
    ) -> "CorpusAtlas":
        # Text is an external readout resource. Persist only the explicit
        # locator schema; arbitrary metadata can contain document text.
        rows = _source_locator_rows(records)
        vectors = torch.as_tensor(embeddings, dtype=torch.float32, device=device)
        if vectors.ndim != 2 or vectors.shape != (len(rows), model.input_width):
            raise ValueError("one correctly sized embedding is required for every source row")
        if not rows:
            raise ValueError("an atlas needs at least one source row")
        codes = model.encode(vectors)
        centers, assignments = _spherical_kmeans(
            codes,
            slot_count,
            iterations=slot_iterations,
            seed=seed,
        )
        collection_counts: dict[str, int] = {}
        for row in rows:
            name = str(row.get("collection", "default"))
            collection_counts[name] = collection_counts.get(name, 0) + 1

        full_bytes = len(rows) * model.input_width * 4
        code_bytes = len(rows) * model.rank * 2
        map_bytes = (
            model.mean.numel() * model.mean.element_size()
            + model.components.numel() * model.components.element_size()
        )
        slot_bytes = centers.numel() * 2 + assignments.numel() * 2
        index_bytes = code_bytes + map_bytes + slot_bytes
        locator_bytes = sum(
            len((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
            for row in rows
        )
        metadata = {
            "schema": ATLAS_SCHEMA,
            "created_unix_ns": time.time_ns(),
            "source_count": len(rows),
            "collection_counts": dict(sorted(collection_counts.items())),
            "slot_count": int(slot_count),
            "model": model.describe(),
            "storage": {
                "full_float32_embedding_bytes": full_bytes,
                "latent_state_payload_bytes_estimate": index_bytes,
                "shared_map_model_bytes": map_bytes,
                "corpus_slot_and_assignment_bytes": slot_bytes,
                "source_locator_bytes_estimate_excluded_from_latent_ratio": locator_bytes,
                "compression_ratio_vs_float32": full_bytes / max(index_bytes, 1),
                "per_source_code_bytes_float16": model.rank * 2,
                "per_source_code_compression_ratio_vs_float32": (
                    model.input_width * 4 / (model.rank * 2)
                ),
            },
        }
        return cls(
            model=model,
            records=rows,
            codes=codes.detach().to("cpu", dtype=torch.float16).contiguous(),
            slot_centers=centers.detach().to("cpu", dtype=torch.float16).contiguous(),
            assignments=assignments.detach().to("cpu", dtype=torch.int16).contiguous(),
            metadata=metadata,
        )

    def _slot_examples(self, slot_id: int, limit: int) -> list[dict]:
        members = torch.nonzero(self.assignments == slot_id, as_tuple=False).flatten()
        if members.numel() == 0:
            return []
        codes = self.codes[members].float()
        center = F.normalize(self.slot_centers[slot_id].float(), dim=-1)
        similarities = F.normalize(codes, dim=-1) @ center
        chosen_local = torch.topk(similarities, k=min(limit, len(members))).indices
        ranked = [
            (int(local), float(similarities[local].item()))
            for local in chosen_local.tolist()
        ]
        included = {local for local, _ in ranked}
        ranked.extend(
            (int(local), float(similarities[local].item()))
            for local in torch.argsort(similarities, descending=True).tolist()
            if int(local) not in included
        )
        result = []
        selected: list[tuple[int, float]] = []
        seen_sources: set[str] = set()
        seen_collections: set[str] = set()
        for prefer_new_collection in (True, False):
            for local, similarity in ranked:
                row = self.records[int(members[local].item())]
                source = str(row.get("source_id", row.get("chunk_id", local)))
                collection = str(row.get("collection", "default"))
                if source in seen_sources:
                    continue
                if prefer_new_collection and collection in seen_collections:
                    continue
                selected.append((local, similarity))
                seen_sources.add(source)
                seen_collections.add(collection)
                if len(selected) >= limit:
                    break
            if len(selected) >= limit:
                break
        for local, similarity in selected:
            row_index = int(members[local].item())
            row = self.records[row_index]
            result.append(
                {
                    "collection": row.get("collection", "default"),
                    "chunk_id": row.get("chunk_id"),
                    "source_id": row.get("source_id"),
                    "source_uri": row.get("source_uri"),
                    "revision": row.get("revision"),
                    "start_char": row.get("start_char"),
                    "end_char": row.get("end_char"),
                    "centroid_similarity": similarity,
                }
            )
        return result

    def overview(self, *, area_count: int = 12, examples_per_area: int = 2) -> dict:
        """Give a harness a compact, source-backed map before a query arrives."""
        if area_count <= 0 or examples_per_area <= 0:
            raise ValueError("area and example counts must be positive")
        counts = torch.bincount(
            self.assignments.to(torch.long), minlength=self.metadata["slot_count"]
        )
        order = torch.argsort(counts, descending=True)[: min(area_count, len(counts))]
        areas = []
        for slot_tensor in order:
            slot_id = int(slot_tensor.item())
            members = torch.nonzero(self.assignments == slot_id, as_tuple=False).flatten()
            collection_counts: dict[str, int] = {}
            source_ids: set[str] = set()
            for member in members.tolist():
                row = self.records[member]
                collection = str(row.get("collection", "default"))
                collection_counts[collection] = collection_counts.get(collection, 0) + 1
                source_ids.add(str(row.get("source_id", row.get("chunk_id", member))))
            areas.append(
                {
                    "slot_id": slot_id,
                    "source_count": len(source_ids),
                    "chunk_count": int(members.numel()),
                    "corpus_share": float(members.numel() / len(self.records)),
                    "collection_chunk_counts": dict(sorted(collection_counts.items())),
                    "representative_sources": self._slot_examples(
                        slot_id, examples_per_area
                    ),
                }
            )
        return {
            "schema": "lsr-corpus-atlas-overview-v1",
            "atlas": {
                "source_count": self.metadata["source_count"],
                "collections": self.metadata["collection_counts"],
                "latent_rank": self.metadata["model"]["rank"],
                "slot_count": self.metadata["slot_count"],
                "compression_ratio_vs_float32": self.metadata["storage"][
                    "compression_ratio_vs_float32"
                ],
                "per_source_code_compression_ratio_vs_float32": self.metadata[
                    "storage"
                ]["per_source_code_compression_ratio_vs_float32"],
                "shared_map_model_bytes": self.metadata["storage"][
                    "shared_map_model_bytes"
                ],
                "source_locator_bytes_estimate_excluded_from_latent_ratio": self.metadata[
                    "storage"
                ]["source_locator_bytes_estimate_excluded_from_latent_ratio"],
                "explained_variance_ratio": self.metadata["model"][
                    "explained_variance_ratio"
                ],
            },
            "major_latent_areas": areas,
            "interpretation": (
                "Areas are unsupervised latent neighborhoods, not human topic labels. "
                "Use their diverse source pointers to inspect representative originals "
                "and infer what is represented."
            ),
        }

    @torch.inference_mode()
    def route(
        self,
        query_embedding: Tensor,
        *,
        candidate_count: int = 24,
        slot_count: int = 4,
        examples_per_slot: int = 3,
        device: str | torch.device = "cpu",
    ) -> dict:
        """Return a coarse map for a harness to guide exact search and reading."""
        if candidate_count < 0 or slot_count <= 0 or examples_per_slot <= 0:
            raise ValueError("candidate count must be nonnegative; slot and example counts must be positive")
        query = torch.as_tensor(query_embedding, dtype=torch.float32, device=device)
        if query.ndim == 2:
            if query.shape[0] != 1:
                raise ValueError("route accepts exactly one query embedding")
            query = query[0]
        if query.shape != (self.model.input_width,):
            raise ValueError(f"query embedding must have shape [{self.model.input_width}]")

        query_code = self.model.encode(query.unsqueeze(0))[0]
        if candidate_count:
            codes = self.codes.to(device=device, dtype=torch.float32)
            raw_scores = codes @ query_code
            top_scores, top_indices = torch.topk(
                raw_scores, k=min(candidate_count, len(self.records))
            )
        else:
            top_scores = torch.empty(0, dtype=torch.float32, device=device)
            top_indices = torch.empty(0, dtype=torch.long, device=device)

        normalized_query = F.normalize(query_code, dim=0)
        centers = self.slot_centers.to(device=device, dtype=torch.float32)
        slot_scores = centers @ normalized_query
        slot_values, slot_ids = torch.topk(slot_scores, k=min(slot_count, len(centers)))
        slot_summaries = []
        for slot_score, slot_tensor in zip(slot_values, slot_ids):
            slot_id = int(slot_tensor.item())
            members = torch.nonzero(self.assignments == slot_id, as_tuple=False).flatten()
            collection_counts: dict[str, int] = {}
            for member in members.tolist():
                name = str(self.records[member].get("collection", "default"))
                collection_counts[name] = collection_counts.get(name, 0) + 1
            slot_summaries.append(
                {
                    "slot_id": slot_id,
                    "query_similarity": float(slot_score.item()),
                    "supporting_chunk_count": int(members.numel()),
                    "supporting_source_count": len(
                        {
                            str(self.records[member].get("source_id", self.records[member].get("chunk_id", member)))
                            for member in members.tolist()
                        }
                    ),
                    "collection_chunk_counts": dict(sorted(collection_counts.items())),
                    "representative_sources": self._slot_examples(
                        slot_id, examples_per_slot
                    ),
                }
            )

        area_collection_mix: dict[str, float] = {}
        if slot_values.numel():
            slot_weights = torch.softmax(slot_values, dim=0)
            for weight, area in zip(slot_weights.tolist(), slot_summaries):
                counts = area["collection_chunk_counts"]
                total = sum(counts.values())
                if total <= 0:
                    continue
                for name, count in counts.items():
                    area_collection_mix[name] = area_collection_mix.get(name, 0.0) + (
                        float(weight) * count / total
                    )

        candidates = []
        route_counts: dict[str, int] = {}
        for score, index in zip(top_scores, top_indices):
            row = self.records[int(index.item())]
            collection = str(row.get("collection", "default"))
            route_counts[collection] = route_counts.get(collection, 0) + 1
            rank = len(candidates) + 1
            candidates.append(
                {
                    "rank": rank,
                    "collection": collection,
                    "chunk_id": row.get("chunk_id"),
                    "source_id": row.get("source_id"),
                    "source_uri": row.get("source_uri"),
                    "revision": row.get("revision"),
                    "start_char": row.get("start_char"),
                    "end_char": row.get("end_char"),
                    "approximate_similarity": float(score.item()),
                }
            )

        top_slot = float(slot_values[0].item()) if len(slot_values) else 0.0
        return {
            "schema": "lsr-corpus-atlas-route-v1",
            "evidence_coverage_status": "unresolved",
            "atlas": {
                "source_count": self.metadata["source_count"],
                "collections": self.metadata["collection_counts"],
                "latent_rank": self.metadata["model"]["rank"],
                "slot_count": self.metadata["slot_count"],
            },
            "coverage_signal": {
                "top_slot_similarity": top_slot,
                "top_slot_margin": (
                    top_slot - float(slot_values[1].item())
                    if len(slot_values) > 1
                    else top_slot
                ),
                "calibrated_probability": None,
                "interpretation": (
                    "A weak match means the atlas found no strong neighboring topic; "
                    "it does not prove the corpus lacks the answer."
                ),
            },
            "likely_collections": dict(sorted(route_counts.items())),
            "area_collection_mix": dict(sorted(area_collection_mix.items())),
            "area_collection_mix_interpretation": (
                "Uncalibrated composition of the selected latent areas; not a probability of relevance."
            ),
            "matching_latent_areas": slot_summaries,
            "coarse_source_candidates": candidates,
            "handoff": (
                "Use these source references and latent areas to focus the harness's "
                "exact retrieval or document-reading step. Treat the scores as a "
                "lossy routing signal, not final evidence or an answer."
            ),
        }

    @torch.inference_mode()
    def route_needs(
        self,
        need_embeddings: Tensor,
        *,
        need_ids: list[str] | tuple[str, ...] | None = None,
        candidate_count_per_need: int = 100,
        candidate_limit: int | None = None,
        slot_count: int = 4,
        examples_per_slot: int = 3,
        device: str | torch.device = "cpu",
    ) -> dict:
        """Route distinct task needs separately and merge source pointers fairly.

        Need vectors remain separate throughout projection and scoring. The
        union is interleaved by within-need rank so incomparable query scores
        are never treated as a calibrated shared scale.
        """
        needs = torch.as_tensor(need_embeddings, dtype=torch.float32, device=device)
        if needs.ndim == 1:
            needs = needs.unsqueeze(0)
        if needs.ndim != 2 or needs.shape[1] != self.model.input_width or needs.shape[0] == 0:
            raise ValueError(
                f"need embeddings must have shape [nonempty needs, {self.model.input_width}]"
            )
        ids = tuple(str(item) for item in need_ids) if need_ids is not None else tuple(
            f"need-{index + 1}" for index in range(needs.shape[0])
        )
        if len(ids) != needs.shape[0] or any(not item for item in ids) or len(set(ids)) != len(ids):
            raise ValueError("need IDs must be nonempty, unique, and match the need batch")
        if candidate_limit is not None and candidate_limit <= 0:
            raise ValueError("candidate_limit must be positive when provided")

        routes = [
            self.route(
                need,
                candidate_count=candidate_count_per_need,
                slot_count=slot_count,
                examples_per_slot=examples_per_slot,
                device=device,
            )
            for need in needs
        ]
        unique: dict[str, dict] = {}
        ordered: list[str] = []
        max_depth = max((len(route["coarse_source_candidates"]) for route in routes), default=0)
        for depth in range(max_depth):
            for need_id, route in zip(ids, routes):
                candidates = route["coarse_source_candidates"]
                if depth >= len(candidates):
                    continue
                candidate = candidates[depth]
                key = str(candidate.get("chunk_id") or candidate.get("source_id"))
                if key not in unique:
                    unique[key] = {
                        **candidate,
                        "per_need_ranks": {},
                        "supporting_need_ids": [],
                    }
                    ordered.append(key)
                merged = unique[key]
                merged["per_need_ranks"][need_id] = depth + 1
                merged["supporting_need_ids"].append(need_id)

        if candidate_limit is not None:
            ordered = ordered[:candidate_limit]
        merged_candidates = []
        for index, key in enumerate(ordered, start=1):
            candidate = unique[key]
            candidate["rank"] = index
            merged_candidates.append(candidate)
        return {
            "schema": "lsr-corpus-atlas-need-route-v1",
            "evidence_coverage_status": "unresolved",
            "need_count": len(ids),
            "per_need_routes": [
                {"need_id": need_id, "route": route}
                for need_id, route in zip(ids, routes)
            ],
            "interleaved_source_candidates": merged_candidates,
            "handoff": (
                "Keep each need's source obligation separate. Exact-read candidate "
                "sources and track any need whose supporting evidence remains unverified. "
                "The atlas scores are not a completeness certificate."
            ),
        }

    def save(self, root: str | Path) -> str:
        """Publish a checksummed immutable atlas generation."""
        from safetensors.torch import save_file

        root = Path(root)
        generations = root / "generations"
        generations.mkdir(parents=True, exist_ok=True)
        generation_id = f"{time.time_ns()}-{uuid.uuid4().hex[:12]}"
        pending = generations / f".pending-{uuid.uuid4().hex}"
        pending.mkdir()
        try:
            tensors = {
                "mean": self.model.mean.detach().cpu().contiguous(),
                "components": self.model.components.detach().cpu().contiguous(),
                "explained_variance_ratio": self.model.explained_variance_ratio.detach().cpu().reshape(1),
                "codes": self.codes.contiguous(),
                "slot_centers": self.slot_centers.contiguous(),
                "assignments": self.assignments.to(torch.int32).contiguous(),
            }
            tensor_path = pending / "atlas.safetensors"
            save_file(tensors, str(tensor_path))
            source_path = pending / "sources.jsonl"
            with source_path.open("w", encoding="utf-8", newline="\n") as stream:
                for row in self.records:
                    stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            checksums = {
                name: hashlib.sha256((pending / name).read_bytes()).hexdigest()
                for name in ("atlas.safetensors", "sources.jsonl")
            }
            manifest = {
                **self.metadata,
                "generation_id": generation_id,
                "checksums": checksums,
            }
            (pending / "manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            final = generations / generation_id
            os.replace(pending, final)
            pointer_tmp = root / f".CURRENT-{uuid.uuid4().hex}"
            pointer_tmp.write_text(generation_id + "\n", encoding="utf-8")
            os.replace(pointer_tmp, root / "CURRENT")
            return generation_id
        except Exception:
            if pending.exists():
                shutil.rmtree(pending)
            raise

    @classmethod
    def load(
        cls,
        root: str | Path,
        *,
        generation_id: str | None = None,
        device: str | torch.device = "cpu",
    ) -> "CorpusAtlas":
        from safetensors.torch import load_file

        root = Path(root)
        if generation_id is None:
            pointer = root / "CURRENT"
            if not pointer.is_file():
                raise FileNotFoundError("atlas has no published CURRENT generation")
            generation_id = pointer.read_text(encoding="utf-8").strip()
        if not generation_id or Path(generation_id).name != generation_id:
            raise ValueError("invalid atlas generation identifier")
        generation = root / "generations" / generation_id
        manifest = json.loads((generation / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("schema") != ATLAS_SCHEMA or manifest.get("generation_id") != generation_id:
            raise ValueError("unknown or mismatched atlas manifest")
        for name, expected in manifest["checksums"].items():
            actual = hashlib.sha256((generation / name).read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"atlas checksum mismatch: {name}")
        tensors = load_file(str(generation / "atlas.safetensors"), device="cpu")
        model_desc = manifest["model"]
        model = LowRankCorpusMap(model_desc["input_width"], model_desc["rank"])
        model.mean.copy_(tensors["mean"])
        model.components.copy_(tensors["components"])
        model.explained_variance_ratio.copy_(tensors["explained_variance_ratio"].reshape(()))
        model.is_fitted.fill_(True)
        model.to(device)
        loaded_records = tuple(
            json.loads(line)
            for line in (generation / "sources.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        )
        # Historical generations may carry fields from earlier prototypes.
        # Never expose non-locator metadata through the resident route API.
        records = _source_locator_rows(loaded_records)
        if len(records) != manifest["source_count"] or len(records) != tensors["codes"].shape[0]:
            raise ValueError("atlas source table and latent codes differ in length")
        storage = dict(manifest.get("storage", {}))
        code_bytes = tensors["codes"].numel() * tensors["codes"].element_size()
        map_bytes = tensors["mean"].numel() * tensors["mean"].element_size() + (
            tensors["components"].numel() * tensors["components"].element_size()
        )
        slot_bytes = tensors["slot_centers"].numel() * tensors[
            "slot_centers"
        ].element_size() + tensors["assignments"].numel() * 2
        full_bytes = len(records) * model.input_width * 4
        payload_bytes = code_bytes + map_bytes + slot_bytes
        locator_bytes = sum(
            len((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
            for row in records
        )
        storage.setdefault("full_float32_embedding_bytes", full_bytes)
        storage.setdefault("latent_state_payload_bytes_estimate", payload_bytes)
        storage.setdefault("shared_map_model_bytes", map_bytes)
        storage.setdefault("corpus_slot_and_assignment_bytes", slot_bytes)
        storage.setdefault(
            "source_locator_bytes_estimate_excluded_from_latent_ratio", locator_bytes
        )
        storage.setdefault(
            "compression_ratio_vs_float32", full_bytes / max(payload_bytes, 1)
        )
        storage.setdefault("per_source_code_bytes_float16", model.rank * 2)
        storage.setdefault(
            "per_source_code_compression_ratio_vs_float32",
            model.input_width * 4 / (model.rank * 2),
        )
        manifest["storage"] = storage
        return cls(
            model=model,
            records=records,
            codes=tensors["codes"],
            slot_centers=tensors["slot_centers"],
            assignments=tensors["assignments"].to(torch.int16),
            metadata=manifest,
        )
