"""Bound, numerical composition of a pretrained fixed-schema relation readout.

The reader supplies relation probabilities. This module supplies an explicit
max-product program, not a learned reasoning operator. Exact normalized mention
identity is a declared binding control; co-location never establishes identity.
No source strings or model calls are required once the numerical readout exists.
"""
from __future__ import annotations

from hashlib import sha256
import math
import unicodedata

import numpy as np


def identity_hash(text: str) -> str:
    normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return sha256(normalized.encode("utf-8")).hexdigest()


def compose(readout: dict, seed: str, path: list[str], *, minimum_score: float = 0.25,
            edge_threshold: float | None = None, binary_edges: bool = False, disabled_relation_ids=(),
            max_updates: int | None = None) -> dict:
    """Execute a declared relation path while preserving every witness endpoint.

    Each update multiplies a real-valued mention-state vector by one sparse
    directed relation operator in the max-product semiring. Between updates,
    mass transfers only across identical normalized mention hashes. The winning
    path carries occurrence IDs so exact source reopening can inspect each hop.
    All answers above the frozen threshold are returned; there is no top-k gold
    selection. Thresholding edges is the same-information discrete graph control.
    """
    if not isinstance(seed, str) or not seed.strip():
        raise ValueError("seed must be a nonempty string")
    if not isinstance(path, list) or not path or any(not isinstance(x, str) or not x for x in path):
        raise ValueError("path must be a nonempty list of relation names")
    if not 0.0 < minimum_score <= 1.0:
        raise ValueError("minimum_score must be in (0, 1]")
    if edge_threshold is not None and not 0.0 <= edge_threshold <= 1.0:
        raise ValueError("edge_threshold must be in [0, 1]")
    if type(binary_edges) is not bool or (binary_edges and edge_threshold is None):
        raise ValueError("binary_edges requires an explicit edge_threshold")
    if max_updates is not None and (type(max_updates) is not int or max_updates < 0):
        raise ValueError("max_updates must be a nonnegative integer")
    candidates = readout["candidates"]
    by_id = {row["id"]: i for i, row in enumerate(candidates)}
    if len(by_id) != len(candidates):
        raise ValueError("duplicate candidate ID")
    identities = [row["identity_sha256"] for row in candidates]
    disabled = set(disabled_relation_ids)
    relation_ids = set()
    operators = {}
    for row in readout["relations"]:
        if row["id"] in relation_ids:
            raise ValueError("duplicate relation ID")
        relation_ids.add(row["id"])
        if row["head_id"] not in by_id or row["tail_id"] not in by_id:
            raise ValueError("relation endpoint missing from candidate inventory")
        score = float(row["score"])
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("relation score is not a finite probability")
        h, t = by_id[row["head_id"]], by_id[row["tail_id"]]
        if candidates[h]["source_id"] != candidates[t]["source_id"]:
            raise ValueError("direct relation must retain one source witness")
        operators.setdefault(row["relation"], []).append((h, t, score, row))
    unknown_disabled = disabled - relation_ids
    if unknown_disabled:
        raise ValueError("disabled relation ID absent from this world")
    schema = readout.get("schema", readout.get("relations_schema"))
    if schema is not None and any(name not in schema for name in path):
        raise ValueError("new relation schema requires rebuilding the joint world")
    seed_identity = identity_hash(seed)
    state = np.asarray([float(identity == seed_identity) for identity in identities], dtype=np.float64)
    witnesses = [[] if value else None for value in state]
    seed_occurrences = int(np.count_nonzero(state))
    steps = []
    limit = len(path) if max_updates is None else min(len(path), max_updates)
    for step_index, relation in enumerate(path[:limit]):
        # Exact mention transport preserves an endpoint binding. Two distinct
        # entities sharing a source do not acquire each other's incoming state.
        best_by_identity = {}
        for index, value in enumerate(state):
            if value > 0 and (identities[index] not in best_by_identity or
                              value > best_by_identity[identities[index]][0]):
                best_by_identity[identities[index]] = (float(value), witnesses[index], index)
        transported = np.zeros_like(state)
        transported_paths = [None] * len(state)
        for index, identity in enumerate(identities):
            match = best_by_identity.get(identity)
            if match:
                transported[index], transported_paths[index], _ = match
        following = np.zeros_like(state)
        following_paths = [None] * len(state)
        used, considered = 0, 0
        for h, t, score, row in operators.get(relation, []):
            considered += 1
            if row["id"] in disabled or (edge_threshold is not None and score < edge_threshold):
                continue
            value = float(transported[h] * (1.0 if binary_edges else score))
            if value > following[t]:
                following[t] = value
                following_paths[t] = list(transported_paths[h] or []) + [row["id"]]
                used += 1
        steps.append({
            "update": step_index + 1, "relation": relation,
            "input_nonzero": int(np.count_nonzero(state)),
            "transported_nonzero": int(np.count_nonzero(transported)),
            "output_nonzero": int(np.count_nonzero(following)),
            "considered_relation_rows": considered, "winning_writes": used,
            "state_l1": float(following.sum()),
            "state_sha256": sha256(following.tobytes()).hexdigest(),
        })
        state, witnesses = following, following_paths
    # Consolidate duplicate surface identities only at final readout. Preserve
    # the highest-scored occurrence and the exact winning witness chain.
    winners = {}
    if limit == len(path):
        for index, value in enumerate(state):
            if value < minimum_score:
                continue
            identity = identities[index]
            if identity not in winners or value > winners[identity]["score"]:
                winners[identity] = {
                    "candidate_id": candidates[index]["id"],
                    "identity_sha256": identity, "score": float(value),
                    "relation_ids": witnesses[index],
                }
    answers = sorted(winners.values(), key=lambda row: (-row["score"], str(row["candidate_id"])))
    return {
        "world_pin": readout["world_pin"], "model_pin": readout["model_pin"],
        "seed_identity_sha256": seed_identity, "seed_occurrences": seed_occurrences,
        "path": path, "minimum_score": minimum_score, "edge_threshold": edge_threshold,
        "binary_edges": binary_edges,
        "updates": steps, "completed": limit == len(path), "answers": answers,
        "source_reads": 0, "text_fallbacks": 0,
        "operator": "explicit_max_product_over_native_directed_relations",
        "identity_rule": "NFKC_casefold_whitespace_exact_surface_hash",
    }


def witness_candidates(readout: dict, result: dict) -> list[dict]:
    """Return the exact final and intermediate endpoints that need source audit."""
    if result["world_pin"] != readout["world_pin"] or result["model_pin"] != readout["model_pin"]:
        raise ValueError("answer and witness inventory belong to different publications")
    by_id = {row["id"]: row for row in readout["candidates"]}
    relations = {row["id"]: row for row in readout["relations"]}
    wanted = []
    for answer in result["answers"]:
        wanted.append(answer["candidate_id"])
        for relation_id in answer["relation_ids"]:
            relation = relations[relation_id]
            wanted.extend([relation["head_id"], relation["tail_id"]])
    return [by_id[key] for key in dict.fromkeys(wanted)]
