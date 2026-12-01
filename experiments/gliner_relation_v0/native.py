"""Resident fixed-schema GLiNER2.5 relation states with exact source locators.

The native sparse proposal inventory is fixed at ingestion. Warm calls rerun
the pretrained directional relation scorer on retained contextual states.
Composition and exact surface identity are explicit external scaffolding.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
import time
import unicodedata

import numpy as np
import torch

FORMAT = "gliner2-resident-relations-v0"
MAX_INPUT_TOKENS = 512  # Conservative V0 admission scope, not a model capacity claim.
_ARRAYS = ("text_states", "relation_states", "batch_index", "relation_index",
           "head_start", "head_end", "tail_start", "tail_end", "head_prob", "tail_prob")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def _hash(value):
    return hashlib.sha256(value).hexdigest()


def identity_hash(text):
    """Declared exact lexical binding; no learned identity or alias claim."""
    return _hash(" ".join(unicodedata.normalize("NFKC", text).casefold().split()).encode())


def _model_signature(model):
    settings = model.boundary_settings
    values = dataclasses.asdict(settings) if dataclasses.is_dataclass(settings) else vars(settings)
    return {"class": type(model).__name__, "hidden_size": int(model.hidden_size),
            "boundary_settings": values, "token_pooling": model.config.token_pooling,
            "architecture": model.config.architecture}


def _model_pin(model, pin):
    if not isinstance(pin, str) or not pin:
        raise ValueError("A nonempty model pin is required")
    actual = getattr(model, "_resident_model_pin", None)
    if actual != pin:
        raise ValueError("Loaded model pin does not match the world")


def _schema(relations):
    if not isinstance(relations, list) or not 1 <= len(relations) <= 16:
        raise ValueError("Provide 1 to 16 fixed relation descriptions")
    if any(not isinstance(x, str) or not x.strip() or len(x) > 200 or x != x.strip()
           or any(ord(c) < 32 for c in x) for x in relations):
        raise ValueError("Relation descriptions must be nonempty, bounded, plain strings")
    if len(set(relations)) != len(relations):
        raise ValueError("Duplicate relation descriptions")
    return list(relations)


def _join(docs):
    if not isinstance(docs, list) or not docs:
        raise ValueError("Provide a nonempty list of source documents")
    parts, sources, position = [], [], 0
    seen = set()
    for doc in docs:
        sid, text = doc.get("source_id"), doc.get("text")
        if not isinstance(sid, str) or not sid or sid in seen:
            raise ValueError("Source IDs must be unique nonempty strings")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Each source needs nonempty text")
        seen.add(sid)
        if parts:
            parts.append("\n\n")
            position += 2
        source = {"source_id": sid, "char_start": position,
                  "char_end": position + len(text), "source_sha256": _hash(text.encode())}
        for key in ("uri", "url", "version", "revision"):
            if key in doc:
                if not isinstance(doc[key], str):
                    raise ValueError(f"{key} must be a string")
                source[key] = doc[key]
        sources.append(source)
        parts.append(text)
        position += len(text)
    return "".join(parts), sources


def _source_at(sources, start, end):
    matches = [s for s in sources if s["char_start"] <= start < end <= s["char_end"]]
    return matches[0] if len(matches) == 1 else None


def _candidate(sources, starts, ends, text, start, end):
    if not (0 <= start < end <= len(starts)):
        raise ValueError("Native candidate has invalid word endpoints")
    cs, ce = starts[start], ends[end - 1]
    source = _source_at(sources, cs, ce)
    if source is None:
        return None
    local_start, local_end = cs - source["char_start"], ce - source["char_start"]
    value = {"source_id": source["source_id"], "start": local_start, "end": local_end,
             "source_sha256": source["source_sha256"],
             "identity_sha256": identity_hash(text[cs:ce]),
             "word_start": start, "word_end": end}
    value["id"] = _hash(_canonical({k: value[k] for k in ("source_id", "start", "end", "source_sha256")}))
    return value


def _prepare(model, docs, relations):
    """Untruncated single-example collation and exactly one joint encoder call."""
    model.eval()
    model.processor.change_mode(is_training=False)
    text, sources = _join(docs)
    relations = _schema(relations)
    schema = model.create_schema().relations(relations)
    schemas, metadata = model._build_schema_dicts_and_metadata([schema])
    batch = model.processor.collate_fn_inference(
        [(text, schemas[0])], max_len=None, architecture="boundary", build_targets=False,
    )
    reference = model.processor.transform_record(text, schemas[0], max_len=None, build_targets=False)
    effective_ids = batch.input_ids[0, batch.attention_mask[0].bool()].tolist()
    if effective_ids != reference.input_ids or len(batch) != 1:
        raise ValueError("Incomplete joint token-ID ingestion")
    if len(effective_ids) > MAX_INPUT_TOKENS:
        raise ValueError(f"Joint text plus schema exceeds the V0 {MAX_INPUT_TOKENS}-token admission limit")
    if batch.text_tokens[0] != reference.text_tokens:
        raise ValueError("Incomplete word inventory")
    if any(not model.processor.tokenizer.tokenize(word) for word in reference.text_tokens):
        raise ValueError("A word produced no model tokens")
    routing = batch.text_word_indices[0, batch.text_word_mask[0]].tolist()
    if (len(routing) != len(reference.text_tokens)
            or routing != reference.text_word_first_positions
            or any(not 0 <= position < len(effective_ids) for position in routing)
            or any(a >= b for a, b in zip(routing, routing[1:]))):
        raise ValueError("Incomplete or invalid word-to-model-token routing")
    starts, ends = list(batch.start_mappings[0]), list(batch.end_mappings[0])
    if len(starts) != len(reference.text_tokens) or len(ends) != len(starts):
        raise ValueError("Word offsets are not aligned with all encoded words")
    if any(not (0 <= a < b <= len(text)) for a, b in zip(starts, ends)):
        raise ValueError("Model normalization introduced a word without source support")
    calls = [0]
    handle = model.encoder.register_forward_pre_hook(lambda *_: calls.__setitem__(0, calls[0] + 1))
    try:
        with torch.inference_mode():
            core = model._encode_core(batch)
            if core["word_offsets"] != [0]:
                raise ValueError("Only source-only relation schemas are admitted")
            output = model.boundary_head(
                core["text_states"], core["text_mask"], core["query_states"], core["query_mask"],
                return_candidates=True,
            )
    finally:
        handle.remove()
    if calls[0] != 1:
        raise RuntimeError("Expected exactly one joint corpus encoder call")
    return text, sources, relations, batch, metadata, core, output.candidates, {
        "joint_encoder_calls": calls[0], "input_tokens": len(effective_ids),
        "words": len(starts), "input_token_cap": MAX_INPUT_TOKENS,
        "full_token_id_match": True, "word_offsets": len(starts),
    }


def _admit(model, sources, starts, ends, text, core, candidates):
    from gliner2.models.base import QueryLayout
    specs = core["rel_specs"][0]
    valid = candidates.valid_mask
    crossing = 0
    inventory = {}
    for q, i in valid[0].nonzero().tolist():
        a, b = map(int, candidates.indices[0, q, i])
        record = _candidate(sources, starts, ends, text, a, b)
        if record is None:
            crossing += 1
        else:
            inventory[(a, b)] = record
    with torch.inference_mode():
        pairs = model.relation_pair_generator.generate(
            candidates, [QueryLayout(queries=())], [entry["spec"] for entry in specs],
        )
    # The native scorer clamps bad indices and masks invalid logits to zero;
    # neither behavior is admissible as a retained probability-bearing edge.
    selected, cross_source, crossing_pairs = [], 0, 0
    for i in range(len(pairs)):
        if pairs.pair_mask is not None and not bool(pairs.pair_mask[i]):
            continue
        if int(pairs.batch_index[i]) != 0 or not 0 <= int(pairs.relation_index[i]) < len(specs):
            raise ValueError("Invalid native pair batch/relation index")
        h = (int(pairs.head_start[i]), int(pairs.head_end[i]))
        t = (int(pairs.tail_start[i]), int(pairs.tail_end[i]))
        if any(not 0 <= a < b <= len(starts) for a, b in (h, t)):
            raise ValueError("Native pair has invalid endpoints")
        if h not in inventory or t not in inventory:
            crossing_pairs += 1
            continue
        if inventory[h]["source_id"] != inventory[t]["source_id"]:
            cross_source += 1
            continue
        selected.append(i)
    index = torch.tensor(selected, dtype=torch.long)
    arrays = {name: getattr(pairs, name)[index].detach().cpu().numpy().copy()
              for name in _ARRAYS[2:]}
    arrays["text_states"] = core["text_states"].detach().cpu().float().numpy().copy()
    arrays["relation_states"] = torch.stack([s["query_state"] for s in specs]).unsqueeze(0).detach().cpu().float().numpy().copy()
    rows = []
    for k, i in enumerate(selected):
        h = inventory[(int(pairs.head_start[i]), int(pairs.head_end[i]))]
        t = inventory[(int(pairs.tail_start[i]), int(pairs.tail_end[i]))]
        rel = specs[int(pairs.relation_index[i])]["relation_type"]
        row = {"head_id": h["id"], "tail_id": t["id"], "relation": rel, "pair_index": k}
        row["id"] = _hash(_canonical(row))
        rows.append(row)
    stats = {"native_pool_valid_rows": int(candidates.valid_mask.sum()),
             "source_crossing_span_rows_filtered": crossing,
             "unique_source_local_candidates": len(inventory),
             "native_proposed_pairs": len(pairs), "cross_source_pairs_filtered": cross_source,
             "source_crossing_endpoint_pairs_filtered": crossing_pairs,
             "retained_pair_rows": len(rows), "pre_relation_threshold": True,
             "proposal_settings": dataclasses.asdict(model.relation_pair_generator.settings)}
    return arrays, sorted(inventory.values(), key=lambda x: (x["word_start"], x["word_end"])), rows, stats


def _score(model, arrays, intervention="none"):
    from gliner2.models.boundary.relations import RelationPairBatch
    if intervention not in ("none", "zero_states", "swap_roles"):
        raise ValueError("Unknown diagnostic intervention")
    tensors = {name: torch.from_numpy(value.copy()) for name, value in arrays.items()}
    if intervention == "zero_states":
        tensors["text_states"].zero_()
        tensors["relation_states"].zero_()
    if intervention == "swap_roles":
        for h, t in (("head_start", "tail_start"), ("head_end", "tail_end"), ("head_prob", "tail_prob")):
            tensors[h], tensors[t] = tensors[t], tensors[h]
    pairs = RelationPairBatch(**{name: tensors[name] for name in _ARRAYS[2:]})
    with torch.inference_mode():
        logits = model.relation_scorer(tensors["text_states"], tensors["relation_states"], None, pairs)
        scores = torch.sigmoid(logits / model.boundary_settings.relation_temperature)
    if not bool(torch.isfinite(logits).all()) or not bool(torch.isfinite(scores).all()):
        raise ValueError("Non-finite native relation output")
    return logits.numpy(), scores.numpy()


def _world_pin(manifest):
    return _hash(_canonical({k: v for k, v in manifest.items() if k not in ("world_pin", "build_stats")}))


def build_world(model, docs, relations, output_dir, model_pin):
    _model_pin(model, model_pin)
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    if (target / "manifest.json").exists() or (target / "state.npz").exists():
        raise FileExistsError("Refuse to overwrite an existing world")
    start = time.perf_counter()
    text, sources, relations, batch, _, core, candidates, checks = _prepare(model, docs, relations)
    arrays, inventory, rows, admission = _admit(
        model, sources, batch.start_mappings[0], batch.end_mappings[0], text, core, candidates,
    )
    with (target / "state.npz").open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    manifest = {"format": FORMAT, "model_pin": model_pin,
                "model_signature": _model_signature(model), "relations": relations,
                "sources": sources, "word_starts": batch.start_mappings[0],
                "word_ends": batch.end_mappings[0], "candidates": inventory,
                "pair_rows": rows, "admission": admission,
                "state_sha256": _hash((target / "state.npz").read_bytes()),
                "identity_policy": "NFKC-casefold-whitespace-SHA256",
                "scope": "fixed native proposals; source-local assertions; fixed schema"}
    manifest["world_pin"] = _world_pin(manifest)
    manifest["build_stats"] = {**checks, **admission, "seconds": time.perf_counter() - start,
                               "state_bytes": (target / "state.npz").stat().st_size}
    with (target / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    return manifest


class _ForbiddenProcessor:
    def __init__(self, counters):
        object.__setattr__(self, "_counters", counters)

    def __getattr__(self, name):
        self._counters["tokenizer_attempts"] += 1
        raise RuntimeError("Corpus preprocessing/tokenization is forbidden after resident load")


def _guard(model):
    if hasattr(model, "_resident_replay_counters"):
        return model._resident_replay_counters
    counters = {"encoder_attempts": 0, "tokenizer_attempts": 0}

    def forbidden(*args, **kwargs):
        counters["encoder_attempts"] += 1
        raise RuntimeError("Corpus encoding is forbidden after resident load")

    model.encoder.forward = forbidden
    model.encode_tokens = forbidden
    model.processor = _ForbiddenProcessor(counters)
    model._resident_replay_counters = counters
    return counters


class ResidentRelations:
    def __init__(self, model, manifest, arrays):
        self.model, self.manifest, self.arrays = model, manifest, arrays
        self.world_pin, self.model_pin = manifest["world_pin"], manifest["model_pin"]
        self.counters = _guard(model)
        self.last_logits = None

    @classmethod
    def load(cls, model, world_dir, expected_model_pin=None, expected_world_pin=None):
        root = Path(world_dir)
        manifest = json.loads((root / "manifest.json").read_text())
        if manifest.get("format") != FORMAT or manifest.get("world_pin") != _world_pin(manifest):
            raise ValueError("Invalid world manifest/pin")
        if expected_world_pin is not None and expected_world_pin != manifest["world_pin"]:
            raise ValueError("Unexpected world pin")
        if expected_model_pin is not None and expected_model_pin != manifest["model_pin"]:
            raise ValueError("Unexpected model pin")
        _model_pin(model, manifest["model_pin"])
        if _model_signature(model) != manifest["model_signature"]:
            raise ValueError("Model architecture/settings differ from ingestion")
        path = root / "state.npz"
        if _hash(path.read_bytes()) != manifest["state_sha256"]:
            raise ValueError("State artifact checksum mismatch")
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != set(_ARRAYS):
                raise ValueError("Unexpected state array inventory")
            arrays = {name: data[name].copy() for name in _ARRAYS}
        _validate_arrays(manifest, arrays)
        return cls(model.eval(), manifest, arrays)

    def infer(self, intervention="none"):
        _model_pin(self.model, self.model_pin)
        if _model_signature(self.model) != self.manifest["model_signature"]:
            raise ValueError("Model settings changed after load")
        if any(self.counters.values()):
            raise RuntimeError("A forbidden replay attempt invalidated this resident process")
        _validate_arrays(self.manifest, self.arrays)
        start = time.perf_counter()
        logits, scores = _score(self.model, self.arrays, intervention)
        if any(self.counters.values()):
            raise RuntimeError("A forbidden replay attempt occurred during inference")
        self.last_logits = logits.copy()
        rows = [{**row, "logit": float(logits[i]), "score": float(scores[i])}
                for i, row in enumerate(self.manifest["pair_rows"])]
        candidates = [{**c, "world_pin": self.world_pin} for c in self.manifest["candidates"]]
        return {"world_pin": self.world_pin, "model_pin": self.model_pin,
                "schema": list(self.manifest["relations"]),
                "candidates": candidates, "relations": rows,
                "stats": {"seconds": time.perf_counter() - start, "warm_text_encoder_calls": 0,
                          "source_reads": 0, "fallback_calls": 0,
                          "relation_head_calls": 1, "boundary_head_calls": 0,
                          "intervention": intervention, **self.counters,
                          "retained_pair_rows": len(rows)}}

    def read_exact(self, candidate, sources):
        matches = [x for x in self.manifest["candidates"] if x["id"] == candidate.get("id")]
        if len(matches) != 1 or any(candidate.get(k) != v for k, v in matches[0].items()):
            raise ValueError("Candidate is not an exact retained locator")
        if candidate.get("world_pin") != self.world_pin:
            raise ValueError("Candidate belongs to another world")
        if isinstance(sources, list):
            source_map = {s["source_id"]: s["text"] for s in sources}
        else:
            source_map = sources
        text = source_map[candidate["source_id"]]
        if isinstance(text, dict):
            text = text["text"]
        if not isinstance(text, str) or _hash(text.encode()) != candidate["source_sha256"]:
            raise ValueError("Exact source version/hash does not match")
        return text[candidate["start"]:candidate["end"]]


def _validate_arrays(manifest, arrays):
    length, hidden, count = len(manifest["word_starts"]), manifest["model_signature"]["hidden_size"], len(manifest["pair_rows"])
    relations = len(manifest["relations"])
    _schema(manifest["relations"])
    if len(manifest["word_ends"]) != length or length == 0:
        raise ValueError("Incomplete retained word offsets")
    sources = {s["source_id"]: s for s in manifest["sources"]}
    if len(sources) != len(manifest["sources"]) or not sources:
        raise ValueError("Invalid source inventory")
    previous_end = -1
    for source in manifest["sources"]:
        a, b = source["char_start"], source["char_end"]
        if type(a) is not int or type(b) is not int or not 0 <= a < b or a <= previous_end:
            raise ValueError("Invalid source boundaries")
        previous_end = b
        if len(source["source_sha256"]) != 64 or any(c not in "0123456789abcdef" for c in source["source_sha256"]):
            raise ValueError("Invalid source hash")
    previous_end = -1
    corpus_end = max(s["char_end"] for s in sources.values())
    for a, b in zip(manifest["word_starts"], manifest["word_ends"]):
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= corpus_end:
            raise ValueError("Invalid word offsets")
        if a < previous_end or _source_at(manifest["sources"], a, b) is None:
            raise ValueError("Word has no exact source locator")
        previous_end = b
    if arrays["text_states"].shape != (1, length, hidden) or arrays["relation_states"].shape != (1, relations, hidden * 2):
        raise ValueError("Retained contextual state shape mismatch")
    for name, value in arrays.items():
        expected = np.float32 if name in ("text_states", "relation_states", "head_prob", "tail_prob") else np.int64
        if value.dtype != expected or not np.isfinite(value).all():
            raise ValueError(f"Invalid state dtype/value: {name}")
        if name in _ARRAYS[2:] and value.shape != (count,):
            raise ValueError("Pair array shape mismatch")
    if np.any(arrays["batch_index"] != 0) or np.any(arrays["relation_index"] < 0) or np.any(arrays["relation_index"] >= relations):
        raise ValueError("Invalid pair batch/relation index")
    inventory = {x["id"]: x for x in manifest["candidates"]}
    if len(inventory) != len(manifest["candidates"]):
        raise ValueError("Duplicate retained candidate ID")
    for candidate in inventory.values():
        source = sources.get(candidate["source_id"])
        a, b = candidate["word_start"], candidate["word_end"]
        if source is None or not 0 <= a < b <= length:
            raise ValueError("Candidate has invalid source/word coordinates")
        cs, ce = manifest["word_starts"][a], manifest["word_ends"][b - 1]
        if _source_at(manifest["sources"], cs, ce) != source or candidate["source_sha256"] != source["source_sha256"]:
            raise ValueError("Candidate crosses source boundaries or versions")
        if candidate["start"] != cs - source["char_start"] or candidate["end"] != ce - source["char_start"]:
            raise ValueError("Candidate char/word locator mismatch")
        expected_id = _hash(_canonical({k: candidate[k] for k in ("source_id", "start", "end", "source_sha256")}))
        if candidate["id"] != expected_id or len(candidate["identity_sha256"]) != 64:
            raise ValueError("Candidate identifier mismatch")
    if any(np.any((arrays[name] < 0) | (arrays[name] > 1)) for name in ("head_prob", "tail_prob")):
        raise ValueError("Invalid endpoint probability")
    seen_rows = set()
    for i, row in enumerate(manifest["pair_rows"]):
        if row["id"] in seen_rows or row["id"] != _hash(_canonical({k: row[k] for k in ("head_id", "tail_id", "relation", "pair_index")})):
            raise ValueError("Pair identifier mismatch")
        seen_rows.add(row["id"])
        if row["pair_index"] != i or row["relation"] != manifest["relations"][int(arrays["relation_index"][i])]:
            raise ValueError("Pair inventory/schema mismatch")
        for role in ("head", "tail"):
            a, b = int(arrays[role + "_start"][i]), int(arrays[role + "_end"][i])
            candidate = inventory.get(row[role + "_id"])
            if not 0 <= a < b <= length or candidate is None or (candidate["word_start"], candidate["word_end"]) != (a, b):
                raise ValueError("Invalid pair endpoint")
        if inventory[row["head_id"]]["source_id"] != inventory[row["tail_id"]]["source_id"]:
            raise ValueError("Cross-source assertion in resident bank")


def cold_reference(model, docs, relations, threshold=0.5):
    """Independent ordinary full-text decode plus pre-threshold native scores."""
    diagnostic_start = time.perf_counter()
    text, sources, relations, batch, _, core, candidates, checks = _prepare(model, docs, relations)
    arrays, inventory, rows, admission = _admit(model, sources, batch.start_mappings[0], batch.end_mappings[0], text, core, candidates)
    logits, scores = _score(model, arrays)
    diagnostic_seconds = time.perf_counter() - diagnostic_start
    # This calls the ordinary full text API and independent native decoder,
    # including public overlap/deduplication. It does not call resident decoding.
    observed = {}

    def capture(module, args, output):
        pairs = args[3]
        for i in range(len(pairs)):
            if pairs.pair_mask is None or bool(pairs.pair_mask[i]):
                key = tuple(int(getattr(pairs, name)[i]) for name in
                            ("relation_index", "head_start", "head_end", "tail_start", "tail_end"))
                observed[key] = float(output[i])

    handle = model.relation_scorer.register_forward_hook(capture)
    ordinary_encoder_calls = [0]
    encoder_handle = model.encoder.register_forward_pre_hook(
        lambda *_: ordinary_encoder_calls.__setitem__(0, ordinary_encoder_calls[0] + 1)
    )
    ordinary_start = time.perf_counter()
    try:
        with torch.inference_mode():
            ordinary = model.extract_relations(text, relations, threshold=threshold, include_spans=True, include_confidence=True)
    finally:
        handle.remove()
        encoder_handle.remove()
    ordinary_seconds = time.perf_counter() - ordinary_start
    if ordinary_encoder_calls[0] != 1:
        raise RuntimeError("Ordinary full-text control did not use exactly one joint encoder call")
    errors = []
    for i in range(len(rows)):
        key = tuple(int(arrays[name][i]) for name in
                    ("relation_index", "head_start", "head_end", "tail_start", "tail_end"))
        if key not in observed:
            raise RuntimeError("Resident pair was absent from ordinary full-text native inference")
        errors.append(abs(float(logits[i]) - observed[key]))
    return {"logits": logits, "candidates": inventory,
            "schema": relations,
            "relations": [{**row, "logit": float(logits[i]), "score": float(scores[i])} for i, row in enumerate(rows)],
            "native_decoded": ordinary,
            "stats": {**checks, **admission,
                      "joint_encoder_calls": checks["joint_encoder_calls"] + ordinary_encoder_calls[0],
                      "ordinary_fulltext_encoder_calls": ordinary_encoder_calls[0],
                      "ordinary_fulltext_seconds": ordinary_seconds,
                      "pair_diagnostic_seconds": diagnostic_seconds,
                      "independent_native_pairs_compared": len(errors),
                      "independent_native_max_abs_error": max(errors, default=0.0)}}
