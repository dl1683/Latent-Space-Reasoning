"""Fixed-schema resident native GLiNER-Relex pair-head fallback.

The native entity detector admits endpoints once. Every native pair input is
retained to preserve the pretrained MLP's numerical execution shape. Warm calls
run that MLP and its native relation contraction, without text encoding.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from . import native as common

LEGACY_FORMAT = "gliner-relex-resident-relations-v0"
FORMAT = "gliner-relex-resident-relations-anchor-v1"
ENTITY_LABELS = ["person", "space mission", "spacecraft"]
ENTITY_THRESHOLD = 0.5
MAX_ENTITIES = 128
MAX_INPUT_TOKENS = 512
_BASE_ARRAYS = ("pair_inputs", "relation_states", "endpoint_vectors", "entity_spans", "entity_mask", "pair_indices", "pair_mask")
_ANCHOR_ARRAYS = ("word_states", "word_mask", "entity_prompt_states", "entity_prompt_mask")
_ARRAYS = _BASE_ARRAYS + _ANCHOR_ARRAYS


def _model_signature(model):
    from gliner.calibration import get_logit_calibration
    config = model.config
    if config.relations_layer != "none" or config.triples_layer is not None or config.span_mode != "token_level":
        raise ValueError("Only the pinned native token-level pair-MLP architecture is supported")
    if getattr(config, "use_calibrator", False):
        raise ValueError("Learned calibration is not supported by this adapter")
    return {"class": type(model.model).__name__, "hidden_size": int(config.hidden_size),
            "span_mode": config.span_mode, "max_width": int(config.max_width),
            "subtoken_pooling": config.subtoken_pooling, "entity_labels": ENTITY_LABELS,
            "entity_threshold": ENTITY_THRESHOLD,
            "entity_calibration": list(get_logit_calibration(config, "entity")),
            "relation_calibration": list(get_logit_calibration(config, "relation"))}


def _prepare(model, docs, relations):
    model.eval()
    _model_signature(model)
    text, sources = common._join(docs)
    relations = common._schema(relations)
    prepared = model.prepare_batch([text], ENTITY_LABELS, relations=relations)
    if len(prepared["input_x"]) != 1 or not prepared["tokens"][0]:
        raise ValueError("A single nonempty joined context is required")
    words = prepared["tokens"][0]
    if len(words) > int(model.config.max_len):
        raise ValueError("Corpus exceeds the native word limit")
    batch = model.collate_batch(prepared["input_x"], prepared["entity_types"], relation_types=prepared["relation_types"])
    if batch["tokens"] != prepared["tokens"] or int(batch["text_lengths"].reshape(-1)[0]) != len(words):
        raise ValueError("Incomplete native word inventory")
    full_words, prompt_lengths = model.data_processor.prepare_inputs(
        batch["tokens"], prepared["entity_types"], relations=prepared["relation_types"],
    )
    full = model.data_processor.transformer_tokenizer(
        full_words, is_split_into_words=True, truncation=False, padding=False,
    )
    ids = batch["input_ids"][0, batch["attention_mask"][0].bool()].tolist()
    if ids != full["input_ids"][0]:
        raise ValueError("Native collation truncated model input IDs")
    if len(ids) > MAX_INPUT_TOKENS:
        raise ValueError(f"Joint text plus schema exceeds the V0 {MAX_INPUT_TOKENS}-token admission limit")
    represented = {i for i in full.word_ids(0) if i is not None}
    expected = set(range(prompt_lengths[0], prompt_lengths[0] + len(words)))
    if not expected <= represented:
        raise ValueError("A corpus word has no model-token representation")
    starts, ends = prepared["start_token_map"][0], prepared["end_token_map"][0]
    if len(starts) != len(words) or len(ends) != len(words):
        raise ValueError("Incomplete source offset mapping")
    return text, sources, relations, prepared, batch, {"input_tokens": len(ids), "words": len(words),
                                                     "full_token_id_match": True, "input_token_cap": MAX_INPUT_TOKENS}


def _run(model, batch):
    captured, encoder_calls = {}, [0]
    encoder = model.model.token_rep_layer
    original_spans = model.model.represent_spans

    def bounded_spans(*args, **kwargs):
        result = original_spans(*args, **kwargs)
        if result[1].shape[1] > MAX_ENTITIES:
            raise ValueError(f"Native endpoint inventory exceeds the V0 bound of {MAX_ENTITIES}")
        captured["entity_mask"] = result[2].detach().cpu().bool().clone()
        captured["endpoint_vectors"] = result[1].detach().cpu().float().clone()
        return result

    def capture_pair(module, args):
        captured["pair_inputs"] = args[0].detach().cpu().float().clone()

    model.model.represent_spans = bounded_spans
    pair_hook = model.model.pair_rep_layer.register_forward_pre_hook(capture_pair)
    encoder_hook = encoder.register_forward_pre_hook(lambda *_: encoder_calls.__setitem__(0, encoder_calls[0] + 1))
    try:
        output = model.run_batch(batch, threshold=ENTITY_THRESHOLD, return_vectors=True)
    finally:
        model.model.represent_spans = original_spans
        pair_hook.remove()
        encoder_hook.remove()
    if encoder_calls[0] != 1 or "pair_inputs" not in captured:
        raise RuntimeError("Expected one joint encoder call and one native pair-head invocation")
    captured.update({"relation_states": output.rel_prompts_embedding.detach().cpu().float(),
                     "entity_spans": output.entity_spans.detach().cpu().long(),
                     "pair_indices": output.rel_idx.detach().cpu().long(),
                     "pair_mask": output.rel_mask.detach().cpu().bool(),
                     "word_states": output.words_embedding.detach().cpu().float(),
                     "word_mask": output.mask.detach().cpu().bool(),
                     "entity_prompt_states": output.prompts_embedding.detach().cpu().float(),
                     "entity_prompt_mask": output.prompts_embedding_mask.detach().cpu().bool()})
    return output, {k: v.numpy().copy() for k, v in captured.items()}, encoder_calls[0]


def _admit(model, sources, starts, ends, text, relations, batch, arrays):
    labels = batch["rel_id_to_classes"]
    labels = labels[0] if isinstance(labels, list) else labels
    native_relations = [labels[i + 1] for i in range(len(relations))]
    if native_relations != relations:
        raise ValueError("Native relation schema order differs from the pinned schema")
    inventory, entity_ids = {}, {}
    crossing_endpoints = 0
    for e, (a, b) in enumerate(arrays["entity_spans"][0]):
        if not arrays["entity_mask"][0, e]:
            continue
        record = common._candidate(sources, starts, ends, text, int(a), int(b) + 1)
        if record is None:
            crossing_endpoints += 1
            continue
        inventory[record["id"]] = record
        entity_ids[e] = record["id"]
    rows, cross_source_pairs, crossing_pairs = [], 0, 0
    for i, (h, t) in enumerate(arrays["pair_indices"][0]):
        if not arrays["pair_mask"][0, i]:
            continue
        h, t = int(h), int(t)
        if h not in entity_ids or t not in entity_ids:
            crossing_pairs += 1
            continue
        hi, ti = entity_ids[h], entity_ids[t]
        if inventory[hi]["source_id"] != inventory[ti]["source_id"]:
            cross_source_pairs += 1
            continue
        for r, label in enumerate(relations):
            row = {"head_id": hi, "tail_id": ti, "relation": label, "pair_index": len(rows),
                   "native_pair_index": i, "relation_index": r}
            row["id"] = common._hash(common._canonical(row))
            rows.append(row)
    stats = {"native_selected_entities": int(arrays["entity_mask"].sum()),
             "native_proposed_pairs": int(arrays["pair_mask"].sum()),
             "retained_pair_rows": len(rows), "relation_labels_per_native_pair": len(relations),
             "source_crossing_endpoint_rows_filtered": crossing_endpoints,
             "source_crossing_endpoint_pairs_filtered": crossing_pairs,
             "cross_source_pairs_filtered": cross_source_pairs,
             "entity_threshold": ENTITY_THRESHOLD, "entity_cap_refusal": MAX_ENTITIES,
             "pre_relation_threshold": True, "entity_labels": ENTITY_LABELS}
    return sorted(inventory.values(), key=lambda x: (x["word_start"], x["word_end"])), rows, stats


def _score(model, arrays, intervention="none"):
    from gliner.calibration import calibrated_sigmoid
    if intervention not in ("none", "zero_states", "swap_roles"):
        raise ValueError("Unknown diagnostic intervention")
    pair_inputs = torch.from_numpy(arrays["pair_inputs"].copy())
    prompts = torch.from_numpy(arrays["relation_states"].copy())
    if intervention == "zero_states":
        pair_inputs.zero_()
        prompts.zero_()
    elif intervention == "swap_roles":
        h = model.config.hidden_size
        pair_inputs = torch.cat((pair_inputs[..., h:], pair_inputs[..., :h]), -1)
    with torch.inference_mode():
        projected = model.model.pair_rep_layer(pair_inputs)
        logits = torch.einsum("BND,BCD->BNC", projected, prompts)
        probabilities = calibrated_sigmoid(logits, model.config, kind="relation")
    if not bool(torch.isfinite(logits).all()) or not bool(torch.isfinite(probabilities).all()):
        raise ValueError("Non-finite native relation output")
    return logits.numpy(), probabilities.numpy()


def _rows(manifest, logits, probabilities):
    return [{**row, "logit": float(logits[0, row["native_pair_index"], row["relation_index"]]),
             "score": float(probabilities[0, row["native_pair_index"], row["relation_index"]])}
            for row in manifest["pair_rows"]]


def build_world(model, docs, relations, output_dir, model_pin):
    common._model_pin(model, model_pin)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "manifest.json").exists() or (root / "state.npz").exists():
        raise FileExistsError("Refuse to overwrite an existing world")
    start = time.perf_counter()
    text, sources, relations, prepared, batch, checks = _prepare(model, docs, relations)
    _, arrays, calls = _run(model, batch)
    inventory, rows, admission = _admit(model, sources, prepared["start_token_map"][0], prepared["end_token_map"][0], text, relations, batch, arrays)
    with (root / "state.npz").open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    manifest = {"format": FORMAT, "model_pin": model_pin, "model_signature": _model_signature(model),
                "relations": relations, "entity_labels": ENTITY_LABELS, "sources": sources,
                "word_starts": prepared["start_token_map"][0], "word_ends": prepared["end_token_map"][0],
                "candidates": inventory, "pair_rows": rows, "admission": admission,
                "state_sha256": common._hash((root / "state.npz").read_bytes()),
                "identity_policy": "NFKC-casefold-whitespace-SHA256",
                "context_anchor": "all native post-RNN contextual word states plus projected entity prompts",
                "scope": "complete contextual word anchor; fixed native entity proposals; source-local assertions; fixed schema"}
    manifest["world_pin"] = common._world_pin(manifest)
    _validate(manifest, arrays)
    manifest["build_stats"] = {**checks, **admission, "joint_encoder_calls": calls,
                               "word_rows_retained": int(arrays["word_mask"].sum()),
                               "complete_context_anchor": True,
                               "seconds": time.perf_counter() - start,
                               "state_bytes": (root / "state.npz").stat().st_size}
    with (root / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    return manifest


def _validate(manifest, arrays):
    h, r, l = manifest["model_signature"]["hidden_size"], len(manifest["relations"]), len(manifest["word_starts"])
    common._schema(manifest["relations"])
    if manifest.get("format") not in (FORMAT, LEGACY_FORMAT):
        raise ValueError("Unknown retained state format")
    expected_arrays = _BASE_ARRAYS if manifest["format"] == LEGACY_FORMAT else _ARRAYS
    if set(arrays) != set(expected_arrays) or len(manifest["word_ends"]) != l or l == 0:
        raise ValueError("Invalid retained inventory")
    # The complete contextual anchor includes words that were never admitted as
    # entities. Audit every word's locator, not just selected endpoint spans.
    sources = {}
    source_end = -1
    for source in manifest["sources"]:
        sid, start, end, sha = (source["source_id"], source["char_start"],
                                source["char_end"], source["source_sha256"])
        if not isinstance(sid, str) or not sid or sid in sources:
            raise ValueError("Invalid or duplicate retained source ID")
        if type(start) is not int or type(end) is not int or not 0 <= start < end or start < source_end:
            raise ValueError("Invalid or overlapping retained source boundaries")
        if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("Invalid retained source hash")
        sources[sid] = source
        source_end = end
    if not sources:
        raise ValueError("Empty retained source inventory")
    previous_end = -1
    for start, end in zip(manifest["word_starts"], manifest["word_ends"]):
        if (type(start) is not int or type(end) is not int
                or not 0 <= start < end <= source_end or start < previous_end):
            raise ValueError("Invalid or unordered retained word offsets")
        if common._source_at(manifest["sources"], start, end) is None:
            raise ValueError("Retained word has no exact source locator")
        previous_end = end
    for name, value in arrays.items():
        dtype = np.float32 if name in ("pair_inputs", "relation_states", "endpoint_vectors", "word_states", "entity_prompt_states") else np.bool_ if name.endswith("mask") else np.int64
        if value.dtype != dtype or not np.isfinite(value).all():
            raise ValueError(f"Invalid state dtype/value: {name}")
    if arrays["entity_spans"].ndim != 3 or arrays["pair_indices"].ndim != 3:
        raise ValueError("Invalid retained entity/pair array ranks")
    e, n = arrays["entity_spans"].shape[1], arrays["pair_indices"].shape[1]
    shapes = {"pair_inputs": (1, n, 2*h), "relation_states": (1, r, h),
              "endpoint_vectors": (1, e, h),
              "entity_spans": (1, e, 2), "entity_mask": (1, e),
              "pair_indices": (1, n, 2), "pair_mask": (1, n)}
    if manifest["format"] != LEGACY_FORMAT:
        shapes.update({"word_states": (1, l, h), "word_mask": (1, l),
                       "entity_prompt_states": (1, len(ENTITY_LABELS), h),
                       "entity_prompt_mask": (1, len(ENTITY_LABELS))})
        if not arrays["word_mask"].all() or not arrays["entity_prompt_mask"].all():
            raise ValueError("Context anchor is missing corpus words or entity prompts")
    if e > MAX_ENTITIES or any(arrays[k].shape != shape for k, shape in shapes.items()):
        raise ValueError("Invalid retained state shapes")
    for index in np.flatnonzero(arrays["entity_mask"][0]):
        a, b = map(int, arrays["entity_spans"][0, index])
        if not 0 <= a <= b < l:
            raise ValueError("Invalid retained entity endpoints")
    for index in np.flatnonzero(arrays["pair_mask"][0]):
        if any(not 0 <= int(x) < e or not arrays["entity_mask"][0, int(x)] for x in arrays["pair_indices"][0, index]):
            raise ValueError("Invalid retained native pair indices")
    inventory = {c["id"]: c for c in manifest["candidates"]}
    if len(sources) != len(manifest["sources"]) or len(inventory) != len(manifest["candidates"]):
        raise ValueError("Duplicate retained source/candidate ID")
    for c in inventory.values():
        a, b, source = c["word_start"], c["word_end"], sources.get(c["source_id"])
        if source is None or not 0 <= a < b <= l:
            raise ValueError("Invalid retained candidate")
        cs, ce = manifest["word_starts"][a], manifest["word_ends"][b-1]
        if common._source_at(manifest["sources"], cs, ce) != source or c["source_sha256"] != source["source_sha256"]:
            raise ValueError("Invalid candidate source binding")
        if c["start"] != cs-source["char_start"] or c["end"] != ce-source["char_start"]:
            raise ValueError("Candidate char/word locator mismatch")
        if c["id"] != common._hash(common._canonical({k:c[k] for k in ("source_id", "start", "end", "source_sha256")})):
            raise ValueError("Candidate locator identifier mismatch")
        identity = c["identity_sha256"]
        if not isinstance(identity, str) or len(identity) != 64 or any(ch not in "0123456789abcdef" for ch in identity):
            raise ValueError("Invalid candidate identity hash")
    seen = set()
    for i, row in enumerate(manifest["pair_rows"]):
        raw, relation = row["native_pair_index"], row["relation_index"]
        if row["pair_index"] != i or not 0 <= raw < n or not arrays["pair_mask"][0, raw] or not 0 <= relation < r:
            raise ValueError("Invalid relation row index")
        if row["relation"] != manifest["relations"][relation]:
            raise ValueError("Invalid relation label binding")
        for side, entity_index in zip(("head", "tail"), arrays["pair_indices"][0, raw]):
            c = inventory.get(row[side+"_id"])
            a, b = map(int, arrays["entity_spans"][0, entity_index])
            if c is None or (c["word_start"], c["word_end"]) != (a,b+1):
                raise ValueError("Invalid relation endpoint binding")
        if inventory[row["head_id"]]["source_id"] != inventory[row["tail_id"]]["source_id"]:
            raise ValueError("Cross-source assertion in resident bank")
        expected = common._hash(common._canonical({k:v for k,v in row.items() if k!="id"}))
        if row["id"] != expected or row["id"] in seen:
            raise ValueError("Invalid relation row identifier")
        seen.add(row["id"])


def _guard(model):
    if hasattr(model, "_resident_replay_counters"):
        return model._resident_replay_counters
    counters = {"encoder_attempts": 0, "tokenizer_attempts": 0}

    def blocked(*args, **kwargs):
        counters["encoder_attempts"] += 1
        raise RuntimeError("Corpus encoding is forbidden after resident load")

    model.model.token_rep_layer.forward = blocked
    model.model.token_rep_layer.bert_layer.forward = blocked
    model.data_processor = common._ForbiddenProcessor(counters)
    model._resident_replay_counters = counters
    return counters


class ResidentRelations:
    read_exact = common.ResidentRelations.read_exact

    def __init__(self, model, manifest, arrays):
        self.model, self.manifest, self.arrays = model, manifest, arrays
        self.world_pin, self.model_pin = manifest["world_pin"], manifest["model_pin"]
        self.counters = _guard(model)
        self.last_logits = None

    @classmethod
    def load(cls, model, world_dir, expected_model_pin=None, expected_world_pin=None):
        root = Path(world_dir)
        manifest = json.loads((root/"manifest.json").read_text())
        if manifest.get("format") not in (FORMAT, LEGACY_FORMAT) or manifest.get("world_pin") != common._world_pin(manifest):
            raise ValueError("Invalid world manifest/pin")
        if expected_model_pin is not None and expected_model_pin != manifest["model_pin"]:
            raise ValueError("Unexpected model pin")
        if expected_world_pin is not None and expected_world_pin != manifest["world_pin"]:
            raise ValueError("Unexpected world pin")
        common._model_pin(model, manifest["model_pin"])
        if _model_signature(model) != manifest["model_signature"]:
            raise ValueError("Model architecture/settings differ from ingestion")
        if common._hash((root/"state.npz").read_bytes()) != manifest["state_sha256"]:
            raise ValueError("State artifact checksum mismatch")
        with np.load(root/"state.npz", allow_pickle=False) as values:
            arrays = {key: values[key].copy() for key in values.files}
        _validate(manifest, arrays)
        return cls(model.eval(), manifest, arrays)

    def infer(self, intervention="none"):
        common._model_pin(self.model, self.model_pin)
        if _model_signature(self.model) != self.manifest["model_signature"]:
            raise ValueError("Model settings changed after load")
        if any(self.counters.values()):
            raise RuntimeError("A forbidden replay attempt invalidated this resident process")
        _validate(self.manifest, self.arrays)
        started = time.perf_counter()
        logits, scores = _score(self.model, self.arrays, intervention)
        if any(self.counters.values()):
            raise RuntimeError("A forbidden replay attempt occurred during inference")
        self.last_logits = logits.copy()
        return {"world_pin": self.world_pin, "model_pin": self.model_pin,
                "schema": list(self.manifest["relations"]),
                "candidates": [{**c,"world_pin":self.world_pin} for c in self.manifest["candidates"]],
                "relations": _rows(self.manifest, logits, scores),
                "stats": {"seconds": time.perf_counter()-started, "warm_text_encoder_calls":0,
                          "source_reads":0,"fallback_calls":0,"relation_head_calls":1,
                          "boundary_head_calls":0,"intervention":intervention,**self.counters,
                          "context_anchor": "endpoint-only-legacy" if self.manifest["format"] == LEGACY_FORMAT else "complete-contextual-words",
                          "word_rows_retained": int(self.arrays["word_mask"].sum()) if "word_mask" in self.arrays else 0,
                          "retained_pair_rows":len(self.manifest["pair_rows"])}}


def cold_reference(model, docs, relations, threshold=0.5):
    started = time.perf_counter()
    text, sources, relations, prepared, batch, checks = _prepare(model, docs, relations)
    output, arrays, calls = _run(model, batch)
    inventory, rows, admission = _admit(model, sources, prepared["start_token_map"][0], prepared["end_token_map"][0], text, relations, batch, arrays)
    native_logits = output.rel_logits.detach().cpu().numpy().copy()
    warm_logits, scores = _score(model, arrays)
    difference = float(np.max(np.abs(native_logits-warm_logits))) if native_logits.size else 0.0
    diagnostic_seconds = time.perf_counter()-started
    ordinary_start = time.perf_counter()
    # Independent public full-text pipeline includes native entity/relation decoding.
    observed, ordinary_calls = [], [0]

    def capture_public(module, inputs, result):
        observed.append({"logits": result.rel_logits.detach().cpu().numpy().copy(),
                         "pairs": result.rel_idx.detach().cpu().numpy().copy(),
                         "mask": result.rel_mask.detach().cpu().bool().numpy().copy(),
                         "entities": result.entity_spans.detach().cpu().numpy().copy()})

    handle = model.model.register_forward_hook(capture_public)
    encoder_handle = model.model.token_rep_layer.register_forward_pre_hook(
        lambda *_: ordinary_calls.__setitem__(0, ordinary_calls[0]+1)
    )
    try:
        ordinary = model.inference([text], ENTITY_LABELS, relations=relations, threshold=ENTITY_THRESHOLD,
                                   relation_threshold=threshold, return_relations=True)
    finally:
        handle.remove()
        encoder_handle.remove()
    ordinary_seconds = time.perf_counter()-ordinary_start
    if len(observed) != 1 or ordinary_calls[0] != 1:
        raise RuntimeError("Ordinary full-text control must execute one joint native forward")
    public = observed[0]
    if (not np.array_equal(public["pairs"], arrays["pair_indices"])
            or not np.array_equal(public["mask"], arrays["pair_mask"])
            or not np.array_equal(public["entities"], arrays["entity_spans"])):
        raise RuntimeError("Ordinary full-text and retained native proposal inventories differ")
    public_error = float(np.max(np.abs(public["logits"]-native_logits))) if native_logits.size else 0.0
    return {"logits": native_logits, "schema":relations,"candidates":inventory,
            "relations":_rows({"pair_rows":rows}, native_logits, scores),
            "native_decoded":ordinary,
            "stats":{**checks,**admission,"joint_encoder_calls":calls+ordinary_calls[0],
                     "ordinary_fulltext_encoder_calls":ordinary_calls[0],"ordinary_fulltext_seconds":ordinary_seconds,
                     "pair_diagnostic_seconds":diagnostic_seconds,
                     "independent_native_pairs_compared":int(arrays["pair_mask"].sum()),
                     "independent_native_max_abs_error":max(difference, public_error),
                     "captured_head_replay_max_abs_error":difference,
                     "ordinary_public_forward_max_abs_error":public_error}}
