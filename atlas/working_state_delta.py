"""Versioned, assertion-free delta files (`lsr.working_state_delta.v1`) for one working-state transition.

Slot ranges are half-open `[start, end)`; array digests cover C-order `tobytes()`; the `.npz` sits beside the JSON.
Masks and `replay_boundary` are always derived from `slot_binding_refs`, never accepted as independent facts.
Publication order is npz, then JSON, then (CLI only) the working state, each fsynced before the next begins. The
default npz name carries the generation and the npz digest, so neither a new delta nor a retry of the same one with
other slots replaces an npz that a published JSON still names.
Quarantines are read from the state, which persists them; a caller can only confirm them. Their records appear here
without `quarantined_at_epoch`, which only the state keeps.
`generation_id` covers claim text a delta must not carry, so a standalone delta seals it but cannot recompute it."""

import argparse
import copy
import io
import itertools
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .extract import canonical_json
from .working_state import (_DELTA_LISTS, _HEX64, _REASON, _TOMBSTONE, _UUID4, WorkingState, WorkingStateError, _check,
                            _check_published, _check_quarantines, _Delta, _is_dict, _is_int, _is_source, _is_str,
                            _list_of, _matches, _no_duplicate_keys, _one_of, _require, _sha256, corpus_fingerprint,
                            load_working_state, maintain_working_state, quarantine_claims, save_working_state)
from .working_state import _QUARANTINE as _STATE_QUARANTINE

SCHEMA = "lsr.working_state_delta.v1"
_MASKS = ("protected_mask_bool", "tombstone_mask_bool")
_is_digest = _matches(_HEX64)


def _is_span(v: Any) -> bool:
    return isinstance(v, list) and len(v) == 2 and all(map(_is_int, v)) and v[0] < v[1]


def _or_null(check: Callable[[Any], bool]) -> Callable[[Any], bool]:
    return lambda v: v is None or check(v)


def _unique(check: Callable[[Any], bool], minimum: int = 0) -> Callable[[Any], bool]:
    return lambda v: _list_of(check, minimum)(v) and len(set(v)) == len(v)


# Exact field sets: a missing, extra or mistyped field is a rejection.
_DOC = {"schema": _one_of(SCHEMA), "state_id": _matches(_UUID4), "from_epoch": _is_int, "to_epoch": _is_int,
        "generation_id": _is_digest, "parent_generation_id": _or_null(_is_digest),
        "corpus_root_fingerprint": _is_digest, "changed_source_ids": _is_dict, "tombstones": _list_of(_is_dict),
        "invalidated_claim_ids": _unique(_is_str), "surviving_claim_ids": _unique(_is_str),
        "quarantined_claim_ids": _list_of(_is_dict), "slot_binding_refs": _list_of(_is_dict),
        "replay_boundary": _or_null(_is_dict), "tensors_npz": _or_null(_is_dict), "custody": _is_dict}
_CHANGED = dict.fromkeys(_DELTA_LISTS, _unique(_is_source))
_QUARANTINE = {k: v for k, v in _STATE_QUARANTINE.items() if k != "quarantined_at_epoch"}
_TENSORS = {"relpath": _is_str, "file_sha256": _is_digest, "arrays": _is_dict}
_BINDING = {"claim_id": _is_str, "binding_status": _one_of("TOMBSTONED"), "source_id": _is_source,
            "source_sha256": _is_digest, "model_digest": _or_null(_is_digest), "layer_indices": _unique(_is_int, 1),
            "slot_ranges": _list_of(_is_span, 1), "protected_slot_indices": _list_of(_is_int),
            "geometry_digest": _or_null(_is_digest)}


def generation_id(state: WorkingState) -> str:
    """Identity of the full state content: any claim, tombstone or quarantine change yields a new generation.

    Without quarantines the hash is the one published before they were persisted, so old lineages still link."""
    held = [state.quarantines] if state.quarantines else []
    return _sha256(canonical_json([state.state_id, state.epoch_id, state.corpus_root_fingerprint, state.claims,
                                   state.tombstones, *held]))


def _delta_quarantines(state: WorkingState) -> list[dict[str, Any]]:
    """The state's quarantine records as a delta carries them."""
    return [{k: v for k, v in q.items() if k != "quarantined_at_epoch"} for q in state.quarantines]


def _not_persisted(state: WorkingState, records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Records the state does not already hold identically; bytes are compared because `1 == 1.0 == True`."""
    held = set(map(canonical_json, _delta_quarantines(state)))
    return [r for r in records if canonical_json(r) not in held]


def _check_parent(prior: WorkingState, state: WorkingState, retired: Sequence[Mapping[str, Any]]) -> None:
    """Reject a `prior` that maintenance could not have turned into `state`, e.g. a copy taken before a commit."""
    def same(ours: Any, theirs: Any, what: str) -> None:
        _require(canonical_json(ours) == canonical_json(theirs), "parent_generation_mismatch", what)

    same([prior.state_id, prior.epoch_id, [*prior.tombstones, *retired]],
         [state.state_id, state.epoch_id - 1, state.tombstones], "not the preceding epoch of this state")
    dead = {t["claim_id"] for t in retired}
    same(sorted(c["claim_id"] for c in prior.claims), sorted([*(c["claim_id"] for c in state.claims), *dead]),
         "prior claims are not exactly the surviving and retired ones")
    for each in (prior, state):
        same(sorted(c["claim_id"] for c in each.claims if c["status"] == "QUARANTINED"),
             sorted(q["claim_id"] for q in each.quarantines), "quarantines do not match the quarantined claims")
    kept = [q for q in prior.quarantines if q["claim_id"] not in dead]
    same(kept, state.quarantines[:len(kept)], "a surviving quarantine was released or rewritten")
    fresh = {q["claim_id"]: q["quarantined_at_epoch"] for q in state.quarantines[len(kept):]}
    same([*fresh.values()], [state.epoch_id] * len(fresh), "a new quarantine is not from this epoch")
    same([{**c, "verified_epoch": state.epoch_id, **({"status": "QUARANTINED"} if c["claim_id"] in fresh else {})}
          for c in prior.claims if c["claim_id"] not in dead], state.claims,
         "a surviving claim differs from its prior record")  # nothing but `verified_epoch` and a new quarantine
    held = {c["claim_id"]: [c["topic"], sorted({d["source_id"] for d in c["evidence_deps"]})] for c in prior.claims}
    same([held[t["claim_id"]] for t in retired], [[t["topic"], t["prior_evidence_sources"]] for t in retired],
         "a tombstone differs from its prior claim")
    for each in (prior, state):  # `generation_id` covers the fingerprint, not the manifest itself
        same(each.corpus_root_fingerprint, corpus_fingerprint(each.corpus_manifest), "manifest is not the sealed one")
    moved = _Delta(Path(), prior.corpus_manifest, state.corpus_manifest)  # a pure manifest diff: no file is read
    same({name: getattr(moved, name) for name in _DELTA_LISTS}, {name: state.last_delta[name] for name in _DELTA_LISTS},
         "changed sources are not the manifest difference")


def _has_assertion(value: Any) -> bool:
    if isinstance(value, Mapping):
        return "assertion" in value or any(map(_has_assertion, value.values()))
    return isinstance(value, (list, tuple)) and any(map(_has_assertion, value))


def _check_tombstones(tombstones: Sequence[Any]) -> None:
    """No `assertion` key at any depth, and exact field sets for each tombstone and each reason."""
    _require(not _has_assertion(tombstones), "assertion_leak", "a tombstone carries an assertion")
    for tomb in tombstones:
        _check(tomb, "tombstone", _TOMBSTONE)
        for reason in tomb["invalidation_reasons"]:
            _check(reason, "reason", {k: v for k, v in _REASON.items() if k == "code" or k in reason})
            _require(("source_id" in reason) != ("affected_sources" in reason), "invalid_state", "reason sources")


def _replay_boundary(refs: Sequence[Any]) -> dict[str, Any] | None:
    """Validate every binding, then derive the only admissible replay boundary."""
    for ref in refs:
        _check(ref, "slot binding", _BINDING)
    return {"earliest_affected_slot": min(a for ref in refs for a, _ in ref["slot_ranges"]),
            "requires_whole_state_rollback": True,
            "reason": "tombstoned_prefix_slot_with_downstream_tokens"} if refs else None


def _reconstruct_masks(refs: Sequence[Mapping[str, Any]], num_slots: Any) -> dict[str, np.ndarray]:
    """Both masks from validated bindings; an index outside `num_slots` is an error, never clipped."""
    _require(_is_int(num_slots) and num_slots > 0, "invalid_num_slots")
    masks = {name: np.zeros(num_slots, bool) for name in _MASKS}
    for ref in refs:
        protected = [[s, s + 1] for s in ref["protected_slot_indices"]]
        for name, spans in zip(_MASKS, (protected, ref["slot_ranges"])):
            for a, b in spans:
                _require(b <= num_slots, "slot_out_of_range", f"{ref['claim_id']} exceeds {num_slots} slots")
                masks[name][a:b] = True
    return masks


def _custody(doc: Mapping[str, Any]) -> dict[str, Any]:
    custody = {"assertion_stripped_verified": True, "canonical_encoding": "utf-8-lf-nobom"}
    return {**custody, "payload_sha256": _sha256(canonical_json({**doc, "custody": custody}))}


def _load_masks(raw: bytes) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    masks = dict(np.load(io.BytesIO(raw), allow_pickle=False))
    _require(sorted(masks) == list(_MASKS) and all(m.dtype == bool and m.ndim == 1 for m in masks.values())
             and len({m.size for m in masks.values()}) == 1, "bad_masks", "expected two equal-length bool vectors")
    return masks, {k: {"dtype": "bool", "shape": [m.size], "sha256": _sha256(m.tobytes())} for k, m in masks.items()}


def _verify(doc: Any, base: Path, raw: bytes | None = None) -> None:
    """Fail-closed check of a whole document; `raw` stands in for an `.npz` that is not on disk yet."""
    _require(isinstance(doc, dict) and doc.keys() == _DOC.keys() and doc["schema"] == SCHEMA, "invalid_schema")
    try:
        sealed = canonical_json(doc["custody"]) == canonical_json(_custody(doc))
    except (TypeError, ValueError, RecursionError) as exc:  # NaN, infinity, or not JSON at all
        raise WorkingStateError("invalid_encoding", type(exc).__name__) from exc
    _require(sealed, "payload_sha256_mismatch")
    _check_tombstones(doc["tombstones"] if isinstance(doc["tombstones"], list) else [])
    _check(doc, "delta", _DOC)
    _check(doc["changed_source_ids"], "changed_source_ids", _CHANGED)
    for quarantine in doc["quarantined_claim_ids"]:
        _check(quarantine, "quarantine", _QUARANTINE)
    refs, replay = doc["slot_binding_refs"], _replay_boundary(doc["slot_binding_refs"])
    changed = [s for name in _DELTA_LISTS for s in doc["changed_source_ids"][name]]
    _require(len(set(changed)) == len(changed), "invalid_changed_sources", "a source changed in two ways")
    epoch, dead, live = doc["to_epoch"], doc["invalidated_claim_ids"], doc["surviving_claim_ids"]
    generation, parent = doc["generation_id"], doc["parent_generation_id"]
    _require(doc["from_epoch"] == max(epoch - 1, 0) and (parent not in (None, generation) if epoch else
                                                         parent is None and not changed and not doc["tombstones"])
             and all(t["retired_at_epoch"] == epoch for t in doc["tombstones"]), "invalid_lineage")
    held = [q["claim_id"] for q in doc["quarantined_claim_ids"]]
    cited, tensors = {t["claim_id"]: t["prior_evidence_sources"] for t in doc["tombstones"]}, doc["tensors_npz"]
    _require(dead == [t["claim_id"] for t in doc["tombstones"]] and not set(dead) & set(live)
             and len(set(held)) == len(held) and set(held) <= set(live)
             and all(r["source_id"] in cited.get(r["claim_id"], ()) for r in refs), "invalid_claim_reference")
    _require(not refs or {r["claim_id"] for r in refs} == set(dead), "unbound_or_stale_tombstone")
    _require(canonical_json(doc["replay_boundary"]) == canonical_json(replay), "invalid_replay",
             "must be derived from slot_binding_refs")
    if tensors is not None:
        _check(tensors, "tensors_npz", _TENSORS)
        _require(refs, "bad_masks", "masks need slot_binding_refs")
        name = tensors["relpath"]
        _require(name not in (".", "..") and name.isprintable() and not set(name) & set("/\\:"), "invalid_relpath",
                 "not a sibling file name")
        raw = (base / name).read_bytes() if raw is None else raw
        _require(_sha256(raw) == tensors["file_sha256"], "npz_sha256_mismatch")
        masks, meta = _load_masks(raw)
        _require(canonical_json(meta) == canonical_json(tensors["arrays"]), "bad_masks",
                 "array metadata does not match the npz")
        for mask, expected in _reconstruct_masks(refs, masks[_MASKS[0]].size).items():
            _require(np.array_equal(masks[mask], expected), "bad_masks", f"{mask} does not match slot_binding_refs")


def _canonical_path_key(path: str | Path) -> str:
    """One spelling per file, whether or not it exists yet. Win32 drops a trailing dot or space, so such names fail."""
    path = Path(path)
    if os.name != "nt":
        return os.path.normcase(os.path.normpath(path.resolve()))
    _require(not any(part.endswith((".", " ")) and part not in (".", "..") for part in path.parts[bool(path.anchor):]),
             "ambiguous_win32_path", path.name)
    key = os.path.normcase(path.resolve())  # lower case first: the prefix is case-insensitive too
    for prefix, plain in (("\\\\?\\unc\\", "\\\\"), ("\\\\?\\", "")):
        if key.startswith(prefix):
            key = plain + key[len(prefix):]
            break
    return os.path.normpath(key)


def _path_collision(paths: Sequence[str | Path]) -> bool:
    """Whether any two paths name one file, by spelling or (both existing) by identity, e.g. a hard link."""
    keyed = [(_canonical_path_key(p), p) for p in paths]  # every path is checked, even a lone one
    return any(a == b or (os.path.exists(p) and os.path.exists(q) and os.path.samefile(p, q))
               for (a, p), (b, q) in itertools.combinations(keyed, 2))


def _is_inside(path: Path, folder: Path) -> bool:
    """Whether `path` is `folder` or lies in it. Its parent counts too: a write replaces a link, never its target."""
    root = _canonical_path_key(folder)
    for key in map(_canonical_path_key, (path, path.parent)):
        try:
            if os.path.commonpath((root, key)) == root:
                return True
        except ValueError:  # different drives
            pass
    return False


def _atomic_write(path: Path, data: bytes) -> None:
    """Readers see the old file or the new one, never a partial one; the new one is durable on return."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "xb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        for attempt in range(20):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:  # transient Windows sharing violation: a concurrent reader holds `path`
                if attempt == 19:
                    raise
                time.sleep(0.02)
        if os.name != "nt":  # POSIX makes the rename itself durable only once the directory is synced
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


def build_working_state_delta(
        state: WorkingState, retired: Sequence[Mapping[str, Any]], *, prior_state: WorkingState | None = None,
        parent_generation_id: str | None = None, quarantined_claim_ids: Sequence[Mapping[str, Any]] | None = None,
        slot_binding_refs: Sequence[Mapping[str, Any]] = (), replay_boundary: int | None = None,
        num_slots: int | None = None, npz_relpath: str | None = None, npz_out_path: str | Path | None = None,
        delta_path: str | Path | None = None, reserved_paths: Sequence[str | Path] = ()) -> dict[str, Any]:
    """Payload for the transition that produced `state`; `retired` is what maintenance returned for it.

    `prior_state` is a copy taken before maintenance. With it the parent is computed, and rejected unless its claims
    and manifest lead to exactly this transition; so is a different `parent_generation_id`, or a binding whose
    `source_sha256` is not that source's hash in the prior manifest. Without it the caller's values are recorded but
    cannot be checked.
    `quarantined_claim_ids` is an optional cross-check: None takes the records from `state`, and any other value,
    `[]` included, is rejected unless it is a list of exact records that equals them in order.
    `replay_boundary` is an optional cross-check: the earliest affected slot, rejected unless it is the derived one.
    `delta_path` is where the caller will write the JSON. With bindings and no `npz_out_path`, the masks go beside it
    as `<json stem>.<generation_id[:16]>.<npz sha256[:12]>.npz`. The npz is durable on return, so the JSON always
    follows it. A given `npz_out_path` that already holds other bytes is rejected: a published JSON may name it.
    `reserved_paths` are files the npz must never replace, whether its name is given or derived."""
    _check_tombstones(retired)
    _require(list(retired) == [t for t in state.tombstones if t["retired_at_epoch"] == state.epoch_id], "bad_retired")
    _check_quarantines(state.claims, state.quarantines, state.epoch_id)
    quarantined = _delta_quarantines(state)
    if quarantined_claim_ids is not None:
        _require(isinstance(quarantined_claim_ids, (list, tuple)), "quarantine_mismatch", "expected a list of records")
        for quarantine in quarantined_claim_ids:  # before comparing: canonical JSON writes a tuple like a list
            _check(quarantine, "quarantine", _QUARANTINE)
        _require(canonical_json(quarantined_claim_ids) == canonical_json(quarantined), "quarantine_mismatch",
                 "must equal the quarantines persisted in the state")
    if prior_state is not None:
        _check_published(state.quarantines, prior_state.claims)  # a claim retired just now must not leak either
        parent = generation_id(prior_state)
        _require(parent_generation_id in (None, parent), "parent_generation_mismatch")
        _check_parent(prior_state, state, retired)
        parent_generation_id = parent
    refs, generation = json.loads(canonical_json(list(slot_binding_refs))), generation_id(state)
    raw, tensors, explicit = None, None, npz_out_path is not None
    replay = _replay_boundary(refs)  # validates each binding before any slot is read from it
    if prior_state is not None:
        known = {source_id: entry["file_sha256"] for source_id, entry in prior_state.corpus_manifest.items()}
        _require(all(r["source_sha256"] == known.get(r["source_id"]) for r in refs), "unbound_or_stale_tombstone",
                 "source_sha256 is not the prior manifest's")
    _require(replay_boundary is None or (_is_int(replay_boundary) and replay is not None
                                         and replay_boundary == replay["earliest_affected_slot"]), "invalid_replay",
             "must be derived from slot_binding_refs")
    masks = _reconstruct_masks(refs, num_slots) if refs else None
    if masks:
        np.savez(buf := io.BytesIO(), **masks)  # fixed member dates: equal masks, equal bytes
        raw = buf.getvalue()
        if npz_out_path is None and delta_path is not None:
            npz_out_path = Path(delta_path).with_name(
                f"{Path(delta_path).stem}.{generation[:16]}.{_sha256(raw)[:12]}.npz")
    out = Path(npz_out_path or ".")
    if npz_out_path is not None:
        _require(masks, "bad_masks", "masks need slot_binding_refs")
        folder = os.path.dirname(_canonical_path_key(out))
        _require(not any(_path_collision((out, p)) for p in reserved_paths), "path_collision", out.name)
        _require(npz_relpath in (None, out.name), "invalid_relpath", "must name npz_out_path")
        _require(delta_path is None or (folder == os.path.dirname(_canonical_path_key(delta_path))
                                        and not _path_collision((out, delta_path))), "invalid_relpath",
                 "the npz must sit beside the delta JSON")
        tensors = {"relpath": out.name, "file_sha256": _sha256(raw), "arrays": _load_masks(raw)[1]}
    doc = {"schema": SCHEMA, "state_id": state.state_id, "from_epoch": state.last_delta["from_epoch"],
           "to_epoch": state.epoch_id, "generation_id": generation, "tombstones": list(retired),
           "parent_generation_id": parent_generation_id, "corpus_root_fingerprint": state.corpus_root_fingerprint,
           "changed_source_ids": {name: state.last_delta[name] for name in _DELTA_LISTS},
           "invalidated_claim_ids": [t["claim_id"] for t in retired], "replay_boundary": replay,
           "surviving_claim_ids": [c["claim_id"] for c in state.claims], "tensors_npz": tensors,
           "quarantined_claim_ids": quarantined, "slot_binding_refs": refs}
    doc = json.loads(canonical_json({**doc, "custody": _custody(doc)}))
    _verify(doc, out.parent, raw)
    if tensors is not None:
        _require(not explicit or not out.exists() or out.read_bytes() == raw, "npz_exists_different_bytes", out.name)
        _atomic_write(out, raw)  # only after the whole document verified
    return doc


def write_working_state_delta(delta: Mapping[str, Any], out_path: str | Path) -> Path:
    _verify(delta, Path(out_path).parent)
    npz = [Path(out_path).with_name(delta["tensors_npz"]["relpath"])] if delta["tensors_npz"] else []
    _require(not _path_collision([out_path, *npz]), "path_collision", "JSON would replace its npz")
    _atomic_write(Path(out_path), canonical_json(delta) + b"\n")
    return Path(out_path)


def verify_working_state_delta(path: str | Path) -> dict[str, Any]:
    raw = Path(path).read_bytes()
    try:
        doc = json.loads(raw, object_pairs_hook=_no_duplicate_keys)
        canonical = canonical_json(doc) + b"\n"
    except WorkingStateError:
        raise
    except (ValueError, RecursionError) as exc:
        raise WorkingStateError("invalid_encoding", type(exc).__name__) from exc
    _require(raw == canonical, "invalid_encoding", "not canonical UTF-8 JSON (LF, no BOM)")
    _verify(doc, Path(path).parent)
    return doc


def _load_bindings(path: Path) -> dict[str, Any]:
    """`{num_slots, slot_binding_refs, quarantined_claim_ids}`; a null or mistyped value never means "no bindings"."""
    spec = json.loads(path.read_bytes(), object_pairs_hook=_no_duplicate_keys)
    _require(isinstance(spec, dict) and _is_int(spec.get("num_slots"))
             and _list_of(_is_dict)(spec.get("slot_binding_refs")), "invalid_bindings",
             "expected an object with an integer num_slots and a list of slot_binding_refs objects")
    quarantines = spec.setdefault("quarantined_claim_ids", [])
    _require(isinstance(quarantines, list), "invalid_bindings", "quarantined_claim_ids must be a list of records")
    for quarantine in quarantines:
        _check(quarantine, "quarantine", _QUARANTINE)
    return spec


def _bind(spec: Mapping[str, Any], retired: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Resolve loaded bindings against what maintenance really retired; the builder checks their source hashes."""
    dead = {t["claim_id"] for t in retired}
    refs = [{**r, "binding_status": "TOMBSTONED"} for r in spec["slot_binding_refs"] if r["claim_id"] in dead]
    _require({r["claim_id"] for r in refs} == dead, "unbound_or_stale_tombstone")
    given, kept = ({s for r in rows for s in r["protected_slot_indices"]} for rows in (spec["slot_binding_refs"], refs))
    _require(not refs or given == kept, "protected_slot_dropped", "repeat it on a retired claim's binding")
    return {"slot_binding_refs": refs, "num_slots": spec["num_slots"]}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m atlas.working_state_delta")
    commands = parser.add_subparsers(dest="command", required=True)
    for command, flags in {"maintain": "corpus state emit-delta slot-bindings emit-npz", "verify": "delta"}.items():
        sub = commands.add_parser(command)
        for flag in flags.split():
            sub.add_argument(f"--{flag}", type=Path, required=flag not in ("slot-bindings", "emit-npz"))
    args = parser.parse_args(argv)
    if args.command == "maintain":
        reserved = [p for p in (args.state, args.emit_delta, args.slot_bindings) if p]  # the npz replaces none
        _require(not _path_collision([p for p in (*reserved, args.emit_npz) if p]), "path_collision",
                 "state, delta, bindings and npz must be four files")
        outputs = [p for p in (args.state, args.emit_delta, args.emit_npz) if p]  # a derived npz sits by the delta
        _require(not any(_is_inside(p, args.corpus) for p in outputs), "output_inside_corpus",
                 "the next scan would read it as a source")
        spec = _load_bindings(args.slot_bindings) if args.slot_bindings else None
        state = load_working_state(args.state)
        _require(args.slot_bindings or not args.emit_npz, "bad_masks", "--emit-npz needs --slot-bindings")
        prior = copy.deepcopy(state)  # maintenance updates `state` in place
        retired = maintain_working_state(state, args.corpus)
        fresh = _not_persisted(state, spec["quarantined_claim_ids"]) if spec is not None else []
        if state.epoch_id == prior.epoch_id:
            _require(not fresh, "quarantine_on_unchanged_epoch", "no transition can carry a new or changed quarantine")
            return print("UNCHANGED: no delta written")
        bound = _bind(spec, retired) if spec is not None else {}
        quarantine_claims(state, fresh)  # rejects a retired or unknown claim, and other metadata for a held one
        npz = args.emit_npz if bound.get("slot_binding_refs") else None  # nothing retired: no slot to mask
        doc = build_working_state_delta(state, retired, prior_state=prior, npz_out_path=npz, delta_path=args.emit_delta,
                                        reserved_paths=reserved, **bound)
        verify_working_state_delta(write_working_state_delta(doc, args.emit_delta))
        save_working_state(state, args.state)  # last: any earlier failure leaves the transition repeatable
    else:
        doc = verify_working_state_delta(args.delta)
    print(f"OK generation_id={doc['generation_id']} payload_sha256={doc['custody']['payload_sha256']}")


if __name__ == "__main__":
    main()
