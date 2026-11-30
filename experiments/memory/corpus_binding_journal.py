"""Durable source and program publication in a trusted local SQLite file."""

from base64 import b64decode, b64encode
from contextlib import closing
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from operator import index
from pathlib import Path
import re
import sqlite3
from types import MappingProxyType
from uuid import uuid4

import numpy as np

from experiments.memory.binding_links import _CONTEXT_TRANSPORT_POLICY
from experiments.memory.binding_memory import BindingCapacityError, BindingGate, BindingProof, _exclusions, _proof_work_limit
from experiments.memory.binding_replay import (
    _receiver_digest, _within_context_norm, apply_receiver_program, archived_context_terms, check_binding_replay,
    check_context_retirement, check_coordinate_protection, check_coordinate_replay, context_archive, context_term_is_live,
    freeze_binding_replay, freeze_coordinate_program, require_replay_receiver, route_norm_cap, supported_coordinate_continuation,
    validate_route_program,
)
from experiments.memory.corpus_bindings import (
    BinaryFactorClause, CorpusBindingRead, CorpusBindingWorkspace, CorpusRevision, NamedBinaryFactorClause,
    StaleCorpusRevision, _EncodedChange, _factor_identities, _source_vector_limit,
)
from experiments.memory.latent_feedback import ConditionalTerm
from experiments.memory.role_validity import RoleSupersession
from experiments.memory.source_constraints import (
    UNIT_ACTION_GRAMMAR, UNIT_CATALOG_GRAMMAR, UNIT_SCOPE_GRAMMAR, SourceConstraintPolicy,
    bind_constraint_publication, compile_source_constraints,
    constraint_versions, unit_action_digest,
)
from experiments.memory.verified_source_tool import SourceSpan, require_digest
from experiments.memory.world_transport import (
    DiscoveredTransportPolicy, SourceTransportPolicy, TransportAlignment, bind_transport_digest,
    compile_source_transports, restore_transport_actions, transport_action_digest, transport_action_rows,
    transport_discovery_digest,
)


_SURROGATE_PAIR = re.compile(r"[\ud800-\udbff][\udc00-\udfff]")


@dataclass(frozen=True)
class CorpusProgramProbe:
    addresses: tuple[tuple[str, int], ...]
    without_sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class CorpusProgramExpectation:
    probe: CorpusProgramProbe
    expected: CorpusBindingRead


@dataclass(frozen=True)
class CorpusProgramTrialResult:
    trial_id: int
    status: str
    observed_revision: int

    @property
    def published_revision(self):
        return self.observed_revision + 1 if self.status == "published" else None


@dataclass(frozen=True)
class CorpusContextRetirement:
    status: str
    examined: int
    position: int | None = None
    trial: CorpusProgramTrialResult | None = None


@dataclass(frozen=True)
class CorpusContextRestoration:
    status: str
    examined: int
    retirement: int | None = None
    target: CorpusProgramExpectation | None = None
    trial: CorpusProgramTrialResult | None = None


@dataclass(frozen=True, slots=True)
class JournaledCorpusOpenReceipt:
    status: str
    requested_revision: int
    frame_sha256: str
    journal_sha256: str | None
    event_rows_preflighted: int
    payload_bytes_preflighted: int
    events_replayed: int
    payload_bytes_replayed: int
    event_metadata_bytes_replayed: int


@dataclass(frozen=True, slots=True)
class JournaledCorpusOpen:
    snapshot: CorpusRevision | None
    receipt: JournaledCorpusOpenReceipt


@dataclass(frozen=True)
class CorpusBridgeMaintenance:
    """Record checked entries and their matched exits, if any, on one source pin."""

    status: str
    revision: int
    source_revision: int
    checked: tuple[tuple[str, str | None], ...] = ()
    remaining: int | None = None
    publication_sha256: str | None = None
    context_unavailable: tuple[str, ...] = ()


def _check_identifiers(names):
    # ASCII JSON uses the same pair of escapes for an astral character and two surrogate code units.
    if any(_SURROGATE_PAIR.search(name) for name in names):
        raise ValueError("corpus journal identifiers must survive JSON round trip")


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _frame_digest(memory):
    anchors = np.asarray(memory._anchors, dtype="<f8", order="C")
    bank = memory._certain
    _check_identifiers((memory.encoder_version, *bank._predicates))
    _check_identifiers(name for name, _ in bank._gates)
    declaration = {
        "schema": 1,
        "encoder": memory.encoder_version,
        "anchors": [anchors.shape, sha256(anchors.tobytes()).hexdigest()],
        "predicates": sorted(bank._predicates),
        "gates": [(name, gate.operation, gate.parents) for name, gate in bank._gates],
        "routing": [memory._min_similarity, memory._gap],
        "limits": [bank.term_limit, bank.pair_limit, bank.retained_limit, memory._expanded_limit],
    }
    if memory._factor_registry_seed is not None:
        declaration["factor_identity_seed"] = _factor_identities(memory._factor_registry_seed)
    if memory._source_aware:
        declaration["source_aware"] = True
    return sha256(_json(declaration)).digest()


def _encode(staged, *, vectors=True):
    _check_identifiers(edit.source for edit in staged)
    records = []
    scoped = False
    factors = any(edit.factor_clauses is not None for edit in staged)
    if factors and not vectors:
        raise ValueError("factor clauses require their scoped source mentions")
    for edit in staged:
        row = (edit.source, edit.digest, edit.outlier, edit.certain, edit.possible)
        if vectors:
            mentions = None
            if edit.mentions is not None:
                mentions = []
                for predicate, strength, vector, count, scope in edit.mentions:
                    mention = (predicate, strength, b64encode(vector).decode("ascii"), count)
                    if scope is not None:
                        scoped = True
                        mention = (*mention, scope)
                    mentions.append(mention)
            row = (*row, mentions)
            if factors:
                encoded = None if edit.factor_clauses is None else tuple(
                    None if clause is None else (clause.axes, clause.allowed) for clause in edit.factor_clauses
                )
                row = (*row, encoded)
        records.append(row)
    tag = "factor_source_vectors" if factors else ("scoped_source_vectors" if scoped else "source_vectors")
    return _json([tag, records] if vectors else records)


def _encode_role_links(links):
    spec = None if links is None else (*links.roles, links.floor, links.uncertainty, links.compile_limit)
    if links is not None and links.bridge_key is not None:
        if links.bridge_context is not None:
            return _json(["role_links", 6, (*spec, links.transport, links.bridge_key, True,
                                           links.factored_bridges, links.bridge_context, _CONTEXT_TRANSPORT_POLICY)])
        if links.factored_bridges:
            return _json(["role_links", 5, (*spec, links.transport, links.bridge_key, True, True)])
        if links.local_bridges:
            return _json(["role_links", 4, (*spec, links.transport, links.bridge_key, True)])
        return _json(["role_links", 3, (*spec, links.transport, links.bridge_key)])
    if links is not None and links.transport != "fixed":
        return _json(["role_links", 2, (*spec, links.transport)])
    return _json(["role_links", 1, spec])


def _decode_role_links(payload, memory):
    event = json.loads(payload)
    if type(event) is not list or len(event) != 3 or event[0] != "role_links":
        raise ValueError("invalid role-link program event")
    version, spec = event[1:]
    if type(version) is not int or version not in (1, 2, 3, 4, 5, 6):
        raise ValueError("unsupported role-link program version")
    if spec is None and version == 1:
        revised = memory._reprogram_role_links(None, None, None, None)
    else:
        expected_length = 11 if version == 6 else 4 + version
        if (type(spec) is not list or len(spec) != expected_length or type(spec[2]) is not float
                or type(spec[3]) is not float or type(spec[4]) is not int
                or (version == 2 and spec[5] not in ("reflection", "rotation"))
                or (version >= 3 and (spec[5] not in ("fixed", "reflection", "rotation")
                                      or type(spec[6]) is not str))
                or (version >= 4 and spec[7] is not True)
                or (version == 5 and spec[8] is not True)
                or (version == 6 and (type(spec[8]) is not bool or type(spec[9]) is not str
                                      or spec[10] != list(_CONTEXT_TRANSPORT_POLICY)))):
            raise ValueError("invalid role-link program specification")
        revised = memory._reprogram_role_links(spec[:2], *spec[2:10])
    if revised is memory or _encode_role_links(revised._role_links) != payload:
        raise ValueError("unchanged or noncanonical role-link program event")
    return revised


def _encode_role_validity(validity):
    if validity is None:
        return _json(["role_validity", 1, None, ()])
    records = []
    for rule in validity.transitions:
        spans = (rule.previous, rule.replacement, rule.authority)
        _check_identifiers(span.source_id for span in spans)
        positions = [(span.source_id, span.version_sha256, span.start_byte, span.end_byte, span.span_sha256)
                     for span in spans]
        records.append((*positions, rule.effective_at, rule.previous_valid_from))
    return _json(["role_validity", 1, validity.as_of, records])


def _decode_role_validity(payload, memory):
    event = json.loads(payload)
    if (type(event) is not list or len(event) != 4 or event[0] != "role_validity"
            or type(event[1]) is not int or event[1] != 1):
        raise ValueError("invalid role validity event")
    as_of, records = event[2:]
    links = memory._role_links
    if (links is None or type(records) is not list or len(records) > links.compile_limit
            or (type(as_of) is not int if records else as_of is not None)):
        raise ValueError("invalid role validity specification")
    rules = []
    for record in records:
        if (type(record) is not list or len(record) != 5
                or any(type(span) is not list or len(span) != 5 for span in record[:3])):
            raise ValueError("invalid role supersession record")
        rules.append(RoleSupersession(*(SourceSpan(*span) for span in record[:3]), *record[3:]))
    revised = memory._with_role_validity(rules, 0 if as_of is None else as_of)
    if revised is memory or _encode_role_validity(revised._role_links.validity) != payload:
        raise ValueError("unchanged or noncanonical role validity event")
    return revised


def _encode_program(gates):
    _check_identifiers(name for name, _ in gates)
    return _json(["program", [(name, gate.operation, gate.parents) for name, gate in gates]])


def _decode_route_event(payload):
    event = json.loads(payload)
    if type(event) is not list or len(event) != 3 or event[0] != "route_program":
        raise ValueError("invalid route program event")
    graph, patch = event[1:]
    if type(patch) is not list or len(patch) != 4:
        raise ValueError("invalid route program patch")
    before, after, column, weights = patch
    if (any(type(digest) is not str or re.fullmatch("[0-9a-f]{64}", digest) is None for digest in (before, after))
            or before == after or type(column) is not int or column < 0 or type(weights) is not list or not weights
            or any(type(weight) is not float or not np.isfinite(weight) for weight in weights)):
        raise ValueError("invalid route program patch")
    gates = _decode_program(_json(graph))
    if _json(event) != payload:
        raise ValueError("noncanonical route program event")
    return gates, (before, after, column, tuple(weights))


def _decode_coordinate_event(payload, anchor_width):
    event = json.loads(payload)
    if (type(event) is not list or len(event) != 2
            or event[0] not in ("coordinate_program", "context_program", "context_retirement", "context_restoration")):
        raise ValueError("invalid coordinate program event")
    patch = event[1]
    if type(patch) is not list or len(patch) != 4:
        raise ValueError("invalid coordinate program patch")
    before, after, column, weights = patch
    if (any(type(digest) is not str or re.fullmatch("[0-9a-f]{64}", digest) is None for digest in (before, after))
            or before == after or _json(event) != payload):
        raise ValueError("invalid coordinate program patch")
    if event[0] == "context_retirement":
        if (column != "retire_context" or type(weights) is not list or len(weights) != 1
                or type(weights[0]) is not int or weights[0] < 0):
            raise ValueError("invalid context retirement position")
        return before, after, column, tuple(weights)
    if event[0] == "context_restoration":
        if (column != "restore_context" or type(weights) is not list or len(weights) != 2
                or any(type(value) is not int or value < 0 for value in weights)):
            raise ValueError("invalid context restoration reference")
        return before, after, column, tuple(weights)
    if event[0] == "context_program":
        if column != "context" or type(weights) is not list or len(weights) != 4:
            raise ValueError("invalid context program factors")
        state, anchor, output, threshold = weights
        if (any(type(vector) is not list or not vector
                or any(type(value) is not float or not np.isfinite(value) for value in vector)
                for vector in (state, anchor, output)) or len(anchor) != anchor_width or len(state) != len(output)
                or type(threshold) is not float or not any(output)):
            raise ValueError("invalid context program factors")
        ConditionalTerm(state, anchor, output, threshold)
        return before, after, column, (tuple(state), tuple(anchor), tuple(output), threshold)
    if (column is not None or type(weights) is not list or len(weights) != anchor_width
            or any(type(row) is not list or not row or len(row) != len(weights[0])
                   or any(type(value) is not float or not np.isfinite(value) for value in row) for row in weights)):
        raise ValueError("invalid coordinate program patch")
    return before, after, None, tuple(tuple(row) for row in weights)


def _decode_program(payload):
    event = json.loads(payload)
    if len(event) != 2 or type(event[1]) is not list:
        raise ValueError("invalid corpus program event")
    gates = {}
    for entry in event[1]:
        if type(entry) is not list or len(entry) != 3:
            raise ValueError("invalid corpus program gate")
        name, operation, parents = entry
        if (type(name) is not str or name in gates or type(operation) is not str
                or type(parents) is not list or any(type(parent) is not str for parent in parents)):
            raise ValueError("invalid corpus program gate")
        gates[name] = BindingGate(operation, tuple(parents))
    if _encode_program(gates.items()) != payload:
        raise ValueError("noncanonical corpus program payload")
    return gates


def _decode_rows(rows, width, predicates):
    if type(rows) is not list:
        raise ValueError("invalid encoded corpus rows")
    terms = []
    for row in rows:
        if type(row) is not list or len(row) != 3:
            raise ValueError("invalid encoded corpus row")
        predicate, coordinate, strength = row
        if (type(predicate) is not str or predicate not in predicates
                or type(coordinate) is not int or not 0 <= coordinate < width
                or type(strength) is not float or not 0 <= strength <= 1):
            raise ValueError("invalid encoded corpus row")
        terms.append((predicate, coordinate, strength))
    return tuple(terms)


def _decode_mentions(mentions, memory, certain, possible, outlier, remaining, *, scoped):
    if type(mentions) is not list or not len(certain) <= len(mentions) <= len(possible):
        raise ValueError("invalid encoded corpus mentions")
    if len(mentions) > remaining:
        raise ValueError("encoded source vector batch byte limit exceeded")
    byte_width = memory._anchors.shape[1] * 8
    base64_width = 4 * ((byte_width + 2) // 3)
    width = memory._certain.width
    decoded, lower = [], []
    scope_digests = {}
    offset = 0
    has_outlier = False
    for mention in mentions:
        if type(mention) is not list or not (len(mention) == 4 or (scoped and len(mention) == 5)):
            raise ValueError("invalid encoded corpus mention")
        predicate, strength, vector, count = mention[:4]
        scope = None
        if len(mention) == 5:
            value = mention[4]
            if (type(value) is not list or len(value) != 3 or type(value[0]) is not int
                    or type(value[1]) is not int or not 0 <= value[0] < value[1]
                    or type(value[2]) is not str or re.fullmatch("[0-9a-f]{64}", value[2]) is None):
                raise ValueError("invalid encoded corpus mention scope")
            scope = tuple(value)
            if scope_digests.setdefault(scope[:2], scope[2]) != scope[2]:
                raise ValueError("one source span has inconsistent digests")
        if (type(predicate) is not str or predicate not in memory._certain._predicates
                or type(strength) is not float or not 0 <= strength <= 1
                or type(vector) is not str or len(vector) != base64_width
                or type(count) is not int or not 0 <= count <= width):
            raise ValueError("invalid encoded corpus mention")
        size = count or width
        routes = possible[offset:offset + size]
        offset += size
        if (len(routes) != size or any(row[0] != predicate or row[2] != strength for row in routes)
                or any(left[1] >= right[1] for left, right in zip(routes, routes[1:]))):
            raise ValueError("encoded corpus mention does not match its possible rows")
        if count == 1:
            lower.append(routes[0])
        has_outlier |= count == 0

        raw = b64decode(vector, validate=True)
        if len(raw) != byte_width:
            raise ValueError("invalid encoded corpus vector width")
        row = np.frombuffer(raw, dtype="<f8")
        if (not np.isfinite(row).all() or np.max(np.abs(row)) > 1. + 1e-12
                or abs(np.linalg.norm(row) - 1.) > 1e-12):
            raise ValueError("invalid encoded corpus unit vector")
        decoded.append((predicate, strength, raw, count, scope))
    if offset != len(possible) or tuple(lower) != certain or has_outlier != outlier:
        raise ValueError("encoded corpus mentions do not match their envelope")
    return tuple(decoded)


def _decode_factor_clauses(encoded, mentions, *, named):
    if encoded is None:
        return None
    if type(encoded) is not list or len(encoded) != len(mentions):
        raise ValueError("factor clauses must correspond to source mentions")
    compiled = []
    clause_type = NamedBinaryFactorClause if named else BinaryFactorClause
    for data, mention in zip(encoded, mentions, strict=True):
        if data is None:
            compiled.append(None)
        else:
            if type(data) is not list or len(data) != 2 or type(data[0]) is not list or mention[4] is None:
                raise ValueError("invalid scoped factor clause")
            compiled.append(clause_type(tuple(data[0]), data[1]))
    if not any(clause is not None for clause in compiled):
        raise ValueError("a retained factor batch must contain a clause")
    return tuple(compiled)


def _decode(payload, memory):
    records = json.loads(payload)
    vectors = (type(records) is list and len(records) == 2
               and records[0] in ("source_vectors", "scoped_source_vectors", "factor_source_vectors"))
    factors = vectors and records[0] == "factor_source_vectors"
    scoped = vectors and records[0] != "source_vectors"
    if vectors:
        records = records[1]
    if type(records) is not list or not records:
        raise ValueError("empty encoded corpus event")
    staged = []
    previous = ""
    remaining = memory._expanded_limit
    vector_limit = _source_vector_limit(memory._anchors.shape[1])
    bank = memory._certain
    for record in records:
        if type(record) is not list or len(record) != 5 + int(vectors) + int(factors):
            raise ValueError("invalid encoded corpus change")
        source, digest, outlier, certain, possible = record[:5]
        mentions = record[5] if vectors else None
        encoded = record[6] if factors else None
        clauses = None
        if type(source) is not str or source <= previous or type(outlier) is not bool:
            raise ValueError("noncanonical encoded corpus change")
        if digest == memory.source_digests.get(source):
            raise ValueError("unchanged source in encoded corpus event")
        if digest is None:
            if any(value is not None for value in (certain, possible, mentions, encoded)) or outlier:
                raise ValueError("invalid encoded corpus deletion")
        else:
            if type(digest) is not str or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("invalid encoded source digest")
            certain = _decode_rows(certain, bank.width, bank._predicates)
            possible = _decode_rows(possible, bank.width, bank._predicates)
            remaining -= len(possible)
            if remaining < 0 or not set(certain).issubset(possible) or (outlier and not possible):
                raise ValueError("invalid encoded corpus envelope")
            if vectors:
                mentions = _decode_mentions(mentions, memory, certain, possible, outlier, vector_limit, scoped=scoped)
                vector_limit -= len(mentions)
                clauses = _decode_factor_clauses(encoded, mentions, named=memory._factor_registry_seed is not None)
        staged.append(_EncodedChange(source, digest, certain, possible, outlier, mentions, clauses))
        previous = source
    if _encode(staged, vectors=vectors) != payload:
        raise ValueError("noncanonical encoded corpus payload")
    return tuple(staged)


def _append_factor_identities(pin, additions):
    current = pin.factor_identities
    if current is None:
        raise ValueError("this journal does not register growing factor identities")
    names = _factor_identities(additions)
    if set(current).intersection(names) or len(current) + len(names) >= 2**31:
        raise ValueError("factor identity publication must append new names")
    return replace(pin, revision=pin.revision + 1, factor_identities=(*current, *names), changed_sources=())


def _replay_factor_identities(payload, pin):
    value = json.loads(payload)
    if (type(value) is not list or len(value) != 2 or value[0] != "factor_identities"
            or type(value[1]) is not list or _json(value) != payload):
        raise ValueError("invalid factor identity event")
    return _append_factor_identities(pin, value[1])


def _check_transport_spec(policy, kernel_sha256):
    if (type(policy) not in (SourceTransportPolicy, DiscoveredTransportPolicy) or type(kernel_sha256) is not str
            or re.fullmatch(r"[0-9a-f]{64}", kernel_sha256) is None):
        raise ValueError("transport publication requires a policy and kernel fingerprint")
    if type(policy) is DiscoveredTransportPolicy:
        _check_identifiers((policy.context_predicate, policy.relay_predicate))
    else:
        _check_identifiers((*policy.authorities, *policy.contexts, *policy.relays))


def _transport_event(policy, kernel_sha256, actions=(), *, discovery_sha256=None):
    _check_transport_spec(policy, kernel_sha256)
    if type(policy) is DiscoveredTransportPolicy:
        if actions:
            raise ValueError("discovered exact events do not declare action vectors")
        require_digest(discovery_sha256)
        version = 4 if policy.scoped_clauses else 3
        return _json(["source_transport", version, kernel_sha256, policy.wire(), discovery_sha256])
    if policy.alignment is None:
        if actions:
            raise ValueError("exact transport events do not declare action vectors")
        return _json(["source_transport", 1, kernel_sha256, policy.wire()])
    if not actions or len(actions) > policy.max_terms:
        raise ValueError("aligned transport events require bounded numerical actions")
    return _json(["source_transport", 2, kernel_sha256, policy.wire(),
                  (transport_action_digest(actions), actions)])


def _with_source_transport(pin, publication):
    return replace(pin, revision=pin.revision + 1, changed_sources=(), _source_transports=publication)


def _replay_source_transport(payload, pin, publication_sha256):
    record = json.loads(payload)
    if (type(record) is not list or len(record) not in (4, 5) or record[0] != "source_transport"
            or type(record[1]) is not int or type(record[3]) is not list):
        raise ValueError("invalid source transport event")
    if record[1] in (3, 4):
        if len(record) != 5 or len(record[3]) != 6:
            raise ValueError("invalid source transport discovery event")
        policy = DiscoveredTransportPolicy(*record[3], scoped_clauses=record[1] == 4)
        return _replay_transport_policy(payload, pin, publication_sha256, policy, record[2],
                                        discovery_sha256=record[4])
    if (record[1] != len(record) - 3 or len(record[3]) != len(record) + 2
            or any(type(group) is not list for group in record[3][:4])):
        raise ValueError("invalid legacy source transport event")
    first, second, contexts, relays, gain, capacity = record[3][:6]
    alignment = None
    actions = ()
    if record[1] == 2:
        spec = record[3][6]
        if type(spec) is not list or len(spec) != 7 or any(type(group) is not list for group in spec[:3]):
            raise ValueError("invalid alignment policy in transport event")
        alignment = TransportAlignment(*(tuple(group) for group in spec[:3]), *spec[3:])
        manifest = record[4]
        if (type(manifest) is not list or len(manifest) != 2 or type(manifest[1]) is not list
                or any(type(row) is not list or len(row) != 3 or any(type(value) is not str for value in row)
                       for row in manifest[1])):
            raise ValueError("invalid aligned transport action manifest")
        actions = tuple(tuple(row) for row in manifest[1])
        if transport_action_digest(actions) != manifest[0]:
            raise ValueError("source transport action fingerprint does not match stored bytes")
    policy = SourceTransportPolicy(tuple(first), tuple(second), tuple(contexts), tuple(relays), gain, capacity,
                                   alignment=alignment)
    return _replay_transport_policy(payload, pin, publication_sha256, policy, record[2], actions)


def _replay_transport_policy(payload, pin, publication_sha256, policy, kernel_sha256, actions=(),
                             *, discovery_sha256=None):
    if _transport_event(policy, kernel_sha256, actions, discovery_sha256=discovery_sha256) != payload:
        raise ValueError("noncanonical source transport event")
    publication = compile_source_transports(pin, policy, kernel_sha256, publication_sha256)
    if publication is None:
        raise ValueError("source transport event does not compile from its source pin")
    if policy.alignment is not None:
        publication = restore_transport_actions(publication, actions)
    if discovery_sha256 is not None and transport_discovery_digest(publication) != discovery_sha256:
        raise ValueError("source transport discovery fingerprint does not match replay")
    return _with_source_transport(pin, publication)


def _event_digest(parent, revision, payload):
    return sha256(parent + str(revision).encode("ascii") + b"\x00" + payload).digest()


def _constraint_event(policy, kernel_sha256, records, publication):
    require_digest(kernel_sha256)
    _check_identifiers((*policy.authorities, *policy.contexts))
    if any(type(raw) is not bytes or not 0 < len(raw) <= policy.byte_limit(source) for source, raw in records):
        raise ValueError("numeric declaration exceeds its byte allowance")
    encoded = [(source, raw.hex()) for source, raw in records]
    if policy.unit_registry is None:
        return _json(["source_constraint", 1, kernel_sha256, policy.wire(), encoded])
    version = 4 if policy.scoped_units else 3 if policy.unit_catalog else 2
    return _json(["source_constraint", version, kernel_sha256, policy.wire(), encoded, unit_action_digest(publication)])


def _with_source_constraints(pin, publication):
    publications = dict(pin._source_constraints)
    publications[publication.policy, publication.kernel_sha256] = publication
    return replace(pin, revision=pin.revision + 1, changed_sources=(),
                   _source_constraints=MappingProxyType(publications))


def _replay_source_constraints(payload, pin, publication_sha256):
    event = json.loads(payload)
    if (type(event) is not list or len(event) not in (5, 6) or event[0] != "source_constraint"
            or type(event[1]) is not int or event[1] not in (1, 2, 3, 4)
            or len(event) != (5 if event[1] == 1 else 6)
            or type(event[3]) is not list or len(event[3]) != (6 if event[1] == 1 else 8)
            or any(type(group) is not list for group in (*event[3][:3], *event[3][4:6]))
            or type(event[4]) is not list):
        raise ValueError("invalid source constraint event")
    _, version, kernel_sha256, spec, encoded = event[:5]
    require_digest(kernel_sha256)
    if version > 1:
        grammar = {2: UNIT_ACTION_GRAMMAR, 3: UNIT_CATALOG_GRAMMAR, 4: UNIT_SCOPE_GRAMMAR}[version]
        if type(spec[6]) is not str or spec[7] != grammar:
            raise ValueError("unknown unit action grammar")
        require_digest(event[5])
    policy = SourceConstraintPolicy(*(tuple(group) for group in spec[:3]), spec[3], tuple(spec[4]), tuple(spec[5]),
                                    *spec[6:7], unit_catalog=version >= 3, scoped_units=version == 4)
    if len(encoded) > len(policy.authorities) + len(policy.contexts) or any(
        type(row) is not list or len(row) != 2 or type(row[0]) is not str or type(row[1]) is not str
        or len(row[1]) > 2 * policy.byte_limit(row[0]) for row in encoded
    ):
        raise ValueError("invalid constraint source records")
    records = tuple((source, bytes.fromhex(raw)) for source, raw in encoded)
    publication = compile_source_constraints(pin, policy, kernel_sha256, records, publication_sha256)
    if version > 1 and unit_action_digest(publication) != event[5]:
        raise ValueError("unit actions disagree with their retained digest")
    if _constraint_event(policy, kernel_sha256, records, publication) != payload:
        raise ValueError("noncanonical source constraint event")
    return _with_source_constraints(pin, publication)


def _apply_bridge_repairs(memory, plan, publication):
    links = memory._role_links
    return replace(memory, _role_links=links.bridge_index.matches(
        links, plan, publication_sha256=publication,
    ))


def _bridge_repair_payload(limit, plan, context_unavailable=None, fitted_frames=None):
    if context_unavailable is None:
        return _json(["bridge_repair", 1, limit, plan])
    return _json(["bridge_repair", 2, limit, plan, context_unavailable, fitted_frames])


def _bridge_repair_outcome(plan, links):
    checked = tuple((source, None if link is None else target) for source, target, link in plan)
    if links.bridge_context is None:
        return checked, None, None
    unavailable = tuple(source for source, target, link in plan if target is not None and link is None)
    fitted = tuple((source, link.step.context_ordinals, sha256(b"".join(
        (link.entry, link.exit, *link.context_axes),
    )).hexdigest()) for source, _, link in plan if link is not None)
    return checked, unavailable, fitted


def _replay_bridge_repairs(payload, memory, publication):
    event = json.loads(payload)
    links = memory._role_links
    if (type(event) is not list or len(event) not in (4, 6) or event[0] != "bridge_repair"
            or type(event[1]) is not int or event[1] not in (1, 2)
            or type(event[2]) is not int or event[2] < 1
            or links is None or links.bridge_index is None):
        raise ValueError("invalid bridge repair event")
    plan = links.bridge_index.repairs(links, event[2])
    if not plan or _bridge_repair_payload(event[2], *_bridge_repair_outcome(plan, links)) != payload:
        raise ValueError("bridge repair does not match the pending plan")
    return _apply_bridge_repairs(memory, plan, publication)


def _has_program_trials(db):
    table = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='corpus_program_trials'")
    return table.fetchone() is not None


def _trial_name(name):
    if type(name) is not str or not name:
        raise ValueError("trial identifiers must be nonempty built-in strings")
    _check_identifiers((name,))
    return name


def _trial_sources(sources, *, limit=None):
    if isinstance(sources, str):
        raise ValueError("trial sources must contain source IDs")
    return tuple(sorted(_exclusions((_trial_name(source) for source in sources), limit=limit)))


def _trial_probe(memory, probe, work_limit):
    if type(probe) is not CorpusProgramProbe:
        raise ValueError("expected a corpus program probe")
    roots = ((_trial_name(node), coordinate) for node, coordinate in probe.addresses)
    addresses = memory._certain._joint_keys(roots, work_limit)
    excluded = _trial_sources(probe.without_sources, limit=work_limit)
    return addresses, excluded


def _trial_grade(value):
    grade_type = type(value)
    if (grade_type is not float and grade_type is not int) or not 0 <= value <= 1:
        raise ValueError("expected proof grades must be built-in floats or integers in [0, 1]")
    return float(value)


def _trial_expectation(memory, expectation, work_limit):
    if type(expectation) is not CorpusProgramExpectation or type(expectation.expected) is not CorpusBindingRead:
        raise ValueError("expected a corpus program expectation")
    read = expectation.expected
    upper = None if read.possible_strength is None else _trial_grade(read.possible_strength)
    lower = read.certain
    witness = None
    if lower is not None:
        if type(lower) is not BindingProof or upper is None:
            raise ValueError("invalid expected certain proof")
        grade = _trial_grade(lower.strength)
        if grade > upper:
            raise ValueError("invalid expected certain proof")
        origins = _trial_sources(lower.sources)
        if not origins:
            raise ValueError("an expected proof needs at least one origin")
        witness = grade, origins
    return _trial_probe(memory, expectation.probe, work_limit), witness, upper


def _cold_trial_memory(memory):
    if not memory._certain._retained and not memory._possible._retained:
        return memory
    empty = MappingProxyType({})
    lower = replace(memory._certain, _retained=empty)
    upper = lower if memory._certain is memory._possible else replace(memory._possible, _retained=empty)
    return replace(memory, _certain=lower, _possible=upper)


def _probe_program(memory, probe, work_limit):
    addresses, excluded = probe
    if any(node not in memory._certain._dependents for node, _ in addresses):
        return None
    return memory.resolve_disjoint(addresses, without_sources=excluded, work_limit=work_limit)


def _expected_read(witness, upper):
    certain = None if witness is None else BindingProof(witness[0], frozenset(witness[1]))
    return CorpusBindingRead(certain, upper)


def _check_program_trial(memory, preview, spec):
    prior, candidate = _cold_trial_memory(memory), _cold_trial_memory(preview)
    work_limit = spec["work_limit"]
    gained_target = False
    try:
        for probe in spec["protected"]:
            if _probe_program(candidate, probe, work_limit) != _probe_program(prior, probe, work_limit):
                return "protected_changed"
        for probe, witness, upper in spec["targets"]:
            expected = _expected_read(witness, upper)
            if _probe_program(candidate, probe, work_limit) != expected:
                return "target_mismatch"
            incumbent = _probe_program(prior, probe, work_limit)
            gained_target |= (incumbent != expected if incumbent is not None else upper is not None)
    except BindingCapacityError:
        return "capacity"
    return "published" if gained_target else "no_target_gain"


def _check_context_restoration(receiver, candidate, memory, seed, addresses, expected, minimum_gain, probes, atol):
    status = check_coordinate_replay(receiver, candidate, memory, seed, addresses, expected, minimum_gain=minimum_gain)
    if status == "published" and check_context_retirement(receiver, candidate, memory, probes, atol) != "published":
        return "restoration_protected_changed"
    return status


class JournaledCorpusWorkspace(CorpusBindingWorkspace):
    """Replay encoded source changes and wiring changes without calling the encoder."""

    def __init__(self, path, empty, *, create=False):
        super().__init__(empty)
        self._require_empty_frame(empty)
        if type(create) is not bool:
            raise ValueError("create must be a boolean")
        self._path = Path(path).resolve()
        self._frame = _frame_digest(empty)
        with closing(self._connect(create=create)) as db:
            if db.execute("PRAGMA journal_mode").fetchone() != ("delete",):
                raise RuntimeError("corpus journal requires SQLite rollback mode")
            db.execute("BEGIN IMMEDIATE" if create else "BEGIN")
            tables = {name for name, in db.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name IN ('corpus_root', 'corpus_events')",
            )}
            if create and not tables:
                db.execute("""CREATE TABLE corpus_root (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    frame BLOB NOT NULL, stream BLOB NOT NULL
                )""")
                db.execute("""CREATE TABLE corpus_events (
                    revision INTEGER PRIMARY KEY CHECK (revision > 0),
                    parent BLOB NOT NULL, digest BLOB NOT NULL, payload BLOB NOT NULL
                )""")
                db.execute("INSERT INTO corpus_root VALUES (1, ?, ?)", (self._frame, uuid4().bytes))
            elif tables != {"corpus_root", "corpus_events"}:
                raise ValueError("corpus journal schema is incomplete")
            self._stream = self._read_root(db)
            self._digest = sha256(self._frame + self._stream).digest()
            self._root_tip = self._set_tip(self._tip, self._digest)
            suffix = self._read_suffix(db)
            db.commit()
        self._set_tip(*self._replay(suffix))

    @staticmethod
    def _require_empty_frame(empty):
        if (empty.source_digests or empty.outlier_sources or empty._mentions or empty._factor_clauses
                or empty._role_links is not None
                or empty._certain._rows or empty._possible._rows
                or empty._certain._retained or empty._possible._retained):
            raise ValueError("a corpus journal requires an empty frame")

    @classmethod
    def open_snapshot_at(cls, path, empty, revision, *, max_events, max_payload_bytes, max_file_bytes=None,
                         expected_journal_sha256=None):
        """Open one bounded historical snapshot without replaying the journal head."""
        fields = (revision, max_events, max_payload_bytes)
        if any(type(value) is not int or value < 0 for value in fields):
            raise ValueError("historical open needs nonnegative revision, event and payload allowances")
        if max_file_bytes is not None and (type(max_file_bytes) is not int or max_file_bytes < 1):
            raise ValueError("historical open needs a positive database-file allowance")
        if expected_journal_sha256 is not None:
            require_digest(expected_journal_sha256)
        if revision > 2**63 - 1:
            raise ValueError("historical revision unavailable")

        workspace = cls.__new__(cls)
        CorpusBindingWorkspace.__init__(workspace, empty)
        cls._require_empty_frame(empty)
        workspace._path = Path(path).resolve()
        workspace._frame = _frame_digest(empty)
        if revision > max_events:
            receipt = JournaledCorpusOpenReceipt(
                "refused_events", revision, workspace._frame.hex(), None, 0, 0, 0, 0, 0,
            )
            return JournaledCorpusOpen(None, receipt)

        uri = f"{workspace._path.as_uri()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as db:
            db.execute("PRAGMA query_only=ON")
            if db.execute("PRAGMA journal_mode").fetchone() != ("delete",):
                raise RuntimeError("corpus journal requires SQLite rollback mode")
            db.execute("BEGIN")
            tables = {name for name, in db.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name IN ('corpus_root', 'corpus_events')",
            )}
            if tables != {"corpus_root", "corpus_events"}:
                raise ValueError("corpus journal schema is incomplete")
            if max_file_bytes is not None:
                page_count = db.execute("PRAGMA page_count").fetchone()[0]
                page_size = db.execute("PRAGMA page_size").fetchone()[0]
                if page_count * page_size > max_file_bytes:
                    db.commit()
                    receipt = JournaledCorpusOpenReceipt(
                        "refused_file_bytes", revision, workspace._frame.hex(), None, 0, 0, 0, 0, 0,
                    )
                    return JournaledCorpusOpen(None, receipt)
            workspace._stream = workspace._read_root(db)
            workspace._digest = sha256(workspace._frame + workspace._stream).digest()
            root = workspace._set_tip(workspace._tip, workspace._digest)
            workspace._root_tip = root
            count, malformed_types = db.execute(
                """SELECT COUNT(*), COALESCE(SUM(CASE
                          WHEN typeof(parent) != 'blob' OR typeof(digest) != 'blob' OR typeof(payload) != 'blob'
                          THEN 1 ELSE 0 END), 0)
                   FROM corpus_events WHERE revision <= ?""",
                (revision,),
            ).fetchone()
            if count != revision:
                raise ValueError("historical revision unavailable")
            if malformed_types:
                raise ValueError("corpus journal event values must be blobs")
            metadata_bytes, malformed_metadata = db.execute(
                """SELECT COALESCE(SUM(length(parent) + length(digest)), 0),
                          COALESCE(SUM(CASE WHEN length(parent) != 32 OR length(digest) != 32 THEN 1 ELSE 0 END), 0)
                   FROM corpus_events WHERE revision <= ?""",
                (revision,),
            ).fetchone()
            if malformed_metadata or metadata_bytes != revision * 64:
                raise ValueError("corpus journal event metadata is malformed")
            selected_digest = root.journal_sha256
            if revision:
                selected_digest = db.execute(
                    "SELECT digest FROM corpus_events WHERE revision = ?", (revision,),
                ).fetchone()[0].hex()
            if (expected_journal_sha256 is not None
                    and selected_digest != expected_journal_sha256):
                db.commit()
                receipt = JournaledCorpusOpenReceipt(
                    "refused_journal_digest", revision, workspace._frame.hex(), selected_digest,
                    count * 2, 0, 0, 0, metadata_bytes,
                )
                return JournaledCorpusOpen(None, receipt)
            payload_bytes = db.execute(
                "SELECT COALESCE(SUM(length(payload)), 0) FROM corpus_events WHERE revision <= ?",
                (revision,),
            ).fetchone()[0]
            if payload_bytes > max_payload_bytes:
                db.commit()
                receipt = JournaledCorpusOpenReceipt(
                    "refused_payload", revision, workspace._frame.hex(), None,
                    count * 2, payload_bytes, 0, 0, 0,
                )
                return JournaledCorpusOpen(None, receipt)

            rows = tuple(db.execute(
                "SELECT revision, parent, digest, payload FROM corpus_events WHERE revision <= ? ORDER BY revision",
                (revision,),
            ))
            if (len(rows) != count
                    or sum(len(row[2]) + len(row[1]) for row in rows) != metadata_bytes
                    or sum(len(row[3]) for row in rows) != payload_bytes):
                raise ValueError("corpus journal changed during bounded open")
            db.commit()

        tip = root
        for tip, _ in workspace._replay_states(rows, root, bytes.fromhex(root.journal_sha256)):
            pass
        if tip.revision != revision:
            raise ValueError("historical prefix revision differs")
        if (expected_journal_sha256 is not None
                and tip.journal_sha256 != expected_journal_sha256):
            receipt = JournaledCorpusOpenReceipt(
                "refused_journal_digest", revision, workspace._frame.hex(), tip.journal_sha256,
                count * 2, payload_bytes, count, payload_bytes, metadata_bytes,
            )
            return JournaledCorpusOpen(None, receipt)
        receipt = JournaledCorpusOpenReceipt(
            "opened", revision, workspace._frame.hex(), tip.journal_sha256,
            count * 2, payload_bytes, count, payload_bytes, metadata_bytes,
        )
        return JournaledCorpusOpen(tip, receipt)

    def _set_tip(self, tip, digest):
        identity = digest.hex()
        if tip.journal_sha256 != identity:
            tip = replace(tip, journal_sha256=identity)
        self._tip, self._digest = tip, digest
        return tip

    def _connect(self, *, create=False):
        mode = "rwc" if create else "rw"
        db = sqlite3.connect(f"{self._path.as_uri()}?mode={mode}", uri=True, isolation_level=None)
        try:
            db.execute("PRAGMA synchronous=FULL")
        except BaseException:
            db.close()
            raise
        return db

    def _read_root(self, db):
        metadata = db.execute(
            """SELECT typeof(frame), length(frame), typeof(stream), length(stream)
               FROM corpus_root WHERE singleton = 1"""
        ).fetchone()
        if metadata is None:
            raise ValueError("corpus journal root is missing")
        if metadata != ("blob", 32, "blob", 16):
            raise ValueError("corpus journal root fields have invalid type or size")
        record = db.execute("SELECT frame, stream FROM corpus_root WHERE singleton = 1").fetchone()
        if (record is None or type(record[0]) is not bytes or len(record[0]) != 32
                or record[0] != self._frame or type(record[1]) is not bytes or len(record[1]) != 16):
            raise ValueError("corpus journal frame mismatch")
        return record[1]

    def _check_stream(self, db):
        if self._read_root(db) != self._stream:
            raise ValueError("corpus journal stream changed")
        if self._tip.revision:
            pinned = db.execute(
                "SELECT digest FROM corpus_events WHERE revision = ?", (self._tip.revision,),
            ).fetchone()
            if pinned != (self._digest,):
                raise ValueError("corpus journal lost its pinned revision")

    def _read_suffix(self, db):
        self._check_stream(db)
        return tuple(db.execute(
            "SELECT revision, parent, digest, payload FROM corpus_events WHERE revision > ? ORDER BY revision",
            (self._tip.revision,),
        ))

    def _require_current_pin(self, db, base):
        if self._tip is not base:
            raise StaleCorpusRevision("corpus workspace tip changed")
        self._check_stream(db)
        if db.execute("SELECT 1 FROM corpus_events WHERE revision > ? LIMIT 1", (base.revision,)).fetchone():
            raise StaleCorpusRevision("corpus workspace tip changed")

    def _replay(self, suffix):
        tip, digest = self._tip, self._digest
        for tip, digest in self._replay_states(suffix, tip, digest):
            pass
        return tip, digest

    def _replay_states(self, suffix, tip, digest):
        for number, parent, recorded, payload in suffix:
            if (number != tip.revision + 1 or parent != digest or type(payload) is not bytes
                    or _event_digest(digest, number, payload) != recorded):
                raise ValueError("corpus journal event chain mismatch")
            if payload.startswith(b'["factor_identities",'):
                tip = _replay_factor_identities(payload, tip)
            elif payload.startswith(b'["source_transport",'):
                tip = _replay_source_transport(payload, tip, recorded.hex())
            elif payload.startswith(b'["source_constraint",'):
                tip = _replay_source_constraints(payload, tip, recorded.hex())
            elif payload.startswith(b'["route_program",'):
                gates, patch = _decode_route_event(payload)
                tip = self._install_program_revision(tip, tip.memory.reprogram(gates), patch)
            elif payload.startswith((b'["coordinate_program",', b'["context_program",', b'["context_retirement",',
                                     b'["context_restoration",')):
                patch = _decode_coordinate_event(payload, tip.memory._anchors.shape[1])
                tip = self._install_program_revision(tip, tip.memory, patch)
            elif payload.startswith(b'["role_links",'):
                tip = self._replace_program(tip, _decode_role_links(payload, tip.memory))
            elif payload.startswith(b'["role_validity",'):
                tip = self._replace_program(tip, _decode_role_validity(payload, tip.memory))
            elif payload.startswith(b'["bridge_repair",'):
                memory = _replay_bridge_repairs(payload, tip.memory, recorded.hex())
                tip = self._replace_program(tip, memory, updates_source_program=False)
            elif payload.startswith(b'["program",'):
                memory = tip.memory.reprogram(_decode_program(payload))
                if memory is tip.memory:
                    raise ValueError("unchanged graph in corpus program event")
                tip = self._replace_program(tip, memory)
            else:
                tip = self._apply_proposal(tip, _decode(payload, tip.memory))
            digest = recorded
            tip = replace(tip, journal_sha256=digest.hex())
            yield tip, digest

    def _install_program_revision(self, tip, memory, patch):
        if type(patch[2]) is int and memory is tip.memory:
            raise ValueError("unchanged graph in route program event")
        programs = tip._receiver_programs
        if programs and programs[-1][1] != patch[0]:
            raise ValueError("program does not extend the installed receiver")
        revision = tip.revision + 1
        return replace(tip, revision=revision, memory=memory, _program_revision=revision,
                       _source_program_revision=revision, _receiver_programs=(*programs, patch))

    def receiver_at(self, revision, root):
        """Recover the receiver for a pinned revision from its original receiver."""
        self._check_owner(revision)
        prefix = []
        for patch in revision._receiver_programs:
            root = apply_receiver_program(root, patch, programs=prefix)
            prefix.append(patch)
        return root

    def snapshot(self):
        with self._lock:
            with closing(self._connect()) as db:
                db.execute("BEGIN")
                suffix = self._read_suffix(db)
                db.commit()
            tip, digest = self._replay(suffix)
            return self._set_tip(tip, digest)

    def snapshot_at(self, revision, *, max_events, max_payload_bytes):
        """Replay a historical pin without changing this handle's current tip."""
        fields = (revision, max_events, max_payload_bytes)
        if any(type(value) is not int or value < 0 for value in fields):
            raise ValueError("historical pin needs nonnegative revision, event and payload allowances")
        if revision > 2**63 - 1:
            raise ValueError("historical revision unavailable")
        if revision > max_events:
            raise BindingCapacityError("historical pin exceeds the event replay allowance")
        root = self._root_tip
        with self._lock, closing(self._connect()) as db:
            db.execute("BEGIN")
            self._check_stream(db)
            count, size = db.execute(
                "SELECT COUNT(*), COALESCE(SUM(length(payload)), 0) FROM corpus_events WHERE revision <= ?",
                (revision,),
            ).fetchone()
            if count != revision:
                raise ValueError("historical revision unavailable")
            if size > max_payload_bytes:
                raise BindingCapacityError("historical pin exceeds the payload replay allowance")
            rows = tuple(db.execute(
                "SELECT revision, parent, digest, payload FROM corpus_events WHERE revision <= ? ORDER BY revision",
                (revision,),
            ))
            db.commit()
        tip = root
        for tip, _ in self._replay_states(rows, root, bytes.fromhex(root.journal_sha256)):
            pass
        return tip

    def publish(self, proposal):
        self._check_proposal(proposal)
        with self._lock, closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            tip, digest = self._replay(self._read_suffix(db))
            self._check_dependencies(tip, proposal)
            staged = tuple(sorted(proposal._staged, key=lambda edit: edit.source))
            if staged:
                tip = self._apply_proposal(tip, staged)
                digest = self._append(db, digest, tip.revision, _encode(staged))
            db.commit()
            return self._set_tip(tip, digest)

    def publish_factor_identities(self, base, additions):
        """Append trusted factor names without changing any source bytes."""
        self._check_owner(base)
        revised = _append_factor_identities(base, additions)
        payload = _json(["factor_identities", revised.factor_identities[len(base.factor_identities):]])
        with self._lock, closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            self._require_current_pin(db, base)
            digest = self._append(db, self._digest, revised.revision, payload)
            db.commit()
            return self._set_tip(revised, digest)

    def maintain_source_transports(self, base, policy, *, kernel_sha256):
        """Compile and publish one bounded interaction batch at the exact source tip."""
        self._check_owner(base)
        _check_transport_spec(policy, kernel_sha256)
        parent = bytes.fromhex(base.journal_sha256)
        publication = compile_source_transports(base, policy, kernel_sha256, "")
        if publication is not None:
            actions = () if policy.alignment is None else transport_action_rows(publication)
            discovery_sha = (transport_discovery_digest(publication)
                             if type(policy) is DiscoveredTransportPolicy else None)
            payload = _transport_event(policy, kernel_sha256, actions, discovery_sha256=discovery_sha)
            publication_sha256 = _event_digest(parent, base.revision + 1, payload).hex()
            publication = bind_transport_digest(publication, publication_sha256)
        with self._lock, closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            self._require_current_pin(db, base)
            if publication is None:
                db.commit()
                return base
            revised = _with_source_transport(base, publication)
            digest = self._append(db, parent, revised.revision, payload)
            db.commit()
            return self._set_tip(revised, digest)

    def maintain_source_constraints(self, base, policy, source_records, *, kernel_sha256):
        """Compile a source-only batch and fence it against the exact journal tip."""
        self._check_owner(base)
        if type(policy) is not SourceConstraintPolicy:
            raise ValueError("constraint publication requires a registered source policy")
        require_digest(kernel_sha256)
        policy.require_frame(base)
        previous = base._source_constraints.get((policy, kernel_sha256))
        unchanged = previous is not None and previous.active_on(base)
        if not unchanged:
            authorities = tuple(source for source, digest, _ in constraint_versions(base, policy) if digest is not None)
            if set(source_records) != set(authorities):
                raise ValueError("constraint publication needs all current registered source bytes")
            records = tuple((source, source_records[source]) for source in authorities)
            parent = bytes.fromhex(base.journal_sha256)
            publication = compile_source_constraints(base, policy, kernel_sha256, records, "")
            payload = _constraint_event(policy, kernel_sha256, records, publication)
            digest_hex = _event_digest(parent, base.revision + 1, payload).hex()
            publication = bind_constraint_publication(publication, digest_hex)
        with self._lock, closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            self._require_current_pin(db, base)
            if unchanged:
                db.commit()
                return base
            revised = _with_source_constraints(base, publication)
            digest = self._append(db, parent, revised.revision, payload)
            db.commit()
            return self._set_tip(revised, digest)

    def publish_program(self, proposal):
        self._check_program(proposal)
        with self._lock, closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            tip, digest = self._replay(self._read_suffix(db))
            revised = self._apply_program(tip, proposal)
            if revised is not tip:
                prior, current = tip.memory._role_links, revised.memory._role_links
                if current is prior:
                    payload = _encode_program(revised.memory._certain._gates)
                else:
                    payload = _encode_role_links(current)
                    if (prior is not None and current is not None and payload == _encode_role_links(prior)
                            and _encode_role_validity(current.validity) != _encode_role_validity(prior.validity)):
                        payload = _encode_role_validity(current.validity)
                digest = self._append(db, digest, revised.revision, payload)
            db.commit()
            return self._set_tip(revised, digest)

    def maintain_role_bridges(self, base, *, max_entries):
        """Repair a finite oldest-first batch from the shared source-driven agenda."""
        self._check_owner(base)
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError("bridge maintenance needs a positive entry allowance")
        links = base.memory._role_links
        if links is None or not links.local_bridges:
            raise ValueError("bridge maintenance needs an installed local bridge program")
        bridge_index = links.bridge_index
        plan = () if bridge_index is None else bridge_index.repairs(links, max_entries)
        if not plan:
            with self._lock, closing(self._connect()) as db:
                db.execute("BEGIN")
                self._require_current_pin(db, base)
                db.commit()
            status, remaining = ("index_unavailable", None) if bridge_index is None else ("no_work", 0)
            return CorpusBridgeMaintenance(status, base.revision, base.source_revision, remaining=remaining)

        checked, unavailable, fitted = _bridge_repair_outcome(plan, links)
        payload = _bridge_repair_payload(max_entries, checked, unavailable, fitted)
        parent = bytes.fromhex(base.journal_sha256)
        publication = _event_digest(parent, base.revision + 1, payload).hex()
        memory = _apply_bridge_repairs(base.memory, plan, publication)
        with self._lock, closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            self._require_current_pin(db, base)
            revised = self._replace_program(base, memory, updates_source_program=False)
            digest = self._append(db, parent, revised.revision, payload)
            db.commit()
            self._set_tip(revised, digest)
        return CorpusBridgeMaintenance("published", revised.revision, revised.source_revision, checked,
                                       len(memory._role_links.bridge_index.stale), publication, unavailable or ())

    def begin_program_trial(self, base, gates, *, targets, future_batches, work_limit, protected=(), replay=None,
                            downstream=None, route_edit=None, route_update_limit=None):
        """Freeze a candidate and its checks before the next source batches arrive."""
        future_batches, work_limit = index(future_batches), _proof_work_limit(work_limit)
        if future_batches < 1:
            raise ValueError("a corpus program trial needs a positive source horizon")
        if downstream is not None and replay is None:
            raise ValueError("a downstream target needs a feedback replay")
        if route_edit is not None and (downstream is None or route_update_limit is None):
            raise ValueError("a route program needs a downstream target and weight norm cap")
        proposal = self.prepare_program(base, gates)
        if proposal.preview is base.memory:
            raise ValueError("a corpus program trial needs different wiring")
        targets = tuple(_trial_expectation(proposal.preview, target, work_limit) for target in targets)
        if not targets:
            raise ValueError("a corpus program trial needs at least one target")
        protected = tuple(_trial_probe(base.memory, probe, work_limit) for probe in protected)
        candidate_nodes = proposal.preview._certain._dependents
        if any(node not in candidate_nodes for addresses, _ in protected for node, _ in addresses):
            raise ValueError("a corpus program trial cannot remove a protected node")
        program = _encode_program(proposal.preview._certain._gates)
        spec = dict(version=1, targets=targets, protected=protected,
                    future_batches=future_batches, work_limit=work_limit)
        if replay is not None:
            followup = None if downstream is None else _trial_expectation(proposal.preview, downstream, work_limit)
            spec.update(version=2, replay=freeze_binding_replay(replay, base.memory, targets, followup))
            if base._receiver_programs and base._receiver_programs[-1][1] != spec["replay"]["receiver"]:
                raise ValueError("feedback trial does not use the installed receiver")
            if followup is not None:
                spec.update(version=3, downstream=followup)
            if route_edit is not None:
                program = _json(["route_program", json.loads(program), route_edit])
                _, patch = _decode_route_event(program)
                cap = validate_route_program(replay, patch, route_update_limit, proposal.preview,
                                             targets[0][0][0][-1], followup[0][0][-1])
                spec.update(version=4, route_update_limit=cap)
        return self._record_program_trial(base, program, spec)

    def begin_coordinate_trial(self, base, receiver, candidate, *, seed, target, future_batches, max_update_norm,
                               protect=(), minimum_gain=None):
        """Freeze a projection edit and an ordinary continuation to judge on later sources."""
        self._check_owner(base)
        future_batches = index(future_batches)
        if future_batches < 1:
            raise ValueError("a coordinate trial needs a positive source horizon")
        cap = route_norm_cap(max_update_norm)
        patch = freeze_coordinate_program(receiver, candidate, cap)
        if base._receiver_programs and base._receiver_programs[-1][1] != patch[0]:
            raise ValueError("coordinate trial does not use the installed receiver")
        seed, expected = self._coordinate_trial_case(base.memory, receiver, seed, target)
        protected = tuple(self._coordinate_trial_case(base.memory, receiver, start, expectation)
                          for start, expectation in protect)
        context = patch[2] == "context"
        program = _json(["context_program" if context else "coordinate_program", patch])
        spec = dict(version=6 if context or protected else 5, seed=seed, target=expected, future_batches=future_batches,
                    coordinate_update_limit=cap)
        if protected:
            spec["coordinate_protected"] = protected
        if minimum_gain is not None:
            minimum_gain = _trial_grade(minimum_gain)
            if minimum_gain == 0.:
                raise ValueError("a coordinate proof gain must be positive")
            spec.update(version=7, coordinate_minimum_gain=minimum_gain)
        return self._record_program_trial(base, program, spec, reuse_pending=minimum_gain is not None)

    @staticmethod
    def _coordinate_trial_case(memory, receiver, seed, target):
        state = receiver.start(seed, memory)
        probe, witness, upper = _trial_expectation(memory, target, receiver._work_limit)
        addresses, excluded = probe
        if (excluded or witness is None or witness[0] != upper or not receiver._disjoint_reads
                or not 2 <= len(addresses) <= receiver._kernel._max_steps
                or receiver._expansion is not None
                or any(address not in receiver._addresses for address in addresses)):
            raise ValueError("a coordinate trial needs an exact supported disjoint continuation in the fixed catalog")
        return state.feedback.seed.tolist(), (probe, witness, upper)

    def begin_context_retirement(self, base, receiver, probes, *, future_batches, max_candidates, max_replay_events,
                                 atol=1e-8):
        """Try one-term deletions in age order under prospective ordinary-replay checks."""
        self._check_owner(base)
        if self.snapshot() is not base:
            raise StaleCorpusRevision("corpus workspace tip changed")
        before = _receiver_digest(receiver)
        if base._receiver_programs and base._receiver_programs[-1][1] != before:
            raise ValueError("context retirement does not use the installed receiver")
        future_batches, max_candidates, max_replay_events, atol = self._context_window_limits(
            base, future_batches, max_candidates, max_replay_events, atol)
        memory = _cold_trial_memory(base.memory)
        probes = self._context_probe_runs(receiver, memory, (*probes, *self._published_coordinate_probes(base.revision)))
        if not probes:
            raise ValueError("context retirement needs at least one ordinary probe")
        count = len(receiver._coordinate_terms)
        examined = min(count, max_candidates)
        for position in range(examined):
            candidate = receiver._without_coordinate_term(position)
            if check_context_retirement(receiver, candidate, memory, probes, atol) == "published":
                patch = before, _receiver_digest(candidate), "retire_context", (position,)
                program = _json(["context_retirement", patch])
                spec = dict(version=8, future_batches=future_batches, max_replay_events=max_replay_events,
                            probes=probes, atol=atol)
                trial = self._record_program_trial(base, program, spec, reuse_pending=True)
                return CorpusContextRetirement("opened", position + 1, position, trial)
        status = "candidate_limit" if examined < count else "no_retirement"
        return CorpusContextRetirement(status, examined)

    def begin_context_restoration(self, base, receiver, *, seed, terminal_node, steps, minimum_gain,
                                  future_batches, max_candidates, max_replay_events, max_update_norm, probes=(),
                                  atol=1e-8):
        """Propose a previously published term that can recover a useful continuation."""
        self._check_owner(base)
        if self.snapshot() is not base:
            raise StaleCorpusRevision("corpus workspace tip changed")
        before = _receiver_digest(receiver)
        if base._receiver_programs and base._receiver_programs[-1][1] != before:
            raise ValueError("context restoration does not use the installed receiver")
        future_batches, max_candidates, max_replay_events, atol = self._context_window_limits(
            base, future_batches, max_candidates, max_replay_events, atol)
        steps, cap, minimum_gain = index(steps), route_norm_cap(max_update_norm), _trial_grade(minimum_gain)
        terminal_node = _trial_name(terminal_node)
        if (minimum_gain == 0. or not 2 <= steps <= receiver._kernel._max_steps or not receiver._disjoint_reads
                or receiver._expansion is not None or all(node != terminal_node for node, _ in receiver._addresses)):
            raise ValueError("context restoration needs a fixed disjoint continuation and positive proof gain")
        memory = _cold_trial_memory(base.memory)
        seed = receiver.start(seed, memory).feedback.seed.tolist()
        inherited = self._published_coordinate_probes(base.revision, omit_target=(seed, steps))
        explicit_probes = self._context_probe_runs(receiver, memory, probes)
        probes = self._context_probe_runs(receiver, memory, (*explicit_probes, *inherited))
        archives = archived_context_terms(receiver, base._receiver_programs)
        examined = min(len(archives), max_candidates)
        for attempt, archive in enumerate(archives[:examined], start=1):
            retirement, origin, position, *factors = archive
            if context_term_is_live(receiver, factors):
                continue
            term = ConditionalTerm(*factors)
            if not _within_context_norm(term, cap):
                continue
            candidate = receiver._with_coordinate_term(term, position=position)
            continuation = supported_coordinate_continuation(candidate, memory, seed, steps)
            if continuation is None or continuation[0][-1][0] != terminal_node:
                continue
            addresses, expected = continuation
            if _check_context_restoration(receiver, candidate, memory, seed, addresses, expected, minimum_gain,
                                          probes, atol) != "published":
                continue
            target = CorpusProgramExpectation(CorpusProgramProbe(addresses), expected)
            _, frozen_target = self._coordinate_trial_case(memory, receiver, seed, target)
            patch = before, _receiver_digest(candidate), "restore_context", (retirement, origin)
            program = _json(["context_restoration", patch])
            spec = dict(version=9, future_batches=future_batches, max_replay_events=max_replay_events,
                        seed=seed, target=frozen_target, minimum_gain=minimum_gain, update_limit=cap,
                        explicit_probes=explicit_probes, probes=probes, atol=atol)
            trial = self._record_program_trial(base, program, spec, reuse_pending=True)
            return CorpusContextRestoration("opened", attempt, retirement, target, trial)
        status = "candidate_limit" if examined < len(archives) else "no_restoration"
        return CorpusContextRestoration(status, examined)

    @staticmethod
    def _context_window_limits(base, future_batches, max_candidates, max_replay_events, atol):
        future_batches, max_candidates, max_replay_events = map(index, (future_batches, max_candidates, max_replay_events))
        if min(future_batches, max_candidates) < 1 or max_replay_events < base.revision + future_batches:
            raise ValueError("context trial needs positive limits covering the planned replay")
        atol = float(atol)
        if not np.isfinite(atol) or atol < 0.:
            raise ValueError("context trial needs a finite nonnegative tolerance")
        return future_batches, max_candidates, max_replay_events, atol

    @staticmethod
    def _context_probe_runs(receiver, memory, probes):
        runs = {}
        for seed, steps in probes:
            steps = index(steps)
            if not 1 <= steps <= receiver._kernel._max_steps:
                raise ValueError("context probe must complete within the receiver horizon")
            run = receiver.start(seed, memory).feedback.seed.tolist(), steps
            runs[_json(run)] = run
        return tuple(runs.values())

    def _published_coordinate_probes(self, revision, *, omit_target=None):
        """Recover the ordinary cases behind durable coordinate and context publications."""
        with closing(self._connect()) as db:
            db.execute("BEGIN")
            if self._read_root(db) != self._stream:
                raise ValueError("corpus journal stream changed")
            if not _has_program_trials(db):
                return ()
            rows = tuple(db.execute("""SELECT t.program, t.spec FROM corpus_program_trials t
                JOIN corpus_events e ON e.revision = t.observed_revision + 1 AND e.payload = t.program
                WHERE t.status = 'published' AND e.revision <= ? ORDER BY e.revision""", (revision,)))
        probes = []
        for program, frozen in rows:
            if not program.startswith((b'["coordinate_program",', b'["context_program",', b'["context_restoration",')):
                continue
            spec = json.loads(frozen)
            (target_addresses, _), _, _ = spec["target"]
            target = spec["seed"], len(target_addresses)
            # Float64 seeds compare numerically, including either sign of zero.
            if target != omit_target:
                probes.append(target)
            for seed, ((addresses, _), _, _) in spec.get("coordinate_protected", ()):
                probes.append((seed, len(addresses)))
            if spec["version"] == 9:
                probes.extend((seed, steps) for seed, steps in spec["explicit_probes"])
        return tuple(probes)

    def _record_program_trial(self, base, program, spec, *, reuse_pending=False):
        frozen = _json(spec)
        with self._lock, closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            tip, digest = self._replay(self._read_suffix(db))
            if tip is not base:
                raise StaleCorpusRevision("corpus workspace tip changed")
            db.execute("""CREATE TABLE IF NOT EXISTS corpus_program_trials (
                trial_id INTEGER PRIMARY KEY,
                opened_revision INTEGER NOT NULL, opened_digest BLOB NOT NULL,
                opened_program INTEGER NOT NULL, program BLOB NOT NULL, spec BLOB NOT NULL,
                status TEXT, observed_revision INTEGER,
                CHECK ((status IS NULL) = (observed_revision IS NULL))
            )""")
            db.execute("""CREATE INDEX IF NOT EXISTS corpus_program_pending
                ON corpus_program_trials (trial_id) WHERE status IS NULL""")
            if reuse_pending:
                previous = db.execute("""SELECT trial_id FROM corpus_program_trials
                    WHERE status IS NULL AND opened_revision = ? AND opened_digest = ?
                    AND opened_program = ? AND program = ? AND spec = ? ORDER BY trial_id LIMIT 1""",
                    (tip.revision, digest, tip._program_revision, program, frozen)).fetchone()
                if previous is not None:
                    db.commit()
                    return CorpusProgramTrialResult(previous[0], "opened", base.revision)
            trial_id = db.execute("""INSERT INTO corpus_program_trials
                (opened_revision, opened_digest, opened_program, program, spec)
                VALUES (?, ?, ?, ?, ?)""",
                (tip.revision, digest, tip._program_revision, program, frozen),
            ).lastrowid
            db.commit()
        return CorpusProgramTrialResult(trial_id, "opened", base.revision)

    def pending_program_trials(self, *, limit, after=0):
        """List unresolved drafts in trial ID order for another worker to check."""
        limit, after = index(limit), index(after)
        if limit < 1 or after < 0:
            raise ValueError("a corpus program trial listing needs a positive limit and nonnegative cursor")
        with closing(self._connect()) as db:
            db.execute("BEGIN")
            if self._read_root(db) != self._stream:
                raise ValueError("corpus journal stream changed")
            if not _has_program_trials(db):
                return ()
            return tuple(CorpusProgramTrialResult(trial_id, "opened", revision) for trial_id, revision in db.execute(
                """SELECT trial_id, opened_revision FROM corpus_program_trials
                   WHERE trial_id > ? AND status IS NULL ORDER BY trial_id LIMIT ?""",
                (after, limit),
            ))

    def _read_program_trial(self, db, trial_id, revision):
        if not _has_program_trials(db):
            raise ValueError("unknown corpus program trial")
        row = db.execute("""SELECT opened_revision, opened_digest, opened_program, program,
            spec, status, observed_revision FROM corpus_program_trials WHERE trial_id = ?""",
            (trial_id,),
        ).fetchone()
        if row is None:
            raise ValueError("unknown corpus program trial")
        opened, digest, program_revision, program, spec, status, observed = row
        pinned = (db.execute("SELECT digest FROM corpus_events WHERE revision = ?", (opened,)).fetchone()
                  if opened else (sha256(self._frame + self._stream).digest(),))
        if pinned != (digest,) or opened > revision:
            raise ValueError("corpus program trial lost its opening revision")
        outcome = None
        if status is not None:
            outcome = CorpusProgramTrialResult(trial_id, status, observed)
            if not opened <= observed <= revision:
                raise ValueError("corpus program trial lost its checked revision")
            if outcome.published_revision is not None:
                published = db.execute("SELECT payload FROM corpus_events WHERE revision = ?",
                                       (outcome.published_revision,)).fetchone()
                if published != (program,) or outcome.published_revision > revision:
                    raise ValueError("corpus program trial lost its published event")
        return opened, program_revision, program, spec, outcome

    def finish_program_trial(self, trial_id, *, receiver=None):
        """Check the frozen rewrite on its exact later source pin and publish atomically."""
        trial_id = index(trial_id)
        if trial_id < 1:
            raise ValueError("unknown corpus program trial")
        with self._lock, closing(self._connect()) as db:
            db.execute("BEGIN")
            suffix = self._read_suffix(db)
            revision = suffix[-1][0] if suffix else self._tip.revision
            opened, program_revision, program, frozen, outcome = self._read_program_trial(db, trial_id, revision)
            spec = None if outcome is not None else json.loads(frozen)
            window_events = None
            if (spec is not None and spec["version"] in (8, 9) and receiver is not None
                    and revision - opened == spec["future_batches"] and revision <= spec["max_replay_events"]):
                window_events = tuple(db.execute(
                    "SELECT revision, parent, digest, payload FROM corpus_events WHERE revision <= ? ORDER BY revision",
                    (revision,),
                ))
            db.commit()
            base, digest = self._replay(suffix)
            base = self._set_tip(base, digest)
        if outcome is not None:
            return outcome

        checked_digest = digest
        version = spec["version"]
        if version not in (1, 2, 3, 4, 5, 6, 7, 8, 9):
            raise ValueError("unknown corpus program trial version")
        steps = base.revision - opened
        proposal = None
        patch = None
        if base._program_revision != program_revision:
            status = "competing_program"
        elif steps < spec["future_batches"]:
            return CorpusProgramTrialResult(trial_id, "pending", base.revision)
        elif steps > spec["future_batches"]:
            status = "horizon_passed"
        elif version == 8:
            if receiver is None:
                return CorpusProgramTrialResult(trial_id, "receiver_required", base.revision)
            patch = _decode_coordinate_event(program, base.memory._anchors.shape[1])
            if patch[2] != "retire_context":
                raise ValueError("retirement trial needs a context retirement event")
            candidate_receiver = apply_receiver_program(receiver, patch)
            if window_events is None:
                status = "retirement_replay_limit"
            else:
                status = self._check_retirement_window(window_events, opened, base.revision, checked_digest,
                                                       receiver, candidate_receiver, spec)
        elif version == 9:
            if receiver is None:
                return CorpusProgramTrialResult(trial_id, "receiver_required", base.revision)
            patch = _decode_coordinate_event(program, base.memory._anchors.shape[1])
            if patch[2] != "restore_context":
                raise ValueError("restoration trial needs a context restoration event")
            archive = context_archive(receiver, base._receiver_programs, patch[3])
            if not _within_context_norm(ConditionalTerm(*archive[3:]), route_norm_cap(spec["update_limit"])):
                raise ValueError("restored term exceeds its exact update norm cap")
            candidate_receiver = apply_receiver_program(receiver, patch, programs=base._receiver_programs)
            if window_events is None:
                status = "restoration_replay_limit"
            else:
                status = self._check_restoration_window(window_events, opened, base.revision, checked_digest,
                                                        receiver, candidate_receiver, spec)
        elif version >= 5:
            if receiver is None:
                return CorpusProgramTrialResult(trial_id, "receiver_required", base.revision)
            patch = _decode_coordinate_event(program, base.memory._anchors.shape[1])
            if patch[2] in ("retire_context", "restore_context"):
                raise ValueError("context lifecycle event needs a matching trial version")
            if version == 5 and (patch[2] == "context" or "coordinate_protected" in spec):
                raise ValueError("coordinate trial version does not match its program")
            minimum_gain = spec.get("coordinate_minimum_gain")
            if (version == 7) != (minimum_gain is not None):
                raise ValueError("coordinate proof gain does not match its trial version")
            if minimum_gain is not None and _trial_grade(minimum_gain) == 0.:
                raise ValueError("a coordinate proof gain must be positive")
            candidate_receiver = apply_receiver_program(receiver, patch)
            (raw_addresses, _), witness, upper = spec["target"]
            addresses = tuple(tuple(address) for address in raw_addresses)
            memory = _cold_trial_memory(base.memory)
            gain_policy = {} if minimum_gain is None else {"minimum_gain": minimum_gain}
            status = check_coordinate_replay(receiver, candidate_receiver, memory, spec["seed"], addresses,
                                             _expected_read(witness, upper), **gain_policy)
            if status == "published":
                for seed, ((raw_addresses, _), witness, upper) in spec.get("coordinate_protected", ()):
                    addresses = tuple(tuple(address) for address in raw_addresses)
                    if not check_coordinate_protection(receiver, candidate_receiver, memory, seed, addresses,
                                                       _expected_read(witness, upper)):
                        status = "coordinate_protected_changed"
                        break
        else:
            if version >= 2:
                if receiver is None:
                    return CorpusProgramTrialResult(trial_id, "receiver_required", base.revision)
                require_replay_receiver(spec["replay"], receiver)
            if version == 4:
                gates, patch = _decode_route_event(program)
                candidate_receiver = apply_receiver_program(receiver, patch)
            else:
                gates = _decode_program(program)
                candidate_receiver = None
            proposal = self.prepare_program(base, gates)
            status = _check_program_trial(base.memory, proposal.preview, spec)
            if status == "published" and version >= 2:
                (raw_addresses, _), witness, upper = spec["targets"][0]
                addresses = tuple(tuple(address) for address in raw_addresses)
                prior, candidate = _cold_trial_memory(base.memory), _cold_trial_memory(proposal.preview)
                downstream = None
                if version >= 3:
                    probe, lower, possible = spec["downstream"]
                    later_expected = _expected_read(lower, possible)
                    try:
                        if _probe_program(candidate, probe, spec["work_limit"]) != later_expected:
                            status = "downstream_proof_mismatch"
                    except BindingCapacityError:
                        status = "downstream_incomplete"
                    downstream = tuple(probe[0][-1]), later_expected
                if status == "published":
                    status = check_binding_replay(spec["replay"], receiver, prior, candidate, addresses,
                                                  _expected_read(witness, upper), downstream=downstream,
                                                  candidate_receiver=candidate_receiver)

        with self._lock, closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            tip, digest = self._replay(self._read_suffix(db))
            _, _, _, _, outcome = self._read_program_trial(db, trial_id, tip.revision)
            if outcome is None:
                if tip.revision != base.revision or digest != checked_digest:
                    raise StaleCorpusRevision("corpus workspace tip changed while checking trial")
                if status == "published":
                    # A handle-local proof promotion can replace the pin without touching the durable revision.
                    preview = tip.memory if version >= 5 else proposal.preview
                    if version < 5 and tip is not base:
                        preview = tip.memory.reprogram(dict(preview._certain._gates))
                    tip = (self._replace_program(tip, preview) if patch is None
                           else self._install_program_revision(tip, preview, patch))
                    digest = self._append(db, digest, tip.revision, program)
                db.execute("""UPDATE corpus_program_trials SET status = ?, observed_revision = ?
                    WHERE trial_id = ?""", (status, base.revision, trial_id))
                outcome = CorpusProgramTrialResult(trial_id, status, base.revision)
            db.commit()
            self._set_tip(tip, digest)
            return outcome

    def _check_retirement_window(self, events, opened, revision, checked_digest, receiver, candidate, spec):
        return self._check_context_window(events, opened, revision, checked_digest,
                                          lambda memory: check_context_retirement(receiver, candidate, memory,
                                                                                 spec["probes"], spec["atol"]))

    def _check_restoration_window(self, events, opened, revision, checked_digest, receiver, candidate, spec):
        (raw_addresses, _), witness, upper = spec["target"]
        addresses = tuple(tuple(address) for address in raw_addresses)
        expected = _expected_read(witness, upper)
        minimum_gain = _trial_grade(spec["minimum_gain"])
        if minimum_gain == 0.:
            raise ValueError("a context restoration proof gain must be positive")
        inherited = self._published_coordinate_probes(opened, omit_target=(spec["seed"], len(addresses)))
        required = {_json(run) for run in (*spec["explicit_probes"], *inherited)}
        protected = {_json(probe) for probe in spec["probes"]}
        if protected != required:
            raise ValueError("context restoration protections do not match explicit and inherited runs")
        return self._check_context_window(events, opened, revision, checked_digest,
                                          lambda memory: _check_context_restoration(
                                              receiver, candidate, memory, spec["seed"], addresses, expected,
                                              minimum_gain, spec["probes"], spec["atol"]))

    def _check_context_window(self, events, opened, revision, checked_digest, check):
        tip, digest = self._root_tip, sha256(self._frame + self._stream).digest()
        status = "published"
        for tip, digest in self._replay_states(events, tip, digest):
            if tip.revision > opened and status == "published":
                status = check(_cold_trial_memory(tip.memory))
        if tip.revision != revision or digest != checked_digest:
            raise ValueError("context window replay did not recover the checked tip")
        return status

    def _append(self, db, parent, revision, payload):
        digest = _event_digest(parent, revision, payload)
        db.execute("INSERT INTO corpus_events VALUES (?, ?, ?, ?)", (revision, parent, digest, payload))
        return digest

    def remember(self, base, node, binding, *, without_sources=(), work_limit=65536):
        """Keep an exact read on this handle, fenced by the durable tip."""
        self._check_owner(base)
        if self.snapshot() is not base:
            raise StaleCorpusRevision("corpus workspace tip changed")
        memory = base.memory.remember(node, binding, without_sources=without_sources, work_limit=work_limit)
        with self._lock, closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            tip, digest = self._replay(self._read_suffix(db))
            if tip is not base:
                raise StaleCorpusRevision("corpus workspace tip changed")
            if memory is not base.memory:
                tip = replace(base, memory=memory)
            db.commit()
            return self._set_tip(tip, digest)
