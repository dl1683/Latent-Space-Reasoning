"""Private corpus writes, answer training and retrieval-only fitting for issue #6."""
from copy import deepcopy
from functools import partial
import math
from typing import Callable, NamedTuple, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from atlas.gated_reader import GatedLatentReader, LatentMemoryInput
from atlas.kv_reader import (CHAT_QUERY_TAIL, CHAT_SINK_PREFIX, NativeKvReader, _CHAT_CONTROL_RE,
                             active_kv_mask_len, serialize_exact_prefix_units)
from atlas.native_generate import _query_forward, generate_from_bank
from atlas.benchmarks.native_value_index import EvidencePlan


class _WorldLinear(torch.nn.Linear):
    """FP32 master weights and compute, including inside a donor autocast scope."""

    def forward(self, hidden: Tensor) -> Tensor:
        if self.weight.dtype != torch.float32:
            raise ValueError("keep world parameters in FP32")
        with torch.autocast(hidden.device.type, enabled=False):
            return super().forward(hidden.float())


class _Feedback(_WorldLinear):
    def forward(self, hidden: Tensor) -> Tensor:
        return super().forward(hidden).to(hidden.dtype)


class NativeWorldParameters(torch.nn.Module):
    """Query-independent learned seeds, slot projection and shared feedback.

    Initialize once with a fixed [1, slots, donor width] seed tensor independent
    of the task corpus. Feedback starts at identity. Pass p.seeds, p.project,
    p.transition to world_gradients and the same p.transition to free decoding.
    Optimize/checkpoint p and gated.adapters together, excluding the frozen
    donor. Use a single device and keep p in FP32 even for a BF16 donor.
    """
    def __init__(self, initial_seeds: Tensor, d_atlas: int):
        super().__init__()
        if (initial_seeds.ndim != 3 or initial_seeds.shape[0] != 1 or not initial_seeds.numel()
                or not initial_seeds.is_floating_point() or d_atlas < 1):
            raise ValueError("expected floating [1, slots, donor width] seeds and positive slot width")
        self.seeds = torch.nn.Parameter(initial_seeds.detach().to(dtype=torch.float32, copy=True))
        if not torch.isfinite(self.seeds).all():
            raise ValueError("nonfinite writer seeds")
        width = self.seeds.shape[-1]
        self.project = _WorldLinear(width, d_atlas, device=self.seeds.device, dtype=torch.float32)
        self.transition = _Feedback(width, width, device=self.seeds.device, dtype=torch.float32)
        torch.nn.init.eye_(self.transition.weight)
        torch.nn.init.zeros_(self.transition.bias)


class AnswerPass(NamedTuple):
    loss: Tensor
    logits: Tensor
    updates: tuple[Tensor, Tensor]


def _prefix_length(reader, gated, bank):
    if gated.base_model is not reader.model or gated.attachment_mode != "additive":
        raise ValueError("expected the same donor with additive memory")
    if active_kv_mask_len() is not None:
        raise ValueError("masked banks are not exact contiguous prefixes")
    if bank is None:
        return 0
    k, v, length = bank
    if (k.shape != v.shape or k.ndim != 4 or k.shape[0] != reader.n_layers
            or k.shape[-2] != length or length <= 0 or k.requires_grad or v.requires_grad):
        raise ValueError("expected a frozen exact prefix matching its declared length")
    return length


def write_world(reader: NativeKvReader, gated: GatedLatentReader,
                bank: tuple[Tensor, Tensor, int], seeds: Tensor, project: Callable[[Tensor], Tensor],
                *, prior: Tensor | None = None, stored_dtype: torch.dtype | None = None) -> Tensor:
    """Propose shared G from the whole exact prefix and fixed, question-independent seeds.

    Use [1, slots, donor width] learned seeds and the same projector for initial
    construction and revision. Pass a private previous G for revision. The result
    is differentiable and can feed answer_loss for multiple question forks.
    No cache escapes. The caller owns prefix and parameter provenance, validation
    against the parent, and publication. Never use a private answer cache as C.
    """
    n = _prefix_length(reader, gated, bank)
    if not n:
        raise ValueError("writing requires a nonempty corpus prefix")
    embed = reader.model.get_input_embeddings()
    if (seeds.ndim != 3 or seeds.shape[0] != 1 or not seeds.shape[1]
            or seeds.shape[2] != embed.embedding_dim or seeds.dtype not in (torch.float32, embed.weight.dtype)
            or seeds.device != embed.weight.device):
        raise ValueError("expected one nonempty seed sequence matching the donor embeddings")
    seed_input = seeds.to(dtype=embed.weight.dtype)
    if not torch.isfinite(seed_input).all():
        raise ValueError("nonfinite writer seeds at donor precision")
    shape = (1, seeds.shape[1], gated.d_atlas)
    if prior is not None and prior.shape != shape:
        raise ValueError("prior must match the fixed world shape")
    if stored_dtype is not None and not stored_dtype.is_floating_point:
        raise ValueError("stored slots must be floating point")
    end = n + seeds.shape[1]
    reader._check_seq_limit(end)
    positions = torch.arange(n, end, device=seeds.device)
    out = gated.trunk_forward(
        inputs_embeds=seed_input, memory=None if prior is None else LatentMemoryInput(global_slots=prior),
        past_key_values=reader._build_dynamic_cache(bank[0], bank[1]),
        position_ids=positions[None], cache_position=positions, use_cache=True,
    )
    if out.past_key_values.get_seq_length() != end:
        raise RuntimeError("unexpected writer cache length")
    slots = project(out.last_hidden_state)
    if (not isinstance(slots, Tensor) or slots.shape != shape or not slots.is_floating_point()
            or slots.device != seeds.device):
        raise ValueError("projection must preserve slot count and produce the reader's memory width")
    if stored_dtype is not None:
        slots = slots.to(stored_dtype)
    if not torch.isfinite(slots).all():
        raise ValueError("nonfinite world proposal")
    return slots


def answer_loss(reader: NativeKvReader, gated: GatedLatentReader,
                bank: tuple[Tensor, Tensor, int] | None, slots: Tensor | None,
                query: Tensor, targets: Tensor, transition: Callable[[Tensor], Tensor] | None,
                *, pause: bool = False, serial: bool = False, evidence=None) -> AnswerPass:
    """Score one unpadded answer, including its single final stop token.

    Supply boundary-aligned [1, length] IDs and an exact contiguous frozen donor
    bank (None for a raw prompt). The caller owns tokenization, source validity
    and selection of the training EOS. Pass private differentiable G slots, or
    None for G-off. For the matched pause control pass pause=True, transition=None.
    Each call forks its own prefix. No optimizer step or shared write occurs.
    Optionally pass ValueIndex.supervise(...) for this case. Its weighted
    pointer loss uses the two feedback positions before feeding any answer.
    Use weight=0 in the matched answer-only control to keep the same split.
    """
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise RuntimeError("answer training requires gradients")
    length = _prefix_length(reader, gated, bank)
    if (pause and transition is not None) or (not pause and not callable(transition)):
        raise ValueError("supply a transition for feedback only")
    for ids in (query, targets):
        if ids.dtype != torch.long or ids.ndim != 2 or ids.shape[0] != 1 or not ids.numel():
            raise ValueError("expected nonempty long IDs with batch size one")
    # Cross-entropy saves labels for backward, including IDs prepared under inference_mode.
    if targets.is_inference():
        targets = targets.clone()
    labels = targets[0].tolist()
    if min(labels) < 0 or max(labels) >= reader.model.get_input_embeddings().num_embeddings:
        raise ValueError("targets contain an invalid token ID")
    if labels[-1] not in reader.stop_ids or any(t in reader.stop_ids for t in labels[:-1]):
        raise ValueError("targets require exactly one stop ID at the end")
    if hasattr(reader, "_check_seq_limit"):
        reader._check_seq_limit(length + query.shape[1] + 2 + targets.shape[1])
    memory = None if slots is None else gated.prepare_memory(LatentMemoryInput(global_slots=slots))
    past = None if bank is None else reader._build_dynamic_cache(bank[0], bank[1])
    embed = reader.model.get_input_embeddings()

    def step(rows):
        nonlocal past, length
        positions = torch.arange(length, length + rows.shape[1], device=rows.device)
        out = gated.trunk_forward(inputs_embeds=rows, memory=memory, use_cache=True,
                                  position_ids=positions[None], cache_position=positions,
                                  past_key_values=past)
        past = out.past_key_values
        length += rows.shape[1]
        if past.get_seq_length() != length:
            raise RuntimeError("unexpected private cache length")
        return out.last_hidden_state

    suffix = embed(query)

    def update(hidden):
        if pause:
            return suffix[:, -1:]
        expected = hidden.shape, hidden.dtype, hidden.device
        row = transition(hidden)
        if not isinstance(row, Tensor) or (row.shape, row.dtype, row.device) != expected:
            raise ValueError("transition must preserve hidden shape, dtype and device")
        if not torch.isfinite(row).all():
            raise ValueError("nonfinite transition output")
        return row

    first = update(step(suffix)[:, -1:])
    second = update(step(first))
    # The second update predicts target zero. Never feed the terminal EOS back in.
    if evidence is None:
        rows = torch.cat((second, embed(targets[:, :-1])), dim=1)
        hidden = torch.cat([step(row) for row in rows.split(1, dim=1)], dim=1) if serial else step(rows)
    else:
        hidden = step(second)
        pointer_loss = evidence(past, reader.n_layers, length)
        if targets.shape[1] > 1:
            rows = embed(targets[:, :-1])
            tail = torch.cat([step(row) for row in rows.split(1, dim=1)], dim=1) if serial else step(rows)
            hidden = torch.cat((hidden, tail), dim=1)
    logits = reader.model.lm_head(hidden).float()
    loss = F.cross_entropy(logits[0], targets[0])
    return AnswerPass(loss if evidence is None else loss + pointer_loss, logits, (first, second))


@torch.no_grad()
def generate_memory_controls(reader: NativeKvReader, gated: GatedLatentReader,
                             bank: tuple[Tensor, Tensor, int] | None, prompts: dict[str, str], *,
                             version: str, matched: Tensor, swapped: Tensor,
                             transition: Callable[[Tensor], Tensor], max_new_tokens: int,
                             reset: Tensor | None = None, stale: Tensor | None = None,
                             without_prefix: bool = False, include_pause: bool = False,
                             value_readout: tuple[object, int] | None = None) -> dict:
    """Run late questions against one frozen prefix with off, matched and foreign G.

    Offline only. Caller verifies snapshot custody, independent source assignment,
    aligned suffixes, frozen weights and a deterministic transition. Supply case
    IDs mapped to exact suffixes, never targets. Keep identical writes in the
    denominator and flag them. Discard the entire run on error and account for
    failures against the original manifest. Each arm gets private query caches.

    For maintenance pass matched=the revised slots, reset=the same writer on
    the current corpus without its prior, stale=the unchanged earlier slots.
    Use only where both histories remain authorized. Never cross withdrawals.

    For a separate diagnostic, pass bank=None and without_prefix=True. Supply
    the same question suffixes. Only the chat header precedes each question,
    so off has no corpus input and matched/swapped have only their G slots.
    This changes positions and context. Compare within each condition first.

    Optionally supply value_readout=(the current corpus ValueIndex, candidate
    count). All arms use the same index before the first decode, including off.
    The caller must pin that index to the same authorized corpus and donor.
    Returned pointers and scores are candidates, not verified evidence. Empty
    rankings stay empty; charge actual verified opens separately and compare
    under identical byte/open budgets. Off still uses the corpus index.

    include_pause=True repeats each arm with the same prepared memory and
    two copies of the last prompt token embedding instead of feedback.
    Compare matched vs matched_pause and off vs off_pause to distinguish
    a general feedback benefit from a change in the contribution of G.
    Equal trunk positions do not imply equal runtime or decoding length.
    """
    if torch.is_inference_mode_enabled() or gated.training or reader.model.training:
        raise ValueError("use eval mode outside inference_mode for prepared memory")
    if type(include_pause) is not bool:
        raise ValueError("include_pause must be boolean")
    if (bank is None) != without_prefix:
        raise ValueError("omitting the corpus bank requires explicit without_prefix=True and bank=None")
    _prefix_length(reader, gated, bank)
    if not prompts or not callable(transition):
        raise ValueError("expected questions and transition")
    if getattr(transition, "training", False):
        raise ValueError("transition must be in eval mode")
    if not all(isinstance(s, str) and s.strip() for s in (version, *prompts, *prompts.values())):
        raise ValueError("expected nonempty version, case IDs and suffixes")
    if value_readout is not None:
        index, count = value_readout
        if type(count) is not int or count < 1 or not callable(getattr(index, "score", None)):
            raise ValueError("expected a value index and positive candidate count")
    if without_prefix:
        if reader.sink_prefix != CHAT_SINK_PREFIX:
            raise ValueError("the prefix-free diagnostic requires the chat header")
        for suffix in prompts.values():
            query = reader.tokenizer(suffix, add_special_tokens=False)["input_ids"]
            full = reader.tokenizer(CHAT_SINK_PREFIX + suffix, add_special_tokens=True)["input_ids"]
            if not query or reader.sink_ids[0].tolist() + query != full:
                raise ValueError("chat header/question boundary mismatch")
    variants = {"matched": matched, "swapped": swapped}
    if (reset is None) != (stale is None):
        raise ValueError("supply both reset and stale slots for maintenance")
    if reset is not None:
        variants.update(reset=reset, stale=stale)
    if (matched.ndim != 3 or matched.shape[0] != 1 or not matched.shape[1]
            or matched.shape[2] != gated.d_atlas or not matched.is_floating_point()
            or any(t.shape != matched.shape or t.dtype != matched.dtype or t.device != matched.device
                   for t in variants.values())):
        raise ValueError("expected comparable single-world slot tensors")
    # Separate immutable snapshots. Never overwrite a prepared cache to change arms.
    memories = {"off": None}
    for name, slots in variants.items():
        memories[name] = gated.prepare_memory(LatentMemoryInput(global_slots=slots))
    arms = {name: (memory, {"transition": transition}) for name, memory in memories.items()}
    if include_pause:
        arms.update({name + "_pause": (memory, {"update": "pause", "transition": None})
                     for name, memory in memories.items()})
    rows = {arm: [] for arm in arms}
    readout_kw = {} if value_readout is None else {"_value_readout": value_readout}
    for case, prompt in prompts.items():
        if without_prefix:
            prompt = CHAT_SINK_PREFIX + prompt
        for arm, (memory, update_kw) in arms.items():
            result = generate_from_bank(reader, bank, prompt, gated=gated, memory=memory,
                                        latent_steps=2, max_new_tokens=max_new_tokens, **update_kw, **readout_kw)
            rows[arm].append(dict(result, case=case, version=version, status="generated",
                                  prefix_attached=not without_prefix))
    result = {"identical_slots": torch.equal(matched, swapped), **rows}
    if reset is not None:
        result.update(identical_reset=torch.equal(matched, reset), identical_stale=torch.equal(matched, stale))
    return result


class WorldBatch(NamedTuple):
    """One revision. A raw baseline has no bank and carries full prompts in cases.

    Optionally attach one ValueIndex.supervise(...) per case via
    batch._replace(evidence=objectives). Use the same frozen index and
    aligned objectives for paired reader controls. Report combined losses
    separately from answer-only loss. The default has no pointer objective.
    """
    bank: tuple[Tensor, Tensor, int] | None
    cases: Sequence[tuple[Tensor, Tensor]]
    evidence: Sequence[Callable] | None = None


def _evidence_kwargs(batch, i):
    if batch.evidence is None:
        return {}
    if len(batch.evidence) != len(batch.cases) or not callable(batch.evidence[i]):
        raise ValueError("expected one evidence objective per question")
    return {"evidence": batch.evidence[i]}


def _question_suffix(question):
    if not isinstance(question, str) or not question.strip() or _CHAT_CONTROL_RE.search(question):
        raise ValueError("expected a nonempty question without chat controls")
    return f"Question: {question.strip()}\n{CHAT_QUERY_TAIL}"


def _writer_windows(ids, sink_len, capacity):
    """Partition a canonical token stream, repeating only the chat header."""
    if capacity <= sink_len or ids.shape[1] <= sink_len:
        raise ValueError("writer needs room for corpus tokens after the header")
    header = ids[:, :sink_len]
    for start in range(sink_len, ids.shape[1], capacity - sink_len):
        yield torch.cat((header, ids[:, start:start + capacity - sink_len]), dim=1)


def _document_lengths(reader, documents, ids):
    """Accept document cuts only if they reconstruct this exact canonical stream."""
    frames = [serialize_exact_prefix_units([doc]) for doc in documents]
    rows = reader.tokenizer(frames, add_special_tokens=False, truncation=False)["input_ids"]
    cursor = reader.sink_len
    if len(rows) != len(frames):
        raise ValueError("missing document token rows")
    for row in rows:
        if not row or ids[0, cursor:cursor + len(row)].tolist() != row:
            raise ValueError("document boundary token mismatch")
        cursor += len(row)
    if cursor != ids.shape[1]:
        raise ValueError("incomplete document token coverage")
    return tuple(map(len, rows))


def _document_groups(lengths, room):
    """Yield (document count, token count) for consecutive greedy groups."""
    if room < 1:
        raise ValueError("writer needs room for corpus tokens after the header")
    count = used = 0
    for size in lengths:
        if count and used + size > room:
            yield count, used
            count = used = 0
        count += 1
        used += size
    if count:
        yield count, used


def _packed_windows(reader, ids, documents, capacity):
    """Keep framed documents whole where possible. Split oversized ones in isolation."""
    lengths = _document_lengths(reader, documents, ids)
    header = reader.sink_len
    cursor = header
    for _, size in _document_groups(lengths, capacity - header):
        for start in range(cursor, cursor + size, capacity - header):
            end = min(start + capacity - header, cursor + size)
            yield torch.cat((ids[:, :header], ids[:, start:end]), dim=1)
        cursor += size


def prepare_world_batch(reader: NativeKvReader, documents: Sequence[str],
                        examples: Sequence[tuple[str, str]], *, eos_id: int,
                        max_total_tokens: int, raw: bool = False) -> WorldBatch:
    """Offline only: verify prompt parity and prefill once unless using raw text.

    Supply authorized, sanitized documents and (exact generation suffix, answer
    text without EOS) pairs. Match the tokenizer settings of generate_from_bank.
    Full-text tokenization here checks boundaries, never runs the donor per case.
    Empty examples are allowed for intervening unlabeled writes; world_gradients
    requires the final world to have questions. Only query-independent document
    IDs enter the shared cache. Reserve any
    extra room needed for writer seeds or free generation separately. For the
    raw baseline keep the verified full prompt IDs and skip cache construction.
    """
    if not documents or eos_id not in reader.stop_ids:
        raise ValueError("expected documents and a configured stop ID")
    prefix = reader.strict_exact_prefix_ids(documents, max_total_tokens=max_total_tokens)
    base = reader.sink_prefix + serialize_exact_prefix_units(documents)
    cases = _aligned_cases(reader, examples, base, prefix, eos_id, max_total_tokens, raw)
    bank = None if raw else reader._prefill_cpu_ids(prefix)
    return WorldBatch(bank, [(q.to(reader.device), y.to(reader.device)) for q, y in cases])


def prepare_evidence_batches(reader: NativeKvReader, documents: Sequence[str],
                             examples: Sequence[tuple[str, str]], evidence: EvidencePlan, *,
                             eos_id: int, max_total_tokens: int) -> tuple[WorldBatch, WorldBatch]:
    """Build paired (full text, exact prefix) batches for optional evidence training.

    Use plain (question, answer) pairs as in recurrent_gradients. Both arms
    receive identical frozen span objectives from one query-blind prefill.
    The full-text arm replays the corpus and has no KV bank. It still uses
    the corpus table for supervision. Keep prepare_world_batch for plain
    answer-only baselines. Reserve room for writer seeds separately.
    """
    if (reader.sink_prefix != CHAT_SINK_PREFIX or not examples or not documents
            or isinstance(documents, str) or eos_id not in reader.stop_ids
            or torch.is_inference_mode_enabled()):
        raise ValueError("expected chat documents, labeled examples and a stop ID outside inference mode")
    docs = tuple(documents)
    pairs = [(_question_suffix(q), a) for q, a in examples]
    prefix = reader.strict_exact_prefix_ids(docs, max_total_tokens=max_total_tokens)
    cases = _aligned_cases(reader, pairs, reader.sink_prefix + serialize_exact_prefix_units(docs),
                           prefix, eos_id, max_total_tokens, raw=True)
    builder, labels = evidence.prepare(reader, prefix, docs, [q for q, _ in examples])
    bank = reader._prefill_cpu_ids(prefix)
    with torch.no_grad():
        builder.append(bank)
        objectives = _finish_evidence(builder, labels, evidence, [q for q, _ in examples])
    raw = [(prompt.to(reader.device), y.to(reader.device)) for prompt, y in cases]
    cached = [(prompt[:, prefix.shape[1]:].clone(), y.clone()) for prompt, y in raw]
    return WorldBatch(None, raw, objectives), WorldBatch(bank, cached, objectives)


def _finish_evidence(builder, labels, plan, questions):
    index = builder.finish()
    return tuple(index.supervise(pos, negatives=neg, temperature=plan.temperature, weight=plan.weight,
                                 preferred=(plan.preferred or {}).get(q), read_limit=(plan.read_limits or {}).get(q))
                 for q, (pos, neg) in zip(questions, labels, strict=True))


def _aligned_cases(reader, examples, base, prefix, eos_id, max_total_tokens, raw):
    cases = []

    def ids(text, special):
        return reader.tokenizer(text, add_special_tokens=special, truncation=False,
                                return_tensors="pt")["input_ids"]

    for index, (suffix, answer) in enumerate(examples):
        query = ids(suffix, False)
        prompt = ids(base + suffix, True)
        if not query.numel() or not torch.equal(torch.cat((prefix, query), dim=1), prompt):
            raise ValueError(f"case {index}: corpus/query token boundary mismatch")
        full = ids(base + suffix + answer, True)
        if not torch.equal(full[:, :prompt.shape[1]], prompt):
            raise ValueError(f"case {index}: query/answer token boundary mismatch")
        target = full[:, prompt.shape[1]:].clone()
        if not target.numel() or any(t in reader.stop_ids for t in target[0].tolist()):
            raise ValueError(f"case {index}: expected answer text without stop IDs")
        target = torch.cat((target, target.new_tensor([[eos_id]])), dim=1)
        reader._check_seq_limit(prompt.shape[1] + 2 + target.shape[1], max_total_tokens)
        cases.append((prompt if raw else query, target))
    return cases


def recurrent_gradients(reader: NativeKvReader, gated: GatedLatentReader, params: NativeWorldParameters,
                        documents: Sequence[str], examples: Sequence[tuple[str, str]], *,
                        eos_id: int, max_total_tokens: int, max_corpus_tokens: int,
                        pack_documents: bool = False, replay_bytes: int = 0, replay_cost: dict | None = None,
                        evidence: Sequence[Callable] | EvidencePlan | None = None) -> float:
    """Accumulate mean answer gradients for NativeSession's slot-only path.

    Supply authorized sanitized documents and plain (question, answer) pairs.
    Frozen donor, active additive gates, all modules in deterministic eval mode.
    Each checkpoint replays its own prefill and write during backward. Keep CPU
    token windows and slot boundaries, without retaining every donor bank.
    No truncation of gradients across windows. Never change weights or inputs
    during replay. Caller clears gradients before use and on any failure.
    Optional evidence is one ValueIndex.supervise(...) per example from the
    same frozen window prefills, or an EvidencePlan to pool those windows
    directly on the first pass. Never attach targets to the writer itself.
    Match NativeSession's pack_documents option at training and serving time.
    Optionally retain CPU banks as in MatchedWorldFit.recurrent_step.
    Pass an empty replay_cost dict to record actual prefill and reuse counts.
    """
    if replay_cost is not None and (not isinstance(replay_cost, dict) or replay_cost):
        raise ValueError("expected an empty replay cost dictionary")
    banks = _ReplayBanks(replay_bytes)
    if replay_bytes and torch.device(reader.device).type != "cpu":
        raise ValueError("replay retention requires a CPU reader")
    try:
        batch, state, _ = _recurrent_world(
            reader, gated, params, documents, examples, eos_id=eos_id, max_total_tokens=max_total_tokens,
            max_corpus_tokens=max_corpus_tokens, pack_documents=pack_documents, evidence=evidence,
            banks=banks if replay_bytes or replay_cost is not None else None)
        loss = _backward_answers(reader, gated, [batch], [state], params.transition)[0]
        if replay_cost is not None:
            replay_cost.update(banks.cost)
        return loss
    finally:
        banks.saved.clear()


class _PointerBatch(NamedTuple):
    """Separate from WorldBatch so a missing answer cannot silently change the task."""
    cases: Sequence[tuple[Tensor, None]]
    evidence: Sequence[Callable]
    bank: None = None


def _case_loss(reader, gated, batch, i, slots, transition):
    query, targets = batch.cases[i]
    if isinstance(batch, _PointerBatch):
        memory = None if slots is None else gated.prepare_memory(LatentMemoryInput(global_slots=slots))
        checks = []
        out, length, _ = _query_forward(
            reader, None, query, partial(gated.trunk_forward, memory=memory),
            pos_base=0, latent_steps=2, update="feedback", transition=transition, _pointer_checks=checks)
        if len(checks) != 2:
            raise RuntimeError("expected two checked pointer feedback steps")
        return batch.evidence[i](out.past_key_values, reader.n_layers, length, _feedback_ok=checks[0] & checks[1])
    return answer_loss(reader, gated, batch.bank, slots, query, targets, transition,
                       **_evidence_kwargs(batch, i)).loss


def _pointer_cases(reader, questions, max_total_tokens):
    cases = []
    for q in questions:
        prompt = CHAT_SINK_PREFIX + _question_suffix(q)
        query = reader.tokenizer(prompt, add_special_tokens=True, truncation=False,
                                 return_tensors="pt")["input_ids"]
        reader._check_seq_limit(query.shape[1] + 2, max_total_tokens)
        cases.append((query.to(reader.device), None))
    return cases


def _check_binding_targets(targets, rows, cols):
    """Each endpoint alone must give the same uniform distribution over answers."""
    from collections import Counter

    for cells in zip(*targets, strict=True):
        pool = cells[0][0] | cells[0][1]
        choices = {pos for pos, _ in cells}
        if (len(choices) < 2 or any(pos | neg != pool for pos, neg in cells)
                or any(a < b for a in choices for b in choices)):
            raise ValueError("expected crossed evidence targets with the same judged pool")
        lines = [cells[i * cols:(i + 1) * cols] for i in range(rows)]
        for line in (*lines, *zip(*lines, strict=True)):
            counts = Counter(pos for pos, _ in line)
            if counts.keys() != choices or len(set(counts.values())) != 1:
                raise ValueError("crossed evidence targets must balance within each row and column")


def _binding_graph(reader, gated, params, worlds, limit, corpus_limit, grid, *, evaluate=False, banks=None,
                   assignment_only=False):
    """Share immutable prefill work across independent endpoint permutations."""
    from torch.utils.checkpoint import checkpoint

    if (not isinstance(grid, tuple) or len(grid) != 2 or any(type(n) is not int or n < 2 for n in grid)
            or len(worlds) != math.prod(grid) or reader.sink_prefix != CHAT_SINK_PREFIX
            or any(not isinstance(plan, EvidencePlan) or plan.preferred or plan.read_limits for _, plan in worlds)):
        raise ValueError("expected a complete row-major grid of chat worlds")
    rows, cols = grid
    if type(limit) is not int or limit < 1:
        raise ValueError("expected a positive context limit")
    base = worlds[0][1]
    questions = tuple(base.labels)
    if not questions or type(base.weight) not in (int, float) or not math.isfinite(base.weight) or base.weight <= 0:
        raise ValueError("expected labeled questions with positive weight")
    cases = _pointer_cases(reader, questions, limit)
    endpoints, targets = {}, []
    reference = None
    for n, (docs, plan) in enumerate(worlds):
        if (tuple(plan.labels) != questions or tuple(plan.names) != tuple(base.names)
                or tuple(plan.pointers) != tuple(base.pointers)
                or (plan.temperature, plan.weight) != (base.temperature, base.weight)):
            raise ValueError("expected identical prompts, pointer table and loss settings")
        ids, offsets = reader._framed_cpu_ids(docs, max_total_tokens=corpus_limit, with_offsets=True)
        windows = list(_writer_windows(ids, reader.sink_len, limit - params.seeds.shape[1]))
        if len(windows) < 3:
            raise ValueError("need two endpoints and invariant interior windows")
        coverage = (windows[0].shape[1], ids.shape[1] - windows[-1].shape[1] + reader.sink_len)
        candidate, labels = plan.prepare(reader, ids, docs, questions, offsets=offsets, coverage=coverage)
        targets.append(labels)
        if reference is None:
            reference, builder = windows, candidate
            for window in windows:
                reader._check_seq_limit(window.shape[1] + params.seeds.shape[1], limit)
            if len(builder.spans) != len(plan.pointers):
                raise ValueError("all candidate spans must lie inside invariant windows")
        elif (candidate.spans != builder.spans or len(reference) != len(windows)
              or windows[-1].shape != reference[-1].shape
              or any(not torch.equal(a, b) for a, b in zip(reference[1:-1], windows[1:-1]))):
            raise ValueError("interior tokens, alignment or layout changed")
        for key, window in (((0, n // cols), windows[0]), ((1, n % cols), windows[-1])):
            if not torch.equal(endpoints.setdefault(key, window), window):
                raise ValueError("endpoint depends on the opposite intervention")
    for side, size in enumerate(grid):
        if len({endpoints[side, i].numpy().tobytes() for i in range(size)}) != size:
            raise ValueError("each endpoint intervention must change tokens")
    _check_binding_targets(targets, rows, cols)
    if assignment_only:
        targets = _assignment_targets(targets)
    if evaluate and any(len(pos) != 1 for labels in targets for pos, _ in labels):
        raise ValueError("top-one binding evaluation requires one target pointer per question")

    replay = False

    def write(key, window, seeds, *priors):
        bank = reader._prefill_cpu_ids(window) if banks is None else banks.get(reader, window, key, replay)
        if builder is not None:
            with torch.no_grad():
                builder.append(bank)
        return tuple(write_world(reader, gated, bank, seeds, params.project, prior=p) for p in priors)

    # Build the table once, skipping both endpoint windows. Disable pooling
    # before backward recomputation, which visits windows in reverse.
    interior = builder
    builder = None

    def fork(key, window, *priors):
        if evaluate:
            return write(key, window, params.seeds, *priors)
        return checkpoint(write, key, window, params.seeds, *priors, use_reentrant=False)

    # One bank per fork, shared across its priors. The checkpoint receives
    # the exact key so reverse replay cannot mix equal-length interventions.
    states = [fork(("first", i), endpoints[0, i], None)[0] for i in range(rows)]
    builder = interior
    for i, window in enumerate(reference[1:-1]):
        states = fork(("interior", i), window, *states)
    builder = None
    table = interior.finish()
    columns = [fork(("last", j), endpoints[1, j], *states) for j in range(cols)]
    replay = True
    roots = [columns[j][i] for i in range(rows) for j in range(cols)]
    return cases, table, targets, roots, len(reference)


def _assignment_targets(targets):
    """Limit supervision to destinations that really exchange roles across worlds.

    The balanced grid has already established identical judged pools within
    each question. No positives from unrelated questions enter the loss.
    """
    if any(len(pos) != 1 for labels in targets for pos, _ in labels):
        raise ValueError("assignment-only fitting requires one target pointer per question")
    choices = [frozenset().union(*(pos for pos, _ in cells)) for cells in zip(*targets, strict=True)]
    return [[(pos, neg & pool) for (pos, neg), pool in zip(labels, choices, strict=True)] for labels in targets]


def _binding_worlds(reader, gated, params, worlds, limit, corpus_limit, grid, *, banks=None, assignment_only=False):
    cases, table, targets, roots, windows = _binding_graph(
        reader, gated, params, worlds, limit, corpus_limit, grid, banks=banks, assignment_only=assignment_only)
    base = worlds[0][1]
    rows, cols = grid
    batches = [_PointerBatch(cases, tuple(table.supervise(pos, negatives=neg, temperature=base.temperature,
                                                          weight=base.weight) for pos, neg in labels))
               for labels in targets]
    return batches, roots, rows * (windows - 1 + cols)


class _ReplayBanks:
    """Retain whole immutable CPU prefills for one backward pass only."""

    def __init__(self, limit):
        if type(limit) is not int or limit < 0:
            raise ValueError("expected a nonnegative CPU replay byte limit")
        self.limit = limit
        self.saved = {}
        self.cost = dict(retained_bytes=0, reused_windows=0, reused_tokens=0, prefill_tokens=0)

    def get(self, reader, window, index, replay):
        if replay and index in self.saved:
            bank = self.saved.pop(index)
            self.cost["reused_windows"] += 1
            self.cost["reused_tokens"] += bank[2]
            return bank
        bank = reader._prefill_cpu_ids(window)
        self.cost["prefill_tokens"] += bank[2]
        if not replay and self.limit:
            k, v, _ = bank
            if any(t.device.type != "cpu" or t.requires_grad for t in (k, v)):
                raise ValueError("replay retention requires frozen CPU banks")
            # Charge backing storage, including any bytes outside a tensor view.
            size = sum(t.untyped_storage().nbytes() for t in (k, v))
            if size <= self.limit - self.cost["retained_bytes"]:
                self.saved[index] = bank
                self.cost["retained_bytes"] += size
        return bank


def _recurrent_world(reader, gated, params, documents, examples, *, eos_id, max_total_tokens,
                     max_corpus_tokens, pack_documents, evidence, pointer_only=False, banks=None):
    """Build one query-blind state and one shared set of prefix-free training cases."""
    from torch.utils.checkpoint import checkpoint

    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise RuntimeError("recurrent training requires gradients")
    if (reader.model.training or gated.training or params.training or gated.gates_all_zero()
            or reader.sink_prefix != CHAT_SINK_PREFIX):
        raise ValueError("expected eval mode, active gates and chat header")
    _prefix_length(reader, gated, None)
    if type(pack_documents) is not bool:
        raise ValueError("pack_documents must be boolean")
    if not pointer_only and eos_id not in reader.stop_ids:
        raise ValueError("expected a configured stop ID")
    if (not documents or isinstance(documents, str) or not examples
            or type(max_total_tokens) is not int or max_total_tokens < 1):
        raise ValueError("expected documents, questions and positive context limit")
    if isinstance(evidence, EvidencePlan):
        ids, offsets = reader._framed_cpu_ids(tuple(documents), max_total_tokens=max_corpus_tokens,
                                              with_offsets=True)
    else:
        ids = reader._framed_cpu_ids(tuple(documents), max_total_tokens=max_corpus_tokens)
    if pointer_only:
        questions = tuple(examples)
        cases = _pointer_cases(reader, questions, max_total_tokens)
    else:
        questions = [q for q, _ in examples]
        pairs = [(_question_suffix(q), a) for q, a in examples]
        cases = _aligned_cases(reader, pairs, CHAT_SINK_PREFIX, ids[:, :reader.sink_len],
                               eos_id, max_total_tokens, raw=True)
    seeds = params.seeds
    builder = None
    if isinstance(evidence, EvidencePlan):
        builder, labels = evidence.prepare(reader, ids, documents, questions, offsets=offsets)
        del offsets

    replay = False

    def write(window, prior, seed_input, index):
        bank = reader._prefill_cpu_ids(window) if banks is None else banks.get(reader, window, index, replay)
        if builder is not None:
            with torch.no_grad():
                builder.append(bank)
        return write_world(reader, gated, bank, seed_input, params.project, prior=prior)

    state = None
    capacity = max_total_tokens - seeds.shape[1]
    windows = (_packed_windows(reader, ids, documents, capacity) if pack_documents
               else _writer_windows(ids, reader.sink_len, capacity))
    writes = 0
    for window in windows:
        reader._check_seq_limit(window.shape[1] + seeds.shape[1], max_total_tokens)
        state = checkpoint(write, window, state, seeds, writes, use_reentrant=False)
        writes += 1
    replay = True
    if builder is not None:
        evidence = _finish_evidence(builder, labels, evidence, questions)
        # Backward replays write() in reverse. Never append replayed windows.
        builder = None
    if pointer_only:
        return _PointerBatch(cases, evidence), state, writes
    batch = WorldBatch(None, [(q.to(reader.device), y.to(reader.device)) for q, y in cases], evidence)
    return batch, state, writes


def reader_gradients(reader: NativeKvReader, gated: GatedLatentReader,
                     worlds: Sequence[WorldBatch | _PointerBatch], transition: Callable[[Tensor], Tensor]) -> tuple[float, ...]:
    """Train a separate two-step transition with full prompts or exact C, without G.

    Supply the same labeled worlds as world_gradients, omitting unlabeled edits.
    For identical frozen donors, qualify raw/cache parity first, then fit one
    cached baseline and score both modes with its frozen transition. Only optimize
    the transition. Caller resets and validates gradients and discards failures.
    """
    if not worlds or any(not batch.cases for batch in worlds):
        raise ValueError("expected labeled worlds for the reader baseline")
    if len({batch.bank is None for batch in worlds}) != 1:
        raise ValueError("do not mix raw and cached baseline worlds")
    means = []
    for batch in worlds:
        total = batch.cases[0][0].new_zeros((), dtype=torch.float32)
        for i in range(len(batch.cases)):
            loss = _case_loss(reader, gated, batch, i, None, transition)
            total.add_(loss.detach())
            (loss / (len(worlds) * len(batch.cases))).backward()
            del loss
        means.append(total / len(batch.cases))
    if not all(torch.isfinite(mean) for mean in means):
        raise FloatingPointError("nonfinite reader baseline loss")
    return tuple(float(mean) for mean in means)


class MatchedWorldFit:
    """Fit a private writer and an independent reader-only control.

    Construct once on a frozen eval donor with active additive adapters.
    Supply a factory returning a fresh optimizer for each parameter list.
    Use separate fits for exact-prefix and recurrent experiments.
    The control starts at a copy of the same transition. After raw/cache
    parity is qualified, fit it once and pass fit.control to both modes of
    generate_reader_baselines. Use the original params and gated for serving.

    Caller owns authorization, parity checks, budgets, checkpoints and any
    scheduling. Never share the training reader with a live session. If an
    optimizer raises after updates begin, discard both arms or restore both
    checkpoints. Optimizer steps are not transactional.
    """

    def __init__(self, reader, gated, params, optimizer_factory):
        self.reader, self.gated, self.params = reader, gated, params
        self.control = deepcopy(params.transition)
        self._check()
        joint = tuple(p for module in (params, gated.adapters) for p in module.parameters() if p.requires_grad)
        baseline = tuple(p for p in self.control.parameters() if p.requires_grad)
        if not joint or not baseline or len(set(joint + baseline)) != len(joint) + len(baseline):
            raise ValueError("expected disjoint writer and control parameters")
        self.joint_optimizer = optimizer_factory(joint)
        self.control_optimizer = optimizer_factory(baseline)
        self._arms = ((self.joint_optimizer, joint), (self.control_optimizer, baseline))

    def _check(self):
        _prefix_length(self.reader, self.gated, None)
        if (not torch.is_grad_enabled() or torch.is_inference_mode_enabled()
                or self.reader.model.training or self.gated.training or self.params.training
                or self.control.training or self.gated.gates_all_zero()
                or any(p.requires_grad for p in self.reader.model.parameters())):
            raise ValueError("expected frozen eval donor and active eval writer")

    def step(self, world: WorldBatch, *, revision: Sequence[WorldBatch] = (),
             max_grad_norm: float | None = None) -> dict:
        """Consume one bounded chronological trajectory. Unlabeled writes reach only G.

        Both losses weight labeled states equally, then questions within state.
        Validate both gradients before either update. Return pre-update losses
        and pre-clipping norms. Optional pointer supervision contributes to both.
        """
        revisions = tuple(revision)
        trajectory = (world, *revisions)
        if not trajectory[-1].cases or any(b.bank is None for b in trajectory):
            raise ValueError("expected cached worlds ending in a labeled state")
        def prepare():
            p = self.params
            joint = partial(world_gradients, self.reader, self.gated, world, p.seeds, p.project,
                            p.transition, revision=revisions)
            return [b for b in trajectory if b.cases], joint, len(trajectory)

        return self._paired_step(prepare, max_grad_norm)

    def recurrent_step(self, documents: Sequence[str], examples: Sequence[tuple[str, str]], *,
                       eos_id: int, max_total_tokens: int, max_corpus_tokens: int,
                       pack_documents: bool = False, evidence: EvidencePlan | None = None,
                       max_grad_norm: float | None = None, replay_bytes: int = 0) -> dict:
        """Fit slot-only memory against a separately trained prefix-free transition.

        Both see identical question/answer tensors and, with an EvidencePlan,
        score the same frozen corpus table. Only the joint arm sees the final
        recurrent state. Count forward windows once, excluding backward replay.
        This control complements the same-transition memory-off ablation.
        On CPU replay_bytes optionally retains complete frozen banks for
        backward. The cap excludes active windows, forks and allocator overhead.
        """
        if evidence is not None and not isinstance(evidence, EvidencePlan):
            raise ValueError("expected a shared EvidencePlan")
        return self._fit_windows(documents, examples, eos_id, max_total_tokens, max_corpus_tokens,
                                 pack_documents, evidence, max_grad_norm, replay_bytes, pointer_only=False)

    def pointer_step(self, documents: Sequence[str], evidence: EvidencePlan, *,
                     max_total_tokens: int, max_corpus_tokens: int, pack_documents: bool = False,
                     max_grad_norm: float | None = None, replay_bytes: int = 0) -> dict:
        """Fit a retrieval-only writer and independent control from labeled pointers.

        Use a fresh fit. Every question in evidence.labels contributes once.
        Run the same two private updates as NativeSession.rank, without answer
        text, EOS targets or vocabulary projection. Evaluate with rank/lookup.
        This experiment cannot qualify an answer generator.
        Optional CPU replay_bytes has the same meaning as in recurrent_step.
        """
        if (not isinstance(evidence, EvidencePlan) or not evidence.labels
                or type(evidence.weight) not in (float, int) or not math.isfinite(evidence.weight)
                or evidence.weight <= 0):
            raise ValueError("expected a nonempty EvidencePlan with positive weight")
        return self._fit_windows(documents, tuple(evidence.labels), None, max_total_tokens, max_corpus_tokens,
                                 pack_documents, evidence, max_grad_norm, replay_bytes, pointer_only=True)

    def binding_step(self, worlds: Sequence[tuple[Sequence[str], EvidencePlan]], *,
                     max_total_tokens: int, max_corpus_tokens: int, max_grad_norm=None,
                     grid: tuple[int, int] = (2, 2), replay_bytes: int = 0, assignment_only: bool = False) -> dict:
        """Train on authorized counterfactual corpora, never on crossover probes.

        Supply worlds in row-major order. Rows change the first window and
        columns change the last. Hold prompts, interior candidates and judged
        pools fixed. For each question all alternative required sets must be
        equally frequent in each row and each column. The default gives the
        binary crossover. For grid=(3, 6), rows can select one of three keys
        and columns permute three destinations in all six possible ways.
        The prefix-free control sees identical inputs across versions.
        Optional replay_bytes retains frozen CPU banks for checkpoint
        backward within this step only, once per distinct endpoint or
        shared interior window. Zero retains none.

        For a separate fit, assignment_only=True ranks each target against
        just the other destinations assigned to that question across the
        balanced grid. Both arms keep the full centered table. Evaluate
        against every pointer with check_binding_transfer. Loss scales
        differ from full-pool fitting and cannot be compared directly.
        """
        if type(assignment_only) is not bool:
            raise ValueError("assignment_only must be boolean")
        banks = _ReplayBanks(replay_bytes)
        if replay_bytes and torch.device(self.reader.device).type != "cpu":
            raise ValueError("replay retention requires a CPU reader")

        def prepare():
            batches, roots, writes = _binding_worlds(
                self.reader, self.gated, self.params, worlds, max_total_tokens, max_corpus_tokens, grid,
                banks=banks, assignment_only=assignment_only)
            joint = partial(_backward_answers, self.reader, self.gated, batches, roots, self.params.transition)
            return batches, joint, writes

        try:
            result = self._paired_step(prepare, max_grad_norm)
        finally:
            banks.saved.clear()
        return dict(result, objective="assignment_only" if assignment_only else "pointer_binding",
                    writer_prefill=banks.cost)

    def _fit_windows(self, documents, examples, eos_id, max_total_tokens, max_corpus_tokens,
                     pack_documents, evidence, max_grad_norm, replay_bytes, *, pointer_only):
        banks = _ReplayBanks(replay_bytes)
        if replay_bytes and torch.device(self.reader.device).type != "cpu":
            raise ValueError("replay retention requires a CPU reader")

        def prepare():
            batch, state, writes = _recurrent_world(
                self.reader, self.gated, self.params, documents, examples, eos_id=eos_id,
                max_total_tokens=max_total_tokens, max_corpus_tokens=max_corpus_tokens,
                pack_documents=pack_documents, evidence=evidence, pointer_only=pointer_only, banks=banks)
            joint = partial(_backward_answers, self.reader, self.gated, [batch], [state], self.params.transition)
            return [batch], joint, writes

        try:
            result = self._paired_step(prepare, max_grad_norm)
        finally:
            banks.saved.clear()
        result["writer_prefill"] = banks.cost
        if pointer_only:
            result["objective"] = "pointer_only"
        return result

    def _paired_step(self, prepare, max_grad_norm):
        self._check()
        if max_grad_norm is not None and (type(max_grad_norm) not in (float, int)
                                         or not math.isfinite(max_grad_norm) or max_grad_norm <= 0):
            raise ValueError("expected a finite positive clipping threshold")
        for optimizer, expected in self._arms:
            actual = [p for group in optimizer.param_groups for p in group["params"]]
            if len(actual) != len(expected) or set(actual) != set(expected) or not all(p.requires_grad for p in expected):
                raise ValueError("optimizer must own exactly one arm")
            if any(p.grad is not None for p in expected):
                raise ValueError("refusing to overwrite outstanding gradients")
        try:
            labeled, backward_joint, writes = prepare()
            control = reader_gradients(self.reader, self.gated, labeled, self.control)
            if any(p.grad is not None for p in self._arms[0][1]):
                raise RuntimeError("reader-only control touched writer gradients")
            joint = backward_joint()
            norms = []
            for _, tensors in self._arms:
                if any(t.grad is None for t in tensors):
                    raise RuntimeError("missing trainable gradient")
                norm = torch.nn.utils.clip_grad_norm_(
                    tensors, math.inf if max_grad_norm is None else max_grad_norm, error_if_nonfinite=True)
                norms.append(float(norm))
            for optimizer, _ in self._arms:
                optimizer.step()
            return dict(questions=sum(len(b.cases) for b in labeled), writes=writes,
                        joint_losses=joint, control_losses=control,
                        joint_grad_norm=norms[0], control_grad_norm=norms[1])
        finally:
            for _, tensors in self._arms:
                for tensor in tensors:
                    tensor.grad = None


def check_reader_parity(reader: NativeKvReader, gated: GatedLatentReader,
                        raw: WorldBatch, cached: WorldBatch, transition: torch.nn.Module, *,
                        logits_tol: tuple[float, float], grad_tol: tuple[float, float],
                        pointer_check: tuple[int, float, float] | None = None) -> dict:
    """Compare each cached case to full replay without accumulating parameter grads.

    Supply preregistered (atol, rtol) pairs. The caller must bind both batches
    to the same canonical source. This checks suffix, labels and prefix length,
    not the provenance of the KV bytes. Use deterministic evaluation with
    autograd enabled. Only one donor graph is live at a time.
    With prepare_evidence_batches, pass pointer_check=(k, atol, rtol) to
    compare every pre-answer score and require identical ordered top k
    pointers, including abstentions. No additional donor call is made.
    """
    if gated.training or reader.model.training or transition.training:
        raise ValueError("parity requires eval mode")
    if raw.bank is not None or cached.bank is None or not raw.cases or len(raw.cases) != len(cached.cases):
        raise ValueError("expected paired full replay and cached cases")
    if raw.evidence is not None or cached.evidence is not None:
        if (raw.evidence is None or cached.evidence is None
                or len(raw.evidence) != len(raw.cases) or len(cached.evidence) != len(cached.cases)
                or any(a is not b for a, b in zip(raw.evidence, cached.evidence))):
            raise ValueError("expected identical evidence objectives for paired questions")
    params = {"transition." + k: p for k, p in transition.named_parameters() if p.requires_grad}
    if not params:
        raise ValueError("expected a differentiable transition")
    prefix_len = _prefix_length(reader, gated, cached.bank)
    for (prompt, labels), (suffix, target) in zip(raw.cases, cached.cases):
        if (prompt.shape[1] != prefix_len + suffix.shape[1]
                or not torch.equal(prompt[:, prefix_len:], suffix) or not torch.equal(labels, target)):
            raise ValueError("raw/cache input mismatch")

    return _compare_answer_passes(reader, gated, raw, cached, transition, params,
                                  logits_tol, grad_tol, slots=None, pointer_check=pointer_check)


def check_answer_parity(reader: NativeKvReader, gated: GatedLatentReader,
                        cached: WorldBatch, slots: Tensor, transition: torch.nn.Module, *,
                        logits_tol: tuple[float, float], grad_tol: tuple[float, float],
                        pointer_check: tuple[int, float, float] | None = None) -> dict:
    """Check chunked answer training against serial teacher forcing on identical IDs.

    Rebuild private caches from C for both paths. Compare logits through the
    supervised EOS and gradients into G, T and all trainable reader adapters.
    Test a private G leaf at the supplied precision, independent of writer history.
    This does not test greedy generation, stop handling or writer gradients.
    Optional pointer_check=(k, atol, rtol) works as in check_reader_parity.
    """
    if gated.training or reader.model.training or transition.training:
        raise ValueError("parity requires eval mode")
    if not cached.cases or not _prefix_length(reader, gated, cached.bank):
        raise ValueError("expected labeled cached cases")
    if not any(target.shape[1] > 1 for _, target in cached.cases):
        raise ValueError("serial parity requires an answer before EOS")
    params = {"transition." + k: p for k, p in transition.named_parameters() if p.requires_grad}
    if not params:
        raise ValueError("expected a differentiable transition")
    params.update({"adapter." + k: p for k, p in gated.adapters.named_parameters() if p.requires_grad})
    leaf = slots.detach().clone().requires_grad_(True)
    params["slots"] = leaf
    return _compare_answer_passes(reader, gated, cached, cached, transition, params,
                                  logits_tol, grad_tol, slots=leaf, pointer_check=pointer_check)


def _compare_answer_passes(reader, gated, reference, candidate, transition, params,
                           logits_tol, grad_tol, *, slots, pointer_check=None):
    if pointer_check is not None:
        k, score_atol, score_rtol = pointer_check
        if (type(k) is not int or k < 1 or reference.evidence is None
                or any(type(t) not in (int, float) or not math.isfinite(t) or t < 0
                       for t in (score_atol, score_rtol))):
            raise ValueError("pointer parity requires evidence, positive k and finite nonnegative tolerances")

    def run(batch, case, serial, i):
        options = _evidence_kwargs(batch, i)
        read = None
        if pointer_check is not None:
            def capture(index, scores):
                nonlocal read
                ranked, _ = index._rank_scores(scores, k)
                read = ranked, scores.cpu()
            options["evidence"] = partial(options["evidence"], _capture=capture)
        result = answer_loss(reader, gated, batch.bank, slots, *case, transition, serial=serial,
                             **options)
        grads = torch.autograd.grad(result.loss, tuple(params.values()))
        return (result.logits.detach().cpu(), *(g.detach().cpu() for g in grads)), read

    maxima = {}
    signals = {"transition": [False, False]}
    if slots is not None:
        signals["slots"] = [False, False]
    names = ["logits", *("gradient." + name for name in params)]
    abstentions = 0
    for i, (left, right) in enumerate(zip(reference.cases, candidate.cases, strict=True)):
        expected, reference_read = run(reference, left, slots is not None, i)
        actual, candidate_read = run(candidate, right, False, i)
        if pointer_check is not None:
            if reference_read is None or candidate_read is None:
                raise RuntimeError("missing pointer readout from evidence objective")
            ref_rank, ref_scores = reference_read
            rank, scores = candidate_read
            if rank != ref_rank:
                raise AssertionError(f"case {i}: ordered pointer mismatch")
            abstentions += int(not rank)
            torch.testing.assert_close(scores, ref_scores, atol=score_atol, rtol=score_rtol,
                                       msg=lambda msg: f"case {i}: pointer scores: {msg}")
            maxima["pointer_scores"] = max(maxima.get("pointer_scores", 0.),
                                           (scores - ref_scores).abs().max().item())
        for name, x, ref in zip(names, actual, expected, strict=True):
            if not torch.isfinite(x).all() or not torch.isfinite(ref).all():
                raise FloatingPointError(f"case {i}: nonfinite {name}")
            atol, rtol = logits_tol if name == "logits" else grad_tol
            torch.testing.assert_close(x, ref, atol=atol, rtol=rtol,
                                       msg=lambda msg: f"case {i}: {name}: {msg}")
            if name != "logits" and not name.startswith("gradient.adapter."):
                group = "slots" if name == "gradient.slots" else "transition"
                signals[group][0] |= bool(torch.any(ref))
                signals[group][1] |= bool(torch.any(x))
            maxima[name] = max(maxima.get(name, 0.), (x - ref).abs().max().item())
        del actual, expected
    for group, observed in signals.items():
        if not all(observed):
            raise RuntimeError(f"no {group} gradient in one or both modes")
    report = {"cases": len(reference.cases), "max_abs": maxima}
    if pointer_check is not None:
        report.update(rank_k=k, abstentions=abstentions)
    return report


def world_gradients(reader: NativeKvReader, gated: GatedLatentReader,
                    world: WorldBatch, seeds: Tensor, project: Callable[[Tensor], Tensor],
                    transition: Callable[[Tensor], Tensor], *,
                    revision: WorldBatch | Sequence[WorldBatch] | None = None,
                    reference_bank: tuple[Tensor, Tensor, int] | None = None) -> tuple[float, ...]:
    """Accumulate gradients of mean answer loss with one private question graph at a time.

    Write the initial state and each chronological revision before reading any
    questions. WorldBatch(bank, ()) allows intervening writes without labels.
    The last state must have questions. Weight labeled states equally and
    answers equally within each. Keep the full writer graph through every edit,
    so bound the sequence to available memory. Never cross a withdrawal.

    For an independently trained corpus-blind writer control, supply the same
    disjoint reference_bank on every call. Compile one differentiable constant
    from it per graph, without maintenance. Readers still get their own exact
    prefixes. Caller owns source separation and matching training budgets.

    Return mean losses in labeled-state order. Caller zeroes gradients before use, discards
    partial gradients on error, checks parameter gradients and owns the optimizer.
    """
    revisions = () if revision is None else (revision,) if isinstance(revision, WorldBatch) else tuple(revision)
    trajectory = (world, *revisions)
    if not trajectory[-1].cases:
        raise ValueError("the final world requires assigned questions")
    if any(batch.bank is None for batch in trajectory):
        raise ValueError("writer training requires exact corpus banks")
    batches = [batch for batch in trajectory if batch.cases]
    if reference_bank is not None:
        constant = write_world(reader, gated, reference_bank, seeds, project)
        roots = [constant] * len(batches)
    else:
        roots = []
        prior = None
        for batch in trajectory:
            prior = write_world(reader, gated, batch.bank, seeds, project, prior=prior)
            if batch.cases:
                roots.append(prior)
    return _backward_answers(reader, gated, batches, roots, transition)


def _backward_answers(reader, gated, batches, roots, transition):
    if not all(root.requires_grad for root in roots):
        raise ValueError("writer outputs must be differentiable")

    losses, gradients = [], []
    for batch, root in zip(batches, roots):
        slots = root.detach().requires_grad_(True)
        total = root.new_zeros((), dtype=torch.float32)
        grad = torch.zeros_like(root, dtype=torch.promote_types(root.dtype, torch.float32))
        for i in range(len(batch.cases)):
            loss = _case_loss(reader, gated, batch, i, slots, transition)
            total.add_(loss.detach())
            (loss / (len(batches) * len(batch.cases))).backward()
            if slots.grad is None:
                raise RuntimeError("answer loss is disconnected from shared slots")
            grad.add_(slots.grad)
            slots.grad = None
            del loss
        losses.append(total / len(batch.cases))
        gradients.append(grad.to(root.dtype))

    # Backpropagate jointly through all labeled roots, including any intervening
    # writes. Repeated roots in the reference arm accumulate into the same writer.
    if not all(torch.isfinite(t).all() for t in (*losses, *gradients)):
        raise FloatingPointError("nonfinite answer loss or slot gradient")
    torch.autograd.backward(roots, gradients)
    return tuple(float(loss) for loss in losses)
