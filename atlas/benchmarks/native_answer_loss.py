"""Private corpus writes and answer training for the exact-prefix reader in issue #6."""
from typing import Callable, NamedTuple, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from atlas.gated_reader import GatedLatentReader, LatentMemoryInput
from atlas.kv_reader import NativeKvReader, active_kv_mask_len, serialize_exact_prefix_units
from atlas.native_generate import generate_from_bank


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
                *, pause: bool = False, serial: bool = False) -> AnswerPass:
    """Score one unpadded answer, including its single final stop token.

    Supply boundary-aligned [1, length] IDs and an exact contiguous frozen donor
    bank (None for a raw prompt). The caller owns tokenization, source validity
    and selection of the training EOS. Pass private differentiable G slots, or
    None for G-off. For the matched pause control pass pause=True, transition=None.
    Each call forks its own prefix. No optimizer step or shared write occurs.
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
    rows = torch.cat((second, embed(targets[:, :-1])), dim=1)
    hidden = torch.cat([step(row) for row in rows.split(1, dim=1)], dim=1) if serial else step(rows)
    logits = reader.model.lm_head(hidden).float()
    return AnswerPass(F.cross_entropy(logits[0], targets[0]), logits, (first, second))


@torch.no_grad()
def generate_memory_controls(reader: NativeKvReader, gated: GatedLatentReader,
                             bank: tuple[Tensor, Tensor, int], prompts: dict[str, str], *,
                             version: str, matched: Tensor, swapped: Tensor,
                             transition: Callable[[Tensor], Tensor], max_new_tokens: int) -> dict:
    """Run late questions against one frozen prefix with off, matched and foreign G.

    Offline only. Caller verifies snapshot custody, independent source assignment,
    aligned suffixes, frozen weights and a deterministic transition. Supply case
    IDs mapped to exact suffixes, never targets. Keep identical writes in the
    denominator and flag them. Discard the entire run on error and account for
    failures against the original manifest. Each arm gets private query caches.
    """
    if torch.is_inference_mode_enabled() or gated.training or reader.model.training:
        raise ValueError("use eval mode outside inference_mode for prepared memory")
    if not _prefix_length(reader, gated, bank) or not prompts or not callable(transition):
        raise ValueError("expected a corpus prefix, questions and transition")
    if getattr(transition, "training", False):
        raise ValueError("transition must be in eval mode")
    if not all(isinstance(s, str) and s.strip() for s in (version, *prompts, *prompts.values())):
        raise ValueError("expected nonempty version, case IDs and suffixes")
    if (matched.ndim != 3 or matched.shape[0] != 1 or not matched.shape[1]
            or matched.shape[2] != gated.d_atlas or matched.shape != swapped.shape
            or matched.dtype != swapped.dtype or matched.device != swapped.device
            or not matched.is_floating_point()):
        raise ValueError("expected comparable single-world slot tensors")
    # Separate immutable snapshots. Never overwrite a prepared cache to change arms.
    memories = {"off": None, "matched": gated.prepare_memory(LatentMemoryInput(global_slots=matched)),
                "swapped": gated.prepare_memory(LatentMemoryInput(global_slots=swapped))}
    rows = {arm: [] for arm in memories}
    for case, prompt in prompts.items():
        for arm, memory in memories.items():
            result = generate_from_bank(reader, bank, prompt, gated=gated, memory=memory,
                                        transition=transition, latent_steps=2, max_new_tokens=max_new_tokens)
            rows[arm].append(dict(result, case=case, version=version, status="generated"))
    return {"identical_slots": torch.equal(matched, swapped), **rows}


class WorldBatch(NamedTuple):
    """One exact bank and the question/answer ID pairs belonging to that revision."""
    bank: tuple[Tensor, Tensor, int]
    cases: Sequence[tuple[Tensor, Tensor]]


def prepare_world_batch(reader: NativeKvReader, documents: Sequence[str],
                        examples: Sequence[tuple[str, str]], *, eos_id: int,
                        max_total_tokens: int) -> WorldBatch:
    """Offline only: check full prompts against cached suffixes, then prefill once.

    Supply authorized, sanitized documents and (exact generation suffix, answer
    text without EOS) pairs. Match the tokenizer settings of generate_from_bank.
    Full-text tokenization here checks boundaries, never runs the donor per case.
    Empty examples are allowed for intervening unlabeled writes; world_gradients
    requires the final world to have questions. Only query-independent document
    IDs enter the shared cache. Reserve any
    extra room needed for writer seeds or free generation separately.
    """
    if not documents or eos_id not in reader.stop_ids:
        raise ValueError("expected documents and a configured stop ID")
    prefix = reader.strict_exact_prefix_ids(documents, max_total_tokens=max_total_tokens)
    base = reader.sink_prefix + serialize_exact_prefix_units(documents)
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
        cases.append((query, target))
    bank = reader._prefill_cpu_ids(prefix)
    return WorldBatch(bank, [(q.to(reader.device), y.to(reader.device)) for q, y in cases])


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
    if not all(root.requires_grad for root in roots):
        raise ValueError("writer outputs must be differentiable")

    losses, gradients = [], []
    for batch, root in zip(batches, roots):
        slots = root.detach().requires_grad_(True)
        total = root.new_zeros((), dtype=torch.float32)
        grad = torch.zeros_like(root, dtype=torch.promote_types(root.dtype, torch.float32))
        for query, targets in batch.cases:
            loss = answer_loss(reader, gated, batch.bank, slots, query, targets, transition).loss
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
