"""Offline reciprocal intervention on two private feedback positions.

Use only in an exclusive, frozen, admitted recurrent session. Supply two
equal-token questions on the same corpus. Each slots condition costs eight
rankings (24 forwards). Only step two spends the verified evidence budget.
No labels, answer generation, persistent mutation or tensor export.
"""
import torch

from atlas.benchmarks.native_answer_loss import _question_suffix
from atlas.benchmarks.verified_opens import OpenLedger, follow_prompt, read_ranked


class _Replay:
    def __init__(self, first=None, second=None):
        self.replace = first, second
        self.computed = []

    def __call__(self, transition, hidden):
        i = len(self.computed)
        if i >= 2:
            raise RuntimeError("unexpected feedback step")
        value = transition(hidden)
        if (value.shape != hidden.shape or value.dtype != hidden.dtype
                or value.device != hidden.device or not torch.isfinite(value).all()):
            raise ValueError("invalid native feedback")
        self.computed.append(value.detach().clone())
        return value if self.replace[i] is None else self.replace[i].clone()


def _pair(rank):
    original = [_Replay(), _Replay()]
    base = [rank(i, original[i]) for i in range(2)]
    for i in range(2):
        replay = _Replay(*original[i].computed)
        if rank(i, replay) != base[i] or not all(
                torch.equal(a, b) for a, b in zip(original[i].computed, replay.computed, strict=True)):
            raise RuntimeError("self replay drift")
    results = []
    for i in range(2):
        first = original[1-i].computed[0]
        own = original[i].computed
        free, clamped = _Replay(first), _Replay(first, own[1])
        swap, clamp = rank(i, free), rank(i, clamped)
        if (swap["feedback_step_rankings"][0] != clamp["feedback_step_rankings"][0]
                or not torch.equal(free.computed[0], own[0])
                or not torch.equal(clamped.computed[0], own[0])
                or not torch.equal(free.computed[1], clamped.computed[1])):
            raise RuntimeError("unmatched intervention history")
        results.append(dict(original=base[i], swapped=swap, clamped=clamp,
                            first_changed=not torch.equal(first, own[0]),
                            second_changed=not torch.equal(free.computed[1], own[1])))
    return results


@torch.no_grad()
def compare(session, questions, *, version, paths, max_calls, max_bytes, before, k=16, lead=None):
    """Return private verified reads by slots condition, question and arm.

    before() is the caller's admission check before each three-forward
    ranking. Use the donor's own per-layer resource guards as well.
    'swapped' minus 'clamped' compares different second inputs given the
    same swapped first input and recipient prefix. Check this contrast
    with slots off too. A ranking change alone does not imply utility.
    Optional lead is one shared indexed pointer. Each arm verifies and
    pays for it before ranking, then skips it in the remaining budget.
    """
    if isinstance(questions, str) or len(questions) != 2 or min(max_calls, max_bytes) <= 0:
        raise ValueError("expected two questions and a positive evidence budget")
    questions = tuple(questions)
    paths = dict(paths)
    pin = session._worlds.head()
    world = pin.payload
    if (world is None or world.version != version or world.bank is not None or world.memory is None
            or world.binding is None or world.binding.value_index is None or session._gated.gates_all_zero()):
        raise ValueError("expected active recurrent memory and ranked spans")

    def current():
        world.binding.validate()
        if session._worlds.head() is not pin or session._worlds.is_fenced:
            raise RuntimeError("retired feedback comparison")

    current()
    pending = {}
    arms = ("original", "swapped", "clamped")
    if lead is not None:
        if (lead not in world.binding.value_index.pointers or max_calls < 2
                or lead.byte_end - lead.byte_start >= max_bytes):
            raise ValueError("expected an indexed lead and remaining read budget")
        for condition in ("matched", "off"):
            for i, question in enumerate(questions):
                for arm in arms:
                    ledger = OpenLedger(paths, max_calls, max_bytes)
                    tail = []
                    stream = read_ranked(ledger, question, lambda _: (lead,), validate=current,
                                         follow=lambda _, order=tail: order, stream=True)
                    opened = next(stream)
                    pending[condition, i, arm] = ledger, opened, tail, stream
        questions = tuple(follow_prompt(q, pending["matched", i, "original"][1][1])
                          for i, q in enumerate(questions))
    reader = session._reader
    ids = [reader.tokenizer(reader.sink_prefix + _question_suffix(q), add_special_tokens=True,
                            return_tensors="pt")["input_ids"] for q in questions]
    if ids[0].shape != ids[1].shape or torch.equal(*ids):
        raise ValueError("expected distinct equal-length token sequences")
    output = {}
    for condition, slots in (("matched", True), ("off", False)):
        def rank(i, replay):
            before()
            current()
            row = session._rank(questions[i], version=version, k=k, use_slots=slots,
                                details=True, step_diagnostics=True, _feedback=replay)
            current()
            if len(replay.computed) != 2 or row["prompt_tokens"] != ids[i].shape[1]:
                raise RuntimeError("unexpected query layout")
            return {key: row[key] for key in ("pointers", "pointer_scores", "feedback_step_rankings")}

        output[condition] = _pair(rank)

    for condition, pair in output.items():
        for i, (question, result) in enumerate(zip(questions, pair, strict=True)):
            for arm in arms:
                current()
                row = result[arm]
                pointers = row["feedback_step_rankings"][1]["pointers"]
                if lead is None:
                    ledger = OpenLedger(paths, max_calls, max_bytes)
                    row["opened"] = read_ranked(ledger, question, lambda _: pointers, validate=current)
                else:
                    ledger, opened, tail, stream = pending[condition, i, arm]
                    tail.extend(pointers)
                    row["opened"] = (opened, *stream)
                row["calls"], row["bytes"] = ledger.calls, ledger.bytes_read
    current()
    return output


def grade(output, targets):
    """Score after collection. One nonempty set of exact required pointers per question.

    Positive rescue means restoring the original second input completed
    the original evidence set after a first-input swap. Report both directions
    separately. No averaging across questions or credit for pooled choices.
    """
    targets = tuple(frozenset(group) for group in targets)
    if len(targets) != 2 or not all(targets) or targets[0] == targets[1]:
        raise ValueError("expected two distinct evidence sets")
    rows = []
    for condition in ("matched", "off"):
        for i, (result, required) in enumerate(zip(output[condition], targets, strict=True)):
            row = dict(condition=condition, question=i, first_changed=result["first_changed"],
                       second_changed=result["second_changed"])
            choices = {}
            for arm in ("original", "swapped", "clamped"):
                reads = result[arm]["opened"]
                chosen = frozenset(p for p, _ in reads)
                choices[arm] = chosen
                row[arm] = dict(full=int(required <= chosen), hits=len(required & chosen),
                                calls=result[arm]["calls"], bytes=result[arm]["bytes"],
                                irrelevant_bytes=sum(len(b) for p, b in reads if p not in required))
            row["rescue"] = row["clamped"]["full"] - row["swapped"]["full"]
            row["residual"] = row["clamped"]["full"] - row["original"]["full"]
            row["changed_selection"] = choices["clamped"] != choices["swapped"]
            row["lost_to_swap"] = row["original"]["full"] - row["swapped"]["full"]
            rows.append(row)
    for i in range(2):
        rows[i]["rescue_over_off"] = rows[i]["rescue"] - rows[i+2]["rescue"]
    return rows
