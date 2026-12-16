"""Replay fixed tensor traces through the actual ranking and verified read paths."""
from hashlib import sha256
from types import SimpleNamespace as NS

import pytest
import torch

from atlas.benchmarks.native_feedback_swap import compare, grade
from atlas.benchmarks.native_session import NativeSession
from atlas.benchmarks.native_value_index import ValueIndex
from atlas.custody import Pin, Publication
from atlas.kv_reader import CHAT_SINK_PREFIX
from atlas.snapshot import Pointer


@pytest.fixture
def replay(tmp_path):
    rows = torch.zeros(2, 1024)
    rows[:, 0] = torch.tensor([1., -1.])
    paths = {}
    pointers = []
    for i, name in enumerate(("left", "right")):
        paths[name] = tmp_path / name
        paths[name].write_bytes(name.encode())
        pointers.append(Pointer(i, name, "v", 0, len(name), sha256(name.encode()).hexdigest(), 1, 1))
    binding = NS(value_index=ValueIndex(tuple(pointers), rows), validate=lambda: None)
    world = NS(version="v", memory=object(), bank=None, binding=binding, writes=2,
               reused=0, corpus_tokens=128, cost=NS(_asdict=dict))
    calls, steps = [], []

    def tokenizer(text, **kwargs):
        ids = [0, 1] if "longer" in text else [int("beta" in text)]
        return {"input_ids": torch.tensor([ids])}

    def forward(memory, past_key_values, **kwargs):
        calls.append(memory)
        if past_key_values is None:
            hidden = torch.zeros(1, 1, 4096)
            hidden[0, 0, 0] = rows[kwargs["input_ids"].item(), 0]
            cache = torch.zeros(1, 8, 1, 128)
        else:
            hidden = kwargs["inputs_embeds"]
            steps.append(hidden[0, 0, 0].item())
            vector = hidden[:, :, :1024].reshape(1, 8, 1, 128)
            cache = torch.cat([past_key_values[35][1], vector], 2)
        return NS(last_hidden_state=hidden, past_key_values={35: (None, cache)})

    reader = NS(model=NS(training=False), sink_prefix=CHAT_SINK_PREFIX, device="cpu",
                n_layers=36, tokenizer=tokenizer, _check_seq_limit=lambda *a: None)
    gated = NS(training=False, base_model=reader.model, attachment_mode="additive",
               gates_all_zero=lambda: False, trunk_forward=forward)
    params = NS(training=False, seeds=torch.zeros(1, 2, 4096), transition=lambda h: h)
    session = NativeSession(reader, gated, params, max_total_tokens=128, slot_only_max_corpus_tokens=512)
    session._worlds = Publication(Pin(0, 1, world))
    options = dict(paths=paths, version="v", max_calls=1, max_bytes=5, before=lambda: None)
    return session, options, calls, steps


def test_reciprocal_step_two_reads(replay):
    session, options, calls, steps = replay
    output = compare(session, ("alpha", "beta"), **options)
    assert len(calls) == 48
    assert all(m is session._worlds.head().payload.memory for m in calls[:24])
    assert calls[24:] == [None]*24
    assert steps[:16] == steps[16:] == [1, 1, -1, -1, 1, 1, -1, -1, -1, -1, -1, 1, 1, 1, 1, -1]
    for condition in ("matched", "off"):
        for i, row in enumerate(output[condition]):
            assert row["first_changed"] and row["second_changed"]
            assert not row["clamped"]["pointers"]  # pooled vectors cancel
            for arm in ("original", "swapped", "clamped"):
                payload = (b"left", b"right")[i ^ int(arm == "swapped")]
                assert row[arm]["opened"][0][1] == payload
                assert (row[arm]["calls"], row[arm]["bytes"]) == (1, len(payload))


def test_grade_counts_real_reads_and_both_directions(replay):
    session, options, _, _ = replay
    a, b = session._worlds.head().payload.binding.value_index.pointers
    output = compare(session, ("alpha", "beta"), **options)
    rows = grade(output, [{a}, {b}])
    assert [r["rescue"] for r in rows] == [1]*4
    assert [r["residual"] for r in rows] == [0]*4
    assert [r["rescue_over_off"] for r in rows[:2]] == [0, 0]
    output["off"][0]["clamped"] = output["off"][0]["swapped"]
    changed = grade(output, [{a}, {b}])
    assert changed[0]["rescue_over_off"] == 1 and changed[2]["residual"] == -1
    output["off"][0]["clamped"] = output["off"][0]["original"]
    assert [r["swapped"]["irrelevant_bytes"] for r in rows] == [5, 4, 5, 4]
    assert all(r["changed_selection"] and r["lost_to_swap"] for r in rows)
    assert [r["rescue"] for r in grade(output, [{b}, {a}])] == [-1]*4
    assert [r["rescue"] for r in grade(output, [{a, b}, {a}])] == [0, -1, 0, -1]
    with pytest.raises(ValueError, match="distinct evidence"):
        grade(output, [{a}, {a}])


def test_invalid_pairs_and_retirement(replay):
    session, options, calls, _ = replay
    for pair in (("alpha", "longer"), ("alpha", "alpha")):
        with pytest.raises(ValueError, match="token sequences"):
            compare(session, pair, **options)
    options["before"] = session.invalidate
    with pytest.raises(RuntimeError, match="retired"):
        compare(session, ("alpha", "beta"), **options)
    assert not calls


def test_detect_self_drift_even_if_replay_hides_it(replay):
    session, options, calls, _ = replay
    session._params.transition = lambda h: h * (1 if len(calls) <= 6 else 2)
    with pytest.raises(RuntimeError, match="self replay drift"):
        compare(session, ("alpha", "beta"), **options)


def test_reject_changed_bytes(replay):
    session, options, _, _ = replay
    options["paths"]["left"].write_bytes(b"xxxx")
    with pytest.raises(RuntimeError, match="unverified"):
        compare(session, ("alpha", "beta"), **options)


def test_shared_lead_is_verified_before_ranking_and_charged_once(replay):
    session, options, calls, _ = replay
    lead, other = session._worlds.head().payload.binding.value_index.pointers
    options.update(max_calls=2, max_bytes=9, lead=lead)
    prompts = []
    tokenize = session._reader.tokenizer

    def capture(text, **kwargs):
        prompts.append(text)
        return tokenize(text, **kwargs)

    session._reader.tokenizer = capture
    output = compare(session, ("alpha", "beta"), **options)
    assert len(calls) == 48
    assert all("Already read passage:\nleft" in prompt for prompt in prompts)
    for pair in output.values():
        for row in pair:
            for arm in ("original", "swapped", "clamped"):
                reads = row[arm]["opened"]
                assert reads[0] == (lead, b"left")
                assert row[arm]["calls"] == len(reads)
                assert row[arm]["bytes"] == sum(len(b) for _, b in reads)
                if len(reads) > 1:
                    assert reads[1] == (other, b"right")
    assert output["matched"][1]["original"]["calls"] == 2
    options["paths"]["left"].write_bytes(b"xxxx")
    with pytest.raises(RuntimeError, match="unverified"):
        compare(session, ("alpha", "beta"), **options)
    assert len(calls) == 48
