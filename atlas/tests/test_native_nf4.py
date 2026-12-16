"""Offline NF4 checks. Set ATLAS_QWEN3_8B to the local b968826d snapshot for layer parity."""
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from atlas.benchmarks.native_nf4 import NativeNF4Reader
from atlas.benchmarks.native_nf4_fit import PairedReader, _read_views, competition, training_inputs
from atlas.gated_reader import DonorCrossAttentionAdapter
from atlas.snapshot import Pointer


def test_prefill_isolation_preserves_sink_positions_and_causality():
    from atlas.benchmarks.native_nf4_fit import prefill_visibility

    groups = [0, 0, 1, 1, 1, 2, 3, 3]
    for isolate in (True, False):
        mask = prefill_visibility(2, [3, 1, 2], isolate=isolate)
        assert mask.shape == (1, 1, 8, 8) and mask.dtype == torch.bool
        for i, group in enumerate(groups):
            for j, prior in enumerate(groups):
                assert mask[0, 0, i, j].item() == (
                    j <= i and (not isolate or prior in (0, group)))
    for invalid in ([], [0], [True], [4095]):
        with pytest.raises(ValueError, match="frame lengths"):
            prefill_visibility(2, invalid, isolate=True)


@pytest.mark.skipif(not os.getenv("ATLAS_QWEN3_8B") or not os.getenv("ATLAS_MUSIQUE_TRAIN"),
                    reason="needs local Qwen3-8B tokenizer and pinned public TRAIN file")
def test_exact_fit_framing_without_weights():
    from atlas.benchmarks.native_nf4_fit import exact_preflight

    path = Path(os.environ["ATLAS_MUSIQUE_TRAIN"])
    snapshot = Path(os.environ["ATLAS_QWEN3_8B"])
    result = exact_preflight(path, snapshot)
    assert result["prefix_sha256"] == "ff3920e875208bf446f23e2fe56b0c927a62220890526bdca50b4aff7ff68077"
    assert result["sources"] == 40 and result["prefix"] == 2941
    assert result["windows"] == [504]*5 + [436]
    assert result["visible_pairs"] == [4326211, 139448]
    assert result["lead_target_ranges"] == [((917, 990), (1575, 1791)), ((2325, 2374), (2817, 2861))]
    assert result["kv_bytes"] == 433668096 and result["longest"] == 3078
    with pytest.raises(ValueError, match="insufficient room"):
        exact_preflight(path, snapshot, limit=3077)


@pytest.mark.skipif(not os.getenv("ATLAS_QWEN3_8B") or not os.getenv("ATLAS_MUSIQUE_TRAIN"),
                    reason="needs pinned tokenizer and public fit file")
def test_fit_masks_reach_all_qwen3_sdpa_calls_without_weights(monkeypatch):
    from transformers import Qwen3Config, Qwen3ForCausalLM, AutoTokenizer
    from atlas.kv_reader import CHAT_SINK_PREFIX, serialize_exact_prefix_units, register_masked_sdpa
    from atlas.benchmarks.native_nf4_fit import FitVisibilityReader, exact_preflight, prefill_visibility

    path = Path(os.environ["ATLAS_MUSIQUE_TRAIN"])
    snapshot = Path(os.environ["ATLAS_QWEN3_8B"])
    receipt = exact_preflight(path, snapshot)
    docs, _, _ = training_inputs(path, one_read=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    ids = tokenizer(CHAT_SINK_PREFIX + serialize_exact_prefix_units(docs), return_tensors="pt").input_ids

    def shape_only(reader, root, *, device):
        cfg = Qwen3Config.from_pretrained(root, local_files_only=True)
        cfg._attn_implementation = register_masked_sdpa()
        with torch.device("meta"):
            reader.model = Qwen3ForCausalLM(cfg).eval()
        reader.device = "meta"
        reader.n_layers = cfg.num_hidden_layers

    def inspect(query, key, value, *, attn_mask, is_causal, **kwargs):
        assert query.is_meta and key.is_meta and value.is_meta
        assert query.shape == key.shape == value.shape == (1, 32, 2941, 128)
        assert is_causal is False and torch.equal(attn_mask, expected)
        calls.append(1)
        return torch.empty_like(query)

    monkeypatch.setattr(NativeNF4Reader, "__init__", shape_only)
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", inspect)
    for isolate in (False, True):
        calls = []
        expected = prefill_visibility(3, receipt["frame_lengths"], isolate=isolate)
        reader = FitVisibilityReader(snapshot, device="cpu", receipt=receipt, isolate=isolate)
        with pytest.raises(ValueError, match="fresh exact"):
            reader._prefill_cpu_ids(ids.flip(1))
        k, v, length = reader._prefill_cpu_ids(ids)
        assert len(calls) == 36 and length == 2941
        assert k.shape == v.shape == (36, 8, length, 128)
        assert not reader.model.model._forward_pre_hooks
        assert all(not layer.self_attn._forward_pre_hooks for layer in reader.model.model.layers)
        with pytest.raises(ValueError, match="fresh exact"):
            reader._prefill_cpu_ids(ids)

    reader = FitVisibilityReader(snapshot, device="cpu", receipt=receipt, isolate=True)

    def strip_mask(module, args, kwargs):
        return args, dict(kwargs, attention_mask=None)

    with reader.model.model.layers[17].self_attn.register_forward_pre_hook(strip_mask, with_kwargs=True):
        with pytest.raises(RuntimeError, match="visibility"):
            reader._prefill_cpu_ids(ids)
    assert not reader.model.model._forward_pre_hooks
    assert all(not layer.self_attn._forward_pre_hooks for layer in reader.model.model.layers)
    with pytest.raises(ValueError, match="fresh exact"):
        reader._prefill_cpu_ids(ids)


def test_bank_checks_partition_invariant_rows_without_a_donor():
    from atlas.benchmarks.native_nf4_fit import bank_checks

    # Broadcast layers and heads. Only the hash input has the full bank geometry.
    raw = torch.zeros(36, 1, 2941, 128, dtype=torch.bfloat16)
    bank = (raw.expand(-1, 8, -1, -1), raw.expand(-1, 8, -1, -1), 2941)
    baseline = bank_checks(bank, 70)
    raw[1, 0, 70, 0] = 1
    affected = bank_checks(bank, 70)
    assert baseline["stable"] == affected["stable"] and baseline["later"] != affected["later"]
    raw[0, 0, 70, 0] = 1
    invariant = bank_checks(bank, 70)
    assert invariant["stable"] != affected["stable"] and invariant["later"] == affected["later"]
    raw[0, 0, 1, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        bank_checks(bank, 70)


def test_never_shares_dense_bank_identity():
    with pytest.raises(RuntimeError, match="dense bank"):
        _ = NativeNF4Reader.__new__(NativeNF4Reader).fingerprint


@pytest.mark.skipif(not os.getenv("ATLAS_MUSIQUE_TRAIN"), reason="needs pinned public fit file")
def test_crossed_fit_replay_on_real_pointers_with_controlled_values(tmp_path, monkeypatch):
    from atlas.benchmarks.native_nf4_fit import _bank, _capture_rank, crossed_reads, CUTOFF
    from atlas.benchmarks.native_shared_lead import build_bank
    from atlas.benchmarks.native_value_index import ValueIndex
    from atlas.benchmarks.verified_opens import follow_prompt

    path = Path(os.environ["ATLAS_MUSIQUE_TRAIN"])
    data, cases = _bank(path)
    monkeypatch.setattr("atlas.benchmarks.native_nf4_fit._bank", lambda _: (data, cases))
    _, _, _, pointers = build_bank(data, tmp_path)
    keys = sorted(data)
    traces = []
    project = torch.nn.Identity()
    for isolate in (False, True):
        matrix = torch.eye(40, 1024)
        a, b = (keys.index(case[2]) for case in cases)
        if isolate:
            matrix[[a, b]] = matrix[[b, a]]
        table = ValueIndex(tuple(pointers[k] for k in keys), matrix)
        queries = {}
        for i, (question, lead, target, _) in enumerate(cases):
            prompt = follow_prompt(question, data[lead])
            values = torch.zeros(1, 8, 5, 128, dtype=torch.bfloat16)
            values[0, 0, -2:, :40] = matrix[keys.index(target), :40]
            values[0, 3, -1, 11] = .25

            def rank(text):
                rows = values.transpose(1, 2).reshape(1, 5, 1024)
                project(rows[:, :3])
                project(rows[:, 3:4])
                project(rows[:, 4:])
                order, scores = table.score({35: (None, values)}, 36, 5, 40)
                return dict(pointers=order, pointer_scores=scores)

            for arm in ("matched", "off", "pause", "off_pause"):
                _capture_rank(project, rank, table, prompt, queries, (i, arm))
                assert not project._forward_hooks
        traces.append(dict(isolate=isolate, checkpoint=CUTOFF, table=table, queries=queries,
                           stable="common", later=str(isolate)))
    rows = crossed_reads(path, *traces)
    assert len(rows) == 32
    with pytest.raises(ValueError, match="private live read identities"):
        crossed_reads(path, *traces, live=[])
    assert all(r["hit"] == int(r["isolated_query"] == r["isolated_table"]) for r in rows)
    assert all(r["spent"] <= 4096 and r["hit"] == int(r["rank"] == 1) for r in rows)
    live = []
    for trace in traces:
        trace["pooled_ids"] = {(i, arm): cases[i][1:3] for i, arm in trace["queries"]}
        for r in rows:
            if r["isolated_query"] == r["isolated_table"] == trace["isolate"]:
                live.append(dict(**r, isolate=trace["isolate"], stable=trace["stable"],
                                 later=trace["later"], checkpoint=CUTOFF, writes=1,
                                 hits={"pooled": r["hit"]}, bytes={"pooled": r["spent"]}))
    split = crossed_reads(path, *traces, live=live[::-1], split_center=True)
    assert len(split) == 64
    assert [dict(r, isolated_center=r["isolated_table"]) for r in rows] == split[:32]
    _verify_private_handoff(path, tmp_path, traces, live, split)
    with pytest.raises(ValueError, match="missing live"):
        crossed_reads(path, *traces, live=live[:-1])
    with pytest.raises(ValueError, match="repeated live"):
        crossed_reads(path, *traces, live=live + live[:1])
    with pytest.raises(RuntimeError, match="live pooled"):
        crossed_reads(path, *traces, live=[dict(live[0], margin=-9), *live[1:]])
    traces[0]["pooled_ids"][0, "matched"] = cases[0][1], cases[1][2]
    with pytest.raises(RuntimeError, match="live pooled"):
        crossed_reads(path, *traces, live=live)
    # Hold all rows and raw query values constant while changing only query centering.
    traces[1]["table"].center[a] += 2
    shifted = crossed_reads(path, *traces, split_center=True)
    assert all(r == s for r, s in zip(split, shifted) if not r["isolated_center"])
    assert any(r["hit"] != s["hit"] for r, s in zip(split, shifted) if r["isolated_center"])
    traces[1]["queries"][0, "off"] = traces[1]["queries"][1, "off"]
    with pytest.raises(ValueError, match="verified prompt"):
        crossed_reads(path, *traces)


def _verify_private_handoff(path, tmp_path, traces, live, expected):
    import subprocess
    import sys
    from atlas.benchmarks.native_fit_capture import write_capture, read_capture

    inputs = []
    for trace in traces:
        isolated = trace["isolate"]
        selected = [r for r in live[::-1] if r["isolate"] == isolated]
        output = tmp_path / f"{isolated}.safetensors"
        with pytest.raises(ValueError, match="incomplete"):
            write_capture(output, trace, selected[1:])
        pin = write_capture(output, trace, selected)
        inputs.append((str(output), pin))
        with pytest.raises(FileExistsError):
            write_capture(output, trace, selected)
        with pytest.raises(ValueError, match="visibility"):
            read_capture(output, pin, isolate=not isolated)
        with pytest.raises(ValueError, match="digest"):
            read_capture(output, "0"*64, isolate=isolated)
        restored, _ = read_capture(output, pin, isolate=isolated)
        assert restored["pooled_ids"] == trace["pooled_ids"]
        assert torch.equal(restored["table"].rows, trace["table"].rows)
        assert torch.equal(restored["table"].center, trace["table"].center)
        for key, (prompt, values) in trace["queries"].items():
            digest, recovered = restored["queries"][key]
            assert digest == prompt and torch.equal(recovered, values)

    script = """
import json, sys
from pathlib import Path
from atlas.benchmarks.native_fit_capture import replay_captures
rows = replay_captures(Path(sys.argv[1]), *json.loads(sys.stdin.read()), split_center=True)
print(json.dumps(rows, allow_nan=False))
"""
    child = subprocess.run([sys.executable, "-B", "-c", script, str(path)], check=True,
                           input=json.dumps(inputs), text=True, capture_output=True,
                           cwd=Path(__file__).resolve().parents[2], timeout=120)
    assert json.loads(child.stdout) == expected


@pytest.mark.skipif(not os.getenv("ATLAS_QWEN3_8B") or not os.getenv("ATLAS_MUSIQUE_TRAIN"),
                    reason="needs pinned tokenizer and public fit file")
def test_ordinary_control_prompts_and_alias_grading(monkeypatch, tmp_path):
    from transformers import AutoTokenizer
    from atlas.benchmarks.native_nf4_fit import _bank, _ordinary_answers, grade_answers
    from atlas.benchmarks.native_shared_lead import build_bank
    from atlas.kv_reader import CHAT_SINK_PREFIX, serialize_exact_prefix_units

    path = Path(os.environ["ATLAS_MUSIQUE_TRAIN"])
    tok = AutoTokenizer.from_pretrained(os.environ["ATLAS_QWEN3_8B"], local_files_only=True)
    data, cases = _bank(path)
    _, _, paths, pointers = build_bank(data, tmp_path)
    prefix = CHAT_SINK_PREFIX + serialize_exact_prefix_units([data[k].decode() for k in sorted(data)])
    ids = tok(prefix).input_ids
    assert len(ids) == 2941
    reader = SimpleNamespace(sink_prefix=CHAT_SINK_PREFIX)
    seen, outputs = [], []
    sentinel = object()

    def capture(reader, bank, text, *, max_new_tokens, stop_at_newline, checkpoint_fn):
        assert max_new_tokens == 32 and stop_at_newline
        checkpoint_fn("query")
        if bank is None:
            assert text.startswith(CHAT_SINK_PREFIX)
            seen.append(text[len(CHAT_SINK_PREFIX):])
        else:
            assert bank is sentinel and seen[-1] == text
            assert tok(prefix + text).input_ids == ids + tok(text, add_special_tokens=False).input_ids
        return dict(memory_tokens=2941 if bank is not None else 0, latent_steps=0,
                    transition_mode="none", generated_tokens=1, text="Mansur Yavaş" if i == 0 else "4")

    monkeypatch.setattr("atlas.native_generate.generate_from_bank", capture)
    for i, (question, lead, _, _) in enumerate(cases):
        rows = _ordinary_answers(reader, sentinel, question, pointers[lead], paths, lambda: None)
        outputs.extend(dict(question=i, isolate=False, **r) for r in rows)
        assert data[lead].decode() not in seen[-2] and data[lead].decode() in seen[-1]
    assert [len(tok(s, add_special_tokens=False).input_ids) for s in seen] == [31, 109, 33, 87]
    scores = grade_answers(path, outputs)
    assert all(s["em"] == 1 and "text" not in s for s in scores)
    assert [s["alias_only"] for s in scores] == [True]*4 + [False]*4
    with pytest.raises(ValueError, match="incomplete"):
        grade_answers(path, outputs[:-1])


def test_paired_prefill_cache_rejects_changes_and_releases(monkeypatch):
    def prefill(self, ids):
        return (ids.clone(), ids.clone(), ids.shape[1])

    monkeypatch.setattr(NativeNF4Reader, "_prefill_cpu_ids", prefill)
    monkeypatch.setattr(NativeNF4Reader, "__init__", lambda *args, **kwargs: None)
    reader = PairedReader(None, device="cpu")
    reader.model = SimpleNamespace(training=False, parameters=lambda: ())
    ids = torch.tensor([[5, 9]])
    bank = reader._prefill_cpu_ids(ids)
    assert reader._prefill_cpu_ids(ids.clone()) is bank
    assert reader._prefill_cpu_ids(ids.flip(1)) is not bank
    assert reader.hits == 1 and reader.used == 64
    with pytest.raises(ValueError):
        reader._prefill_cpu_ids(ids.expand(2, -1))
    reader.used = 512*2**20
    with pytest.raises(RuntimeError, match="budget"):
        reader._prefill_cpu_ids(ids + 1)
    assert len(reader.saved) == 2
    reader.model.training = True
    with pytest.raises(ValueError):
        reader._prefill_cpu_ids(ids)
    reader.close()
    assert not reader.saved and reader.used == 0


def test_competition_preserves_serving_tie_order_and_skips_lead():
    row = dict(pointers=[SimpleNamespace(source_id=k) for k in ("lead", "other", "neg", "target")],
               pointer_scores=[1., .75, .5, .5])
    assert competition(row, "lead", "target", ["neg"]) == dict(
        rank=3, judged_ahead=1, unjudged_ahead=1, margin=-.25, boundary_judged=0)
    assert competition(row, "lead", "other", ["neg"]) == dict(
        rank=1, judged_ahead=0, unjudged_ahead=0, margin=.25, boundary_judged=1)


def test_one_read_plan_preserves_labels_excludes_verified_lead(monkeypatch):
    data = {sha256(raw).hexdigest()+".txt": raw for raw in (b"one", b"two", b"three", b"four")}
    a, b, c, d = data
    cases = [("q1", a, b, [c]), ("q2", c, d, [b])]
    monkeypatch.setattr("atlas.benchmarks.native_nf4_fit._bank", lambda path: (data, cases))
    docs, primary, pin = training_inputs(None)
    docs2, cutoff, pin2 = training_inputs(None, one_read=True)
    assert (docs, pin) == (docs2, pin2)
    assert primary.read_limits is None and cutoff._replace(read_limits=None) == primary
    for prompt, lead in zip(primary.labels, (a, c), strict=True):
        count, p = cutoff.read_limits[prompt]
        assert count == 1 and p.source_id == lead
        assert all(p not in group for group in primary.labels[prompt])


def test_views_get_independent_verified_reads(tmp_path):
    paths = {}
    pointers = []
    for i, name in enumerate(("lead", "one", "two")):
        raw = name.encode()
        paths[name] = tmp_path / name
        paths[name].write_bytes(raw)
        pointers.append(Pointer(i, name, "v", 0, len(raw), sha256(raw).hexdigest(), 1, 1))
    lead, a, b = pointers
    prompts = []

    def rank(prompt):
        prompts.append(prompt)
        return dict(pointers=(lead, a, b),
                    feedback_step_rankings=[dict(pointers=(b, a)), dict(pointers=())])

    _, result = _read_views(rank, "Where?", lead, paths)
    assert prompts == ["Where?\nAlready read passage:\nlead"]
    assert result == dict(pooled=(("lead", "one"), 7), first=(("lead", "two"), 7),
                          second=(("lead",), 4))
    paths["lead"].write_bytes(b"edit")
    with pytest.raises(RuntimeError, match="unverified"):
        _read_views(rank, "Where?", lead, paths)
    assert len(prompts) == 1


@pytest.mark.skipif(not os.getenv("ATLAS_QWEN3_8B"), reason="needs local Qwen3-8B snapshot")
def test_qwen3_nf4_layer17_gradients():
    import bitsandbytes as bnb
    from safetensors import safe_open
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    root = Path(os.environ["ATLAS_QWEN3_8B"])
    index = json.loads((root/"model.safetensors.index.json").read_text())["weight_map"]

    def weight(name):
        key = f"model.layers.17.self_attn.{name}.weight"
        with safe_open(root/index[key], framework="pt", device="cpu") as stream:
            return stream.get_tensor(key)

    attn = SimpleNamespace(num_key_value_groups=4, head_dim=128, scaling=128**-.5)
    projections = ("k_proj", "v_proj", "q_proj", "o_proj")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(712)
        for name in projections:
            w = weight(name)
            layer = bnb.nn.Linear4bit(w.shape[1], w.shape[0], bias=False, compute_dtype=torch.bfloat16,
                                       compress_statistics=True, quant_type="nf4")
            layer.load_state_dict({"weight": w})
            setattr(attn, name, layer.bfloat16().to("cpu").eval())
        for name in ("k_norm", "q_norm"):
            norm = Qwen3RMSNorm(128, eps=1e-6).bfloat16()
            norm.load_state_dict({"weight": weight(name)})
            setattr(attn, name, norm.requires_grad_(False))
        adapter = DonorCrossAttentionAdapter(1024, 4096, 32)
        with torch.no_grad():
            adapter.gate.fill_(.1)
        query = torch.randn(1, 3, 4096, dtype=torch.bfloat16, requires_grad=True)
        slots = torch.randn(1, 8, 1024, requires_grad=True)

    def measure():
        k, v = adapter.project_memory_kv(attn, slots, None)
        out = adapter.attend(attn, query, k, v)
        grads = torch.autograd.grad(out.float().square().mean(), [slots, query, *adapter.parameters()])
        return k, v, out, *grads

    actual = measure()
    for name in projections:
        layer = getattr(attn, name)
        w = bnb.functional.dequantize_4bit(layer.weight.detach(), quant_state=layer.weight.quant_state)
        dense = torch.nn.Linear(layer.in_features, layer.out_features, bias=False, device="meta")
        dense.load_state_dict({"weight": w}, assign=True)
        setattr(attn, name, dense.requires_grad_(False))
    for result, expected in zip(actual, measure(), strict=True):
        assert torch.isfinite(result).all() and torch.any(result)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
