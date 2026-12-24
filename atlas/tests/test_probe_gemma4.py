"""CPU-only tests for the Gemma-4 pre-port canary (atlas/benchmarks/probe_gemma4_oracle_and_sdpa.py)."""
from __future__ import annotations

import contextlib
import json
import re
import threading
import unittest
from collections import deque
from types import SimpleNamespace

import pytest
import torch

import atlas.benchmarks.probe_gemma4_oracle_and_sdpa as P
from atlas.gpu_guard import GpuTelemetry, GpuThermalGuard
from atlas.benchmarks.eval_distilled_kv_compose import build_world, leakage_report
from atlas.benchmarks.eval_gated_reader_swap import _Runtime
from atlas.benchmarks.eval_neighbor_ctx_kv import SmokeTokenizer

SMALL = {"H_q": 4, "H_kv": 2, "head_dim": 16, "scale": 1.0}


def load_tests(loader, tests, pattern):
    """`python -m unittest` collects no pytest-style function, so run every test that drives a real GpuThermalGuard
    rig (fake clock, no model) through pytest as one case. The slow tiny-model tests stay pytest-only."""
    rigs = {"_real_guard_burst", "_latch_rig", "_transfer_rig"}
    nodes = [f"{__file__}::{name}" for name, fn in globals().items()
             if name.startswith("test_") and rigs & set(fn.__code__.co_names)]

    def run_guard_rig_tests():
        code = pytest.main([*nodes, "-q", "-p", "no:cacheprovider"])
        assert nodes and code == 0, f"pytest exit code {int(code)} for {len(nodes)} guard-rig tests"

    return unittest.TestSuite([unittest.FunctionTestCase(run_guard_rig_tests)])


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    out = tmp_path_factory.mktemp("smoke") / "receipt.json"
    return out, P.run_smoke_tiny(out)


# --------------------------------------------------------------------------- Part 1


def _write_cfg(d, hkv, gdim=512, k_eq_v=False, n_glob=None):
    d.mkdir(parents=True, exist_ok=True)
    t = {"num_attention_heads": 8, "num_key_value_heads": hkv, "head_dim": 256, "global_head_dim": gdim,
         "attention_k_eq_v": k_eq_v, "num_global_key_value_heads": n_glob,
         "layer_types": ["sliding_attention"] * 4 + ["full_attention"]}
    (d / "config.json").write_text(json.dumps({"text_config": t}), encoding="utf-8")
    return d


def test_attn_config_reads_global_geometry_and_fails_closed_on_drift(tmp_path):
    e2b, e4b = _write_cfg(tmp_path / "e2b", 1), _write_cfg(tmp_path / "e4b", 2)
    got = P.resolve_attn_configs({"E2B": e2b, "E4B": e4b}, require_local=True)
    assert (got["E2B"]["H_q"], got["E2B"]["H_kv"], got["E2B"]["head_dim"], got["E2B"]["scale"]) == (8, 1, 512, 1.0)
    assert got["E4B"]["H_kv"] == 2 and got["E4B"]["n_global_layers"] == 1
    alt = P.attn_config(_write_cfg(tmp_path / "alt", 1, k_eq_v=True, n_glob=4) / "config.json")
    assert alt["H_kv"] == 4  # attention_k_eq_v global layers use num_global_key_value_heads
    with pytest.raises(P.SdpaPreflightError, match="drift"):
        P.resolve_attn_configs({"E2B": e2b, "E4B": _write_cfg(tmp_path / "bad", 4)}, require_local=True)
    with pytest.raises(P.SdpaPreflightError, match="required"):
        P.resolve_attn_configs({"E2B": e2b}, require_local=True)
    assert P.resolve_attn_configs({}, require_local=False)["E4B"]["source"] == "pinned"


def test_joint_mask_slot_bias_and_cached_causal_offset():
    sb = torch.log(torch.arange(1, 5, dtype=torch.float32))
    m = P.joint_mask(4, 3, 2, sb, torch.float32)
    assert m.shape == (1, 1, 3, 4 + 2 + 3)
    assert torch.equal(m[0, 0, :, :4], sb.expand(3, 4))
    vis = m[0, 0, :, 4:] == 0
    assert vis.tolist() == [[True, True, True, False, False], [True, True, True, True, False], [True] * 5]
    dec = P.joint_mask(4, 1, 8, sb, torch.bfloat16)
    assert dec.dtype == torch.bfloat16 and bool((dec[0, 0, :, 4:] == 0).all())  # T_q=1 sees every cached token


def test_sdpa_case_explicit_kv_repeat_gradients_on_leaves():
    x = P.sdpa_inputs(SMALL, 8, 5, 3, dtype=torch.bfloat16, seed=0)
    o, g = P._sdpa_fwd_bwd(x, SMALL, 8, 5, 3, device="cpu", dtype=torch.float32, ctx=contextlib.nullcontext())
    assert o.shape == (1, 4, 5, 16)
    assert g["dQ"].shape == (1, 4, 5, 16) and g["dK_mem"].shape == (1, 2, 8, 16) and g["dV_prompt"].shape == (1, 2, 8, 16)
    case = P.sdpa_case(SMALL, 8, 5, 3, device="cpu", dtype=torch.bfloat16, backend=None)
    assert case["passed"] and case["finite"] and case["kv_len"] == 16
    assert set(case["rel_grad_err"]) >= set(P.SDPA_GATED_GRADS)


def test_preflight_never_admits_math_on_cuda():
    for backends in (("MATH",), (None,), ()):
        with pytest.raises(ValueError):
            P.run_sdpa_preflight({"E2B": SMALL}, device="cuda", dtype=torch.bfloat16, backends=backends,
                                 rt=_Runtime("cpu"), deadline=P.Deadline(60))


def test_preflight_records_dispatch_rejection_as_unsupported():
    rep = P.run_sdpa_preflight({"E2B": SMALL, "E4B": {**SMALL, "H_kv": 1}}, device="cpu", dtype=torch.float32,
                               backends=("CUDNN_ATTENTION", None), rt=_Runtime("cpu"), deadline=P.Deadline(60),
                               shapes=((8, 5, 0), (8, 1, 3)))
    assert rep["backends"]["CUDNN_ATTENTION"]["E2B"]["status"] == "unsupported"  # no cuDNN kernel on CPU
    assert rep["backends"][P.CPU_BACKEND]["E4B"]["status"] == "passed"
    assert rep["backends"][P.CPU_BACKEND]["E4B"]["gqa_probe"]["passed"]
    assert rep["passing_backends"] == [P.CPU_BACKEND] and rep["passed"]


# --------------------------------------------------------------------------- world


def test_pinned_world_same_pairs_and_probes_across_shards():
    worlds = P.pinned_shards()
    full, sub = worlds[64], worlds[16]
    assert full["n_pairs"] == 64 and sub["n_pairs"] == 16 and len(sub["doc_order"]) == 32
    for i in range(16):
        assert all(sub["pairs"][i][k] == full["pairs"][i][k] for k in ("X", "Y", "Z", "family"))
    a, b = P.scored_probes(full), P.scored_probes(sub)
    assert len(a) == 32 and [(q["id"], q["question"], q["answer"]) for q in a] == \
        [(q["id"], q["question"], q["answer"]) for q in b]
    assert set(sub["doc_order"]) == {f"{h}{i}" for i in range(16) for h in "AB"}
    assert P.arm_doc_ids(sub, "B_corpus_only") == [d for d in sub["doc_order"] if d[0] == "B"]
    assert P.arm_doc_ids(full, "A_plus_B_only", 3) == ["A3", "B3"] and P.arm_doc_ids(full, "closed_book") == []


def test_build_world_16_pairs_runs_cleanly_with_identical_names():
    w = build_world(99, n_pairs=16, n_edit=0, n_withdraw=0, n_reassign=0, n_bridge=0)
    assert leakage_report(w)["ok"] and w["n_pairs"] == 16 and len(P.scored_probes(w)) == 32
    full = build_world(99)
    assert [(p["X"], p["Y"], p["Z"]) for p in w["pairs"]] == [(p["X"], p["Y"], p["Z"]) for p in full["pairs"][:16]]


def test_subworld_reshuffles_deterministically_when_filtering_makes_adjacent_docs():
    full = build_world(99)
    order = [d for d in full["doc_order"] if int(d[1:]) >= 4]
    full = {**full, "doc_order": ["A0", "A1", "B1", "B0", "A2", "B3", "A3", "B2", *order]}  # A1/B1 adjacent after filter
    s1, s2 = P.subworld(full, 4), P.subworld(full, 4)
    assert s1["reshuffled"] and s1["doc_order"] == s2["doc_order"]
    assert not any(a[1:] == b[1:] for a, b in zip(s1["doc_order"], s1["doc_order"][1:]))


# --------------------------------------------------------------------------- prompts


class _TemplTok:
    """Templated tokenizer stand-in: char-level ids, optional BOS, optional '\\n\\nQ' merge across the boundary."""

    chat_template, bos_token_id = "jinja", 1

    def __init__(self, bos=True, merge=False):
        self.bos, self.merge = bos, merge

    def apply_chat_template(self, msgs, tokenize, add_generation_prompt, enable_thinking):
        assert tokenize is False and add_generation_prompt and enable_thinking is False
        return ("<bos>" if self.bos else "") + "".join(f"<{m['role']}>{m['content'].strip()}" for m in msgs) + "<model>"

    def encode(self, text, add_special_tokens=False):
        parts = re.findall(r"<bos>|\n\nQ|.", text, flags=re.S) if self.merge else re.findall(r"<bos>|.", text, flags=re.S)
        return [1 if p == "<bos>" else 2 if p == "\n\nQ" else 10 + ord(p[0]) for p in parts]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i - 10) for i in ids if i >= 10)


def test_build_prompt_prefix_alignment_and_fail_closed_drift():
    docs = "[Doc]\nA fact.\n\n"
    ok = P.build_prompt(P.ChatPrompter(_TemplTok()), docs, "Who?")
    assert ok["ids"][:len(ok["prefix"])] == ok["prefix"] and ok["ids"].count(1) == 1
    assert ok["prefix"] + ok["suffix"] == ok["ids"] and len(ok["suffix"]) > 1
    closed = P.build_prompt(P.ChatPrompter(_TemplTok()), "", "Who?")
    assert closed["prefix"] == [] and closed["suffix"] == closed["ids"]
    with pytest.raises(P.PrefixAlignmentError, match="BOS"):
        P.build_prompt(P.ChatPrompter(_TemplTok(bos=False)), docs, "Who?")
    with pytest.raises(P.PrefixAlignmentError, match="not a prefix"):
        P.build_prompt(P.ChatPrompter(_TemplTok(merge=True)), docs, "Who?")
    with pytest.raises(RuntimeError, match="chat template"):
        P.ChatPrompter(SmokeTokenizer())  # the plain fallback is smoke-only
    smoke = P.ChatPrompter(SmokeTokenizer(), allow_fallback=True)
    plan = P.plan_prompts(smoke, P.pinned_shards())
    assert set(plan) == {"closed_book", "A_plus_B_only", "N16/B_corpus_only", "N16/full_corpus_oracle",
                         "N64/B_corpus_only", "N64/full_corpus_oracle"}
    assert len(plan["N64/full_corpus_oracle"]["prefix"]) > len(plan["N16/full_corpus_oracle"]["prefix"])
    assert all(len(v["prompts"]) == 32 for v in plan.values())


# --------------------------------------------------------------------------- flags, scoring, verdict


def test_classify_generation_flags_thought_and_truncation_before_em():
    stop, thought = {1, 106, 50}, {98, 100, 101}
    r = P.classify_generation([5, 6, 106, 9], stop, thought, 4)
    assert r == {"tokens": [5, 6], "stopped": True, "thought": False, "truncated": False}
    assert P.classify_generation([100, 5, 1], stop, thought, 8)["thought"]
    t = P.classify_generation([5, 6, 7, 8], stop, thought, 4)
    assert t["truncated"] and not t["stopped"]
    assert not P.classify_generation([5, 6, 101], {101}, thought, 3)["thought"]  # only tokens before the stop count


def _rec(text, thought=False, truncated=False):
    return {"text": text, "thought": thought, "truncated": truncated, "stopped": not truncated, "tokens": []}


def _arms(probes, n_good, *, flag_positive=False, thought_control=False):
    arms = {a: {} for a in P.ARMS}
    for q in probes:
        good = q["pair"] < n_good
        for a in P.POSITIVE_ARMS:
            arms[a][q["id"]] = _rec(q["answer"] if good else "Nobody", truncated=flag_positive and good)
        for a in P.CONTROL_ARMS:
            arms[a][q["id"]] = _rec("I do not know", thought=thought_control)
    return arms


def test_score_shard_pass_floor_and_flag_policy():
    probes = P.scored_probes(P.pinned_shards()[16])
    s10 = P.score_shard(probes, _arms(probes, 10))
    assert s10["qualifying"] == 10 and s10["passed"] and s10["pass_floor"] == 10 and s10["n_pairs"] == 16
    assert not P.score_shard(probes, _arms(probes, 9))["passed"]
    assert P.score_shard(probes, _arms(probes, 16, flag_positive=True))["qualifying"] == 0  # truncated hit != EM 1
    assert P.score_shard(probes, _arms(probes, 16, thought_control=True))["qualifying"] == 0
    leak = _arms(probes, 16)
    leak["B_corpus_only"][probes[0]["id"]] = _rec(probes[0]["answer"])  # B-only shortcut answers pair 0
    st = P.score_shard(probes, leak)
    assert st["qualifying"] == 15 and st["arms"]["B_corpus_only"]["em"] == 1 / 32
    partial = _arms(probes, 16)
    del partial["full_corpus_oracle"][probes[-1]["id"]]
    assert P.score_shard(probes, partial)["qualifying"] == 15  # a missing record never qualifies
    assert P.decide_verdict(True, {"N16": s10, "N64": s10}) == "PASS"
    assert P.decide_verdict(True, {"N16": s10, "N64": {"passed": False}}) == "FAIL_ORACLE_FLOOR"
    assert P.decide_verdict(False, {"N16": s10}) == "INCOMPLETE" and P.decide_verdict(True, {}) == "INCOMPLETE"


# --------------------------------------------------------------------------- hybrid cache fork


def _canary(model, deadline=None):
    return P.Canary(model, P.ChatPrompter(SmokeTokenizer(), allow_fallback=True), rt=_Runtime("cpu"),
                    deadline=deadline or P.Deadline(600), stop_ids={2}, thought_ids=set(), max_new_tokens=6,
                    infer_backends=None)


def test_hybrid_cache_fork_isolation_and_cached_vs_one_shot_parity(monkeypatch):
    c = _canary(P.tiny_gemma4())
    g = torch.Generator().manual_seed(0)
    prefix = torch.randint(3, 4096, (40,), generator=g).tolist()  # > sliding_window (16)
    sa, sb = torch.randint(3, 4096, (5,), generator=g).tolist(), torch.randint(3, 4096, (3,), generator=g).tolist()
    cache = c.prefill(prefix, "t")
    rep = P.verify_cache_fork(c, cache, prefix, sa, sb, tol=P.PARITY_TOL["float32"])
    assert rep["passed"] and rep["greedy_match"] and rep["max_abs_logit_diff"] <= 1e-3
    assert rep["layer_classes"] == {"DynamicSlidingWindowLayer": 3, "DynamicLayer": 1}  # 2 KV-shared layers: no cache
    assert rep["isolation_after_a"]["fork1_len"] == 40 + 5 + P.PARITY_DECODE_STEPS
    with pytest.raises(P.CacheForkError):
        P.verify_cache_fork(c, c.prefill(prefix[:10], "short"), prefix[:10], sa, sb, tol=1e-3)  # <= sliding_window
    monkeypatch.setattr(P, "fork_cache", lambda prefix_cache: prefix_cache)  # a non-isolating "fork"
    bad = P.verify_cache_fork(c, c.prefill(prefix, "t2"), prefix, sa, sb, tol=1e-3)
    assert not bad["passed"] and not bad["isolation_after_a"]["prefix_unchanged"]


def test_generate_stops_early_and_records_flags():
    c = _canary(P.tiny_gemma4())
    rec = c.generate([5, 6, 7], c.new_cache(), "g")
    assert set(rec) >= {"tokens", "text", "stopped", "thought", "truncated"}
    assert len(rec["tokens"]) <= 6 and (rec["stopped"] or rec["truncated"])


# --------------------------------------------------------------------------- deadline + receipts


def test_deadline_cooldown_bounded_by_wall_deadline(monkeypatch):
    hot = SimpleNamespace(temp_c=73.0, power_w=50.0, ac_online=True)
    guard = SimpleNamespace(sample=lambda: hot, soft_temp_c=72.0, resume_temp_c=68.0, max_temp_c=76.0, require_ac=True)
    ticks = iter(range(10_000))
    dl = P.Deadline(3.0, clock=lambda: float(next(ticks)))
    monkeypatch.setattr(P.time, "sleep", lambda s: None)
    with pytest.raises(P.DeadlineExceeded):
        P.deadline_cooldown(SimpleNamespace(guard=guard), "burst", dl)  # never waits the 300 s cooldown bound
    over = SimpleNamespace(**{**guard.__dict__, "sample": lambda: SimpleNamespace(temp_c=77.0, power_w=50.0,
                                                                                  ac_online=True)})
    with pytest.raises(P.ThermalAbortError):
        P.deadline_cooldown(SimpleNamespace(guard=over), "burst", P.Deadline(60))  # >= 76 C hard limit halts


def test_spent_deadline_gives_incomplete_atomic_receipt(tmp_path):
    out = tmp_path / "r.json"
    r = P.run_smoke_tiny(out, deadline=P.Deadline(0.0))
    disk = json.loads(out.read_text(encoding="utf-8"))
    assert r["completed"] is False and r["verdict"] == "INCOMPLETE" and disk == json.loads(json.dumps(r))
    assert r["incomplete_reason"].startswith("DeadlineExceeded") and r["accuracy"] == {}
    assert disk["telemetry"]["wall_time_s"] >= 0 and not list(tmp_path.glob(".*.tmp"))


def test_smoke_tiny_end_to_end(smoke):
    out, r = smoke
    assert json.loads(out.read_text(encoding="utf-8")) == json.loads(json.dumps(r))
    assert r["completed"] and r["incomplete_reason"] is None and r["verdict"] in ("PASS", "FAIL_ORACLE_FLOOR")
    sd = r["sdpa_preflight"]
    assert sd["passed"] and sd["dtype"] == "torch.bfloat16"
    for cname in ("E2B", "E4B"):
        ent = sd["backends"][P.CPU_BACKEND][cname]
        assert ent["status"] == "passed" and [(c["M"], c["T_q"], c["decode_cache_tokens"]) for c in ent["cases"]] == \
            [tuple(s) for s in P.SDPA_SHAPES]
    assert (sd["configs"]["E2B"]["H_kv"], sd["configs"]["E4B"]["H_kv"]) == (1, 2)
    cf = r["cache_fork"]
    assert cf["passed"] and cf["prefix_len"] > cf["sliding_window"] and cf["suffix_a_len"] > 1
    assert set(r["arms"]) == {"closed_book", "A_plus_B_only", "N16/B_corpus_only", "N16/full_corpus_oracle",
                              "N64/B_corpus_only", "N64/full_corpus_oracle"}
    assert all(len(v) == 32 for v in r["arms"].values())
    for n in ("N16", "N64"):
        acc = r["accuracy"][n]
        assert acc["n_pairs"] == 16 and acc["pass_floor"] == 10 and set(acc["arms"]) == set(P.ARMS)
        assert all(acc["arms"][a]["n"] == 32 for a in P.ARMS)
    assert r["world"]["N64"]["full_corpus_prefix_tokens"] > r["world"]["N16"]["full_corpus_prefix_tokens"]
    tel = r["telemetry"]
    assert {"wall_time_s", "active_time_s", "duty_cycle", "peak_vram_mb"} <= set(tel)


def test_sdpa_preflight_passes_when_native_gqa_unsupported(monkeypatch) -> None:
    """EFFICIENT_ATTENTION rejects enable_gqa=True; explicit KV-repeat cases must still pass."""
    configs = {"E2B": {"H_q": 4, "H_kv": 1, "head_dim": 16, "scale": 1.0}}
    monkeypatch.setattr(
        P,
        "gqa_dispatch_probe",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("No available kernel for enable_gqa=True")),
    )
    rep = P.run_sdpa_preflight(
        configs, device="cpu", dtype=torch.bfloat16, backends=(None,), rt=P._Runtime("cpu"),
        deadline=P.Deadline(60.0), shapes=((8, 4, 0),),
    )
    assert rep["passed"] is True
    ent = rep["backends"][P.CPU_BACKEND]["E2B"]
    assert ent["status"] == "passed"
    assert ent["gqa_probe"]["status"] == "unsupported"


def test_validate_power_rejects_zero_and_nan() -> None:
    from types import SimpleNamespace

    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(P.ThermalAbortError):
            P._validate_power(SimpleNamespace(power_w=bad), "test")
    P._validate_power(SimpleNamespace(power_w=42.5), "test")


def test_execute_checks_deadline_before_marking_completed() -> None:
    t = [0.0]
    dl = P.Deadline(10.0, clock=lambda: t[0])
    rec = P.new_receipt("smoke_tiny", max_seconds=10.0, per_burst=8, max_new_tokens=6)

    def body() -> None:
        t[0] = 12.0  # wall budget spent right as body returns

    out = P.execute(rec, lambda: None, P._Runtime("cpu"), dl, body)
    assert out["completed"] is False
    assert out["verdict"] == "INCOMPLETE"
    assert "DeadlineExceeded" in (out["incomplete_reason"] or "")


def test_sdpa_repeat_kv_matches_stock_sdpa_across_sliding_window() -> None:
    """Registered sdpa_repeat_kv populates _global_mapping and matches stock sdpa bit-identically past sliding_window."""
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

    name = P.register_sdpa_repeat_kv()
    assert name in ALL_MASK_ATTENTION_FUNCTIONS._global_mapping
    m_ref = P.tiny_gemma4(seed=3)
    m_rep = P.tiny_gemma4(seed=3)
    m_ref.set_attn_implementation("sdpa")
    m_rep.set_attn_implementation(name)
    x = torch.randint(0, 4096, (1, 24), dtype=torch.long)  # 24 > sliding_window=16
    with torch.no_grad():
        a = m_ref(input_ids=x, use_cache=False).logits
        b = m_rep(input_ids=x, use_cache=False).logits
    assert float((a - b).abs().max()) < 1e-5


# --------------------------------------------------------------------------- Stage 0 global gate


@pytest.fixture(scope="module")
def stage0(tmp_path_factory):
    out = tmp_path_factory.mktemp("stage0") / "receipt.json"
    return out, P.run_stage0_smoke_tiny(out)


def test_stage0_smoke_tiny_end_to_end(stage0):
    out, r = stage0
    assert json.loads(out.read_text(encoding="utf-8")) == json.loads(json.dumps(r))
    assert r["schema"] == P.STAGE0_SCHEMA and r["completed"] and r["incomplete_reason"] is None
    assert r["verdict"] in ("PASS", "FAIL_RECALL_GATE")  # a random tiny donor cannot pass the recall floor
    assert r["world"]["N16"]["world_sha256"] == P.STAGE0_WORLD_SHA256
    assert r["config"]["kv_producers"] == [1, 4] and r["config"]["kv_producer_for"] == {"1": 1, "4": 4, "6": 4, "8": 4}
    assert r["banks"]["full"]["aliased_layers"] == [1, 4, 6, 8] and r["banks"]["full"]["producer_layers"] == [1, 4]
    assert r["banks"]["full"]["prefix_len"] == r["config"]["prefix_len"] > r["check2_masked_parity"]["sliding_window"]
    c1, c2 = r["check1_memory_none"], r["check2_masked_parity"]
    assert c1["passed"] and c1["max_abs_logit_diff"] == 0.0
    assert c2["passed"] and c2["max_abs_logit_diff"] <= 1e-4 == c2["tol"]
    assert c2["decode_greedy_match"] and c2["all_positions_greedy_match"]  # FP32: every position, not just decodes
    assert c2["decode_steps"] >= 4 and min(c2["controls"].values()) > 1e-3  # the intervention and memory both matter
    cm = c2["cached_masked_vs_uncached_masked"]  # the Check 3 hybrid-cache arm is verified against the cache-free one
    assert cm["decode_greedy_match"] and cm["all_positions_greedy_match"] and cm["max_abs_logit_diff"] <= 1e-4
    assert cm["positions"] == c2["suffix_len"] + 4
    iv = c2["injection_vs_uncached_masked"]
    assert iv["decode_greedy_match"] and iv["all_positions_greedy_match"]
    assert r["config"]["pinned_sdpa_backend"] is None  # CPU smoke: default dispatch
    assert r["qualifying"]["source"] == "computed_run_oracle_N16" and r["qualifying"]["cache_fork_passed"]
    rec = r["check3_recall"]
    assert set(rec["arms"]) == set(P.STAGE0_ARMS) and all(len(v) == 32 for v in rec["arms"].values())
    s = rec["summary"]
    assert s["pass_floor"] == 10 and s["n_qualifying"] == len(r["qualifying"]["pairs"])
    for a in P.STAGE0_ARMS:
        assert {"pairs_x16", "pairs_x_qualifying", "probe_em", "probe_hits", "n_probes"} <= set(s["arms"][a])
        assert s["arms"][a]["n_probes"] == 32
    # The cache-free masked-stock arm independently reproduces every injected greedy continuation.
    assert s["token_agreement"]["global_only_vs_masked_stock_sliding_blocked"] == 32
    assert s["token_agreement"]["global_only_vs_wrong_bank_control"] < 32
    tel = r["telemetry"]
    assert {"wall_time_s", "active_time_s", "duty_cycle", "peak_vram_mb", "thermal_wait_s", "thermal_cooldown_pauses",
            "power_cooldown_pauses"} <= set(tel) and tel["wall_time_s"] > 0
    assert r["config"]["max_seconds"] == P.MAX_SECONDS and r["config"]["clock_includes_model_load"]


def test_stage0_canary_receipt_qualifying_and_spent_deadline(tmp_path):
    per_pair = {str(i): i in (0, 1, 2, 3, 4, 5, 8, 9, 10, 12, 14, 15) for i in range(16)}
    good = {"completed": False, "verdict": "INCOMPLETE", "world": {"N16": {"world_sha256": P.STAGE0_WORLD_SHA256}},
            "accuracy": {"N16": {"per_pair": per_pair}}}
    path = tmp_path / "canary.json"
    path.write_text(json.dumps(good), encoding="utf-8")
    q = P.load_canary_qualifying(path)  # an INCOMPLETE canary still carries complete N16 scores
    assert q["pairs"] == [0, 1, 2, 3, 4, 5, 8, 9, 10, 12, 14, 15] and q["source"].startswith("canary_receipt:")
    for bad in ({**good, "world": {"N16": {"world_sha256": "0" * 64}}}, {**good, "accuracy": {}}):
        path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(P.CanaryIncomplete):
            P.load_canary_qualifying(path)
    out = tmp_path / "r.json"
    r = P.run_stage0_smoke_tiny(out, deadline=P.Deadline(0.0))
    assert r["completed"] is False and r["verdict"] == "INCOMPLETE" and r["incomplete_reason"].startswith("Deadline")
    assert json.loads(out.read_text(encoding="utf-8"))["schema"] == P.STAGE0_SCHEMA
    with pytest.raises(SystemExit):
        P.main(["--stage0-global-gate"])  # neither --smoke-tiny nor --device cuda


def _fake_cache(monkeypatch, tmp_path):
    """_discover -> a per-repo tmp snapshot dir; HF offline env scoped to the test."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    snaps = {r: tmp_path / r for r in (P.MODEL_REPO, P.E4B_REPO)}
    for d in snaps.values():
        d.mkdir()
    monkeypatch.setattr(P, "_discover", lambda repo: snaps.get(repo))
    return snaps


def _cli_args(monkeypatch, argv):
    """Parse `argv` through P.main with run_cuda stubbed; returns the parsed Namespace."""
    seen = {}

    def fake_run_cuda(args, deadline):
        seen["args"] = args
        r = P.new_stage0_receipt("stage0_cuda", max_seconds=60.0, per_burst=8, max_new_tokens=16)
        r.update({"incomplete_reason": "stub", "telemetry": {"wall_time_s": 0.0}})
        return r

    monkeypatch.setattr(P, "run_cuda", fake_run_cuda)
    assert P.main(["--stage0-global-gate", "--device", "cuda", *argv]) == 1  # the stub is INCOMPLETE
    return seen["args"]


def test_model_variant_cli_parsing_and_repo_selection(monkeypatch, tmp_path):
    snaps = _fake_cache(monkeypatch, tmp_path)
    a = _cli_args(monkeypatch, [])  # default: exact pre-variant E2B behavior
    v = P.resolve_variant(a)
    assert a.model_variant == "E2B" and v["repo"] == P.MODEL_REPO and v["model_dir"] == snaps[P.MODEL_REPO]
    assert v["config_dirs"] == {"E2B": snaps[P.MODEL_REPO], "E4B": snaps[P.E4B_REPO]}
    a = _cli_args(monkeypatch, ["--model-variant", "E4B", "--max-seconds", "900"])
    v = P.resolve_variant(a)
    assert a.model_variant == "E4B" and a.max_seconds == 900.0
    assert v["variant"] == "E4B" and v["repo"] == P.E4B_REPO == "google--gemma-4-E4B-it"
    assert v["model_dir"] == snaps[P.E4B_REPO]
    assert v["config_dirs"] == {"E2B": snaps[P.MODEL_REPO], "E4B": snaps[P.E4B_REPO]}
    m, e2b = tmp_path / "m4", tmp_path / "c2"
    v = P.resolve_variant(_cli_args(monkeypatch, ["--model-variant", "E4B", "--model-dir", str(m),
                                                  "--e2b-config-dir", str(e2b)]))
    assert v["model_dir"] == m and v["config_dirs"] == {"E2B": e2b, "E4B": m}
    v = P.resolve_variant(_cli_args(monkeypatch, ["--model-dir", str(m), "--e4b-config-dir", str(e2b)]))
    assert v["repo"] == P.MODEL_REPO and v["config_dirs"] == {"E2B": m, "E4B": e2b}
    for bad in (["--model-variant", "E9B"], ["--model-variant", "E4B", "--e4b-config-dir", str(m)],
                ["--e2b-config-dir", str(m)]):  # unknown variant / the active variant named by a config-only flag
        with pytest.raises(SystemExit):
            _cli_args(monkeypatch, bad)


def _canary_json(path, repo):
    per_pair = {str(i): i % 2 == 0 for i in range(16)}
    r = {"completed": True, "verdict": "PASS", "world": {"N16": {"world_sha256": P.STAGE0_WORLD_SHA256}},
         "accuracy": {"N16": {"per_pair": per_pair}}}
    if repo is not None:
        r["model"] = {"repo": repo}
    path.write_text(json.dumps(r), encoding="utf-8")
    return path


def test_canary_receipt_repo_must_match_active_variant(tmp_path):
    e2b, e4b = _canary_json(tmp_path / "e2b.json", P.MODEL_REPO), _canary_json(tmp_path / "e4b.json", P.E4B_REPO)
    bare = _canary_json(tmp_path / "bare.json", None)
    assert P.load_canary_qualifying(e4b, P.E4B_REPO)["canary_repo"] == P.E4B_REPO
    assert P.load_canary_qualifying(e2b, P.MODEL_REPO)["pairs"] == list(range(0, 16, 2))
    assert P.load_canary_qualifying(bare)["canary_repo"] is None  # smoke: no repo pin
    for path, repo in ((e2b, P.E4B_REPO), (e4b, P.MODEL_REPO), (bare, P.E4B_REPO)):
        with pytest.raises(P.CanaryIncomplete, match="model repo"):
            P.load_canary_qualifying(path, repo)


def test_e4b_stage0_fails_closed_on_e2b_canary_receipt_before_the_lease(monkeypatch, tmp_path):
    _fake_cache(monkeypatch, tmp_path)
    tasks = []

    class _Leased(Exception):
        pass

    def fake_session(task):
        tasks.append(task)
        raise _Leased(task)

    monkeypatch.setattr(P, "gpu_session", fake_session)
    e2b, e4b = _canary_json(tmp_path / "e2b.json", P.MODEL_REPO), _canary_json(tmp_path / "e4b.json", P.E4B_REPO)
    out = tmp_path / "r.json"
    assert P.main(["--stage0-global-gate", "--device", "cuda", "--model-variant", "E4B", "--canary-receipt", str(e2b),
                   "--out", str(out)]) == 1
    r = json.loads(out.read_text(encoding="utf-8"))
    assert not tasks  # rejected before the GPU lease / model load
    assert r["completed"] is False and r["verdict"] == "INCOMPLETE"
    assert r["incomplete_reason"].startswith("CanaryIncomplete") and P.MODEL_REPO in r["incomplete_reason"]
    assert r["model"]["variant"] == "E4B" and r["model"]["repo"] == P.E4B_REPO
    for argv, task in ((["--model-variant", "E4B", "--canary-receipt", str(e4b)], "Gemma-4 E4B Stage 0 global gate"),
                       (["--canary-receipt", str(e2b)], "Gemma-4 E2B Stage 0 global gate"),
                       (["--model-variant", "E4B"], "Gemma-4 E4B Stage 0 global gate")):
        with pytest.raises(_Leased):  # a matching (or absent) canary receipt reaches the lease with the variant label
            P.main(["--stage0-global-gate", "--device", "cuda", "--out", str(out), *argv])
        assert tasks[-1] == task
    with pytest.raises(_Leased):
        P.main(["--device", "cuda", "--model-variant", "E4B", "--out", str(out)])
    assert tasks[-1] == "Gemma-4 E4B pre-port canary"


def _parity_logits(S=3, steps=2, V=6):
    """Cache-free masked-stock logits [S + steps, V] with a 1.0 argmax margin at every position."""
    lm = torch.zeros(S + steps, V)
    lm[torch.arange(S + steps), torch.arange(S + steps) % V] = 1.0
    li = lm[S - 1:].clone()
    return li, li.argmax(-1), lm.clone(), lm, lm.clone(), S


def test_check2_parity_report_gates_on_decode_greedy_and_reports_all_positions():
    li, ti, la, lm, lc, S = _parity_logits()
    rep = P.check2_parity_report(li, ti, la, lm, lc, S, 1.5)
    assert rep["passed"] and rep["decode_greedy_match"] and rep["all_positions_greedy_match"] and rep["finite"]
    assert rep["max_abs_logit_diff"] == 0.0 and rep["tol"] == 1.5
    assert rep["cached_masked_vs_uncached_masked"]["positions"] == 5
    # BF16-style near-tie flip at a prompt-internal suffix position (0 < S - 1), within tolerance: reported, not gated.
    for t in (la, lc):
        t[0, 1] = 1.44
        rep = P.check2_parity_report(li, ti, la, lm, lc, S, 1.5)
        assert rep["passed"] and rep["decode_greedy_match"] and not rep["all_positions_greedy_match"]
        assert rep["max_abs_logit_diff"] == pytest.approx(1.44)
        t[0, 1] = 0.0
    # A flip on any answer-decode position fails the gate even with max |logit diff| <= tol.
    for name in ("la", "lc", "ti"):
        li2, ti2, la2, lm2, lc2, _ = _parity_logits()
        if name == "ti":
            ti2 = ti2.clone()
            ti2[1] = (ti2[1] + 1) % lm2.shape[1]
        else:
            ({"la": la2, "lc": lc2}[name])[S, 0] = 1.2  # position S = first generated decode step
        rep = P.check2_parity_report(li2, ti2, la2, lm2, lc2, S, 1.5)
        assert rep["max_abs_logit_diff"] <= 1.5 and not rep["decode_greedy_match"] and not rep["passed"], name
        assert not rep["all_positions_greedy_match"], name
    # Exact greedy match but a logit gap above tol, or a non-finite logit, still fails.
    li3, ti3, la3, lm3, lc3, _ = _parity_logits()
    la3[0, 0] = 1.0 + 2.0
    rep = P.check2_parity_report(li3, ti3, la3, lm3, lc3, S, 1.5)
    assert rep["decode_greedy_match"] and rep["all_positions_greedy_match"] and not rep["passed"]
    lc3[0, 0], la3[0, 0] = float("nan"), 1.0
    rep = P.check2_parity_report(li3, ti3, la3, lm3, lc3, S, 1.5)
    assert not rep["finite"] and not rep["passed"]


def test_score_stage0_gate_counts_pairs_within_qualifying_set():
    probes = P.scored_probes(P.pinned_shards()[16])
    arms = _arms(probes, 10)
    recs = {"global_only_injected": arms["A_plus_B_only"], "wrong_bank_control": arms["closed_book"]}
    s = P.score_stage0(probes, recs, qualifying=[0, 1, 2, 11, 12])
    g = s["arms"]["global_only_injected"]
    assert s["passed"] and g["pairs_x16"] == 10 and g["pairs_x_qualifying"] == 3 and g["probe_em"] == 20 / 32
    assert s["arms"]["wrong_bank_control"]["pairs_x16"] == 0
    assert not P.score_stage0(probes, {"global_only_injected": _arms(probes, 9)["A_plus_B_only"]}, [])["passed"]
    del recs["global_only_injected"][probes[0]["id"]]
    assert not P.score_stage0(probes, recs, [])["passed"]  # a missing probe never passes the gate
    rec = {"completed": True, "check1_memory_none": {"passed": True}, "check2_masked_parity": {"passed": False},
           "check3_recall": {"summary": {"passed": True}}}
    assert P.decide_stage0_verdict(rec) == "FAIL_PARITY"
    rec["check2_masked_parity"]["passed"] = True
    assert P.decide_stage0_verdict(rec) == "PASS"
    assert P.decide_stage0_verdict({**rec, "completed": False}) == "INCOMPLETE"


def test_sliding_suffix_blocked_narrows_only_sliding_suffix_to_prefix_edges():
    m = P.tiny_gemma4_stage0()
    seen: dict[int, torch.Tensor | None] = {}
    layers = m.model.layers
    T, Pn, sw = 30, 20, 16
    x = torch.randint(3, 4096, (1, T), generator=torch.Generator().manual_seed(0))

    def rec(i):
        def hook(_mod, _a, kw):
            seen[i] = kw.get("attention_mask")
        return hook

    with torch.no_grad():
        with P.sliding_suffix_blocked(m, Pn):  # recorders registered after: they see the narrowed masks
            hs = [l.self_attn.register_forward_pre_hook(rec(i), with_kwargs=True) for i, l in enumerate(layers)]
            m(input_ids=x, use_cache=False)
        for h in hs:
            h.remove()
        stock: dict[int, torch.Tensor | None] = {}
        hs = [l.self_attn.register_forward_pre_hook(
            (lambda i: lambda _m, _a, kw: stock.__setitem__(i, kw.get("attention_mask")))(i), with_kwargs=True)
            for i, l in enumerate(layers)]
        m(input_ids=x, use_cache=False)
        for h in hs:
            h.remove()
    i, j = torch.arange(T)[:, None], torch.arange(T)[None, :]
    want = (j <= i) & (j > i - sw) & ~((i >= Pn) & (j < Pn))
    for idx, l in enumerate(layers):
        if l.self_attn.layer_type == "sliding_attention":
            assert torch.equal(seen[idx][0, 0].bool(), want)  # prefix/suffix sliding edges stock, suffix->prefix cut
        else:
            assert (seen[idx] is None and stock[idx] is None) or torch.equal(seen[idx], stock[idx])  # globals stock
    with pytest.raises(RuntimeError, match="cache-free"), torch.no_grad(), P.sliding_suffix_blocked(m, Pn):
        m(input_ids=x, use_cache=True, past_key_values=P.DynamicCache(config=m.config))


def test_uncached_arm_receives_full_prompt_ids_including_docs() -> None:
    """When cache is None (e.g. A_plus_B_only), run_oracle must feed p['ids'] (with A_i + B_i), never p['suffix']."""
    tok = P.SmokeTokenizer(4096)
    pr = P.ChatPrompter(tok, allow_fallback=True)
    worlds = P.pinned_shards()
    plan = P.plan_prompts(pr, worlds)
    p0 = plan["A_plus_B_only"]["prompts"]["2h0.0"]
    assert len(p0["prefix"]) > 0 and len(p0["ids"]) > len(p0["suffix"])
    seen: dict[str, list[int]] = {}

    class _SpyCanary:
        def __init__(self) -> None:
            self.rt = P._Runtime("cpu")
            self.deadline = P.Deadline(60.0)
            self.text_config = P.tiny_gemma4().config

        def prefill(self, ids, _tag):
            return P.DynamicCache(config=self.text_config)

        def new_cache(self):
            return P.DynamicCache(config=self.text_config)

        def generate(self, ids, _cache, tag):
            seen[tag] = list(ids)
            return {"tokens": [], "stopped": True, "thought": False, "truncated": False, "text": "x"}

    spy = _SpyCanary()
    orig_vcf = P.verify_cache_fork
    P.verify_cache_fork = lambda *_a, **_kw: {"passed": True}
    try:
        rec = P.new_receipt("smoke_tiny", max_seconds=60.0, per_burst=8, max_new_tokens=6)
        P.run_oracle(spy, worlds, plan, rec, lambda: None, parity_tol=1e-3)
    finally:
        P.verify_cache_fork = orig_vcf
    assert seen["A_plus_B_only_2h0.0"] == p0["ids"]
    assert seen["N16/full_corpus_oracle_2h0.0"] == plan["N16/full_corpus_oracle"]["prompts"]["2h0.0"]["suffix"]


# --------------------------------------------------------------------------- audit fixes: cache, stop, guards, exit


@pytest.mark.parametrize("prefix_len,suffix_len", [(10, 3), (20, 3), (20, 22), (40, 5)])
def test_cached_masked_stock_matches_cache_free_masked_stock(prefix_len, suffix_len):
    """Hybrid-cache masked stock (stock prefix prefill + fork, suffix + forced decodes through the hook) == the
    cache-free masked stock at every suffix + decode position: prefix < / > sliding_window (16), suffix < / > sw - 1
    (prefix keys still inside the evicting window during decode exercise the key-column mapping)."""
    m = P.tiny_gemma4_stage0()
    g = torch.Generator().manual_seed(prefix_len * 100 + suffix_len)
    prefix = torch.randint(3, 4096, (prefix_len,), generator=g).tolist()
    suffix = torch.randint(3, 4096, (suffix_len,), generator=g).tolist()
    dec = torch.randint(3, 4096, (20,), generator=g)  # 20 forced decodes walk the window past the prefix
    pr = P.ChatPrompter(SmokeTokenizer(), allow_fallback=True)
    kw = dict(rt=_Runtime("cpu"), deadline=P.Deadline(600), stop_ids={2}, thought_ids=set(), max_new_tokens=6,
              infer_backends=None)
    masked = P.MaskedStockCanary(m, prefix_len, pr, **kw)
    n_all = suffix_len + len(dec)
    with torch.no_grad():
        ref = masked.full_logits(torch.tensor([prefix + suffix + dec.tolist()]), n_all)[0]
        stock_ref = m(input_ids=torch.tensor([prefix + suffix + dec.tolist()]), use_cache=False,
                      logits_to_keep=n_all).logits[0]
        pre = P.Canary(m, pr, **kw).prefill(prefix, "pre")
        fork = P.fork_cache(pre)
        got = [masked.cached_logits(torch.tensor([suffix]), fork, suffix_len)[0]]
        got += [masked.fwd(t.view(1, 1), fork) for t in dec]
        got = torch.cat(got, 0)
    assert fork.get_seq_length() == prefix_len + n_all and pre.get_seq_length() == prefix_len
    assert float((got - ref).abs().max()) <= 1e-4 and torch.equal(got.argmax(-1), ref.argmax(-1))
    assert float((ref - stock_ref).abs().max()) > 1e-3  # the block is live (not a no-op)


def test_sliding_mask_width_mismatch_fails_closed():
    m = P.tiny_gemma4_stage0()
    pre = P.Canary(m, P.ChatPrompter(SmokeTokenizer(), allow_fallback=True), rt=_Runtime("cpu"), deadline=P.Deadline(60),
                   stop_ids={2}, thought_ids=set(), max_new_tokens=2, infer_backends=None).prefill(list(range(3, 23)), "p")
    with pytest.raises(RuntimeError, match="does not cover"), torch.no_grad():
        with P.sliding_suffix_blocked(m, 20, past_seen=7):  # wrong past_seen: the mask width disagrees
            m(input_ids=torch.tensor([[5, 6]]), past_key_values=pre, use_cache=True)


def test_decode_stops_at_every_token_and_admits_every_forward(monkeypatch):
    """A stop ID at token 2 ends decoding after exactly 2 forwards (never a forward after EOS); every forward is
    preceded by a full deadline_admit."""
    c = _canary(P.tiny_gemma4())  # stop_ids={2}, max_new_tokens=6
    script, calls, admits = [7, 2, 9, 9, 9, 9], [], []

    def fake_fwd(x, cache):
        calls.append(int(x.reshape(-1)[-1]))
        lg = torch.full((1, 4096), -1e9)
        lg[0, script[len(calls) - 1]] = 0.0
        return lg

    c.fwd = fake_fwd
    monkeypatch.setattr(P, "deadline_admit", lambda rt, label, dl: admits.append(label))
    rec = c.generate([5, 6], c.new_cache(), "g")
    assert len(calls) == 2 and len(admits) == 2 and rec["stopped"] and rec["tokens"] == [7]
    script[1], calls[:], admits[:] = 9, [], []
    rec = c.generate([5, 6], c.new_cache(), "g")
    assert len(calls) == 6 == len(admits) and rec["truncated"]  # no stop: max_new forwards, each admitted
    calls.clear()
    admits.clear()
    c.teacher_forced([5, 6], c.new_cache(), 3, "tf")
    assert len(admits) == 4  # suffix + 3 decodes: one admission per forward


class _FakeClock:
    def __init__(self):
        self.t = 1000.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += max(0.0, float(s))


def _fake_guard(**kw):
    """Guard stand-in with the real guard's sample-custody surface: a bounded deque, its lock and lifetime count, and
    an unlatched (always cooled) sticky-latch check."""
    kw.setdefault("latch_cooled", lambda label="", **_: True)
    return SimpleNamespace(samples=deque(maxlen=4096), _lock=threading.Lock(), _life_agg={"count": 0}, **kw)


def _tel(power_w: float, ts: float, temp_c: float = 60.0) -> GpuTelemetry:
    return GpuTelemetry(timestamp=ts, gpu_index=0, name="fake", temp_c=temp_c, power_w=power_w, vram_used_mib=1.0,
                        vram_total_mib=8.0, ac_online=True)


def _supervise(g: GpuThermalGuard) -> None:
    """Explicitly mocked supervision: these rigs script every sample on a fake clock, so a live watchdog thread is
    stood in for by one that reports itself running."""
    g._watchdog = SimpleNamespace(is_alive=lambda: True)
    g._active = True


def _real_guard_burst(monkeypatch, maxlen: int = 4):
    """A real GpuThermalGuard whose bounded `samples` deque holds `maxlen` entries, already wrapped around by
    pre-burst samples (the newest of which carries invalid power), plus a runtime driving guarded_burst."""
    clk = _FakeClock()
    monkeypatch.setattr(P, "time", SimpleNamespace(perf_counter=clk.now, monotonic=clk.now, sleep=clk.sleep))
    g = GpuThermalGuard()
    _supervise(g)
    g._max_samples = maxlen
    cool = _tel(50.0, 0.0)
    g.sample = lambda: cool  # hysteresis reads never touch nvidia-smi
    for i in range(maxlen + 2):  # wraps the deque; the newest pre-burst sample has 0 W (outside the burst)
        with g._lock:
            g._append_sample_locked(_tel(0.0 if i == maxlen + 1 else 50.0, float(i)))
    assert isinstance(g.samples, deque) and g.samples.maxlen == maxlen and len(g.samples) == maxlen
    rt = SimpleNamespace(guard=g, device="cpu", active_s=0.0, idle_s=0.0, _mark=clk.now(),
                         check_ram=lambda: 0.0, burst=contextlib.nullcontext, checkpoint=lambda label: None)

    def record(power_w):
        with g._lock:
            g._append_sample_locked(_tel(power_w, clk.now()))

    return g, rt, record, P.Deadline(10_000, clock=clk.now)


def test_burst_power_audit_reads_new_samples_from_a_wrapped_bounded_deque(monkeypatch):
    """Bounded deque at maxlen (len saturates, slicing raises TypeError): only samples recorded inside the burst are
    audited, identified by the guard's monotonic lifetime count, so a 0 W pre-burst sample never trips it."""
    g, rt, record, dl = _real_guard_burst(monkeypatch)
    with pytest.raises(TypeError):
        g.samples[1:]  # the bug this guards against: a deque cannot be sliced
    with P.guarded_burst(rt, "ok", dl):
        record(55.0)
        record(60.0)  # evicts two older samples; len(g.samples) stays 4
    assert len(g.samples) == 4
    seq0 = P._sample_snapshot(g)[0]
    record(70.0)
    assert [s.power_w for s in P._samples_since(g, seq0, "x")] == [70.0]
    assert P._samples_since(g, P._sample_snapshot(g)[0], "x") == []  # nothing new -> nothing (not the whole deque)


def test_burst_power_audit_flags_invalid_new_sample_after_wraparound(monkeypatch):
    g, rt, record, dl = _real_guard_burst(monkeypatch)
    with pytest.raises(P.ThermalAbortError, match="invalid GPU board power"), P.guarded_burst(rt, "bad", dl):
        record(55.0)
        record(float("nan"))
    g, rt, record, dl = _real_guard_burst(monkeypatch)  # the failed-burst path audits the same way
    with pytest.raises(P.ThermalAbortError, match="invalid GPU board power"), P.guarded_burst(rt, "bad", dl):
        record(0.0)
        raise ValueError("body failure")


def test_burst_power_audit_covers_the_admission_sample(monkeypatch):
    """The real guard records an admission sample inside burst().__enter__(); a 0 W admission reading is inside the
    audited window (start_seq is captured before entry), so the burst fails closed instead of letting it escape."""
    g, rt, record, dl = _real_guard_burst(monkeypatch)

    @contextlib.contextmanager
    def admitting_burst(power_w):
        record(power_w)  # admission sample, recorded before __enter__ returns
        yield

    rt.burst = lambda: admitting_burst(0.0)
    with pytest.raises(P.ThermalAbortError, match="invalid GPU board power"), P.guarded_burst(rt, "admit", dl):
        record(55.0)
    g, rt, record, dl = _real_guard_burst(monkeypatch)
    rt.burst = lambda: admitting_burst(55.0)  # a valid admission sample passes the same audit
    with P.guarded_burst(rt, "admit_ok", dl):
        record(60.0)


def test_burst_power_audit_fails_closed_when_new_samples_were_evicted(monkeypatch):
    g, rt, record, dl = _real_guard_burst(monkeypatch, maxlen=4)
    with pytest.raises(P.ThermalAbortError, match="evicted"), P.guarded_burst(rt, "long", dl):
        for _ in range(5):  # 5 new samples > maxlen 4: one was never audited
            record(55.0)


def test_cooldown_wait_is_never_active_time_and_counts_pauses(monkeypatch):
    """2.0 s of work + a 0.5 s in-burst thermal wait: active_s == 2.0 (the wait is thermal_wait_s, never active), the
    guard and runtime count the pause, and the duty rest owed is reduced by the wait (never double-charged)."""
    clk = _FakeClock()
    monkeypatch.setattr(P, "time", SimpleNamespace(perf_counter=clk.now, monotonic=clk.now, sleep=clk.sleep))
    cool, hot = (SimpleNamespace(temp_c=60.0, power_w=50.0, ac_online=True),
                 SimpleNamespace(temp_c=73.0, power_w=50.0, ac_online=True))
    seq = {"hot": 0, "bad": hot}

    def sample():
        if seq["hot"] > 0:
            seq["hot"] -= 1
            return seq["bad"]
        return cool

    guard = _fake_guard(sample=sample, soft_temp_c=72.0, resume_temp_c=68.0, max_temp_c=76.0,
                            require_ac=True, cooldown_pauses=0)
    rt = SimpleNamespace(guard=guard, device="cpu", active_s=0.0, idle_s=0.0, _mark=clk.now(),
                         check_ram=lambda: 0.0, burst=contextlib.nullcontext, checkpoint=lambda label: None)
    dl = P.Deadline(10_000, clock=clk.now)
    with P.guarded_burst(rt, "b", dl):
        seq["hot"] = 1  # the next admission sees 73 C, then cools after one 0.5 s poll
        P.deadline_admit(rt, "b_fwd", dl)
        clk.t += 2.0  # the forward
    assert rt.active_s == pytest.approx(2.0, abs=0.05)
    assert rt.thermal_wait_s == pytest.approx(0.5, abs=0.05)
    assert guard.cooldown_pauses >= 1 and rt.thermal_cooldown_pauses == 1 and rt.power_cooldown_pauses == 0
    assert rt.idle_s == pytest.approx(2.0 * 3 / 7 - 0.5, abs=0.05)  # rest owed minus the cooldown already taken
    tel = P.pacing_telemetry(rt)
    assert tel["thermal_wait_s"] == pytest.approx(0.5, abs=0.05) and tel["thermal_cooldown_pauses"] == 1
    # A power surge in a failed burst: still excluded from active, counted as a power pause.
    seq["bad"] = SimpleNamespace(temp_c=60.0, power_w=150.0, ac_online=True)  # > POWER_HIGH_W, not hot
    a0 = rt.active_s
    with pytest.raises(ValueError), P.guarded_burst(rt, "f", dl):
        seq["hot"] = 1
        P.deadline_admit(rt, "f_fwd", dl)
        clk.t += 1.0
        raise ValueError("body failure")
    assert rt.active_s - a0 == pytest.approx(1.0, abs=0.05) and rt.power_cooldown_pauses == 1
    assert guard.cooldown_pauses == 2


def test_failed_burst_drains_cuda_before_watchdog_release(monkeypatch):
    order: list[str] = []

    class _Cm:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            order.append("watchdog_stop")

    monkeypatch.setattr(P.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(P.torch.cuda, "synchronize", lambda *a: order.append("sync"))
    rt = SimpleNamespace(guard=None, device="cuda", check_ram=lambda: 0.0, burst=_Cm, checkpoint=lambda label: None)
    with pytest.raises(ValueError), P.guarded_burst(rt, "b", P.Deadline(60)):
        raise ValueError("body failure")
    assert order == ["sync", "watchdog_stop"]
    order.clear()

    def bad_sync(*a):
        order.append("sync")
        raise RuntimeError("CUDA error: illegal memory access")

    monkeypatch.setattr(P.torch.cuda, "synchronize", bad_sync)
    with pytest.raises(P.ThermalAbortError, match="drain"), P.guarded_burst(rt, "b", P.Deadline(60)):
        raise ValueError("body failure")
    assert order == ["sync", "watchdog_stop"]  # a failing drain still releases the watchdog


def test_stage0_pins_efficient_attention_only():
    assert P.stage0_sdpa_backends({"passing_backends": ["CUDNN_ATTENTION", "EFFICIENT_ATTENTION"]}) == \
        ["EFFICIENT_ATTENTION"]
    for bad in ({"passing_backends": ["CUDNN_ATTENTION"]}, {"passing_backends": []}, None):
        with pytest.raises(P.SdpaPreflightError):
            P.stage0_sdpa_backends(bad)


@pytest.mark.parametrize("verdict,completed,code", [("FAIL_PARITY", True, 1), ("FAIL_RECALL_GATE", True, 1),
                                                    ("INCOMPLETE", False, 1), ("PASS", True, 0)])
def test_stage0_cuda_exit_code_nonzero_unless_pass(monkeypatch, verdict, completed, code):
    r = P.new_stage0_receipt("stage0_cuda", max_seconds=60.0, per_burst=8, max_new_tokens=16)
    r.update({"completed": completed, "verdict": verdict, "incomplete_reason": None if completed else "x",
              "telemetry": {"wall_time_s": 1.0}, "check1_memory_none": {"passed": True},
              "check2_masked_parity": {"passed": verdict != "FAIL_PARITY"}})
    monkeypatch.setattr(P, "run_cuda", lambda args, deadline: r)
    assert P.main(["--stage0-global-gate", "--device", "cuda"]) == code


def test_duty_sleep_is_not_double_charged_when_the_deadline_expires(monkeypatch):
    """2.0 s of work, then the exit breathe owes ~0.857 s of duty sleep but the deadline expires after 0.5 s: the
    0.5 s duty sleep is idle_s only, never charged again as active by the failed-burst close."""
    clk = _FakeClock()
    monkeypatch.setattr(P, "time", SimpleNamespace(perf_counter=clk.now, monotonic=clk.now, sleep=clk.sleep))
    cool = SimpleNamespace(temp_c=60.0, power_w=50.0, ac_online=True)
    guard = _fake_guard(sample=lambda: cool, soft_temp_c=72.0, resume_temp_c=68.0, max_temp_c=76.0,
                            require_ac=True, cooldown_pauses=0)
    rt = SimpleNamespace(guard=guard, device="cpu", active_s=0.0, idle_s=0.0, _mark=clk.now(),
                         check_ram=lambda: 0.0, burst=contextlib.nullcontext, checkpoint=lambda label: None)
    dl = P.Deadline(2.5, clock=clk.now)
    with pytest.raises(P.DeadlineExceeded), P.guarded_burst(rt, "b", dl):
        clk.t += 2.0  # the forward
    assert rt.active_s == pytest.approx(2.0, abs=0.05)
    assert rt.idle_s == pytest.approx(0.5, abs=0.05)


def test_admit_drains_cuda_before_sampling_and_cooldown_sleep(monkeypatch):
    order: list[str] = []
    clk = _FakeClock()

    def sleep(s):
        order.append("sleep")
        clk.sleep(s)

    monkeypatch.setattr(P, "time", SimpleNamespace(perf_counter=clk.now, monotonic=clk.now, sleep=sleep))
    monkeypatch.setattr(P.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(P.torch.cuda, "synchronize", lambda *a: order.append("sync"))
    temps = [73.0, 60.0]

    def sample():
        order.append("sample")
        return SimpleNamespace(temp_c=temps.pop(0) if temps else 60.0, power_w=50.0, ac_online=True)

    guard = _fake_guard(sample=sample, soft_temp_c=72.0, resume_temp_c=68.0, max_temp_c=76.0,
                            require_ac=True, cooldown_pauses=0)
    rt = SimpleNamespace(guard=guard, device="cuda", active_s=0.0, idle_s=0.0, _mark=clk.now(),
                         checkpoint=lambda label: None)
    P.deadline_admit(rt, "fwd", P.Deadline(10_000, clock=clk.now))
    assert "sleep" in order and order[0] == "sync"
    assert order.index("sync") < order.index("sample") < order.index("sleep")
    assert rt.thermal_wait_s == pytest.approx(0.5, abs=0.05)


def _latch_rig(monkeypatch, script, *, read_s: float = 0.0, ram_s: float | None = None):
    """A real GpuThermalGuard (76 / 72 / 68 C, 56 / 52 / 50 GiB) and runtime on ONE fake clock shared by the probe,
    the guard and the Deadline. `script` = [(temp_c, power_w, ram_gib), ...]: the first entry is the watchdog sample
    already recorded when admission starts; every cooldown sleep records the next one (the last repeats), which is
    also the fresh host-RAM read. Every guard telemetry / host-RAM read costs `read_s` of fake time (host-RAM reads
    `ram_s` instead, when given), and host RAM is always the scripted value (never the machine's own)."""
    import atlas.gpu_guard as GG

    clk = _FakeClock()
    sleeps: list[tuple[float, float]] = []  # (start, end) of every cooldown sleep
    state = {"i": 0, "ram": script[0][2]}
    g = GpuThermalGuard(max_temp_c=76.0, soft_temp_c=72.0, resume_temp_c=68.0, max_ram_gib=56.0,
                        pace_ram_gib=52.0, resume_ram_gib=50.0)
    _supervise(g)

    def record():
        temp_c, power_w, ram = script[min(state["i"], len(script) - 1)]
        state["ram"] = ram
        with g._lock:
            g._append_sample_locked(_tel(power_w, clk.now(), temp_c), ram)

    def read_ram():
        clk.sleep(read_s if ram_s is None else ram_s)
        return state["ram"]

    def sleep(s):
        t = clk.now()
        clk.sleep(s)
        sleeps.append((t, clk.now()))
        state["i"] += 1
        record()

    ns = SimpleNamespace(perf_counter=clk.now, monotonic=clk.now, sleep=sleep)
    monkeypatch.setattr(P, "time", ns)
    monkeypatch.setattr(GG, "time", ns)
    monkeypatch.setattr(GG, "_host_ram_used_gib", read_ram)
    checkpoint = g.checkpoint

    def slow_checkpoint(label="", **kw):
        clk.sleep(read_s)
        return checkpoint(label, **kw)

    g.checkpoint = slow_checkpoint
    record()
    rt = SimpleNamespace(guard=g, device="cpu", active_s=0.0, idle_s=0.0, _mark=clk.now(),
                         checkpoint=lambda label: g.checkpoint(label))  # the runtime's watchdog check is a read too
    return g, rt, clk, sleeps, state


@pytest.mark.parametrize("script,cause", [
    # RAM 40 -> 53 -> 51 GiB during a 150 -> 100 W power cooldown: power releases at 100 W, but the host-RAM latch
    # still holds at 51 GiB (>= the 50 GiB resume); admitted only once RAM is strictly below resume.
    ([(60.0, 150.0, 40.0), (60.0, 130.0, 53.0), (60.0, 100.0, 51.0), (60.0, 100.0, 51.0), (60.0, 100.0, 49.0)],
     "latch"),
    # 60 -> 73 -> 68 C during the same power cooldown: never admitted at 68 C (== resume, still latched hot), only
    # strictly below it.
    ([(60.0, 150.0, 40.0), (73.0, 130.0, 40.0), (68.0, 100.0, 40.0), (68.0, 100.0, 40.0), (67.5, 100.0, 40.0)],
     "thermal"),
    # 73 C / 150 W -> 67 C / 130 W: thermal cools first, but the power excursion survives it; admitted only at
    # <= 110 W (never at 130 W or 115 W).
    ([(73.0, 150.0, 40.0), (67.0, 130.0, 40.0), (67.0, 130.0, 40.0), (66.0, 115.0, 40.0), (66.0, 110.0, 40.0)],
     "power"),
])
def test_admission_waits_until_every_cooldown_condition_clears_together(monkeypatch, script, cause):
    g, rt, clk, sleeps, state = _latch_rig(monkeypatch, script)
    held: list[tuple[bool, bool]] = []
    sleep = P.time.sleep
    P.time.sleep = lambda s: (held.append((g._latched_hot, g._latched_full)), sleep(s))
    order: list[str] = []
    P.deadline_admit(rt, "fwd", P.Deadline(10_000, clock=clk.now))
    order.append("forward")
    # Admitted on the first pass after the LAST scripted sample (the only one clearing every condition at once).
    assert state["i"] == len(script) - 1 == len(sleeps) and order == ["forward"]
    assert not g._latched_hot and not g._latched_full and g._trip_reason is None
    assert g.cooldown_pauses == 1 and rt.power_cooldown_pauses == 1
    assert rt.thermal_wait_s == pytest.approx(0.5 * len(sleeps))
    if cause == "latch":  # every wait at 51 GiB happened with the host-RAM latch still set
        assert rt.latch_cooldown_pauses == 1 and all(full for _, full in held[1:])
    if cause == "thermal":  # every wait at 68 C happened with the thermal latch still set
        assert all(hot for hot, _ in held[1:])
    if cause == "power":  # thermal pacing (73 -> 67 C) never erased the 150 W excursion
        assert rt.thermal_cooldown_pauses == 1


def test_power_excursion_during_the_previous_forward_survives_into_the_next_admission(monkeypatch):
    """The watchdog records 73 C / 150 W then 67 C / 130 W during a forward, so the latest sample already reads
    130 W at the next admission. The latches and sample cursor live on the runtime, so both samples are replayed in
    order: never admitted at 130 W or 120 W, only at <= 110 W. Exactly 140 W also latches (>= POWER_HIGH_W)."""
    g, rt, clk, sleeps, _ = _latch_rig(monkeypatch, [(60.0, 50.0, 40.0), (66.0, 120.0, 40.0), (66.0, 110.0, 40.0)])
    dl = P.Deadline(10_000, clock=clk.now)
    P.deadline_admit(rt, "fwd0", dl)
    assert sleeps == []  # clean: admitted at once
    with g._lock:  # the forward runs; the watchdog records the excursion after that admission
        g._append_sample_locked(_tel(150.0, clk.now(), 73.0), 40.0)
        g._append_sample_locked(_tel(130.0, clk.now(), 67.0), 40.0)
    P.deadline_admit(rt, "fwd1", dl)
    assert len(sleeps) == 2 and rt.power_cooldown_pauses == 1 and g.cooldown_pauses == 1
    g, rt, clk, sleeps, _ = _latch_rig(monkeypatch, [(60.0, P.POWER_HIGH_W, 40.0), (60.0, 110.0, 40.0)])
    P.deadline_admit(rt, "fwd", P.Deadline(10_000, clock=clk.now))
    assert len(sleeps) == 1 and rt.power_cooldown_pauses == 1


def test_a_sample_landing_during_the_latch_check_forces_a_fresh_pass(monkeypatch):
    """A 53 GiB watchdog sample lands right after guard.latch_cooled() confirmed: that pass is not one verified
    snapshot, so it never admits; the fresh pass sees the RAM latch and waits until RAM is below resume."""
    g, rt, clk, sleeps, state = _latch_rig(monkeypatch, [(60.0, 50.0, 40.0), (60.0, 50.0, 49.0)])
    confirm, fired = g.latch_cooled, []

    def racy(label="", **kw):
        ok = confirm(label, **kw)
        if not fired:
            fired.append(ok)
            state["ram"] = 53.0
            with g._lock:
                g._append_sample_locked(_tel(50.0, clk.now()), 53.0)
        return ok

    g.latch_cooled = racy
    P.deadline_admit(rt, "fwd", P.Deadline(10_000, clock=clk.now))
    assert fired == [True] and len(sleeps) == 1 and state["ram"] == 49.0
    assert not g._latched_full and rt.latch_cooldown_pauses == 1


def test_admission_fails_closed_when_a_latch_never_clears(monkeypatch):
    """RAM stuck at 51 GiB after a 53 GiB excursion (power long released): the forward is never reached, the guard
    latches a sticky trip and the wait ends exactly at the PACE_MAX_WAIT_S absolute bound."""
    g, rt, clk, sleeps, _ = _latch_rig(monkeypatch, [(60.0, 150.0, 40.0), (60.0, 100.0, 53.0), (60.0, 100.0, 51.0)])
    t0, reached = clk.now(), []
    with pytest.raises(P.ThermalAbortError, match="failed to cool"):
        P.deadline_admit(rt, "fwd", P.Deadline(10_000, clock=clk.now))
        reached.append("forward")
    assert reached == [] and g._latched_full and g._trip_reason is not None
    assert clk.now() - t0 == pytest.approx(P.PACE_MAX_WAIT_S)
    assert max(end for _, end in sleeps) <= t0 + P.PACE_MAX_WAIT_S + 1e-9


def test_admission_cooldown_is_bounded_by_an_absolute_monotonic_deadline(monkeypatch):
    """Slow telemetry (0.25 s per guard read) under a 3.05 s wall budget, power never cooling: no sleep ever runs
    past the absolute deadline (waits are clipped to end_mono - time.monotonic(), not summed from requested sleeps),
    DeadlineExceeded is raised and the forward is never reached. Here the last wait must be clipped to 0.3 s (a full
    0.5 s poll would end at 3.25 s) and the raise lands exactly at 3.05 s; a wait never eats the room one more pass
    of reads needs, so only a read slower than every earlier pass can overrun. guard.pace(), still used by other
    callers, is bounded the same way."""
    g, rt, clk, sleeps, _ = _latch_rig(monkeypatch, [(60.0, 150.0, 40.0)], read_s=0.25)
    t0, reached = clk.now(), []
    with pytest.raises(P.DeadlineExceeded):
        P.deadline_admit(rt, "fwd", P.Deadline(3.05, clock=clk.now))
        reached.append("forward")
    assert reached == [] and sleeps
    assert max(end for _, end in sleeps) <= t0 + 3.05 + 1e-9
    assert sleeps[-1][1] - sleeps[-1][0] == pytest.approx(0.3)
    assert clk.now() - t0 == pytest.approx(3.05)  # summed requested sleeps overran to 3.30 s
    # guard.pace(): a RAM latch stuck at 51 GiB, 0.5 s per cooldown check (checkpoint + RAM read).
    g, _, clk, sleeps, _ = _latch_rig(monkeypatch, [(60.0, 50.0, 53.0), (60.0, 50.0, 51.0)], read_s=0.25)
    t0 = clk.now()
    with pytest.raises(RuntimeError, match="failed to cool"):
        g.pace(sleep_s=1.5, max_wait_s=3.05)
    wait_start = t0 + 0.5  # after the initial (non-waiting) pace_check
    assert max(end for _, end in sleeps) <= wait_start + 3.05 + 1e-9  # summed sleeps would end at +3.55
    assert clk.now() - wait_start <= 3.05 + 1e-9  # no check starts (and no success returns) past the bound


def test_first_forward_replays_the_bursts_own_admission_samples(monkeypatch):
    """The burst's admission / watchdog samples read 73 C / 150 W then 67 C / 130 W before the FIRST forward of a
    fresh runtime: the admission cursor starts at the pre-admission sequence, so the 150 W excursion is replayed
    and the forward waits through 120 W, running only once power reads <= 110 W."""
    import atlas.gpu_guard as GG

    g, rt, clk, sleeps, _ = _latch_rig(monkeypatch, [(60.0, 50.0, 40.0), (66.0, 120.0, 40.0), (66.0, 110.0, 40.0)])
    monkeypatch.setattr(GG, "query_gpu_telemetry", lambda **_: _tel(50.0, clk.now()))  # pre-burst cooldown read

    @contextlib.contextmanager
    def burst():  # guard admission + watchdog: the excursion is recorded inside cm.__enter__()
        with g._lock:
            g._append_sample_locked(_tel(150.0, clk.now(), 73.0), 40.0)
            g._append_sample_locked(_tel(130.0, clk.now(), 67.0), 40.0)
        yield

    rt.burst, rt.check_ram = burst, lambda: 10.0
    ran: list[int] = []
    P._in_burst(rt, "b", P.Deadline(10_000, clock=clk.now), lambda: ran.append(len(sleeps)))
    assert ran == [2] and rt.power_cooldown_pauses == 1  # blocked at 130 W and 120 W; ran at 110 W


class _FakeModel:
    """Records every .to(device) call and the number of cooldown sleeps already taken when it happened."""

    def __init__(self, sleeps: list) -> None:
        self.sleeps, self.calls = sleeps, []

    def to(self, device):
        self.calls.append((device, len(self.sleeps)))
        return self


def _transfer_rig(monkeypatch, script, entry, *, max_seconds: float = 10_000.0, entry_cost_s: float = 0.0):
    """_latch_rig runtime whose pre-burst cooldown read is cool, but whose burst records the `entry` (temp_c, power_w)
    watchdog samples inside cm.__enter__() and spends `entry_cost_s` there: the reading or deadline expiry lands
    AFTER burst entry, so only an admission between entry and model.to() can refuse the transfer."""
    import atlas.gpu_guard as GG

    g, rt, clk, sleeps, _ = _latch_rig(monkeypatch, script)
    monkeypatch.setattr(GG, "query_gpu_telemetry", lambda **_: _tel(50.0, clk.now()))

    @contextlib.contextmanager
    def burst():
        clk.t += entry_cost_s
        with g._lock:
            for temp_c, power_w in entry:
                g._append_sample_locked(_tel(power_w, clk.now(), temp_c), 40.0)
        yield

    rt.burst, rt.check_ram = burst, lambda: 10.0
    return g, rt, sleeps, _FakeModel(sleeps), P.Deadline(max_seconds, clock=clk.now)


@pytest.mark.parametrize("entry,cooled", [((73.0, 50.0), (67.5, 50.0)),  # hot at entry: waits until < 68 C
                                          ((60.0, 150.0), (60.0, 100.0))])  # 150 W at entry: waits until <= 110 W
def test_model_to_transfer_waits_out_a_hot_entry_reading_then_runs_once(monkeypatch, entry, cooled):
    _, rt, sleeps, model, dl = _transfer_rig(monkeypatch, [(60.0, 50.0, 40.0), (*entry, 40.0), (*cooled, 40.0)],
                                             [entry])
    assert P.admitted_model_to(model, rt, dl) is model
    assert model.calls == [("cuda", 2)]  # exactly one transfer, only after the cooldown cleared
    assert rt.thermal_cooldown_pauses + rt.power_cooldown_pauses == 1


@pytest.mark.parametrize("entry", [(73.0, 50.0), (60.0, 150.0)])
def test_model_to_transfer_refused_when_a_hot_entry_reading_never_clears(monkeypatch, entry):
    """A hot / high-power watchdog sample recorded after burst entry that never clears: admission fails closed at
    the absolute cooldown bound and model.to() is never reached."""
    g, rt, _, model, dl = _transfer_rig(monkeypatch, [(60.0, 50.0, 40.0), (*entry, 40.0)], [entry])
    with pytest.raises(P.ThermalAbortError, match="failed to cool"):
        P.admitted_model_to(model, rt, dl)
    assert model.calls == [] and g._trip_reason is not None


def test_model_to_transfer_refused_when_the_deadline_expires_after_burst_entry(monkeypatch):
    """The wall deadline is spent inside burst entry (a cool reading): the transfer never starts."""
    _, rt, _, model, dl = _transfer_rig(monkeypatch, [(60.0, 50.0, 40.0)], [(60.0, 50.0)], max_seconds=5.0,
                                        entry_cost_s=10.0)
    with pytest.raises(P.DeadlineExceeded):
        P.admitted_model_to(model, rt, dl)
    assert model.calls == []


def test_run_cuda_routes_the_model_transfer_through_admission():
    import inspect

    src = inspect.getsource(P.run_cuda)
    assert "admitted_model_to(model, rt_, deadline)" in src and "model.to(" not in src


def test_watchdog_trip_without_a_sample_blocks_admission(monkeypatch):
    """A watchdog failure right after the latch check publishes a sticky trip WITHOUT recording a sample: no late
    sample exists, but the trip is read together with the sample sequence under the guard lock, so admission fails
    closed instead of returning."""
    g, rt, clk, _, _ = _latch_rig(monkeypatch, [(60.0, 50.0, 40.0)])
    confirm = g.latch_cooled

    def tripping(label="", **kw):
        ok = confirm(label, **kw)
        g._latch("GPU watchdog failed (fail-closed): telemetry error")
        return ok

    g.latch_cooled = tripping
    reached = []
    with pytest.raises(P.ThermalAbortError, match="watchdog tripped during admission"):
        P.deadline_admit(rt, "fwd", P.Deadline(10_000, clock=clk.now))
        reached.append("forward")
    assert reached == [] and g._life_agg["count"] == 1


def test_admission_never_runs_past_either_absolute_bound(monkeypatch):
    """(a) 0.25 s host-RAM reads alone under a 3.05 s wall budget, power never cooling: a wait never eats the room
    one more pass needs, so DeadlineExceeded lands at 3.05 s, never 3.25 s. (b) Power cools at 59.5 s, but that
    pass's RAM read stalls 1.1 s: the cooled pass completes 60.6 s into the 60 s cooldown cap and is NOT admitted
    (sticky ThermalAbortError), since both bounds are re-checked right before a successful admission."""
    import atlas.gpu_guard as GG

    g, rt, clk, sleeps, _ = _latch_rig(monkeypatch, [(60.0, 150.0, 40.0)], ram_s=0.25)
    t0 = clk.now()
    with pytest.raises(P.DeadlineExceeded):
        P.deadline_admit(rt, "fwd", P.Deadline(3.05, clock=clk.now))
    assert clk.now() - t0 <= 3.05 + 1e-9 and max(end for _, end in sleeps) <= t0 + 3.05 + 1e-9
    n = 119  # 119 polls of 0.5 s: the 100 W sample lands at 59.5 s
    g, rt, clk, sleeps, state = _latch_rig(monkeypatch, [(60.0, 150.0, 40.0)] * n + [(60.0, 100.0, 40.0)])

    def stalling_ram():
        clk.sleep(1.1 if state["i"] >= n else 0.0)
        return state["ram"]

    monkeypatch.setattr(GG, "_host_ram_used_gib", stalling_ram)
    t0, reached = clk.now(), []
    with pytest.raises(P.ThermalAbortError, match="failed to cool"):
        P.deadline_admit(rt, "fwd", P.Deadline(10_000, clock=clk.now))
        reached.append("forward")
    assert reached == [] and len(sleeps) == n and g._trip_reason is not None
    assert clk.now() - t0 == pytest.approx(P.PACE_MAX_WAIT_S + 0.6)


def test_admission_rechecks_both_bounds_under_the_final_lock(monkeypatch):
    """Power cools at 59.5 s and that pass's RAM read ends at 59.999 s, so the pre-lock check passes; waiting 2 ms
    for the guard lock carries the decision to 60.001 s, past the 60 s cap: not admitted, sticky trip."""
    import atlas.gpu_guard as GG

    n = 119  # 119 polls of 0.5 s: the 100 W sample lands at 59.5 s
    g, rt, clk, _, state = _latch_rig(monkeypatch, [(60.0, 150.0, 40.0)] * n + [(60.0, 100.0, 40.0)])
    stalled, armed, samples_since = [], [], P._samples_since

    def stalling_ram():
        if state["i"] >= n and not stalled:
            stalled.append(clk.sleep(0.499))
        return state["ram"]

    def spy(*a, **kw):  # the post-latch-check audit of the stalled pass arms one contended lock wait
        out = samples_since(*a, **kw)
        if stalled and not armed:
            armed.append(True)
        return out

    class _Contended:
        def __init__(self, lock):
            self.lock = lock

        def __enter__(self):
            if armed == [True]:
                armed.append(clk.sleep(0.002))
            return self.lock.__enter__()

        def __exit__(self, *exc):
            return self.lock.__exit__(*exc)

    monkeypatch.setattr(GG, "_host_ram_used_gib", stalling_ram)
    monkeypatch.setattr(P, "_samples_since", spy)
    g._lock = _Contended(g._lock)
    t0, reached = clk.now(), []
    with pytest.raises(P.ThermalAbortError, match="failed to cool"):
        P.deadline_admit(rt, "fwd", P.Deadline(10_000, clock=clk.now))
        reached.append("forward")
    assert reached == [] and len(armed) == 2 and g._trip_reason is not None
    assert clk.now() - t0 == pytest.approx(P.PACE_MAX_WAIT_S + 0.001)


def test_a_late_watchdog_sample_retry_never_starts_a_pass_that_cannot_finish(monkeypatch):
    """A watchdog sample lands during every latch check (0.32 s of host-RAM reads per pass) under a 3.05 s wall
    budget: the pass ending at 2.78 s has 0.27 s left, less than one pass, so admission waits out the remainder and
    raises DeadlineExceeded at 3.05 s instead of starting a re-pass that would end at 3.10 s."""
    g, rt, clk, sleeps, _ = _latch_rig(monkeypatch, [(60.0, 50.0, 40.0)], ram_s=0.32)
    confirm = g.latch_cooled

    def racy(label="", **kw):
        ok = confirm(label, **kw)
        with g._lock:
            g._append_sample_locked(_tel(50.0, clk.now()), 40.0)
        return ok

    g.latch_cooled = racy
    dl, t0 = P.Deadline(3.05, clock=clk.now), clk.now()
    clk.sleep(0.22)  # passes then end at 0.54, 0.86, ..., 2.78 s
    with pytest.raises(P.DeadlineExceeded):
        P.deadline_admit(rt, "fwd", dl)
    assert sleeps and sleeps[-1][0] - t0 == pytest.approx(2.78)
    assert clk.now() - t0 == pytest.approx(3.05)


def test_admission_latch_check_starts_no_read_past_the_wall_deadline(monkeypatch):
    """3.05 s wall budget: the guard latch check is entered at 3.049 s and waits 2 ms for the guard lock (to
    3.051 s). The admission bound is propagated into latch_cooled(), so neither its GPU check nor its host-RAM
    read starts past 3.05 s; admission raises DeadlineExceeded with no forward."""
    import atlas.gpu_guard as GG

    g, rt, clk, sleeps, state = _latch_rig(monkeypatch, [(60.0, 150.0, 40.0)])
    reads: list[tuple[str, float]] = []  # (kind, start) of every guard GPU check / host-RAM read
    armed: list[bool] = []
    confirm, checkpoint = g.latch_cooled, g.checkpoint

    def ram():
        reads.append(("ram", clk.now()))
        return state["ram"]

    def spy_checkpoint(label="", **kw):
        reads.append(("gpu", clk.now()))
        return checkpoint(label, **kw)

    def latch(label="", **kw):
        armed.append(True)  # the latch check's first guard-lock acquisition is contended
        try:
            return confirm(label, **kw)
        finally:
            armed.clear()

    class _Contended:
        def __init__(self, lock):
            self.lock = lock

        def __enter__(self):
            if armed == [True]:
                armed.append(clk.sleep(0.002))
            return self.lock.__enter__()

        def __exit__(self, *exc):
            return self.lock.__exit__(*exc)

    monkeypatch.setattr(GG, "_host_ram_used_gib", ram)
    g.checkpoint, g.latch_cooled, g._lock = spy_checkpoint, latch, _Contended(g._lock)
    dl, t0 = P.Deadline(3.05, clock=clk.now), clk.now()
    clk.sleep(3.049)  # admission (and its latch check) starts at 3.049 s
    reached = []
    with pytest.raises(P.DeadlineExceeded):
        P.deadline_admit(rt, "fwd", dl)
        reached.append("forward")
    assert reached == [] and sleeps == [] and clk.now() - t0 == pytest.approx(3.051)
    assert reads and all(start - t0 < 3.05 for _, start in reads), reads
    assert not any(kind == "ram" and start - t0 > 3.05 - 1e-9 for kind, start in reads)


def test_host_ram_ceiling_is_50_si_gb_and_fails_closed(monkeypatch):
    assert P.MAX_HOST_RAM_GIB * (1024 ** 3) <= 50e9 + 1
    assert P.MAX_HOST_RAM_GIB == pytest.approx(46.566, abs=1e-3)
    entered: list[bool] = []

    @contextlib.contextmanager
    def burst():
        entered.append(True)
        yield

    rt = SimpleNamespace(guard=None, device="cpu", check_ram=lambda: 47.0, burst=burst, checkpoint=lambda label: None)
    with pytest.raises(P.ThermalAbortError, match="host RAM"), P.guarded_burst(rt, "b", P.Deadline(60)):
        pass
    assert entered == []  # rejected before the burst is entered
    rt.check_ram = lambda: 46.5  # admitted under the SI ceiling (and would be under 50 GiB too)
    with P.guarded_burst(rt, "b", P.Deadline(60)):
        pass
    assert entered == [True]
    with pytest.raises(P.AdmissionError, match="host RAM"):
        P.check_host_ram_ceiling(47.0, "admission")
    assert P.check_host_ram_ceiling(46.5, "admission") == 46.5
    # Pre-load headroom at the probe's ceiling: 47.0 GiB used passes the old 50 GiB limit, fails the SI one.
    import atlas.benchmarks.eval_gated_reader_swap as S
    import atlas.benchmarks.eval_neighbor_ctx_kv as N
    monkeypatch.setattr(N, "_host_ram_gb", lambda: (47.0, 10.0))
    monkeypatch.setattr(N, "est_cpu_load_gb", lambda *a: 0.0)
    assert N.check_load_headroom("x", "cuda", torch.bfloat16) == (47.0, 0.0)
    with pytest.raises(RuntimeError, match="fail-closed"):
        N.check_load_headroom("x", "cuda", torch.bfloat16, max_used_gb=P.MAX_HOST_RAM_GIB)
