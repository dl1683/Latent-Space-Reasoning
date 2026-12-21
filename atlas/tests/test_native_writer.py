"""Cache and tensor contract for private world proposals. No donor inference."""
from dataclasses import replace
import json
import os
import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from atlas.benchmarks import native_answer_loss as native
from atlas.benchmarks.native_answer_loss import WorldBatch, world_gradients, write_world
from atlas.kv_reader import CHAT_QUERY_TAIL, CHAT_SINK_PREFIX, NativeKvReader, serialize_exact_prefix_units


class NativeWriterTests(unittest.TestCase):
    def test_additive_writer_mass_and_private_bias_use_the_same_memory(self):
        from torch import nn
        from atlas.gated_reader import (GatedLatentReader, LatentMemoryInput, capture_memory_attention_mass,
                                        compute_refractory_bias, with_refractory_bias)

        # A recording attention hook with the 8B projection shapes. No donor forward.
        class Recorder(nn.Module):
            def forward(self, hidden_states, use_cache=False):
                return self.layers[0].self_attn(hidden_states)

        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(37)
            recorder = Recorder()
            recorder.config = SimpleNamespace(num_hidden_layers=36, hidden_size=4096, num_attention_heads=32)
            recorder.layers = nn.ModuleList(nn.Module() for _ in range(36))
            attn = recorder.layers[0].self_attn = nn.Identity()
            attn.head_dim, attn.num_key_value_groups, attn.scaling = 128, 4, 128 ** -.5
            attn.q_norm, attn.k_norm, attn.q_proj = nn.Identity(), nn.Identity(), nn.Identity()
            attn.k_proj = nn.Linear(4096, 1024, bias=False)
            attn.v_proj = nn.Linear(4096, 1024, bias=False)
            attn.o_proj = nn.Linear(4096, 4096, bias=False)
            x = torch.randn(2, 3, 4096)
            memory = LatentMemoryInput(global_slots=torch.randn(1, 32, 512))
            for null in (False, True):
                gated = GatedLatentReader(recorder, 512, attach_layers=(0,), use_null_slot=null).eval()
                adapter = gated.adapters["0"]
                adapter.gate.copy_(torch.tensor([0., -.8, .15, 0.] * 8))
                if null:
                    adapter.null_logit.fill_(1.)
                plain = gated.trunk_forward(x, memory=memory)
                with capture_memory_attention_mass(gated) as masses:
                    observed = gated.trunk_forward(x, memory=memory)
                self.assertTrue(torch.equal(plain, observed))
                self.assertEqual(len(masses), 1)
                with capture_memory_attention_mass(gated, gate_weighted=True) as weighted:
                    self.assertTrue(torch.equal(plain, gated.trunk_forward(x, memory=memory)))
                self.assertFalse(weighted[0].requires_grad)
                self.assertFalse(torch.allclose(compute_refractory_bias(weighted, 3.),
                                                compute_refractory_bias(masses, 3.)))
                bias = compute_refractory_bias(masses, 3., protected_slots=[0])
                changed = with_refractory_bias(memory, bias)
                with capture_memory_attention_mass(gated) as second:
                    result = gated.trunk_forward(x, memory=changed)
                self.assertFalse(torch.equal(result, plain))
                self.assertIsNone(memory.slot_bias)
                k, v = adapter.project_memory_kv(attn, memory.global_slots, None)
                logits = x.reshape(2, 3, 32, 128).transpose(1, 2) @ k.transpose(-1, -2) * attn.scaling
                for offset, captured, output in ((0., masses, plain), (bias[:, None, None], second, result)):
                    z = logits + offset
                    if null:
                        z = torch.cat((z, torch.ones_like(z[..., :1])), dim=-1)
                    probs = z.softmax(-1)[..., :32]
                    torch.testing.assert_close(captured[0], probs[:, :, -1].mean(1))
                    if captured is masses:
                        expected = (probs[:, :, -1] * adapter.gate.tanh().abs()[None, :, None]).mean(1)
                        torch.testing.assert_close(weighted[0], expected)
                    delta = (probs @ v) * adapter.gate.tanh()[None, :, None, None]
                    torch.testing.assert_close(output, x + attn.o_proj(delta.transpose(1, 2).reshape_as(x)))
                with capture_memory_attention_mass(gated) as failed:
                    with self.assertRaisesRegex(ValueError, "batch"):
                        gated.trunk_forward(x, memory=with_refractory_bias(memory, torch.ones(3, 32)))
                self.assertEqual(failed, [])
                self._check_rank_feedback_scope(gated, memory, x[:1])
                adapter.gate.zero_()
                with capture_memory_attention_mass(gated, gate_weighted=True) as closed:
                    gated.trunk_forward(x, memory=memory)
                self.assertEqual(closed, [])
                self._check_rank_feedback_scope(gated, memory, x[:1], closed=True)
                gated.remove_hooks()

    def _check_rank_feedback_scope(self, gated, memory, x, closed=False):
        from atlas.benchmarks.native_session import NativeSession
        from atlas.custody import Pin
        from atlas.gated_reader import capture_memory_attention_mass, compute_refractory_bias

        reader = self.reader
        reader.model = gated.base_model
        reader.sink_prefix, reader.device = CHAT_SINK_PREFIX, "cpu"
        reader.tokenizer = Mock(return_value={"input_ids": torch.tensor([[42]])})
        harness = NativeSession(reader, gated, SimpleNamespace(training=False, transition=None, seeds=memory.global_slots),
                                max_total_tokens=128)
        resident = gated.prepare_memory(memory)
        seen = []

        def record(r, g, bank, prepared, ids, transition, k):
            seen.append(prepared)
            g.trunk_forward(x, memory=prepared)
            return ()

        binding = Mock()
        binding.value_index.rank.side_effect = record
        world = SimpleNamespace(binding=binding, bank=None, version="original", memory=resident)
        self.assertTrue(harness._worlds.publish(harness._worlds.head(), Pin(0, 1, world)))
        if closed:
            _, again = harness.rank_with_followup("First?", version="original", gamma=2., gate_weighted=True)
            again("Next?")
            self.assertIs(seen[-1], resident)
            with self.assertRaisesRegex(ValueError, "gamma"):
                harness.rank_with_followup("First?", version="original", gamma=-1., gate_weighted=True)
            return
        with capture_memory_attention_mass(gated) as reference:
            gated.trunk_forward(x, memory=resident)
        _, again = harness.rank_with_followup("First?", version="original", gamma=2.)
        again("Next?")
        torch.testing.assert_close(seen[-1].slot_bias, compute_refractory_bias(reference, 2.))
        with capture_memory_attention_mass(gated, gate_weighted=True) as weighted:
            gated.trunk_forward(x, memory=resident)
        _, weighted_again = harness.rank_with_followup("First?", version="original", gamma=2., gate_weighted=True)
        weighted_again("Next?")
        torch.testing.assert_close(seen[-1].slot_bias, compute_refractory_bias(weighted, 2.))
        self.assertFalse(torch.allclose(seen[-1].slot_bias, seen[-3].slot_bias))
        seen.clear()
        self.assertIsNone(resident.slot_bias)

        # A completed layer call can still be rejected by the final Atlas check.
        binding.validate.side_effect = [None, RuntimeError("retired Atlas")]
        with capture_memory_attention_mass(gated) as outer, self.assertRaisesRegex(RuntimeError, "retired"):
            harness.rank_with_followup("Rejected?", version="original", gamma=2.)
        self.assertEqual(outer, [])
        self.assertEqual(len(seen), 1)
        newer = SimpleNamespace(version="replacement")
        self.assertTrue(harness._worlds.publish(harness._worlds.head(), Pin(0, 2, newer)))
        with self.assertRaisesRegex(RuntimeError, "retired"):
            again("Next?")
        self.assertEqual(len(seen), 1)

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_foreign_replay_swaps_only_memory_on_one_target_table(self):
        self._check_foreign_replay(False)

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_packed_foreign_replay_holds_window_lengths_fixed(self):
        self._check_foreign_replay(True)

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_foreign_replay_adds_independent_prefix_free_reader(self):
        self._check_foreign_replay(False, trained_off=SimpleNamespace(training=False))

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_feedback_diagnostics_preserve_all_four_pooled_arms(self):
        self._check_foreign_replay(False, trained_off=SimpleNamespace(training=False), diagnostics=True)

    def test_weighted_replay_pairs_verified_reads_and_charges_both_rankings(self):
        from contextlib import nullcontext
        from atlas.benchmarks import native_session as session, native_musique_navigation as replay

        data = {str(i): f"harbor terminal {i:02d}".encode() for i in range(20)}
        atlas = replay.Atlas()
        atlas.maintain(add_or_edit_sources=list(data.items()))
        index = replay.NavigationIndex(replay.FollowIndex(tuple(atlas.snapshot.pointers), data))
        row = index.shortlist("harbor", 16384, "two_pass", False, max_opens=16)
        seed = row[0]
        missing = next(p for p in index.pointers if p not in row)
        panel = data, [("harbor", {seed.source_id, missing.source_id})], set()
        harness = object.__new__(session.NativeSession)
        harness._gated = object()
        harness.invalidate = Mock()
        calls = []

        def capture(gated, *, gate_weighted):
            return nullcontext([torch.arange(32).float().roll(int(gate_weighted))])

        def rank(prompt, *, cost, refractory_bias=None, **kwargs):
            calls.append(prompt)
            cost.update(prompt_tokens=len(prompt), feedback_positions=2)
            if refractory_bias is not None and refractory_bias[0] < 0:
                return (missing,)
            return (seed,)

        harness._rank = rank
        with patch.object(replay, "_panel", return_value=panel), \
                patch.object(replay, "_measure_load", return_value=("v", dict(resident_prefix_bytes=0))), \
                patch("atlas.gated_reader.capture_memory_attention_mass", capture):
            result = replay.run(None, session=harness, follow=True, refractory_gamma=2.)
            self.assertEqual(calls, ["harbor", replay.follow_prompt("harbor", data[seed.source_id])] * 4)
            meters = result["reader_cost"]["ranks"]
            self.assertEqual(sum(m["calls"] for m in meters.values()), 8)
            self.assertEqual(meters["read_weighted"]["prompt_tokens"], len(calls[1]))
            for suffix in ("", "_reserved"):
                arm = result["arms"]["read_weighted" + suffix]
                for ref in ("read_uniform", "read_matched"):
                    self.assertEqual(arm[ref + suffix + "_wins_losses"], [1, 0])
            self.assertEqual(result["arms"]["read_weighted_reserved"]["opens"], 16)
            self.assertEqual(result["reserved_by_seed"]["read_weighted_reserved"]
                             ["read_uniform_reserved"]["support_seed"]["wins"], 1)
            same = replay.run(None, session=harness, follow=True, refractory_gamma=0.)
            self.assertEqual(same["arms"]["read_weighted"]["read_matched_wins_losses"], [0, 0])
            with patch.object(harness, "_rank_with_followup", return_value=((missing,), None)), \
                    self.assertRaisesRegex(RuntimeError, "initial ranking"):
                replay.run(None, session=harness, follow=True, refractory_gamma=2.)
            with patch.object(harness, "_rank_with_followup", return_value=((seed,), lambda _: (missing,))), \
                    self.assertRaisesRegex(RuntimeError, "zero bias"):
                replay.run(None, session=harness, follow=True, refractory_gamma=0.)

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_pointer_pause_reuses_foreign_and_target_slots_without_transition(self):
        self._check_foreign_replay(False, pause=True)

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_foreign_replay_latent_follow_charges_only_actual_second_calls(self):
        self._check_foreign_replay(False, adaptive=True)

    def _check_foreign_replay(self, packed, trained_off=None, diagnostics=False, pause=False, adaptive=False):
        from atlas.benchmarks import native_session as session, native_musique_navigation as replay
        from atlas.benchmarks.native_value_index import ValueIndex

        reader, _ = self._recording_reader()
        target = {"a": b"title\n" + b" ocean" * 130, "b": b"title\n" + b" forest" * 130}
        foreign = {"c": b"title\n" + b" city" * 130, "d": b"title\n" + b" river" * 130,
                   "0": b"other\n" + b" ocean" * 130}
        params = SimpleNamespace(training=False, seeds=self.seeds, project=None, transition=lambda h: h)
        harness = session.NativeSession(reader, self.gated, params, max_total_tokens=256,
                                        slot_only_max_corpus_tokens=1024, pack_documents=packed)
        reader._prefill_cpu_ids = lambda w: (None, w.float()[None, :, :, None].expand(1, 8, -1, 128),
                                              w.shape[1])
        other, matched = object(), object()
        self.gated.prepare_memory.side_effect = [other, matched]
        seen = []

        def panel(path, number, title_last, *, seed_distractors=None, development=False, foreign_pool=None):
            if development:
                foreign_pool.update(foreign)
            if seed_distractors is not None:
                seed_distractors.append({"b"})
            return (foreign if number else target), [("ocean", {"a"})], set()

        def rank(table, r, g, bank, memory, ids, transition, k):
            self.assertIsNone(bank)
            self.assertIs(transition, params.transition if adaptive or len(seen) < 6 else trained_off)
            self.assertEqual({p.source_id for p in table.pointers}, set(target))
            seen.append((table, memory, ids))
            return tuple(p for p in table.pointers if p.source_id == "a") if memory is matched else ()

        def readout(*args, step_diagnostics=False, pause=False, joint_index=None):
            if joint_index is not None:
                self.assertIs(joint_index.center, args[0].center)
                pooled = rank(*args)
                return dict(pointers=pooled, joint=dict(pointers=pooled, table_bytes=joint_index.rows.nbytes))
            if pause:
                self.assertIsNone(args[-2])
                result = rank(*args)
                return dict(pointers=() if args[4] is matched else result)
            self.assertTrue(step_diagnostics)
            pooled = rank(*args)
            alternate = tuple(p for p in args[0].pointers if p.source_id == "b")
            return dict(pointers=pooled, feedback_step_rankings=(
                dict(pointers=alternate), dict(pointers=alternate)))

        with patch.object(replay, "_panel", panel), patch.object(ValueIndex, "rank", rank), \
                patch.object(ValueIndex, "readout", readout), \
                patch.object(session, "write_world", return_value=torch.ones(1, 32, 512)):
            report = replay.run(None, session=harness, foreign=True, follow=True, reach=True,
                                development=adaptive, latent_follow=adaptive, prefix_diagnostics=adaptive,
                                phrase_graph=adaptive, joint_values=adaptive, short_budget_replay=adaptive,
                                trained_off=trained_off, step_diagnostics=diagnostics, include_pause=pause)
        if adaptive:
            short = report["short_budget_replay"]["arms"]
            self.assertEqual(short["joint_matched"]["joint_off_wins_losses"], [1, 0])
            self.assertEqual(short["joint_matched_two_pass"]["matched_two_pass_wins_losses"], [0, 0])
            self.assertEqual(report["arms"]["joint_direct_off_reserved"]["phrase_reserved_wins_losses"], [0, 0])
            # Only matched supplied a first hit. All shared arms must abstain.
            ranks = report["reader_cost"]["ranks"]
            self.assertEqual(ranks["adaptive_matched"]["calls"], 1)
            self.assertEqual(ranks["adaptive_matched"]["prompt_tokens"], seen[3][2].numel())
            self.assertEqual([m for _, m, _ in seen], [None, None, matched, matched, matched, other, other])
            self.assertEqual(sum(r["calls"] for r in ranks.values()), 7)
            links = report["reader_cost"]["neighbors"]
            self.assertEqual(set(links), {"adaptive_value", "adaptive_lexical", "adaptive_bm25", "adaptive_query_only"})
            self.assertEqual([meter["calls"] for meter in links.values()], [1, 1, 1, 1])
            self.assertEqual(report["arms"]["shared_matched"]["abstentions"], 1)
            self.assertEqual(report["arms"]["adaptive_matched"]["all_complete"], 1)
            self.assertIsNone(harness._worlds.head().payload)
            return
        if diagnostics:
            self.assertEqual(report["feedback_coverage"].keys(), report["reader_cost"]["ranks"].keys())
            self.assertEqual(sum(c["calls"] for c in report["feedback_coverage"].values()), 8)
        else:
            self.assertNotIn("feedback_coverage", report)
        drift = report["proposal_drift"]["support"]["arms"]
        for arm in ("matched", "off", "foreign"):
            self.assertEqual((drift[arm]["before"], drift[arm]["after"]), (int(arm == "matched"),) * 2)
        expected = [None, None, matched, matched, other, other]
        if pause:
            expected *= 2
            comparisons = report["pause_comparison"]
            self.assertEqual(len(comparisons), 4)
            self.assertEqual(comparisons["matched"]["feedback_only"], 1)
            self.assertEqual(comparisons["read_matched"]["feedback_only"], 0)
            self.assertEqual(comparisons["read_matched_reserved"]["feedback_only"], 0)
            self.assertEqual(comparisons["matched"]["feedback_vs_pause"]["matched"], dict(wins=1, losses=0))
        if trained_off is not None:
            expected.extend([None, None])
            self.assertEqual(report["arms"]["matched"]["trained_off_wins_losses"], [1, 0])
            self.assertIn("read_trained_off_reserved", report["reserved_by_seed"]["read_matched_reserved"])
            self.assertIn("read_trained_off_reserved", report["exclusive_reads"])
            self.assertIn("seed_trained_off_reserved", report["exclusive_reads"])
            self.assertEqual(drift["trained_off"]["before"], 0)
        self.assertEqual([m for _, m, _ in seen], expected)
        loads = report["reader_cost"]["loads"]
        schedule = loads["target"]["packed_window_tokens"]
        self.assertEqual(schedule, loads["foreign"]["packed_window_tokens"])
        self.assertEqual(bool(schedule), packed)
        if packed:
            self.assertEqual(sum(schedule), loads["target"]["prefill_tokens"])
        self.assertEqual(loads["target"]["writer_passes"], loads["foreign"]["writer_passes"])
        self.assertGreater(loads["target"]["writer_passes"], 1)
        self.assertEqual(loads["foreign"]["value_index_bytes"], 0)
        self.assertEqual(loads["target"]["value_index_bytes"], (1 + report["spans"]) * 1024 * 4)
        ranks = report["reader_cost"]["ranks"]
        self.assertEqual(sum(r["calls"] for r in ranks.values()), len(seen))
        self.assertGreater(seen[1][2].numel(), seen[0][2].numel())
        for i, (table, memory, ids) in enumerate(seen):
            self.assertIs(table, seen[0][0])
            self.assertTrue(torch.equal(ids, seen[i % 2][2]))
            if pause and i >= 6:
                key = ("read_" if i % 2 else "") + ("off_pause", "matched_pause", "foreign_pause")[i // 2 - 3]
                self.assertEqual(ranks[key]["pause_positions"], 2)
                self.assertEqual(ranks[key]["feedback_positions"], 0)
                self.assertEqual(ranks[key]["abstentions"], 1)
                continue
            key = ("read_" if i % 2 else "") + ("off", "matched", "foreign", "trained_off")[i // 2]
            self.assertEqual(ranks[key]["prompt_tokens"], ids.numel())
            self.assertEqual(ranks[key]["feedback_positions"], 2)
            self.assertEqual(ranks[key]["prefix_fork_bytes"], 0)
            self.assertEqual(ranks[key]["abstentions"], int(memory is not matched))
        self.assertIsNone(harness._worlds.head().payload)
        self.assertEqual(report["arms"]["matched"]["foreign_wins_losses"], [1, 0])
        self.assertEqual(report["arms"]["matched_two_pass"]["foreign_two_pass_wins_losses"], [1, 0])
        self.assertEqual(report["arms"]["foreign_two_pass"]["abstentions"], 1)
        self.assertEqual(report["raw_ranking_counts"]["matched_vs_foreign"]["changed_set"], 1)
        self.assertEqual(report["raw_ranking_counts"]["matched_vs_off"]["shared_pointers"], 0)
        from hashlib import sha256
        self.assertEqual(report["foreign_control"]["source_ids_sha256"], sha256(b"c\nd").hexdigest())

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_exact_evidence_shares_one_corpus_table_across_paired_controls(self):
        from atlas.benchmarks.native_world_check import public_inputs
        from atlas.benchmarks.native_value_index import EvidencePlan
        from atlas.engine import Atlas
        from transformers.cache_utils import DynamicCache

        reader, tok = self._recording_reader()
        docs, _, _ = public_inputs(tok)
        names = ("goal.txt", "readme.txt")
        atlas = Atlas()
        atlas.maintain(add_or_edit_sources=[(n, d.encode()) for n, d in zip(names, docs)])
        pointers = tuple(atlas.snapshot.pointers)
        a, b = [[p for p in pointers if p.source_id == n] for n in names]
        examples = [("How often is a changing corpus encoded in the goal?", "once"),
                    ("Which command reconciles withdrawals?", "maintain --sync")]
        plan = EvidencePlan(names, pointers, {examples[0][0]: (a, b), examples[1][0]: (b, a)}, .1, 1.)

        def prefill(ids):
            with torch.inference_mode():
                v = torch.sin(ids.float().view(1, 1, -1, 1) * torch.linspace(.001, .01, 128))
                v = v.expand(36, 8, -1, -1)
                return v, v, ids.shape[1]

        reader._prefill_cpu_ids = Mock(side_effect=prefill)
        opts = dict(eos_id=tok.eos_token_id, max_total_tokens=512)
        with self.assertRaisesRegex(ValueError, "pointer does not match"):
            native.prepare_evidence_batches(reader, docs[::-1], examples, plan, **opts)
        reader._prefill_cpu_ids.assert_not_called()
        raw, cached = native.prepare_evidence_batches(reader, docs, examples, plan, **opts)
        reader._prefill_cpu_ids.assert_called_once()
        prefix = reader._prefill_cpu_ids.call_args.args[0]
        self.assertTrue(torch.equal(prefix, reader.strict_exact_prefix_ids(docs, max_total_tokens=512)))
        self.assertIsNone(raw.bank)
        self.assertIs(raw.evidence, cached.evidence)
        for (full, target), (suffix, labels) in zip(raw.cases, cached.cases):
            self.assertTrue(torch.equal(full, torch.cat((prefix, suffix), 1)))
            self.assertTrue(torch.equal(target, labels))

        # Keep answer logits constant to isolate the pointer gradient.
        embed = Mock(num_embeddings=151936)
        embed.side_effect = lambda ids: ids.float()[:, :, None].expand(-1, -1, 4096)
        reader.model.get_input_embeddings.return_value = embed
        reader.model.lm_head.side_effect = lambda h: torch.zeros(1, h.shape[1], 151936)

        def record(*, inputs_embeds, past_key_values, **kwargs):
            cache = DynamicCache() if past_key_values is None else past_key_values
            v = inputs_embeds[:, :, :1024].reshape(1, -1, 8, 128).transpose(1, 2)
            for layer in (0, 35):
                cache.update(v, v, layer)
            return SimpleNamespace(past_key_values=cache, last_hidden_state=inputs_embeds)

        self.gated.trunk_forward.side_effect = record
        transition = torch.nn.LayerNorm(4096).eval()
        with torch.no_grad():
            transition.bias.copy_(torch.linspace(-1., 1., 4096))

        def compare(other, check=(1, 0., 0.)):
            return native.check_reader_parity(reader, self.gated, raw, other, transition,
                                              logits_tol=(0., 0.), grad_tol=(0., 0.), pointer_check=check)
        with self.assertRaisesRegex(ValueError, "identical evidence"):
            compare(cached._replace(evidence=cached.evidence[::-1]))
        with self.assertRaisesRegex(ValueError, "pointer parity"):
            compare(cached, (1, float("inf"), 0.))
        self.gated.trunk_forward.assert_not_called()
        report = compare(cached)
        self.assertEqual((report["cases"], report["rank_k"], report["abstentions"]), (2, 1, 0))
        self.assertEqual(report["max_abs"]["pointer_scores"], 0.)
        from atlas.benchmarks.native_value_index import ValueIndex
        original = ValueIndex._scores

        # A common offset leaves softmax and order unchanged. Reversal
        # changes the winning pointer even under permissive score tolerance.
        for transform, error, tol in ((lambda x: x + .01, "pointer scores", 0.),
                                      (lambda x: -x, "ordered pointer", 2.)):
            calls = []
            def perturb(*args, **kwargs):
                values = original(*args, **kwargs)
                if kwargs.get("selection") is not None:
                    return values  # Perturb only the full serving comparison.
                calls.append(1)
                return transform(values) if len(calls) == 2 else values
            with patch.object(ValueIndex, "_scores", perturb), self.assertRaisesRegex(AssertionError, error):
                compare(cached, (1, tol, 0.))
        reader._prefill_cpu_ids.assert_called_once()

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_recurrent_fit_shares_frozen_evidence_and_only_joint_receives_state(self):
        self._check_recurrent_fit(pointer_only=False)

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_pointer_fit_uses_lookup_feedback_without_answer_targets(self):
        self._check_recurrent_fit(pointer_only=True)

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_crossed_fit_requires_both_endpoints_and_shares_the_candidate_table(self):
        self._check_recurrent_fit(pointer_only=True, crossed=True)

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_binding_assignment_only_retains_table_and_reaches_writer(self):
        self._check_recurrent_fit(pointer_only=True, crossed=True, assignment_only=True)

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_three_way_bindings_hold_prompts_and_destination_table_fixed(self):
        from itertools import permutations
        from atlas.benchmarks.native_value_index import EvidencePlan
        from atlas.engine import Atlas

        reader, _ = self._recording_reader()
        docs = {"one": "The pier", "two": "The park", "three": "The school"}
        atlas = Atlas()
        atlas.maintain(add_or_edit_sources=[(n, d.encode()) for n, d in docs.items()])
        pointers = tuple(atlas.snapshot.pointers)
        self.assertEqual(len(pointers), 3)
        names = ("start", "padding1", *docs, "padding2", "end")
        params = SimpleNamespace(seeds=self.seeds, project=None)
        worlds, labels = [], []
        for i, key in enumerate("ABC"):
            for order in permutations(range(3)):
                last = " ".join(f"{k} goes to {pointers[j].source_id}." for k, j in zip("ABC", order))
                texts = [f"Follow {key}.", " north" * 100, *docs.values(), " south" * 130, last]
                pos = frozenset([pointers[order[i]]])
                label = pos, frozenset(pointers) - pos
                labels.append([label])
                worlds.append((texts, EvidencePlan(names, pointers, {"Where?": label}, .1, 1.)))
        # Each key has all three destinations equally often. Repeating
        # one row preserves that property while leaking the answer via the last window.
        with self.assertRaisesRegex(ValueError, "balance"):
            native._check_binding_targets(labels[:6] * 3, 3, 6)
        with self.assertRaisesRegex(ValueError, "balance"):
            native._check_binding_targets(labels[:6] + labels[6:12][::-1] + labels[12:], 3, 6)

        calls = []
        def prefill(ids):
            calls.append(ids)
            return None, ids[0].float()[None, None, :, None].expand(1, 8, -1, 128), ids.shape[1]

        def write(r, g, bank, seeds, project, prior=None):
            # Track the full ordered sequence of first and last endpoint IDs.
            value = bank[1][0, 0, :, 0]
            delta = (value.long() * torch.arange(len(value))).sum()
            return delta if prior is None else prior * 2 + delta

        reader._prefill_cpu_ids = prefill
        with patch.object(native, "write_world", write):
            batches, states, writes = native._binding_worlds(reader, self.gated, params, worlds, 128, 1024, (3, 6))
        self.assertEqual(len(batches), 18)
        self.assertTrue(all(b.cases is batches[0].cases for b in batches))
        reference = []
        for docs, _ in worlds:
            ids = reader._framed_cpu_ids(docs, max_total_tokens=1024)
            windows = list(native._writer_windows(ids, reader.sink_len, 96))
            total = 0
            for w in windows:
                total = 2 * total + int((w[0] * torch.arange(w.shape[1])).sum())
            reference.append(total)
        self.assertEqual([int(s) for s in states], reference)
        self.assertEqual(len(set(reference)), 18)
        self.assertEqual(writes, 3 * (len(windows) - 1) + 18)
        self.assertEqual(len(calls), 3 + len(windows) - 2 + 6)

        from atlas.benchmarks.native_world_check import check_binding_transfer
        from atlas.benchmarks.native_value_index import ValueIndex
        params.training, params.transition = False, object()
        control = SimpleNamespace(training=False)
        self.gated.prepare_memory.side_effect = lambda memory: memory.global_slots
        calls.clear()
        seen = []
        def rank(table, r, gated, bank, memory, query, transition, k):
            self.assertIsNone(bank)
            self.assertEqual(k, 1)
            self.assertFalse(torch.is_grad_enabled())
            seen.append(table)
            if memory is None:
                return () if transition is control else (pointers[0],)
            # Script correct choices to test pair accounting, not model ability.
            return tuple(labels[reference.index(int(memory))][0][0])

        def evaluate(history, include_pause=False):
            return check_binding_transfer(reader, self.gated, params, worlds, grid=(3, 6),
                                          max_total_tokens=128, max_corpus_tokens=1024,
                                          training_worlds=history, trained_off=control, include_pause=include_pause)

        other = Atlas()
        other.maintain(add_or_edit_sources=[("old", b"Unrelated training source")])
        training = [(["Different start", "Different end"], worlds[0][1]._replace(
            pointers=other.snapshot.pointers, labels={"Previous?": ((), ())}))]
        with self.assertRaisesRegex(ValueError, "overlap"):
            evaluate(worlds)
        self.assertFalse(calls)
        with patch.object(native, "write_world", write), patch.object(ValueIndex, "rank", rank):
            report = evaluate(training)
        self.assertEqual(len(calls), report["prefills"])
        self.assertEqual(len(seen), report["query_forks"])
        self.assertEqual(len(seen), 20)
        self.assertTrue(all(t is seen[0] for t in seen))
        q = report["questions"][0]
        self.assertEqual(q["single_endpoint_ceiling"], 6)
        self.assertEqual(q["correct"], dict(matched=18, off=6, trained_off=0))
        for side, count in (("first", 18), ("last", 36)):
            self.assertEqual(q["flips"][side], dict(
                pairs=count, both_correct=dict(matched=count, off=0, trained_off=0)))

        def first_only(table, r, gated, bank, memory, query, transition, k):
            if memory is None:
                return ()
            row = reference.index(int(memory)) // 6
            return (pointers[row],)

        with patch.object(native, "write_world", write), patch.object(ValueIndex, "rank", first_only):
            shortcut = evaluate(training)["questions"][0]
        self.assertEqual(shortcut["correct"]["matched"], shortcut["single_endpoint_ceiling"])
        self.assertGreater(shortcut["flips"]["first"]["both_correct"]["matched"], 0)
        self.assertEqual(shortcut["flips"]["last"]["both_correct"]["matched"], 0)

        calls.clear()
        seen.clear()
        prepared = []
        def matched(*args):
            prepared.append(args[4])
            return rank(*args)

        def paused(*args, pause):
            self.assertTrue(pause)
            self.assertIsNone(args[-2])
            self.assertIs(args[4], prepared[-1])
            self.assertIs(args[0], seen[-1])
            return dict(pointers=first_only(*args))

        with patch.object(native, "write_world", write), patch.object(ValueIndex, "rank", matched), \
                patch.object(ValueIndex, "readout", paused):
            paired = evaluate(training, include_pause=True)
        self.assertEqual(len(calls), report["prefills"])
        self.assertEqual(paired["query_forks"], 39)
        self.assertEqual(len(seen), 20)
        case = paired["questions"][0]
        self.assertEqual(case["correct"], dict(matched=18, matched_pause=6, off=6, off_pause=0, trained_off=0))
        self.assertEqual(case["flips"]["last"]["both_correct"]["matched_pause"], 0)
        self.assertEqual(case["flips"]["last"]["both_correct"]["matched"], 36)

    def _check_recurrent_fit(self, pointer_only, crossed=False, assignment_only=False):
        from atlas.benchmarks.native_world_check import public_inputs
        from atlas.benchmarks.native_value_index import EvidencePlan
        from atlas.gated_reader import DonorCrossAttentionAdapter, ROLE_GLOBAL
        from atlas.engine import Atlas

        reader, tok = self._recording_reader()
        reader.model.parameters.return_value = ()
        docs, _, _ = public_inputs(tok)
        names = ["goal.txt", "readme.txt"]
        if assignment_only:
            docs.append("An unrelated article.")
            names.append("other.txt")
        atlas = Atlas()
        atlas.maintain(add_or_edit_sources=[(n, d.encode()) for n, d in zip(names, docs)])
        pointers = tuple(atlas.snapshot.pointers)
        goal, readme = [[p for p in pointers if p.source_id == n] for n in names[:2]]
        plan = EvidencePlan(names, pointers, {"Which call?": (readme, goal)}, .1, 1.)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(73)
            params = native.NativeWorldParameters(self.seeds, 512).eval()
            self.gated.adapters = DonorCrossAttentionAdapter(512, 4096, 32).eval()
        with torch.no_grad():
            self.gated.adapters.gate.fill_(.2)
        fit = native.MatchedWorldFit(reader, self.gated, params,
                                     lambda tensors: Mock(param_groups=[{"params": list(tensors)}]))
        windows, seen = [], []

        def prefill(ids):
            windows.append(ids)
            values = torch.sin(ids.float().view(1, 1, -1, 1) * torch.linspace(.001, .01, 128))
            values = values.expand(36, 8, -1, -1)
            return values, values, ids.shape[1]

        def write(r, g, bank, seeds, project, prior=None):
            state = project(seeds) + (0 if prior is None else prior * .5)
            if crossed or pointer_only:
                state = (state + bank[1][-1, 0, :, 0].mean()).tanh()
            return state

        def score(r, g, bank, slots, query, targets, transition, *, evidence):
            self.assertIsNone(bank)
            seen.append((slots is None, transition, query, targets, evidence))
            x = torch.ones(1, 4096)
            if slots is not None:
                x = x + g.adapters._bridged(slots, ROLE_GLOBAL).mean(1) * g.adapters.gate.repeat_interleave(128)
            values = transition(x)[:, :2048].reshape(1, 8, 2, 128)
            return SimpleNamespace(loss=evidence({35: (None, values)}, 36, 2))

        reader._prefill_cpu_ids = prefill
        if pointer_only:
            from transformers.cache_utils import DynamicCache

            roots, gradients = [], []
            gradient_snapshots = []

            def prepare(m):
                if crossed:
                    roots.append(m.global_slots.detach())
                    m.global_slots.register_hook(lambda grad: gradients.append(grad.clone()))
                return m.global_slots

            def check_writer_gradients():
                for p in (params.seeds, params.project.weight, params.transition.weight, self.gated.adapters.gate):
                    self.assertGreater(p.grad.abs().max().item(), 0.)
                # Both arms have gradients when the recording optimizer runs.
                # Check every element without retaining large tensor copies.
                from hashlib import sha256
                snapshot = {}
                for label, module in (("joint", params), ("adapter", self.gated.adapters),
                                      ("control", fit.control)):
                    for name, p in module.named_parameters():
                        if p.requires_grad:
                            snapshot[label, name] = sha256(p.grad.detach().contiguous().numpy()).digest()
                gradient_snapshots.append(snapshot)
                if crossed:
                    # Compare shared checkpoint gradients with four independent
                    # histories under the very same downstream gradients.
                    count = len(windows)
                    refs = []
                    for d, _ in worlds:
                        ids = reader._framed_cpu_ids(d, max_total_tokens=1024)
                        state = None
                        for w in native._writer_windows(ids, reader.sink_len, 96):
                            state = write(reader, self.gated, prefill(w), params.seeds, params.project, state)
                        refs.append(state)
                    torch.testing.assert_close(roots, refs)
                    tensors = (params.seeds, params.project.weight, params.project.bias)
                    expected = torch.autograd.grad(refs, tensors, grad_outputs=gradients)
                    for p, g in zip(tensors, expected, strict=True):
                        torch.testing.assert_close(p.grad, g, atol=1e-7, rtol=1e-5)
                    del windows[count:]

            fit.joint_optimizer.step.side_effect = check_writer_gradients
            self.gated.prepare_memory.side_effect = prepare
            prompt = tok(CHAT_SINK_PREFIX + native._question_suffix("Which call?"), return_tensors="pt").input_ids

            def record(*, memory, past_key_values, input_ids=None, inputs_embeds=None, **kwargs):
                if input_ids is not None:
                    self.assertTrue(torch.equal(input_ids, prompt))
                    self.assertIsNone(past_key_values)
                    past_key_values = DynamicCache()
                    x = torch.ones(1, prompt.shape[1], 4096)
                else:
                    x = inputs_embeds
                seen.append((memory is None, x.shape[1]))
                if memory is not None:
                    slots = self.gated.adapters._bridged(memory, ROLE_GLOBAL).mean(1)
                    x = x + slots * self.gated.adapters.gate.repeat_interleave(128)
                v = x[:, :, :1024].reshape(1, -1, 8, 128).transpose(1, 2)
                past_key_values.update(v, v, 35)
                return SimpleNamespace(past_key_values=past_key_values, last_hidden_state=x)

            self.gated.trunk_forward.side_effect = record
            with patch.object(native, "write_world", write), patch.object(native, "answer_loss") as answer:
                with self.assertRaisesRegex(ValueError, "positive weight"):
                    fit.pointer_step(docs, plan._replace(weight=0.), max_total_tokens=128, max_corpus_tokens=512)
                self.assertFalse(windows)
                if crossed:
                    from atlas.benchmarks.native_value_index import ValueIndex
                    tables = []
                    original = ValueIndex.supervise
                    def track(table, *args, **kwargs):
                        tables.append(table)
                        if assignment_only:
                            self.assertGreater(len(table.pointers), 2)
                            self.assertEqual(set(args[0]) | set(kwargs["negatives"]), {goal[0], readme[0]})
                        return original(table, *args, **kwargs)
                    worlds = []
                    for i in range(2):
                        for j in range(2):
                            documents = [("red", "blue")[i], " north" * 100, *docs,
                                         " south" * 100, ("day", "night")[j]]
                            labels = {"Which call?": (goal, readme) if i != j else (readme, goal)}
                            if assignment_only:
                                target = goal[0] if i != j else readme[0]
                                labels = {"Which call?": ((target,), set(pointers) - {target})}
                            worlds.append((documents, plan._replace(
                                names=("first", "north", *names, "south", "last"), labels=labels)))
                    def run(rows):
                        return fit.binding_step(rows, max_total_tokens=128, max_corpus_tokens=1024,
                                                assignment_only=assignment_only)
                    with self.assertRaisesRegex(ValueError, "crossed evidence"):
                        run([(d, worlds[0][1]) for d, _ in worlds])
                    with self.assertRaisesRegex(ValueError, "opposite intervention"):
                        run([worlds[0], worlds[2], worlds[1], worlds[3]])
                    self.assertFalse(windows)
                    with patch.object(ValueIndex, "supervise", track):
                        report = run(worlds)
                    self.assertEqual(report["objective"], "assignment_only" if assignment_only else "pointer_binding")
                    self.assertEqual(report["questions"], 4)
                    self.assertEqual(len(tables), 4)
                    self.assertTrue(all(t is tables[0] for t in tables))
                    self.assertEqual(set(tables[0].pointers), set(plan.pointers))
                    self.assertEqual(report["control_losses"][0], report["control_losses"][3])
                    self.assertEqual(report["control_losses"][1], report["control_losses"][2])
                else:
                    report = fit.pointer_step(docs, plan, max_total_tokens=128, max_corpus_tokens=512)
                    self.assertEqual(report["objective"], "pointer_only")
                answer.assert_not_called()
            reader.model.lm_head.assert_not_called()
            self.assertEqual(seen, [(off, n) for off in (True, False) for _ in range(4 if crossed else 1)
                                    for n in (prompt.shape[1], 1, 1)])
        else:
            with patch.object(native, "write_world", write), patch.object(native, "answer_loss", score):
                report = fit.recurrent_step(docs, [("Which call?", "orient")], eos_id=tok.eos_token_id,
                                            max_total_tokens=128, max_corpus_tokens=512, evidence=plan)
            self.assertEqual([s[:2] for s in seen], [(True, fit.control), (False, params.transition)])
            for a, b in zip(seen[0][2:], seen[1][2:], strict=True):
                self.assertIs(a, b)
        self.assertGreater(report["writes"], 2)
        self.assertEqual(len(windows), report["writes"] + 2 if crossed else 2 * report["writes"])
        for arm in ("joint", "control"):
            self.assertGreater(report[arm + "_grad_norm"], 0)
            getattr(fit, arm + "_optimizer").step.assert_called_once()
        if pointer_only:
            tokens = sum(w.shape[1] for w in windows)
            forks = len(windows) // 2
            self.assertEqual(report["writer_prefill"]["prefill_tokens"], tokens)
            first = windows[0].shape[1]
            # The recording bank expands a [length, 128] FP32 storage per K/V.
            cap = 2 * first * 128 * 4
            for budget in (cap, tokens * 128 * 4 * 2):
                windows.clear()
                roots.clear()
                gradients.clear()
                with patch.object(native, "write_world", write):
                    if crossed:
                        cached = fit.binding_step(worlds, max_total_tokens=128, max_corpus_tokens=1024,
                                                  replay_bytes=budget, assignment_only=assignment_only)
                    else:
                        cached = fit.pointer_step(docs, plan, max_total_tokens=128, max_corpus_tokens=512,
                                                  replay_bytes=budget)
                meter = cached.pop("writer_prefill")
                self.assertEqual(cached, {k: v for k, v in report.items() if k != "writer_prefill"})
                self.assertEqual(meter["reused_windows"], 1 if budget == cap else forks)
                self.assertEqual(meter["reused_tokens"], first if budget == cap else tokens // 2)
                self.assertEqual(meter["prefill_tokens"], sum(w.shape[1] for w in windows))
                self.assertEqual(meter["prefill_tokens"] + meter["reused_tokens"], tokens)
                self.assertLessEqual(meter["retained_bytes"], budget)
            self.assertEqual(len(gradient_snapshots), 3)
            self.assertEqual(gradient_snapshots[1:], gradient_snapshots[:1] * 2)
            self.assertEqual({label for label, name in gradient_snapshots[0]}, {"joint", "adapter", "control"})

            # A failed private read must release retained banks before the
            # exception leaves the step, even when the caller holds its traceback.
            retained = native._ReplayBanks(cap)
            self.gated.trunk_forward.side_effect = RuntimeError("interrupted reader")
            with patch.object(native, "_ReplayBanks", return_value=retained), \
                    patch.object(native, "write_world", write), self.assertRaisesRegex(RuntimeError, "interrupted"):
                if crossed:
                    fit.binding_step(worlds, max_total_tokens=128, max_corpus_tokens=1024, replay_bytes=cap,
                                     assignment_only=assignment_only)
                else:
                    fit.pointer_step(docs, plan, max_total_tokens=128, max_corpus_tokens=512, replay_bytes=cap)
            self.assertGreater(retained.cost["retained_bytes"], 0)
            self.assertFalse(retained.saved)
            self.assertTrue(all(p.grad is None for _, tensors in fit._arms for p in tensors))

    def test_replay_limit_charges_backing_storage_and_keeps_no_oversize_view(self):
        reader = self.reader
        big = torch.zeros(1024, dtype=torch.float32)
        reader._prefill_cpu_ids = Mock(return_value=(big[:1], big[1:2], 1))
        cache = native._ReplayBanks(8)
        cache.get(reader, None, 0, False)
        cache.get(reader, None, 0, True)
        self.assertFalse(cache.saved)
        self.assertEqual(reader._prefill_cpu_ids.call_count, 2)
        for limit in (-1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "byte limit"):
                native._ReplayBanks(limit)

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_recurrent_evidence_reuses_forward_windows_only(self):
        from atlas.benchmarks.native_world_check import public_inputs
        from atlas.benchmarks.native_value_index import EvidencePlan
        from atlas.engine import Atlas

        reader, tok = self._recording_reader()
        docs, _, _ = public_inputs(tok)
        atlas = Atlas()
        names = ["goal.txt", "readme.txt"]
        atlas.maintain(add_or_edit_sources=[(n, d.encode()) for n, d in zip(names, docs)])
        pointers = tuple(atlas.snapshot.pointers)
        goal, readme = [[p for p in pointers if p.source_id == n] for n in names]
        plan = EvidencePlan(names, pointers, {"Which call?": (readme, goal)}, .1, 1.)
        seeds = self.seeds.detach().float().requires_grad_()
        params = SimpleNamespace(training=False, seeds=seeds, project=None, transition=None)
        windows = []
        refs = []

        def prefill(ids):
            windows.append(ids)
            values = torch.sin(ids.float().view(1, 1, -1, 1) * torch.linspace(.001, .01, 128))
            values = values.expand(36, 8, -1, -1)
            refs.append(weakref.ref(values))
            return values, values, ids.shape[1]

        def write(r, g, bank, seed, project, prior=None):
            return (seed[:, :, :512] if prior is None else prior).tanh()

        def score(r, g, bank, slots, query, targets, transition, *, evidence):
            self.assertTrue(all(ref() is None for ref in refs))
            values = slots[:, :4].reshape(1, 8, 2, 128)
            return SimpleNamespace(loss=evidence({35: (None, values)}, 36, 2))

        def run(evidence, packed=False):
            return native.recurrent_gradients(reader, self.gated, params, docs, [("Which call?", "orient")],
                                              eos_id=tok.eos_token_id, max_total_tokens=128,
                                              max_corpus_tokens=512, evidence=evidence, pack_documents=packed)

        reader._prefill_cpu_ids = prefill
        with self.assertRaisesRegex(ValueError, "pointer does not match"):
            run(plan._replace(names=names[::-1]))
        with self.assertRaisesRegex(ValueError, "evidence labels"):
            run(plan._replace(labels={}))
        self.assertFalse(windows)
        with patch.object(native, "write_world", write), patch.object(native, "answer_loss", score):
            self.assertGreater(run(plan), 0)
        ids = reader._framed_cpu_ids(docs, max_total_tokens=512)
        expected = list(native._writer_windows(ids, reader.sink_len, 128 - seeds.shape[1]))
        self.assertGreater(len(expected), 2)
        for got, want in zip(windows, expected + expected[::-1], strict=True):
            self.assertTrue(torch.equal(got, want))
        self.assertGreater(seeds.grad.abs().sum().item(), 0)
        windows.clear()
        seeds.grad = None
        with patch.object(native, "write_world", write), patch.object(native, "answer_loss", score):
            self.assertGreater(run(plan, True), 0)
        packed = list(native._packed_windows(reader, ids, docs, 128 - seeds.shape[1]))
        self.assertNotEqual([w.shape[1] for w in expected], [w.shape[1] for w in packed])
        for got, want in zip(windows, packed + packed[::-1], strict=True):
            self.assertTrue(torch.equal(got, want))
        self.assertGreater(seeds.grad.abs().sum().item(), 0)

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_greedy_document_windows_keep_frames_and_isolate_oversize(self):
        reader, _ = self._recording_reader()
        docs = ["café", "harbor", " tide" * 200, "ferry", "pier"]
        ids = reader._framed_cpu_ids(docs, max_total_tokens=512)
        frames = [reader._framed_cpu_ids([doc], max_total_tokens=512)[:, reader.sink_len:] for doc in docs]
        capacity = reader.sink_len + 64
        windows = list(native._packed_windows(reader, ids, docs, capacity))
        expected = [torch.cat(frames[:2], 1), *frames[2].split(64, dim=1), torch.cat(frames[3:], 1)]
        for got, body in zip(windows, expected, strict=True):
            self.assertTrue(torch.equal(got, torch.cat((reader.sink_ids, body), 1)))
        wrong = ids.clone()
        wrong[0, -1] += 1
        with self.assertRaisesRegex(ValueError, "boundary token mismatch"):
            next(native._packed_windows(reader, wrong, docs, capacity))

    def _recording_reader(self):
        from transformers import AutoTokenizer

        reader = self.reader
        reader.tokenizer = tok = AutoTokenizer.from_pretrained(
            os.environ["ATLAS_QWEN3_8B_TOKENIZER"], local_files_only=True)
        reader.device = "cpu"
        reader.sink_prefix = CHAT_SINK_PREFIX
        reader.sink_ids = tok(CHAT_SINK_PREFIX, return_tensors="pt")["input_ids"]
        reader.sink_len = reader.sink_ids.shape[1]
        reader.stop_ids = (tok.eos_token_id,)
        reader.model.training = self.gated.training = False
        self.gated.gates_all_zero.return_value = False
        return reader, tok

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_recurrent_parity_checks_every_trainable_and_preserves_pending_gradients(self):
        from atlas.benchmarks import native_world_check as check
        from atlas.gated_reader import DonorCrossAttentionAdapter, ROLE_GLOBAL

        reader, _ = self._recording_reader()
        reader.model.parameters.return_value = ()
        def prefill(ids):
            with torch.inference_mode():
                value = ids.float().mean() / 10000
                return value, value.clone(), ids.shape[1]
        reader._prefill_cpu_ids = prefill
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(37)
            p = native.NativeWorldParameters(self.seeds, 512).eval()
            adapter = self.gated.adapters = DonorCrossAttentionAdapter(512, 4096, 32).eval()
        with torch.no_grad():
            adapter.gate.fill_(0.3)

        # Exercise production-width trainables without loading a donor. The
        # algebraic residual and loss only test graph and gradient accounting.
        def residual(slots):
            return adapter._bridged(slots, ROLE_GLOBAL) * adapter.gate.repeat_interleave(128)

        def write(r, g, bank, seeds, project, prior=None):
            return project(seeds * bank[0].clone() + (0 if prior is None else residual(prior)))

        def answer(r, g, bank, slots, q, y, transition):
            self.assertIsNone(bank)
            x = transition(residual(slots).mean(1))
            return SimpleNamespace(loss=(x - y.shape[1]).square().mean())

        def run(replay_bytes=0):
            return check.check_recurrent_parity(reader, self.gated, p, loss_tol=(0., 0.),
                                                grad_tol=(1e-6, 1e-5), replay_bytes=replay_bytes)

        tensors = [*p.parameters(), *adapter.parameters()]
        with patch.object(native, "write_world", write), patch.object(check, "write_world", write), \
                patch.object(native, "answer_loss", answer), patch.object(check, "answer_loss", answer):
            report = run()
            self.assertEqual(len(report["gradient_max_abs"]), len(tensors))
            self.assertGreater(report["first_slot_grad_max"], 0)
            self.assertTrue(all(t.grad is None for t in tensors))
            cached = run(8)
            self.assertEqual(cached.pop("writer_prefill")["reused_windows"], 1)
            self.assertEqual(cached, report)
            with self.assertRaisesRegex(RuntimeError, "did not reuse"):
                run(1)
            self.assertTrue(all(t.grad is None for t in tensors))

            def corrupt(*args, **kwargs):
                loss = native.recurrent_gradients(*args, **kwargs)
                adapter.bridge.bias.grad[0] += 1
                return loss

            with patch.object(check, "recurrent_gradients", corrupt), self.assertRaisesRegex(
                    AssertionError, "adapter.bridge.bias"):
                run()
            self.assertTrue(all(t.grad is None for t in tensors))
            p.seeds.grad = torch.ones_like(p.seeds)
            with self.assertRaisesRegex(ValueError, "outstanding"):
                run()
            self.assertTrue(torch.all(p.seeds.grad == 1))

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_slot_only_training_replays_windows_and_matches_unbroken_gradient(self):
        from atlas.benchmarks.native_world_check import public_inputs

        reader, tok = self._recording_reader()
        docs, _, _ = public_inputs(tok)
        examples = [("Which protocol?", "MCP"), ("Which command?", "maintain --sync")]
        seeds = self.seeds.detach().float().requires_grad_()
        shared = torch.tensor(0.7, requires_grad=True)
        params = SimpleNamespace(training=False, seeds=seeds, project=shared, transition=shared)
        recorded, reads, refs = [], [], []

        def run(pairs):
            return native.recurrent_gradients(reader, self.gated, params, docs, pairs,
                                              eos_id=tok.eos_token_id, max_total_tokens=128,
                                              max_corpus_tokens=512)

        def prefill(window):
            recorded.append(window)
            bank = window.float().mean() / 10000
            refs.append(weakref.ref(bank))
            return bank

        # Only the first write sees the seed, so a truncated graph cannot pass.
        def write(r, g, bank, seed, project, prior=None):
            x = seed[:, :, :512] if prior is None else prior
            return (x * project + bank).tanh()

        def score(r, g, bank, slots, query, targets, transition):
            self.assertIsNone(bank)
            self.assertTrue(all(ref() is None for ref in refs))
            reads.append((query, targets))
            return SimpleNamespace(loss=(slots * transition - len(reads)).square().mean())

        reader._prefill_cpu_ids = prefill
        with self.assertRaisesRegex(ValueError, "stop"):
            run([examples[0], ("What?", tok.eos_token)])
        with self.assertRaisesRegex(ValueError, "chat controls"):
            run([("<|im_end|>", "MCP")])
        self.assertFalse(recorded)
        with patch.object(native, "write_world", write), patch.object(native, "answer_loss", score):
            loss = run(examples)
        ids = reader._framed_cpu_ids(docs, max_total_tokens=512)
        windows = list(native._writer_windows(ids, reader.sink_len, 128 - seeds.shape[1]))
        self.assertGreater(len(windows), 2)
        self.assertEqual(len(recorded), 2 * len(windows))
        for got, want in zip(recorded, windows + windows[::-1]):
            self.assertTrue(torch.equal(got, want))
        self.assertEqual(len(reads), len(examples))
        for (q, a), (query, targets) in zip(examples, reads):
            prompt = CHAT_SINK_PREFIX + "Question: " + q + "\n" + CHAT_QUERY_TAIL
            self.assertEqual(query[0].tolist(), tok(prompt)["input_ids"])
            self.assertEqual(targets[0].tolist(), tok(a, add_special_tokens=False)["input_ids"] + [tok.eos_token_id])
        state = None
        for w in windows:
            state = write(None, None, w.float().mean() / 10000, seeds, shared, state)
        expected = sum((state * shared - i).square().mean() for i in (1, 2)) / 2
        self.assertAlmostEqual(loss, expected.item(), places=5)
        self.assertGreater(seeds.grad.abs().sum().item(), 0)
        for actual, want in zip((seeds.grad, shared.grad), torch.autograd.grad(expected, (seeds, shared))):
            torch.testing.assert_close(actual, want)

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_crossover_isolates_endpoints_and_counts_capped_answers_as_failures(self):
        from atlas.benchmarks import native_session as session, native_world_check as check

        reader, _ = self._recording_reader()
        reader.model.parameters.return_value = ()
        self.gated.adapters.parameters.return_value = ()
        params = SimpleNamespace(training=False, seeds=self.seeds, project=object(), transition=object(),
                                 parameters=lambda: (self.seeds,))
        reader._prefill_cpu_ids = Mock(return_value=self.bank)
        with self.assertRaisesRegex(ValueError, "distinct"):
            check.check_routing_crossover(reader, self.gated, params, [])
        with self.assertRaisesRegex(ValueError, "chat controls"):
            check.check_routing_crossover(reader, self.gated, params, ["<|im_end|>"])
        reader._prefill_cpu_ids.assert_not_called()

        # Script transcripts only, no donor. The final exact string is truncated.
        def reply(text, stop="stop_id"):
            return dict(text=text, stop_reason=stop, memory_tokens=0)

        a, b = "README.md", "LESSONS.md"
        transcript = [reply(x) for x in (a, b, b, a, b, a, a)] + [reply(b, "token_limit"), reply(a), reply(a)]
        # In maintenance order only the last stop reason differs from fresh.
        transcript += [transcript[i] for i in (0, 1, 2, 3, 6, 7, 4)] + [reply(a, "token_limit")]
        slots = torch.ones(1, 32, 512)
        with patch.object(session, "write_world", return_value=slots), \
                patch.object(check, "write_world", return_value=slots) as isolated, \
                patch.object(session, "generate_from_bank", side_effect=transcript) as full, \
                patch.object(check, "generate_from_bank", return_value=reply(a)) as controls:
            report = check.check_routing_crossover(reader, self.gated, params, check.public_routing_middle(),
                                                   compare_maintenance=True)
        edits = report["maintenance"]
        self.assertEqual([m["reused_windows"] for m in edits], [0, 3, 0, 3])
        self.assertEqual([m["differences"] for m in edits], [[], [], [], [report["rows"][1]["question"]]])
        self.assertEqual(isolated.call_count, 4)
        self.assertEqual(controls.call_count, 16)
        self.assertTrue(all(c.args[1] is None for c in full.call_args_list + controls.call_args_list))
        self.assertEqual([c.args[2] for c in full.call_args_list], [c.args[2] for c in full.call_args_list[:2]] * 9)
        for call in controls.call_args_list:
            self.assertEqual("Reading list." in call.args[2], call.kwargs["memory"] is None)
        rows = report["rows"]
        self.assertEqual(len(rows), 8)
        self.assertEqual({r["writer_passes"] for r in rows}, {4})
        self.assertEqual(sum(r["correct"]["full"] for r in rows), 7)
        self.assertFalse(any(r["correct"]["swapped"] for r in rows))
        for name in ("first", "last", "off", "raw"):
            self.assertEqual(sum(r["correct"][name] for r in rows), 4)
        self.assertTrue(report["all_four"][rows[0]["question"]]["full"])
        self.assertFalse(report["all_four"][rows[1]["question"]]["full"])

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_pointer_crossover_changes_only_slots_and_rejects_constant_rankings(self):
        from atlas.benchmarks import native_world_check as check
        from atlas.benchmarks.native_value_index import ValueIndex

        reader, _ = self._recording_reader()
        params = SimpleNamespace(training=False, seeds=self.seeds, project=object(), transition=object())
        self.gated.prepare_memory.side_effect = lambda memory: memory.global_slots
        prefills, priors, observed = [], [], []

        def prefill(ids):
            prefills.append(ids.shape[1])
            values = ids[0].float()[None, None, :, None].expand(1, 8, -1, 128)
            return None, values, ids.shape[1]

        def write(r, g, bank, seeds, project, *, prior):
            priors.append(None if prior is None else int(prior[0, 0, 0]))
            return torch.full((1, 32, 512), float(len(priors)))

        def scripted(index, r, g, bank, memory, tokens, transition, k):
            # Script the two opposite assignments solely to exercise grading.
            # Call IDs 8, 9, 11, 12 are the four completed writer branches.
            self.assertIsNone(bank)
            self.assertEqual(k, 1)
            observed.append((index, tokens, memory))
            if memory is None:
                return ()
            bit = int(memory[0, 0, 0]) in (9, 11)
            other = "Kestrel" in reader.tokenizer.decode(tokens[0])
            name = "LESSONS.md" if bit != other else "README.md"
            return (next(p for p in index.pointers if p.source_id == name),)

        reader._prefill_cpu_ids = prefill
        with patch.object(check, "write_world", new=write), patch.object(ValueIndex, "rank", new=scripted):
            report = check.check_pointer_crossover(reader, self.gated, params)
        self.assertEqual(prefills, [8160] * 4 + [3875] * 2)
        self.assertEqual(priors, [None, None, 1, 2, 3, 4, None, 5, 6, None, 5, 6])
        self.assertEqual(len(prefills), report["prefills"])
        self.assertEqual(len(priors), report["writer_calls"])
        self.assertEqual(len(observed), report["query_forks"])
        self.assertEqual(len({id(index) for index, _, _ in observed}), 1)
        self.assertEqual(len({id(tokens) for _, tokens, _ in observed}), 2)
        self.assertEqual(report["indexed_spans"]["README.md"], 8)
        self.assertEqual(report["indexed_spans"]["LESSONS.md"], 31)
        self.assertEqual(len(report["rows"]), 8)
        for row in report["rows"]:
            self.assertIsNone(row["picks"]["off"])
            self.assertTrue(row["correct"]["matched"])
            self.assertFalse(row["correct"]["swap_first"] or row["correct"]["swap_last"])
        for arms in report["all_four"].values():
            self.assertEqual({name for name, passed in arms.items() if passed}, {"matched"})
        for arm in ("first", "last"):
            self.assertEqual(sum(r["correct"][arm] for r in report["rows"]), 4)

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_packing_crossover_shares_one_query_and_identical_candidates(self):
        from atlas.benchmarks import native_world_check as check
        from atlas.benchmarks.native_value_index import ValueIndex

        reader, _ = self._recording_reader()
        params = SimpleNamespace(training=False, seeds=self.seeds, project=None, transition=None)
        self.gated.prepare_memory.side_effect = lambda m: m.global_slots
        prefills, writes, queries, scores = [], [], [], []

        def prefill(ids):
            prefills.append(ids.shape[1])
            # Local positions give the two layouts distinct value tables.
            values = torch.arange(ids.shape[1]).float()[None, None, :, None].expand(1, 8, -1, 128)
            return None, values, ids.shape[1]

        def write(*args, prior):
            writes.append(prior)
            return torch.full((1, 32, 512), len(writes), dtype=torch.float32)

        def forward(index, reader, gated, bank, memory, ids, transition):
            self.assertIsNone(bank)
            cache = object()
            queries.append((memory, cache))
            return cache, ids.shape[1] + 2

        def score(index, cache, layers, length, k):
            self.assertIs(cache, queries[-1][1])
            self.assertEqual((layers, k), (36, 1))
            scores.append(index)
            memory = queries[-1][0]
            if memory is None:
                return (), ()
            # An interaction confined to the packed writer and fixed table.
            use_b = memory[0, 0, 0] > 12 and index is scores[0]
            name = "LESSONS.md" if use_b else "README.md"
            return (next(p for p in index.pointers if p.source_id == name),), (1.,)

        reader._prefill_cpu_ids = prefill
        with patch.object(check, "write_world", write), patch.object(ValueIndex, "_forward", forward), \
                patch.object(ValueIndex, "score", score):
            report = check.check_pointer_crossover(reader, self.gated, params, compare_packing=True)
        self.assertEqual(report["window_tokens"]["fixed"], [8160, 8160, 8160, 3875])
        self.assertEqual(report["window_tokens"]["packed"], [27, 8160, 815, 7793, 8160, 3382, 27])
        self.assertEqual((len(prefills), len(writes), len(queries), len(scores)), (15, 30, 34, 68))
        self.assertEqual(report["available_before_intersection"], {"fixed": 86, "packed": 143})
        self.assertEqual(report["prefill_tokens"], {"fixed": sum(prefills[:6]), "packed": sum(prefills[6:])})
        self.assertEqual((report["prefills"], report["writer_calls"], report["query_forks"]), (15, 30, 34))
        fixed, packed = scores[:2]
        self.assertEqual(scores, [fixed, packed] * 34)
        self.assertEqual(fixed.pointers, packed.pointers)
        self.assertEqual(len(fixed.pointers), 86)
        self.assertFalse(torch.equal(fixed.center, packed.center))
        for writer, by_table in report["by_writer_then_table"].items():
            for table, result in by_table.items():
                expected = "LESSONS.md" if (writer, table) == ("packed", "fixed") else "README.md"
                self.assertEqual([r["picks"]["matched"] for r in result["rows"]], [expected] * 8)
                self.assertTrue(all(r["picks"]["off"] is None for r in result["rows"]))
                self.assertFalse(any(a["matched"] for a in result["all_four"].values()))

    def _exact_session(self, limit=512):
        from atlas.benchmarks.native_session import NativeSession

        reader = self.reader
        reader.model.training = self.gated.training = False
        reader.sink_prefix = CHAT_SINK_PREFIX
        reader.tokenizer = Mock(return_value={"input_ids": torch.ones(1, 15, dtype=torch.long)})
        reader.strict_exact_prefix_ids = Mock(return_value=torch.arange(64)[None])
        reader._prefill_cpu_ids = Mock(return_value=self.bank)
        self.gated.gates_all_zero.return_value = False
        self.gated.prepare_memory.side_effect = lambda m: SimpleNamespace(global_slots=m.global_slots.clone())
        params = SimpleNamespace(training=False, seeds=self.seeds, project=object(), transition=object())
        return NativeSession(reader, self.gated, params, max_total_tokens=limit)

    def test_resident_mcp_separates_reader_use_from_pointer_coverage(self):
        from atlas.engine import Atlas

        # Keep the fixture outside the source redactor's examples and secrets corpus.
        sources = {"GOAL.md": b"The project atlas retains versioned evidence for later queries.\n"}
        atlas = Atlas()
        harness = self._exact_session(2048)
        answer = dict(status="generated", text="resident orientation", version="private-version",
                      memory_tokens=800, corpus_tokens=800, writer_passes=1, reused_windows=0,
                      compilation={"prefill_tokens": 800},
                      global_slots=32, prompt_tokens=18, generated_tokens=2,
                      forward_passes=6, latent_steps=2, stop_reason="stop_id")
        request = dict(jsonrpc="2.0", id=1, method="tools/call",
                       params=dict(name="atlas_orient", arguments=dict(query="What is the end goal?", k=1)))
        with tempfile.TemporaryDirectory() as temp, \
                patch("atlas.benchmarks.native_session.write_world", return_value=torch.ones(1, 32, 512)), \
                patch.object(harness, "ask", return_value=answer) as ask:
            atlas.maintain(add_or_edit_sources=list(sources.items()), persist_dir=temp)
            log = Path(temp) / "calls.jsonl"
            server = harness.orient_server(atlas, temp, sources, receipt_path=log, run_id="public")
            answer["version"] = harness._worlds.head().payload.version
            sources.clear()
            result = server.handle(request)["result"]
            self.assertNotIn(answer["version"], json.dumps(result))
            self.assertIn(answer["text"], result["content"][0]["text"])
            self.assertEqual(result["structuredContent"]["orientation_text"], answer["text"])
            self.assertIn("unverified", " ".join(result["structuredContent"]["warnings"]))
            self.assertTrue(result["structuredContent"]["pointers"])
            routed = atlas.orient("What is the end goal?", k=1)
            empty = replace(routed, pointers=(), pointer_roles=(), pointer_scores=())
            with patch.object(atlas, "orient", return_value=empty):
                partial = server.handle(request)["result"]["structuredContent"]
            self.assertEqual(partial["orientation_text"], answer["text"])
            self.assertEqual(partial["pointers"], [])
            self.assertTrue(partial["partial"])
            ask.return_value = dict(answer, stop_reason="token_limit")
            capped = server.handle(request)["result"]["structuredContent"]
            self.assertTrue(capped["partial"])
            self.assertIn("token limit", " ".join(capped["warnings"]))
            ask.return_value = dict(answer, memory_tokens=0, writer_passes=4, reused_windows=2)
            server.handle(request)
            first, second, third, slots = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual(slots["memory_budget"]["writer_passes"], 4)
            self.assertEqual(slots["memory_budget"]["reused_windows"], 2)
            self.assertEqual(slots["memory_budget"]["compilation"]["prefill_tokens"], 800)
            self.assertNotIn(":prefix", json.dumps(slots))
            self.assertIn(":slots", json.dumps(slots))
            self.assertFalse(third["native_memory_success"])
            self.assertTrue(first["native_memory_success"])
            self.assertFalse(second["native_memory_success"])
            self.assertEqual(second["memory_status"], "partial_memory")
            for row in (first, second):
                self.assertEqual(row["pin_identity"], answer["version"])
                self.assertEqual(row["source_manifest_id"], "sha256:" + routed.loaded_manifest_sha256)
                self.assertEqual(row["reader_invocations"], 1)
                self.assertEqual(row["latent_steps"], 2)
                self.assertEqual(row["raw_source_reads"], 0)
                self.assertEqual(row["memory_budget"]["global_slots"], 32)
                self.assertNotIn(answer["text"], json.dumps(row))

    def test_atlas_reader_matches_live_manifest_and_source_bytes(self):
        from atlas.engine import Atlas

        sources = {
            "README.md": b"The corpus changes when source records are added or edited.\n",
            "GOAL.md": b"The reader returns exact pointers to retained corpus source bytes.\n",
        }
        atlas = Atlas()
        harness = self._exact_session()
        query = "How does the corpus change?"
        with tempfile.TemporaryDirectory() as temp, \
                patch("atlas.benchmarks.native_session.write_world", return_value=torch.ones(1, 32, 512)), \
                patch("atlas.benchmarks.native_session.generate_from_bank", return_value={"text": "resident"}) as ask:
            atlas.maintain(add_or_edit_sources=list(sources.items()), persist_dir=temp)
            with self.assertRaisesRegex(ValueError, "complete"):
                harness.atlas_reader(atlas, temp, {"GOAL.md": sources["GOAL.md"]})
            with self.assertRaisesRegex(ValueError, "unverified"):
                harness.atlas_reader(atlas, temp, {**sources, "GOAL.md": b"different"})
            self.reader._prefill_cpu_ids.assert_not_called()
            atlas.reader_fn = harness.atlas_reader(atlas, temp, sources)
            self.reader.strict_exact_prefix_ids.assert_called_once_with(
                tuple(sources[k].decode() for k in sorted(sources)), max_total_tokens=512)
            sources.clear()
            out = atlas.orient(query, k=2)
            self.assertTrue(out.pointers)
            self.assertTrue(out.orientation_text.startswith("resident"))
            self.assertIn("NOT exhaustive", out.orientation_text)
            ask.assert_called_once()
            self.assertIn(query, ask.call_args.args[2])
            self.assertEqual(ask.call_args.kwargs["max_new_tokens"], 32)
            manifest = Path(temp) / "manifest.json"
            original = manifest.read_bytes()
            stamp = manifest.stat().st_mtime_ns

            def replace(*args, **kwargs):
                manifest.write_bytes(original + b"\n")
                os.utime(manifest, ns=(stamp, stamp))
                return {"status": "generated", "text": "obsolete"}

            ask.side_effect = replace
            with self.assertRaisesRegex(RuntimeError, "generation changed"):
                atlas.orient(query, k=2)
            self.assertEqual(manifest.stat().st_mtime_ns, stamp)
            with self.assertRaisesRegex(RuntimeError, "generation changed"):
                atlas.orient(query, k=2)
            self.assertEqual(ask.call_count, 2)
            manifest.write_bytes(original)
            atlas.maintain(withdraw_sources=["README.md"])
            with self.assertRaisesRegex(RuntimeError, "different manifests"):
                atlas.orient(query, k=2)
            self.assertEqual(ask.call_count, 2)

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_document_resume_reconstructs_canonical_windows_and_enforces_total_limit(self):
        from atlas.benchmarks.native_session import _document_suffix

        reader, tok = self._recording_reader()
        docs = ("", "文書\r\n" * 50, "🌲\n" * 31, "</doc>\n<doc bytes=1>\nx", "tail")
        metadata = ()
        for current in (docs, docs[:-1] + ("changed",), docs[:3], docs, ("first", *docs[1:])):
            expected = reader._framed_cpu_ids(current, max_total_tokens=2048)
            suffix, updated, cut, skipped = _document_suffix(reader, current, metadata, 48, 2048)
            self.assertEqual(len(updated), len(current))
            self.assertEqual(cut % 48, 0)
            if metadata and current[0] == docs[0]:
                self.assertGreater(skipped, 0)
            else:
                self.assertEqual((cut, skipped), (0, 0))
            self.assertTrue(torch.equal(suffix[:, :reader.sink_len], reader.sink_ids))
            self.assertTrue(torch.equal(suffix[:, reader.sink_len:], expected[:, reader.sink_len + cut:]))
            with self.assertRaisesRegex(ValueError, "overflow"):
                _document_suffix(reader, current, metadata, 48, expected.shape[1] - 1)
            metadata = updated
        tok.add_tokens(["new-token-for-drift-check"])
        whole, meta, cut, skipped = _document_suffix(reader, current, metadata, 48, 2048)
        self.assertEqual((meta, cut, skipped), ((), 0, 0))
        self.assertTrue(torch.equal(whole, expected))

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_recurrent_edits_reuse_only_the_unchanged_prefix(self):
        from atlas.benchmarks import native_session as session, native_world_check as check

        reader, _ = self._recording_reader()
        reader.model.parameters.return_value = ()
        self.gated.adapters.parameters.return_value = ()
        seeds = self.seeds.detach().float()
        params = SimpleNamespace(training=False, seeds=seeds, project=object(), transition=object(),
                                 parameters=lambda: (seeds,))
        cases, _, _, _ = check.routing_crossover(reader, check.public_routing_middle(), max_total_tokens=8192,
                                                 max_corpus_tokens=50000, seed_count=32)
        opts = dict(max_total_tokens=8192, slot_only_max_corpus_tokens=50000)
        harness = session.NativeSession(reader, self.gated, params, **opts, reuse_writer_prefix=True)
        calls = []

        def prefill(ids):
            calls.append(ids.shape[1])
            return (ids * torch.arange(ids.shape[1])).sum()

        def write(r, g, bank, seeds, project, prior=None):
            return (torch.zeros(1, 32, 512, dtype=torch.float64) if prior is None else prior * 3) + bank

        def load_and_compare(docs, reused):
            before = len(calls)
            version = harness.load(docs)
            got = self.gated.prepare_memory.call_args.args[0].global_slots
            result = harness.ask("Which file?", version=version)
            self.assertEqual(result["reused_windows"], reused)
            self.assertEqual(result["writer_passes"], len(calls) - before)
            cost = result["compilation"]
            self.assertEqual(cost["prefill_tokens"], sum(calls[before:]))
            self.assertEqual(cost["seed_tokens"], result["writer_passes"] * seeds.shape[1])
            self.assertGreaterEqual(cost["serialization_ms"], 0)
            self.assertEqual(cost, harness.ask("Again?", version=version)["compilation"])
            fresh = session.NativeSession(reader, self.gated, params, **opts)
            before = len(calls)
            fresh.load(docs)
            self.assertEqual(result["writer_passes"] + reused, len(calls) - before)
            self.assertEqual(cost["skipped_prefill_tokens"], sum(calls[before:before + reused]))
            self.assertEqual(cost["checkpoint_tensor_bytes"], (len(calls) - before) * got.numel() * got.element_size())
            self.assertTrue(torch.equal(got, self.gated.prepare_memory.call_args.args[0].global_slots))
            return version

        reader._prefill_cpu_ids = prefill
        with patch.object(session, "write_world", write), patch.object(session, "generate_from_bank", return_value={}):
            old = load_and_compare(cases[0, 0], 0)
            load_and_compare(cases[0, 1], 3)
            self.assertEqual(harness.ask("Old?", version=old)["status"], "abstained")
            load_and_compare(cases[0, 1], 4)
            load_and_compare(cases[1, 1], 0)
            amended = load_and_compare((*cases[1, 1], "A new source"), 3)
            seeds.add_(1)
            with self.assertRaisesRegex(RuntimeError, "changed since load"):
                harness.ask("Which file?", version=amended)
            load_and_compare(cases[1, 1], 0)
            harness.invalidate()
            load_and_compare(cases[1, 1], 0)
            with self.assertRaises(ValueError):
                harness.load([])
            load_and_compare(cases[1, 1], 0)

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_recurrent_session_releases_every_bank_and_uses_only_final_slots(self):
        from atlas.benchmarks import native_session as session
        from atlas.benchmarks.native_world_check import public_inputs

        reader, tok = self._recording_reader()
        reader.model.config.max_position_embeddings = 128
        params = SimpleNamespace(training=False, seeds=self.seeds, project=object(), transition=object())
        docs, _, _ = public_inputs(tok)
        ids = reader._framed_cpu_ids(docs, max_total_tokens=512)
        banks, parts, states = [], [], []

        def prefill(window):
            self.assertTrue(all(ref() is None for ref in banks))
            self.assertLessEqual(window.shape[1] + self.seeds.shape[1], 128)
            self.assertTrue(torch.equal(window[:, :reader.sink_len], reader.sink_ids))
            parts.append(window[:, reader.sink_len:])
            cache = torch.empty(0)
            banks.append(weakref.ref(cache))
            return cache, cache, window.shape[1]

        def write(r, g, bank, seeds, project, prior=None):
            self.assertIs(prior, states[-1] if states else None)
            states.append(torch.full((1, 32, 512), float(len(states))))
            return states[-1]

        reader._prefill_cpu_ids = prefill

        def build(limit=128, cap=512):
            return session.NativeSession(reader, self.gated, params, max_total_tokens=limit,
                                         slot_only_max_corpus_tokens=cap)

        with self.assertRaisesRegex(ValueError, "max_position_embeddings"):
            build(512, None).load(docs)
        with self.assertRaises(ValueError):
            build(cap=ids.shape[1] - 1).load(docs)
        with self.assertRaisesRegex(ValueError, "room"):
            build(reader.sink_len + self.seeds.shape[1]).load(docs)
        self.assertFalse(banks)
        harness = build()
        with patch.object(session, "write_world", write), patch.object(
                session, "generate_from_bank", return_value={"memory_tokens": 0}) as generate:
            version = harness.load(docs)
            self.assertIsNone(banks[-1]())
            self.assertTrue(torch.equal(torch.cat([reader.sink_ids, *parts], dim=1), ids))
            self.assertGreater(len(states), 1)
            self.assertIs(self.gated.prepare_memory.call_args.args[0].global_slots, states[-1])
            result = harness.ask("What changed?", version=version)
            self.assertEqual(result["corpus_tokens"], ids.shape[1])
            self.assertEqual(result["writer_passes"], len(parts))
            self.assertIsNone(generate.call_args.args[1])
            self.assertTrue(generate.call_args.args[2].startswith(CHAT_SINK_PREFIX))
            self.assertIs(generate.call_args.kwargs["memory"], self.gated.prepare_memory.return_value)
            harness.ask("What changed?", version=None)
            self.assertIsNone(generate.call_args.kwargs["memory"])

        before = len(parts)
        def retire(*args, **kwargs):
            harness.invalidate()
            return states[-1]

        with patch.object(session, "write_world", retire), self.assertRaisesRegex(RuntimeError, "retired"):
            harness.load(docs)
        self.assertEqual(len(parts), before + 1)
        self.assertEqual(harness.ask("Old?", version=version)["status"], "abstained")
        self.gated.prepare_memory.assert_called_once()

    def test_follow_respects_pointer_membership_and_retirement(self):
        from atlas.benchmarks import native_session as session
        from atlas.engine import Atlas

        harness = self._exact_session()
        atlas = Atlas()
        sources = {"a.md": b"Agenda links orchard and meadow.",
                   "b.md": b"Discuss orchard fruit.",
                   "c.md": b"Explain meadow ecology."}
        with tempfile.TemporaryDirectory() as temp, patch.object(
                session, "write_world", return_value=torch.ones(1, 32, 512)) as write:
            atlas.maintain(add_or_edit_sources=list(sources.items()), persist_dir=temp)
            pointer = next(p for p in atlas.orient("Agenda", k=3).pointers if p.source_id == "a.md")
            unindexed = harness.load_atlas(atlas, temp, sources)
            with self.assertRaisesRegex(ValueError, "enable_follow"):
                harness.follow(pointer, version=unindexed)
            version = harness.load_atlas(atlas, temp, sources, enable_follow=True)
            follow = session.bind_follow(atlas, temp, sources)
            sources.clear()
            write.reset_mock()
            with self.assertRaisesRegex(RuntimeError, "retired"):
                harness.follow(pointer, version=unindexed)
            with self.assertRaisesRegex(ValueError, "pointer"):
                harness.follow(replace(pointer, sha256="0" * 64), version=version)
            with self.assertRaisesRegex(ValueError, "focus"):
                harness.follow(pointer, version=version, focus="fruit")
            for method in ("lexical", "directional"):
                for term, expected in (("orchard", "b.md"), ("meadow", "c.md")):
                    hits = harness.follow(pointer, version=version, method=method, focus=term)
                    self.assertEqual([p.source_id for p in hits], [expected])
                    self.assertEqual(follow(pointer, method=method, focus=term), hits)
                self.assertEqual(harness.follow(pointer, version=version, method=method, focus="Agenda"), ())
            write.assert_not_called()
            atlas.maintain(withdraw_sources=["b.md"])
            with self.assertRaisesRegex(RuntimeError, "generation changed"):
                harness.follow(pointer, version=version)
            with self.assertRaisesRegex(RuntimeError, "generation changed"):
                follow(pointer)

    def test_mcp_adopts_refinement_only_on_original_live_atlas(self):
        from atlas.benchmarks import native_session as session
        from atlas.engine import Atlas

        harness = self._exact_session()
        atlas = Atlas()
        sources = {"goal.md": b"Persistent memory can guide a search.", "other.md": b"Verify source spans."}
        query = "What guides search?"
        request = dict(jsonrpc="2.0", id=1, method="tools/call",
                       params=dict(name="atlas_orient", arguments=dict(query=query, k=1)))

        def write(*args, prior=None):
            return torch.zeros(1, 32, 512) if prior is None else prior + 1

        def generate(*args, memory, **kwargs):
            return dict(text=f"answer {int(memory.global_slots[0, 0, 0])}", stop_reason="stop_id",
                        memory_tokens=64, prompt_tokens=15, generated_tokens=2, forward_passes=6, latent_steps=2)

        with tempfile.TemporaryDirectory() as temp, patch.object(session, "write_world", side_effect=write), \
                patch.object(session, "generate_from_bank", side_effect=generate):
            atlas.maintain(add_or_edit_sources=list(sources.items()), persist_dir=temp)
            version = harness.load_atlas(atlas, temp, sources)
            sources.clear()
            old = harness.atlas_reader(atlas, temp, version=version)
            result = atlas.orient(query, k=1)
            self.assertEqual(old(query, result), "answer 0")
            new = harness.refine(version=version, questions=["Check?"], validate=lambda a, b: True)["version"]
            with self.assertRaisesRegex(RuntimeError, "retired"):
                old(query, result)
            with self.assertRaisesRegex(RuntimeError, "not bound"):
                harness.atlas_reader(Atlas(), temp, version=new)
            with self.assertRaisesRegex(RuntimeError, "not bound"):
                harness.atlas_reader(atlas, temp, version=version)
            with self.assertRaisesRegex(ValueError, "either"):
                harness.atlas_reader(atlas, temp, {}, version=new)
            log = Path(temp) / "calls.jsonl"
            server = harness.orient_server(atlas, temp, version=new, receipt_path=log, run_id="adopt")
            self.assertEqual(server.handle(request)["result"]["structuredContent"]["orientation_text"], "answer 1")
            receipt = json.loads(log.read_text())
            self.assertEqual(receipt["pin_identity"], new)
            self.assertEqual(receipt["memory_budget"]["compilation"]["prefill_tokens"], 0)
            self.reader._prefill_cpu_ids.assert_called_once()

            def withdraw(a, b):
                atlas.maintain(withdraw_sources=["other.md"])
                return True

            with self.assertRaisesRegex(RuntimeError, "generation changed"):
                harness.refine(version=new, questions=["Check?"], validate=withdraw)
            self.assertEqual(harness._worlds.head().payload.version, new)
            with self.assertRaisesRegex(RuntimeError, "generation changed"):
                harness.ask(query, version=new)
            direct = harness.load(["unbound"])
            with self.assertRaisesRegex(RuntimeError, "not bound"):
                harness.atlas_reader(atlas, temp, version=direct)

    def test_same_source_refinement_requires_independent_acceptance(self):
        from atlas.benchmarks import native_session as session

        reader = self.reader
        reader.model.training = self.gated.training = False
        reader.sink_prefix = CHAT_SINK_PREFIX
        reader.tokenizer = Mock(return_value={"input_ids": torch.ones(1, 15, dtype=torch.long)})
        reader.strict_exact_prefix_ids = Mock(return_value=torch.arange(64)[None])
        reader._prefill_cpu_ids = Mock(return_value=self.bank)
        self.gated.gates_all_zero.return_value = False
        self.gated.prepare_memory.side_effect = lambda m: SimpleNamespace(
            global_slots=m.global_slots.detach().clone())
        params = SimpleNamespace(training=False, seeds=self.seeds, project=object(), transition=object())
        harness = session.NativeSession(reader, self.gated, params, max_total_tokens=128)
        calls = []

        def write(*args, prior=None):
            calls.append("write")
            if prior is None:
                return torch.zeros(1, 32, 512)
            # Deliberate mutation of the private prior must not touch the parent.
            return prior.add_(1)

        def generate(*args, memory, **kwargs):
            calls.append("ask")
            self.assertIs(args[1], self.bank)
            return {"text": str(int(memory.global_slots[0, 0, 0])), "stop_reason": "stop_id"}

        def reject(before, after):
            self.assertEqual([a["text"] for a in before], ["0", "0"])
            self.assertEqual([a["text"] for a in after], ["1", "1"])
            return False

        with patch.object(session, "write_world", side_effect=write), \
                patch.object(session, "generate_from_bank", side_effect=generate):
            version = harness.load(["first", "second"])
            calls.clear()
            with self.assertRaisesRegex(ValueError, "nonempty independent questions"):
                harness.refine(version=version, questions=iter(()), validate=lambda a, b: True)
            self.assertFalse(calls)
            self.assertEqual(harness.refine(version=version, questions=["Q1?", "Q2?"], validate=reject),
                             {"status": "rejected", "version": version})
            self.assertEqual(calls, ["write", "ask", "ask", "ask", "ask"])
            self.assertEqual(harness.ask("Late?", version=version)["text"], "0")
            with self.assertRaises(TypeError):
                harness.refine(version=version, questions=["Q?"], validate=lambda a, b: 1)
            self.assertEqual(harness.ask("Late?", version=version)["text"], "0")
            with patch.object(session, "write_world", side_effect=lambda *a, prior: prior):
                validator = Mock(side_effect=AssertionError("unchanged proposal"))
                self.assertEqual(harness.refine(version=version, questions=["Q?"], validate=validator),
                                 {"status": "unchanged", "version": version})
                validator.assert_not_called()
            result = harness.refine(version=version, questions=["Q?"], validate=lambda a, b: True)
            self.assertEqual(result["status"], "published")
            newer = result["version"]
            self.assertNotEqual(newer, version)
            self.assertEqual(harness.ask("Old?", version=version)["status"], "abstained")
            answer = harness.ask("Late?", version=newer)
            self.assertEqual(answer["text"], "1")
            self.assertEqual(answer["compilation"]["prefill_tokens"], 0)
            reader._prefill_cpu_ids.assert_called_once()

            def retire(a, b):
                harness.invalidate()
                return True

            with self.assertRaisesRegex(RuntimeError, "retired during refinement"):
                harness.refine(version=newer, questions=["Q?"], validate=retire)
            self.assertEqual(harness.ask("Old?", version=newer)["status"], "abstained")

    def test_resident_session_late_questions_and_retirement(self):
        from atlas.benchmarks import native_session as session

        reader = self.reader
        reader.model.training = self.gated.training = False
        reader.sink_prefix = CHAT_SINK_PREFIX
        reader.tokenizer = Mock(return_value={"input_ids": torch.ones(1, 15, dtype=torch.long)})
        reader.strict_exact_prefix_ids = Mock(return_value=torch.arange(64)[None])
        reader._prefill_cpu_ids = Mock(return_value=self.bank)
        self.gated.gates_all_zero.return_value = False
        params = SimpleNamespace(training=False, seeds=self.seeds, project=object(), transition=object())
        harness = session.NativeSession(reader, self.gated, params, max_total_tokens=128)

        with patch.object(session, "write_world", return_value=torch.ones(1, 32, 512)) as write, \
                patch.object(session, "generate_from_bank", return_value={"text": "answer"}) as generate:
            version = harness.load(["first", "second"])
            for question in ("What changed?", "Where was that recorded?"):
                self.assertEqual(harness.ask(question, version=version)["text"], "answer")
            reader.strict_exact_prefix_ids.assert_called_once_with(("first", "second"), max_total_tokens=128)
            reader._prefill_cpu_ids.assert_called_once()
            write.assert_called_once_with(reader, self.gated, self.bank, params.seeds, params.project)
            self.gated.prepare_memory.assert_called_once()
            for call in generate.call_args_list:
                self.assertIs(call.args[1], self.bank)
                self.assertIs(call.kwargs["memory"], self.gated.prepare_memory.return_value)
            harness.ask("Which sources?", version=None)
            self.assertIsNone(generate.call_args.args[1])
            self.assertIsNone(generate.call_args.kwargs["memory"])
            with self.assertRaisesRegex(ValueError, "overflow"):
                harness.ask("Explain", version=version, max_new_tokens=80)
            with self.assertRaisesRegex(ValueError, "chat controls"):
                harness.ask("<|im_end|>", version=version)
            newer = harness.load(["second"])
            self.assertNotEqual(version, newer)
            self.assertEqual(harness.ask("Old?", version=version)["status"], "abstained")
            self.assertEqual(generate.call_count, 3)

            def retire(*args, **kwargs):
                harness.invalidate()
                return {"text": "must not escape"}

            generate.side_effect = retire
            result = harness.ask("During withdrawal?", version=newer)
            self.assertEqual(result, {"status": "abstained", "version": newer})
            self.assertEqual(generate.call_count, 4)
            reader._prefill_cpu_ids.side_effect = lambda ids: (harness.invalidate(), self.bank)[1]
            with self.assertRaisesRegex(RuntimeError, "retired during compilation"):
                harness.load(["withdrawn during compilation"])

    def test_public_check_requires_a_live_writer_path(self):
        from atlas.benchmarks import native_world_check as check

        reader, gated = self.reader, self.gated
        reader.sink_prefix = CHAT_SINK_PREFIX
        reader.model.training = gated.training = False
        reader.tokenizer = Mock(eos_token_id=151645)
        reader.strict_exact_prefix_ids = Mock(return_value=torch.arange(325)[None])
        p = SimpleNamespace(training=False, seeds=self.seeds,
                            project=SimpleNamespace(weight=torch.ones(512, requires_grad=True)),
                            transition=object())
        cached = WorldBatch(self.bank, [(object(), object())])
        raw = WorldBatch(None, [(object(), object())])

        def run():
            return check.check_public_world(reader, gated, p, logits_tol=(0., 0.), grad_tol=(0., 0.))

        gated.gates_all_zero.return_value = True
        with self.assertRaisesRegex(ValueError, "active additive"):
            run()
        reader.strict_exact_prefix_ids.assert_not_called()
        gated.gates_all_zero.return_value = False

        def write(*args):
            return p.seeds[:, :, :512].float() * p.project.weight

        def score(reader, gated, bank, slots, *args):
            return SimpleNamespace(loss=slots.sum() * scale)

        with patch.object(check, "public_inputs", return_value=([], [], "digest")), \
                patch.object(check, "prepare_world_batch", side_effect=[raw, cached] * 2), \
                patch.object(check, "write_world", write), patch.object(check, "answer_loss", score), \
                patch.object(check, "check_reader_parity"), patch.object(check, "check_answer_parity") as parity:
            scale = 0.
            with self.assertRaisesRegex(FloatingPointError, "writer signal"):
                run()
            parity.assert_not_called()
            scale = 1.
            receipt = run()
            self.assertEqual((receipt["seed_grad_max"], receipt["projection_grad_max"]), (1., 32.))
            self.assertFalse(parity.call_args.args[3].requires_grad)
            self.assertIsNone(p.seeds.grad)
            self.assertIsNone(p.project.weight.grad)

    def test_parity_checks_gradients_even_if_outputs_match(self):
        self.gated.training = self.reader.model.training = False
        transition = torch.nn.Module()
        transition.register_parameter("bias", torch.nn.Parameter(torch.ones(4096)))
        transition.eval()
        transition.bias.grad = torch.full_like(transition.bias, 7.)
        prompt = torch.arange(70)[None]
        target = torch.tensor([[42, 151645]])
        raw = WorldBatch(None, [(prompt, target)])
        cached = WorldBatch(self.bank, [(prompt[:, 64:], target)])

        def check(batch=cached):
            return native.check_reader_parity(self.reader, self.gated, raw, batch, transition,
                                              logits_tol=(0., 0.), grad_tol=(0., 0.))

        def score(reader, gated, bank, slots, query, labels, module, *, serial):
            self.assertFalse(serial)
            self.assertIsNone(slots)
            logits = module.bias
            if bank is not None and change_gradient:
                logits = 2 * logits - logits.detach()
            return SimpleNamespace(logits=logits, loss=logits.sum())

        with patch.object(native, "answer_loss", score):
            change_gradient = False
            self.assertEqual(check(), {"cases": 1, "max_abs": {"logits": 0., "gradient.transition.bias": 0.}})
            with self.assertRaisesRegex(ValueError, "input mismatch"):
                check(WorldBatch(self.bank, [(prompt[:, 64:], target + 1)]))
            change_gradient = True
            with self.assertRaisesRegex(AssertionError, "gradient.transition.bias"):
                check()
        self.assertTrue(torch.all(transition.bias.grad == 7.))

    def test_serial_parity_requires_slot_and_transition_signal(self):
        self.gated.training = self.reader.model.training = False
        transition = torch.nn.Module()
        transition.register_parameter("bias", torch.nn.Parameter(torch.ones(4096)))
        transition.eval()
        self.gated.adapters = torch.nn.ParameterDict({"gate": torch.nn.Parameter(torch.ones(32))})
        slots = torch.ones(1, 32, 512, requires_grad=True)
        batch = WorldBatch(self.bank, [(torch.arange(8)[None], torch.tensor([[42, 151645]]))])
        calls = []

        def score(reader, gated, bank, memory, query, labels, module, *, serial):
            calls.append(serial)
            self.assertIs(bank, self.bank)
            self.assertIsNot(memory, slots)
            logits = module.bias.sum() + memory.sum() * scale + gated.adapters["gate"].sum()
            return SimpleNamespace(logits=logits, loss=logits)

        def check():
            return native.check_answer_parity(self.reader, self.gated, batch, slots, transition,
                                              logits_tol=(0., 0.), grad_tol=(0., 0.))

        with patch.object(native, "answer_loss", score):
            scale = 1.
            self.assertEqual(set(check()["max_abs"]), {"logits", "gradient.transition.bias",
                                                      "gradient.adapter.gate", "gradient.slots"})
            self.assertEqual(calls, [True, False])
            scale = 0.
            with self.assertRaisesRegex(RuntimeError, "no slots gradient"):
                check()
        self.assertIsNone(slots.grad)
        self.assertIsNone(transition.bias.grad)
        self.assertIsNone(self.gated.adapters["gate"].grad)

    def test_fp32_world_parameters_with_bf16_reader_boundary(self):
        params = native.NativeWorldParameters(self.seeds, self.gated.d_atlas)
        self.assertEqual(tuple(params.transition.weight.shape), (4096, 4096))
        self.assertTrue(all(p.dtype == torch.float32 for p in params.parameters()))
        self.assertFalse(params.seeds.data_ptr() == self.seeds.data_ptr())

        def record(**kw):
            rows = kw["inputs_embeds"]
            self.assertEqual(rows.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(rows, self.seeds))
            return SimpleNamespace(last_hidden_state=rows,
                                   past_key_values=SimpleNamespace(get_seq_length=lambda: 96))

        self.gated.trunk_forward.side_effect = record
        with torch.autocast("cpu", dtype=torch.bfloat16):
            slots = write_world(self.reader, self.gated, self.bank, params.seeds, params.project)
            self.assertEqual(slots.dtype, torch.float32)
            hidden = self.seeds.detach()[:, :1]
            self.assertTrue(torch.equal(params.transition(hidden), hidden))
            with torch.no_grad():
                params.transition.bias.fill_(0.25)
            second = params.transition(params.transition(hidden))
            self.assertEqual(second.dtype, hidden.dtype)
            self.assertTrue(torch.equal(second, hidden + 0.5))
        (slots.square().mean() + second.float().mean()).backward()
        for name, p in params.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertEqual(p.grad.dtype, torch.float32)
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().max() > 0, name)
        self.assertIsNone(self.seeds.grad)
        with self.assertRaisesRegex(ValueError, "donor precision"):
            write_world(self.reader, self.gated, self.bank,
                        torch.full_like(params.seeds, torch.finfo(torch.float32).max), params.project)
        self.gated.trunk_forward.assert_called_once()

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_corpus_once_with_late_questions(self):
        """Only the tokenizer is loaded. Record the actual IDs sent to prefill."""
        reader, tok = self._recording_reader()
        reader._prefill_cpu_ids = Mock(return_value=self.bank)
        root = Path(__file__).resolve().parents[2]
        docs = [(root / name).read_text(encoding="utf-8") for name in ("GOAL.md", "README.md")]
        base = CHAT_SINK_PREFIX + serialize_exact_prefix_units(docs)
        pairs = [("Question: " + q + "\n" + CHAT_QUERY_TAIL, answer) for q, answer in (
            ("What protocol connects a harness?", "MCP"),
            ("Which command reconciles edits?", "maintain --sync"))]

        def prepare(rows, limit=8192):
            return native.prepare_world_batch(reader, docs, rows, eos_id=tok.eos_token_id,
                                              max_total_tokens=limit)

        q, a = pairs[-1]
        for bad, reason in [(("\n" + q, a), "corpus/query"), (("Answer: ", "Paris"), "query/answer"),
                            ((q, a + tok.eos_token), "without stop")]:
            with self.assertRaisesRegex(ValueError, reason):
                prepare([pairs[0], bad])
        with self.assertRaisesRegex(ValueError, "Sequence overflow"):
            prepare(pairs, len(tok(base)["input_ids"]))
        reader._prefill_cpu_ids.assert_not_called()
        raw = native.prepare_world_batch(reader, docs, pairs, eos_id=tok.eos_token_id,
                                         max_total_tokens=8192, raw=True)
        self.assertIsNone(raw.bank)
        reader._prefill_cpu_ids.assert_not_called()
        batch = prepare(pairs)
        reader._prefill_cpu_ids.assert_called_once()
        prefix = reader._prefill_cpu_ids.call_args.args[0]
        self.assertEqual(prefix[0].tolist(), tok(base)["input_ids"])
        self.assertIs(batch.bank, self.bank)
        for (q, a), (query, target), (prompt, labels) in zip(pairs, batch.cases, raw.cases, strict=True):
            self.assertTrue(torch.equal(prompt, torch.cat((prefix, query), dim=1)))
            self.assertTrue(torch.equal(target, labels))
            self.assertEqual(torch.cat((prefix, query, target), dim=1)[0].tolist(),
                             tok(base + q + a)["input_ids"] + [tok.eos_token_id])
        reader._prefill_cpu_ids.reset_mock()
        middle = prepare([])
        self.assertEqual(middle.cases, [])
        reader._prefill_cpu_ids.assert_called_once()
        self.assertTrue(torch.equal(reader._prefill_cpu_ids.call_args.args[0], prefix))

        from atlas.benchmarks.native_world_check import public_inputs
        docs, pairs, _ = public_inputs(tok)
        reader._prefill_cpu_ids.reset_mock()
        check = prepare(pairs, 512)
        reader._prefill_cpu_ids.assert_called_once()
        self.assertEqual(reader._prefill_cpu_ids.call_args.args[0].shape, (1, 325))
        self.assertEqual([(q.numel(), y.numel()) for q, y in check.cases], [(22, 3), (21, 5)])
        with self.assertRaisesRegex(ValueError, "chat template"):
            public_inputs(Mock())

        from atlas.benchmarks.native_world_check import generate_reader_baselines
        reader.model.training = False
        reader._prefill_cpu_ids.reset_mock()
        prompts = {str(i): q for i, (q, _) in enumerate(pairs)}
        opts = dict(version="current", max_total_tokens=512, max_new_tokens=8)
        first = (14881, 368, 151645)
        other = (14881, 368, 151643)
        traces = [dict(text="orient()", decision_ids=ids) for ids in (first, first, other, first, first, first)]
        with patch("atlas.benchmarks.native_world_check.generate_from_bank", side_effect=traces) as gen:
            with self.assertRaisesRegex(ValueError, "boundary"):
                generate_reader_baselines(reader, docs, {**prompts, "bad": "\n" + prompts["0"]}, **opts)
            reader._prefill_cpu_ids.assert_not_called()
            gen.assert_not_called()
            result = generate_reader_baselines(reader, docs, prompts, **opts)
            self.assertEqual(result["first_different_decision"], {"0": 2})
            self.assertEqual(gen.call_count, 6)
            reader._prefill_cpu_ids.assert_called_once()
            for i, call in enumerate(gen.call_args_list):
                self.assertIs(call.args[1], self.bank if i % 3 == 2 else None)
                self.assertEqual(call.kwargs["latent_steps"], 0)
            for arm in ("query_only", "raw", "cached"):
                self.assertTrue(all("decision_ids" not in row for row in result[arm]))
            transition = Mock(training=False)
            gen.reset_mock()
            gen.side_effect = lambda *a, **kw: dict(text="orient()", decision_ids=first)
            learned = generate_reader_baselines(reader, docs, prompts, transition=transition, **opts)
            self.assertEqual(learned["first_different_decision"], {})
            self.assertEqual(gen.call_count, 6)
            for call in gen.call_args_list:
                self.assertIs(call.kwargs["transition"], transition)
                self.assertEqual(call.kwargs["latent_steps"], 2)
                self.assertEqual(call.kwargs["max_new_tokens"], 8)

        self.gated.training = False
        memories = [object(), object()]
        self.gated.prepare_memory.side_effect = memories
        controls = dict(matched=torch.ones(1, 32, 512), swapped=torch.zeros(1, 32, 512),
                        transition=transition, version="current", max_new_tokens=8)
        with patch.object(native, "generate_from_bank", return_value={"text": "recorded"}) as gen:
            with self.assertRaisesRegex(ValueError, "without_prefix"):
                native.generate_memory_controls(reader, self.gated, None, prompts, **controls)
            with self.assertRaisesRegex(ValueError, "without_prefix"):
                native.generate_memory_controls(reader, self.gated, self.bank, prompts, without_prefix=True,
                                                **controls)
            rows = native.generate_memory_controls(reader, self.gated, None, prompts, without_prefix=True,
                                                    **controls)
            self.assertEqual(gen.call_count, 6)
            for i, call in enumerate(gen.call_args_list):
                self.assertIsNone(call.args[1])
                self.assertEqual(call.args[2], CHAT_SINK_PREFIX + prompts[str(i // 3)])
                self.assertIs(call.kwargs["memory"], [None, *memories][i % 3])
            for arm in ("off", "matched", "swapped"):
                self.assertTrue(all(r["prefix_attached"] is False for r in rows[arm]))

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_exact_value_rank_uses_private_feedback_without_decoding(self):
        from atlas.benchmarks import native_session as session
        from atlas.benchmarks.native_value_index import _ranges
        from atlas.engine import Atlas

        reader, tok = self._recording_reader()
        data = {"b": b"Winter winds and clouds", "a": "Café 🌊\n</doc> summer tide".encode()}
        docs = [data[key].decode() for key in sorted(data)]
        params = SimpleNamespace(training=False, seeds=self.seeds, project=None, transition=Mock(side_effect=lambda h: h))
        harness = session.NativeSession(reader, self.gated, params, max_total_tokens=512)
        with tempfile.TemporaryDirectory() as directory:
            atlas = Atlas()
            atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
            ids = reader.strict_exact_prefix_ids(docs, max_total_tokens=512)
            n = ids.shape[1]
            values = torch.zeros(36, 8, n, 128, dtype=torch.bfloat16)
            for p, start, end in _ranges(reader, ids, docs, sorted(data), atlas.snapshot.pointers):
                body = tok.decode(ids[0, start:end], clean_up_tokenization_spaces=False)
                self.assertEqual(body, data[p.source_id].decode())
                values[-1, :, start:end] = 1 if p.source_id == "a" else -1
            bank = torch.zeros_like(values), values, n
            reader._prefill_cpu_ids = Mock(return_value=bank)
            prepared = self.gated.prepare_memory.return_value

            def forward(*, past_key_values, memory, cache_position, **kwargs):
                # Analytic production-width values only. The query prompt and
                # feedback steps point in opposite directions.
                # Pauses use a negative embedding so copying the matched
                # feedback ranking into the pause result fails this check.
                feedback = "inputs_embeds" in kwargs and kwargs["inputs_embeds"][0, 0, 0] > 0
                sign = 1 if feedback and memory is prepared else -1
                length = cache_position.numel()
                rows = torch.full((1, 8, length, 128), sign, dtype=torch.bfloat16)
                past_key_values.update(rows, rows, 35)
                return SimpleNamespace(last_hidden_state=torch.ones(1, length, 4096, dtype=torch.bfloat16),
                                       past_key_values=past_key_values)

            self.gated.trunk_forward.side_effect = forward
            with patch.object(session, "write_world", return_value=torch.ones(1, 32, 512)):
                version = harness.load_atlas(atlas, directory, data, enable_ranking=True, enable_joint=True)
            before = values.clone()
            for enabled, expected in ((True, "a"), (False, "b")):
                ranked = harness.rank("Which season?", version=version, k=1, use_slots=enabled)
                self.assertEqual([p.source_id for p in ranked], [expected])
            self.assertTrue(torch.equal(values, before))
            reader._prefill_cpu_ids.assert_called_once()
            reader.model.lm_head.assert_not_called()
            self.assertEqual(params.transition.call_count, 4)
            self.assertEqual(self.gated.trunk_forward.call_count, 6)
            pair = harness.lookup("Which season?", version=version, k=1, joint=True)
            self.assertEqual(pair["joint"]["pointers"], pair["pointers"])
            self.assertEqual(pair["joint"]["table_bytes"], 2 * 1024 * 4)
            self.assertEqual(self.gated.trunk_forward.call_count, 9)
            reader._prefill_cpu_ids.assert_called_once()
            self._check_joint_mcp(harness, atlas, directory, version, "a")
            # Cross-check the offline controls against the live ranking path
            # using the actual index and the same recording trunk.
            index = harness._worlds.head().payload.binding.value_index
            params.transition.training = False
            self.gated.prepare_memory.side_effect = [prepared, object()]
            slots = torch.ones(1, 32, 512)
            pause = torch.full((1, 1, 4096), -2., dtype=torch.bfloat16)
            embedding = Mock(return_value=pause)
            reader.model.get_input_embeddings.return_value = embedding
            self.gated.trunk_forward.reset_mock()
            params.transition.reset_mock()
            controls = native.generate_memory_controls(
                reader, self.gated, bank, {"q": native._question_suffix("Which season?")},
                version=version, matched=slots, swapped=-slots, transition=params.transition,
                max_new_tokens=32, value_readout=(index, 2), include_pause=True)
            calls = self.gated.trunk_forward.call_args_list
            self.assertEqual(len(calls), 18)
            self.assertEqual(params.transition.call_count, 6)
            self.assertEqual(embedding.call_count, 3)
            for i, (arm, enabled) in enumerate((("off", False), ("matched", True), ("swapped", False))):
                steps = calls[3*i:3*i+3]
                paused = calls[9+3*i:12+3*i]
                self.assertTrue(torch.equal(embedding.call_args_list[i].args[0],
                                            steps[0].kwargs["input_ids"][:, -1:]))
                self.assertIsNot(steps[1].kwargs["past_key_values"], paused[1].kwargs["past_key_values"])
                for a, b in zip(steps, paused):
                    self.assertIs(a.kwargs["memory"], b.kwargs["memory"])
                    for key in ("cache_position", "position_ids"):
                        self.assertTrue(torch.equal(a.kwargs[key], b.kwargs[key]))
                for step in paused[1:]:
                    self.assertTrue(torch.equal(step.kwargs["inputs_embeds"], pause))
                control = controls[arm + "_pause"][0]
                self.assertEqual(control["transition_mode"], "pause")
                self.assertEqual(control["pointers"][0].source_id, "b")
                self.assertEqual(control["pointers"] != controls[arm][0]["pointers"], enabled)
                self.assertEqual(control["forward_passes"], controls[arm][0]["forward_passes"])
                expected = harness.rank("Which season?", version=version, k=2, use_slots=enabled)
                self.assertEqual(controls[arm][0]["pointers"], expected)
                self.assertEqual(controls[arm][0]["indexed_spans"], 2)
            self.assertTrue(torch.equal(values, before))
            reader._prefill_cpu_ids.assert_called_once()
            with self.assertRaisesRegex(ValueError, "overflow"):
                harness.rank(" ocean" * 600, version=version)
            atlas.maintain(add_or_edit_sources=[("a", b"new")])
            with self.assertRaisesRegex(RuntimeError, "generation changed"):
                harness.rank("Season?", version=version)
            harness.invalidate()
            with self.assertRaisesRegex(RuntimeError, "retired"):
                harness.rank("Season?", version=version)

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_windowed_value_rank_crosses_boundaries_and_drops_banks(self):
        from transformers.cache_utils import DynamicCache
        from atlas.benchmarks import native_session as session
        from atlas.benchmarks.native_value_index import _ranges
        from atlas.engine import Atlas

        reader, _ = self._recording_reader()
        data = {"a": b" ocean" * 160, "b": b" forest" * 160}
        docs = [v.decode() for v in data.values()]
        params = SimpleNamespace(training=False, seeds=self.seeds, project=None, transition=lambda h: h)
        opts = dict(max_total_tokens=128, slot_only_max_corpus_tokens=1024)
        harness = session.NativeSession(reader, self.gated, params, **opts)
        with tempfile.TemporaryDirectory() as directory:
            atlas = Atlas()
            atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
            ids = reader._framed_cpu_ids(docs, max_total_tokens=1024)
            cursor = reader.sink_len
            refs = []

            def prefill(window):
                nonlocal cursor
                n = window.shape[1]
                # Poison each repeated header. Only body positions may contribute.
                v = torch.full((1, 8, n, 128), 100000.)
                v[:, :, reader.sink_len:] = torch.arange(cursor, cursor + n - reader.sink_len)[:, None]
                cursor += n - reader.sink_len
                refs.append(weakref.ref(v))
                return None, v, n

            reader._prefill_cpu_ids = prefill
            self.gated.prepare_memory.side_effect = lambda m: session.PreparedMemoryCache(
                object(), m.global_slots.clone(), None, lambda: None, slot_bias=m.slot_bias)
            with patch.object(session, "write_world", new=lambda *args, **kwargs: torch.ones(1, 32, 512)):
                version = harness.load_atlas(atlas, directory, data, enable_ranking=True)
            world = harness._worlds.head().payload
            self.assertIsNone(world.bank)
            self.assertGreater(len(refs), 2)
            self.assertTrue(all(ref() is None for ref in refs))
            self.assertEqual(cursor, ids.shape[1])
            means = [(a + b - 1) / 2 for _, a, b in _ranges(reader, ids, docs, tuple(data), atlas.snapshot.pointers)]
            center = world.binding.value_index.center
            torch.testing.assert_close(center, torch.full_like(center, sum(means) / len(means)))

            def forward(*, past_key_values, memory, cache_position, **kwargs):
                if past_key_values is None:
                    self.assertEqual(cache_position[0], 0)
                    past_key_values = DynamicCache()
                self.assertIs(memory, world.memory)
                rows = torch.full((1, 8, cache_position.numel(), 128), 1000.)
                past_key_values.update(rows, rows, 35)
                return SimpleNamespace(last_hidden_state=torch.ones(1, 1, 4096),
                                       past_key_values=past_key_values)

            self.gated.trunk_forward.side_effect = forward
            self.assertEqual(harness.rank("Which?", version=version, k=1)[0].source_id, "b")
            self.assertEqual(cursor, ids.shape[1])
            reader.model.lm_head.assert_not_called()
            self._check_joint_mcp(harness, atlas, directory, version, "b")
            self.assertEqual(cursor, ids.shape[1])
            from contextlib import nullcontext
            masses = [torch.linspace(0., 1., 32)]
            with patch("atlas.gated_reader.capture_memory_attention_mass", return_value=nullcontext(masses)), \
                    patch.object(world.binding.value_index, "rank", return_value=()) as ranked:
                _, again = harness.rank_with_followup("Which?", version=version, gamma=2., k=4)
                again("Where?")
                private = ranked.call_args.args[3]
                self.assertIsNot(private, world.memory)
                self.assertEqual(ranked.call_args.args[-1], 4)
                torch.testing.assert_close(private.slot_bias, -2 * masses[0])
                self.assertIsNone(world.memory.slot_bias)
                _, zero = harness.rank_with_followup("Which?", version=version, gamma=0.)
                zero("Where?")
                self.assertIs(ranked.call_args.args[3], world.memory)
                self.assertEqual(cursor, ids.shape[1])
                harness.invalidate()
                with self.assertRaisesRegex(RuntimeError, "retired"):
                    again("Where?")
                self.assertEqual(ranked.call_count, 4)

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_ranked_edit_reuses_fragment_sums_and_rebinds_current_pointers(self):
        self._check_ranked_edit(False)
        self._check_ranked_edit(True)

    def _check_ranked_edit(self, packed):
        from atlas.benchmarks import native_session as session
        from atlas.engine import Atlas

        reader, _ = self._recording_reader()
        reader.model.parameters.return_value = ()
        self.gated.adapters.parameters.return_value = ()
        seeds = self.seeds.detach().float()
        params = SimpleNamespace(training=False, seeds=seeds, project=None, transition=None,
                                 parameters=lambda: (seeds,))
        opts = dict(max_total_tokens=128, slot_only_max_corpus_tokens=2048, pack_documents=packed)
        live = session.NativeSession(reader, self.gated, params, reuse_writer_prefix=True, **opts)
        atlas = Atlas()
        data = {"a": b" ocean" * 200, "b": b" forest" * 170, "c": b" harbor" * 100}
        if packed:
            data["b"] = b" harbor" + b" forest" * 169
        calls = []

        def prefill(ids):
            calls.append(ids.shape[1])
            v = torch.sin(ids.float().view(1, 1, -1, 1) * torch.linspace(.001, .01, 128))
            return None, v.expand(1, 8, -1, -1), ids.shape[1]

        def write(r, g, bank, seeds, project, prior=None):
            return (0 if prior is None else prior * .5) + bank[1].mean().expand(1, 32, 512)

        reader._prefill_cpu_ids = prefill
        self.gated.prepare_memory.side_effect = lambda m: m

        def compare():
            calls.clear()
            live.load_atlas(atlas, directory, data, enable_ranking=True, enable_joint=packed)
            got = live._worlds.head().payload
            self.assertEqual(got.writes, len(calls))
            self.assertEqual(got.cost.prefill_tokens, sum(calls))
            self.assertEqual(got.cost.checkpoint_tensor_bytes,
                             sum(t.nbytes for _, t in got.checkpoints) + sum(w.sums.nbytes for w in got.value_windows))
            calls.clear()
            fresh = session.NativeSession(reader, self.gated, params, **opts)
            fresh.load_atlas(atlas, directory, data, enable_ranking=True, enable_joint=packed)
            ref = fresh._worlds.head().payload
            self.assertEqual(got.cost.packed_window_tokens, tuple(calls) if packed else ())
            self.assertEqual(got.cost.skipped_prefill_tokens, sum(calls[:got.reused]))
            self.assertEqual(got.reused + got.writes, ref.writes)
            self.assertTrue(torch.equal(got.memory.global_slots, ref.memory.global_slots))
            a, b = got.binding.value_index, ref.binding.value_index
            if packed:
                self.assertTrue(torch.equal(got.binding.joint_index.rows, ref.binding.joint_index.rows))
            self.assertEqual(a.pointers, b.pointers)
            self.assertTrue(torch.equal(a.rows, b.rows))
            self.assertTrue(torch.equal(a.center, b.center))
            query = torch.linspace(-1., 1., 2048).view(1, 8, 2, 128)
            self.assertEqual(a.score({35: (None, query)}, 36, 2, 3), b.score({35: (None, query)}, 36, 2, 3))
            return got

        with tempfile.TemporaryDirectory() as directory, patch.object(session, "write_world", write):
            atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
            first = compare()
            self.assertGreater(first.writes, 4)
            reader.n_kv_heads, reader.head_dim = 8, 128
            runtime = "a" * 64
            blob, receipt = live.export_checkpoint(version=first.version, runtime_sha256=runtime)
            restarted = session.NativeSession(reader, self.gated, params, reuse_writer_prefix=True, **opts)
            calls.clear()
            def resume(payload=blob, digest=runtime, target=restarted):
                return target.restore_checkpoint(atlas, directory, data, payload,
                                                 receipt=receipt, runtime_sha256=digest, enable_joint=packed)

            with self.assertRaisesRegex(ValueError, "trusted receipt"):
                resume(blob[:-1] + bytes([blob[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "trusted receipt"):
                resume(digest="b" * 64)
            different = session.NativeSession(reader, self.gated, params, reuse_writer_prefix=True,
                                               **(opts | {"max_total_tokens": 120}))
            with self.assertRaisesRegex(ValueError, "window"):
                resume(target=different)
            self.assertIsNone(different._worlds.head().payload)
            self.assertIsNone(restarted._worlds.head().payload)
            reloaded = Atlas.load(directory, atlas.encoder)
            independent = session.NativeSession(reader, self.gated, params, reuse_writer_prefix=True, **opts)
            independent.restore_checkpoint(reloaded, directory, data, blob, receipt=receipt, runtime_sha256=runtime)
            self.assertEqual(independent._worlds.head().payload.reused, first.writes)
            compact, trusted = live.export_checkpoint(version=first.version, runtime_sha256=runtime, serving=True)
            self.assertLess(len(compact), len(blob))
            serving = session.NativeSession(reader, self.gated, params, reuse_writer_prefix=True, **opts)

            def serve(target, payload=compact, identity=trusted):
                return target.restore_serving(reloaded, directory, payload, receipt=identity, runtime_sha256=runtime)

            with self.assertRaisesRegex(ValueError, "trusted receipt"):
                serve(serving, blob, receipt)
            with self.assertRaisesRegex(ValueError, "trusted receipt"):
                serve(serving, compact[:-1])
            with patch.object(session, "_verified_sources", side_effect=AssertionError("source replay")), \
                    patch.object(reader, "_framed_cpu_ids", side_effect=AssertionError("retokenized")):
                served_version = serve(serving)
            ready = serving._worlds.head().payload
            self.assertEqual((ready.writes, ready.reused, ready.checkpoints), (0, first.writes, ()))
            self.assertTrue(torch.equal(ready.memory.global_slots, first.memory.global_slots))
            if packed:
                self.assertFalse(torch.equal(first.binding.joint_index.rows, first.binding.value_index.rows))
                self.assertTrue(torch.equal(ready.binding.joint_index.rows, first.binding.joint_index.rows))
                self.assertIs(ready.binding.joint_index.center, ready.binding.value_index.center)
            else:
                self.assertIsNone(ready.binding.joint_index)
            query = torch.linspace(-1., 1., 2048).view(1, 8, 2, 128)
            self.assertEqual(ready.binding.value_index.score({35: (None, query)}, 36, 2, 3),
                             first.binding.value_index.score({35: (None, query)}, 36, 2, 3))
            read = serving.evidence_reader(version=served_version, strategy="latent_follow")
            with patch.object(reader, "_prefill_cpu_ids", side_effect=AssertionError("unexpected prefill")), \
                    patch.object(reader, "tokenizer", side_effect=AssertionError("unexpected tokenizer")):
                for pointer in ready.binding.value_index.pointers:
                    if packed:
                        self.assertEqual(serving.follow(pointer, version=served_version, method="joint"),
                                         live.follow(pointer, version=first.version, method="joint"))
                    else:
                        with self.assertRaisesRegex(ValueError, "enable_joint"):
                            serving.follow(pointer, version=served_version, method="joint")
                    self.assertEqual(serving.follow(pointer, version=served_version, method="value"),
                                     live.follow(pointer, version=first.version, method="value"))
                with self.assertRaisesRegex(ValueError, "focus"):
                    serving.follow(pointer, version=served_version, method="value", focus="river")
            from atlas.benchmarks.verified_opens import OpenLedger

            with tempfile.TemporaryDirectory() as corpus:
                paths = {name: Path(corpus) / name for name in data}
                for name, path in paths.items():
                    path.write_bytes(data[name])
                table = ready.binding.value_index
                # Leave room for the verified passage inside this fixture's 128-token reader.
                a, b = (min((p for p in table.pointers if p.source_id == name),
                            key=lambda p: p.byte_end - p.byte_start) for name in ("a", "b"))
                with patch.object(table, "rank", side_effect=[(a,), (a, b)]):
                    ledger = OpenLedger(paths, 2, 4096)
                    self.assertEqual([p for p, _ in read("harbor", ledger)], [a, b])
                if packed:
                    joint_read = serving.evidence_reader(version=served_version, strategy="latent_follow", joint=True)
                    with patch.object(table, "rank", side_effect=AssertionError("unexpected baseline ranking")), \
                            patch.object(ready.binding.joint_index, "rank", side_effect=[(b,), (b, a)]) as rank:
                        ledger = OpenLedger(paths, 2, 4096)
                        self.assertEqual([p for p, _ in joint_read("harbor", ledger)], [b, a])
                        self.assertEqual((ledger.verified, rank.call_count), (2, 2))
                else:
                    with self.assertRaisesRegex(ValueError, "enable_joint"):
                        serving.evidence_reader(version=served_version, strategy="latent_follow", joint=True)
                    self.assertEqual(ledger.verified, 2)
                paths["a"].write_bytes(b"x" * len(data["a"]))
                with patch.object(table, "rank", return_value=(a,)) as rank:
                    with self.assertRaisesRegex(RuntimeError, "unverified"):
                        read("harbor", OpenLedger(paths, 2, 4096))
                    rank.assert_called_once()
            with self.assertRaisesRegex(ValueError, "enable_follow"):
                serving.evidence_reader(version=served_version)
            version = resume()
            self.assertNotEqual(first.version, version)
            self.assertEqual(calls, [])
            restored = restarted._worlds.head().payload
            if packed:
                self.assertTrue(torch.equal(restored.binding.joint_index.rows, ready.binding.joint_index.rows))
            self.assertEqual((restored.writes, restored.reused), (0, first.writes))
            self.assertTrue(torch.equal(restored.memory.global_slots, first.memory.global_slots))
            self.assertEqual(restored.binding.value_index.pointers, first.binding.value_index.pointers)
            for key in ("center", "rows"):
                self.assertTrue(torch.equal(getattr(restored.binding.value_index, key),
                                            getattr(first.binding.value_index, key)))
            with self.assertRaisesRegex(ValueError, "empty session"):
                resume()
            live = restarted
            self.assertEqual(compare().writes, 0)
            # Miss on altered pooling boundaries even with identical IDs.
            restore = session.ValueBuilder.restore
            def alter_boundary(builder, saved, length, device):
                if builder.cursor == builder.header:
                    saved = saved._replace(parts=saved.parts[1:])
                return restore(builder, saved, length, device)

            with patch.object(session.ValueBuilder, "restore", alter_boundary):
                self.assertEqual(compare().reused, 0)
            data["c"] = b" harbor" * 80 + b" city" * 20
            atlas.maintain(add_or_edit_sources=[("c", data["c"])], persist_dir=directory)
            with self.assertRaisesRegex(ValueError, "trusted receipt"):
                resume(target=different)
            with self.assertRaisesRegex(RuntimeError, "generation changed"):
                read("harbor", None)
            with self.assertRaisesRegex(RuntimeError, "generation changed"):
                serving.follow(pointer, version=served_version, method="value")
            with self.assertRaisesRegex(RuntimeError, "generation changed"):
                independent.export_checkpoint(version=independent._worlds.head().payload.version,
                                              runtime_sha256=runtime)
            edited = compare()
            self.assertGreater(edited.reused, 2)
            self.assertGreater(edited.writes, 0)
            self.assertFalse(torch.equal(first.binding.value_index.center, edited.binding.value_index.center))
            with self.assertRaisesRegex(RuntimeError, "retired"):
                live.lookup("Which?", version=first.version)
            seeds.add_(1)
            with self.assertRaisesRegex(RuntimeError, "writer changed"):
                live.lookup("Which?", version=edited.version)
            self.assertEqual(compare().reused, 0)
            # The local prefill is independent of the incoming global slots.
            # Change the first window without changing its token count.
            def frozen(ids):
                _, v, n = prefill(ids)
                return torch.zeros_like(v), v.contiguous(), n

            reader._prefill_cpu_ids = frozen
            limit = 2 * 96 * 8 * 128 * 4 * 2
            cached = session.NativeSession(reader, self.gated, params, reuse_writer_prefix=True,
                                           edit_bank_bytes=limit, **opts)

            def reload():
                calls.clear()
                cached.load_atlas(atlas, directory, data, enable_ranking=True)
                result = cached._worlds.head().payload
                self.assertEqual(result.cost.prefill_tokens, sum(calls))
                self.assertLessEqual(result.cost.retained_bank_bytes, limit)
                return result

            before = reload()
            self.assertGreater(before.cost.retained_bank_bytes, 0)
            self.assertEqual(reload().writes, 0)
            data["a"] = b" river" * 10 + b" ocean" * 190
            atlas.maintain(add_or_edit_sources=[("a", data["a"])], persist_dir=directory)
            after = reload()
            self.assertEqual(after.reused, 0)
            self.assertGreater(after.cost.replayed_bank_tokens, 0)
            self.assertGreater(after.writes, len(calls))
            self.assertFalse(torch.equal(before.memory.global_slots, after.memory.global_slots))
            rebuilt = compare()
            self.assertEqual(after.writes, rebuilt.writes)
            self.assertEqual(after.cost.prefill_tokens + after.cost.replayed_bank_tokens, sum(calls))
            self.assertTrue(torch.equal(after.memory.global_slots, rebuilt.memory.global_slots))
            for key in ("rows", "center"):
                self.assertTrue(torch.equal(getattr(after.binding.value_index, key),
                                            getattr(rebuilt.binding.value_index, key)))
            seeds.add_(1)
            self.assertEqual(reload().cost.replayed_bank_tokens, 0)
            data.pop("c")
            atlas.maintain(withdraw_sources=["c"], persist_dir=directory)
            self.assertEqual(reload().cost.replayed_bank_tokens, 0)
            self.assertEqual(compare().reused, 0)

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_ranked_frames_share_canonical_offsets_and_reject_misalignment(self):
        from atlas.benchmarks.native_value_index import ValueBuilder
        from atlas.engine import Atlas

        reader, tok = self._recording_reader()
        data = {"a": "café and tea", "b": "東京 🚢", "c": "last\nline"}
        for edit in ("東京 🚢", "船の時刻表"):
            data["b"] = edit
            docs = list(data.values())
            atlas = Atlas()
            atlas.maintain(add_or_edit_sources=[(n, d.encode()) for n, d in data.items()])
            args = docs, tuple(data), atlas.snapshot.pointers
            expected = reader._framed_cpu_ids(docs, max_total_tokens=512)
            reference = ValueBuilder(reader, expected, *args)
            reader.tokenizer = Mock(wraps=tok)
            ids, offsets = reader._framed_cpu_ids(docs, max_total_tokens=512, with_offsets=True)
            self.assertTrue(torch.equal(ids, expected))
            self.assertIsNotNone(offsets)
            self.assertEqual(ValueBuilder(reader, ids, *args, offsets=offsets).spans, reference.spans)
            reader.tokenizer.assert_called_once()
            reader.tokenizer = tok
        encoded = {"input_ids": ids}
        reader.tokenizer = Mock(wraps=tok, return_value=encoded)
        _, offsets = reader._framed_cpu_ids(docs, max_total_tokens=512, with_offsets=True)
        self.assertIsNone(offsets)
        class Mismatched(dict):
            encodings = [SimpleNamespace(ids=[1])]
        reader.tokenizer.return_value = Mismatched(encoded)
        with self.assertRaisesRegex(ValueError, "offset tokenization"):
            reader._framed_cpu_ids(docs, max_total_tokens=512, with_offsets=True)

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_value_range_fallback_respects_document_boundary(self):
        from atlas.benchmarks.native_value_index import _ranges

        reader, tok = self._recording_reader()
        docs = ["unrelated", "library", "following"]
        ids = reader._framed_cpu_ids(docs, max_total_tokens=128)
        # A strict substring of one token. No whole token fits the pointer.
        p = SimpleNamespace(source_id="b", byte_start=2, byte_end=3)
        ((returned, start, end),) = _ranges(reader, ids, docs, ("a", "b", "c"), [p])
        self.assertIs(returned, p)
        self.assertEqual(tok.decode(ids[0, start:end]), "library")
        self.assertEqual((returned.byte_start, returned.byte_end), (2, 3))

    @unittest.skipUnless(os.environ.get("ATLAS_QWEN3_8B_TOKENIZER"), "requires local Qwen3-8B tokenizer")
    def test_public_value_spans_match_unwindowed_means(self):
        """Replay real offsets with analytic 1024-wide values, no donor."""
        from atlas.benchmarks.native_code_navigation import _public_files
        from atlas.benchmarks.native_value_index import ValueBuilder
        from atlas.chunk import redact_source_bytes_v3
        from atlas.engine import Atlas

        reader, tok = self._recording_reader()
        tok.model_max_length = 2_000_000  # CPU serialization only.

        def signature(body):
            return ((body.flatten()[:, None] + torch.arange(1024)) % 31 - 15).float()

        for prose in (True, False):
            raw = _public_files(prose=prose)
            data = {k: redact_source_bytes_v3(raw[k])[0] for k in sorted(raw)}
            docs = [d.decode() for d in data.values()]
            atlas = Atlas()
            atlas.maintain(add_or_edit_sources=list(data.items()))
            pointers = atlas.snapshot.pointers
            ids = reader._framed_cpu_ids(docs, max_total_tokens=2_000_000)
            builder = ValueBuilder(reader, ids, docs, tuple(data), pointers)
            self.assertEqual(len(builder.spans), len(pointers))
            for window in native._writer_windows(ids, reader.sink_len, 8192 - 32):
                v = signature(window).view(-1, 8, 128).transpose(0, 1).unsqueeze(0)
                v[:, :, :reader.sink_len] = 100000
                builder.append((None, v, window.shape[1]))
            index = builder.finish()
            means = []
            for p, start, end in builder.spans:
                body = ids[0, start:end]
                text = tok.decode(body.tolist(), clean_up_tokenization_spaces=False)
                self.assertTrue(text and text.encode() in data[p.source_id][p.byte_start:p.byte_end])
                means.append(signature(body).mean(0))
            ref = torch.stack(means)
            lengths = torch.tensor([end - start for _, start, end in builder.spans])
            self.assertTrue(torch.equal(ref, builder.sums / lengths[:, None]))
            self.assertEqual(index.rows.shape, (len(pointers), 1024))

    def _check_joint_mcp(self, harness, atlas, directory, version, expected):
        from atlas.gated_reader import GatedLatentReader

        reader = self.reader
        self.gated.__class__ = GatedLatentReader
        reader.model.lm_head.return_value = torch.zeros(1, 151936)
        answer_id = reader.tokenizer("hello", add_special_tokens=False)["input_ids"][0]

        def decode(*args, trace, **kwargs):
            trace.update(stop_kind="stop_id", stop_id=reader.tokenizer.eos_token_id, decisions=2, decode_forwards=1)
            return [answer_id]

        reader._greedy_decode = decode
        with self.assertRaisesRegex(ValueError, "resident version"):
            harness.ask("Which?", version=None, rank_k=1)
        baseline = harness.ask("Which?", version=version)
        self.assertNotIn("pointers", baseline)
        ranked = harness.ask("Which?", version=version, rank_k=1)
        self.assertEqual(baseline["text"], ranked["text"])
        self.assertEqual(baseline["forward_passes"], ranked["forward_passes"])
        self.assertEqual(ranked["pointers"], harness.rank("Which?", version=version, k=1))
        log = Path(directory) / "joint.jsonl"
        server = harness.orient_server(atlas, directory, version=version, receipt_path=log,
                                       run_id="paired", rank_pointers=True)
        request = dict(jsonrpc="2.0", id=1, method="tools/call",
                       params=dict(name="atlas_orient", arguments=dict(query="Which?", k=1)))
        before = self.gated.trunk_forward.call_count
        with patch.object(atlas, "orient", side_effect=AssertionError("unexpected second search")):
            response = server.handle(request)["result"]
            self.assertEqual(self.gated.trunk_forward.call_count - before, 3)
            payload = response["structuredContent"]
            self.assertNotIn(version, json.dumps(response))
            self.assertEqual(payload["orientation_text"], baseline["text"])
            self.assertEqual([p["source_id"] for p in payload["pointers"]], [expected])
            self.assertEqual(payload["pointer_roles"], ["direct"])
            self.assertAlmostEqual(payload["pointer_scores"][0], ranked["pointer_scores"][0], places=5)
            self.assertFalse(payload["partial"])
            index = harness._worlds.head().payload.binding.value_index
            with patch.object(index, "rows", torch.zeros_like(index.rows)):
                empty = server.handle(request)["result"]["structuredContent"]
            self.assertEqual(empty["pointers"], [])
            self.assertTrue(empty["partial"])
        first, abstained = map(json.loads, log.read_text().splitlines())
        self.assertEqual(first["reader_invocations"], 1)
        self.assertEqual(first["raw_source_reads"], 0)
        self.assertIn(version + ":values", first["used_items"])
        self.assertEqual(first["memory_budget"]["indexed_spans"], len(index.pointers))
        self.assertFalse(abstained["native_memory_success"])

        log = Path(directory) / "lookup.jsonl"
        options = dict(version=version, receipt_path=log, run_id="lookup", max_new_tokens=0)
        with self.assertRaisesRegex(ValueError, "rank_pointers"):
            harness.orient_server(atlas, directory, **options)
        server = harness.orient_server(atlas, directory, rank_pointers=True, **options)
        with patch.object(reader.model, "lm_head", side_effect=AssertionError("unexpected logits")), \
                patch.object(reader, "_greedy_decode", side_effect=AssertionError("unexpected decode")), \
                patch.object(atlas, "orient", side_effect=AssertionError("unexpected search")):
            direct = harness.lookup("Which?", version=version, k=1)
            self.assertEqual(direct["pointers"], ranked["pointers"])
            self.assertEqual(direct["pointer_scores"], ranked["pointer_scores"])
            before = self.gated.trunk_forward.call_count
            payload = server.handle(request)["result"]["structuredContent"]
            self.assertEqual(self.gated.trunk_forward.call_count - before, 3)
            self.assertEqual(payload["orientation_text"], "")
            self.assertFalse(payload["partial"])
            self.assertEqual([p["source_id"] for p in payload["pointers"]], [expected])
            self.assertAlmostEqual(payload["pointer_scores"][0], direct["pointer_scores"][0], places=5)
            with patch.object(index, "rows", torch.zeros_like(index.rows)):
                empty = server.handle(request)["result"]["structuredContent"]
            self.assertEqual(empty["pointers"], [])
            self.assertTrue(empty["partial"])
        first, abstained = map(json.loads, log.read_text().splitlines())
        self.assertEqual(first["actual_backend"], "native_resident_lookup")
        self.assertEqual(first["reader_invocations"], 1)
        self.assertEqual(first["raw_source_reads"], 0)
        self.assertTrue(first["native_memory_success"])
        self.assertFalse(abstained["native_memory_success"])
        budget = first["memory_budget"]
        self.assertEqual(budget["stop_reason"], "rank_only")
        self.assertEqual(budget["generated_tokens"], 0)
        self.assertEqual(budget["forward_passes"], 3)
        self.assertEqual(budget["memory_tokens"], ranked["memory_tokens"])

    def test_pointer_objective_matches_independent_softmax_gradients(self):
        from atlas.benchmarks.native_value_index import ValueIndex

        rng = torch.Generator().manual_seed(137)
        rows = torch.randn(2496, 1024, generator=rng)
        index = ValueIndex(tuple(range(len(rows))), rows)
        values = torch.randn(1, 8, 12, 128, generator=rng, requires_grad=True)
        cache = {35: (None, values)}
        targets = [11, 79, 123, 2290]
        objective = index.supervise(targets, temperature=0.08, weight=0.5)
        actual = objective(cache, 36, 12)
        # Independently compute a categorical loss for each required span.
        query = values[0, :, -2:].mean(1).flatten() - rows.mean(0)
        scores = torch.nn.functional.cosine_similarity(rows - rows.mean(0), query[None], dim=1)
        negatives = [i for i in range(len(rows)) if i not in targets]
        expected = torch.stack([-torch.log_softmax(scores[[i, *negatives]] / 0.08, dim=0)[0]
                                for i in targets]).mean() * 0.5
        torch.testing.assert_close(actual, expected)
        grad = torch.autograd.grad(actual, values)[0]
        torch.testing.assert_close(grad, torch.autograd.grad(expected, values)[0])
        self.assertFalse(grad[:, :, :-2].any())
        self.assertTrue(grad[:, :, -2:].any())
        for bad in ([], [-1], list(range(len(rows)))):
            with self.assertRaises(ValueError):
                index.supervise(bad, temperature=1., weight=1.)
        with self.assertRaisesRegex(RuntimeError, "detached"):
            objective({35: (None, values.detach())}, 36, 12)

    def test_pointer_objective_full_cutoff_detaches_unjudged_competition(self):
        from atlas.benchmarks.native_value_index import ValueIndex

        table = ValueIndex(tuple(range(7)), torch.zeros(7, 1024))
        # Seed 0 already paid. Required 1 and 2, judged negative 6. Spans
        # 3/4/5 are unjudged. With three slots only one may outrank span 2.
        scores = torch.tensor([.95, .8, .3, .7, .5, .1, -.2], requires_grad=True)
        def compute(limit):
            loss = table.supervise([2, 1], temperature=.2, weight=.5, negatives=[6], read_limit=limit)
            with patch.object(table, "_scores", side_effect=lambda *a, selection=None, **kw:
                              scores if selection is None else scores[selection]):
                return loss(None, 36, 2)

        base = compute(None)
        extra = compute((3, 0)) - base
        torch.testing.assert_close(extra, torch.tensor(.5))
        torch.testing.assert_close(torch.autograd.grad(extra, scores)[0],
                                   torch.tensor([0., 0., -2.5, 0., 0., 0., 0.]))
        torch.testing.assert_close(compute((3, None)) - base, torch.tensor(1.))
        for k in (4, 6, 16):
            torch.testing.assert_close(compute((k, 0)), base)
        for limit in ((1, None), (3, 1), (3, 6), (3, 9)):
            with self.assertRaisesRegex(ValueError, "read limit"):
                compute(limit)

    def test_pointer_objective_ordering_preserves_evidence_gradients(self):
        from atlas.benchmarks.native_value_index import ValueIndex

        rng = torch.Generator().manual_seed(821)
        index = ValueIndex(tuple(range(20)), torch.randn(20, 1024, generator=rng))
        values = torch.randn(1, 8, 2, 128, generator=rng, requires_grad=True)
        cache = {35: (None, values)}
        for negatives in (None, [0, 7]):
            def loss(preferred):
                return index.supervise([9, 2, 4], temperature=.2, weight=.5, negatives=negatives,
                                       preferred=preferred)(cache, 36, 2)

            base = loss(None)
            scores = index._scores(cache, 36, 2) / .2
            delta = scores[[2, 9]] - scores[4]
            for preferred, gaps in (([4], delta), ([9, 2], -delta)):
                actual = loss(preferred)
                expected = base + .5 * torch.log1p(gaps.exp()).mean()
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(torch.autograd.grad(actual, values)[0],
                                           torch.autograd.grad(expected, values, retain_graph=True)[0])
            for invalid in ([], [2, 4, 9], [7]):
                with self.assertRaisesRegex(ValueError, "preferred"):
                    loss(invalid)

    def test_pointer_fit_defers_both_checks_but_rejects_even_with_finite_cache(self):
        from atlas.benchmarks.native_value_index import ValueIndex

        reader = SimpleNamespace(device="cpu", n_layers=36)
        rows = torch.randn(4, 1024)
        loss = ValueIndex(tuple(range(4)), rows).supervise([0], temperature=.1, weight=1.)
        batch = native._PointerBatch([(torch.ones(1, 1, dtype=torch.long), None)], [loss])
        cache = {35: (None, torch.randn(1, 8, 3, 128, requires_grad=True))}
        hidden = torch.ones(1, 1, 4096)

        def record(**kw):
            if "inputs_embeds" in kw:
                received.append(kw["inputs_embeds"])
            return SimpleNamespace(last_hidden_state=hidden, past_key_values=cache)

        gated = SimpleNamespace(trunk_forward=record)
        for step, value in ((0, float("nan")), (1, float("inf"))):
            received = []
            with self.assertRaisesRegex(ValueError, "transition output"):
                native._case_loss(reader, gated, batch, 0, None,
                                  lambda h: h * value if len(received) == step else h)
            self.assertEqual(len(received), 2)
            self.assertTrue(torch.equal(received[step], torch.zeros_like(hidden)))
            self.assertTrue(torch.equal(received[1-step], hidden))
        received = []
        with patch.object(torch.Tensor, "item", side_effect=AssertionError("per-step sync")):
            actual = native._case_loss(reader, gated, batch, 0, None, lambda h: h)
        self.assertTrue(torch.equal(actual, loss(cache, 36, 3)))

    def test_pointer_pause_repeats_last_prompt_embedding_at_contiguous_positions(self):
        from atlas.benchmarks.native_value_index import ValueIndex

        recorded = []
        slots = object()
        def forward(**kwargs):
            recorded.append(kwargs)
            return SimpleNamespace(last_hidden_state=torch.full((1, 1, 4096), -7.),
                                   past_key_values={35: (None, torch.ones(1, 8, len(recorded) + 2, 128))})

        ids = torch.tensor([[11, 13, 17]])
        reader = SimpleNamespace(device="cpu", n_layers=36, model=Mock())
        embedding = reader.model.get_input_embeddings.return_value
        embedding.return_value = torch.ones(1, 1, 4096)
        gated = SimpleNamespace(trunk_forward=forward)
        table = ValueIndex(tuple(range(4)), torch.randn(4, 1024))
        table.readout(reader, gated, None, slots, ids, None, 1, pause=True)
        self.assertEqual(len(recorded), 3)
        self.assertEqual(embedding.call_args.args[0].tolist(), [[17]])
        for position, call in enumerate(recorded[1:], 3):
            self.assertIs(call["memory"], slots)
            self.assertIs(call["inputs_embeds"], embedding.return_value)
            self.assertEqual(call["position_ids"].tolist(), [[position]])
            self.assertEqual(call["cache_position"].tolist(), [position])
        with self.assertRaisesRegex(ValueError, "transition"):
            table.readout(reader, gated, None, slots, ids, object(), 1, pause=True)

    def test_feedback_step_rankings_expose_pooling_cancellation_without_new_forwards(self):
        from atlas.benchmarks.native_value_index import ValueIndex

        rows = torch.zeros(4, 1024)
        rows[0, 0], rows[1, 0], rows[2, 1], rows[3, 1] = 1, -1, 1, -1
        index = ValueIndex(tuple(range(4)), rows)
        values = torch.stack((rows[0], rows[1])).reshape(2, 8, 128).transpose(0, 1)[None]
        cache = {35: (None, values)}
        before = values.clone()
        reader = SimpleNamespace(n_layers=36)
        with patch.object(index, "_forward", return_value=(cache, 2)) as forward:
            normal = index.readout(reader, None, None, None, None, None, 1)
            diagnostic = index.readout(reader, None, None, None, None, None, 1, step_diagnostics=True)
            self.assertEqual(forward.call_count, 2)
        self.assertNotIn("feedback_step_rankings", normal)
        self.assertEqual(diagnostic["pointers"], normal["pointers"])
        self.assertEqual(diagnostic["pointer_scores"], normal["pointer_scores"])
        self.assertEqual(normal["pointers"], ())
        self.assertEqual(diagnostic["feedback_step_rankings"],
                         (dict(pointers=(0,), pointer_scores=(1.,)),
                          dict(pointers=(1,), pointer_scores=(1.,))))
        self.assertTrue(torch.equal(values, before))
        rng = torch.Generator().manual_seed(991)
        index = ValueIndex(tuple(range(300)), torch.randn(300, 1024, generator=rng))
        for dtype in (torch.float32, torch.bfloat16):
            values = torch.randn(1, 8, 5, 128, generator=rng).to(dtype)
            actual = index.score_steps({35: (None, values)}, 36, 5, 16)
            for i, step in enumerate((-2, -1)):
                query = values[0, :, step].float().flatten() - index.center
                scores = index.rows @ torch.nn.functional.normalize(query, dim=0)
                expected = index._rank_scores(scores, 16)
                self.assertEqual(actual[i][0], expected[0])
                torch.testing.assert_close(torch.tensor(actual[i][1]), torch.tensor(expected[1]),
                                           atol=1e-7, rtol=1e-5)

    def test_unjudged_spans_stay_in_index_but_out_of_negative_pool(self):
        from atlas.benchmarks.native_value_index import ValueIndex

        rng = torch.Generator().manual_seed(138)
        rows = torch.randn(2496, 1024, generator=rng)
        index = ValueIndex(tuple(range(len(rows))), rows)
        # Make the top result unjudged. It must remain visible to the harness.
        v = rows[42].reshape(1, 8, 1, 128).repeat(1, 1, 2, 1).requires_grad_()
        cache = {35: (None, v)}
        self.assertEqual(index.score(cache, 36, 2, 1)[0], (42,))
        self.assertNotIn("_positions", vars(index))
        objective = index.supervise([7, 99], negatives=[8, 20], temperature=.1, weight=1.)
        with patch.object(index, "_scores", wraps=index._scores) as scoring:
            actual = objective(cache, 36, 2)
            scoring.assert_called_once()
            self.assertEqual(scoring.call_args.kwargs["selection"].tolist(), [7, 99, 8, 20])
        captured = []
        replayed = objective(cache, 36, 2, _capture=lambda table, s: captured.append((table, s)))
        self.assertEqual(len(captured), 1)
        table, full = captured[0]
        self.assertIs(table, index)
        self.assertFalse(full.requires_grad)
        self.assertEqual(full.shape, (len(rows),))
        self.assertEqual(full.argmax().item(), 42)
        torch.testing.assert_close(actual, replayed)
        query = v[0].mean(1).flatten() - rows.mean(0)
        scores = torch.nn.functional.cosine_similarity(rows - rows.mean(0), query[None], dim=1)
        expected = torch.stack([-torch.log_softmax(scores[[i, 8, 20]] / .1, dim=0)[0]
                                for i in (7, 99)]).mean()
        torch.testing.assert_close(actual, expected)
        reference = torch.autograd.grad(expected, v)[0]
        for loss in (actual, replayed):
            torch.testing.assert_close(torch.autograd.grad(loss, v)[0], reference)
        for bad in ([], [7], [20, -1]):
            with self.assertRaises(ValueError):
                index.supervise([7, 99], negatives=bad, temperature=.1, weight=1.)

    def test_evidence_precedes_teacher_tokens_and_reaches_shared_writer(self):
        from atlas.benchmarks.native_value_index import ValueIndex
        from transformers.cache_utils import DynamicCache

        reader = self.reader
        reader.stop_ids = (151645,)
        embed = Mock(num_embeddings=151936, embedding_dim=4096,
                     weight=torch.empty(0, dtype=torch.bfloat16))
        embed.side_effect = lambda ids: ids.float()[:, :, None].expand(-1, -1, 4096)
        reader.model.get_input_embeddings.return_value = embed
        # Constant answer logits isolate the gradient from evidence alone.
        reader.model.lm_head.side_effect = lambda h: torch.zeros(1, h.shape[1], 151936)
        self.gated.prepare_memory.side_effect = lambda m: m.global_slots
        self.gated.training = reader.model.training = False
        transition = torch.linspace(-1., 1., 4096, requires_grad=True)
        seeds = torch.linspace(-1., 1., 32 * 4096).reshape(1, 32, 4096).bfloat16().requires_grad_()
        slots = seeds.detach()[:, :, :512].float().requires_grad_()

        def record(*, inputs_embeds, memory, past_key_values, **kwargs):
            cache = DynamicCache() if past_key_values is None else past_key_values
            h = inputs_embeds.float()
            if memory is not None:
                h = h + memory[:, :8].reshape(1, 1, 4096)
            v = h[:, :, :1024].reshape(1, -1, 8, 128).transpose(1, 2)
            cache.update(v, v, 0)  # DynamicCache reports the first layer length by default.
            cache.update(v, v, 35)
            return SimpleNamespace(past_key_values=cache, last_hidden_state=h)

        self.gated.trunk_forward.side_effect = record
        index = ValueIndex(tuple(range(20)), torch.randn(20, 1024, generator=torch.Generator().manual_seed(17)))
        query = torch.tensor([[12, 17, 42]])
        feedback = lambda h: h * transition
        evidence = index.supervise([3, 5], temperature=0.1, weight=1.)
        control = index.supervise([3, 5], temperature=0.1, weight=0.)
        recorded = []

        def checked(cache, layers, length):
            self.assertEqual(cache.get_seq_length(35), length)
            self.assertEqual(length, 64 + query.shape[1] + 2)
            recorded.append(index.score(cache, layers, length, 4))
            return evidence(cache, layers, length)

        targets = torch.tensor([[15, 18, 151645]])
        def score(y, objective, serial=False):
            return native.answer_loss(reader, self.gated, self.bank, slots, query, y, feedback,
                                      evidence=objective, serial=serial).loss

        expected = score(targets, checked)
        grads = torch.autograd.grad(expected, (slots, transition))
        self.assertTrue(all(g.abs().max() > 0 for g in grads))
        for y in (torch.tensor([[109, 20, 31, 151645]]), torch.tensor([[151645]])):
            other = score(y, checked, serial=True)
            torch.testing.assert_close(other, expected)
            self.assertEqual(recorded[-1], recorded[0])
            torch.testing.assert_close(torch.autograd.grad(other, (slots, transition)), grads)
        self.assertTrue(all(not g.any() for g in torch.autograd.grad(score(targets, control), (slots, transition))))
        batch = WorldBatch(self.bank, [(query, targets)], [checked])
        world_gradients(reader, self.gated, batch, seeds, lambda h: h[:, :, :512], feedback)
        torch.testing.assert_close(seeds.grad[:, :, :512], grads[0].bfloat16())
        torch.testing.assert_close(transition.grad, grads[1])

    def setUp(self):
        self.reader = object.__new__(NativeKvReader)
        self.reader.n_layers = 36
        self.reader.model = Mock()
        self.reader.model.config.max_position_embeddings = 8192
        self.reader.model.get_input_embeddings.return_value = SimpleNamespace(
            embedding_dim=4096, weight=torch.empty(0, dtype=torch.bfloat16))
        self.gated = Mock(base_model=self.reader.model, attachment_mode="additive", d_atlas=512)
        self.seeds = torch.ones(1, 32, 4096, dtype=torch.bfloat16, requires_grad=True)
        with torch.inference_mode():
            self.bank = (torch.zeros(36, 8, 64, 128, dtype=torch.bfloat16),
                         torch.ones(36, 8, 64, 128, dtype=torch.bfloat16), 64)

    def test_matched_fit_pairs_questions_and_checks_both_gradients_before_updates(self):
        from atlas.gated_reader import DonorCrossAttentionAdapter, ROLE_GLOBAL

        reader, gated = self.reader, self.gated
        reader.model.training = gated.training = False
        reader.model.parameters.return_value = ()
        gated.gates_all_zero.return_value = False
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(45)
            params = native.NativeWorldParameters(self.seeds, 512).eval()
            gated.adapters = DonorCrossAttentionAdapter(512, 4096, 32).eval()
        with torch.no_grad():
            gated.adapters.gate.fill_(.2)
        # Record steps without changing weights. Use actual production-width
        # trainables and both backward paths, without running a donor.
        factory = lambda tensors: Mock(param_groups=[{"params": list(tensors)}])
        fit = native.MatchedWorldFit(reader, gated, params, factory)
        self.assertIsNot(fit.control, params.transition)
        self.assertTrue(torch.equal(fit.control.weight, params.transition.weight))
        self.assertNotEqual(fit.control.weight.data_ptr(), params.transition.weight.data_ptr())
        pairs = [(torch.tensor([[i]]), torch.tensor([[i]])) for i in range(1, 4)]
        first = WorldBatch(self.bank, pairs[:2], (Mock(), Mock()))
        middle = WorldBatch(self.bank, [])
        last = WorldBatch(self.bank, pairs[2:], (Mock(),))
        reads, writes = [], []

        def write(r, g, bank, seeds, project, prior=None):
            writes.append(prior is None)
            return project(seeds) + (0 if prior is None else prior * .5)

        def answer(r, g, bank, slots, query, target, transition, *, evidence):
            reads.append((query.item(), evidence, transition))
            x = torch.ones(1, 4096)
            if slots is not None:
                x = x + g.adapters._bridged(slots, ROLE_GLOBAL).mean(1) * g.adapters.gate.repeat_interleave(128)
            return SimpleNamespace(loss=(transition(x) + target).square().mean())

        def run():
            with patch.object(native, "write_world", write), patch.object(native, "answer_loss", answer):
                return fit.step(first, revision=[middle, last], max_grad_norm=.5)

        all_params = [*params.parameters(), *gated.adapters.parameters(), *fit.control.parameters()]
        hook = fit.control.bias.register_hook(lambda grad: grad * float("nan"))
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            run()
        hook.remove()
        self.assertTrue(all(t.grad is None for t in all_params))
        fit.control_optimizer.step.assert_not_called()
        fit.joint_optimizer.step.assert_not_called()
        reads.clear()
        writes.clear()
        report = run()
        self.assertEqual(report["questions"], 3)
        self.assertEqual(report["writes"], 3)
        self.assertEqual(writes, [True, False, False])
        self.assertEqual(report["control_losses"], (6.5, 16.))
        self.assertGreater(report["control_grad_norm"], .5)
        self.assertGreater(report["joint_grad_norm"], .5)
        self.assertEqual(reads, [(i, obj, transition) for transition in (fit.control, params.transition)
                                 for i, obj in enumerate(first.evidence + last.evidence, 1)])
        self.assertTrue(all(t.grad is None for t in all_params))
        fit.control_optimizer.step.assert_called_once()
        fit.joint_optimizer.step.assert_called_once()
        fit.control_optimizer.param_groups[0]["params"].append(params.seeds)
        with self.assertRaisesRegex(ValueError, "exactly one arm"):
            run()

    def test_prepare_unlabeled_intermediate_world(self):
        reader = self.reader
        reader.stop_ids = (0,)
        reader.sink_prefix = CHAT_SINK_PREFIX
        reader.device = "cpu"
        reader.tokenizer = Mock()
        prefix = torch.tensor([[1, 2, 3]])
        reader.strict_exact_prefix_ids = Mock(return_value=prefix)
        reader._prefill_cpu_ids = Mock(return_value=self.bank)
        for documents, eos in (([], 0), (["public document"], 99)):
            with self.assertRaises(ValueError):
                native.prepare_world_batch(reader, documents, [], eos_id=eos, max_total_tokens=100)
        reader._prefill_cpu_ids.assert_not_called()
        batch = native.prepare_world_batch(reader, ["public document"], [], eos_id=0, max_total_tokens=100)
        self.assertIs(batch.bank, self.bank)
        self.assertEqual(batch.cases, [])
        reader.strict_exact_prefix_ids.assert_called_once_with(["public document"], max_total_tokens=100)
        reader._prefill_cpu_ids.assert_called_once_with(prefix)
        reader.tokenizer.assert_not_called()

    @patch.object(native, "generate_from_bank")
    def test_three_controls_hold_prefix_and_suffix_fixed(self, generate):
        self.gated.training = self.reader.model.training = False
        matched = torch.ones(1, 32, 512)
        swapped = -matched
        transition = lambda x: x
        prompts = {"a": "What changed?", "b": "Which evidence conflicts?"}
        self.gated.prepare_memory.side_effect = [object(), object()]
        generate.return_value = {"text": "answer", "stop_reason": "stop_id"}

        def run(other, **controls):
            return native.generate_memory_controls(
                self.reader, self.gated, self.bank, prompts, version="current",
                matched=matched, swapped=other, transition=transition, max_new_tokens=48, **controls)

        with self.assertRaisesRegex(ValueError, "comparable"):
            run(swapped[:, :-1])
        with self.assertRaisesRegex(ValueError, "include_pause"):
            run(swapped, include_pause=1)
        generate.assert_not_called()
        rows = run(swapped)
        self.assertFalse(rows["identical_slots"])
        first, second = self.gated.prepare_memory.call_args_list
        self.assertIs(first.args[0].global_slots, matched)
        self.assertIs(second.args[0].global_slots, swapped)
        self.assertEqual(generate.call_count, 6)
        memories = [call.kwargs["memory"] for call in generate.call_args_list]
        self.assertIsNone(memories[0])
        self.assertEqual(len(set(memories)), 3)
        self.assertEqual(memories[:3], memories[3:])
        for i, call in enumerate(generate.call_args_list):
            self.assertIs(call.args[1], self.bank)
            self.assertEqual(call.args[2], list(prompts.values())[i // 3])
            self.assertEqual(call.kwargs, dict(gated=self.gated, memory=memories[i],
                                              transition=transition, latent_steps=2, max_new_tokens=48))
        for arm in ("off", "matched", "swapped"):
            self.assertEqual([r["case"] for r in rows[arm]], list(prompts))
        self.gated.prepare_memory.side_effect = [object(), object()]
        self.assertTrue(run(matched.clone())["identical_slots"])
        generate.reset_mock()
        with self.assertRaisesRegex(ValueError, "both reset and stale"):
            run(swapped, reset=matched)
        generate.assert_not_called()
        snapshots = [object() for _ in range(4)]
        self.gated.prepare_memory.side_effect = snapshots
        rows = run(swapped, reset=matched.clone(), stale=matched * 2)
        self.assertTrue(rows["identical_reset"])
        self.assertFalse(rows["identical_stale"])
        for i, arm in enumerate(("off", "matched", "swapped", "reset", "stale")):
            self.assertEqual([r["case"] for r in rows[arm]], list(prompts))
            for call in generate.call_args_list[i::5]:
                self.assertIs(call.args[1], self.bank)
                self.assertIs(call.kwargs["memory"], None if not i else snapshots[i - 1])

    @patch.object(native, "generate_from_bank")
    def test_pointer_controls_reuse_one_index_including_off(self, generate):
        self.gated.training = self.reader.model.training = False
        matched = torch.ones(1, 32, 512)
        foreign = -matched
        index = Mock()
        readout = (index, 16)
        self.gated.prepare_memory.side_effect = [object(), object()]
        generate.return_value = dict(text="answer", pointers=(), pointer_scores=())
        kwargs = dict(version="current", matched=matched, swapped=foreign,
                      transition=lambda x: x, max_new_tokens=48)
        args = (self.reader, self.gated, self.bank, {"a": "Which?", "b": "Where?"})
        for bad in ((index, 0), (index, True), (object(), 16)):
            with self.assertRaisesRegex(ValueError, "value index"):
                native.generate_memory_controls(*args, **kwargs, value_readout=bad)
        self.gated.prepare_memory.assert_not_called()
        generate.assert_not_called()
        rows = native.generate_memory_controls(*args, **kwargs, value_readout=readout)
        self.assertEqual(generate.call_count, 6)
        for i, call in enumerate(generate.call_args_list):
            self.assertIs(call.args[1], self.bank)
            self.assertIs(call.kwargs["_value_readout"], readout)
            self.assertEqual(call.kwargs["latent_steps"], 2)
            self.assertEqual(call.kwargs["memory"] is None, i % 3 == 0)
        self.assertEqual(self.gated.prepare_memory.call_count, 2)
        for arm in ("off", "matched", "swapped"):
            self.assertEqual([row["pointers"] for row in rows[arm]], [(), ()])

    def test_initial_and_revision_use_separate_forks(self):
        def record(**kw):
            cache = kw["past_key_values"]
            self.assertEqual(cache.get_seq_length(), 64)
            self.assertTrue(torch.equal(kw["cache_position"], torch.arange(64, 96)))
            self.assertTrue(torch.equal(kw["position_ids"], kw["cache_position"][None]))
            self.assertIs(kw["inputs_embeds"], self.seeds)
            self.assertNotIn("input_ids", kw)
            extension = torch.zeros(1, 8, 32, 128, dtype=torch.bfloat16)
            for layer in range(self.reader.n_layers):
                cache.update(extension, extension, layer)
            return SimpleNamespace(past_key_values=cache, last_hidden_state=kw["inputs_embeds"])

        self.gated.trunk_forward.side_effect = record
        args = (self.reader, self.gated, self.bank, self.seeds, lambda x: x[..., :512].float())
        initial = write_world(*args)
        proposal = write_world(*args, prior=initial, stored_dtype=torch.bfloat16)
        a, b = self.gated.trunk_forward.call_args_list
        self.assertIsNone(a.kwargs["memory"])
        self.assertIs(b.kwargs["memory"].global_slots, initial)
        self.assertIsNot(a.kwargs["past_key_values"], b.kwargs["past_key_values"])
        self.assertEqual(proposal.shape, (1, 32, 512))
        self.assertEqual(proposal.dtype, torch.bfloat16)
        proposal.sum().backward()
        self.assertTrue(torch.all(self.seeds.grad[..., :512] == 1))

    def test_refuse_invalid_prefix_or_slot_count_before_forward(self):
        for bank, prior in ((None, None), ((*self.bank[:2], 63), None),
                            (self.bank, torch.zeros(1, 31, 512))):
            with self.assertRaises(ValueError):
                write_world(self.reader, self.gated, bank, self.seeds, None, prior=prior)
        self.gated.trunk_forward.assert_not_called()


class GroupedGradientTests(unittest.TestCase):
    def test_reader_only_controls_match_world_weighting(self):
        cases = [(torch.tensor([[i]]), torch.tensor([[1]])) for i in (2, 4, 7)]
        raw = WorldBatch(None, cases)
        cached = WorldBatch(object(), cases)
        with patch.object(native, "answer_loss") as score:
            with self.assertRaisesRegex(ValueError, "mix"):
                native.reader_gradients(None, None, [raw, cached], None)
            with self.assertRaisesRegex(ValueError, "exact corpus"):
                world_gradients(None, None, raw, None, None, None, reference_bank=object())
            score.assert_not_called()

        for bank in (None, cached.bank):
            scale = torch.tensor(2., requires_grad=True)
            def answer(reader, gated, prefix, slots, query, targets, transition):
                self.assertIs(prefix, bank)
                self.assertIsNone(slots)
                return SimpleNamespace(loss=(transition(query) - targets).square().mean())

            worlds = [WorldBatch(bank, cases[:2]), WorldBatch(bank, cases[2:])]
            with patch.object(native, "answer_loss", answer):
                losses = native.reader_gradients(None, None, worlds, lambda x: x * scale)
            self.assertEqual(losses, (29., 169.))
            self.assertEqual(scale.grad.item(), 108.)

    def test_delayed_supervision_and_fixed_reference_use_distinct_writer_inputs(self):
        # The first three states have no questions. Only the final answer can
        # supply gradient to the initial write through both intervening edits.
        states = [WorldBatch(i, ()) for i in range(1, 4)] + [WorldBatch(4, [(2., 3.)])]
        for reference in (None, 9):
            seed = torch.tensor(0.5, requires_grad=True)
            writes, reads = [], []

            def write(reader, gated, bank, seeds, project, prior=None):
                writes.append(bank)
                return seeds * bank if prior is None else prior * bank + 1

            def answer(reader, gated, bank, slots, query, target, transition):
                reads.append(bank)
                return SimpleNamespace(loss=(slots + bank * query - target).square())

            with patch.object(native, "write_world", write), patch.object(native, "answer_loss", answer):
                losses = world_gradients(None, None, states[0], seed, None, None,
                                         revision=states[1:], reference_bank=reference)
            self.assertEqual(writes, [1, 2, 3, 4] if reference is None else [9])
            self.assertEqual(reads, [4])
            # G4 = ((2s+1)*3+1)*4+1 = 24s+17. Gref = 9s.
            scale, offset = (24, 17) if reference is None else (9, 0)
            residual = scale * 0.5 + offset + 5
            self.assertEqual(losses, (residual ** 2,))
            self.assertEqual(seed.grad.item(), 2 * scale * residual)

    def test_reference_reuses_one_graph_and_accumulates_all_labeled_gradients(self):
        seed = torch.tensor(2., requires_grad=True)
        first, last = WorldBatch(1, [(1, 1)]), WorldBatch(3, [(1, 1), (1, 1)])

        def answer(reader, gated, bank, slots, query, target, transition):
            return SimpleNamespace(loss=bank * slots)

        with patch.object(native, "write_world", return_value=seed * 5) as write, \
                patch.object(native, "answer_loss", answer):
            with self.assertRaisesRegex(ValueError, "final world"):
                world_gradients(None, None, first, seed, None, None, revision=WorldBatch(2, ()))
            write.assert_not_called()
            losses = world_gradients(None, None, first, seed, None, None, revision=last, reference_bank=5)
        write.assert_called_once_with(None, None, 5, seed, None)
        self.assertEqual(losses, (10., 30.))
        self.assertEqual(seed.grad.item(), 10.)

    def test_revised_and_direct_gradients_match_full_graph(self):
        # Analytic tensor functions isolate gradient accounting from donor behavior.
        seed = torch.linspace(-1, 1, 32 * 512).reshape(1, 32, 512).requires_grad_()
        shared = torch.tensor(0.7, requires_grad=True)
        first = WorldBatch(torch.ones_like(seed), [(1., 2.), (3., 4.)])
        second = WorldBatch(-first.bank, [(5., 6.)])
        events = []

        def write(reader, gated, bank, seeds, project, prior=None):
            events.append("write")
            return seeds * shared + bank + (0 if prior is None else prior.square())

        def answer(reader, gated, bank, slots, query, target, transition):
            events.append("answer")
            value = (shared * slots + bank * query - target).square().mean()
            return SimpleNamespace(loss=value)

        a = write(None, None, first.bank, seed, None)
        b = write(None, None, second.bank, seed, None, prior=a)
        means = [torch.stack([answer(None, None, batch.bank, slots, q, y, None).loss
                              for q, y in batch.cases]).mean()
                 for batch, slots in ((first, a), (second, b))]
        reference = torch.autograd.grad(sum(means) / 2, (seed, shared))
        events.clear()
        with patch.object(native, "write_world", write), patch.object(native, "answer_loss", answer):
            losses = world_gradients(None, None, first, seed, None, None, revision=second)
        self.assertEqual(events, ["write", "write", "answer", "answer", "answer"])
        torch.testing.assert_close(torch.tensor(losses), torch.stack(means))
        torch.testing.assert_close(seed.grad, reference[0])
        torch.testing.assert_close(shared.grad, reference[1])

    def test_disconnected_question_cannot_borrow_previous_gradient(self):
        root = torch.ones(1, 32, 512, requires_grad=True)
        batch = WorldBatch(object(), [(1, 2), (3, 4)])

        def answer(reader, gated, bank, slots, query, target, transition):
            return SimpleNamespace(loss=(slots if query == 1 else root).sum())

        with patch.object(native, "write_world", return_value=root), patch.object(native, "answer_loss", answer):
            with self.assertRaisesRegex(RuntimeError, "disconnected"):
                world_gradients(None, None, batch, root, None, None)
