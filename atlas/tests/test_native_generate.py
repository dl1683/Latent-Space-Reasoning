"""CPU wiring checks; no pretrained weights or task-quality claims."""
import copy
import unittest
from types import MethodType, SimpleNamespace
from unittest import mock

import torch

from atlas.benchmarks.native_answer_loss import answer_loss
from atlas.gated_reader import GatedLatentReader, LatentMemoryInput
from atlas.kv_reader import NativeKvReader
from atlas.native_generate import generate_from_bank


class FakeReader:
    device = "cpu"

    def __init__(self):
        self.calls = []
        self.decoded = []
        self.head_calls = 0
        self.tokenizer = self.Tokenizer(self)
        self.model = SimpleNamespace(model=self.forward, lm_head=self.head,
                                     get_input_embeddings=lambda: lambda ids: ids.float().unsqueeze(-1))

    class Tokenizer:
        def __init__(self, reader):
            self.reader = reader

        def __call__(self, text, **kw):
            self.reader.prompt = (text, kw)
            return {"input_ids": torch.tensor([[1, 2]])}

        def decode(self, ids, **kw):
            self.reader.decoded.append(list(ids))
            return str(ids[0]) if ids else ""

    def _build_dynamic_cache(self, k, v):
        return (k, v)

    def forward(self, **kw):
        self.calls.append(kw)
        if "input_ids" in kw:
            cache = kw["past_key_values"]
            h = 1.0 if cache is None else float(cache[0])
        else:
            h = float(kw["inputs_embeds"].item()) + 1.0
        return SimpleNamespace(last_hidden_state=torch.tensor([[[h]]]), past_key_values=(h, 0))

    def head(self, h):
        self.head_calls += 1
        return torch.nn.functional.one_hot(h.long().flatten(), 16).float()

    def _greedy_decode(self, cache, first, base_len, max_new_tokens, decode_chunk, checkpoint_fn, label, trace=None):
        self.decode_args = (cache, base_len, max_new_tokens)
        if checkpoint_fn:
            checkpoint_fn(label)
        if trace is not None:  # token limit: every decision emitted, one forward per decision after the seed
            trace.update(stop_id=None, stop_kind=None, stop_pos=None, decisions=max_new_tokens,
                         decode_forwards=max_new_tokens - 1)
        return [int(first.item())] * max_new_tokens


class TestNativeGenerate(unittest.TestCase):
    def test_private_decisions_include_stop_once_and_omit_overrun(self):
        r = FakeReader()
        self.assertNotIn("decision_ids", generate_from_bank(r, None, "q"))

        def ending(*args, trace, **kwargs):
            trace.update(stop_kind="stop_id", stop_id=151645, decisions=3, stop_pos=2, decode_forwards=3)
            return [14881, 368]

        r._greedy_decode = ending
        out = generate_from_bank(r, None, "q", return_decision_ids=True)
        self.assertEqual(out["decision_ids"], (14881, 368, 151645))
        self.assertEqual(out["forward_passes"], 4)
        self.assertEqual(out["total_decisions_incl_eos"], 3)

        def newline(*args, trace, **kwargs):
            trace.update(stop_kind="stop_after", stop_id=198, decisions=2, stop_pos=1, decode_forwards=1)
            return [14881, 198]

        r._greedy_decode = newline
        self.assertEqual(generate_from_bank(r, None, "q", return_decision_ids=True)["decision_ids"],
                         (14881, 198))

    def test_feedback_updates_without_decoding(self):
        r = FakeReader()
        checks = []
        result = generate_from_bank(r, (3, 0, 8), "q", latent_steps=2, checkpoint_fn=checks.append)
        self.assertEqual(result["text"], "5")
        self.assertEqual(r.head_calls, 1)
        self.assertEqual(len(r.decoded), 1)
        self.assertEqual([x["position_ids"].tolist() for x in r.calls], [[[8, 9]], [[10]], [[11]]])
        self.assertEqual(r.calls[0]["attention_mask"].shape[-1], 10)
        self.assertIsNone(r.calls[1]["attention_mask"])
        self.assertIsNone(r.calls[2]["attention_mask"])
        self.assertNotIn("input_ids", r.calls[1])
        self.assertNotIn("input_ids", r.calls[2])
        self.assertEqual(r.decode_args[1], 12)
        self.assertEqual(checks, ["native_query_prefill", "native_latent_step", "native_latent_step", "native_free_decode"])

    def test_pointer_readout_before_decode_with_slots_off(self):
        # Recording doubles only; no donor model is instantiated.
        r = FakeReader()
        r.n_layers = 36
        gated = mock.Mock(spec=GatedLatentReader)
        gated.base_model = r.model
        gated.trunk_forward.side_effect = lambda memory, **kw: r.forward(**kw)
        decode = r._greedy_decode
        r._greedy_decode = lambda *a, forward=None, **kw: decode(*a, **kw)
        index = mock.Mock()
        index.pointers = ("a", "b")

        def score(cache, layers, length, k):
            self.assertEqual((layers, length, k), (36, 12, 2))
            self.assertEqual(len(r.calls), 3)
            self.assertEqual(r.head_calls, 0)
            self.assertEqual(r.decoded, [])
            return (), ()

        index.score.side_effect = score
        result = generate_from_bank(r, (3, 0, 8), "q", gated=gated,
                                    memory=None, transition=lambda h: h, latent_steps=2,
                                    max_new_tokens=1, _value_readout=(index, 2))
        self.assertEqual(result["pointers"], ())
        self.assertEqual(result["indexed_spans"], 2)
        self.assertEqual(result["forward_passes"], 3)
        self.assertEqual(r.head_calls, 1)
        self.assertEqual([c.kwargs["memory"] for c in gated.trunk_forward.call_args_list],
                         [None, None, None])
        index.score.assert_called_once()
        gated.prepare_memory.assert_not_called()

    def test_pause_has_same_forward_count_and_positions(self):
        a, b = FakeReader(), FakeReader()
        x = generate_from_bank(a, (3, 0, 8), "q", latent_steps=2)
        y = generate_from_bank(b, (3, 0, 8), "q", latent_steps=2, update="pause")
        self.assertEqual(y["text"], "3")
        self.assertNotEqual(x["text"], y["text"])
        self.assertEqual([c["position_ids"].tolist() for c in a.calls], [c["position_ids"].tolist() for c in b.calls])
        self.assertEqual(a.head_calls, b.head_calls)

    def test_bank_intervention_and_memory_off(self):
        a, b, c = FakeReader(), FakeReader(), FakeReader()
        x = generate_from_bank(a, (3, 0, 8), "q")
        y = generate_from_bank(b, (4, 0, 8), "q")
        z = generate_from_bank(c, None, "q")
        self.assertEqual((x["text"], y["text"], z["text"]), ("3", "4", "1"))
        self.assertEqual(z["memory_tokens"], 0)
        self.assertFalse(a.prompt[1]["add_special_tokens"])
        self.assertTrue(c.prompt[1]["add_special_tokens"])
        self.assertEqual(x["stop_reason"], "token_limit")
        self.assertEqual(len(a.calls), 1)

    def test_early_stop_and_invalid_arguments(self):
        r = FakeReader()
        r._greedy_decode = lambda *a, **k: []
        self.assertEqual(generate_from_bank(r, None, "q")["stop_reason"], "stop_id")
        for args in ({"latent_steps": -1}, {"update": "bad"}, {"max_new_tokens": 0}, {"decode_chunk": 0}):
            with self.assertRaises(ValueError):
                generate_from_bank(r, None, "q", **args)
        with self.assertRaises(ValueError):
            generate_from_bank(r, None, " ")

    def test_learned_transition_feedback_and_fail_closed(self):
        """#1067: T runs once per feedback latent step and is validated fail closed; None stays the identity feedback
        with no added finiteness sync."""
        seen, r = [], FakeReader()
        out = generate_from_bank(r, (3, 0, 8), "q", latent_steps=2, transition=lambda h: seen.append(h) or h * 2.0)
        self.assertEqual(len(seen), 2)
        self.assertEqual([float(c["inputs_embeds"]) for c in r.calls[1:]], [6.0, 14.0])  # T(3), T(7)
        self.assertEqual((out["text"], out["transition_mode"]), ("15", "learned"))
        with mock.patch.object(torch, "isfinite", wraps=torch.isfinite) as fin:
            base = generate_from_bank(FakeReader(), (3, 0, 8), "q", latent_steps=2)
        self.assertEqual(fin.call_count, 0)
        self.assertEqual((base["text"], base["transition_mode"]), ("5", "identity"))
        self.assertEqual(generate_from_bank(FakeReader(), (3, 0, 8), "q", latent_steps=2, transition=None), base)
        modes = [generate_from_bank(FakeReader(), (3, 0, 8), "q", **kw)["transition_mode"]
                 for kw in ({"transition": lambda h: 1 / 0}, {"latent_steps": 1, "update": "pause"})]
        self.assertEqual(modes, ["none", "pause"])  # latent_steps=0 never calls T
        bad = {TypeError: ("not callable", lambda h: 1.0),
               ValueError: (lambda h: h.expand(1, 1, 2), lambda h: h.double(), lambda h: h * float("nan"),
                            lambda h: h.to("meta"), lambda h: h.squeeze_(0))}  # device; in-place reshape of h
        for exc, transitions in bad.items():
            for T in transitions:
                with self.subTest(exc=exc.__name__), self.assertRaises(exc):
                    generate_from_bank(FakeReader(), (3, 0, 8), "q", latent_steps=2, transition=T)
        with self.assertRaisesRegex(ValueError, "feedback"):
            generate_from_bank(FakeReader(), (3, 0, 8), "q", latent_steps=2, update="pause", transition=lambda h: h)
        r, lens = FakeReader(), []  # explicit position_offset: T steps advance positions, cache slots stay compact
        real = r._greedy_decode
        r._greedy_decode = lambda *a, cache_len=None, **kw: lens.append(cache_len) or real(*a, **kw)
        generate_from_bank(r, (3, 0, 8), "q", latent_steps=2, position_offset=20, transition=lambda h: h + 0.0)
        self.assertEqual([c["position_ids"].tolist() for c in r.calls], [[[20, 21]], [[22]], [[23]]])
        self.assertEqual([c["cache_position"].tolist() for c in r.calls], [[8, 9], [10], [11]])
        self.assertEqual((r.decode_args[1], lens), (24, [12]))

    def test_stats_newline_default_and_memory_guard(self):
        r = FakeReader()  # no newline_token_ids attribute: newline mode would raise AttributeError
        out = generate_from_bank(r, (3, 0, 8), "q", max_new_tokens=5, latent_steps=2, stop_at_newline=False)
        self.assertEqual(out, generate_from_bank(FakeReader(), (3, 0, 8), "q", max_new_tokens=5, latent_steps=2))
        self.assertEqual({k: out[k] for k in ("stop_id", "stop_pos", "visible_tokens", "total_decisions_incl_eos",
                                              "forward_passes")},
                         {"stop_id": None, "stop_pos": None, "visible_tokens": 5, "total_decisions_incl_eos": 5,
                          "forward_passes": 1 + 2 + 4})
        with self.assertRaises(AttributeError):
            generate_from_bank(FakeReader(), None, "q", stop_at_newline=True)
        with self.assertRaisesRegex(ValueError, "memory requires gated"):
            generate_from_bank(FakeReader(), None, "q", memory=object())
        with self.assertRaises(TypeError):
            generate_from_bank(FakeReader(), None, "q", gated=object())


D_ATLAS, NEW = 32, 6


class _IdTokenizer:
    """Deterministic id tokenizer: one id per character, decode = space-joined ids."""

    def __call__(self, text, add_special_tokens=True, return_tensors="pt"):
        return {"input_ids": torch.tensor([[3 + ord(c) % 200 for c in text]])}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(i)) for i in ids)


class _TinyReader:
    """The real NativeKvReader decode loop over a tiny fp32 Qwen3ForCausalLM (no stop ids)."""

    device = "cpu"

    def __init__(self, model):
        self.model, self.tokenizer, self.stop_ids = model, _IdTokenizer(), ()
        self.n_layers = model.config.num_hidden_layers
        self._greedy_decode = MethodType(NativeKvReader._greedy_decode, self)
        self._build_dynamic_cache = MethodType(NativeKvReader._build_dynamic_cache, self)


class GatedGenerateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        torch.manual_seed(0)
        cfg = Qwen3Config(hidden_size=64, intermediate_size=128, num_hidden_layers=8, num_attention_heads=4,
                          num_key_value_heads=2, head_dim=16, vocab_size=256, max_position_embeddings=128,
                          pad_token_id=0, bos_token_id=1, eos_token_id=2, tie_word_embeddings=False)
        cls.ref = Qwen3ForCausalLM(cfg).eval()
        cls.ref.generation_config.eos_token_id = None
        g = torch.Generator().manual_seed(2)
        cls.mem = LatentMemoryInput(global_slots=torch.randn(4, D_ATLAS, generator=g),
                                    witness_slots=torch.randn(3, D_ATLAS, generator=g))

    def _pair(self, gate: float):
        torch.manual_seed(5)
        model = copy.deepcopy(self.ref)
        gated = GatedLatentReader(model, d_atlas=D_ATLAS).eval()
        with torch.no_grad():
            for a in gated.adapters.values():
                a.gate.fill_(gate)
        return _TinyReader(model), gated

    @staticmethod
    def _tokens(out):
        return [int(t) for t in out["text"].split()]

    def _hf(self, model_or_gated, prompt, **kw):
        ids = _IdTokenizer()(prompt)["input_ids"]
        out = model_or_gated.generate(ids, max_new_tokens=NEW, min_new_tokens=NEW, do_sample=False, pad_token_id=0,
                                      **kw)
        return out[0, ids.shape[1]:].tolist()

    def test_gated_generation_runs_every_step_through_the_gates(self):
        prompt = "latent atlas"
        r, gated = self._pair(gate=2.0)
        plain = generate_from_bank(r, None, prompt, max_new_tokens=NEW, decode_chunk=4)
        through = generate_from_bank(r, None, prompt, max_new_tokens=NEW, decode_chunk=4, gated=gated,
                                     memory=self.mem)
        # Reference: HF greedy generation through the same gated reader (gates applied at every step).
        self.assertEqual(self._tokens(through), self._hf(gated, prompt, memory=self.mem))
        self.assertEqual(self._tokens(plain), self._hf(r.model, prompt))
        self.assertNotEqual(self._tokens(through), self._tokens(plain))  # the gates really change the decode
        self.assertEqual((through["forward_passes"], through["total_decisions_incl_eos"], through["stop_id"]),
                         (1 + (NEW - 1), NEW, None))
        # Prepared memory, and memory=None through the reader, behave like the plain path's counterparts.
        prepared = gated.prepare_memory(self.mem)
        again = generate_from_bank(r, None, prompt, max_new_tokens=NEW, gated=gated, memory=prepared)
        self.assertEqual(self._tokens(again), self._tokens(through))
        self.assertEqual(generate_from_bank(r, None, prompt, max_new_tokens=NEW, gated=gated), plain)
        # Feedback latent steps also run under the gates (positions and pass count accounted).
        lat = generate_from_bank(r, None, prompt, max_new_tokens=NEW, latent_steps=2, gated=gated, memory=self.mem)
        self.assertEqual(lat["forward_passes"], 1 + 2 + (NEW - 1))

    @torch.no_grad()
    def test_gated_transition_matches_replayed_suffix_with_resident_prefix(self):
        """Compare serial feedback to recomputing the full private suffix on a fresh prefix."""
        r, gated = self._pair(gate=0.5)
        prefix = r.tokenizer("source")["input_ids"]
        cache = r.model.model(input_ids=prefix, use_cache=True).past_key_values
        k, v = NativeKvReader._stack_cache(r, cache)
        original = k.clone(), v.clone()
        bank = (k, v, prefix.shape[1])
        prompt = "query"
        embed = r.model.get_input_embeddings()
        suffix = embed(r.tokenizer(prompt)["input_ids"])
        transition = torch.nn.Linear(suffix.shape[-1], suffix.shape[-1]).eval()

        # No suffix cache is reused here. The second transition predicts answer token one.
        def last_row():
            return gated.trunk_forward(
                inputs_embeds=suffix, memory=self.mem, use_cache=True,
                past_key_values=r._build_dynamic_cache(*original),
            ).last_hidden_state[:, -1:]

        for _ in range(2):
            suffix = torch.cat((suffix, transition(last_row())), dim=1)
        expected = []
        for _ in range(3):
            logits = r.model.lm_head(last_row())[0, 0]
            expected.append(logits)
            suffix = torch.cat((suffix, embed(logits.argmax().view(1, 1))), dim=1)

        actual = []
        def record_logits(module, args, output):
            actual.append(output.reshape(-1, output.shape[-1])[-1].clone())

        handle = r.model.lm_head.register_forward_hook(record_logits)
        try:
            out = generate_from_bank(r, bank, prompt, gated=gated, memory=self.mem, latent_steps=2,
                                     transition=transition, max_new_tokens=3, decode_chunk=1)
        finally:
            handle.remove()
        self.assertEqual(out["transition_mode"], "learned")
        torch.testing.assert_close(torch.stack(actual), torch.stack(expected), atol=1e-5, rtol=1e-5)
        self.assertEqual(self._tokens(out), [int(x.argmax()) for x in expected])
        for stored, before in zip(bank[:2], original):
            self.assertTrue(torch.equal(stored, before))

    def test_answer_and_eos_gradients_match_serial_and_chunked_teacher_forcing(self):
        """An exact frozen prefix supports two private differentiable updates and a live G."""
        r, gated = self._pair(gate=0.5)
        with torch.no_grad():
            prefix = r.model.model(**r.tokenizer("source"), use_cache=True).past_key_values
            bank = (*NativeKvReader._stack_cache(r, prefix), prefix.get_seq_length())
        slots = self.mem.global_slots.clone().requires_grad_()
        embed = r.model.get_input_embeddings()
        transition = torch.nn.Linear(embed.embedding_dim, embed.embedding_dim)
        targets = torch.tensor([[17, 41, 23, r.model.config.eos_token_id]])
        r.stop_ids = (r.model.config.eos_token_id,)
        query = r.tokenizer("query")["input_ids"]

        def evaluate(serial):
            result = answer_loss(r, gated, bank, slots, query, targets, transition, serial=serial)
            grads = torch.autograd.grad(result.loss, (slots, transition.weight, *result.updates))
            return result.logits.detach(), grads

        serial, serial_grads = evaluate(True)
        chunked, chunked_grads = evaluate(False)
        torch.testing.assert_close(serial, chunked, atol=1e-5, rtol=1e-5)
        for name, a, b in zip(("G", "transition", "update 1", "update 2"), serial_grads, chunked_grads):
            with self.subTest(gradient=name):
                for grad in (a, b):
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertGreater(grad.norm().item(), 0)
                torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-4)

    def test_answer_loss_matches_generation_through_eos(self):
        r, gated = self._pair(gate=0.5)
        transition = torch.nn.Linear(64, 64).eval()
        with torch.no_grad():
            prefix = r.model.model(**r.tokenizer("source"), use_cache=True).past_key_values
            bank = (*NativeKvReader._stack_cache(r, prefix), prefix.get_seq_length())
        controls = {}
        for pause, use_g, use_bank in ((False, True, True), (True, True, True),
                                       (False, False, True), (False, False, False)):
            slots = self.mem.global_slots if use_g else None
            memory = LatentMemoryInput(global_slots=slots) if use_g else None
            t = None if pause else transition
            c = bank if use_bank else None
            prompt = "query" if use_bank else "sourcequery"
            query = r.tokenizer(prompt)["input_ids"]
            observed = []
            r.stop_ids = ()
            handle = r.model.lm_head.register_forward_hook(
                lambda module, args, out: observed.append(out.detach().reshape(-1, out.shape[-1])[-1]))
            try:
                result = generate_from_bank(r, c, prompt, gated=gated, memory=memory,
                                            latent_steps=2, update="pause" if pause else "feedback",
                                            transition=t, max_new_tokens=3, decode_chunk=1)
            finally:
                handle.remove()
            r.stop_ids = (r.model.config.eos_token_id,)
            targets = torch.tensor([self._tokens(result)[:2] + list(r.stop_ids)])
            train = answer_loss(r, gated, c, slots, query, targets, t, pause=pause)
            torch.testing.assert_close(train.logits[0], torch.stack(observed), atol=1e-5, rtol=1e-5)
            expected = torch.nn.functional.cross_entropy(torch.stack(observed), targets[0])
            torch.testing.assert_close(train.loss, expected)
            if not use_g:
                controls[use_bank] = train.logits.detach()
        torch.testing.assert_close(controls[True], controls[False], atol=1e-5, rtol=1e-5)
        for bad in ([[17]], [[2, 2]], [[2, 17]]):
            with self.assertRaisesRegex(ValueError, "stop ID"):
                answer_loss(r, gated, bank, None, query, torch.tensor(bad), transition)

    def test_generate_from_bank_prepares_memory_under_no_grad(self):
        """#1064: a raw LatentMemoryInput is prepared once, inside no_grad (an immutable, K/V-memoized snapshot)."""
        r, gated = self._pair(gate=2.0)
        real, seen = gated.prepare_memory, []

        def spy(memory, *a, **kw):
            seen.append(torch.is_grad_enabled())
            seen.append(real(memory, *a, **kw))
            return seen[-1]

        self.assertTrue(torch.is_grad_enabled())
        with mock.patch.object(gated, "prepare_memory", spy):
            generate_from_bank(r, None, "latent atlas", max_new_tokens=NEW, latent_steps=1, gated=gated, memory=self.mem)
        self.assertEqual(len(seen), 2)  # prepared exactly once for prefill, latent step and decode
        self.assertFalse(seen[0])
        self.assertFalse(seen[1]._prepared_under_grad)
        self.assertTrue(seen[1].kv)

    def test_zero_gates_match_plain_and_foreign_reader_is_rejected(self):
        r, gated = self._pair(gate=0.0)
        plain = generate_from_bank(r, None, "zero gate", max_new_tokens=NEW)
        self.assertEqual(generate_from_bank(r, None, "zero gate", max_new_tokens=NEW, gated=gated, memory=self.mem),
                         plain)
        other, _ = self._pair(gate=0.0)
        with self.assertRaisesRegex(ValueError, "must wrap reader.model"):
            generate_from_bank(other, None, "zero gate", gated=gated, memory=self.mem)


if __name__ == "__main__":
    unittest.main()
