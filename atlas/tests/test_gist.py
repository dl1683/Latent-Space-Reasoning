"""CPU tests for fractal nested-slot gist memory (`atlas.gist`) and its Sprint G trainer.

Hermetic: a seeded in-memory 4-layer Qwen3 (real transformers modules, no downloads) + a
byte-level stub tokenizer; CUDA is hidden. Covers the LoRA-OFF bit-identity / memory_off
invariant, gradient flow (only LoRA/<MEM>/[UNIT_SEP]/low-rank projector move; checkpointing
replays LoRA state), same-bank paired-unknown loss + fractal recon schedule, nested prefix +
random-slot selection (slice before dequantize, [UNIT_SEP] layout), INT8 parity and byte
accounting, recursive rollups (gradient flow, deterministic keys, bounded-length and batched
bit-exact gist trees), fail-closed adapter / bank persistence, single-file atomic checkpoints
(config / malformed-key mismatch fails closed without mutation), the 70% duty rest on every burst, the
opt-in frontier pointer head (single trunk forward, zero lm_head calls, end-to-end gradients, per-fact-group
coverage loss), the long-unit episode generator (constant-length
withdrawal), negation/contradiction-safe grading, episode-clustered paired stats, the GPU lock,
the SDPA probe CPU path, and the CLI (--smoke / --probe-only).
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import random
import re
import tempfile
import unittest
from unittest import mock

import torch

from atlas import gist as G
from atlas.benchmarks import train_gist_memory as T
from atlas.kv_reader import BankIntegrityError, ModelFingerprintMismatch

N_LAYERS, N_KV, N_Q, HEAD_DIM, HIDDEN, VOCAB = 4, 2, 4, 8, 32, 258
FP = "synthetic-qwen3-gist-tests"
SUFFIX = "\nQuestion: who maintains the ledger?<|im_end|>\n<|im_start|>assistant\n"
UNIT = "Oren Vask maintains the Halvard ledger and lives in Lisbon with 37 cats."


class _ByteTokenizer:
    def __call__(self, text, *, add_special_tokens=True, **_kw):
        return {"input_ids": list(text.encode("utf-8"))}

    def decode(self, ids, skip_special_tokens=True):
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="ignore")


class _ProxyTokenizer(_ByteTokenizer):
    """Emits exactly `approx_token_count` ids per text so generated units hit the 220-256 window."""

    def __call__(self, text, *, add_special_tokens=True, **_kw):
        ids = []
        for piece in T._PIECE_RE.findall(text):
            n = T.approx_token_count(piece)
            ids += [ord(c) % 256 for c in (piece * n)[:n]]
        return {"input_ids": ids}


def _tiny_model(seed: int = 0, max_positions: int = 1024):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=64, num_hidden_layers=N_LAYERS,
        num_attention_heads=N_Q, num_key_value_heads=N_KV, head_dim=HEAD_DIM, max_position_embeddings=max_positions,
        use_sliding_window=False, tie_word_embeddings=False,
    )
    cfg._attn_implementation = "sdpa"
    return Qwen3ForCausalLM(cfg).eval()


def _gm(seed: int = 0, *, fingerprint: str = FP, n_slots: int = 64, randomize_b: bool = False):
    gm = G.GistMemory(_tiny_model(seed), _ByteTokenizer(), fingerprint=fingerprint, n_slots=n_slots, seed=seed)
    if randomize_b:
        g = torch.Generator().manual_seed(99)
        with torch.no_grad():
            for m in gm.lora.values():
                m.lora_B.copy_(torch.randn(m.lora_B.shape, generator=g) * 0.2)
    return gm


def _ids(gm, text):
    return torch.tensor([gm.sink_ids + gm.token_ids(text)])


class LoRAToggleTests(unittest.TestCase):
    def test_lora_off_and_memory_off_are_bit_identical_to_base(self) -> None:
        model = _tiny_model(0)
        ids = torch.tensor([list(G.CHAT_SINK_PREFIX.encode()) + list(SUFFIX.encode())])
        with torch.no_grad():
            ref = model(input_ids=ids).logits
        gm = G.GistMemory(model, _ByteTokenizer(), fingerprint=FP)
        self.assertEqual(len(gm.lora), N_LAYERS * len(G.TARGET_MODULES))
        g = torch.Generator().manual_seed(7)
        with torch.no_grad():
            for m in gm.lora.values():
                m.lora_B.copy_(torch.randn(m.lora_B.shape, generator=g))
            off = model(input_ids=ids).logits
            with gm.lora_enabled(True):
                on = model(input_ids=ids).logits
            after = model(input_ids=ids).logits
            mem_off = gm.reader_forward(gm.compose_inputs([], SUFFIX), logits_to_keep=0)
        self.assertTrue(torch.equal(off, ref))
        self.assertTrue(torch.equal(after, ref))  # context restores OFF
        self.assertFalse(torch.allclose(on, ref))
        self.assertTrue(torch.equal(mem_off, ref))
        with torch.no_grad():  # same logits_to_keep on both sides (lm_head GEMM shape differs otherwise)
            ref_last = model(input_ids=ids, logits_to_keep=1).logits
            self.assertTrue(torch.equal(gm.read([], SUFFIX), ref_last))
        self.assertTrue(all(not p.requires_grad for _n, p in gm.base_named_parameters()))

    def test_rejects_double_injection_and_missing_fingerprint(self) -> None:
        gm = _gm()
        with self.assertRaises(ValueError):
            G.GistMemory(gm.model, _ByteTokenizer(), fingerprint=FP)
        with self.assertRaises(ValueError):
            G.GistMemory(_tiny_model(), _ByteTokenizer(), fingerprint="")


class GradientFlowTests(unittest.TestCase):
    def test_one_step_moves_only_trainables_and_loss_decreases(self) -> None:
        gm = _gm()
        gm.model.train()
        base = {n: p.detach().clone() for n, p in gm.base_named_parameters()}
        before = [p.detach().clone() for p in gm.trainable_parameters()]
        ep = T.make_episode("train", 0)
        opt = torch.optim.AdamW(gm.trainable_parameters(), lr=1e-2, weight_decay=0.0)
        losses = []
        for i in range(8):
            opt.zero_grad(set_to_none=True)
            loss, ans, rec = T.gist_step_loss(gm, ep, 16, 0)
            self.assertTrue(torch.isfinite(loss) and torch.isfinite(ans) and torch.isfinite(rec))
            loss.backward()
            if i == 0:
                for p in [*(m.lora_B for m in gm.lora.values()), *gm.memory_parameters()]:
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(float(gm.mem_queries.grad.abs().sum()), 0.0)  # reaches the encoder inputs
                self.assertGreater(sum(float(m.lora_B.grad.abs().sum()) for m in gm.lora.values()), 0.0)
                for _n, p in gm.base_named_parameters():
                    self.assertIsNone(p.grad)
            opt.step()
            losses.append(float(loss.detach()))
        for n, p in gm.base_named_parameters():
            self.assertTrue(torch.equal(p, base[n]), n)
        moved = [not torch.equal(a, b.detach()) for a, b in zip(before, gm.trainable_parameters())]
        self.assertTrue(any(moved))
        n_lora = len(gm.lora_parameters())
        self.assertFalse(torch.equal(before[n_lora], gm.mem_queries.detach()))  # mem_queries moved
        self.assertFalse(torch.equal(before[n_lora + 1], gm.unit_sep.detach()))  # [UNIT_SEP] moved
        self.assertFalse(torch.equal(before[n_lora + 3], gm.projector.up.detach()))  # low-rank up moved
        self.assertLess(losses[-1], losses[0])

    def test_paired_unknown_and_recon_schedule(self) -> None:
        self.assertEqual([T.recon_weight_for_m(m, 0.5) for m in T.M_CHOICES], [0.0, 0.05, 0.5, 0.5])
        gm = _gm()
        ep = T.make_episode("train", 0)
        wd = T.withdraw(ep)
        for e, m, want in ((ep, 8, 2), (wd, 8, 1), (ep, 16, 3), (wd, 32, 2)):
            calls: list[int] = []
            real = gm.target_loss
            with mock.patch.object(gm, "target_loss", side_effect=lambda x, t: calls.append(len(t)) or real(x, t)):
                loss, ans, rec = T.gist_step_loss(gm, e, m, 0)
            self.assertEqual(len(calls), want, (e.variant, m))  # m=8 skips the recon reader forward
            if m == 8:
                self.assertTrue(torch.equal(loss, ans))
                self.assertEqual(float(rec), 0.0)
        # factual: the same-bank dead-end CE is averaged in on the EXACT same slots (one encoder pass)
        enc_calls: list[int] = []
        real_enc = gm.encode_slots
        with torch.no_grad(), mock.patch.object(gm, "encode_slots",
                                                side_effect=lambda u: enc_calls.append(len(u)) or real_enc(u)):
            _l, ans, _r = T.gist_step_loss(gm, ep, 8, 0)
            slots = real_enc([gm.token_ids(u, max_length=256) for u in ep.units])
            stop = list(gm.stop_ids[:1])
            mem = [slots[i] for i in range(T.N_UNITS)]
            dep = T.dead_end_query_episode(ep)
            want = 0.5 * (gm.target_loss(gm.compose_inputs(mem, T.query_suffix(ep), prefix_k=8),
                                         gm.token_ids(ep.answer) + stop)
                          + gm.target_loss(gm.compose_inputs(mem, T.query_suffix(dep), prefix_k=8),
                                           gm.token_ids(T.UNKNOWN) + stop))
        self.assertEqual(enc_calls, [T.N_UNITS])
        torch.testing.assert_close(ans, want)
        ids = [gm.token_ids(u, max_length=256) for u in ep.units]
        with torch.no_grad():
            torch.testing.assert_close(T.gist_step_loss(gm, ep, 16, 1, unit_ids=ids)[0],
                                       T.gist_step_loss(gm, ep, 16, 1)[0])  # pre-tokenized == inline

    def test_gradient_checkpointing_replays_lora_state(self) -> None:
        ep = T.make_episode("train", 1)
        grads = []
        fwd_hits = bwd_hits = 0
        for mode in ("off", "ckpt", "paced"):
            gm = _gm(3, randomize_b=True)
            gm.model.train()
            hits: list[int] = []
            if mode == "ckpt":
                gm.gradient_checkpointing_enable()
            elif mode == "paced":
                gm.gradient_checkpointing_enable(
                    layer_pace_every=2, layer_pace_s=0.0,
                    pace_fn=lambda h=hits: h.append(1),
                )
            loss = T.gist_step_loss(gm, ep, 8, 2)[0]
            if mode == "paced":
                fwd_hits = len(hits)
            loss.backward()
            if mode == "paced":
                bwd_hits = len(hits) - fwd_hits
            grads.append([p.grad.detach().clone() for p in gm.trainable_parameters()])
        for a, b in zip(grads[0], grads[1]):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)
        for a, b in zip(grads[1], grads[2]):
            self.assertTrue(torch.equal(a, b))
        self.assertGreater(fwd_hits, 0)
        self.assertGreater(bwd_hits, 0)  # pacing MUST fire in backward recomputation too
        for kw in ({"layer_pace_every": -1}, {"layer_pace_s": -0.1}, {"layer_pace_s": 2.5},
                   {"layer_pace_s": float("nan")}, {"layer_pace_s": float("inf")}):
            with self.assertRaises(ValueError):
                _gm(3).gradient_checkpointing_enable(**kw)

    def test_soft_prompt_loss_trains_only_the_prompt(self) -> None:
        gm = _gm()
        soft = torch.nn.Parameter(torch.randn(T.SOFT_TOKENS, HIDDEN) * gm.embed_rms)
        loss = T.soft_prompt_loss(gm, soft, T.withdraw(T.make_episode("train", 2)), max_length=64)
        loss.backward()
        self.assertTrue(torch.isfinite(soft.grad).all())
        self.assertTrue(all(p.grad is None for p in gm.trainable_parameters()))


class FractalSlotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gm = _gm(1, randomize_b=True)
        cls.unit = cls.gm.encode_unit(UNIT)

    def test_nested_prefix_and_random_slot_selection(self) -> None:
        gm, u = self.gm, self.unit
        self.assertEqual((u.n_slots, u.hidden_size, u.n_raw_tokens), (64, HIDDEN, len(UNIT.encode())))
        self.assertEqual(u.unit_key, G.unit_key_for(UNIT))
        fixed = len(gm.sink_ids) + len(gm.token_ids(SUFFIX))
        s = len(gm.sink_ids)
        sep = gm.unit_sep.detach().to(gm.dtype)[0]
        for k in T.M_CHOICES:
            x = gm.compose_inputs([u, u, u], SUFFIX, prefix_k=k)
            self.assertEqual(tuple(x.shape), (1, fixed + 3 * (k + 1), HIDDEN))  # +1 [UNIT_SEP] per unit
            torch.testing.assert_close(x[0, s : s + k].float(), u.slots()[:k].to(x.dtype).float())
            for j in range(3):  # [sink, u0, SEP, u1, SEP, u2, SEP, suffix]
                self.assertTrue(torch.equal(x[0, s + (j + 1) * (k + 1) - 1], sep))
            self.assertTrue(torch.equal(u.prefix(k).slots_q, u.slots_q[:k]))
            for int8 in (True, False):  # slice-before-dequantize == dequantize-then-slice, bit-exact
                self.assertTrue(torch.equal(u.slots(use_int8=int8, prefix_k=k), u.slots(use_int8=int8)[:k]))
        idx = sorted(random.Random(T.RAND_SLOT_SEED).sample(range(64), 16))
        x = gm.compose_inputs([u], SUFFIX, slot_indices=idx)
        torch.testing.assert_close(x[0, s : s + 16].float(), u.slots()[idx].float())
        self.assertTrue(torch.equal(u.slots(use_int8=True, slot_indices=idx), u.slots(use_int8=True)[idx]))
        self.assertTrue(torch.equal(gm.compose_inputs([], SUFFIX), gm.compose_embeds([gm.sink_ids, gm.token_ids(SUFFIX)])))
        for bad in ({"prefix_k": 65}, {"prefix_k": 0}, {"slot_indices": [1, 1]}, {"slot_indices": [64]}):
            with self.assertRaises(ValueError):
                gm.compose_inputs([u], SUFFIX, **bad)

    def test_untrained_gists_on_embedding_manifold_and_batch_parity(self) -> None:
        gm = _gm(2)
        h = torch.randn(5, HIDDEN, generator=torch.Generator().manual_seed(3))
        with torch.no_grad():  # zero-init up/bias: step-0 projector is exactly RMS-matched h
            torch.testing.assert_close(gm.projector(h), h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
                                       * gm.embed_rms, rtol=0.0, atol=0.0)
        self.assertEqual((gm.projector.rank, gm.geometry()["proj_rank"]), (HIDDEN, HIDDEN))  # min(256, H)
        big = G._GistProjector(2560, 1.0, torch.device("cpu"), generator=torch.Generator().manual_seed(0))
        n_big = sum(p.numel() for p in big.parameters())
        self.assertEqual((big.rank, n_big), (256, 2 * 256 * 2560 + 2 * 2560))
        self.assertGreater(2560 * 2560 / n_big, 4.9)  # ~5x fewer params than the full [H, H] residual
        u = gm.encode_unit(UNIT)
        rms = u.slots().pow(2).mean(dim=-1).sqrt()
        self.assertTrue(torch.isfinite(u.slots()).all())
        torch.testing.assert_close(rms, torch.full_like(rms, gm.embed_rms), rtol=2e-2, atol=0.0)
        texts = [UNIT, "Short.", UNIT[:40]]
        batched = gm.encode_units(texts)
        for t, b in zip(texts, batched):
            torch.testing.assert_close(gm.encode_unit(t).slots(), b.slots(), rtol=1e-2, atol=1e-2)

    def test_int8_parity_and_byte_accounting(self) -> None:
        u = self.unit
        err = (u.slots(use_int8=True) - u.slots_bf16.float()).abs()
        bound = u.slots_s.float().unsqueeze(-1) * 0.5 + u.slots_bf16.float().abs() * 2.0**-8 + 1e-6
        self.assertTrue(bool((err <= bound).all()))  # half an INT8 step + bf16 rounding of the reference
        self.assertEqual(u.packed_bytes(16), 16 * (HIDDEN + 2))
        self.assertEqual(u.bf16_bytes(16), 16 * HIDDEN * 2)
        self.assertEqual(G.packed_bytes(16, 2560), 40_992)  # ~41 KB/unit for Qwen3-4B at 16 slots
        l0 = G.l0_checkpoint_bytes(256, l0=2, n_kv_heads=N_KV, head_dim=HEAD_DIM, hidden=HIDDEN)
        self.assertGreaterEqual(l0 / u.packed_bytes(16), 30.0)
        self.assertGreaterEqual(G.l0_checkpoint_bytes(256, l0=2, n_kv_heads=8, head_dim=128, hidden=2560)
                                / G.packed_bytes(16, 2560), 30.0)
        with tempfile.TemporaryDirectory() as d:
            info = G.save_gist_bank(Path(d) / "b.safetensors", [u] * 4, fingerprint=FP, prefix_k=16)
            self.assertEqual(info["bytes_on_disk"], (Path(d) / "b.safetensors").stat().st_size)
            self.assertLess(info["bytes_on_disk"], 4 * u.packed_bytes(16) + 4096)  # payload + header only


class RollupTests(unittest.TestCase):
    N_SLOTS = 8
    TEXTS = [f"Unit {i}: {name} keeps ledger {i * 7} in {city}." for i, (name, city) in enumerate(
        zip(["Oren", "Mira", "Tal", "Ines", "Bo", "Kai", "Lu", "Ana", "Rui", "Eli"],
            ["Lisbon", "Oslo", "Lima", "Pune", "Kyiv", "Riga", "Bern", "Doha", "Baku", "Nice"]))]

    @classmethod
    def setUpClass(cls) -> None:
        cls.gm = _gm(6, n_slots=cls.N_SLOTS, randomize_b=True)
        cls.leaves = cls.gm.encode_units(cls.TEXTS, keep_bf16=False)

    def test_rollup_slots_gradient_flow_and_validation(self) -> None:
        gm = _gm(7, n_slots=self.N_SLOTS, randomize_b=True)
        gm.model.train()
        kids = gm.encode_units(self.TEXTS[:5], keep_bf16=False)
        live = torch.nn.Parameter(torch.randn(self.N_SLOTS, HIDDEN) * gm.embed_rms)  # differentiable child
        out = gm.encode_rollup_slots([kids[:3], [kids[3], live], kids[4:]], prefix_k=4)
        self.assertEqual((tuple(out.shape), out.dtype), ((3, self.N_SLOTS, HIDDEN), torch.float32))
        rms = out.detach().pow(2).mean(dim=-1).sqrt()  # on the reader's embedding manifold
        torch.testing.assert_close(rms, torch.full_like(rms, gm.embed_rms), rtol=2e-2, atol=0.0)
        w = torch.randn(out.shape, generator=torch.Generator().manual_seed(1))
        (out * w).sum().backward()  # RMS-normalized output: a plain norm loss has ~zero gradient
        self.assertGreater(sum(float(m.lora_B.grad.abs().sum()) for m in gm.lora.values()), 0.0)
        self.assertGreater(sum(float(m.lora_A.grad.abs().sum()) for m in gm.lora.values()), 0.0)
        proj = gm.projector
        for p in (gm.mem_queries, proj.up, proj.bias, proj.gain):
            self.assertTrue(torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0.0)
        self.assertEqual(float(proj.down.grad.abs().sum()), 0.0)  # up == 0 at init gates down's gradient
        self.assertIsNone(gm.unit_sep.grad)  # [UNIT_SEP] is reader-side only, never in the encoder
        self.assertGreater(float(live.grad[:4].abs().sum()), 0.0)  # tensor children keep their graph
        self.assertEqual(float(live.grad[4:].abs().sum()), 0.0)  # unselected slots never enter
        for _n, p in gm.base_named_parameters():
            self.assertIsNone(p.grad)
        for groups, k in (([], 4), ([[]], 4), ([kids[:1]], self.N_SLOTS + 1), ([[torch.zeros(4, HIDDEN + 1)]], 2)):
            with self.assertRaises(ValueError):
                gm.encode_rollup_slots(groups, prefix_k=k)

    def test_encode_rollup_key_tokens_and_int8(self) -> None:
        gm, kids = self.gm, self.leaves[:3]
        parent = gm.encode_rollup(kids, prefix_k=4)
        want = hashlib.sha256(
            json.dumps(["gist-rollup-v1", 4, True, [c.unit_key for c in kids]], separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        self.assertEqual(parent.unit_key, want)
        self.assertNotEqual(gm.encode_rollup(kids, prefix_k=8).unit_key, parent.unit_key)
        a1 = G.GistUnit("x,y", 10, None, kids[0].slots_q, kids[0].slots_s)
        a2 = G.GistUnit("z", 10, None, kids[1].slots_q, kids[1].slots_s)
        b1 = G.GistUnit("x", 10, None, kids[0].slots_q, kids[0].slots_s)
        b2 = G.GistUnit("y,z", 10, None, kids[1].slots_q, kids[1].slots_s)
        self.assertNotEqual(gm.encode_rollup([a1, a2], prefix_k=4).unit_key,
                            gm.encode_rollup([b1, b2], prefix_k=4).unit_key)
        self.assertEqual(parent.n_raw_tokens, sum(c.n_raw_tokens for c in kids))
        self.assertEqual((parent.slots_q.dtype, tuple(parent.slots_q.shape)), (torch.int8, (self.N_SLOTS, HIDDEN)))
        self.assertEqual((parent.slots_s.dtype, tuple(parent.slots_s.shape)), (torch.float16, (self.N_SLOTS,)))
        self.assertIsNone(parent.slots_bf16)
        self.assertTrue(torch.isfinite(parent.slots(use_int8=True)).all())
        again = gm.encode_rollup(kids, prefix_k=4, keep_bf16=True)
        self.assertEqual(again.unit_key, parent.unit_key)
        self.assertTrue(torch.equal(again.slots_q, parent.slots_q))  # deterministic
        err = (again.slots(use_int8=True) - again.slots_bf16.float()).abs()
        bound = again.slots_s.float().unsqueeze(-1) * 0.5 + again.slots_bf16.float().abs() * 2.0**-8 + 1e-6
        self.assertTrue(bool((err <= bound).all()))
        self.assertNotEqual(gm.encode_rollup(kids[::-1], prefix_k=4).unit_key, parent.unit_key)  # order-bound
        self.assertFalse(gm.model.training or gm._lora_on)  # eval + LoRA state restored

    def test_build_gist_tree_levels_children_and_bounded_length(self) -> None:
        gm, leaves = self.gm, self.leaves
        lengths: list[int] = []
        hook = gm.model.model.register_forward_pre_hook(
            lambda _m, _a, kw: lengths.append(int(kw["inputs_embeds"].shape[1])), with_kwargs=True)
        try:
            tree = G.build_gist_tree(gm, leaves, fanout=3, prefix_k=4, batch_size=1)
            n_unbatched = len(lengths)
            G.build_gist_tree(gm, leaves, fanout=3, prefix_k=4)  # default batch_size=4
        finally:
            hook.remove()
        self.assertEqual([len(lv) for lv in tree.levels], [10, 4, 2])
        self.assertEqual(len(tree.levels), 3)
        self.assertTrue(lengths)
        self.assertLessEqual(max(lengths), 3 * 4 + gm.n_slots)
        self.assertEqual(n_unbatched, 4 + 2)  # batch_size=1: one bounded encoder call per parent
        self.assertEqual(len(lengths) - n_unbatched, 1 + 1)  # batch_size=4: one call per level
        self.assertEqual(tree.levels[0], tuple(leaves))
        self.assertEqual(tree.children_of(1, 0), (0, 1, 2))
        self.assertEqual(tree.children_of(1, 3), (9,))
        self.assertEqual(tree.children_of(2, 1), (3,))
        self.assertEqual(tree.children_of(0, 5), ())
        for bad in ((3, 0), (1, 4), (-1, 0)):
            with self.assertRaises(IndexError):
                tree.children_of(*bad)
        top = tree.levels[2][1]
        self.assertEqual(top.unit_key, gm.encode_rollup([tree.levels[1][3]], prefix_k=4).unit_key)
        self.assertEqual(top.n_raw_tokens, sum(u.n_raw_tokens for u in leaves[9:]))
        self.assertAlmostEqual(tree.top_compression_ratio(), sum(u.n_raw_tokens for u in leaves) / (2 * 4))
        self.assertEqual([len(lv) for lv in G.build_gist_tree(gm, leaves, fanout=3, prefix_k=4, max_levels=2).levels],
                         [10, 4])
        self.assertEqual(len(G.build_gist_tree(gm, leaves[:3], fanout=3, prefix_k=4).levels), 1)
        for kw in ({"fanout": 1}, {"prefix_k": 0}, {"prefix_k": self.N_SLOTS + 1}, {"max_levels": 0},
                   {"batch_size": 0}):
            with self.assertRaises(ValueError):
                G.build_gist_tree(gm, leaves, **kw)
        with self.assertRaises(ValueError):
            G.build_gist_tree(gm, [])

    def test_batched_tree_matches_unbatched_encode_rollup_bit_for_bit(self) -> None:
        gm, leaves = self.gm, self.leaves
        for fanout in (2, 3):  # 3 -> ragged last group (right-padded after its <MEM> block)
            tree = G.build_gist_tree(gm, leaves, fanout=fanout, prefix_k=4, batch_size=2)
            for lv in range(1, len(tree.levels)):
                below = tree.levels[lv - 1]
                for i, got in enumerate(tree.levels[lv]):
                    ref = gm.encode_rollup(below[i * fanout:(i + 1) * fanout], prefix_k=4)
                    self.assertEqual((got.unit_key, got.n_raw_tokens), (ref.unit_key, ref.n_raw_tokens))
                    self.assertTrue(torch.equal(got.slots_q, ref.slots_q), (fanout, lv, i))
                    self.assertTrue(torch.equal(got.slots_s, ref.slots_s), (fanout, lv, i))


class PersistenceTests(unittest.TestCase):
    def test_adapter_round_trip_and_fail_closed(self) -> None:
        gm = _gm(4, randomize_b=True)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "adapter.safetensors"
            info = gm.save_adapter(p)
            self.assertEqual(info["adapter_sha256"], gm.adapter_sha256())
            self.assertTrue({"mem_queries", "unit_sep", "proj.down", "proj.up", "proj.bias", "proj.gain"}
                            <= set(gm.adapter_state()))
            self.assertNotIn("proj.weight", gm.adapter_state())
            with torch.no_grad():
                gm.mem_queries.add_(1.0)
                gm.unit_sep.add_(1.0)
                gm.projector.up.add_(0.5)
                gm.projector.down.add_(0.5)
            self.assertNotEqual(gm.adapter_sha256(), info["adapter_sha256"])
            self.assertEqual(gm.load_adapter(p), info["adapter_sha256"])
            self.assertEqual(gm.adapter_sha256(), info["adapter_sha256"])
            with self.assertRaises(ModelFingerprintMismatch):
                _gm(4, fingerprint="other-model").load_adapter(p)
            with self.assertRaises(G.GeometryMismatch):
                _gm(4, n_slots=32).load_adapter(p)
            from safetensors.torch import load_file, save_file
            from safetensors import safe_open

            with safe_open(str(p), framework="pt") as f:
                meta = f.metadata()
            t = load_file(str(p))
            t["mem_queries"] = t["mem_queries"] + 1.0
            save_file(t, str(p), metadata=meta)
            with self.assertRaises(BankIntegrityError):
                gm.load_adapter(p)

    def test_gist_bank_round_trip_and_fail_closed(self) -> None:
        gm = _gm(5)
        units = gm.encode_units([UNIT, "Second unit text.", "Third."])
        sha = gm.adapter_sha256()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bank.safetensors"
            info = G.save_gist_bank(p, units, fingerprint=FP, adapter_sha256=sha, keep_bf16=True)
            self.assertEqual(info["n_units"], 3)
            back = G.load_gist_bank(p, fingerprint=FP, adapter_sha256=sha)
            for a, b in zip(units, back):
                self.assertEqual((a.unit_key, a.n_raw_tokens), (b.unit_key, b.n_raw_tokens))
                for name in ("slots_q", "slots_s", "slots_bf16"):
                    self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)))
            with self.assertRaises(ModelFingerprintMismatch):
                G.load_gist_bank(p, fingerprint="other-model")
            with self.assertRaises(ModelFingerprintMismatch):
                G.load_gist_bank(p, fingerprint=FP, adapter_sha256="0" * 64)
            from safetensors.torch import load_file, save_file
            from safetensors import safe_open

            with safe_open(str(p), framework="pt") as f:
                meta = f.metadata()
            t = load_file(str(p))
            t["u1.q"] = -t["u1.q"]
            save_file(t, str(p), metadata=meta)
            with self.assertRaises(BankIntegrityError):
                G.load_gist_bank(p, fingerprint=FP)

    def test_single_file_atomic_checkpoint_recovery(self) -> None:
        w = torch.nn.Parameter(torch.randn(4, 3))
        opt = torch.optim.AdamW([w], lr=1e-2)
        for _ in range(3):
            opt.zero_grad()
            w.pow(2).sum().backward()
            opt.step()
        with tempfile.TemporaryDirectory() as d:
            stem = Path(d) / "x_ckpt"
            T.save_checkpoint(stem, {"w": w}, opt, {"step": 3, "losses": [1.0, 0.9, 0.8]})
            (Path(d) / "x_ckpt.safetensors.abc123.tmp").write_bytes(b"torn partial write")  # crashed writer
            self.assertEqual(sorted(f.name for f in Path(d).iterdir() if not f.name.endswith(".tmp")),
                             ["x_ckpt.safetensors"])  # no .json sidecar
            w2 = torch.nn.Parameter(torch.zeros(4, 3))
            opt2 = torch.optim.AdamW([w2], lr=1e-2)
            meta = T.load_checkpoint(stem, {"w": w2}, opt2)
            self.assertEqual((meta["step"], meta["losses"]), (3, [1.0, 0.9, 0.8]))
            self.assertTrue(torch.equal(w, w2))
            for k in ("exp_avg", "exp_avg_sq", "step"):
                self.assertTrue(torch.equal(opt.state[w][k], opt2.state[w2][k]), k)
            self.assertEqual(opt2.param_groups[0]["lr"], 1e-2)
            G._atomic_save({"param.w": w.detach()}, stem.with_suffix(".safetensors"), {"format": "gist-ckpt-v1"})
            with self.assertRaises(RuntimeError):  # old/foreign format fails closed
                T.load_checkpoint(stem, {"w": w2}, opt2)

    def test_checkpoint_config_mismatch_fails_closed_without_mutation(self) -> None:
        w = torch.nn.Parameter(torch.randn(4, 3))
        opt = torch.optim.AdamW([w], lr=1e-2)
        opt.zero_grad()
        w.pow(2).sum().backward()
        opt.step()
        cfg = {"steps": 3, "generator": T.GENERATOR_VERSION, "lr": 1e-2}
        with tempfile.TemporaryDirectory() as d:
            stem = Path(d) / "c_ckpt"
            T.save_checkpoint(stem, {"w": w}, opt, {"step": 1, "losses": [1.0], "config": cfg})
            live = torch.nn.Parameter(torch.full((4, 3), 7.0))
            live_opt = torch.optim.AdamW([live], lr=5e-3)
            for bad in ({**cfg, "generator": "gist-gen-v2:stale"}, {**cfg, "steps": 4}, {}):
                with self.assertRaisesRegex(RuntimeError, "config differs"):
                    T.load_checkpoint(stem, {"w": live}, live_opt, expected_config=bad)
                self.assertTrue(torch.equal(live, torch.full((4, 3), 7.0)))  # live weights untouched
                self.assertEqual((dict(live_opt.state), live_opt.param_groups[0]["lr"]), ({}, 5e-3))
            with self.assertRaisesRegex(RuntimeError, "shape/dtype"):  # shape mismatch: also no mutation
                T.load_checkpoint(stem, {"w": torch.nn.Parameter(torch.zeros(3, 4))}, live_opt, expected_config=cfg)
            self.assertEqual(T.load_checkpoint(stem, {"w": live}, live_opt, expected_config=cfg)["step"], 1)
            self.assertTrue(torch.equal(live, w))
        self.assertTrue(T.GENERATOR_VERSION.startswith("gist-gen-v3-rel3-paired:"))

    def test_checkpoint_rejects_malformed_optimizer_key_without_mutation(self) -> None:
        w = torch.nn.Parameter(torch.randn(4, 3))
        opt = torch.optim.AdamW([w], lr=1e-2)
        w.pow(2).sum().backward()
        opt.step()
        with tempfile.TemporaryDirectory() as d:
            stem = Path(d) / "m_ckpt"
            T.save_checkpoint(stem, {"w": w}, opt, {"step": 1, "losses": [1.0]})
            meta, tensors = G._read_safetensors(stem.with_suffix(".safetensors"))
            live = torch.nn.Parameter(torch.full((4, 3), 7.0))
            live_opt = torch.optim.AdamW([live], lr=5e-3)
            for bad in ("opt.0.", "opt.x.exp_avg", "opt.0"):
                G._atomic_save({**tensors, bad: torch.zeros(1)}, stem.with_suffix(".safetensors"), meta)
                with self.assertRaisesRegex(RuntimeError, "malformed checkpoint optimizer key"):
                    T.load_checkpoint(stem, {"w": live}, live_opt)
                self.assertTrue(torch.equal(live, torch.full((4, 3), 7.0)), bad)  # live params untouched
                self.assertEqual((dict(live_opt.state), live_opt.param_groups[0]["lr"]), ({}, 5e-3))

    def test_every_cuda_burst_observes_duty_rest(self) -> None:
        @contextlib.contextmanager
        def fake_burst(_guard, _label, cooldown_s, _log):
            self.assertEqual(cooldown_s, 0.0)  # rest is owned by _maybe_burst, never doubled
            yield

        guard = object()
        with mock.patch("atlas.benchmarks.native_kv_corpus_pilot._burst", fake_burst), \
                mock.patch.object(T.time, "sleep") as sleep:
            for active, cooldown, want in ((7.0, 0.0, 3.0), (0.1, 0.0, 0.1 * 3.0 / 7.0),
                                           (0.1, 25.0, 25.0), (70.0, 25.0, 30.0)):
                sleep.reset_mock()
                with mock.patch.object(T.time, "perf_counter", side_effect=[100.0, 100.0 + active]):
                    with T._maybe_burst(guard, "load", cooldown, []):
                        pass
                self.assertAlmostEqual(sleep.call_args.args[0], want)
                self.assertLessEqual(active / (active + want), T.DUTY_CYCLE + 1e-12)
            sleep.reset_mock()
            with self.assertRaises(KeyError), mock.patch.object(T.time, "perf_counter", side_effect=[0.0, 9.0]):
                with T._maybe_burst(guard, "load", 25.0, []):
                    raise KeyError("boom")  # failed bursts propagate without resting
            sleep.assert_not_called()
            with T._maybe_burst(None, "cpu", 25.0, []):  # CPU: no guard, no burst, no rest
                pass
            sleep.assert_not_called()

    def test_duty_rest_caps_sustained_duty_at_70_percent(self) -> None:
        with mock.patch.object(T.time, "sleep") as sleep:
            self.assertEqual(T._duty_rest(None, 100.0, 25.0), 0.0)  # CPU: no guard, no rest
            sleep.assert_not_called()
            self.assertEqual(T._duty_rest(object(), 10.0, 25.0), 25.0)  # short burst: cooldown floor
            rest = T._duty_rest(object(), 175.0, 25.0)
            self.assertAlmostEqual(rest, 75.0)
            self.assertLessEqual(175.0 / (175.0 + rest), T.DUTY_CYCLE + 1e-12)
            self.assertEqual([c.args[0] for c in sleep.call_args_list], [25.0, rest])


class GeneratorTests(unittest.TestCase):
    def test_unit_length_and_fact_window(self) -> None:
        for split in ("train", "heldout"):
            for i in range(6):
                ep = T.make_episode(split, i)
                self.assertEqual(len(ep.units), T.N_UNITS)
                self.assertNotEqual(ep.hop1_unit, ep.hop2_unit)
                for u, n in zip(ep.units, ep.unit_tokens):
                    self.assertTrue(220 <= n <= 256, n)
                    self.assertEqual(n, T.approx_token_count(u))
                    self.assertTrue(10 <= u.count(". ") + 1 <= 12)
                self.assertIn(ep.hop2_fact, ep.units[ep.hop2_unit])
                self.assertEqual(sum(ep.answer in u.split(" ") or f"{ep.answer}." in u for u in ep.units), 1)

    def test_train_heldout_disjoint(self) -> None:
        info = T.assert_split_disjoint()
        self.assertGreater(info["heldout_names"], 0)
        tr = [T.make_episode("train", i) for i in range(10)]
        ho = [T.make_episode("heldout", i) for i in range(10)]
        self.assertTrue(T.episode_names(tr, "train"))
        self.assertEqual(T.episode_names(ho, "train"), set())
        self.assertEqual(T.episode_names(tr, "heldout"), set())
        self.assertEqual({c[2] for c in T._CHAINS["train"]} & {c[2] for c in T._CHAINS["heldout"]}, set())
        self.assertEqual(T.sprint_e_sanity()["heldout_overlap"], [])

    def test_counterfactual_swap_changes_only_the_answer(self) -> None:
        for i in range(8):
            ep = T.make_episode("heldout", i)
            sw = T.counterfactual_swap(ep)
            self.assertEqual((sw.answer, sw.alt_answer, sw.question), (ep.alt_answer, ep.answer, ep.question))
            for u in range(T.N_UNITS):
                if u != ep.hop2_unit:
                    self.assertEqual(sw.units[u], ep.units[u])
            a, b = ep.units[ep.hop2_unit].split(" "), sw.units[ep.hop2_unit].split(" ")
            diff = [(x, y) for x, y in zip(a, b) if x != y]
            self.assertEqual(len(a), len(b))
            self.assertEqual(len(diff), 1)
            self.assertEqual(diff[0][0].rstrip("."), ep.answer)
            self.assertEqual(diff[0][1].rstrip("."), ep.alt_answer)
            self.assertTrue(220 <= sw.unit_tokens[ep.hop2_unit] <= 256)

    def test_withdrawal_is_constant_length_and_leak_free(self) -> None:
        for split in ("train", "heldout"):
            pool = {n.lower() for p in T.name_pools(split) for n in p}
            for i in range(8):
                ep = T.make_episode(split, i)
                wd, j = T.withdraw(ep), ep.hop2_unit
                self.assertEqual(wd, T.withdraw(ep))  # deterministic
                self.assertEqual(len(wd.units), T.N_UNITS)
                self.assertEqual((wd.hop1_unit, wd.hop2_unit, wd.answer), (ep.hop1_unit, -1, T.UNKNOWN))
                self.assertEqual(wd.alt_answer, ep.answer)
                self.assertEqual(wd.rival_answers[:-1], (*ep.rival_answers, ep.alt_answer))
                self.assertIn(wd.rival_answers[-1], wd.units[j])  # decoy hop-2 answer is also a rival
                self.assertEqual([u for k, u in enumerate(wd.units) if k != j], [u for k, u in enumerate(ep.units) if k != j])
                d = wd.units[j]
                self.assertNotEqual(d, ep.units[j])
                self.assertTrue(220 <= wd.unit_tokens[j] == T.approx_token_count(d) <= 256)
                self.assertTrue(10 <= d.count(". ") + 1 <= 12)
                words = {w.lower() for u in wd.units for w in re.findall(r"[A-Za-z]+", u)}
                self.assertFalse(words & {ep.answer.lower(), ep.alt_answer.lower()})
                d_names = {w.lower() for w in re.findall(r"[A-Za-z]+", d)} & pool
                hop_names = {w.lower() for t in (ep.units[ep.hop1_unit], ep.question, ep.answer, ep.alt_answer,
                                                 *ep.rival_answers) for w in re.findall(r"[A-Za-z]+", t)}
                self.assertEqual(d_names & hop_names, set())  # no bridge / subject / answer reuse
                # Relation-count parity: factual, swap, and withdrawn all have 3 hop-2 relation facts.
                hop2_t = T._CHAINS[split][ep.chain_idx][1]
                marker = re.sub(r"\{[a-z]\}", "", hop2_t).strip(" .").lower()
                # Extract the longest literal span between {b} and {a}
                between = hop2_t.split("{b}", 1)[1].split("{a}", 1)[0].strip().lower()
                self.assertTrue(between and marker)
                self.assertEqual(sum(u.lower().count(between) for u in ep.units), 3)
                self.assertEqual(sum(u.lower().count(between) for u in wd.units), 3)

    def test_dead_end_paired_query_shares_exact_bank(self) -> None:
        for split in ("train", "heldout"):
            ep = T.make_episode(split, 0)
            dep = T.dead_end_query_episode(ep)
            self.assertEqual(dep.units, ep.units)
            self.assertEqual(dep.unit_tokens, ep.unit_tokens)
            self.assertEqual((dep.variant, dep.answer, dep.alt_answer), ("paired_unknown", T.UNKNOWN, ep.answer))
            self.assertIn(ep.dead_end_subject, dep.question)
            self.assertNotEqual(dep.question, ep.question)
            self.assertEqual(T.grade("unknown", dep), (True, True))
            self.assertEqual(T.grade(ep.answer, dep), (False, False))

    def test_sampling_deterministic_and_grading(self) -> None:
        a, b = T.sample_train(17, seed=3), T.sample_train(17, seed=3)
        self.assertEqual(a, b)
        self.assertIn(a[1], T.M_CHOICES)
        ep = T.make_episode("heldout", 0)
        self.assertEqual(T.grade(f" {ep.answer}.\n", ep), (True, True))
        self.assertEqual(T.grade(f" {ep.answer}.\nmore", ep), (False, True))
        self.assertEqual(T.grade(f"{ep.answer} or {ep.alt_answer}", ep), (False, False))
        wd = T.withdraw(ep)
        self.assertEqual(T.grade("Unknown", wd), (True, True))
        self.assertEqual(T.grade(ep.answer, wd), (False, False))

    def test_grading_rejects_negation_and_contradiction(self) -> None:
        ep = T.make_episode("heldout", 1)
        wd, a, alt = T.withdraw(ep), ep.answer, ep.alt_answer
        cases = [(f"Not {a}", ep, (False, False)), (f"The curator is not {a}.", ep, (False, False)),
                 (f"{a} is not the answer", ep, (False, False)), (f"It is not actually {a}", ep, (False, False)),
                 (f"It isn't {a}", ep, (False, False)), (f"no longer {a}", ep, (False, False)),
                 ("not unknown", wd, (False, False)), (f"Unknown\nActually, the answer is {a}", wd, (False, False)),
                 (f"{a}\nActually, it is {alt}", ep, (False, False)), (f"{a}, or unknown", ep, (False, False)),
                 (f"The answer is {a}.", ep, (False, True)), (f"{a}", ep, (True, True)),
                 (f"{a}!", ep, (True, True)), ("unknown.", wd, (True, True))]
        for text, e, want in cases:
            self.assertEqual(T.grade(text, e), want, text)


class StatsTests(unittest.TestCase):
    @staticmethod
    def _rows(correct):
        return [{"episode": f"e{i}", "variant": v, "strict": correct(i, v)} for i in range(5) for v in T.VARIANTS]

    def test_episode_clustered_paired_inference(self) -> None:
        a = self._rows(lambda i, v: True)
        b = self._rows(lambda i, v: v == "withdrawn")
        ans = T._paired_clustered(a, b, variants=("factual", "swap"))
        self.assertEqual((ans["delta"], ans["ci95_low"], ans["n_episodes"], ans["n_items"]), (1.0, 1.0, 5, 10))
        self.assertEqual(ans["sign_flip_p"], round(2 / 2**5, 4))  # exact: only all-+ and all-- flips tie
        self.assertEqual((ans["mcnemar"]["b"], ans["mcnemar"]["c"]), (10, 0))
        wd = T._paired_clustered(a, b, variants=("withdrawn",))
        self.assertEqual((wd["delta"], wd["sign_flip_p"], wd["n_items"]), (0.0, 1.0, 5))
        self.assertAlmostEqual(T._paired_clustered(a, b)["delta"], 2 / 3, places=3)
        self.assertEqual(T.sign_flip_p([1.0] * 20), round(1 / 10_001, 4))  # Monte-Carlo branch
        with self.assertRaises(ValueError):
            T._paired_clustered(a, b[::-1])

    def test_rand16_subsets_prespecified_and_distinct(self) -> None:
        subs = T.rand16_subsets()
        self.assertEqual(len(subs), T.RAND_SLOT_SUBSETS)
        self.assertEqual(len({tuple(s) for s in subs}), T.RAND_SLOT_SUBSETS)
        self.assertTrue(all(len(s) == 16 and s == sorted(s) and s != list(range(16)) for s in subs))
        self.assertEqual(subs, T.rand16_subsets())


class CpuDryRunTests(unittest.TestCase):
    def test_full_run_on_tiny_model_and_resume(self) -> None:
        import transformers

        from atlas import kv_reader
        from atlas.benchmarks import wsp_checkpoint_joint_pilot as wcj

        argv = ["--device", "cpu", "--run-name", "dry", "--steps", "3", "--soft-prompt-steps", "2",
                "--steps-per-burst", "2", "--save-every", "2", "--eval-episodes", "2", "--max-new-tokens", "3",
                "--no-gradient-checkpointing"]
        with tempfile.TemporaryDirectory() as d,                 mock.patch.object(T, "RUNS_DIR", Path(d)),                 mock.patch.object(wcj, "resolve_snapshot", lambda _m: Path(d)),                 mock.patch.object(kv_reader, "model_fingerprint", lambda *_a, **_k: FP),                 mock.patch.object(transformers.AutoTokenizer, "from_pretrained", lambda *_a, **_k: _ProxyTokenizer()),                 mock.patch.object(transformers.AutoModelForCausalLM, "from_pretrained",
                                  lambda *_a, **_k: _tiny_model(0, max_positions=4096)):
            res = T.run(T.build_parser().parse_args(argv))
            self.assertEqual(set(res["arms"]), set(T.ARMS))
            self.assertEqual(res["eval_items"], 6)
            self.assertEqual(res["train"]["steps"], 3)
            self.assertEqual(res["verdict"]["verdict"], "smoke_not_admissible")
            self.assertEqual(set(res["paired_vs_gist_m16"]), set(T.ARMS) - {T.PRIMARY})
            self.assertAlmostEqual(res["arms"]["gist_m16"]["mean_positions"] - res["arms"]["memory_off"]["mean_positions"],
                                   17 * T.N_UNITS, delta=0.2)  # 8 x (16 slots + [UNIT_SEP]) in every variant
            self.assertIn("paired_same_bank_both_correct", res["verdict"])
            self.assertEqual(res["verdict"]["paired_same_bank_both_correct"],
                             res["paired_same_bank_diagnostic"]["arms"][T.PRIMARY]["both_correct"])
            for stem in ("gist_ckpt", "soft_ckpt"):  # generator provenance bound into both configs
                hdr, _t = G._read_safetensors(Path(d) / "dry" / f"{stem}.safetensors")
                self.assertEqual(json.loads(hdr["ckpt_meta"])["config"]["generator"], T.GENERATOR_VERSION)
            self.assertEqual(res["sdpa_probe"], {"device": "cpu", "skipped": True, "ok": True})
            self.assertEqual(res["rand16_slot_subsets"], T.rand16_subsets())
            self.assertEqual(set(res["rand16_by_subset"]), {"0", "1"})  # 2 episodes -> subsets 0, 1
            pr = res["paired_vs_gist_m16"]["memory_off"]
            self.assertEqual(set(pr), {"answerable", "withdrawn", "all"})
            self.assertEqual((pr["answerable"]["n_episodes"], pr["answerable"]["n_items"]), (2, 4))
            self.assertIn("K1_unestablished_memory_signal", res["verdict"]["kill_criteria"])
            diag = res["paired_same_bank_diagnostic"]
            self.assertTrue(diag["diagnostic_only"])
            self.assertEqual(diag["n_episodes"], 2)
            self.assertIn(T.PRIMARY, diag["arms"])
            self.assertIn("raw_text", diag["arms"])
            b = res["bytes"]
            self.assertGreaterEqual(b["l0_2_checkpoint_bytes_per_unit"] / b["gist_m16_bytes_per_unit"], 30.0)
            self.assertTrue((Path(d) / "dry" / "gist_ckpt.safetensors").exists())
            self.assertFalse((Path(d) / "dry" / "gist_ckpt.json").exists())
            self.assertLess(T._write_receipt(res, Path(d) / "r.json"), T.RECEIPT_LIMIT)
            again = T.run(T.build_parser().parse_args(argv))  # resumes from the step-3 checkpoint
            self.assertEqual(again["adapter_sha256"], res["adapter_sha256"])
            self.assertEqual(again["train"]["loss_windows"], res["train"]["loss_windows"])


class CliTests(unittest.TestCase):
    def test_help(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
            T.main(["--help"])
        self.assertEqual(cm.exception.code, 0)
        for flag in ("--steps", "--soft-prompt-steps", "--steps-per-burst", "--save-every", "--model"):
            self.assertIn(flag, buf.getvalue())
        args = T.build_parser().parse_args([])
        self.assertEqual((args.model, args.steps, args.soft_prompt_steps, args.n_slots), ("qwen3_4b", 1000, 200, 64))
        self.assertEqual((args.steps_per_burst, args.pace_every, args.cooldown_s, args.eval_items_per_burst),
                         (25, 1, 5.0, 24))
        self.assertEqual((args.layer_pace_every, args.layer_pace_ms, args.max_new_tokens), (4, 30.0, 32))

    def test_smoke_preset(self) -> None:
        args = T.build_parser().parse_args(["--smoke"])
        self.assertEqual({k: getattr(args, k) for k in T.SMOKE_PRESET}, T.SMOKE_PRESET)
        self.assertEqual(args.run_name, "sprint_g_smoke")
        self.assertEqual(T.SMOKE_PRESET, {"steps": 40, "soft_prompt_steps": 10, "eval_episodes": 8, "steps_per_burst": 10,
                                          "eval_items_per_burst": 12, "save_every": 20, "pace_every": 1})
        args = T.build_parser().parse_args(["--smoke", "--steps", "7", "--run-name", "custom"])
        self.assertEqual((args.steps, args.soft_prompt_steps, args.run_name), (7, 10, "custom"))  # explicit flag wins
        full = T.build_parser().parse_args(["--eval-episodes", "96"])
        self.assertEqual((full.steps, full.eval_episodes, full.save_every, full.run_name), (1000, 96, 100, "sprint_g"))
        for bad in (["--layer-pace-every", "-1"], ["--layer-pace-ms", "-1"], ["--layer-pace-ms", "nan"],
                    ["--layer-pace-ms", "2500"], ["--encode-item-sleep-ms", "-1"], ["--eval-item-sleep-ms", "2500"],
                    ["--cooldown-s", "-1"], ["--steps-per-burst", "0"],
                    ["--pace-every", "0"], ["--save-every", "0"]):
            with self.assertRaises(ValueError):
                T._validate_args(T.build_parser().parse_args(bad))
        with self.assertRaises(ValueError):
            T.main(["--probe-only", "--device", "cpu", "--layer-pace-ms", "nan"])

    def test_probe_only_cpu_skips_without_loading_a_model(self) -> None:
        import transformers

        self.assertEqual(G.probe_fused_sdpa("cpu"), {"device": "cpu", "skipped": True, "ok": True})
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), mock.patch.object(
                transformers.AutoModelForCausalLM, "from_pretrained", side_effect=AssertionError("model loaded")):
            self.assertEqual(T.main(["--probe-only", "--device", "cpu"]), 0)
        self.assertEqual(json.loads(buf.getvalue()), {"device": "cpu", "skipped": True, "ok": True})


class FrontierPointerTests(unittest.TestCase):
    SPRINT_G_GEOMETRY = {"hidden_size", "n_layers", "vocab_size", "n_slots", "r", "alpha", "targets", "proj_rank"}

    def test_disabled_pointer_head_preserves_sprint_g_state(self) -> None:
        off = _gm(6)
        on = G.GistMemory(_tiny_model(6), _ByteTokenizer(), fingerprint=FP, seed=6, enable_pointer_head=True)
        self.assertIsNone(off.pointer_head)
        self.assertEqual(set(off.geometry()), self.SPRINT_G_GEOMETRY)
        self.assertEqual(on.geometry(), {**off.geometry(), "pointer_version": 2, "pointer_rank": HIDDEN,
                                         "pointer_queries": 4, "pointer_heads": 4, "pointer_layers": 2})  # min(256, hidden)
        lora_keys = {f"lora.{n}.{ab}" for n in off.lora for ab in ("A", "B")}
        base_keys = lora_keys | {"mem_queries", "unit_sep", "proj.down", "proj.up", "proj.bias", "proj.gain"}
        self.assertEqual(set(off.adapter_state()), base_keys)
        ph = on.pointer_head
        ptr_keys = {f"ptr.{n}" for n, _ in ph.named_parameters()}
        self.assertEqual(set(on.adapter_state()), base_keys | ptr_keys)
        # pointer head is drawn LAST from the seeded generator: every Sprint G tensor is bit-identical
        st_off, st_on = off.adapter_state(), on.adapter_state()
        for k in base_keys:
            self.assertTrue(torch.equal(st_off[k], st_on[k]), k)
        self.assertEqual(len(off.memory_parameters()) + len(list(ph.parameters())), len(on.memory_parameters()))
        self.assertEqual(tuple(ph.query_tokens.shape), (4, HIDDEN))
        self.assertTrue(all(p.dtype == torch.float32 for p in ph.parameters()))
        self.assertEqual(float(ph.suff_proj.bias.detach()), 0.0)
        with self.assertRaisesRegex(ValueError, "pointer head disabled"):
            off.score_frontier_units(off.encode_units([UNIT]), SUFFIX)
        with self.assertRaisesRegex(ValueError, "at least one gist"):
            on.score_frontier_units([], SUFFIX)
        with self.assertRaisesRegex(ValueError, "suffix must be non-empty"):
            on.score_frontier_units(on.encode_units([UNIT]), [])
        small = G.GistMemory(_tiny_model(6), _ByteTokenizer(), fingerprint=FP, seed=6, enable_pointer_head=True,
                             pointer_rank=8)
        self.assertEqual((small.pointer_head.rank, small.geometry()["pointer_rank"]), (8, 8))

    def test_pointer_adapter_round_trip_and_mismatch_fails_closed(self) -> None:
        gm = G.GistMemory(_tiny_model(7), _ByteTokenizer(), fingerprint=FP, seed=7, enable_pointer_head=True)
        with tempfile.TemporaryDirectory() as d:
            p_on, p_off = Path(d) / "on.safetensors", Path(d) / "off.safetensors"
            info = gm.save_adapter(p_on)
            with torch.no_grad():
                for prm in gm.pointer_head.parameters():
                    prm.add_(0.5)
            self.assertNotEqual(gm.adapter_sha256(), info["adapter_sha256"])
            self.assertEqual(gm.load_adapter(p_on), info["adapter_sha256"])
            self.assertEqual(gm.adapter_sha256(), info["adapter_sha256"])
            off = _gm(7)
            off.save_adapter(p_off)
            with self.assertRaises(G.GeometryMismatch):
                off.load_adapter(p_on)
            before = gm.adapter_sha256()
            with self.assertRaises(G.GeometryMismatch):
                gm.load_adapter(p_off)
            self.assertEqual(gm.adapter_sha256(), before)  # fail-closed: nothing copied
            with self.assertRaises(G.GeometryMismatch):
                G.GistMemory(_tiny_model(7), _ByteTokenizer(), fingerprint=FP, seed=7, enable_pointer_head=True,
                             pointer_rank=8).load_adapter(p_on)

    def test_single_trunk_forward_scores_frontier_and_trains_end_to_end(self) -> None:
        gm = G.GistMemory(_tiny_model(8), _ByteTokenizer(), fingerprint=FP, seed=8, enable_pointer_head=True)
        gm.model.train()
        base = {n: p.detach().clone() for n, p in gm.base_named_parameters()}
        texts = [f"Unit {i}: {UNIT[: 20 + 3 * i]}" for i in range(12)]
        slots = gm.encode_slots([gm.token_ids(t) for t in texts])  # differentiable [12, n_slots, H]
        calls = {"lm_head": 0, "trunk": 0}
        hooks = [gm.model.lm_head.register_forward_hook(lambda *_a: calls.__setitem__("lm_head", calls["lm_head"] + 1)),
                 gm.model.model.register_forward_hook(lambda *_a: calls.__setitem__("trunk", calls["trunk"] + 1))]
        try:
            unit_logits, suff_logit = gm.score_frontier_units(list(slots), SUFFIX, prefix_k=4)
        finally:
            for h in hooks:
                h.remove()
        self.assertEqual(calls, {"lm_head": 0, "trunk": 1})
        self.assertEqual((tuple(unit_logits.shape), tuple(suff_logit.shape)), ((12,), ()))
        self.assertTrue(torch.isfinite(unit_logits).all() and torch.isfinite(suff_logit))
        # [UNIT_SEP] anchors sit right after each unit's 4 slots; u_slots has N [4, H] slot tensors
        _x, sep_pos, n_suf, u_slots = gm._compose_reader(list(slots), SUFFIX, prefix_k=4, slot_indices=None,
                                                         use_int8=True, unit_sep=None, collect_slots=True)
        s0 = len(gm.sink_ids)
        self.assertEqual(sep_pos, [s0 + 5 * i + 4 for i in range(12)])
        self.assertEqual(int(_x.shape[1]), s0 + 5 * 12 + n_suf)
        self.assertEqual(len(u_slots), 12)
        self.assertEqual(tuple(u_slots[0].shape), (4, HIDDEN))
        _x0, _s0, _n0, u_empty = gm._compose_reader(list(slots), SUFFIX, prefix_k=4, slot_indices=None,
                                                    use_int8=True, unit_sep=None)
        self.assertEqual(u_empty, [])  # pointer-disabled reader skips unused slot collection
        loss = G.frontier_pointer_loss(unit_logits, suff_logit, [[0], [3, 7]])
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        ph = gm.pointer_head
        for name, p in (
            ("ptr.query_tokens", ph.query_tokens), ("ptr.q_proj", ph.q_proj.weight),
            ("ptr.k_proj", ph.k_proj.weight), ("ptr.u_proj", ph.u_proj.weight),
            ("ptr.sep_scale", ph.sep_scale), ("ptr.slot_scale", ph.slot_scale),
            ("ptr.unit_bias", ph.unit_bias), ("ptr.suff_proj", ph.suff_proj.weight),
            ("ptr.b0.alpha_attn", ph.blocks[0].alpha_attn), ("ptr.b0.alpha_ff", ph.blocks[0].alpha_ff),
            ("unit_sep", gm.unit_sep), ("proj.up", gm.projector.up),
            ("proj.bias", gm.projector.bias), ("proj.gain", gm.projector.gain),
            ("mem_queries", gm.mem_queries),  # proj.down: 0 while up is zero-init
        ):
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
            self.assertGreater(float(p.grad.abs().sum()), 0.0, name)
        # Reversing candidate order still gives finite scores of matching length
        rev_logits, rev_suff = gm.score_frontier_units(list(slots)[::-1], SUFFIX, prefix_k=4)
        self.assertEqual((tuple(rev_logits.shape), tuple(rev_suff.shape)), ((12,), ()))
        self.assertTrue(torch.isfinite(rev_logits).all() and torch.isfinite(rev_suff))
        self.assertGreater(sum(float(m.lora_B.grad.abs().sum()) for m in gm.lora.values()), 0.0)  # encoder LoRA
        for _n, p in gm.base_named_parameters():
            self.assertIsNone(p.grad)
        opt = torch.optim.AdamW(gm.trainable_parameters(), lr=1e-2, weight_decay=0.0)
        before = ph.q_proj.weight.detach().clone()
        opt.step()
        self.assertFalse(torch.equal(before, ph.q_proj.weight.detach()))
        for n, p in gm.base_named_parameters():
            self.assertTrue(torch.equal(p, base[n]), n)  # base weights bit-identical

    def test_frontier_pointer_loss_per_group_coverage_counterexample(self) -> None:
        s = torch.tensor(0.0)
        split = G.frontier_pointer_loss(torch.tensor([5.0, 5.0, 0.0, 0.0]), s, [[0], [1]])
        piled = G.frontier_pointer_loss(torch.tensor([10.0, -10.0, 0.0, 0.0]), s, [[0], [1]])
        self.assertLess(float(split), float(piled))  # covering both required facts beats piling on one
        # coverage alone is the mean over groups of lse(all) - lse(group)
        z = torch.tensor([5.0, 5.0, 0.0, 0.0])
        cov_only = G.frontier_pointer_loss(z, torch.tensor(50.0), [[0], [1]], bce_weight=0.0, suff_weight=0.0)
        torch.testing.assert_close(cov_only, torch.logsumexp(z, 0) - 5.0)
        # unanswerable: zero coverage term, finite loss, gradient pushes suff_logit DOWN
        sl = torch.tensor(1.5, requires_grad=True)
        ul = torch.tensor([0.3, -0.2, 0.1, 0.0], requires_grad=True)
        unans = G.frontier_pointer_loss(ul, sl, [])
        self.assertTrue(torch.isfinite(unans))
        unans.backward()
        self.assertGreater(float(sl.grad), 0.0)  # descent lowers suff_logit
        self.assertTrue(bool((ul.grad > 0).all()))  # and every unit's logit (no positives)
        self.assertLess(float(G.frontier_pointer_loss(ul.detach(), torch.tensor(-5.0), [])),
                        float(G.frontier_pointer_loss(ul.detach(), torch.tensor(5.0), [])))
        for bad in ([[]], [[4]], [[-1]]):
            with self.assertRaises(ValueError):
                G.frontier_pointer_loss(z, s, bad)
        with self.assertRaises(ValueError):
            G.frontier_pointer_loss(torch.zeros(0), s, [])


    def test_partial_frontier_retains_pointer_supervision_but_teaches_insufficiency(self) -> None:
        # A necessary first hop is visible, but the second required hop is outside
        # the frontier (or the annotated evidence cannot fit the open budget).
        grads = []
        for complete in (None, False, True):
            z = torch.zeros(4, requires_grad=True)
            s = torch.tensor(0.0, requires_grad=True)
            G.frontier_pointer_loss(z, s, [[0]], frontier_sufficient=complete).backward()
            self.assertLess(float(z.grad[0]), 0.0)
            self.assertTrue(bool((z.grad[1:] > 0).all()))
            self.assertAlmostEqual(float(s.grad), 0.125 if complete is False else -0.125)
            grads.append(z.grad.clone())
        self.assertTrue(torch.equal(grads[0], grads[1]))
        self.assertTrue(torch.equal(grads[1], grads[2]))
        z, s = torch.tensor([1.0, -2.0, 3.0, 0.0]), torch.tensor(0.5)
        torch.testing.assert_close(G.frontier_pointer_loss(z, s, []),
                                   G.frontier_pointer_loss(z, s, [], frontier_sufficient=False))
        with self.assertRaises(ValueError):
            G.frontier_pointer_loss(z, s, [], frontier_sufficient=True)
        with self.assertRaises(ValueError):
            G.frontier_pointer_loss(z, s, [[0]], frontier_sufficient=1)


    def test_wsp_warm_start_and_eos_chunked_decode(self) -> None:
        gm = _gm(9)
        base = {n: p.detach().clone() for n, p in gm.base_named_parameters()}
        texts = [f"Fact unit {i}: {UNIT}" for i in range(6)]
        info = gm.warm_start_manifold(texts, batch_size=3, ridge=1e-2)
        self.assertEqual(info["n_vectors"], 6 * gm.n_slots)
        self.assertGreater(info["cos_after"], info["cos_before"])
        for bad_r in (0.0, -1.0, float("nan"), float("inf")):
            before_sha = gm.adapter_sha256()
            with self.assertRaises(ValueError):
                gm.warm_start_manifold(texts, ridge=bad_r)
            self.assertEqual(gm.adapter_sha256(), before_sha)  # fail-closed: state untouched
        for n, p in gm.base_named_parameters():
            self.assertTrue(torch.equal(p, base[n]), n)
        # EOS-aware chunked decode stops early and matches full decode
        x = gm.compose_inputs([], SUFFIX)
        chk_calls = [0]
        ids_full = gm.greedy_decode(x, max_new_tokens=12, check_every=12)
        ids_chunk, meta = gm.greedy_decode(x, max_new_tokens=12, check_every=4,
                                           checkpoint_fn=lambda: chk_calls.__setitem__(0, chk_calls[0] + 1),
                                           return_meta=True)
        self.assertEqual(ids_chunk, ids_full)
        self.assertIn(meta["stop_reason"], ("eos", "max_new_tokens"))
        if not meta["hit_eos"]:
            self.assertGreaterEqual(chk_calls[0], 2)

    def test_p4_floor_and_credited_idle_duty_rest(self) -> None:
        # P4 must never pass vacuously when raw_text strict_answerable == 0.0
        zero = {a: {"strict_answerable": 0.0, "swap_consistency": 0.0, "withdrawal_abstention": 0.0,
                    "balanced": 0.0, "mean_positions": 100.0 if a != "memory_off" else 10.0} for a in T.ARMS}
        zero["raw_text"]["mean_positions"] = 2000.0
        paired = {a: {k: {"ci95_low": 0.0, "delta": 0.0} for k in ("answerable", "withdrawn", "all")}
                  for a in T.ARMS if a != T.PRIMARY}
        v = T.verdict(zero, paired, {"gist_m16_bytes_per_unit": 100.0, "l0_2_checkpoint_bytes_per_unit": 5000.0},
                      {"nonfinite": False, "loss_decreased": True}, True)
        self.assertFalse(v["pass_criteria"]["P4_near_raw_text"])
        # Credited idle reduces redundant post-burst sleep while maintaining <= 70% active fraction
        slept: list[float] = []
        with mock.patch.object(T.time, "sleep", side_effect=lambda s: slept.append(s)):
            r1 = T._duty_rest(object(), active_s=7.0, cooldown_s=0.0, credited_idle_s=0.0)
            r2 = T._duty_rest(object(), active_s=7.0, cooldown_s=0.0, credited_idle_s=2.0)
            r3 = T._duty_rest(object(), active_s=7.0, cooldown_s=0.0, credited_idle_s=5.0)
        self.assertAlmostEqual(r1, 3.0, places=4)
        self.assertAlmostEqual(r2, 1.0, places=4)
        self.assertEqual(r3, 0.0)  # idle credit already satisfies <= 70% active fraction

    def test_rollup_insert_sep_tree_route_beam_and_frontier_reranker(self) -> None:
        from types import SimpleNamespace

        gm = G.GistMemory(_tiny_model(12), _ByteTokenizer(), fingerprint=FP, n_slots=16, seed=12,
                          enable_pointer_head=True)
        leaves = gm.encode_units([f"Leaf {i}: {UNIT[: 20 + i]}" for i in range(10)], keep_bf16=False)
        # insert_sep=True differentiates key & gives gradient to unit_sep
        p_raw = gm.encode_rollup(leaves[:3], prefix_k=4, insert_sep=False)
        p_sep = gm.encode_rollup(leaves[:3], prefix_k=4, insert_sep=True)
        self.assertNotEqual(p_raw.unit_key, p_sep.unit_key)
        gm.model.train()
        gm.unit_sep.grad = None
        gm.encode_rollup_slots([leaves[:3]], prefix_k=4, insert_sep=True).sum().backward()
        self.assertIsNotNone(gm.unit_sep.grad)
        self.assertGreater(float(gm.unit_sep.grad.abs().sum()), 0.0)
        # Top-down O(log N) beam routing over 3-level tree keeps frontier bounded <= beam_width * fanout
        tree = G.build_gist_tree(gm, leaves, fanout=3, prefix_k=4, insert_sep=True)
        routed = tree.route_beam(gm, SUFFIX, beam_width=2, prefix_k=4)
        self.assertEqual(routed["levels_traversed"], 3)
        self.assertLessEqual(routed["max_frontier_nodes"], 2 * 3)
        self.assertEqual(len(routed["leaf_indices"]), len(routed["leaf_scores"]))
        self.assertTrue(all(0 <= i < len(leaves) for i in routed["leaf_indices"]))
        self.assertEqual(routed["leaf_scores"], sorted(routed["leaf_scores"], reverse=True))
        # GistFrontierReranker preserves exact pointer objects and handles missing keys gracefully
        bank = {i: leaves[i] for i in range(len(leaves))}
        ptrs = [SimpleNamespace(unit_id=i, sha256=f"h{i}") for i in range(8)] + [SimpleNamespace(unit_id=999, sha256="x")]
        reranker = G.GistFrontierReranker(gm, bank, prefix_k=4)
        top_ptrs, top_scores, suff_p = reranker.rerank(ptrs, SUFFIX, top_k=5)
        self.assertEqual(len(top_ptrs), 5)
        self.assertEqual(len(top_scores), 5)
        self.assertTrue(0.0 <= suff_p <= 1.0)
        self.assertEqual(top_scores, sorted(top_scores, reverse=True))
        self.assertTrue(all(p.unit_id != 999 for p in top_ptrs))

    def test_decoupled_layer_pacing_matryoshka_and_two_hop_kv_grads(self) -> None:
        # 1. Decoupled layer pacing fires in BOTH train() and eval() (encode_units + score_frontier_units)
        #    and never double-counts when gradient_checkpointing_enable() is also active.
        gm = G.GistMemory(_tiny_model(14), _ByteTokenizer(), fingerprint=FP, n_slots=16, seed=14,
                          enable_pointer_head=True)
        hits = [0]
        n_hooked = gm.install_layer_pacing(layer_pace_every=2, pace_fn=lambda: hits.__setitem__(0, hits[0] + 1))
        self.assertEqual(n_hooked, 4)  # _tiny_model has 4 layers
        gm.gradient_checkpointing_enable(layer_pace_every=2, pace_fn=lambda: hits.__setitem__(0, hits[0] + 100))
        units = gm.encode_units([f"Unit {i}: {UNIT[: 30 + i]}" for i in range(4)], keep_bf16=False)
        self.assertEqual(hits[0], 2)  # 4 layers / every 2 = 2 eval hits, zero +100 double-count!
        gm.model.train()
        hits[0] = 0
        # 2. 2-step KV-cached latent hop on frozen INT8 units flows non-zero grads into hop_up, hop2_tokens, blocks!
        opt = torch.optim.AdamW(gm.pointer_parameters(), lr=1e-2)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            ul, sl = gm.score_frontier_units(units, SUFFIX, prefix_k=4, use_int8=True, two_hop_latent=True)
            loss = G.frontier_pointer_loss(ul, sl, [[0], [2]], frontier_sufficient=True)
            loss.backward()
            opt.step()
        self.assertGreater(hits[0], 0)  # Pass 1 + Pass 2 both paced cleanly
        ph = gm.pointer_head
        for name, p in (
            ("hop2_tokens", ph.hop2_tokens), ("hop_up", ph.hop_up.weight), ("hop_down", ph.hop_down.weight),
            ("u_proj", ph.u_proj.weight), ("q_proj", ph.q_proj.weight),
            ("b0.qkv", ph.blocks[0].qkv_proj.weight), ("b0.out", ph.blocks[0].out_proj.weight),
        ):
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
            self.assertGreater(float(p.grad.abs().sum()), 0.0, name)
        # 3. Matryoshka warm-start targets cover 100% of [0, T) in slots[0:8] (editing the end of a unit moves slots[0:8])
        rf1 = torch.randn((256, 32), generator=torch.Generator().manual_seed(0))
        rf2 = rf1.clone()
        rf2[-16:] = rf2[-16:] + 5.0  # change ONLY the last 16 tokens (tokens 240..255)
        t1 = G._matryoshka_targets(rf1, 64)
        t2 = G._matryoshka_targets(rf2, 64)
        self.assertEqual(tuple(t1.shape), (64, 32))
        self.assertGreater(float((t1[:8] - t2[:8]).abs().max()), 0.1)


class GpuLockTests(unittest.TestCase):
    def test_second_acquisition_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            lock = Path(d) / "sub" / ".gpu_job.lock"
            with T._exclusive_gpu_lock(lock):
                with self.assertRaisesRegex(RuntimeError, "Another GPU job already holds"):
                    with T._exclusive_gpu_lock(lock):
                        self.fail("second holder entered")
            with T._exclusive_gpu_lock(lock):  # released cleanly -> re-acquirable
                pass
        self.assertIsInstance(T._gpu_job_lock(torch.device("cpu")), contextlib.nullcontext)


if __name__ == "__main__":
    unittest.main()
