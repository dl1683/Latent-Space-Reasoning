"""CPU tests for fractal nested-slot gist memory (`atlas.gist`) and its Sprint G trainer.

Hermetic: a seeded in-memory 4-layer Qwen3 (real transformers modules, no downloads) + a
byte-level stub tokenizer; CUDA is hidden. Covers the LoRA-OFF bit-identity / memory_off
invariant, gradient flow (only LoRA/<MEM>/projector move; checkpointing replays LoRA state),
nested prefix + random-slot selection, INT8 parity and byte accounting, recursive rollups
(gradient flow, deterministic keys, bounded-length gist trees), fail-closed adapter /
bank persistence, single-file atomic checkpoints, the long-unit episode generator (constant-length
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
        self.assertFalse(torch.equal(before[-4], gm.mem_queries.detach()))  # mem_queries moved
        self.assertLess(losses[-1], losses[0])

    def test_gradient_checkpointing_replays_lora_state(self) -> None:
        ep = T.make_episode("train", 1)
        grads = []
        for ckpt in (False, True):
            gm = _gm(3, randomize_b=True)
            gm.model.train()
            if ckpt:
                gm.gradient_checkpointing_enable()
            loss = T.gist_step_loss(gm, ep, 8, 2)[0]
            loss.backward()
            grads.append([p.grad.detach().clone() for p in gm.trainable_parameters()])
        for a, b in zip(*grads):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)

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
        for k in T.M_CHOICES:
            x = gm.compose_inputs([u, u, u], SUFFIX, prefix_k=k)
            self.assertEqual(tuple(x.shape), (1, fixed + 3 * k, HIDDEN))
            s = len(gm.sink_ids)
            torch.testing.assert_close(x[0, s : s + k].float(), u.slots()[:k].to(x.dtype).float())
            self.assertTrue(torch.equal(u.prefix(k).slots_q, u.slots_q[:k]))
        idx = sorted(random.Random(T.RAND_SLOT_SEED).sample(range(64), 16))
        x = gm.compose_inputs([u], SUFFIX, slot_indices=idx)
        s = len(gm.sink_ids)
        torch.testing.assert_close(x[0, s : s + 16].float(), u.slots()[idx].float())
        for bad in ({"prefix_k": 65}, {"prefix_k": 0}, {"slot_indices": [1, 1]}, {"slot_indices": [64]}):
            with self.assertRaises(ValueError):
                gm.compose_inputs([u], SUFFIX, **bad)

    def test_untrained_gists_on_embedding_manifold_and_batch_parity(self) -> None:
        gm = _gm(2)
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
        for p in gm.memory_parameters():
            self.assertTrue(torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0.0)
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
            tree = G.build_gist_tree(gm, leaves, fanout=3, prefix_k=4)
        finally:
            hook.remove()
        self.assertEqual([len(lv) for lv in tree.levels], [10, 4, 2])
        self.assertEqual(len(tree.levels), 3)
        self.assertTrue(lengths)
        self.assertLessEqual(max(lengths), 3 * 4 + gm.n_slots)
        self.assertEqual(len(lengths), 4 + 2)  # one bounded encoder call per parent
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
        for kw in ({"fanout": 1}, {"prefix_k": 0}, {"prefix_k": self.N_SLOTS + 1}, {"max_levels": 0}):
            with self.assertRaises(ValueError):
                G.build_gist_tree(gm, leaves, **kw)
        with self.assertRaises(ValueError):
            G.build_gist_tree(gm, [])


class PersistenceTests(unittest.TestCase):
    def test_adapter_round_trip_and_fail_closed(self) -> None:
        gm = _gm(4, randomize_b=True)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "adapter.safetensors"
            info = gm.save_adapter(p)
            self.assertEqual(info["adapter_sha256"], gm.adapter_sha256())
            with torch.no_grad():
                gm.mem_queries.add_(1.0)
                gm.projector.weight.add_(0.5)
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
                                   16 * T.N_UNITS, delta=0.2)  # 8 units in every variant (no length cue)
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
                         (25, 5, 25.0, 24))

    def test_smoke_preset(self) -> None:
        args = T.build_parser().parse_args(["--smoke"])
        self.assertEqual({k: getattr(args, k) for k in T.SMOKE_PRESET}, T.SMOKE_PRESET)
        self.assertEqual(args.run_name, "sprint_g_smoke")
        self.assertEqual(T.SMOKE_PRESET, {"steps": 20, "soft_prompt_steps": 10, "eval_episodes": 8, "steps_per_burst": 10,
                                          "eval_items_per_burst": 12, "save_every": 10, "pace_every": 5})
        args = T.build_parser().parse_args(["--smoke", "--steps", "7", "--run-name", "custom"])
        self.assertEqual((args.steps, args.soft_prompt_steps, args.run_name), (7, 10, "custom"))  # explicit flag wins
        full = T.build_parser().parse_args(["--eval-episodes", "96"])
        self.assertEqual((full.steps, full.eval_episodes, full.save_every, full.run_name), (1000, 96, 100, "sprint_g"))

    def test_probe_only_cpu_skips_without_loading_a_model(self) -> None:
        import transformers

        self.assertEqual(G.probe_fused_sdpa("cpu"), {"device": "cpu", "skipped": True, "ok": True})
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), mock.patch.object(
                transformers.AutoModelForCausalLM, "from_pretrained", side_effect=AssertionError("model loaded")):
            self.assertEqual(T.main(["--probe-only", "--device", "cpu"]), 0)
        self.assertEqual(json.loads(buf.getvalue()), {"device": "cpu", "skipped": True, "ok": True})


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
