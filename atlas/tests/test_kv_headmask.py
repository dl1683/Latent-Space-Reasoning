"""CPU tests for masked-KV attention, attn_received salience, newline stop, and withdrawal.

Hermetic: a tiny random-weight Qwen3 plus a byte-level tokenizer built in a temp dir.
CUDA is hidden; no pretrained weights and no task-quality claims.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import gc
import hashlib
from pathlib import Path
import tempfile
import unittest

import torch

from atlas.kv_reader import (
    MASKED_SDPA,
    BankRevokedError,
    KvBankStore,
    NativeKvReader,
    _KV_MASK,
    value_norm_salience,
)
from atlas.native_generate import generate_from_bank

SINK = "<|im_start|>user\n"
SUFFIX = "Question: where?<|im_end|>\n<|im_start|>assistant\n"
TEXTS = ("Oren works in Lisbon.", "The ledger is kept by Oren.", "Nobody likes Mondays.")
_TMP: tempfile.TemporaryDirectory | None = None
SNAP: Path | None = None
READER: NativeKvReader | None = None


def _build_snapshot(root: Path) -> None:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tok = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(["<|im_start|>", "<|im_end|>"])
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>")
    fast.save_pretrained(str(root))
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=len(fast), hidden_size=64, intermediate_size=128, num_hidden_layers=6,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512,
        tie_word_embeddings=False, eos_token_id=fast.eos_token_id, pad_token_id=fast.eos_token_id,
    )
    Qwen3ForCausalLM(cfg).to(torch.bfloat16).save_pretrained(str(root))


def setUpModule() -> None:
    global _TMP, SNAP, READER
    _TMP = tempfile.TemporaryDirectory(prefix="kv_headmask_")
    SNAP = Path(_TMP.name) / "snap"
    SNAP.mkdir()
    _build_snapshot(SNAP)
    READER = NativeKvReader(SNAP, device="cpu", sink_prefix=SINK)


def tearDownModule() -> None:
    global READER
    if READER is not None:
        READER.close()
        READER = None
    gc.collect()
    if _TMP is not None:
        _TMP.cleanup()


def _bank(salience: str = "value_norm"):
    units = [READER.encode_unit(t, unit_key=f"u{i}", salience=salience) for i, t in enumerate(TEXTS)]
    return units, READER.compose_bank(units, use_packed_int8=True)


def _logits(model, bank, suffix: str = SUFFIX):
    ids = READER.tokenizer(suffix, add_special_tokens=False, return_tensors="pt")["input_ids"]
    m, q = int(bank[2]), int(ids.shape[1])
    with torch.inference_mode():
        out = model.model(
            input_ids=ids,
            attention_mask=torch.ones((1, m + q), dtype=torch.long),
            position_ids=torch.arange(m, m + q).unsqueeze(0),
            past_key_values=READER._build_dynamic_cache(bank[0], bank[1]),
            use_cache=False,
        )
        return model.lm_head(out.last_hidden_state[0]).float()


def _noisy(bank, hidden):
    """Overwrite every hidden (layer, kv_head, slot) K and V entry with huge finite noise."""
    g = torch.Generator().manual_seed(1)
    k, v = bank[0].clone(), bank[1].clone()
    sel = hidden.unsqueeze(-1).expand_as(k)
    k[sel] = (1e3 * torch.randn(k.shape, generator=g)).to(k.dtype)[sel]
    v[sel] = (1e3 * torch.randn(v.shape, generator=g)).to(v.dtype)[sel]
    return k, v, bank[2]


class _ScriptedReader:
    """Real tokenizer and the real `NativeKvReader._greedy_decode` loop over a scripted
    backbone that emits `script[t]` at the t-th generated position (deterministic)."""

    device = "cpu"

    def __init__(self, script):
        from types import MethodType, SimpleNamespace

        self.script = list(script)
        self.tokenizer = READER.tokenizer
        self.stop_ids = READER.stop_ids
        self.newline_token_ids = READER.newline_token_ids
        self.decode_forwards = 0
        self._greedy_decode = MethodType(NativeKvReader._greedy_decode, self)
        self.model = SimpleNamespace(model=self._forward, lm_head=self._head)

    def _build_dynamic_cache(self, k, v):
        return None

    def _forward(self, **kw):
        from types import SimpleNamespace

        if "input_ids" in kw and kw["attention_mask"] is None:
            self.decode_forwards += 1
        pos = kw["position_ids"].float().unsqueeze(-1)  # hidden state = absolute position
        return SimpleNamespace(last_hidden_state=pos, past_key_values=None)

    def _head(self, h):
        step = int(h.flatten()[-1].item()) - self.base
        tok = self.script[step] if step < len(self.script) else self.script[-1]
        return torch.nn.functional.one_hot(torch.tensor([tok]), len(self.tokenizer)).float()

    @property
    def base(self):  # memory 5 + one prompt token "q"; the prefill's last position emits step 0
        return 5 + len(self.tokenizer.encode("q", add_special_tokens=False)) - 1


class KvHeadMaskTests(unittest.TestCase):
    def _mask(self, mem_len):
        heads = [(l, h) for l in range(READER.n_layers) for h in range(READER.n_kv_heads) if (l + h) % 3]
        slots = [i for i in range(mem_len) if i % 2 == 0 or i < READER.sink_len]
        return READER.build_kv_mask(mem_len, heads=heads, slots=slots)

    def test_noise_overwrite_of_masked_kv_is_bit_identical(self):
        _units, bank = _bank()
        vis = self._mask(bank[2])
        hidden = ~vis
        hidden[:, :, : READER.sink_len] = False  # the sink is always visible
        self.assertTrue(hidden.any() and vis[:, :, READER.sink_len :].any())
        noisy = _noisy(bank, hidden)
        with READER.kv_mask(vis):
            clean_logits = _logits(READER.model, bank)
            noisy_logits = _logits(READER.model, noisy)
            clean_gen = generate_from_bank(READER, bank, SUFFIX, max_new_tokens=6, latent_steps=1)
            noisy_gen = generate_from_bank(READER, noisy, SUFFIX, max_new_tokens=6, latent_steps=1)
        self.assertTrue(torch.isfinite(clean_logits).all())
        self.assertTrue(torch.equal(clean_logits, noisy_logits))
        self.assertEqual(clean_gen, noisy_gen)
        # Positive controls: the same noise matters without the mask, and on a visible slot.
        self.assertFalse(torch.equal(_logits(READER.model, bank), _logits(READER.model, noisy)))
        exposed = torch.zeros_like(hidden)
        exposed[:, :, READER.sink_len] = True
        with READER.kv_mask(vis):
            self.assertFalse(torch.equal(clean_logits, _logits(READER.model, _noisy(bank, exposed & vis))))
        self.assertIsNone(_KV_MASK.get())

    def test_sink_is_forced_visible(self):
        _units, bank = _bank()
        none = torch.zeros((READER.n_layers, READER.n_kv_heads, bank[2]), dtype=torch.bool)
        sink_only = READER.build_kv_mask(bank[2], heads=[])
        with READER.kv_mask(none):
            a = _logits(READER.model, bank)
        with READER.kv_mask(sink_only):
            b = _logits(READER.model, bank)
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.isfinite(a).all())

    def test_mask_off_is_exact_stock_sdpa(self):
        from transformers import AutoModelForCausalLM

        stock = AutoModelForCausalLM.from_pretrained(
            str(SNAP), local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cpu"
        ).eval()
        self.assertEqual(READER.model.config._attn_implementation, MASKED_SDPA)
        _units, bank = _bank()
        ours = _logits(READER.model, bank)
        self.assertTrue(torch.equal(ours, _logits(stock, bank)))
        ids = READER.tokenizer(SINK + "- " + TEXTS[0] + "\n" + SUFFIX, return_tensors="pt")["input_ids"]
        with torch.inference_mode():
            self.assertTrue(torch.equal(READER.model(input_ids=ids).logits, stock(input_ids=ids).logits))
        with READER.kv_mask(None):
            self.assertTrue(torch.equal(_logits(READER.model, bank), ours))
        with READER.kv_mask(READER.build_kv_mask(bank[2])):  # all-visible explicit mask path
            self.assertTrue(torch.allclose(_logits(READER.model, bank), ours, atol=0.05, rtol=0))
        del stock

    def test_mask_validation_and_reset_on_error(self):
        _units, bank = _bank()
        with self.assertRaises(ValueError):
            with READER.kv_mask(torch.ones((READER.n_layers, READER.n_kv_heads, bank[2]))):
                pass
        with self.assertRaises(ValueError):  # mask length must equal the composed bank length
            with READER.kv_mask(READER.build_kv_mask(bank[2] - 1)):
                generate_from_bank(READER, bank, SUFFIX, max_new_tokens=2)
        with self.assertRaises(ValueError):  # a mask without a bank is a misuse
            with READER.kv_mask(READER.build_kv_mask(bank[2])):
                generate_from_bank(READER, None, SUFFIX, max_new_tokens=2)
        with self.assertRaises(RuntimeError):  # attention-level guard: fewer keys than masked slots
            with READER.kv_mask(READER.build_kv_mask(bank[2] + 50)):
                _logits(READER.model, bank)
        self.assertIsNone(_KV_MASK.get())
        with self.assertRaises(ValueError):
            READER.build_kv_mask(bank[2], slots=torch.ones(bank[2] + 1, dtype=torch.bool))

    def test_stop_at_newline(self):
        nl = READER.tokenizer.encode("\n", add_special_tokens=False)
        self.assertEqual(len(nl), 1)
        ids = READER.newline_token_ids
        self.assertEqual(ids, frozenset(nl))  # byte-level vocab: only the newline byte
        enc = lambda t: READER.tokenizer.encode(t, add_special_tokens=False)
        eos = READER.stop_ids[0]
        for decode_chunk in (1, 3, 4):
            r = _ScriptedReader(enc(" Lisbon\nmore text here"))
            cut = generate_from_bank(r, (None, None, 5), "q", max_new_tokens=16, decode_chunk=decode_chunk,
                                     stop_at_newline=True)
            self.assertEqual((cut["text"], cut["stop_reason"], cut["generated_tokens"]), ("Lisbon", "newline", 8))
            self.assertLessEqual(r.decode_forwards, 7 + decode_chunk)  # stops within one chunk
            # Stats: the newline token (decision 7) ends decoding; 7 visible tokens precede it; every forward
            # (prefill + decode, including overshoot inside the final chunk) is counted.
            self.assertEqual((cut["stop_id"], cut["stop_pos"], cut["visible_tokens"], cut["total_decisions_incl_eos"],
                              cut["forward_passes"]), (nl[0], 7, 7, 8, 1 + r.decode_forwards))
        free = generate_from_bank(_ScriptedReader(enc(" Lisbon\nmore text here")), (None, None, 5), "q",
                                  max_new_tokens=16)
        self.assertEqual((free["text"], free["stop_reason"]), ("Lisbon\nmore tex", "token_limit"))
        self.assertEqual((free["stop_id"], free["stop_pos"], free["visible_tokens"], free["total_decisions_incl_eos"]),
                         (None, None, 16, 16))
        r = generate_from_bank(_ScriptedReader(enc(" Lis") + [eos] + nl), (None, None, 5), "q",
                               max_new_tokens=16, stop_at_newline=True)
        self.assertEqual((r["text"], r["stop_reason"], r["generated_tokens"]), ("Lis", "stop_id", 4))
        self.assertEqual((r["stop_id"], r["stop_pos"], r["visible_tokens"], r["total_decisions_incl_eos"]),
                         (eos, 4, 4, 5))  # the EOS decision is counted but never emitted
        r = generate_from_bank(_ScriptedReader(nl + enc("abc")), (None, None, 5), "q", max_new_tokens=8,
                               stop_at_newline=True)
        self.assertEqual((r["text"], r["stop_reason"], r["generated_tokens"]), ("", "newline", 1))
        _units, bank = _bank()  # real model: no newline emitted -> identical to the default path
        a = generate_from_bank(READER, bank, SUFFIX, max_new_tokens=8)
        b = generate_from_bank(READER, bank, SUFFIX, max_new_tokens=8, stop_at_newline=True)
        self.assertNotIn("\n", a["text"])
        self.assertEqual(a, b)

    def test_attn_received_salience_matches_eager_attention(self):
        from transformers import AutoModelForCausalLM

        eager = AutoModelForCausalLM.from_pretrained(
            str(SNAP), local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager", device_map="cpu"
        ).eval()
        text = TEXTS[1]
        unit = READER.encode_unit(text, salience="attn_received")
        ids = READER._unit_ids(text, 256)
        with torch.inference_mode():
            att = eager.model(input_ids=ids, output_attentions=True).attentions
        s, n = READER.sink_len, unit.n_slots
        later = torch.ones((n, n), dtype=torch.bool).tril(diagonal=-1)
        mids = range(READER.n_layers // 3, (2 * READER.n_layers) // 3)
        ref = torch.stack([
            (att[l][0, :, s:, s:].float() * later).sum(dim=1).mean(dim=0) / later.sum(dim=0).clamp(min=1)
            for l in mids
        ]).mean(dim=0)
        self.assertEqual(unit.salience.dtype, torch.float32)
        self.assertEqual(tuple(unit.salience.shape), (n,))
        self.assertTrue(torch.allclose(unit.salience, ref, atol=2e-2, rtol=0))
        self.assertEqual(float(unit.salience[-1]), 0.0)
        self.assertGreater(float(unit.salience.std()), 0.0)
        default = READER.encode_unit(text)
        self.assertTrue(torch.equal(default.salience, value_norm_salience(default.v_bf16)))
        self.assertTrue(torch.equal(default.k_q, unit.k_q) and torch.equal(default.v_q, unit.v_q))
        with self.assertRaises(ValueError):
            READER.encode_unit(text, salience="query")
        del eager


class WithdrawalCustodyTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="kv_withdraw_")
        self.store = KvBankStore(Path(self._tmp.name) / "bank", fingerprint=READER.fingerprint)
        shas = {f"u{i}": hashlib.sha256(t.encode("utf-8")).hexdigest() for i, t in enumerate(TEXTS)}
        entries = {
            uid: self.store.put(READER.encode_unit(t, unit_key=uid, salience="attn_received"),
                                source_id=uid, source_sha256=shas[uid])
            for uid, t in zip(shas, TEXTS)
        }
        self.pin1 = self.store.publish(self.store.head(), upserts=entries, epoch_id=1)

    def tearDown(self):
        self.store = self.pin1 = None
        gc.collect()
        self._tmp.cleanup()

    def _infer(self, bp):
        units = bp.load(sorted(bp.unit_ids), device="cpu", geometry=READER.geometry)
        bank = READER.compose_bank(units, use_packed_int8=True)
        vis = READER.build_kv_mask(bank[2], heads=[(l, 0) for l in range(READER.n_layers)])
        with READER.kv_mask(vis):
            out = generate_from_bank(READER, bank, SUFFIX, max_new_tokens=4, stop_at_newline=True)
        return bp.generation, sorted(bp.unit_ids), out["text"]

    def test_second_generation_withdrawal_blocks_old_pin(self):
        res = self.store.read(self._infer)
        self.assertFalse(res.partial)
        self.assertEqual(res.value[0], 1)
        pin2 = self.store.withdraw(self.store.head(), ["u0"], reason="test")
        self.assertEqual(pin2.generation, 2)
        self.assertEqual(sorted(pin2.unit_ids), ["u1", "u2"])
        with self.assertRaises(BankRevokedError):
            self.pin1.load(["u0"])
        with self.assertRaises(BankRevokedError):
            self._infer(self.pin1)
        self.assertEqual(len(self.pin1.load(["u1"])), 1)  # unrevoked units of old pin still load
        res2 = self.store.read(self._infer)
        self.assertEqual(res2.value[:2], (2, ["u1", "u2"]))

    def test_withdrawal_during_inference_never_publishes_stale_output(self):
        calls = []

        def fn(bp):
            out = self._infer(bp)
            if not calls:
                self.store.withdraw(self.store.head(), ["u0"], reason="mid-inference")
            calls.append(bp.generation)
            return out

        res = self.store.read(fn)
        self.assertFalse(res.partial)
        self.assertEqual(calls[0], 1)
        self.assertEqual(set(calls[1:]), {2})  # retried on the new generation only
        self.assertEqual(res.value[:2], (2, ["u1", "u2"]))
        self.assertEqual(res.version, 2)

    def test_revocation_churn_fails_closed(self):
        n = []

        def fn(bp):
            n.append(1)
            self.store.revoke([hashlib.sha256(f"other-{len(n)}".encode()).hexdigest()], reason="churn")
            return self._infer(bp)

        res = self.store.read(fn)
        self.assertTrue(res.partial)
        self.assertIsNone(res.value)
        self.assertEqual(len(n), 2)


if __name__ == "__main__":
    unittest.main()
