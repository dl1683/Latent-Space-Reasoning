"""Cache and tensor contract for private world proposals. No donor inference."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from atlas.benchmarks.native_answer_loss import write_world
from atlas.kv_reader import NativeKvReader


class NativeWriterTests(unittest.TestCase):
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
