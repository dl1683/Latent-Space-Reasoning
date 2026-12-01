"""Receiver-first native residual-slot probe (development only; no training).

Use an eval-mode causal LM with Qwen-style model.model.layers, explicit
position_ids and use_cache=False. One batch, single device, no padding.
Run `python receiver_probe.py` for Torch mechanics tests, not model quality.
"""
from dataclasses import dataclass
import unittest
import torch


@dataclass(frozen=True)
class World:
    # No corpus tokens or query tokens in the retained state.
    residual: torch.Tensor
    start: int
    slots: tuple
    layer: int


def _run(model, ids, start=0):
    if model.training or not ids or start < 0:
        raise ValueError('eval mode, nonempty input and nonnegative position required')
    device = next(model.parameters()).device
    x = torch.tensor([ids], dtype=torch.long, device=device)
    positions = torch.arange(start, start + x.shape[1], device=device)[None, :]
    with torch.inference_mode():
        return model(input_ids=x, position_ids=positions, use_cache=False).logits


def _layer(model, layer):
    if type(layer) is not int or not 1 <= layer < len(model.model.layers):
        raise ValueError('receiver layer must follow at least one contextual block')
    return model.model.layers[layer]


def _hidden(args, kwargs):
    if args:
        return args[0]
    return kwargs['hidden_states']


def encode(model, corpus, slots, layer):
    """One joint contextual pass; capture pre-block suffix states, before any task."""
    corpus, slots = tuple(corpus), tuple(slots)
    if not corpus or not slots:
        raise ValueError('empty corpus or slots')
    seen = []

    def capture(_, args, kwargs):
        h = _hidden(args, kwargs)
        seen.append(h[:, len(corpus):].detach().cpu().clone())

    hook = _layer(model, layer).register_forward_pre_hook(capture, with_kwargs=True)
    try:
        _run(model, corpus + slots)
    finally:
        hook.remove()
    if len(seen) != 1 or seen[0].shape[:2] != (1, len(slots)):
        raise RuntimeError('unexpected block invocation or slot shape')
    if not torch.isfinite(seen[0]).all():
        raise ValueError('nonfinite state')
    return World(seen[0], len(corpus), slots, layer)


def read(model, world, query, *, state=None, sham=False, prefix=()):
    """Late-query logits. Prefix is empty except for the full-text self-swap check.

    For the receiver test, use no prefix. Sham keeps identical scaffold and
    absolute positions but performs no injection. For wrong-world and order
    interventions pass a shape-matched residual from a separately built world.
    State is never mutated; caller must bind external model/source/slot pins.
    """
    prefix, query = tuple(prefix), tuple(query)
    if not query or (prefix and len(prefix) != world.start) or (sham and state is not None):
        raise ValueError('invalid comparison')
    k, offset = len(world.slots), len(prefix)
    if not k or world.start < 1:
        raise ValueError('invalid world')
    state = world.residual if state is None else state
    if state.shape != world.residual.shape or state.ndim != 3 or state.shape[:2] != (1, k) or not torch.isfinite(state).all():
        raise ValueError('invalid intervention')
    block = _layer(model, world.layer)
    count = []

    def replace(_, args, kwargs):
        h = _hidden(args, kwargs)
        if h.shape[:2] != (1, offset+k+len(query)) or h.shape[-1] != state.shape[-1]:
            raise RuntimeError('incompatible receiver')
        count.append(1)
        h = h.clone()
        h[:, offset:offset+k] = state.to(device=h.device, dtype=h.dtype)
        if args:
            return (h, *args[1:]), kwargs
        return args, dict(kwargs, hidden_states=h)

    hook = None if sham else block.register_forward_pre_hook(replace, with_kwargs=True)
    try:
        logits = _run(model, prefix + world.slots + query, 0 if prefix else world.start)
    finally:
        if hook is not None:
            hook.remove()
    if not sham and len(count) != 1:
        raise RuntimeError('injection did not run exactly once')
    return logits[:, -len(query):].detach().cpu()


def full_text(model, corpus, slots, query):
    """Matched full source and scaffold, same query tokenization and positions."""
    if not query:
        raise ValueError('empty query')
    return _run(model, tuple(corpus)+tuple(slots)+tuple(query))[:, -len(query):].detach().cpu()


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = torch.nn.MultiheadAttention(12, 3, batch_first=True)
        self.ff = torch.nn.Linear(12, 12)

    def forward(self, hidden_states):
        n = hidden_states.shape[1]
        mask = torch.ones(n, n, dtype=torch.bool).triu(1)
        a, _ = self.attn(hidden_states, hidden_states, hidden_states, attn_mask=mask, need_weights=False)
        return hidden_states + a + self.ff(hidden_states).tanh()


class _LM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([_Block() for _ in range(3)])
        self.emb = torch.nn.Embedding(64, 12)
        self.pos = torch.nn.Embedding(64, 12)
        self.head = torch.nn.Linear(12, 64)
        self.calls = []

    def forward(self, input_ids, position_ids, use_cache):
        from types import SimpleNamespace
        assert not use_cache
        self.calls.append((input_ids.tolist()[0], position_ids.tolist()[0]))
        h = self.emb(input_ids) + self.pos(position_ids)
        for b in self.model.layers:
            h = b(hidden_states=h)
        return SimpleNamespace(logits=self.head(h))


class TestProbe(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.m = _LM().eval()
        self.c, self.s, self.q = (1,2,3,4), (12,13), (20,21,22)
        self.w = encode(self.m, self.c, self.s, 1)

    def test_full_source_self_swap(self):
        torch.testing.assert_close(read(self.m,self.w,self.q,prefix=self.c), full_text(self.m,self.c,self.s,self.q))

    def test_encode_rejects_uncontextualized_layer_zero(self):
        with self.assertRaisesRegex(ValueError, 'contextual block'):
            encode(self.m,self.c,self.s,0)

    def test_no_replay_and_reuse(self):
        first = read(self.m,self.w,self.q)
        self.assertEqual(self.m.calls[-1], (list(self.s+self.q),list(range(4,9))))
        read(self.m,self.w,(24,25))
        torch.testing.assert_close(first,read(self.m,self.w,self.q),rtol=0,atol=0)

    def test_swap_sham_restore(self):
        other = encode(self.m,(5,6,7,8),self.s,1)
        a = read(self.m,self.w,self.q)
        for b in (read(self.m,self.w,self.q,state=other.residual),read(self.m,self.w,self.q,sham=True),read(self.m,self.w,self.q,state=self.w.residual.flip(1))):
            self.assertGreater((a-b).abs().max().item(),1e-5)
        torch.testing.assert_close(a,read(self.m,self.w,self.q),rtol=0,atol=0)

    def test_hook_cleanup(self):
        with self.assertRaises(RuntimeError):
            bad = World(self.w.residual[:,:,:-1],self.w.start,self.w.slots,self.w.layer)
            read(self.m,bad,self.q)
        self.assertFalse(self.m.model.layers[1]._forward_pre_hooks)
        with self.assertRaises(ValueError):
            read(self.m,self.w,self.q,state=torch.full_like(self.w.residual,float('nan')))


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
