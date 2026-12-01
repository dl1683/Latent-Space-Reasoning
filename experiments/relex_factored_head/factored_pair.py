"""Source-free fixed-schema Relex pair-head contraction (not a semantic model)."""
import torch
from torch import nn


class FactoredPairHead:
    """All admitted ordered pairs, all requested frozen predicates, in blocks.

    Inputs are contextual endpoint and prompt rows from ONE forward and the
    native eval-mode Linear/ReLU/Dropout/Linear pair projection. No new prompt
    encoding, adjacency inference, entity selection or semantic calibration.
    """
    def __init__(self, endpoints, prompts, pair_head):
        if (not isinstance(pair_head, nn.Sequential) or len(pair_head) != 4
                or not isinstance(pair_head[0], nn.Linear)
                or not isinstance(pair_head[1], nn.ReLU)
                or not isinstance(pair_head[2], nn.Dropout)
                or not isinstance(pair_head[3], nn.Linear)
                or any(m.training for m in pair_head.modules())):
            raise ValueError('expected native eval-mode pair projection')
        a, b = pair_head[0], pair_head[3]
        if (endpoints.ndim != 2 or prompts.ndim != 2 or not len(prompts)
                or a.in_features != 2 * endpoints.shape[1]
                or a.out_features != b.in_features or b.out_features != prompts.shape[1]
                or a.bias is None or b.bias is None):
            raise ValueError('incompatible endpoint/prompt/head shape')
        tensors = [endpoints, prompts, a.weight, a.bias, b.weight, b.bias]
        if (endpoints.dtype not in (torch.float32, torch.float64)
                or any(t.device != endpoints.device or t.dtype != endpoints.dtype
                       or not torch.isfinite(t).all() for t in tensors)):
            raise ValueError('expected finite common fp32/fp64 device and dtype')
        d = endpoints.shape[1]
        with torch.no_grad():
            self.head = endpoints @ a.weight[:, :d].T
            self.tail = endpoints @ a.weight[:, d:].T
            self.bias = a.bias.detach().clone()
            self.read = b.weight.T @ prompts.T
            self.offset = b.bias @ prompts.T
        self.n, self.c = len(endpoints), len(prompts)

    @torch.no_grad()
    def blocks(self, predicates=None, block=256):
        """Yield (ordered local endpoint IDs, raw logits); no top-k or argmax.

        IDs are positions in a caller-pinned occurrence roster. Never interpret
        a row as an admitted semantic edge merely because it is enumerated.
        Caller accounts for corpus/session pins and exact source evidence.
        """
        if type(block) is not int or block < 1:
            raise ValueError('positive block size required')
        ids = list(range(self.c)) if predicates is None else list(predicates)
        if (not ids or any(type(i) is not int or not 0 <= i < self.c for i in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError('predicate subset must contain unique frozen indices')
        if self.n < 2:
            return
        read, offset = self.read[:, ids], self.offset[ids]
        for start in range(0, self.n * (self.n - 1), block):
            p = torch.arange(start, min(start + block, self.n * (self.n - 1)),
                             device=self.head.device)
            i, j = p // (self.n - 1), p % (self.n - 1)
            j = j + (j >= i)
            z = torch.relu(self.head[i] + self.tail[j] + self.bias)
            scores = z @ read + offset
            if not torch.isfinite(scores).all():
                raise ValueError('nonfinite factored scores')
            yield torch.stack((i, j), dim=1), scores


def check():
    """Independent dense native-expression control; synthetic weights only."""
    import json
    torch.manual_seed(617)
    torch.set_num_threads(1)
    results = []
    for dtype in (torch.float64, torch.float32):
        for n, d, c in ((2, 8, 3), (17, 32, 7), (64, 128, 11)):
            net = nn.Sequential(nn.Linear(2*d, 4*d), nn.ReLU(), nn.Dropout(.2),
                                nn.Linear(4*d, d)).to(dtype=dtype).eval()
            x, p = torch.randn(n, d, dtype=dtype), torch.randn(c, d, dtype=dtype)
            bank = FactoredPairHead(x, p, net)
            pairs = torch.tensor([(i, j) for i in range(n) for j in range(n) if i != j])
            with torch.no_grad():
                ref = net(torch.cat((x[pairs[:, 0]], x[pairs[:, 1]]), -1)) @ p.T
            rows = list(bank.blocks(block=31))
            ix, got = [torch.cat(a) for a in zip(*rows)]
            assert torch.equal(ix, pairs)
            err = (ref - got).abs().max().item()
            assert err <= (1e-11 if dtype == torch.float64 else 5e-5), err
            subset = [c-1, 0]
            got_sub = torch.cat([v for _, v in bank.blocks(subset, block=19)])
            assert torch.allclose(got_sub, ref[:, subset], atol=5e-5, rtol=0)
            swapped = {(int(i), int(j)): k for k, (i, j) in enumerate(ix)}
            rev = torch.tensor([swapped[int(j), int(i)] for i, j in ix])
            # The ordered projections retain direction; symmetry is not forced.
            role_delta = (got - got[rev]).abs().max().item()
            assert role_delta > 0
            results.append(dict(dtype=str(dtype), n=n, d=d, predicates=c,
                                pairs=len(ix), max_abs_error=err,
                                max_role_swap_delta=role_delta,
                                sign_disagreements=int(((got>0)!=(ref>0)).sum())))
    net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Dropout(.1), nn.Linear(8, 2)).eval()
    assert list(FactoredPairHead(torch.zeros(1,2), torch.ones(1,2), net).blocks()) == []
    try:
        FactoredPairHead(torch.zeros(1,2), torch.ones(1,2), net.train())
    except ValueError:
        pass
    else:
        raise AssertionError('training mode accepted')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    check()
