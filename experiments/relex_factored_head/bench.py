"""Synthetic cost diagnostic; no checkpoint or corpus is used."""
import json
import statistics
import time
import torch
from torch import nn
from factored_pair import FactoredPairHead


def main():
    torch.manual_seed(618)
    torch.set_num_threads(2)
    n, d, c, block = 128, 384, 16, 256
    net = nn.Sequential(nn.Linear(2*d, 4*d), nn.ReLU(), nn.Dropout(.2),
                        nn.Linear(4*d, d)).eval()
    x, p = torch.randn(n, d), torch.randn(c, d)
    pairs = torch.tensor([(i, j) for i in range(n) for j in range(n) if i != j])

    @torch.no_grad()
    def native():
        return torch.cat([net(torch.cat((x[ix[:, 0]], x[ix[:, 1]]), -1)) @ p.T
                          for ix in pairs.split(block)])

    def factored():
        bank = FactoredPairHead(x, p, net)
        return torch.cat([v for _, v in bank.blocks(block=block)])

    ref, got = native(), factored()
    times = {'native': [], 'factored_including_build': []}
    for _ in range(3):
        for name, f in [('native', native), ('factored_including_build', factored)]:
            start = time.perf_counter()
            f()
            times[name].append(time.perf_counter()-start)
    m, h = len(pairs), 4*d
    mac_native = m*(2*d*h+h*d+d*c)
    mac_factored = 2*n*d*h+h*d*c+m*h*c+d*c
    print(json.dumps(dict(torch=torch.__version__, threads=2, n=n, d=d, c=c,
                          block=block, pairs=m, seconds=times,
                          median_seconds={k:statistics.median(v) for k,v in times.items()},
                          native_macs=mac_native, factored_macs=mac_factored,
                          max_abs_error=(ref-got).abs().max().item(),
                          sign_disagreements=int(((got>0)!=(ref>0)).sum())), indent=2))


if __name__ == '__main__':
    main()
