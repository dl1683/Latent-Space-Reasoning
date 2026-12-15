"""Query-independent terminal maps for the matched 8B comparison."""
from dataclasses import dataclass
from hashlib import sha256

import torch

from atlas.benchmarks.native_multimodal import capture_orders
from atlas.benchmarks.native_multimodal_reads import Sources


def hide_titles(records):
    """Preserve source order, original pixels and all non-image content."""
    return tuple((body if raw is None else "Image", raw) for body, raw in records)


def _titles(sources):
    return tuple(sha256(b).digest() for b, image in zip(sources.bodies, sources.images) if image)


def _unit(x, shape):
    if (not isinstance(x, torch.Tensor) or x.shape != shape or x.device.type != "cpu"
            or not x.is_floating_point()):
        raise ValueError("expected floating CPU terminal vectors of width 4096")
    x = x.detach().float()
    norms = x.norm(dim=-1, keepdim=True)
    if not torch.isfinite(norms).all() or (norms <= 1e-8).any():
        raise ValueError("invalid or cancelling terminal vectors")
    return x / norms


@dataclass(frozen=True)
class SourceMap:
    """One row per source. No body, title, question or support label."""
    ids: tuple
    images: tuple
    receipts: tuple
    title_hashes: tuple
    vectors: torch.Tensor

    @classmethod
    def build(cls, sources, forward, reverse=None):
        shape = (len(sources.ids), 4096)
        rows = _unit(forward, shape)
        if reverse is not None:
            # capture_orders already undoes the reversal.
            rows = _unit(rows + _unit(reverse, shape), shape)
        return cls(sources.ids, sources.images, sources.receipts, _titles(sources), rows)

    def rank(self, query):
        """Return all opaque IDs and cosines. Canonical order breaks ties."""
        scores = (self.vectors @ _unit(query, (4096,))).tolist()
        return tuple(sorted(zip(self.ids, scores), key=lambda pair: -pair[1]))

    def read(self, sources, ledger, query):
        """Fixed benchmark policy only. Choose both IDs before either open."""
        if ((self.ids, self.images, self.receipts) != (sources.ids, sources.images, sources.receipts)
                or self.title_hashes != _titles(sources)):
            raise ValueError("source bank changed")
        indices = {key: i for i, key in enumerate(self.ids)}
        ranked = [indices[key] for key, _ in self.rank(query)]
        choices = [next(i for i in ranked if self.images[i] == image) for image in (False, True)]
        return sources.read(ledger, choices)


def build_maps(model, processor, ids, records, pin, *, hidden, **guards):
    """One guarded capture. Caller supplies trusted pins for the chosen title condition."""
    if type(hidden) is not bool:
        raise ValueError("specify the title condition")
    records = tuple(records)
    sources = Sources.bind(ids, records)
    inputs = hide_titles(records) if hidden else records
    expected = tuple(pin[k] for k in ("source_digest", "forward", "reverse"))
    _, views, errors, drift = capture_orders(model, processor, inputs, expected, **guards)
    return terminal_maps(sources, views), errors, drift


def terminal_maps(sources, views):
    """Bind already aligned terminal rows to this bank's verified source order."""
    maps = {}
    for name, forward, reverse in (
            ("joint", views.joint_forward, views.joint_reverse),
            ("isolated", views.separate_forward, views.separate_reverse)):
        maps[name] = SourceMap.build(sources, forward, reverse)
        maps[name + "_forward"] = SourceMap.build(sources, forward)
        maps[name + "_reverse"] = SourceMap.build(sources, reverse)
    return maps
