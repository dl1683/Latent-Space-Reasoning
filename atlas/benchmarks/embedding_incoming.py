"""Question-free sparse decision graph control on four synthetic shipping networks."""
from hashlib import sha256
import json

import numpy as np

from atlas.benchmarks.embedding_decision import requests
from atlas.benchmarks.embedding_search_seeds import fuse
from atlas.benchmarks.embedding_shipping import FROZEN, world
from atlas.chunk import tokenize_generic


def shortlist(data, vectors):
    """Fuse independent cosine with TF-IDF cosine, excluding self."""
    keys = tuple(sorted(data))
    terms = [tokenize_generic(data[key].decode()) for key in keys]
    vocab = sorted(set().union(*terms))
    x = np.array([[row.count(w) for w in vocab] for row in terms], dtype=float)
    x *= np.log((len(keys) + 1) / ((x > 0).sum(axis=0) + .5))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    c = np.asarray(vectors, dtype=np.float64)
    if c.shape != (len(keys), 4096) or not np.isfinite(c).all():
        raise ValueError("expected one independent 8B embedding per source")
    c = c - c.mean(0)
    c /= np.linalg.norm(c, axis=1, keepdims=True)

    def orders(rows):
        return [tuple(keys[j] for j in order if j != i)[:16]
                for i, order in enumerate(np.argsort(-(rows @ rows.T), kind="stable"))]

    return {key: fuse(a, b)[:4] for key, a, b in zip(keys, orders(x), orders(c), strict=True)}


def panel(tokenizer, captures):
    letters = [tokenizer(chr(65 + i), add_special_tokens=False)["input_ids"] for i in range(4)]
    if any(len(ids) != 1 for ids in letters) or len({ids[0] for ids in letters}) != 4:
        raise ValueError("expected four distinct single-token options")
    prompts = []
    for seed, digest in FROZEN.items():
        data, _ = world(seed)
        if str(captures[seed]["digest"]) != digest:
            raise ValueError("wrong source snapshot")
        for key, neighbors in shortlist(data, captures[seed]["docs"]).items():
            local = {k: data[k].decode() for k in (key, *neighbors)}
            prompts.extend(ids for _, _, ids in requests(local, tokenizer, origins=(key,)))
    digest = sha256(json.dumps([letters, prompts], separators=(",", ":")).encode()).hexdigest()
    return [ids[0] for ids in letters], prompts, digest


DIGEST = "d298c78d85b9e560e6aeec1bb1eb44f03cdbe766b09ea71f0b4c842cb0e13569"
