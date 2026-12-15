"""Evaluate the frozen ordinal decision panel. No model calls during grading."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.embedding_decision import DIGEST, compile_table, panel, walk, world_keys
from atlas.benchmarks.embedding_decision_index import DecisionIndex
from atlas.benchmarks.embedding_reference import paired_records
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas


def _control(keys, scores):
    """Rows and columns are in stable key order with the diagonal omitted."""
    return compile_table(keys, np.stack([scores, scores[:, ::-1]], axis=1))


def evaluate(tokenizer, logits, endpoints, *, incoming=False):
    """Compare order controls, native endpoint cosine and restored decision paths.

    logits are unprocessed final letter scores in panel() order. endpoints
    are the original causal embedding outputs from embedding_reference.
    """
    letters, prompts, digest = panel(tokenizer)
    if (digest != DIGEST or logits.shape != (640, 4) or endpoints.shape != (2, 8, 4, 5, 4096)
            or not np.isfinite(endpoints).all() or not np.isfinite(logits).all()):
        raise ValueError("unexpected decision inputs")
    # Evaluation runtime label for in-process receipt checks only.
    runtime = sha256(("qwen3-8b-b968826d-nf4-bf16-sdpa/" + digest).encode()).hexdigest()
    success = {name: np.zeros((2, 8, 4, 2), dtype=bool)
               for name in ("native", "first", "reverse", "fused")}
    selected = "incoming" if incoming else "fused"
    if incoming:
        success[selected] = np.zeros_like(success["fused"])
    offset = disagreements = byte_count = table_bytes = 0
    choices = np.empty((2, 8, 4, 2), dtype=int)
    for swap, worlds in enumerate(endpoints):
        for i, world in enumerate(worlds):
            keys = world_keys(i)
            perm = np.argsort(keys)
            for k, vectors in enumerate(world):
                records = paired_records(i, k // 2, k % 2, swapped=swap)
                data = {key: text.encode() for key, text in zip(keys, records, strict=True)}
                scores = logits[offset:offset+10].reshape(5, 2, 4)
                cosine = vectors[perm] @ vectors[perm].T
                tables = {
                    "native": _control(keys, cosine[~np.eye(5, dtype=bool)].reshape(5, 4)),
                    "first": _control(keys, scores[:, 0]),
                    "reverse": _control(keys, scores[:, 1, ::-1]),
                    "fused": compile_table(keys, scores),
                }
                if incoming:
                    values = (.5 * scores[:, 0] + .5 * scores[:, 1, ::-1]).astype(np.float64)
                    log_p = values - np.logaddexp.reduce(values, axis=1, keepdims=True)
                    matrix = np.zeros((5, 5))
                    off = ~np.eye(5, dtype=bool)
                    matrix[off] = log_p.ravel()
                    tables[selected] = _control(keys, matrix.T[off].reshape(5, 4))
                expected = [keys[1 + ((k // 2) ^ swap ^ (i % 2))],
                            keys[3 + ((k // 2) ^ swap ^ (i // 2 % 2))]]
                paths = {n: walk(t, keys[0], 2) for n, t in tables.items()}
                choices[swap, i, k] = [keys.index(key) for key in paths[selected]]
                disagreements += paths["first"][0] != paths["reverse"][0]
                for name, path in paths.items():
                    success[name][swap, i, k] = (path[0] == expected[0], path == tuple(expected))

                def score(pair, options):
                    nonlocal offset
                    if list(pair) != prompts[offset:offset+2] or list(options) != letters:
                        raise ValueError("compiled prompts changed")
                    offset += 2
                    return logits[offset-2:offset]

                with TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    directory = root / "index"
                    atlas = Atlas()
                    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
                    index = DecisionIndex.build(atlas, directory, data, tokenizer, score, max_tokens=154,
                                                incoming=incoming)
                    blob, proof = index.export(runtime_sha256=runtime)
                    table_bytes += len(blob)
                    loaded = Atlas.load(directory, atlas.encoder)
                    restored = DecisionIndex.restore(loaded, directory, blob, receipt=proof,
                                                     runtime_sha256=runtime)
                    files = {name: root / name for name in data}
                    for name, f in files.items():
                        f.write_bytes(data[name])
                    ledger = OpenLedger(files, 3, 3072)
                    origin = next(p for p in restored.pointers if p.source_id == keys[0])
                    pairs = restored.read(ledger, "Follow the starting record.", origin)
                    if (tuple(p.source_id for p, _ in pairs) != (keys[0], *paths[selected])
                            or any(raw != data[p.source_id] for p, raw in pairs)):
                        raise RuntimeError("restored evidence mismatch")
                    byte_count += ledger.bytes_read
    if offset != len(prompts):
        raise RuntimeError("incomplete replay")
    return success, disagreements, byte_count, table_bytes, choices


def sensitivity(choices):
    """Count first decisions that change with assignment, subject and value."""
    if choices.shape != (2, 8, 4, 2):
        raise ValueError("expected the complete panel")
    first = choices[..., 0]
    return {
        "assignment": int((first[0] != first[1]).sum()),
        "subject": int((first[:, :, :2] != first[:, :, 2:]).sum()),
        "value": int((first[:, :, ::2] != first[:, :, 1::2]).sum()),
        "direct_role": int(np.isin(first, (1, 2)).sum()),
        "both_roles": int((np.isin(first, (1, 2)) & np.isin(choices[..., 1], (3, 4))).sum()),
    }
